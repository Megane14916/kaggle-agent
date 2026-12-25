"""Trusted admission gate compatible with `humanfia/flame-chase` `_fixed_interrupt.evaluator`.

Security boundary:
- Direct agent `POST /submit` is disabled (`403`) so un-evaluated forged OOF CSVs cannot
  enter the fixed-k ledger.
- Only `POST /evaluate` executes the submitted script under the configured isolation policy,
  validates every fold & OOF with trusted metrics, commits to MLflow, admits the OOF into
  the ledger, and returns structured CV feedback (while keeping `mle-submissions.jsonl` and
  `flame-chase`'s review ballot blind).
- `GET /feedback` exposes trusted CV feedback history for Researcher sessions.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from kaggle_agent.evaluation.contract import (
    ValidationContract,
    load_validation_contract,
    validate_prediction_df,
)
from kaggle_agent.evaluation.metrics import get_metric, score_predictions
from kaggle_agent.state import (
    CompetitionPaths,
    append_jsonl,
    atomic_write_json,
    read_jsonl,
    utc_now_iso,
)


class GateError(RuntimeError):
    """Raised when the admission gate server fails or rejects a request."""


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass(frozen=True)
class GatePaths:
    root: Path

    @property
    def control_key_file(self) -> Path:
        return self.root / "control.key"

    @property
    def turns_file(self) -> Path:
        return self.root / "turns.json"

    @property
    def gate_config_file(self) -> Path:
        return self.root / "gate.json"

    @property
    def eval_config_file(self) -> Path:
        return self.root / "eval_config.json"

    @property
    def ledger_file(self) -> Path:
        return self.root / "mle-submissions.jsonl"

    @property
    def scores_file(self) -> Path:
        return self.root / "scores.jsonl"

    @property
    def feedback_file(self) -> Path:
        return self.root / "cv_feedback.jsonl"

    @property
    def candidates_dir(self) -> Path:
        return self.root / "mle-candidates"

    @property
    def log_file(self) -> Path:
        return self.root / "evaluator.log"


def prepare_gate_paths(
    competition_paths: CompetitionPaths,
    gate_dir: Path,
    *,
    port: int,
    host: str = "127.0.0.1",
    backend: str = "local",
    colab_session: str | None = None,
    colab_gpu: str | None = None,
    colab_executable: str = "colab",
    colab_auth: str = "adc",
    max_experiment_minutes: int = 20,
    isolation_mode: str = "auto",
    allow_unisolated_eval: bool = True,
    allow_weak_colab_isolation: bool | None = None,
    docker_image: str = "python:3.12-slim",
    enforce_invocation_budget: bool = False,
    budget_session_id: str | None = None,
    exploration_deadline_epoch: float | None = None,
    max_session_cu: float | None = None,
    max_competition_cu: float | None = None,
) -> GatePaths:
    """Create isolated gate control directory strictly outside the AI workspace."""
    resolved_gate = gate_dir.resolve()
    resolved_workspace = competition_paths.workspace.resolve()
    if resolved_gate.is_relative_to(resolved_workspace):
        raise ValueError(
            f"Gate directory {resolved_gate} must be outside workspace {resolved_workspace}."
        )
    if resolved_gate.exists():
        shutil.rmtree(resolved_gate)
    resolved_gate.mkdir(parents=True, exist_ok=True)
    gp = GatePaths(root=resolved_gate)
    gp.candidates_dir.mkdir(parents=True, exist_ok=True)

    key = secrets.token_urlsafe(32)
    gp.control_key_file.write_text(key, encoding="utf-8")
    os.chmod(gp.control_key_file, 0o600)

    url = f"http://{host}:{port}"
    atomic_write_json(
        gp.gate_config_file,
        {
            "url": url,
            "control_key_file": str(gp.control_key_file),
            "ledger_file": str(gp.ledger_file),
            "candidates_dir": str(gp.candidates_dir),
        },
    )
    atomic_write_json(
        gp.eval_config_file,
        {
            "competition_root": str(competition_paths.root.resolve()),
            "ledger_file": str(gp.ledger_file),
            "scores_file": str(gp.scores_file),
            "feedback_file": str(gp.feedback_file),
            "candidates_dir": str(gp.candidates_dir),
            "feedback_mode": "blind",
            "submission_limit": None,
            "backend": backend,
            "colab_session": colab_session,
            "colab_gpu": colab_gpu,
            "colab_executable": colab_executable,
            "colab_auth": colab_auth,
            "timeout_seconds": float(max_experiment_minutes * 60),
            "isolation_mode": isolation_mode,
            "allow_unisolated_eval": allow_unisolated_eval,
            "allow_weak_colab_isolation": (
                allow_unisolated_eval
                if allow_weak_colab_isolation is None
                else allow_weak_colab_isolation
            ),
            "docker_image": docker_image,
            "enforce_invocation_budget": enforce_invocation_budget,
            "budget_session_id": budget_session_id,
            "exploration_deadline_epoch": exploration_deadline_epoch,
            "max_session_cu": max_session_cu,
            "max_competition_cu": max_competition_cu,
        },
    )
    return gp


class KaggleGateState:
    """Base state implementation wrapped by `flame-chase` `_fixed_interrupt.evaluator`.

    IMPORTANT: `self.lock` MUST be a `threading.RLock()` because `evaluator.py` acquires
    `self.lock` around `submit()` and `validate()`, and `submit()` calls `self._score()`
    which calls `self.validate()`.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.lock = threading.RLock()
        self.comp_paths = CompetitionPaths(root=Path(config["competition_root"]))
        self.contract: ValidationContract = load_validation_contract(self.comp_paths)
        self.train_df = pd.read_csv(self.comp_paths.data / self.contract.train_file)
        self.expected_ids = self.train_df[self.contract.id_columns]
        self.y_true = self.train_df[self.contract.target].to_numpy(dtype=float)
        self.event_true = (
            self.train_df[self.contract.event_column].to_numpy(dtype=float)
            if self.contract.event_column
            else None
        )
        self.metric_spec = get_metric(self.contract.metric)
        self.ledger_file = Path(config["ledger_file"])
        self.scores_file = Path(config["scores_file"])
        self.feedback_file = Path(
            config.get("feedback_file", self.scores_file.with_name("cv_feedback.jsonl"))
        )
        self.candidates_dir = Path(config["candidates_dir"])
        self.records: list[dict[str, Any]] = _read_ledger(self.ledger_file)
        self._hashes: set[str] = {str(r["artifact_sha256"]) for r in self.records}

    def validate(self, artifact: Path) -> dict[str, Any]:
        try:
            pred_df = pd.read_csv(artifact)
            validate_prediction_df(
                pred_df,
                self.expected_ids,
                self.contract,
                label="gate candidate OOF",
            )
        except Exception as exc:
            return {"valid": False, "error": str(exc)}
        return {"valid": True, "rows": len(pred_df)}

    def _score(self, artifact: Path) -> dict[str, Any]:
        check = self.validate(artifact)
        if not check["valid"]:
            return check
        pred_df = pd.read_csv(artifact)
        values = validate_prediction_df(
            pred_df,
            self.expected_ids,
            self.contract,
            label="gate candidate OOF",
        )
        score = score_predictions(
            self.metric_spec, self.y_true, values, event_observed=self.event_true
        )
        return {"valid": True, "raw_score": score}

    def _record(self, result: dict[str, Any], artifact_hash: str) -> dict[str, Any]:
        seq = len(self.records) + 1
        return {
            "submission_id": f"sub-{seq:05d}",
            "sequence": seq,
            "artifact_sha256": artifact_hash,
            "raw_score": float(result["raw_score"]),
            "metric": self.contract.metric,
            "direction": self.contract.direction,
            "timestamp": time.time(),
        }

    def _append(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self._hashes.add(str(record["artifact_sha256"]))
        self.ledger_file.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

    def _append_flowbench_score(self, record: dict[str, Any]) -> None:
        self.scores_file.parent.mkdir(parents=True, exist_ok=True)
        with self.scores_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(
                    {
                        "submission_id": record["submission_id"],
                        "metric": record["metric"],
                        "score": record["raw_score"],
                        "artifact_sha256": record["artifact_sha256"],
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            handle.flush()

    def public_record(self, record: dict[str, Any]) -> dict[str, Any]:
        # Keep flame-chase's internal admission ledger blind for review fairness.
        return {
            "submission_id": record["submission_id"],
            "sequence": record["sequence"],
            "status": "accepted",
        }

    def submit(self, artifact: Path, artifact_hash: str) -> dict[str, Any]:
        if artifact_hash in self._hashes:
            raise ValueError("duplicate artifact")
        result = self._score(artifact)
        if not result["valid"]:
            raise ValueError(str(result.get("error", "invalid artifact")))
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifact, self.candidates_dir / f"{artifact_hash}.csv")
        record = self._record(result, artifact_hash)
        self._append(record)
        self._append_flowbench_score(record)
        return self.public_record(record)

    def feedback_history(self) -> list[dict[str, Any]]:
        return read_jsonl(self.feedback_file)

    def _record_feedback(self, entry: dict[str, Any]) -> dict[str, Any]:
        payload = {"timestamp": utc_now_iso(), **entry}
        append_jsonl(self.feedback_file, payload)
        return payload

    def _try_reprovision_colab(
        self,
        *,
        dead_session: str,
        colab_adapter: Any,
        max_session_cu: float | None,
        max_competition_cu: float | None,
        budget_session_id: str | None,
    ) -> str | None:
        """Replace an expired Colab VM once (within existing GPU/CU/stop policies)."""
        import uuid as _uuid

        from kaggle_agent.budget import (
            BudgetState,
            check_persisted_cu_budget,
            estimate_cu_rate,
            load_budget_state,
            recover_orphan_vm_cu,
            update_budget_state,
        )
        from kaggle_agent.state import (
            is_stop_requested,
            load_pipeline_state,
            record_event,
            save_pipeline_state,
        )

        if is_stop_requested(self.comp_paths):
            return None

        # Clear dead session ownership and stop phantom CU accrual immediately.
        recover_orphan_vm_cu(self.comp_paths, clear_ownership=True)
        pstate = load_pipeline_state(self.comp_paths)
        if pstate.owned_colab_session == dead_session:
            pstate.owned_colab_session = None
            save_pipeline_state(self.comp_paths, pstate)

        if max_session_cu is not None and max_competition_cu is not None:
            cu_res = check_persisted_cu_budget(
                self.comp_paths,
                expected_session_id=budget_session_id,
                max_session_cu=float(max_session_cu),
                max_competition_cu=float(max_competition_cu),
            )
            if not cu_res.get("ok", True):
                return None

        persisted_gpu = load_budget_state(self.comp_paths).owned_vm_gpu
        gpu = self.config.get("colab_gpu") or persisted_gpu or "CPU"
        bal_before: float | None = None
        base_rate = 0.0
        try:
            u_before = colab_adapter.usage()
            bal_before = u_before.balance_cu
            base_rate = float(u_before.usage_rate_per_hr or 0.0)
        except Exception:
            pass

        new_session = f"ka-{self.comp_paths.slug[:20]}-{_uuid.uuid4().hex[:6]}"
        colab_adapter.provision(new_session, gpu=gpu, paths=self.comp_paths)

        rate_after: float | None = None
        bal_after: float | None = bal_before
        try:
            u_after = colab_adapter.usage()
            rate_after = u_after.usage_rate_per_hr
            if u_after.balance_cu is not None:
                bal_after = u_after.balance_cu
        except Exception:
            pass
        vm_rate = (
            float(rate_after - base_rate)
            if (rate_after is not None and rate_after > base_rate)
            else estimate_cu_rate(gpu)
        )
        now_ts = time.time()

        def _record(b: BudgetState) -> None:
            b.owned_vm_session = new_session
            b.owned_vm_gpu = gpu
            b.owned_vm_started_at = now_ts
            b.owned_vm_last_accounted_at = now_ts
            b.owned_vm_last_usage_poll_at = now_ts
            b.owned_vm_rate_cu_per_hr = vm_rate
            b.owned_vm_base_rate_cu_per_hr = base_rate
            b.owned_vm_last_balance_cu = bal_after

        update_budget_state(self.comp_paths, _record)
        self.config["colab_session"] = new_session
        record_event(
            self.comp_paths,
            "colab.reprovisioned",
            details={"old_session": dead_session, "new_session": new_session, "gpu": gpu},
        )
        return new_session

    def evaluate_and_submit(
        self,
        script_path: Path,
        *,
        script_name: str = "train.py",
        hypothesis: str | None = None,
        change_summary: str | None = None,
    ) -> dict[str, Any]:
        """Run isolated evaluation (Local or reused Colab VM), log MLflow, admit OOF, return CV."""
        from kaggle_agent.adapters.colab import ColabAdapter
        from kaggle_agent.adapters.tracking import MLflowTracker
        from kaggle_agent.budget import (
            BudgetExceededError,
            check_persisted_cu_budget,
            load_budget_state,
        )
        from kaggle_agent.evaluation.contract import sha256_file
        from kaggle_agent.evaluation.runner import DuplicateExperimentError, LocalEvaluator
        from kaggle_agent.state import is_stop_requested, record_event

        if is_stop_requested(self.comp_paths):
            raise OverflowError("pipeline stop requested")

        status = self.turn_status()  # type: ignore[attr-defined]
        if status.get("closed") or status.get("exhausted"):
            raise OverflowError("turn closed or submission limit reached")

        # Compute the tightest remaining deadline across experiment cap, outer exploration
        # deadline, and active turn deadline BEFORE starting any training or Colab transfer.
        now_epoch = time.time()
        cap_candidates = [float(self.config.get("timeout_seconds", 1200.0))]
        exp_dl = self.config.get("exploration_deadline_epoch")
        if isinstance(exp_dl, (int, float)):
            cap_candidates.append(float(exp_dl) - now_epoch)
        turn_dl = status.get("deadline_epoch")
        if isinstance(turn_dl, (int, float)):
            cap_candidates.append(float(turn_dl) - now_epoch)
        effective_timeout = min(cap_candidates)
        if effective_timeout <= 0.0:
            self._record_feedback(
                {
                    "status": "deadline_exceeded",
                    "script_name": script_name,
                    "error": "No remaining exploration time for a new experiment.",
                }
            )
            raise OverflowError("exploration_deadline_exceeded")

        backend = self.config.get("backend", "local")
        colab_session = self.config.get("colab_session")
        budget_session_id = self.config.get("budget_session_id")
        max_session_cu = self.config.get("max_session_cu")
        max_competition_cu = self.config.get("max_competition_cu")
        colab_adapter = None
        if backend == "colab" and colab_session:
            colab_adapter = ColabAdapter(
                executable=self.config.get("colab_executable", "colab"),
                auth=self.config.get("colab_auth", "adc"),
                timeout_seconds=effective_timeout,
            )
            # Check CU budget before EVERY experiment (throttle live `colab usage` to >=60s).
            if max_session_cu is not None and max_competition_cu is not None:
                persisted = load_budget_state(self.comp_paths)
                last_poll = persisted.owned_vm_last_usage_poll_at or 0.0
                cur_bal: float | None = None
                cur_rate: float | None = None
                polled = False
                if (now_epoch - last_poll) >= 60.0:
                    try:
                        usage = colab_adapter.usage()
                        cur_bal = usage.balance_cu
                        cur_rate = usage.usage_rate_per_hr
                        polled = True
                    except Exception:
                        pass
                cu_res = check_persisted_cu_budget(
                    self.comp_paths,
                    expected_session_id=budget_session_id,
                    max_session_cu=float(max_session_cu),
                    max_competition_cu=float(max_competition_cu),
                    current_balance=cur_bal,
                    current_total_rate=cur_rate,
                    polled_live=polled,
                    now_epoch=now_epoch,
                )
                if not cu_res.get("ok", True):
                    reason = str(cu_res.get("reason", "CU budget exceeded."))
                    self._record_feedback(
                        {
                            "status": "budget_exceeded",
                            "script_name": script_name,
                            "error": reason,
                        }
                    )
                    raise OverflowError(reason)

        max_deadline_monotonic = time.monotonic() + effective_timeout
        evaluator = LocalEvaluator(
            self.comp_paths,
            timeout_seconds=effective_timeout,
            colab_adapter=colab_adapter,
            colab_session=colab_session if colab_adapter is not None else None,
            isolation_mode=self.config.get("isolation_mode", "auto"),
            allow_unisolated_eval=bool(self.config.get("allow_unisolated_eval", True)),
            allow_weak_colab_isolation=bool(
                self.config.get(
                    "allow_weak_colab_isolation",
                    self.config.get("allow_unisolated_eval", True),
                )
            ),
            docker_image=self.config.get("docker_image", "python:3.12-slim"),
            max_session_cu=float(max_session_cu) if max_session_cu is not None else None,
            max_competition_cu=(
                float(max_competition_cu) if max_competition_cu is not None else None
            ),
            budget_session_id=budget_session_id,
        )
        try:
            eval_result = evaluator.run_experiment(
                script_path,
                hypothesis=hypothesis or f"gate-submitted:{script_name}",
                change_summary=change_summary,
                max_deadline_monotonic=max_deadline_monotonic,
                display_script_name=script_name,
            )
        except DuplicateExperimentError as exc:
            self._record_feedback(
                {
                    "status": "duplicate",
                    "script_name": script_name,
                    "existing_experiment_id": exc.existing_run.experiment_id,
                    "existing_cv_score": exc.existing_run.score,
                    "fingerprint": exc.fingerprint,
                    "error": str(exc),
                }
            )
            record_event(
                self.comp_paths,
                "gate.rejected",
                details={
                    "reason": "duplicate_fingerprint",
                    "existing_experiment_id": exc.existing_run.experiment_id,
                },
            )
            raise ValueError(str(exc)) from exc
        except BudgetExceededError as exc:
            self._record_feedback(
                {
                    "status": "budget_exceeded",
                    "script_name": script_name,
                    "error": str(exc)[:500],
                }
            )
            raise OverflowError(str(exc)) from exc
        except Exception as exc:
            from kaggle_agent.adapters.colab import is_session_not_found_error

            reprovisioned = False
            if (
                colab_adapter is not None
                and colab_session
                and is_session_not_found_error(exc)
                and (max_deadline_monotonic - time.monotonic()) >= 60.0
                and not is_stop_requested(self.comp_paths)
            ):
                try:
                    new_session = self._try_reprovision_colab(
                        dead_session=colab_session,
                        colab_adapter=colab_adapter,
                        max_session_cu=(
                            float(max_session_cu) if max_session_cu is not None else None
                        ),
                        max_competition_cu=(
                            float(max_competition_cu) if max_competition_cu is not None else None
                        ),
                        budget_session_id=budget_session_id,
                    )
                    if new_session is not None:
                        reprovisioned = True
                        retry_rem = max(0.0, max_deadline_monotonic - time.monotonic())
                        retry_eval = LocalEvaluator(
                            self.comp_paths,
                            timeout_seconds=retry_rem,
                            colab_adapter=colab_adapter,
                            colab_session=new_session,
                            isolation_mode=self.config.get("isolation_mode", "auto"),
                            allow_unisolated_eval=bool(
                                self.config.get("allow_unisolated_eval", True)
                            ),
                            allow_weak_colab_isolation=bool(
                                self.config.get(
                                    "allow_weak_colab_isolation",
                                    self.config.get("allow_unisolated_eval", True),
                                )
                            ),
                            docker_image=self.config.get("docker_image", "python:3.12-slim"),
                            max_session_cu=(
                                float(max_session_cu) if max_session_cu is not None else None
                            ),
                            max_competition_cu=(
                                float(max_competition_cu)
                                if max_competition_cu is not None
                                else None
                            ),
                            budget_session_id=budget_session_id,
                        )
                        eval_result = retry_eval.run_experiment(
                            script_path,
                            hypothesis=hypothesis or f"gate-submitted:{script_name}",
                            change_summary=change_summary,
                            max_deadline_monotonic=max_deadline_monotonic,
                            display_script_name=script_name,
                        )
                except Exception as retry_exc:
                    exc = retry_exc
                    reprovisioned = False
            if not reprovisioned:
                self._record_feedback(
                    {
                        "status": "failed",
                        "script_name": script_name,
                        "error": str(exc)[:500],
                    }
                )
                raise

        oof_path = self.comp_paths.sessions / "evaluations" / eval_result.experiment_id / "oof.csv"
        oof_hash = sha256_file(oof_path)
        tracker = MLflowTracker(self.comp_paths) if self.comp_paths.mlflow_db.is_file() else None
        try:
            with self.lock:
                pub = self.submit(oof_path, oof_hash)
        except Exception as exc:
            if tracker is not None and eval_result.mlflow_run_id:
                try:
                    tracker.set_run_tag(
                        eval_result.mlflow_run_id, "kaggle_agent.gate_status", "rejected"
                    )
                    tracker.set_run_tag(
                        eval_result.mlflow_run_id, "kaggle_agent.gate_reason", str(exc)[:200]
                    )
                except Exception:
                    pass
            record_event(
                self.comp_paths,
                "gate.rejected",
                experiment_id=eval_result.experiment_id,
                details={"reason": str(exc)[:300]},
            )
            self._record_feedback(
                {
                    "experiment_id": eval_result.experiment_id,
                    "status": "rejected",
                    "cv_score": eval_result.score,
                    "error": str(exc)[:500],
                }
            )
            raise

        if tracker is not None and eval_result.mlflow_run_id:
            try:
                tracker.set_run_tag(
                    eval_result.mlflow_run_id, "kaggle_agent.gate_status", "accepted"
                )
            except Exception:
                pass
        record_event(
            self.comp_paths,
            "gate.accepted",
            experiment_id=eval_result.experiment_id,
            details={"submission_id": pub.get("submission_id")},
        )
        feedback = {
            "experiment_id": eval_result.experiment_id,
            "status": "accepted",
            "submission_id": pub.get("submission_id"),
            "metric": eval_result.metric,
            "direction": eval_result.direction,
            "cv_score": eval_result.score,
            "fold_scores": eval_result.fold_scores,
            "fold_std": eval_result.fold_std,
            "best_score_before": eval_result.best_score_before,
            "best_score_after": eval_result.best_score_after,
            "delta_from_best": eval_result.delta_from_best,
            "improved": eval_result.improved,
            "duration_seconds": eval_result.duration_seconds,
            "isolation_level": eval_result.isolation_level,
            "backend": eval_result.backend,
            "colab_session": eval_result.colab_session,
        }
        self._record_feedback(feedback)
        return feedback


def create_base_module_file(eval_config_file: Path, dest_file: Path) -> Path:
    """Write a minimal Python module loaded via `--base` by `_fixed_interrupt.evaluator`."""
    content = f'''"""Generated base module for flame-chase _fixed_interrupt.evaluator."""
import json
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from kaggle_agent.budget import try_consume_persisted_invocation
from kaggle_agent.evaluation.gate import KaggleGateState as State
from kaggle_agent.state import is_stop_requested

_CONFIG = json.loads(Path({str(eval_config_file.resolve())!r}).read_text(encoding="utf-8"))
_CANDIDATES_DIR = Path(_CONFIG["candidates_dir"])
_STATE = None
_ENFORCE_BUDGET = bool(_CONFIG.get("enforce_invocation_budget", False))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[gate] {{fmt % args}}", flush=True)

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(int(code))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            self._send(HTTPStatus.OK, {{"ok": True}})
            return
        if self.path == "/feedback":
            self._send(HTTPStatus.OK, {{"experiments": _STATE.feedback_history()}})
            return
        self._send(HTTPStatus.NOT_FOUND, {{"error": "not_found"}})

    def do_POST(self):
        if self.path == "/submit":
            # Prevent un-evaluated forged OOF CSVs from entering the fixed-k ledger.
            self._send(
                HTTPStatus.FORBIDDEN,
                {{"error": "direct_submit_disabled_use_evaluate"}},
            )
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 100 * 1024 * 1024:
            self._send(HTTPStatus.BAD_REQUEST, {{"error": "invalid_content_length"}})
            return
        data = self.rfile.read(length)
        suffix = ".py" if self.path == "/evaluate" else ".csv"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp = Path(tf.name)
        try:
            if self.path == "/validate":
                res = _STATE.validate(tmp)
                code = HTTPStatus.OK if res["valid"] else HTTPStatus.BAD_REQUEST
                self._send(code, res)
            elif self.path == "/evaluate":
                script_name = self.headers.get("X-Script-Name", "train.py")
                hypothesis = self.headers.get("X-Hypothesis")
                change_summary = self.headers.get("X-Change-Summary")
                res = _STATE.evaluate_and_submit(
                    tmp,
                    script_name=script_name,
                    hypothesis=hypothesis,
                    change_summary=change_summary,
                )
                self._send(HTTPStatus.OK, res)
            else:
                self._send(HTTPStatus.NOT_FOUND, {{"error": "not_found"}})
        except (ValueError, OverflowError) as exc:
            self._send(HTTPStatus.CONFLICT, {{"error": str(exc)}})
        except Exception as exc:
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {{"error": str(exc)[:1000]}})
        finally:
            tmp.unlink(missing_ok=True)
'''
    dest_file.write_text(content, encoding="utf-8")
    return dest_file


def create_gate_launcher_file(dest_file: Path) -> Path:
    """Write a minimal launcher wrapping `_fixed_interrupt.evaluator.guarded_types`.

    Intercepts `State.open_turn` to enforce stop requests and persisted AI invocation budgets
    before any agent turn can be opened, without forking `flame-chase`.
    """
    content = '''"""Launcher wrapping flame-chase evaluator with stop & budget enforcement."""
import argparse
import importlib.util
from http.server import ThreadingHTTPServer
from pathlib import Path

from _fixed_interrupt.evaluator import guarded_types
from kaggle_agent.budget import (
    load_budget_state,
    save_budget_state,
    try_consume_persisted_invocation,
)
from kaggle_agent.state import is_stop_requested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("submit3_native_evaluator", args.base)
    if spec is None or spec.loader is None:
        raise ValueError("native evaluator module unavailable")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    key = args.key_file.read_text(encoding="utf-8").strip()
    if len(key) < 32:
        raise ValueError("control key too short")

    state_type, handler = guarded_types(base, args.control, key)
    orig_open_turn = state_type.open_turn

    def guarded_open_turn(self, turn_id, limit, deadline):
        with self.lock:
            # Idempotent retry of an already-opened turn must not double-charge.
            if any(t["id"] == turn_id for t in self.turns):
                return orig_open_turn(self, turn_id, limit, deadline)
            if is_stop_requested(self.comp_paths):
                raise ValueError("pipeline_stop_requested")
            charged = False
            if getattr(base, "_ENFORCE_BUDGET", False):
                role = "hma_review_turn" if limit == 0 else "hma_turn"
                ok, info = try_consume_persisted_invocation(
                    self.comp_paths,
                    role=role,
                    count=1,
                    expected_session_id=base._CONFIG.get("budget_session_id"),
                )
                if not ok:
                    err = info.get("error") or "agent_invocation_budget_exceeded"
                    raise ValueError(
                        f"{err}: used={info.get('used')}, limit={info.get('limit')}"
                    )
                charged = True
            try:
                return orig_open_turn(self, turn_id, limit, deadline)
            except Exception:
                if charged:
                    from kaggle_agent.budget import update_budget_state

                    def _refund(persisted):
                        expected = base._CONFIG.get("budget_session_id")
                        if expected is None or persisted.active_session_id == expected:
                            persisted.active_session_invocations = max(
                                0, persisted.active_session_invocations - 1
                            )
                            persisted.competition_agent_invocations = max(
                                0, persisted.competition_agent_invocations - 1
                            )

                    update_budget_state(self.comp_paths, _refund)
                raise

    state_type.open_turn = guarded_open_turn
    base._STATE = state_type(base._CONFIG)
    ThreadingHTTPServer((args.host, args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
'''
    dest_file.write_text(content, encoding="utf-8")
    return dest_file


class GateServer:
    """Context manager running `flame-chase`'s `_fixed_interrupt.evaluator` on localhost."""

    def __init__(
        self,
        *,
        flame_chase_path: Path,
        gate_paths: GatePaths,
        host: str = "127.0.0.1",
        port: int,
        python_executable: str | None = None,
    ) -> None:
        self.flame_chase_path = flame_chase_path.resolve()
        self.gate_paths = gate_paths
        self.host = host
        self.port = port
        self.python_executable = python_executable or sys.executable
        self._proc: subprocess.Popen[str] | None = None
        self._log_handle: Any = None
        self._base_module_path = gate_paths.root / "gate_base.py"
        self._launcher_path = gate_paths.root / "gate_launcher.py"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> GateServer:
        if not (self.flame_chase_path / "_fixed_interrupt" / "evaluator.py").is_file():
            raise FileNotFoundError(
                f"flame-chase _fixed_interrupt/evaluator.py not found under {self.flame_chase_path}"
            )
        create_base_module_file(self.gate_paths.eval_config_file, self._base_module_path)
        create_gate_launcher_file(self._launcher_path)
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{self.flame_chase_path}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(self.flame_chase_path)
        )
        self._log_handle = self.gate_paths.log_file.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [
                self.python_executable,
                str(self._launcher_path),
                "--base",
                str(self._base_module_path),
                "--control",
                str(self.gate_paths.turns_file),
                "--key-file",
                str(self.gate_paths.control_key_file),
                "--host",
                self.host,
                "--port",
                str(self.port),
            ],
            env=env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._wait_ready()
        return self

    def _wait_ready(self, timeout_seconds: float = 15.0) -> None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                log_text = self.gate_paths.log_file.read_text(encoding="utf-8", errors="replace")
                raise GateError(
                    f"Gate server exited prematurely (rc={self._proc.returncode}): "
                    f"{log_text[-1000:]}"
                )
            try:
                with urllib.request.urlopen(f"{self.url}/healthz", timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except OSError:
                time.sleep(0.15)
        raise GateError(f"Gate server did not become ready within {timeout_seconds}s.")

    def control_call(self, operation: str, payload: dict[str, Any], timeout: float = 5.0) -> dict:
        key = self.gate_paths.control_key_file.read_text(encoding="utf-8").strip()
        req = urllib.request.Request(
            f"{self.url}/turn/{operation}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Control-Key": key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def __exit__(self, *_: object) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
            self._proc = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


def submit_to_gate_route(route_file: Path, artifact_path: Path, timeout: float = 60.0) -> dict:
    """Submit a validated prediction CSV to the active gate turn using `route.json`."""
    return _post_file_to_gate_route(
        route_file=route_file,
        endpoint="/submit",
        file_path=artifact_path,
        content_type="text/csv",
        timeout=timeout,
    )


def evaluate_script_via_gate_route(
    route_file: Path,
    script_path: Path,
    *,
    hypothesis: str | None = None,
    change_summary: str | None = None,
    timeout: float = 1200.0,
) -> dict:
    """Send a training script to the trusted gate's `/evaluate` endpoint using `route.json`."""
    headers = {"X-Script-Name": script_path.name}
    if hypothesis:
        headers["X-Hypothesis"] = hypothesis[:200]
    if change_summary:
        headers["X-Change-Summary"] = change_summary[:200]
    return _post_file_to_gate_route(
        route_file=route_file,
        endpoint="/evaluate",
        file_path=script_path,
        content_type="text/x-python",
        extra_headers=headers,
        timeout=timeout,
    )


def fetch_feedback_via_gate_route(route_file: Path, timeout: float = 15.0) -> dict:
    """Fetch trusted CV feedback history from the gate's `GET /feedback` endpoint."""
    if not route_file.is_file():
        raise FileNotFoundError(f"Gate route file not found: {route_file}")
    route = json.loads(route_file.read_text(encoding="utf-8"))
    url = urlsplit(route["url"])
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        conn.request("GET", "/feedback", headers={"X-Turn-Token": route["token"]})
        response = conn.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        payload = json.loads(raw.decode("utf-8"))
        if not (200 <= response.status < 300):
            raise GateError(f"Gate feedback request failed ({response.status}): {payload}")
        return payload
    finally:
        conn.close()


def _post_file_to_gate_route(
    *,
    route_file: Path,
    endpoint: str,
    file_path: Path,
    content_type: str,
    extra_headers: dict[str, str] | None = None,
    timeout: float,
) -> dict:
    if not route_file.is_file():
        raise FileNotFoundError(f"Gate route file not found: {route_file}")
    if file_path.is_symlink() or not file_path.is_file():
        raise ValueError(f"Artifact must be a regular file: {file_path}")

    route = json.loads(route_file.read_text(encoding="utf-8"))
    url = urlsplit(route["url"])
    data = file_path.read_bytes()
    headers = {
        "Content-Type": content_type,
        "Content-Length": str(len(data)),
        "X-Turn-Token": route["token"],
    }
    if extra_headers:
        headers.update(extra_headers)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        conn.request("POST", endpoint, body=data, headers=headers)
        response = conn.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise GateError("Gate response exceeded 4 MiB limit.")
        payload = json.loads(raw.decode("utf-8"))
        if not (200 <= response.status < 300):
            raise GateError(f"Gate rejected request ({response.status}): {payload}")
        return payload
    finally:
        conn.close()
