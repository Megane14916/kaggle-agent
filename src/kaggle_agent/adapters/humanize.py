"""Adapter around Humanize (`hmz`) running `humanfia/flame-chase` fixed-k alternation."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.budget import SessionBudgetTracker
from kaggle_agent.config import AgentProfileConfig
from kaggle_agent.state import atomic_write_json, get_process_start_time

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class HumanizeError(RuntimeError):
    """Raised when `hmz` fails, refuses a flow check, or violates model guardrails."""


class ModelPolicyViolationError(HumanizeError):
    """Raised when an actual invoked model does not match the pinned allowed models."""


def format_agy_agent_spec(model_slug: str) -> str:
    """Format an explicit `agy` agent spec for `hmz` (appends `:auto` to avoid duplicate flag)."""
    cleaned = model_slug.strip()
    if not cleaned:
        raise ValueError("Model slug must not be empty.")
    if ":" in cleaned:
        raise ValueError(f"Pass the bare agy model slug without ':effort' (got {model_slug!r}).")
    return f"agy/{cleaned}:auto"


def parse_hmz_ndjson(ndjson_text: str) -> dict[str, Any]:
    """Summarize observed models, distinct session IDs, and event count from `hmz exec --json`."""
    models_seen: set[str] = set()
    sessions_seen: list[str] = []
    session_set: set[str] = set()
    event_count = 0
    for line in ndjson_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        event = json.loads(stripped)
        if not isinstance(event, dict):
            continue
        event_count += 1
        model = event.get("model")
        if isinstance(model, str) and model:
            models_seen.add(model)
        session = event.get("session")
        if isinstance(session, str) and session and session not in session_set:
            session_set.add(session)
            sessions_seen.append(session)
    return {
        "event_count": event_count,
        "models_seen": sorted(models_seen),
        "sessions_seen": sessions_seen,
    }


def verify_models_allowed(models_seen: list[str], allowed_models: set[str]) -> None:
    unexpected = [m for m in models_seen if m not in allowed_models]
    if unexpected:
        raise ModelPolicyViolationError(
            f"Observed disallowed model(s) {unexpected}; allowed={sorted(allowed_models)}."
        )


def _default_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, **kwargs)


def _run_managed_process(
    argv: list[str],
    *,
    cwd: Path,
    timeout: float,
    pid_file: Path | None,
    run_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Spawn `hmz` in its own process group so `stop` can terminate the entire tree."""
    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(argv, **kwargs)
    if pid_file is not None:
        atomic_write_json(
            pid_file,
            {
                "pid": proc.pid,
                "pgid": proc.pid,
                "start_time": get_process_start_time(proc.pid),
                "run_id": run_id,
            },
        )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout=stdout, stderr=stderr)
    except subprocess.TimeoutExpired:
        terminate_process_group(proc.pid, expected_start_time=get_process_start_time(proc.pid))
        stdout, stderr = proc.communicate(timeout=10.0)
        return subprocess.CompletedProcess(argv, 124, stdout=stdout, stderr=stderr)
    except BaseException:
        terminate_process_group(proc.pid, expected_start_time=get_process_start_time(proc.pid))
        try:
            proc.communicate(timeout=5.0)
        except Exception:
            pass
        raise
    finally:
        if pid_file is not None:
            pid_file.unlink(missing_ok=True)


def terminate_process_group(
    pid: int,
    *,
    grace_seconds: float = 5.0,
    expected_start_time: str | None = None,
) -> bool:
    """Send SIGTERM then SIGKILL to a process group after guarding against PID reuse."""
    if pid <= 0:
        return False
    if expected_start_time is not None:
        actual_start = get_process_start_time(pid)
        if actual_start is None or actual_start != expected_start_time:
            return False
    try:
        if os.name == "posix":
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    if os.name == "posix":
        import time

        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.1)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return True


@dataclass(frozen=True)
class FixedKRunResult:
    exit_code: int
    status: str
    accepted: int
    turns: int
    selected_submission_id: str | None
    models_seen: list[str]
    sessions_seen: list[str]
    turn_rows: list[dict[str, Any]]
    review: dict[str, Any] | None


@dataclass
class HumanizeAdapter:
    """Invokes pinned `hmz` via `uvx --python '>=3.13' hmz==<ver>` without forking OSS."""

    flame_chase_path: Path
    uvx_executable: str = "uvx"
    hmz_version: str | None = "0.4.5"
    python_constraint: str = ">=3.13"
    runner: CommandRunner | None = None

    def _base_cmd(self) -> list[str]:
        pkg = f"hmz=={self.hmz_version}" if self.hmz_version else "hmz"
        return [self.uvx_executable, "--python", self.python_constraint, pkg]

    def _flow_ref(self) -> str:
        return f"{self.flame_chase_path.resolve()}:flame_chase"

    def build_fixed_k_args(
        self,
        *,
        first_model: str,
        second_model: str,
        gate_config_file: Path,
        run_dir: Path,
        max_valid_submissions_per_session: int,
        active_time_limit_seconds: float,
        review_reserve_seconds: float,
        review_turn_seconds: float,
        finalize_reserve_seconds: float,
        cleanup_reserve_seconds: float,
        rest_seconds: float = 1.0,
        poll_seconds: float = 0.5,
        budget_duration_seconds: int | None = None,
    ) -> list[str]:
        if max_valid_submissions_per_session < 1:
            raise ValueError("max_valid_submissions_per_session must be >= 1.")
        budget_secs = budget_duration_seconds or int(active_time_limit_seconds + 40)
        return [
            "-a",
            f"first_chaser={format_agy_agent_spec(first_model)}",
            "-a",
            f"second_chaser={format_agy_agent_spec(second_model)}",
            "-p",
            "interrupt_mode=fixed_k",
            "-p",
            f"gate_config={gate_config_file.resolve()}",
            "-p",
            f"run_dir={run_dir.resolve()}",
            "-p",
            f"max_valid_submissions_per_session={max_valid_submissions_per_session}",
            "-p",
            f"active_time_limit_seconds={int(active_time_limit_seconds)}",
            "-p",
            f"review_reserve_seconds={int(review_reserve_seconds)}",
            "-p",
            f"review_turn_seconds={int(review_turn_seconds)}",
            "-p",
            f"finalize_reserve_seconds={int(finalize_reserve_seconds)}",
            "-p",
            f"cleanup_reserve_seconds={int(cleanup_reserve_seconds)}",
            "-p",
            f"rest_seconds={rest_seconds}",
            "-p",
            f"poll_seconds={poll_seconds}",
            "-p",
            f"budget.duration={budget_secs}s",
            "--backup",
            "none",
        ]

    def check_fixed_k(
        self,
        *,
        workspace: Path,
        flow_args: list[str],
        timeout_seconds: float = 60.0,
    ) -> dict[str, Any]:
        run_fn = self.runner or _default_runner
        argv = [
            *self._base_cmd(),
            "flows",
            "check",
            self._flow_ref(),
            "-w",
            str(workspace.resolve()),
            *flow_args,
            "--json",
        ]
        proc = run_fn(argv, timeout=timeout_seconds)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise HumanizeError(f"`hmz flows check` failed (rc={proc.returncode}): {detail}")
        return json.loads(proc.stdout)

    def run_fixed_k(
        self,
        *,
        workspace: Path,
        task_prompt: str,
        first_model: str,
        second_model: str,
        gate_config_file: Path,
        run_dir: Path,
        logs_dir: Path,
        max_valid_submissions_per_session: int,
        active_time_limit_seconds: float,
        review_reserve_seconds: float,
        review_turn_seconds: float,
        finalize_reserve_seconds: float,
        cleanup_reserve_seconds: float,
        rest_seconds: float = 1.0,
        poll_seconds: float = 0.5,
        profile: AgentProfileConfig | None = None,
        test_profile: AgentProfileConfig | None = None,
        budget: SessionBudgetTracker | None = None,
        pid_file: Path | None = None,
        run_id: str | None = None,
        max_expected_turns: int = 2,
        gate_enforced_budget: bool = False,
    ) -> FixedKRunResult:
        active_profile = profile or test_profile
        if active_profile is not None:
            if active_profile.allow_model_fallback:
                raise ModelPolicyViolationError("Active profile forbids model fallback.")
            allowed = active_profile.allowed_agy_models
            verify_models_allowed([first_model, second_model], allowed)
            max_secs = active_profile.max_duration_minutes * 60
            if active_time_limit_seconds > max_secs:
                raise HumanizeError(
                    f"active_time_limit_seconds ({active_time_limit_seconds}) exceeds "
                    f"profile limit ({max_secs}s)."
                )
        else:
            allowed = {first_model, second_model}

        # When GateServer enforces POST /turn/open directly, each turn is charged atomically
        # at the boundary. Otherwise, reserve conservatively upfront without blind refunds.
        reserved = max(1, max_expected_turns)
        if budget is not None and not gate_enforced_budget:
            budget.reserve_agent_invocations(reserved, role="hma_fixed_k")

        # Clamp budget.duration to active_time_limit_seconds + minimal cleanup margin,
        # capped strictly by remaining unified wall-clock deadline when a budget is attached.
        budget_secs = int(active_time_limit_seconds + 20)
        if budget is not None:
            budget_secs = min(budget_secs, max(1, int(budget.remaining_total_seconds)))

        flow_args = self.build_fixed_k_args(
            first_model=first_model,
            second_model=second_model,
            gate_config_file=gate_config_file,
            run_dir=run_dir,
            max_valid_submissions_per_session=max_valid_submissions_per_session,
            active_time_limit_seconds=active_time_limit_seconds,
            review_reserve_seconds=review_reserve_seconds,
            review_turn_seconds=review_turn_seconds,
            finalize_reserve_seconds=finalize_reserve_seconds,
            cleanup_reserve_seconds=cleanup_reserve_seconds,
            rest_seconds=rest_seconds,
            poll_seconds=poll_seconds,
            budget_duration_seconds=budget_secs,
        )
        # Validate configuration before spawning any agent session.
        self.check_fixed_k(workspace=workspace, flow_args=flow_args)

        argv = [
            *self._base_cmd(),
            "exec",
            "-f",
            self._flow_ref(),
            *flow_args,
            "--json",
            task_prompt,
        ]
        timeout_seconds = (
            min(active_time_limit_seconds + 60.0, max(1.0, budget.remaining_total_seconds))
            if budget is not None
            else active_time_limit_seconds + 60.0
        )
        if self.runner is not None:
            proc = self.runner(argv, cwd=str(workspace.resolve()), timeout=timeout_seconds)
        else:
            proc = _run_managed_process(
                argv,
                cwd=workspace.resolve(),
                timeout=timeout_seconds,
                pid_file=pid_file,
                run_id=run_id,
            )

        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / "hmz_exec.ndjson").write_text(proc.stdout or "", encoding="utf-8")
        (logs_dir / "hmz_exec.stderr").write_text(proc.stderr or "", encoding="utf-8")

        summary = parse_hmz_ndjson(proc.stdout or "")
        verify_models_allowed(summary["models_seen"], allowed)

        result_data: dict[str, Any] = {}
        turns_data: list[dict[str, Any]] = []
        review_data: dict[str, Any] | None = None
        if (run_dir / "result.json").is_file():
            result_data = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        if (run_dir / "turns.json").is_file():
            turns_data = json.loads((run_dir / "turns.json").read_text(encoding="utf-8"))
        if (run_dir / "review.json").is_file():
            review_data = json.loads((run_dir / "review.json").read_text(encoding="utf-8"))

        # Never refund unused budget based on potentially incomplete NDJSON logs!
        # Sync externally charged turns when GateServer enforces /turn/open; otherwise
        # charge any observed overage and let BudgetExceededError propagate.
        if budget is not None:
            if gate_enforced_budget:
                budget.sync_invocations_from_persisted()
            else:
                actual_invocations = max(len(summary["sessions_seen"]), len(turns_data))
                if actual_invocations > reserved:
                    budget.reserve_agent_invocations(
                        actual_invocations - reserved, role="hma_fixed_k_overage"
                    )

        raw_status = str(result_data.get("status", ""))
        if proc.returncode != 0:
            status = "failed"
        elif not raw_status:
            status = "failed"
        else:
            status = raw_status

        return FixedKRunResult(
            exit_code=proc.returncode,
            status=status,
            accepted=int(result_data.get("accepted", 0)),
            turns=int(result_data.get("turns", len(turns_data))),
            selected_submission_id=result_data.get("selected_submission_id"),
            models_seen=summary["models_seen"],
            sessions_seen=summary["sessions_seen"],
            turn_rows=turns_data,
            review=review_data,
        )
