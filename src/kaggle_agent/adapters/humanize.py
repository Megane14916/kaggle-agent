"""Adapter around Humanize (`hmz`) running `humanfia/flame-chase` fixed-k alternation."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.config import TestProfileConfig

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class HumanizeError(RuntimeError):
    """Raised when `hmz` fails, refuses a flow check, or violates model guardrails."""


class ModelPolicyViolationError(HumanizeError):
    """Raised when an actual invoked model does not match the pinned allowed models."""


def format_agy_agent_spec(model_slug: str) -> str:
    """Format an explicit `agy` agent spec for `hmz`.

    Antigravity CLI encodes thinking levels inside model slugs (e.g. `gemini-4-hydrogen-low`)
    and rejects a duplicate `--effort` flag, so `:auto` tells `hmz` not to append `--effort`.
    """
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
    """Invokes `hmz` via `uvx --python '>=3.13' hmz` without forking `humanize` or `flame-chase`."""

    flame_chase_path: Path
    uvx_executable: str = "uvx"
    python_constraint: str = ">=3.13"
    runner: CommandRunner = _default_runner

    def _base_cmd(self) -> list[str]:
        return [self.uvx_executable, "--python", self.python_constraint, "hmz"]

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
        proc = self.runner(argv, timeout=timeout_seconds)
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
        test_profile: TestProfileConfig | None = None,
    ) -> FixedKRunResult:
        if test_profile is not None:
            if test_profile.allow_model_fallback:
                raise ModelPolicyViolationError("test profile forbids model fallback.")
            allowed = {test_profile.agy_model, test_profile.agy_secondary_model}
            verify_models_allowed([first_model, second_model], allowed)
            max_secs = test_profile.max_duration_minutes * 60
            if active_time_limit_seconds > max_secs:
                raise HumanizeError(
                    f"active_time_limit_seconds ({active_time_limit_seconds}) exceeds "
                    f"test profile limit ({max_secs}s)."
                )
        else:
            allowed = {first_model, second_model}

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
        )
        # Validate configuration before spending any agent invocations.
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
        timeout_seconds = active_time_limit_seconds + 120.0
        proc = self.runner(argv, cwd=str(workspace.resolve()), timeout=timeout_seconds)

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

        return FixedKRunResult(
            exit_code=proc.returncode,
            status=str(result_data.get("status", "failed" if proc.returncode != 0 else "unknown")),
            accepted=int(result_data.get("accepted", 0)),
            turns=int(result_data.get("turns", len(turns_data))),
            selected_submission_id=result_data.get("selected_submission_id"),
            models_seen=summary["models_seen"],
            sessions_seen=summary["sessions_seen"],
            turn_rows=turns_data,
            review=review_data,
        )
