"""Headless Antigravity CLI (`agy`) adapter with strict model pinning and pre-flight checks."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.budget import SessionBudgetTracker
from kaggle_agent.config import AgentProfileConfig

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class AntigravityError(RuntimeError):
    """Raised when headless `agy` execution fails or violates output/model policies."""


@dataclass(frozen=True)
class AntigravityResponse:
    conversation_id: str | None
    status: str
    response_text: str
    structured_output: dict[str, Any] | None
    duration_seconds: float | None
    usage: dict[str, Any]
    requested_model: str


def _default_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, **kwargs)


@dataclass
class AntigravityAdapter:
    """Invokes the pre-installed, user-authenticated `agy` CLI in print/headless mode."""

    executable: str = "agy"
    runner: CommandRunner = _default_runner

    def ensure_available(self) -> str:
        resolved = shutil.which(self.executable)
        if resolved is None:
            raise AntigravityError(f"Antigravity CLI {self.executable!r} was not found on PATH.")
        return resolved

    def list_models(self, *, timeout_seconds: float = 30.0) -> set[str]:
        """Parse available model slugs from `agy models`."""
        proc = self.runner([self.executable, "models"], timeout=timeout_seconds)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "")[:300]
            raise AntigravityError(f"`agy models` failed (exit {proc.returncode}): {detail}")
        models: set[str] = set()
        for line in (proc.stdout or "").splitlines():
            cols = line.strip().split()
            if len(cols) >= 2 and not cols[0].startswith("Fetching"):
                models.add(cols[0])
        return models

    def run_headless(
        self,
        prompt: str,
        *,
        model: str,
        cwd: Path | None = None,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 90.0,
        sandbox: bool = True,
        profile: AgentProfileConfig | None = None,
        test_profile: AgentProfileConfig | None = None,
        budget: SessionBudgetTracker | None = None,
        role: str = "headless",
        verify_model_available: bool = False,
    ) -> AntigravityResponse:
        active_profile = profile or test_profile
        cleaned_model = model.strip()
        if not cleaned_model:
            raise AntigravityError("Explicit --model is required; implicit defaults are forbidden.")

        if active_profile is not None:
            if active_profile.allow_model_fallback:
                raise AntigravityError("Active profile forbids model fallback.")
            allowed = active_profile.allowed_agy_models
            if cleaned_model not in allowed:
                raise AntigravityError(
                    f"Model {cleaned_model!r} is disallowed under active profile; "
                    f"allowed={sorted(allowed)}."
                )
            timeout_seconds = min(timeout_seconds, active_profile.max_duration_minutes * 60.0)

        if verify_model_available:
            available = self.list_models()
            if cleaned_model not in available:
                raise AntigravityError(
                    f"Requested model {cleaned_model!r} is not listed by `agy models`."
                )

        if budget is not None:
            budget.reserve_agent_invocations(1, role=role)
            timeout_seconds = budget.phase_timeout(
                timeout_seconds,
                stage=f"agy:{role}",
                exploration=(role != "knowledge_summarizer"),
                min_seconds=1.0,
            )

        argv = [
            self.executable,
            "--model",
            cleaned_model,
            "--output-format",
            "json",
            "--print-timeout",
            f"{max(1, int(timeout_seconds))}s",
        ]
        if sandbox:
            argv.append("--sandbox")
        if json_schema is not None:
            argv.extend(["--json-schema", json.dumps(json_schema)])
        argv.extend(["-p", prompt])

        proc = self.runner(
            argv,
            cwd=str(cwd.resolve()) if cwd is not None else None,
            timeout=timeout_seconds + 30.0,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise AntigravityError(
                f"`agy` failed (exit {proc.returncode}) with model "
                f"{cleaned_model!r}: {detail[:500]}"
            )

        raw = (proc.stdout or "").strip()
        if not raw:
            raise AntigravityError("`agy` returned empty stdout.")
        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AntigravityError(f"`agy` returned invalid JSON: {exc}: {raw[:300]!r}") from exc

        status = str(envelope.get("status", "UNKNOWN"))
        if status != "SUCCESS":
            err = envelope.get("error") or envelope.get("response") or status
            raise AntigravityError(f"`agy` returned non-SUCCESS status {status!r}: {err}")

        structured = envelope.get("structured_output")
        if json_schema is not None and not isinstance(structured, dict):
            resp_text = str(envelope.get("response", "")).strip()
            try:
                parsed = json.loads(resp_text)
            except json.JSONDecodeError as exc:
                raise AntigravityError(
                    "`agy` did not return valid structured_output matching json_schema."
                ) from exc
            if not isinstance(parsed, dict):
                raise AntigravityError("`agy` structured output must be a JSON object.")
            structured = parsed

        return AntigravityResponse(
            conversation_id=envelope.get("conversation_id"),
            status=status,
            response_text=str(envelope.get("response", "")),
            structured_output=structured if isinstance(structured, dict) else None,
            duration_seconds=(
                float(envelope["duration_seconds"])
                if isinstance(envelope.get("duration_seconds"), (int, float))
                else None
            ),
            usage=envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {},
            requested_model=cleaned_model,
        )
