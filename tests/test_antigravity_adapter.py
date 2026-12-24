from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kaggle_agent.adapters.antigravity import AntigravityAdapter, AntigravityError
from kaggle_agent.config import TestProfileConfig


def test_run_headless_rejects_empty_and_disallowed_models() -> None:
    adapter = AntigravityAdapter()
    with pytest.raises(AntigravityError, match="Explicit --model"):
        adapter.run_headless("hi", model="")
    with pytest.raises(AntigravityError, match="disallowed"):
        adapter.run_headless(
            "hi",
            model="gemini-4-neon-high",
            test_profile=TestProfileConfig(
                agy_model="gemini-4-hydrogen-low",
                agy_secondary_model="gemini-helium-low",
            ),
        )


def test_run_headless_parses_structured_output_and_enforces_flags(tmp_path: Path) -> None:
    captured: list[list[str]] = []

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        captured.append(argv)
        envelope = {
            "conversation_id": "conv-123",
            "status": "SUCCESS",
            "response": json.dumps({"objective": "improve features"}),
            "structured_output": {"objective": "improve features"},
            "duration_seconds": 1.2,
            "usage": {"total_tokens": 100},
        }
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(envelope), stderr="")

    adapter = AntigravityAdapter(runner=fake_runner)
    resp = adapter.run_headless(
        "plan next step",
        model="gemini-4-hydrogen-low",
        cwd=tmp_path,
        json_schema={"type": "object"},
        test_profile=TestProfileConfig(
            agy_model="gemini-4-hydrogen-low",
            agy_secondary_model="gemini-helium-low",
        ),
    )
    assert resp.conversation_id == "conv-123"
    assert resp.structured_output == {"objective": "improve features"}
    assert "--model" in captured[0]
    assert "gemini-4-hydrogen-low" in captured[0]
    assert "--sandbox" in captured[0]
    assert "--json-schema" in captured[0]


def test_run_headless_rejects_non_success_status() -> None:
    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"status": "ERROR", "error": "quota"}), stderr=""
        )

    adapter = AntigravityAdapter(runner=fake_runner)
    with pytest.raises(AntigravityError, match="non-SUCCESS"):
        adapter.run_headless("hi", model="gemini-4-hydrogen-low")
