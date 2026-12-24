from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kaggle_agent.adapters.humanize import (
    HumanizeAdapter,
    ModelPolicyViolationError,
    format_agy_agent_spec,
    parse_hmz_ndjson,
)
from kaggle_agent.config import TestProfileConfig


def test_format_agy_agent_spec() -> None:
    assert format_agy_agent_spec("gemini-4-hydrogen-low") == "agy/gemini-4-hydrogen-low:auto"
    with pytest.raises(ValueError):
        format_agy_agent_spec("")
    with pytest.raises(ValueError):
        format_agy_agent_spec("gemini-4-hydrogen-low:low")


def test_parse_hmz_ndjson() -> None:
    ndjson = "\n".join(
        [
            json.dumps({"model": "gemini-4-hydrogen-low", "session": "s1", "kind": "tool"}),
            json.dumps({"model": "gemini-4-hydrogen-low", "session": "s1", "kind": "ends"}),
            json.dumps({"model": "gemini-helium-low", "session": "s2", "kind": "tool"}),
        ]
    )
    summary = parse_hmz_ndjson(ndjson)
    assert summary["event_count"] == 3
    assert summary["models_seen"] == ["gemini-4-hydrogen-low", "gemini-helium-low"]
    assert summary["sessions_seen"] == ["s1", "s2"]


def test_run_fixed_k_rejects_disallowed_model_in_profile(tmp_path: Path) -> None:
    fc = tmp_path / "flame-chase"
    fc.mkdir()
    adapter = HumanizeAdapter(flame_chase_path=fc)
    profile = TestProfileConfig(
        agy_model="gemini-4-hydrogen-low",
        agy_secondary_model="gemini-helium-low",
    )
    with pytest.raises(ModelPolicyViolationError):
        adapter.run_fixed_k(
            workspace=tmp_path / "ws",
            task_prompt="hello",
            first_model="gemini-4-neon-high",  # disallowed under test profile!
            second_model="gemini-helium-low",
            gate_config_file=tmp_path / "gate.json",
            run_dir=tmp_path / "run",
            logs_dir=tmp_path / "logs",
            max_valid_submissions_per_session=1,
            active_time_limit_seconds=180,
            review_reserve_seconds=80,
            review_turn_seconds=45,
            finalize_reserve_seconds=10,
            cleanup_reserve_seconds=15,
            test_profile=profile,
        )


def test_run_fixed_k_detects_runtime_model_mismatch(tmp_path: Path) -> None:
    fc = tmp_path / "flame-chase"
    fc.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "check" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
        ndjson = json.dumps({"model": "unexpected-big-model", "session": "s1", "kind": "begins"})
        return subprocess.CompletedProcess(argv, 0, stdout=ndjson + "\n", stderr="")

    adapter = HumanizeAdapter(flame_chase_path=fc, runner=fake_runner)
    with pytest.raises(ModelPolicyViolationError, match="unexpected-big-model"):
        adapter.run_fixed_k(
            workspace=ws,
            task_prompt="hello",
            first_model="gemini-4-hydrogen-low",
            second_model="gemini-helium-low",
            gate_config_file=tmp_path / "gate.json",
            run_dir=tmp_path / "run",
            logs_dir=tmp_path / "logs",
            max_valid_submissions_per_session=1,
            active_time_limit_seconds=180,
            review_reserve_seconds=80,
            review_turn_seconds=45,
            finalize_reserve_seconds=10,
            cleanup_reserve_seconds=15,
            test_profile=TestProfileConfig(
                agy_model="gemini-4-hydrogen-low",
                agy_secondary_model="gemini-helium-low",
            ),
        )
