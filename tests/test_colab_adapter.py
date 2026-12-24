from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from kaggle_agent.adapters.colab import (
    ColabAdapter,
    ColabCliError,
    parse_sessions,
    parse_usage,
    validate_session_name,
)
from kaggle_agent.state import (
    CompetitionPaths,
    PipelineState,
    load_pipeline_state,
    save_pipeline_state,
)


def _ok(argv: list[str], stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr=stderr)


def test_parse_usage_and_sessions() -> None:
    raw_usage = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)

Current balance: 198.50 compute units
Usage rate: 1.96/hr
Active assignments: 1
"""
    usage = parse_usage(raw_usage)
    assert usage.balance_cu == 198.5
    assert usage.usage_rate_per_hr == 1.96
    assert usage.active_assignments == 1

    assert parse_sessions("[colab] No active sessions found on server.\n") == []
    sessions_out = (
        "[colab] update notice\n"
        "[ka-demo-1234] m-s-abc | Hardware: CPU | Status: IDLE\n"
        "[?] orphan-123 | Hardware: T4\n"
    )
    assert parse_sessions(sessions_out) == ["ka-demo-1234"]


def test_validate_session_name() -> None:
    assert validate_session_name("ka-house-prices-ab12") == "ka-house-prices-ab12"
    with pytest.raises(ValueError):
        validate_session_name("bad name; rm -rf /")


def test_provision_gpu_rejects_unknown_without_fallback(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = ColabAdapter(runner=fake_runner)
    with pytest.raises(ValueError, match="Unsupported Colab GPU"):
        adapter.provision("s1", gpu="UNKNOWN_MEGA_GPU")
    assert calls == []


def test_provision_and_stop_only_owned_session(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "demo-comp")
    paths.ensure_dirs()
    save_pipeline_state(paths, PipelineState(slug="demo-comp"))
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv, stdout="[colab] OK\n")

    adapter = ColabAdapter(runner=fake_runner)
    adapter.provision("ka-owned-1", gpu="CPU", paths=paths)
    assert calls[0] == ["colab", "--auth=adc", "new", "-s", "ka-owned-1"]
    assert load_pipeline_state(paths).owned_colab_session == "ka-owned-1"

    with pytest.raises(ColabCliError, match="Refusing to stop"):
        adapter.stop("someone-elses-vm", paths=paths)

    adapter.stop("ka-owned-1", paths=paths)
    assert calls[-1] == ["colab", "--auth=adc", "stop", "-s", "ka-owned-1"]
    assert load_pipeline_state(paths).owned_colab_session is None


def test_ensure_data_synced_uses_hash_cache(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "demo-comp")
    paths.ensure_dirs()
    train_csv = paths.data / "train.csv"
    train_csv.write_text("Id,x,y\n1,2,3\n", encoding="utf-8")

    cache_hit = {"val": False}
    uploaded_files: list[str] = []

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv[2] == "exec":
            script_text = Path(argv[6]).read_text(encoding="utf-8")
            if "CACHE_HIT" in script_text:
                return _ok(argv, stdout="CACHE_HIT\n" if cache_hit["val"] else "CACHE_MISS\n")
            return _ok(argv, stdout="OK\n")
        if argv[2] == "upload":
            uploaded_files.append(argv[6])
            return _ok(argv)
        return _ok(argv)

    adapter = ColabAdapter(runner=fake_runner)
    files = [(train_csv, "/content/kaggle_agent/demo-comp/data/train.csv")]

    first = adapter.ensure_data_synced("s1", paths, "hash-v1", files)
    assert first is True
    assert len(uploaded_files) == 1

    cache_hit["val"] = True
    second = adapter.ensure_data_synced("s1", paths, "hash-v1", files)
    assert second is False
    assert len(uploaded_files) == 1  # No re-upload!
