from __future__ import annotations

import json
from pathlib import Path

import pytest

from kaggle_agent.state import (
    CompetitionPaths,
    LockHeldError,
    PipelineState,
    ProcessLock,
    allocate_experiment_id,
    atomic_write_json,
    latest_experiment_statuses,
    load_pipeline_state,
    read_json,
    record_event,
    save_pipeline_state,
)


def test_competition_paths_layout(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "https://www.kaggle.com/competitions/titanic")
    paths.ensure_dirs()
    assert paths.slug == "titanic"
    assert paths.workspace.is_dir()
    assert paths.trusted.is_dir()
    assert paths.data.is_dir()
    assert paths.artifacts_dir.is_dir()
    assert paths.state.is_dir()
    assert paths.sessions.is_dir()


def test_atomic_json_and_state_roundtrip(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "demo-comp")
    paths.ensure_dirs()
    state = PipelineState(slug="demo-comp", phase="PREPARED")
    save_pipeline_state(paths, state)
    loaded = load_pipeline_state(paths)
    assert loaded.slug == "demo-comp"
    assert loaded.phase == "PREPARED"

    exp1 = allocate_experiment_id(paths)
    exp2 = allocate_experiment_id(paths)
    assert exp1 == "exp-00001"
    assert exp2 == "exp-00002"

    atomic_write_json(paths.state / "extra.json", {"ok": True})
    assert read_json(paths.state / "extra.json") == {"ok": True}


def test_process_lock_prevents_double_acquire_and_recovers_stale(tmp_path: Path) -> None:
    lock_path = tmp_path / "competition.lock"
    with ProcessLock(lock_path):
        second = ProcessLock(lock_path)
        with pytest.raises(LockHeldError):
            second.acquire()
    assert not lock_path.exists()

    # Simulate stale lock owned by a non-existent PID.
    lock_path.write_text(json.dumps({"pid": 99999999}), encoding="utf-8")
    with ProcessLock(lock_path):
        assert lock_path.exists()
    assert not lock_path.exists()


def test_event_log_status_reconstruction(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "demo-comp")
    paths.ensure_dirs()
    record_event(paths, "experiment.queued", experiment_id="exp-00001", status="QUEUED")
    record_event(paths, "experiment.running", experiment_id="exp-00001", status="RUNNING")
    record_event(paths, "experiment.committed", experiment_id="exp-00001", status="COMMITTED")
    record_event(paths, "experiment.failed", experiment_id="exp-00002", status="FAILED")
    statuses = latest_experiment_statuses(paths)
    assert statuses == {"exp-00001": "COMMITTED", "exp-00002": "FAILED"}
