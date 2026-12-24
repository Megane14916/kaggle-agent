"""Regression tests for Phase 4 final bug fixes (commit c9ec171 review)."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import pytest

from kaggle_agent.adapters.colab import ColabAdapter, ColabCliError, ColabUsage
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.budget import (
    SessionBudgetTracker,
    compute_time_budget,
    load_budget_state,
    recover_orphan_vm_cu,
    try_consume_persisted_invocation,
)
from kaggle_agent.config import AppConfig, load_config
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.gate import KaggleGateState, prepare_gate_paths
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.isolation import IsolationError
from kaggle_agent.pipeline import reconcile_competition_state, run_resume_segment
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import (
    LockHeldError,
    load_pipeline_state,
    read_json,
    read_jsonl,
    request_stop,
    run_lock,
    save_pipeline_state,
)


def _make_comp(tmp_path: Path, slug: str) -> Any:
    paths, _, _ = initialize_competition(
        slug,
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    pd.DataFrame(
        {
            "Id": [1, 2, 3, 4, 5, 6],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    ).to_csv(paths.data / "train.csv", index=False)
    pd.DataFrame({"Id": [101, 102], "x": [7.0, 8.0]}).to_csv(
        paths.data / "test.csv", index=False
    )
    build_data_manifest(paths)
    return paths


def test_real_config_toml_default_test_profile_keeps_positive_exploration_time() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "config.toml")
    total, reserve, exploration = compute_time_budget(
        requested_seconds=None,
        profile=cfg.profiles.test,
        execution=cfg.execution,
    )
    # test.max_duration_minutes=10 -> 600s; reserve scaled to 20% = 120s; exploration = 480s!
    assert total == pytest.approx(600.0)
    assert reserve == pytest.approx(120.0)
    assert exploration == pytest.approx(480.0)

    # Short explicit duration also scales reserve down cleanly.
    s_total, s_reserve, s_explore = compute_time_budget(
        requested_seconds=180.0,
        profile=cfg.profiles.test,
        execution=cfg.execution,
    )
    assert s_total == pytest.approx(180.0)
    assert s_reserve == pytest.approx(36.0)
    assert s_explore == pytest.approx(144.0)


def test_prod_colab_weak_isolation_separated_from_local_and_checked_preflight(
    tmp_path: Path,
) -> None:
    paths = _make_comp(tmp_path, "prod-colab")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    cfg = AppConfig()
    # By default prod.allow_weak_colab_isolation=False -> rejected BEFORE Colab/HMA/AI launch!
    colab = mock.MagicMock()
    agy = mock.MagicMock()
    hmz = mock.MagicMock()
    fc = tmp_path / "fc"
    fc.mkdir()
    with pytest.raises(IsolationError, match="allow_weak_colab_isolation=False"):
        run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc,
            eval_cmd_executable="kaggle-agent",
            profile="prod",
            compute="colab",
            colab_adapter=colab,
            agy_adapter=agy,
            humanize_adapter=hmz,
        )
    colab.provision.assert_not_called()
    agy.run_headless.assert_not_called()
    hmz.run_fixed_k.assert_not_called()

    # Explicitly allowing weak Colab isolation permits Colab WITHOUT loosening local requirement!
    cfg.profiles.prod.allow_weak_colab_isolation = True
    assert cfg.profiles.prod.allow_unisolated_eval is False
    ev = LocalEvaluator(
        paths,
        colab_adapter=mock.MagicMock(),
        colab_session="ka-vm",
        allow_unisolated_eval=cfg.profiles.prod.allow_unisolated_eval,
        allow_weak_colab_isolation=cfg.profiles.prod.allow_weak_colab_isolation,
    )
    assert ev.allow_weak_colab_isolation is True
    assert ev.allow_unisolated_eval is False


def test_duplicate_launch_under_run_lock_never_overwrites_active_budget(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "dup-lock")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    cfg = AppConfig()
    fc = tmp_path / "fc"
    fc.mkdir()

    with run_lock(paths):
        active = SessionBudgetTracker(
            paths=paths,
            profile=cfg.profiles.test,
            compute=cfg.compute,
            total_wall_seconds=300.0,
            finalize_reserve_seconds=30.0,
        )
        active.reserve_agent_invocations(2, role="strategist")
        before = load_budget_state(paths)

        with pytest.raises(LockHeldError):
            run_resume_segment(
                paths,
                cfg=cfg,
                flame_chase_path=fc,
                eval_cmd_executable="kaggle-agent",
                compute="local",
            )
        after = load_budget_state(paths)
        assert after.active_session_id == before.active_session_id
        assert after.active_session_invocations == 2
        assert after.total_sessions == before.total_sessions


def test_concurrent_budget_updates_and_stale_session_rejection(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "race-budget")
    cfg = AppConfig()
    tracker = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.test,
        compute=cfg.compute,
        total_wall_seconds=300.0,
        finalize_reserve_seconds=30.0,
        max_agent_invocations=20,
    )
    # Override effective cap after init for this concurrency check.
    tracker.effective_max_invocations = 20
    tracker.bind_session()

    # Stale session ID MUST be rejected!
    ok_stale, info = try_consume_persisted_invocation(
        paths, role="hma_turn", count=1, expected_session_id="sess-old-dead"
    )
    assert ok_stale is False
    assert info["error"] == "stale_session_id"

    # Concurrent pipeline + GateServer increments must lose ZERO updates!
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for _ in range(n):
                ok, _ = try_consume_persisted_invocation(
                    paths,
                    role="hma_turn",
                    count=1,
                    expected_session_id=tracker.session_id,
                )
                assert ok is True
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(5,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert load_budget_state(paths).active_session_invocations == 20
    assert load_budget_state(paths).competition_agent_invocations == 20


def test_gate_propagates_deadline_and_colab_transfer_uses_remaining_time(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "gate-dl")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    gp = prepare_gate_paths(
        paths,
        tmp_path / "gate",
        port=12345,
        max_experiment_minutes=20,
        exploration_deadline_epoch=time.time() + 15.0,
    )
    cfg = read_json(gp.eval_config_file)
    state = KaggleGateState(cfg)
    state.turn_status = lambda: {  # type: ignore[method-assign]
        "closed": False,
        "exhausted": False,
        "deadline_epoch": time.time() + 50.0,
    }

    seen_timeouts: list[float] = []

    def fake_run(self_ev: Any, script_path: Path, **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs["max_deadline_monotonic"] - time.monotonic())
        raise RuntimeError("stop_after_inspect")

    with mock.patch.object(LocalEvaluator, "run_experiment", fake_run):
        with pytest.raises(RuntimeError, match="stop_after_inspect"):
            state.evaluate_and_submit(paths.src_dir / "baseline.py")
    assert len(seen_timeouts) == 1
    # Tightest cap was exploration_deadline (~15s), NOT max_experiment_minutes (1200s)!
    assert 0.0 < seen_timeouts[0] <= 16.0

    # Colab upload/download respect passed timeout_seconds instead of hardcoded 300s.
    recorded: list[float] = []

    def fake_colab_cli(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    ca = ColabAdapter(runner=fake_colab_cli)
    local_f = tmp_path / "data.bin"
    local_f.write_bytes(b"abc")
    ca.upload("ka-s1", local_f, "/content/data.bin", timeout_seconds=12.5)
    ca.download("ka-s1", "/content/data.bin", tmp_path / "out.bin", timeout_seconds=7.5)
    assert recorded == [12.5, 7.5]


def test_gate_blocks_experiment_when_cu_exhausted_mid_segment(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "gate-cu")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    cfg = AppConfig()
    budget = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.prod,
        compute=cfg.compute,
        total_wall_seconds=3600.0,
        finalize_reserve_seconds=60.0,
        allow_gpu=True,
        max_session_cu=0.5,
        max_competition_cu=10.0,
    )
    budget.mark_vm_started(
        session_name="ka-gpu-1",
        gpu="L4",
        balance_before=50.0,
        base_rate_before=0.0,
        rate_after=6.0,
    )
    # Push last_accounted_at back 10 min -> 6.0 * (10/60) = 1.0 CU >= 0.5 limit!
    from kaggle_agent.budget import update_budget_state

    def _backdate(b: Any) -> None:
        b.owned_vm_last_accounted_at = time.time() - 600.0
        b.owned_vm_last_usage_poll_at = time.time()  # throttle live poll

    update_budget_state(paths, _backdate)

    gp = prepare_gate_paths(
        paths,
        tmp_path / "gate",
        port=12346,
        backend="colab",
        colab_session="ka-gpu-1",
        allow_unisolated_eval=True,
        allow_weak_colab_isolation=True,
        budget_session_id=budget.session_id,
        exploration_deadline_epoch=time.time() + 300.0,
        max_session_cu=0.5,
        max_competition_cu=10.0,
    )
    state = KaggleGateState(read_json(gp.eval_config_file))
    state.turn_status = lambda: {"closed": False, "exhausted": False}  # type: ignore[method-assign]
    with pytest.raises(OverflowError, match="Session CU budget reached"):
        state.evaluate_and_submit(paths.src_dir / "baseline.py")


def test_vm_stop_failure_retains_ownership_and_reconcile_avoids_double_charge(
    tmp_path: Path,
) -> None:
    paths = _make_comp(tmp_path, "vm-stop-keep")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    cfg = AppConfig()
    cfg.profiles.prod.allow_weak_colab_isolation = True

    class FailStopColab:
        def usage(self) -> ColabUsage:
            return ColabUsage(100.0, 5.0, 1, "")

        def provision(self, name: str, *, gpu: str | None = None, paths: Any = None) -> str:
            st = load_pipeline_state(paths)
            st.owned_colab_session = name
            save_pipeline_state(paths, st)
            return name

        def stop(self, name: str, *, paths: Any = None) -> None:
            raise ColabCliError("transient network error")

        def sessions(self) -> list[str]:
            raise ColabCliError("cannot list sessions")

    fc = tmp_path / "fc"
    fc.mkdir()
    from kaggle_agent.adapters.humanize import FixedKRunResult

    class DummyHmz:
        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            return FixedKRunResult(0, "complete", 0, 0, None, [], [], [], None)

    with mock.patch("kaggle_agent.pipeline.GateServer") as mg:
        mg.return_value.__enter__.return_value = mock.MagicMock()
        run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc,
            eval_cmd_executable="kaggle-agent",
            profile="prod",
            compute="colab",
            gpu="L4",
            duration_seconds=300,
            max_segments=1,
            use_ai_strategy=False,
            colab_adapter=FailStopColab(),  # type: ignore[arg-type]
            humanize_adapter=DummyHmz(),  # type: ignore[arg-type]
        )

    # Stop was NOT confirmed -> VM ownership & tracking MUST be retained!
    assert load_pipeline_state(paths).owned_colab_session is not None
    assert load_budget_state(paths).owned_vm_session is not None

    # Starting a new GPU run while prior VM is unconfirmed MUST fail!
    with pytest.raises(ColabCliError, match="could not be confirmed stopped"):
        run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc,
            eval_cmd_executable="kaggle-agent",
            profile="prod",
            compute="colab",
            gpu="L4",
            duration_seconds=300,
            max_segments=1,
            use_ai_strategy=False,
            colab_adapter=FailStopColab(),  # type: ignore[arg-type]
            humanize_adapter=DummyHmz(),  # type: ignore[arg-type]
        )

    # Recovering orphan CU twice at same timestamp must NOT double count!
    t0 = time.time() + 1800.0
    first = recover_orphan_vm_cu(paths, clear_ownership=False, now_epoch=t0)
    second = recover_orphan_vm_cu(paths, clear_ownership=False, now_epoch=t0)
    assert first > 0.0
    assert second == 0.0


def test_contract_prevents_same_version_overwrite_and_auto_bumps(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "contract-ver")
    c1 = create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    assert c1.version == 1

    # Identical retry returns same version without bumping.
    c1_same = create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    assert c1_same.version == 1

    # Different settings with explicit same version MUST raise ValueError!
    with pytest.raises(ValueError, match="Cannot overwrite validation contract v1"):
        create_validation_contract(
            paths,
            task_type="regression",
            target="y",
            id_columns=["Id"],
            metric="rmse",
            n_splits=3,
            version=1,
        )

    # Omitting version (None) auto-bumps cleanly to v2!
    c2 = create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=3,
        version=None,
    )
    assert c2.version == 2


def test_gate_distinguishes_accepted_vs_rejected_and_honors_stop(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "gate-tags")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    gp = prepare_gate_paths(paths, tmp_path / "gate", port=12347, allow_unisolated_eval=True)
    state = KaggleGateState(read_json(gp.eval_config_file))
    state.turn_status = lambda: {"closed": False, "exhausted": False}  # type: ignore[method-assign]

    # Stop request blocks new experiment BEFORE running LocalEvaluator!
    request_stop(paths, reason="test_stop")
    with pytest.raises(OverflowError, match="stop requested"):
        state.evaluate_and_submit(paths.src_dir / "baseline.py")
    paths.stop_request_file.unlink()

    # Run once -> accepted & tagged in MLflow.
    fb = state.evaluate_and_submit(paths.src_dir / "baseline.py")
    assert fb["status"] == "accepted"
    tracker = MLflowTracker(paths)
    run_id = tracker.find_run_by_experiment_id(fb["experiment_id"])
    assert run_id is not None
    ml_run = tracker._client.get_run(run_id)
    assert ml_run.data.tags.get("kaggle_agent.gate_status") == "accepted"

    # Re-submit identical script -> rejected as duplicate, NOT admitted!
    with pytest.raises(ValueError, match="Duplicate experiment"):
        state.evaluate_and_submit(paths.src_dir / "baseline.py")
    events = read_jsonl(paths.events_file)
    assert any(e.get("event_type") == "gate.rejected" for e in events)
    assert len(state.records) == 1


def test_reconcile_recovers_orphan_when_vm_confirmed_gone(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "rec-gone")
    st = load_pipeline_state(paths)
    st.owned_colab_session = "ka-gone"
    save_pipeline_state(paths, st)

    class EmptyColab:
        def sessions(self) -> list[str]:
            return []

    rep = reconcile_competition_state(paths, colab_adapter=EmptyColab())  # type: ignore[arg-type]
    assert rep.stopped_orphan_colab is None
    assert load_pipeline_state(paths).owned_colab_session is None
