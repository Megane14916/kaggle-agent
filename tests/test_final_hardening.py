"""Integration tests covering Phase 4 final hardening requirements."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import pytest

from kaggle_agent.adapters.antigravity import AntigravityAdapter
from kaggle_agent.adapters.humanize import FixedKRunResult, terminate_process_group
from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.budget import (
    BudgetExceededError,
    SessionBudgetTracker,
    load_budget_state,
    recover_orphan_vm_cu,
    try_consume_persisted_invocation,
)
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.auto_contract import propose_and_create_contract
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.runner import (
    DuplicateExperimentError,
    LocalEvaluator,
    restore_experiment_code,
)
from kaggle_agent.isolation import IsolationError
from kaggle_agent.leaderboard import compute_medal_thresholds
from kaggle_agent.memory import build_bounded_context
from kaggle_agent.pipeline import (
    reconcile_competition_state,
    refresh_competition_status,
    run_resume_segment,
)
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import (
    append_jsonl,
    atomic_write_json,
    load_pipeline_state,
    request_stop,
    save_pipeline_state,
    utc_now_iso,
)
from kaggle_agent.submission import SubmissionError, count_ledger_submissions, submit_candidate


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
    pd.DataFrame({"Id": [101, 102], "y": [0.0, 0.0]}).to_csv(
        paths.data / "sample_submission.csv", index=False
    )
    build_data_manifest(paths)
    return paths


def test_shared_budget_includes_auto_contract_and_persisted_gate_turn_limit(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths = _make_comp(tmp_path, "shared-budget")
    budget = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.test,
        compute=cfg.compute,
        total_wall_seconds=300.0,
        finalize_reserve_seconds=30.0,
        max_agent_invocations=2,
    )

    def ok_proposal(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        proposal = {
            "supported": True,
            "task_type": "regression",
            "target": "y",
            "id_columns": ["Id"],
            "metric": "rmse",
            "cv_strategy": "kfold",
            "n_splits": 3,
        }
        env = {"status": "SUCCESS", "response": json.dumps(proposal), "structured_output": proposal}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    # 1st invocation charged to auto-contract.
    propose_and_create_contract(
        paths,
        adapter=AntigravityAdapter(runner=ok_proposal),
        model="gemini-4-hydrogen-low",
        budget=budget,
    )
    assert budget.remaining_agent_invocations == 1

    # 2nd invocation charged at GateServer's /turn/open boundary.
    ok1, _ = try_consume_persisted_invocation(paths, role="hma_turn", count=1)
    assert ok1 is True
    assert budget.remaining_agent_invocations == 0

    # 3rd invocation MUST be denied at the boundary!
    ok2, info = try_consume_persisted_invocation(paths, role="hma_turn", count=1)
    assert ok2 is False
    assert info["used"] == 2 and info["limit"] == 2


def test_unified_deadline_blocks_new_stage_without_floor(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths = _make_comp(tmp_path, "tight-deadline")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    budget = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.test,
        compute=cfg.compute,
        total_wall_seconds=100.0,
        finalize_reserve_seconds=80.0,
        start_monotonic=time.monotonic() - 10.0,  # Only 10s of exploration left!
    )
    with pytest.raises(BudgetExceededError, match="Insufficient remaining time"):
        budget.phase_timeout(120.0, stage="hma_segment", exploration=True, min_seconds=60.0)


def test_live_cu_rate_isolation_and_orphan_recovery(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths = _make_comp(tmp_path, "cu-iso")
    budget = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.prod,
        compute=cfg.compute,
        total_wall_seconds=3600.0,
        finalize_reserve_seconds=60.0,
        allow_gpu=True,
        max_session_cu=0.5,
        max_competition_cu=5.0,
    )
    # Pre-existing user VM burns 2.0 CU/hr; our new L4 adds 4.5 CU/hr (total 6.5 CU/hr).
    vm_rate = budget.mark_vm_started(
        session_name="ka-my-l4",
        gpu="L4",
        balance_before=100.0,
        base_rate_before=2.0,
        rate_after=6.5,
    )
    assert vm_rate == pytest.approx(4.5)

    # Simulate 10 minutes elapsed -> 4.5 * (10/60) = 0.75 CU >= 0.5 limit -> BudgetExceededError!
    from kaggle_agent.budget import update_budget_state

    def _backdate(b: Any) -> None:
        b.owned_vm_last_accounted_at = time.time() - 600.0

    update_budget_state(paths, _backdate)
    with pytest.raises(BudgetExceededError, match="Session CU budget reached"):
        budget.checkpoint_vm_cu(current_balance=99.0, current_total_rate=6.5)

    # Simulate crash leaving persisted VM state -> recover_orphan_vm_cu recovers burn.
    persisted = load_budget_state(paths)
    persisted.owned_vm_last_accounted_at = time.time() - 3600.0
    from kaggle_agent.budget import save_budget_state

    save_budget_state(paths, persisted)
    recovered = recover_orphan_vm_cu(paths)
    assert recovered == pytest.approx(4.5, rel=0.05)


def test_colab_refuses_unisolated_eval_when_disallowed(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "colab-uniso")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    evaluator = LocalEvaluator(
        paths,
        colab_adapter=mock.MagicMock(),
        colab_session="ka-vm",
        allow_unisolated_eval=False,
    )
    with pytest.raises(IsolationError, match="allow_weak_colab_isolation=False"):
        evaluator.run_experiment(paths.src_dir / "baseline.py")


def test_fail_closed_submission_rejects_missing_manifest_or_mlflow(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "fail-closed")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    eval_dir = paths.sessions / "evaluations" / "exp-00001"
    eval_dir.mkdir(parents=True)
    pd.DataFrame({"Id": [101, 102], "pred": [1.0, 2.0]}).to_csv(
        eval_dir / "test_preds.csv", index=False
    )
    # Missing artifact_manifest.json -> MUST refuse!
    with pytest.raises(SubmissionError, match="Missing artifact_manifest.json"):
        submit_candidate(paths, experiment_id="exp-00001", approve=False)

    # Manifest present, but MLflow DB missing -> MUST refuse!
    atomic_write_json(
        eval_dir / "artifact_manifest.json",
        {
            "experiment_id": "exp-00001",
            "validation_version": 1,
            "files": {
                "oof.csv": "a" * 64,
                "test_preds.csv": "b" * 64,
            },
        },
    )
    with pytest.raises(SubmissionError):
        submit_candidate(paths, experiment_id="exp-00001", approve=False)


def test_submission_ledger_cap_persists_across_cli_restarts(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "ledger-cap")
    append_jsonl(
        paths.submissions_file,
        {
            "timestamp": utc_now_iso(),
            "slug": paths.slug,
            "experiment_id": "exp-00001",
            "candidate_sha256": "c" * 64,
            "status": "COMPLETE",
        },
    )
    assert count_ledger_submissions(paths) == 1


def test_public_intel_included_in_strategy_context(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "intel-ctx")
    paths.public_intel_file.write_text(
        "# PUBLIC_INTEL\n- Key insight: target encoding on grp improved CV\n",
        encoding="utf-8",
    )
    ctx = build_bounded_context(paths)
    assert "target encoding on grp improved CV" in ctx


def test_medal_cutoff_scores_partial_failure_and_matched_cv_lb(tmp_path: Path) -> None:
    # <10 teams awards 0 gold medals (official floor rounding).
    tiny = compute_medal_thresholds(9)
    assert tiny is not None and tiny.gold_rank is None

    paths = _make_comp(tmp_path, "lb-match")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    MLflowTracker(paths).log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.25,
        fold_scores=[0.24, 0.26],
        duration_seconds=1.0,
        git_commit=None,
    )
    state = load_pipeline_state(paths)
    state.best_direction = "minimize"
    state.best_score = 0.15  # Unrelated best CV; submission was for exp-00001 (0.25)!
    save_pipeline_state(paths, state)

    def partial_kaggle(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "list" in argv:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    [
                        {
                            "ref": "https://www.kaggle.com/competitions/lb-match",
                            "category": "Featured",
                            "reward": "$50,000",
                            "teamCount": 100,
                            "userRank": 15,
                        }
                    ]
                ),
                stderr="",
            )
        if "submission-limits" in argv:
            raise KaggleCliError("temporary timeout")
        if "submissions" in argv:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    [
                        {
                            "description": "kaggle-agent exp-00001",
                            "publicScore": "0.30",
                            "date": "2026-12-24T00:00:00",
                        }
                    ]
                ),
                stderr="",
            )
        if "leaderboard" in argv:
            rows = [{"teamName": f"t{i}", "score": f"{0.10 + i * 0.01:.2f}"} for i in range(50)]
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(rows), stderr="")
        raise AssertionError(argv)

    res = refresh_competition_status(paths, kaggle_adapter=KaggleAdapter(runner=partial_kaggle))
    assert res["is_stale"] is True
    assert res["field_status"]["submission_limits"]["ok"] is False
    assert res["field_status"]["leaderboard"]["ok"] is True
    lb = res["leaderboard_analysis"]
    # Actual medal boundary scores fetched & gap computed against user score 0.30!
    assert lb["medal_thresholds"]["gold_rank"] == 10
    assert lb["medal_scores"]["gold"] == pytest.approx(0.19)
    assert lb["medal_score_gaps"]["gold"] == pytest.approx(0.11)
    # CV/LB delta matches exp-00001 (0.30 - 0.25 = 0.05), NOT unrelated best CV (0.15)!
    assert lb["matched_experiment_id"] == "exp-00001"
    assert lb["cv_lb_delta"] == pytest.approx(0.05)


def test_cross_session_duplicate_fingerprint_blocked_before_training(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "dup-fp")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    evaluator = LocalEvaluator(paths, allow_unisolated_eval=True)
    r1 = evaluator.run_experiment(paths.src_dir / "baseline.py")
    assert r1.experiment_id == "exp-00001"

    # Touching file mtime must NOT bypass fingerprint deduplication!
    os.utime(paths.src_dir / "baseline.py", None)
    with pytest.raises(DuplicateExperimentError) as exc_info:
        evaluator.run_experiment(paths.src_dir / "baseline.py")
    assert exc_info.value.existing_run.experiment_id == "exp-00001"

    # Different params/seed-like change MUST be allowed.
    r2 = evaluator.run_experiment(paths.src_dir / "baseline.py", params={"alpha": 2.0})
    assert r2.experiment_id == "exp-00002"


def test_restore_multifile_experiment_and_reevaluate(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "restore-demo")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    helper = paths.src_dir / "feat_helper.py"
    helper.write_text("OFFSET = 1.5\n", encoding="utf-8")
    script = paths.src_dir / "multi.py"
    script.write_text(
        """import argparse, json
from pathlib import Path
import pandas as pd
from feat_helper import OFFSET

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
train = pd.read_csv(spec["train_path"])
valid = pd.read_csv(spec["valid_features_path"])
out = valid[spec["id_columns"]].copy()
out[spec["prediction_column"]] = train[spec["target"]].mean() + OFFSET
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )
    evaluator = LocalEvaluator(paths, allow_unisolated_eval=True)
    r1 = evaluator.run_experiment(script)

    # Mutate workspace files after evaluation -> restored snapshot must reproduce exact score!
    helper.write_text("OFFSET = 999.0\n", encoding="utf-8")
    restored_dir = tmp_path / "restored"
    restored_script = restore_experiment_code(paths, r1.experiment_id, restored_dir)
    r2 = evaluator.run_experiment(
        restored_script, source_dir=restored_dir / "src", allow_duplicate=True
    )
    assert r2.score == pytest.approx(r1.score)


def test_stop_request_blocks_pipeline_and_pid_reuse_guard(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "stop-pipe")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    # Wrong start_time MUST refuse to kill process.
    assert terminate_process_group(os.getpid(), expected_start_time="linux:999999999999") is False

    # Pre-existing stop request gets cleared on fresh run, whereas mid-run stop halts next segment.
    fc = tmp_path / "fc"
    (fc / "_fixed_interrupt").mkdir(parents=True)
    (fc / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    class StopAfterOne:
        def __init__(self) -> None:
            self.calls = 0

        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            self.calls += 1
            request_stop(paths, reason="mid_run_user_stop")
            return FixedKRunResult(
                exit_code=0,
                status="complete",
                accepted=1,
                turns=1,
                selected_submission_id="sub-00001",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=["s1"],
                turn_rows=[],
                review=None,
            )

    hz = StopAfterOne()
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        summary = run_resume_segment(
            paths,
            cfg=AppConfig(),
            flame_chase_path=fc,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            duration_seconds=600,
            use_ai_strategy=False,
            humanize_adapter=hz,  # type: ignore[arg-type]
        )
    assert hz.calls == 1
    assert summary.segments_completed == 1
    assert load_pipeline_state(paths).last_stop_reason == "mid_run_user_stop"


def test_reconcile_clears_stale_best_when_contract_version_changes(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "ver-clear")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    MLflowTracker(paths).log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.05,
        fold_scores=[0.05, 0.05],
        duration_seconds=1.0,
        git_commit=None,
    )
    state = load_pipeline_state(paths)
    state.best_experiment_id = "exp-00001"
    state.best_score = 0.05
    state.best_validation_version = 1
    save_pipeline_state(paths, state)

    # Bump contract to version 2 with ZERO v2 runs -> stale v1 best MUST be cleared!
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=3,
        version=2,
    )
    report = reconcile_competition_state(paths)
    assert report.rebuilt_best_experiment_id is None
    after = load_pipeline_state(paths)
    assert after.best_experiment_id is None
    assert after.best_score is None
    assert after.best_validation_version == 2


def test_real_gate_launcher_enforces_turn_budget_and_stop_request(tmp_path: Path) -> None:
    """Boot real flame-chase evaluator via GateServer launcher (no LLM calls)."""
    import urllib.error

    from kaggle_agent.evaluation.gate import GateServer, find_free_port, prepare_gate_paths

    fc_path = Path("/tmp/fc-inspect")
    if not (fc_path / "_fixed_interrupt" / "evaluator.py").is_file():
        pytest.skip("flame-chase checkout not present at /tmp/fc-inspect")

    cfg = AppConfig()
    paths = _make_comp(tmp_path, "gate-budget")
    create_validation_contract(
        paths, task_type="regression", target="y", id_columns=["Id"], metric="rmse", n_splits=2
    )
    SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.test,
        compute=cfg.compute,
        total_wall_seconds=300.0,
        finalize_reserve_seconds=30.0,
        max_agent_invocations=1,
    )
    port = find_free_port()
    gp = prepare_gate_paths(
        paths,
        tmp_path / "gate",
        port=port,
        enforce_invocation_budget=True,
    )
    deadline = time.time() + 120.0
    with GateServer(flame_chase_path=fc_path, gate_paths=gp, port=port) as server:
        # First turn opens and charges invocation 1/1.
        opened = server.control_call("open", {"id": "t0", "limit": 1, "deadline_epoch": deadline})
        assert opened["id"] == "t0"
        # Idempotent retry of t0 MUST NOT double-charge.
        reopened = server.control_call("open", {"id": "t0", "limit": 1, "deadline_epoch": deadline})
        assert reopened["token"] == opened["token"]
        server.control_call("close", {"id": "t0"})

        # Second turn MUST be rejected with HTTP 409 budget exceeded!
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            server.control_call("open", {"id": "t1", "limit": 1, "deadline_epoch": deadline})
        assert exc_info.value.code == 409
        body = exc_info.value.read().decode("utf-8")
        assert "agent_invocation_budget_exceeded" in body

        # Requesting stop also blocks /turn/open even with fresh budget.
        request_stop(paths, reason="user_stop")
        with pytest.raises(urllib.error.HTTPError) as stop_exc:
            server.control_call("open", {"id": "t2", "limit": 1, "deadline_epoch": deadline})
        assert stop_exc.value.code == 409
        assert "pipeline_stop_requested" in stop_exc.value.read().decode("utf-8")
