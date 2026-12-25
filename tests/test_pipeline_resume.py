from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from kaggle_agent.adapters.colab import ColabAdapter
from kaggle_agent.adapters.humanize import FixedKRunResult
from kaggle_agent.adapters.kaggle import KaggleAdapter
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.pipeline import (
    reconcile_competition_state,
    refresh_competition_status,
    run_resume_segment,
    stop_competition,
)
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import (
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    record_event,
    save_pipeline_state,
)


def _init_with_data(tmp_path: Path, slug: str = "resume-demo") -> Path:
    paths, _, _ = initialize_competition(
        slug,
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    pd.DataFrame(
        {"Id": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]}
    ).to_csv(paths.data / "train.csv", index=False)
    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=2,
    )
    return paths.root


def test_reconcile_repairs_mlflow_marks_interrupted_and_cleans_orphan_vm(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "rec-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    # exp-00001 committed in MLflow but events.jsonl crashed at EVALUATED
    MLflowTracker(paths).log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.5,
        fold_scores=[0.5, 0.5],
        duration_seconds=1.0,
        git_commit=None,
    )
    record_event(paths, "experiment.evaluated", experiment_id="exp-00001", status="EVALUATED")
    # exp-00002 dangling at RUNNING with no MLflow run
    record_event(paths, "experiment.running", experiment_id="exp-00002", status="RUNNING")

    state = load_pipeline_state(paths)
    state.owned_colab_session = "ka-orphan-vm"
    state.next_experiment_seq = 1  # Intentionally stale
    save_pipeline_state(paths, state)

    stopped: list[str] = []

    def fake_colab(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv[2] == "sessions":
            return subprocess.CompletedProcess(
                argv, 0, stdout="[ka-orphan-vm] m-s-1 | Hardware: CPU | Status: IDLE\n", stderr=""
            )
        if argv[2] == "stop":
            stopped.append(argv[4])
            return subprocess.CompletedProcess(argv, 0, stdout="terminated\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    report = reconcile_competition_state(paths, colab_adapter=ColabAdapter(runner=fake_colab))
    assert report.repaired_committed == ["exp-00001"]
    assert report.marked_interrupted == ["exp-00002"]
    assert report.stopped_orphan_colab == "ka-orphan-vm"
    assert stopped == ["ka-orphan-vm"]

    statuses = latest_experiment_statuses(paths)
    assert statuses["exp-00001"] == "COMMITTED"
    assert statuses["exp-00002"] == "INTERRUPTED"
    updated = load_pipeline_state(paths)
    assert updated.next_experiment_seq == 2
    assert updated.owned_colab_session is None


def test_kaggle_leaderboard_with_next_page_token_and_refresh(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "lb-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )

    def fake_kaggle(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "list" in argv:
            out = json.dumps(
                [
                    {
                        "ref": "https://www.kaggle.com/competitions/lb-demo",
                        "teamCount": 500,
                        "userHasEntered": True,
                        "userRank": 42,
                        "deadline": "2030-01-01T00:00:00",
                    }
                ]
            )
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
        if "submission-limits" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"numAllowedNow": 7}), stderr=""
            )
        if "leaderboard" in argv:
            out = "Next Page Token = ABC\n" + json.dumps([{"teamName": "top1", "score": "0.10000"}])
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
        if "submissions" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="No submissions found\n", stderr="")
        raise AssertionError(f"Unexpected argv: {argv}")

    adapter = KaggleAdapter(runner=fake_kaggle)
    assert adapter.submissions("lb-demo") == []
    res = refresh_competition_status(paths, kaggle_adapter=adapter)
    assert res["warnings"] == []
    meta = load_competition_metadata(paths)
    assert meta.user_rank == 42
    assert meta.team_count == 500
    assert float(meta.top_lb_score) == 0.1
    assert meta.num_allowed_submissions_now == 7


def test_stop_and_resume_segment_uses_previous_state_without_redownload(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "resume-demo")
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "resume-demo")
    MLflowTracker(paths).log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=1.23,
        fold_scores=[1.2, 1.26],
        duration_seconds=2.0,
        git_commit=None,
    )
    state = load_pipeline_state(paths)
    state.best_experiment_id = "exp-00001"
    state.best_score = 1.23
    state.best_metric = "rmse"
    state.best_direction = "minimize"
    state.next_experiment_seq = 2
    save_pipeline_state(paths, state)

    stop_competition(paths, reason="pc_shutdown")
    assert load_pipeline_state(paths).phase == "PAUSED"

    fc_dir = tmp_path / "flame-chase"
    (fc_dir / "_fixed_interrupt").mkdir(parents=True)
    (fc_dir / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    class StubHumanize:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            self.prompts.append(kwargs["task_prompt"])
            return FixedKRunResult(
                exit_code=0,
                status="complete",
                accepted=1,
                turns=1,
                selected_submission_id="sub-00001",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=["sess-a"],
                turn_rows=[],
                review=None,
            )

    import unittest.mock as mock

    stub_hmz = StubHumanize()
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        summary = run_resume_segment(
            paths,
            cfg=AppConfig(),
            flame_chase_path=fc_dir,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            k=1,
            duration_seconds=180,
            review_reserve_seconds=80,
            review_turn_seconds=45,
            use_ai_strategy=False,
            max_segments=1,
            humanize_adapter=stub_hmz,  # type: ignore[arg-type]
        )

    assert summary.reconciliation.contract_verified is True
    assert summary.hma_result.accepted == 1
    assert "STATUS.md" in stub_hmz.prompts[0]
    assert "exp-00001" in (paths.workspace / "STATUS.md").read_text(encoding="utf-8")
    assert load_pipeline_state(paths).phase == "PAUSED"
    assert load_pipeline_state(paths).last_stop_reason == "segment_completed"


def test_resume_archives_stale_fixed_interrupt_between_segments(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "multi-seg-fi")
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "multi-seg-fi")
    stale_fi = paths.workspace / ".fixed-interrupt"
    (stale_fi / "review").mkdir(parents=True)
    (stale_fi / "review" / "ballot.json").write_text('{"old": true}', encoding="utf-8")

    fc_dir = tmp_path / "flame-chase"
    (fc_dir / "_fixed_interrupt").mkdir(parents=True)
    (fc_dir / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    seen_exists_at_start: list[bool] = []

    class StubHumanize:
        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            # Simulate flame-chase native mode requiring .fixed-interrupt not to exist
            seen_exists_at_start.append(stale_fi.exists())
            assert not stale_fi.exists(), ".fixed-interrupt must be cleared before HMA starts"
            stale_fi.mkdir(exist_ok=False)
            (stale_fi / "submit.py").write_text("# seg\n", encoding="utf-8")
            return FixedKRunResult(
                exit_code=0,
                status="complete",
                accepted=1,
                turns=1,
                selected_submission_id="sub-00001",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=["sess-a"],
                turn_rows=[],
                review=None,
            )

    import unittest.mock as mock

    cfg = AppConfig()
    cfg.hma.segment_minutes = 2
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        summary = run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc_dir,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            k=1,
            duration_seconds=360,
            review_reserve_seconds=30,
            review_turn_seconds=20,
            use_ai_strategy=False,
            max_segments=2,
            humanize_adapter=StubHumanize(),  # type: ignore[arg-type]
        )

    assert summary.segments_completed == 2
    assert seen_exists_at_start == [False, False]
    archives = list(paths.sessions.glob("hma-*/previous_fixed_interrupt"))
    assert len(archives) == 2


def test_is_session_not_found_and_gate_reprovisions_dead_colab(tmp_path: Path) -> None:
    from kaggle_agent.adapters.colab import ColabCliError, ColabUsage, is_session_not_found_error
    from kaggle_agent.budget import BudgetState, update_budget_state
    from kaggle_agent.evaluation.gate import KaggleGateState, prepare_gate_paths
    from kaggle_agent.state import CompetitionPaths, load_pipeline_state, save_pipeline_state

    assert is_session_not_found_error(
        ColabCliError("[colab] Session 'ka-demo-abc123' not found.")
    )
    assert not is_session_not_found_error(ColabCliError("SyntaxError in user script"))

    _init_with_data(tmp_path, "reprov-demo")
    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "reprov-demo")
    pstate = load_pipeline_state(paths)
    pstate.owned_colab_session = "ka-reprov-old001"
    save_pipeline_state(paths, pstate)

    import time

    now_ts = time.time()

    def _seed_budget(b: BudgetState) -> None:
        b.active_session_id = "sess-reprov"
        b.owned_vm_session = "ka-reprov-old001"
        b.owned_vm_gpu = "T4"
        b.owned_vm_started_at = now_ts - 60.0
        b.owned_vm_last_accounted_at = now_ts - 60.0
        b.owned_vm_rate_cu_per_hr = 1.32

    update_budget_state(paths, _seed_budget)

    gp = prepare_gate_paths(
        paths,
        tmp_path / "gate",
        port=19999,
        backend="colab",
        colab_session="ka-reprov-old001",
        colab_gpu="T4",
        max_session_cu=35.0,
        max_competition_cu=100.0,
        budget_session_id="sess-reprov",
    )
    import json

    gs = KaggleGateState(json.loads(gp.eval_config_file.read_text(encoding="utf-8")))

    provisioned: list[tuple[str, str | None]] = []

    class FakeColab:
        def usage(self) -> ColabUsage:
            return ColabUsage(
                balance_cu=195.0,
                usage_rate_per_hr=1.32 if provisioned else 0.0,
                active_assignments=1 if provisioned else 0,
                raw_output="",
            )

        def provision(self, name: str, *, gpu: str | None = None, paths: Any = None) -> str:
            provisioned.append((name, gpu))
            st = load_pipeline_state(paths)
            st.owned_colab_session = name
            save_pipeline_state(paths, st)
            return name

    new_name = gs._try_reprovision_colab(
        dead_session="ka-reprov-old001",
        colab_adapter=FakeColab(),
        max_session_cu=35.0,
        max_competition_cu=100.0,
        budget_session_id="sess-reprov",
    )
    assert new_name is not None and new_name != "ka-reprov-old001"
    assert provisioned == [(new_name, "T4")]
    assert gs.config["colab_session"] == new_name
    assert load_pipeline_state(paths).owned_colab_session == new_name


def test_reconcile_excludes_lb_rejected_and_continues_after_incomplete(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "lb-reject-demo")
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "lb-reject-demo")
    tracker = MLflowTracker(paths)
    tracker.log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.50,
        fold_scores=[0.49, 0.51],
        duration_seconds=1.0,
        git_commit=None,
    )
    tracker.log_evaluation(
        experiment_id="exp-00002",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.80,
        fold_scores=[0.79, 0.81],
        duration_seconds=1.0,
        git_commit=None,
    )
    tracker.set_lb_rejected("exp-00001", rejected=True, reason="LB collapsed due to domain shift")

    import pytest

    report = reconcile_competition_state(paths, stop_orphan_colab=False)
    assert report.rebuilt_best_experiment_id == "exp-00002"
    assert load_pipeline_state(paths).best_score == pytest.approx(0.80)

    fc_dir = tmp_path / "flame-chase"
    (fc_dir / "_fixed_interrupt").mkdir(parents=True)
    (fc_dir / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    class StubIncompleteThenComplete:
        def __init__(self) -> None:
            self.calls = 0

        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            self.calls += 1
            return FixedKRunResult(
                exit_code=0,
                status="incomplete" if self.calls == 1 else "complete",
                accepted=2,
                turns=1,
                selected_submission_id="sub-00001",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=["s1"],
                turn_rows=[],
                review=None,
            )

    import unittest.mock as mock

    cfg = AppConfig()
    cfg.hma.segment_minutes = 2
    stub = StubIncompleteThenComplete()
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        summary = run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc_dir,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            k=2,
            duration_seconds=360,
            review_reserve_seconds=30,
            review_turn_seconds=20,
            use_ai_strategy=False,
            max_segments=2,
            humanize_adapter=stub,  # type: ignore[arg-type]
        )

    assert summary.segments_completed == 2
    assert stub.calls == 2


def test_strip_colab_banner_keeps_traceback() -> None:
    from kaggle_agent.adapters.colab import strip_colab_banner

    raw = (
        "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
        "[colab] Run 'colab update' to update.\n"
        '[colab] To silence this check, set "enable_update_check": false in settings.json\n'
        "Traceback (most recent call last):\n"
        "RuntimeError: Remote fold failed (rc=1): ValueError: bad shape\n"
    )
    cleaned = strip_colab_banner(raw)
    assert "A new version" not in cleaned
    assert "enable_update_check" not in cleaned
    assert "ValueError: bad shape" in cleaned


def test_display_script_name_recorded_in_mlflow(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "script-name-demo")
    from kaggle_agent.evaluation.runner import LocalEvaluator
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "script-name-demo")
    tmp_script = tmp_path / "tmp_abc123.py"
    tmp_script.write_text(
        "import json, sys, pandas as pd\n"
        "from pathlib import Path\n"
        "spec = json.loads(Path(sys.argv[sys.argv.index('--fold-spec') + 1]).read_text())\n"
        "va = pd.read_csv(spec['valid_features_path'])\n"
        "out = va[spec['id_columns']].copy()\n"
        "out[spec['prediction_column']] = 0.0\n"
        "out.to_csv(spec['prediction_output_path'], index=False)\n"
        "if spec.get('test_path') and spec.get('test_prediction_output_path'):\n"
        "    te = pd.read_csv(spec['test_path'])\n"
        "    ot = te[spec['id_columns']].copy()\n"
        "    ot[spec['prediction_column']] = 0.0\n"
        "    ot.to_csv(spec['test_prediction_output_path'], index=False)\n",
        encoding="utf-8",
    )
    ev = LocalEvaluator(paths, allow_unisolated_eval=True, isolation_mode="none")
    result = ev.run_experiment(tmp_script, display_script_name="exp111_real_model.py")
    assert result.experiment_id == "exp-00001"
    import sqlite3

    with sqlite3.connect(str(paths.mlflow_db)) as conn:
        row = conn.execute(
            "SELECT value FROM params WHERE key='script_name' ORDER BY run_uuid DESC LIMIT 1"
        ).fetchone()
    assert row is not None and row[0] == "exp111_real_model.py"


def test_status_md_top_runs_excludes_lb_rejected_before_truncation(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "status-top-demo")
    from kaggle_agent.adapters.tracking import MLflowTracker
    from kaggle_agent.memory import refresh_status_md
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "status-top-demo")
    tracker = MLflowTracker(paths)
    for idx, score in enumerate([0.10, 0.20, 0.30], start=1):
        exp_id = f"exp-{idx:05d}"
        tracker.log_evaluation(
            experiment_id=exp_id,
            validation_version=1,
            metric="rmse",
            direction="minimize",
            score=score,
            fold_scores=[score],
            duration_seconds=1.0,
            git_commit=None,
        )
        if idx <= 2:
            tracker.set_lb_rejected(exp_id, rejected=True, reason="lb drop")

    content = refresh_status_md(paths, top_n=2)
    assert "exp-00003" in content
    assert "（完了済み実験なし）" not in content
    top_section = content.split("## 最近の実験")[0]
    assert "`exp-00001`: rmse=0.100000" not in top_section
    assert "`exp-00002`: rmse=0.200000" not in top_section


def test_task_prompt_without_placeholder_preserves_gate_eval_cmd(tmp_path: Path) -> None:
    _init_with_data(tmp_path, "task-prompt-gate")
    from kaggle_agent.state import CompetitionPaths

    paths = CompetitionPaths.for_slug(tmp_path / "competitions", "task-prompt-gate")
    fc_dir = tmp_path / "flame-chase"
    (fc_dir / "_fixed_interrupt").mkdir(parents=True)
    (fc_dir / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    captured_prompts: list[str] = []

    class StubHumanize:
        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            captured_prompts.append(str(kwargs.get("task_prompt", "")))
            return FixedKRunResult(
                exit_code=0,
                status="complete",
                accepted=1,
                turns=1,
                selected_submission_id="sub-00001",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=["sess-t"],
                turn_rows=[],
                review=None,
            )

    import unittest.mock as mock

    cfg = AppConfig()
    cfg.hma.segment_minutes = 2
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc_dir,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            k=1,
            duration_seconds=240,
            review_reserve_seconds=30,
            review_turn_seconds=20,
            use_ai_strategy=False,
            max_segments=1,
            task_prompt="Focus on ECG delta features.",
            humanize_adapter=StubHumanize(),  # type: ignore[arg-type]
        )

    assert len(captured_prompts) == 1
    assert "Focus on ECG delta features." in captured_prompts[0]
    assert "evaluate" in captured_prompts[0]
    assert "DO NOT invoke `colab` directly" in captured_prompts[0]




