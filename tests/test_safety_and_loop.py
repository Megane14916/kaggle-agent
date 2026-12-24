from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import pytest

from kaggle_agent.adapters.antigravity import AntigravityAdapter, AntigravityError
from kaggle_agent.adapters.humanize import FixedKRunResult, HumanizeAdapter
from kaggle_agent.adapters.nvidia_kaggle import NvidiaKaggleAdapter
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.budget import BudgetExceededError, SessionBudgetTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.auto_contract import (
    UnsupportedCompetitionError,
    propose_and_create_contract,
)
from kaggle_agent.evaluation.contract import (
    build_data_manifest,
    create_validation_contract,
    verify_contract_integrity,
)
from kaggle_agent.evaluation.runner import (
    ExperimentExecutionError,
    LocalEvaluator,
    create_source_bundle,
    safe_extract_bundle,
)
from kaggle_agent.isolation import IsolationError, build_sanitized_env, resolve_isolation
from kaggle_agent.leaderboard import analyze_leaderboard_position, compute_medal_thresholds
from kaggle_agent.pipeline import (
    detect_stagnation,
    reconcile_competition_state,
    run_resume_segment,
    stop_competition,
)
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import load_pipeline_state, save_pipeline_state
from kaggle_agent.strategy import generate_strategy_plan


def _make_comp(tmp_path: Path, slug: str = "safe-demo") -> Any:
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
            "grp": ["a", "a", "b", "b", "c", "c"],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [10.0, 12.0, 20.0, 22.0, 30.0, 32.0],
        }
    ).to_csv(paths.data / "train.csv", index=False)
    build_data_manifest(paths)
    return paths


def test_ai_budget_blocks_indirect_invocations_and_gpu_forbidden_in_test(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths = _make_comp(tmp_path, "budget-demo")
    tracker = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.test,
        compute=cfg.compute,
        total_wall_seconds=300.0,
        finalize_reserve_seconds=30.0,
        max_agent_invocations=2,
    )
    tracker.reserve_agent_invocations(1, role="strategist")
    tracker.reserve_agent_invocations(1, role="knowledge_summarizer")
    with pytest.raises(BudgetExceededError):
        tracker.reserve_agent_invocations(1, role="hma_fixed_k")

    # Test profile forbids GPU without explicit permission.
    with pytest.raises(BudgetExceededError, match="forbidden"):
        tracker.check_cu_for_segment(gpu="L4", balance_cu=100.0, planned_minutes=30.0)

    # Insufficient balance & session/competition caps enforced when GPU allowed.
    gpu_tracker = SessionBudgetTracker(
        paths=paths,
        profile=cfg.profiles.prod,
        compute=cfg.compute,
        total_wall_seconds=3600.0,
        finalize_reserve_seconds=60.0,
        allow_gpu=True,
        max_session_cu=2.0,
        max_competition_cu=5.0,
    )
    with pytest.raises(BudgetExceededError, match="Insufficient"):
        gpu_tracker.check_cu_for_segment(gpu="L4", balance_cu=0.5, planned_minutes=30.0)
    with pytest.raises(BudgetExceededError, match="Session CU"):
        gpu_tracker.check_cu_for_segment(gpu="L4", balance_cu=100.0, planned_minutes=60.0)

    # Conservative fallback estimate when balance is None.
    delta = gpu_tracker.record_cu_spent(
        gpu="T4", elapsed_seconds=1800.0, balance_before=None, balance_after=None
    )
    assert delta == pytest.approx(1.0)


def test_prod_profile_uses_prod_models_and_preflight_model_check() -> None:
    cfg = AppConfig()
    assert cfg.get_profile("prod").agy_model != cfg.get_profile("test").agy_model
    assert cfg.get_profile("prod").allow_unisolated_eval is False

    def fake_models(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout="gemini-4-hydrogen-low\tGemini Hydrogen (Low)\n", stderr=""
        )

    adapter = AntigravityAdapter(runner=fake_models)
    with pytest.raises(AntigravityError, match="not listed"):
        adapter.run_headless(
            "hi",
            model="gemini-4-hydrogen-medium",
            profile=cfg.get_profile("prod"),
            verify_model_available=True,
        )


def test_isolation_strips_secrets_and_prod_rejects_unisolated_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "secret-token-value")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secret/adc.json")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://internal")
    env = build_sanitized_env(tmp_path)
    assert "KAGGLE_API_TOKEN" not in env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env
    assert "MLFLOW_TRACKING_URI" not in env
    assert env["HOME"] == str(tmp_path / ".home")
    assert os.path.isdir(env["TMPDIR"])

    with mock.patch("kaggle_agent.isolation.shutil.which", return_value=None):
        with mock.patch("kaggle_agent.isolation._docker_ready", return_value=False):
            with pytest.raises(IsolationError, match="allow_unisolated_eval=False"):
                resolve_isolation("auto", allow_unisolated=False)
            plan = resolve_isolation("auto", allow_unisolated=True)
            assert plan.level == "restricted_env"
            assert plan.strong_isolation is False


def test_total_experiment_timeout_applies_across_all_folds(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "timeout-demo")
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=3,
    )
    slow_script = paths.src_dir / "slow.py"
    slow_script.write_text(
        """import argparse, json, time
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
time.sleep(0.8)
valid = pd.read_csv(spec["valid_features_path"])
out = valid[spec["id_columns"]].copy()
out[spec["prediction_column"]] = 20.0
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )
    # Each fold sleeps 0.8s; 3 folds need ~2.4s, so 1.2s total deadline MUST fail!
    evaluator = LocalEvaluator(paths, timeout_seconds=1.2, allow_unisolated_eval=True)
    with pytest.raises(ExperimentExecutionError):
        evaluator.run_experiment(slow_script)


def test_verify_contract_integrity_detects_actual_data_file_change(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "tamper-data")
    contract = create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=3,
    )
    verify_contract_integrity(paths, contract)
    # Modify train.csv WITHOUT modifying data_manifest.json!
    train_csv = paths.data / "train.csv"
    train_csv.write_text(train_csv.read_text() + "99,z,9.0,99.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Actual data directory hash mismatch"):
        verify_contract_integrity(paths, contract)


def test_group_kfold_and_auto_contract_proposal(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "auto-demo")

    # Supported GroupKFold proposal works.
    def ok_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        proposal = {
            "supported": True,
            "task_type": "regression",
            "target": "y",
            "id_columns": ["Id"],
            "metric": "rmse",
            "cv_strategy": "group_kfold",
            "group_column": "grp",
            "n_splits": 3,
            "leakage_notes": ["Keep groups intact across folds"],
        }
        env = {"status": "SUCCESS", "response": json.dumps(proposal), "structured_output": proposal}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    contract = propose_and_create_contract(
        paths,
        adapter=AntigravityAdapter(runner=ok_runner),
        model="gemini-4-hydrogen-low",
    )
    assert contract.cv_strategy == "group_kfold"
    assert contract.group_column == "grp"
    folds = pd.read_parquet(paths.folds_file).merge(pd.read_csv(paths.data / "train.csv"), on="Id")
    assert (folds.groupby("grp")["fold"].nunique() == 1).all()

    # Unsupported competition rejected explicitly.
    def unsup_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        proposal = {"supported": False, "unsupported_reason": "Time-series forecasting"}
        env = {"status": "SUCCESS", "response": json.dumps(proposal), "structured_output": proposal}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    with pytest.raises(UnsupportedCompetitionError, match="Time-series"):
        propose_and_create_contract(
            paths,
            adapter=AntigravityAdapter(runner=unsup_runner),
            model="gemini-4-hydrogen-low",
        )


def test_multifile_source_bundle_and_traversal_rejection(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "features.py").write_text("VAL = 42\n", encoding="utf-8")
    (src / ".env").write_text("SECRET=1\n", encoding="utf-8")
    archive = tmp_path / "bundle.tar.gz"
    included = create_source_bundle(src, archive)
    assert included == ["pkg/features.py"]

    dest = tmp_path / "extract"
    safe_extract_bundle(archive, dest)
    assert (dest / "pkg" / "features.py").is_file()

    # Malicious traversal archive must be rejected.
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tf:
        data = b"pwn"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        import io

        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ExperimentExecutionError, match="Unsafe source bundle"):
        safe_extract_bundle(evil, tmp_path / "safe_dest")


def test_nvidia_kaggle_caps_and_untrusted_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "stub-token")
    paths = _make_comp(tmp_path, "intel-demo")
    fake_repo = tmp_path / "nvidia-kaggle"
    scripts = fake_repo / "skills" / "nvidia-kaggle-skill" / "scripts"
    scripts.mkdir(parents=True)
    for name in (
        "fetch_competition_info.py",
        "fetch_dataset_info.py",
        "fetch_leaderboard_writeups.py",
        "discussion_ingest.py",
        "discussion_query.py",
        "kernel_ingest.py",
        "kernel_query.py",
    ):
        (scripts / name).write_text("# stub\n", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="sample intel finding", stderr="")

    adapter = NvidiaKaggleAdapter(skill_repo_path=fake_repo, runner=fake_runner)
    manifest = adapter.gather_research(paths, max_public_notebooks=3, max_discussions=7)
    assert manifest["provider"] == "nvidia-kaggle"
    assert all(item["untrusted"] is True for item in manifest["items"])
    # Verified real script CLI flags: ingest uses --max-pages/--page-size, query uses --limit,
    # writeups takes slug only (no --limit).
    k_ingest = next(c for c in calls if "kernel_ingest.py" in c[1])
    assert "--max-pages" in k_ingest and "--page-size" in k_ingest and "--limit" not in k_ingest
    d_ingest = next(c for c in calls if "discussion_ingest.py" in c[1])
    assert "--max-pages" in d_ingest and "--page-size" in d_ingest and "--limit" not in d_ingest
    w_fetch = next(c for c in calls if "fetch_leaderboard_writeups.py" in c[1])
    assert "--limit" not in w_fetch
    assert any("3" in c for c in calls if "kernel_query.py" in c[1])
    assert any("7" in c for c in calls if "discussion_query.py" in c[1])
    # PUBLIC_INTEL.md digest is written and carries actual content + untrusted warning.
    assert paths.public_intel_file.is_file()
    intel_md = paths.public_intel_file.read_text(encoding="utf-8")
    assert "sample intel finding" in intel_md
    assert "untrusted_external_data" in intel_md


def test_medal_thresholds_and_non_medal_competition() -> None:
    t = compute_medal_thresholds(1000)
    assert t is not None and t.gold_rank == 12 and t.silver_rank == 50 and t.bronze_rank == 100

    non_medal = analyze_leaderboard_position(
        category="Getting Started",
        reward="Knowledge",
        team_count=4324,
        user_rank=100,
        user_score=0.12,
        top_score=0.0,
        direction="minimize",
        best_cv=0.15,
    )
    assert non_medal["medal_eligible"] is False
    assert non_medal["medal_thresholds"] is None

    featured = analyze_leaderboard_position(
        category="Featured",
        reward="$100,000",
        team_count=1000,
        user_rank=20,
        user_score=0.81,
        top_score=0.90,
        direction="maximize",
        medal_scores={"gold": 0.85, "silver": 0.80, "bronze": 0.75},
        best_cv=0.82,
    )
    assert featured["medal_eligible"] is True
    assert featured["top_percent"] == 2.0
    assert featured["medal_score_gaps"]["gold"] == pytest.approx(0.04)


def test_reconcile_distinguishes_research_best_vs_submittable_and_version(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "rec-best")
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=2,
        version=2,
    )
    tracker = MLflowTracker(paths)
    # Old v1 run has artificially lower score -> MUST be ignored!
    tracker.log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse",
        direction="minimize",
        score=0.001,
        fold_scores=[0.001, 0.001],
        duration_seconds=1.0,
        git_commit=None,
    )
    # v2 best research run WITHOUT test_preds.csv
    tracker.log_evaluation(
        experiment_id="exp-00002",
        validation_version=2,
        metric="rmse",
        direction="minimize",
        score=0.10,
        fold_scores=[0.10, 0.10],
        duration_seconds=1.0,
        git_commit=None,
        tags={"kaggle_agent.has_test_preds": "false"},
    )
    # v2 submittable run WITH test_preds.csv
    tracker.log_evaluation(
        experiment_id="exp-00003",
        validation_version=2,
        metric="rmse",
        direction="minimize",
        score=0.20,
        fold_scores=[0.20, 0.20],
        duration_seconds=1.0,
        git_commit=None,
        tags={"kaggle_agent.has_test_preds": "true"},
    )
    # Corrupt pipeline state as if power died before pipeline.json updated.
    state = load_pipeline_state(paths)
    state.best_experiment_id = None
    state.best_score = None
    state.next_experiment_seq = 1
    save_pipeline_state(paths, state)

    report = reconcile_competition_state(paths)
    assert report.rebuilt_best_experiment_id == "exp-00002"
    assert report.rebuilt_best_submittable_id == "exp-00003"
    recovered = load_pipeline_state(paths)
    assert recovered.next_experiment_seq == 4
    assert recovered.best_submittable_experiment_id == "exp-00003"


def test_stop_saves_checkpoint_even_if_colab_stop_fails(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "stop-fail")
    state = load_pipeline_state(paths)
    state.owned_colab_session = "ka-vm-1"
    save_pipeline_state(paths, state)

    class FailingColab:
        def stop(self, name: str, *, paths: Any = None) -> None:
            raise RuntimeError("network lost during stop")

    stopped = stop_competition(
        paths,
        colab_adapter=FailingColab(),
        reason="ctrl_c",  # type: ignore[arg-type]
    )
    assert stopped is None
    after = load_pipeline_state(paths)
    assert after.phase == "PAUSED"
    assert after.last_stop_reason == "ctrl_c"
    assert (paths.workspace / "HANDOFF.md").is_file()


def test_strategy_strips_hallucinated_ids_and_detects_stagnation(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "stag-demo")
    tracker = MLflowTracker(paths)
    for i, score in enumerate((1.0, 1.1, 1.2, 1.3), 1):
        tracker.log_evaluation(
            experiment_id=f"exp-{i:05d}",
            validation_version=1,
            metric="rmse",
            direction="minimize",
            score=score,
            fold_scores=[score],
            duration_seconds=1.0,
            git_commit=None,
        )
    stagnated, count = detect_stagnation(tracker.list_runs(), direction="minimize", threshold=3)
    assert stagnated is True and count == 3

    def runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        plan = {
            "objective": "別系統モデルへ切替",
            "rationale": "停滞中",
            "hypotheses": ["特徴量再設計"],
            "avoid": [],
            "segment_minutes": 15,
            "submission_intent": "none",
            "evidence_refs": ["exp-00001", "exp-99999"],
        }
        env = {"status": "SUCCESS", "response": json.dumps(plan), "structured_output": plan}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    plan, used_ai = generate_strategy_plan(
        paths,
        adapter=AntigravityAdapter(runner=runner),
        model="gemini-4-hydrogen-low",
        max_segment_minutes=30,
        stagnated=True,
        stagnation_count=3,
    )
    assert used_ai is True
    assert plan.evidence_refs == ["exp-00001"]


def test_hma_nonzero_exit_never_treated_as_complete(tmp_path: Path) -> None:
    fc = tmp_path / "fc"
    fc.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Even if a stale result.json says complete, non-zero exit code MUST yield failed!
    (run_dir / "result.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")

    def failing_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "check" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="hmz crashed")

    adapter = HumanizeAdapter(flame_chase_path=fc, runner=failing_runner)
    res = adapter.run_fixed_k(
        workspace=ws,
        task_prompt="hi",
        first_model="gemini-4-hydrogen-low",
        second_model="gemini-helium-low",
        gate_config_file=tmp_path / "gate.json",
        run_dir=run_dir,
        logs_dir=tmp_path / "logs",
        max_valid_submissions_per_session=1,
        active_time_limit_seconds=180,
        review_reserve_seconds=80,
        review_turn_seconds=45,
        finalize_reserve_seconds=10,
        cleanup_reserve_seconds=15,
    )
    assert res.status == "failed"
    assert res.exit_code == 1


def test_outer_strategy_loop_runs_multiple_segments(tmp_path: Path) -> None:
    paths = _make_comp(tmp_path, "loop-demo")
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=2,
    )
    fc = tmp_path / "fc"
    (fc / "_fixed_interrupt").mkdir(parents=True)
    (fc / "_fixed_interrupt" / "evaluator.py").write_text("# stub\n", encoding="utf-8")

    class CountingHumanize:
        def __init__(self) -> None:
            self.calls = 0

        def run_fixed_k(self, **kwargs: Any) -> FixedKRunResult:
            self.calls += 1
            return FixedKRunResult(
                exit_code=0,
                status="complete",
                accepted=1,
                turns=1,
                selected_submission_id=f"sub-{self.calls:05d}",
                models_seen=["gemini-4-hydrogen-low"],
                sessions_seen=[f"s-{self.calls}"],
                turn_rows=[],
                review=None,
            )

    hz = CountingHumanize()
    with mock.patch("kaggle_agent.pipeline.GateServer") as mock_gate:
        mock_gate.return_value.__enter__.return_value = mock.MagicMock()
        summary = run_resume_segment(
            paths,
            cfg=AppConfig(),
            flame_chase_path=fc,
            eval_cmd_executable="kaggle-agent",
            compute="local",
            k=1,
            duration_seconds=500,
            max_segments=2,
            use_ai_strategy=False,
            humanize_adapter=hz,  # type: ignore[arg-type]
        )
    assert summary.segments_completed == 2
    assert hz.calls == 2
    assert load_pipeline_state(paths).phase == "PAUSED"
