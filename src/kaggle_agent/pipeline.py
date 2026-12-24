"""State reconciliation, external status refresh, safe stop, and resume pipeline (§11)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from kaggle_agent.adapters.antigravity import AntigravityAdapter
from kaggle_agent.adapters.colab import ColabAdapter, ColabCliError
from kaggle_agent.adapters.humanize import FixedKRunResult, HumanizeAdapter
from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import load_validation_contract, verify_contract_integrity
from kaggle_agent.evaluation.gate import GateServer, find_free_port, prepare_gate_paths
from kaggle_agent.memory import refresh_status_md, save_checkpoint
from kaggle_agent.state import (
    CompetitionPaths,
    competition_lock,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    record_event,
    save_competition_metadata,
    save_pipeline_state,
    utc_now_iso,
)
from kaggle_agent.strategy import generate_strategy_plan, update_knowledge_summary


@dataclass(frozen=True)
class ReconciliationReport:
    repaired_committed: list[str]
    marked_interrupted: list[str]
    stopped_orphan_colab: str | None
    contract_verified: bool


@dataclass(frozen=True)
class ResumeSummary:
    session_id: str
    colab_session: str | None
    reconciliation: ReconciliationReport
    strategy_objective: str
    strategy_used_ai: bool
    knowledge_updated: bool
    hma_result: FixedKRunResult


def reconcile_competition_state(
    paths: CompetitionPaths,
    *,
    colab_adapter: ColabAdapter | None = None,
    stop_orphan_colab: bool = True,
) -> ReconciliationReport:
    """Reconcile events.jsonl with MLflow, verify contract hashes, and clean owned orphan VMs."""
    repaired_committed: list[str] = []
    marked_interrupted: list[str] = []
    stopped_orphan: str | None = None

    statuses = latest_experiment_statuses(paths)
    mlflow_runs: dict[str, Any] = {}
    if paths.mlflow_db.is_file():
        for run in MLflowTracker(paths).list_runs():
            mlflow_runs[run.experiment_id] = run

    for exp_id, status in sorted(statuses.items()):
        if status in {"QUEUED", "RUNNING", "EVALUATED"}:
            if exp_id in mlflow_runs:
                run = mlflow_runs[exp_id]
                record_event(
                    paths,
                    "reconcile.committed_repaired",
                    experiment_id=exp_id,
                    status="COMMITTED",
                    details={"mlflow_run_id": run.run_id, "score": run.score},
                )
                repaired_committed.append(exp_id)
            else:
                record_event(
                    paths,
                    "reconcile.marked_interrupted",
                    experiment_id=exp_id,
                    status="INTERRUPTED",
                    details={"previous_status": status},
                )
                marked_interrupted.append(exp_id)

    # Ensure pipeline best score / next_experiment_seq never lag behind committed MLflow runs.
    state = load_pipeline_state(paths)
    if mlflow_runs:
        max_seq = max(
            (
                int(eid.split("-")[1])
                for eid in mlflow_runs
                if eid.startswith("exp-") and eid.split("-")[1].isdigit()
            ),
            default=0,
        )
        if state.next_experiment_seq <= max_seq:
            state.next_experiment_seq = max_seq + 1

    # Reconcile owned Colab runtime only (never touches unrelated user sessions).
    if stop_orphan_colab and state.owned_colab_session and colab_adapter is not None:
        owned = state.owned_colab_session
        try:
            active = colab_adapter.sessions()
            if owned in active:
                colab_adapter.stop(owned, paths=paths)
                stopped_orphan = owned
                state.owned_colab_session = None
            else:
                record_event(
                    paths,
                    "reconcile.colab_already_gone",
                    details={"session_name": owned},
                )
                state.owned_colab_session = None
        except ColabCliError as exc:
            record_event(
                paths,
                "reconcile.colab_check_failed",
                details={"session_name": owned, "message": str(exc)[:300]},
            )
    save_pipeline_state(paths, state)

    contract_verified = False
    if paths.validation_file.is_file():
        contract = load_validation_contract(paths)
        verify_contract_integrity(paths, contract)
        contract_verified = True

    return ReconciliationReport(
        repaired_committed=repaired_committed,
        marked_interrupted=marked_interrupted,
        stopped_orphan_colab=stopped_orphan,
        contract_verified=contract_verified,
    )


def refresh_competition_status(
    paths: CompetitionPaths,
    *,
    kaggle_adapter: KaggleAdapter | None = None,
) -> dict[str, Any]:
    """Fetch latest competition rank, team count, leaderboard top score, and daily quota."""
    adapter = kaggle_adapter or KaggleAdapter()
    metadata = load_competition_metadata(paths)
    warnings: list[str] = []

    try:
        info = adapter.find_competition(paths.slug)
        if info is not None:
            metadata.team_count = (
                int(info["teamCount"])
                if isinstance(info.get("teamCount"), int)
                else metadata.team_count
            )
            metadata.deadline = info.get("deadline") or metadata.deadline
            metadata.user_has_entered = (
                bool(info["userHasEntered"])
                if isinstance(info.get("userHasEntered"), bool)
                else metadata.user_has_entered
            )
            metadata.user_rank = (
                int(info["userRank"])
                if isinstance(info.get("userRank"), int)
                else metadata.user_rank
            )
    except KaggleCliError as exc:
        warnings.append(f"list_failed: {exc}")

    try:
        limits = adapter.submission_limits(paths.slug)
        if isinstance(limits.get("numAllowedNow"), int):
            metadata.num_allowed_submissions_now = limits["numAllowedNow"]
    except KaggleCliError as exc:
        warnings.append(f"limits_failed: {exc}")

    try:
        lb = adapter.leaderboard(paths.slug, page_size=5)
        if lb and lb[0].get("score") is not None:
            metadata.top_lb_score = str(lb[0]["score"])
    except KaggleCliError as exc:
        warnings.append(f"leaderboard_failed: {exc}")

    metadata.last_refreshed_at = utc_now_iso()
    save_competition_metadata(paths, metadata)
    refresh_status_md(paths)
    record_event(
        paths,
        "competition.refreshed",
        details={
            "user_rank": metadata.user_rank,
            "team_count": metadata.team_count,
            "top_lb_score": metadata.top_lb_score,
            "num_allowed_submissions_now": metadata.num_allowed_submissions_now,
            "warnings": warnings,
        },
    )
    return {
        "slug": metadata.slug,
        "user_rank": metadata.user_rank,
        "team_count": metadata.team_count,
        "top_lb_score": metadata.top_lb_score,
        "num_allowed_submissions_now": metadata.num_allowed_submissions_now,
        "last_refreshed_at": metadata.last_refreshed_at,
        "warnings": warnings,
    }


def stop_competition(
    paths: CompetitionPaths,
    *,
    colab_adapter: ColabAdapter | None = None,
    reason: str = "user_requested_stop",
) -> str | None:
    """Safely stop any owned Colab session, checkpoint notes, and mark pipeline PAUSED."""
    stopped: str | None = None
    with competition_lock(paths):
        state = load_pipeline_state(paths)
        if state.owned_colab_session and colab_adapter is not None:
            owned = state.owned_colab_session
            colab_adapter.stop(owned, paths=paths)
            stopped = owned
            state = load_pipeline_state(paths)
        state.phase = "PAUSED"
        state.active_session_id = None
        save_pipeline_state(paths, state)
        save_checkpoint(
            paths,
            last_action="実行を停止し、状態を保存した。",
            stop_reason=reason,
            next_steps=[f"`kaggle-agent resume {paths.slug}` で新規探索区間を開始する。"],
            commit_message="Checkpoint state on pause",
        )
        record_event(
            paths,
            "competition.stopped",
            details={"reason": reason, "stopped_colab_session": stopped},
        )
    return stopped


def run_resume_segment(
    paths: CompetitionPaths,
    *,
    cfg: AppConfig,
    flame_chase_path: Path,
    eval_cmd_executable: str,
    config_path: Path | None = None,
    profile: Literal["test", "prod"] = "test",
    compute: Literal["local", "cpu", "colab"] = "cpu",
    gpu: str | None = None,
    k: int | None = None,
    duration_seconds: int = 300,
    review_reserve_seconds: int = 90,
    review_turn_seconds: int = 45,
    rest_seconds: float = 1.0,
    refresh: bool = False,
    use_ai_strategy: bool = True,
    task_prompt: str | None = None,
    kaggle_adapter: KaggleAdapter | None = None,
    agy_adapter: AntigravityAdapter | None = None,
    colab_adapter: ColabAdapter | None = None,
    humanize_adapter: HumanizeAdapter | None = None,
) -> ResumeSummary:
    """Execute the full §11.3 resume flow starting a brand-new HMA fixed-k segment."""
    if not paths.pipeline_file.is_file():
        raise FileNotFoundError(f"Competition {paths.slug!r} is not initialized.")
    if not paths.validation_file.is_file():
        raise FileNotFoundError(f"Validation contract missing for {paths.slug!r}.")

    test_profile = cfg.profiles.test if profile == "test" else None
    first_model = cfg.profiles.test.agy_model
    second_model = cfg.profiles.test.agy_secondary_model
    experiments_per_turn = k if k is not None else cfg.hma.experiments_per_turn

    c_adapter = colab_adapter or (
        ColabAdapter(
            executable=cfg.compute.colab_executable,
            auth=cfg.compute.colab_auth,
            timeout_seconds=cfg.execution.max_experiment_minutes * 60.0,
        )
        if compute in {"cpu", "colab"}
        else None
    )

    reconciliation = reconcile_competition_state(paths, colab_adapter=c_adapter)
    if refresh:
        refresh_competition_status(paths, kaggle_adapter=kaggle_adapter)
    else:
        refresh_status_md(paths)

    plan, used_ai = generate_strategy_plan(
        paths,
        adapter=agy_adapter,
        model=first_model,
        max_segment_minutes=max(1, duration_seconds // 60),
        test_profile=test_profile,
        use_ai=use_ai_strategy,
    )

    session_id = f"hma-{uuid.uuid4().hex[:8]}"
    session_dir = paths.sessions / session_id
    gate_dir = session_dir / "gate"
    hma_run_dir = session_dir / "hma"
    logs_dir = session_dir / "logs"

    state = load_pipeline_state(paths)
    state.phase = "EXPLORING"
    state.active_session_id = session_id
    save_pipeline_state(paths, state)

    owned_session: str | None = None
    knowledge_updated = False
    hma_result: FixedKRunResult | None = None
    stop_reason = "segment_completed"
    try:
        if compute in {"cpu", "colab"} and c_adapter is not None:
            selected_gpu = "CPU" if compute == "cpu" else (gpu or cfg.compute.gpu)
            owned_session = f"ka-{paths.slug[:20]}-{session_id[-6:]}"
            c_adapter.provision(owned_session, gpu=selected_gpu, paths=paths)

        port = find_free_port()
        gate_paths = prepare_gate_paths(
            paths,
            gate_dir,
            port=port,
            backend="colab" if owned_session is not None else "local",
            colab_session=owned_session,
            colab_executable=cfg.compute.colab_executable,
            colab_auth=cfg.compute.colab_auth,
            max_experiment_minutes=cfg.execution.max_experiment_minutes,
        )
        eval_cmd_parts = [
            eval_cmd_executable,
            "evaluate",
            paths.slug,
            "--script",
            "<YOUR_SCRIPT.py>",
            "--gate-route",
            ".fixed-interrupt/route.json",
        ]
        if config_path is not None:
            eval_cmd_parts.extend(["--config", str(config_path.resolve())])
        eval_cmd = " ".join(eval_cmd_parts)

        default_prompt = (
            f"Resume Kaggle competition '{paths.slug}'. "
            "Read AGENTS.md, STATUS.md, STRATEGY.md, KNOWLEDGE.md, and HANDOFF.md first. "
            "Do NOT re-run identical previous experiments. "
            "Build on the existing best code in src/ and evaluate each hypothesis using:\n"
            f"`{eval_cmd}`\n"
            "Only valid, non-duplicate experiments count."
        )
        prompt = task_prompt.replace("{eval_cmd}", eval_cmd) if task_prompt else default_prompt

        hz = humanize_adapter or HumanizeAdapter(
            flame_chase_path=flame_chase_path,
            uvx_executable=cfg.hma.hmz_executable,
        )
        with GateServer(flame_chase_path=flame_chase_path, gate_paths=gate_paths, port=port):
            hma_result = hz.run_fixed_k(
                workspace=paths.workspace,
                task_prompt=prompt,
                first_model=first_model,
                second_model=second_model,
                gate_config_file=gate_paths.gate_config_file,
                run_dir=hma_run_dir,
                logs_dir=logs_dir,
                max_valid_submissions_per_session=experiments_per_turn,
                active_time_limit_seconds=float(duration_seconds),
                review_reserve_seconds=float(review_reserve_seconds),
                review_turn_seconds=float(review_turn_seconds),
                finalize_reserve_seconds=10.0,
                cleanup_reserve_seconds=15.0,
                rest_seconds=rest_seconds,
                poll_seconds=0.5,
                test_profile=test_profile,
            )
    except BaseException:
        stop_reason = "segment_error"
        raise
    finally:
        if owned_session is not None and c_adapter is not None and cfg.compute.stop_on_exit:
            c_adapter.stop(owned_session, paths=paths)
        knowledge_updated = update_knowledge_summary(
            paths,
            adapter=agy_adapter,
            model=first_model,
            test_profile=test_profile,
            use_ai=use_ai_strategy and stop_reason == "segment_completed",
        )
        end_state = load_pipeline_state(paths)
        end_state.phase = "PAUSED"
        end_state.active_session_id = None
        save_pipeline_state(paths, end_state)
        accepted_count = hma_result.accepted if hma_result else 0
        save_checkpoint(
            paths,
            last_action=f"探索区間 `{session_id}` を終了（accepted={accepted_count}）。",
            stop_reason=stop_reason,
            next_steps=[f"`kaggle-agent resume {paths.slug}` で次区間を開始する。"],
            artifacts=[str(session_dir / "hma" / "result.json"), "STATUS.md", "KNOWLEDGE.md"],
            commit_message=f"Save checkpoint after {session_id}",
        )

    assert hma_result is not None
    return ResumeSummary(
        session_id=session_id,
        colab_session=owned_session,
        reconciliation=reconciliation,
        strategy_objective=plan.objective,
        strategy_used_ai=used_ai,
        knowledge_updated=knowledge_updated,
        hma_result=hma_result,
    )
