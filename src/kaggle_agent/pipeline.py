"""State reconciliation, LB/research refresh, safe stop, and outer strategy loop (§11)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from kaggle_agent.adapters.antigravity import AntigravityAdapter
from kaggle_agent.adapters.colab import ColabAdapter, ColabCliError
from kaggle_agent.adapters.humanize import (
    FixedKRunResult,
    HumanizeAdapter,
    terminate_process_group,
)
from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.adapters.nvidia_kaggle import NvidiaKaggleAdapter
from kaggle_agent.adapters.tracking import LoggedRun, MLflowTracker
from kaggle_agent.budget import BudgetExceededError, SessionBudgetTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import load_validation_contract, verify_contract_integrity
from kaggle_agent.evaluation.gate import GateServer, find_free_port, prepare_gate_paths
from kaggle_agent.evaluation.metrics import is_better_score
from kaggle_agent.leaderboard import analyze_leaderboard_position, record_lb_snapshot
from kaggle_agent.memory import refresh_status_md, save_checkpoint
from kaggle_agent.state import (
    CompetitionPaths,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    read_json,
    record_event,
    run_lock,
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
    rebuilt_best_experiment_id: str | None
    rebuilt_best_submittable_id: str | None


@dataclass(frozen=True)
class ResumeSummary:
    session_id: str
    colab_session: str | None
    reconciliation: ReconciliationReport
    strategy_objective: str
    strategy_used_ai: bool
    knowledge_updated: bool
    hma_result: FixedKRunResult
    segments_completed: int = 1
    budget_snapshot: dict[str, Any] | None = None


def detect_stagnation(runs: list[LoggedRun], *, direction: str, threshold: int) -> tuple[bool, int]:
    """Return `(is_stagnated, experiments_since_last_improvement)`."""
    if not runs or threshold < 1:
        return False, 0
    ordered = sorted(runs, key=lambda r: r.experiment_id)
    best: float | None = None
    since_best = 0
    for run in ordered:
        if is_better_score(run.score, best, direction):  # type: ignore[arg-type]
            best = run.score
            since_best = 0
        else:
            since_best += 1
    return since_best >= threshold, since_best


def reconcile_competition_state(
    paths: CompetitionPaths,
    *,
    colab_adapter: ColabAdapter | None = None,
    stop_orphan_colab: bool = True,
) -> ReconciliationReport:
    """Reconstruct state from MLflow (truth source), verify data hashes, clean orphan VMs."""
    repaired_committed: list[str] = []
    marked_interrupted: list[str] = []
    stopped_orphan: str | None = None

    active_version: int | None = None
    active_direction: str | None = None
    if paths.validation_file.is_file():
        contract = load_validation_contract(paths)
        active_version = contract.version
        active_direction = contract.direction

    statuses = latest_experiment_statuses(paths)
    all_runs: dict[str, LoggedRun] = {}
    version_runs: list[LoggedRun] = []
    if paths.mlflow_db.is_file():
        tracker = MLflowTracker(paths)
        for run in tracker.list_runs():
            all_runs[run.experiment_id] = run
        version_runs = (
            tracker.list_runs(validation_version=active_version)
            if active_version is not None
            else list(all_runs.values())
        )

    for exp_id, status in sorted(statuses.items()):
        if status in {"QUEUED", "RUNNING", "EVALUATED"}:
            if exp_id in all_runs:
                run = all_runs[exp_id]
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

    # Rebuild best research score AND best submittable score from MLflow (active version only!).
    state = load_pipeline_state(paths)
    if all_runs:
        max_seq = max(
            (
                int(eid.split("-")[1])
                for eid in all_runs
                if eid.startswith("exp-") and eid.split("-")[1].isdigit()
            ),
            default=0,
        )
        if state.next_experiment_seq <= max_seq:
            state.next_experiment_seq = max_seq + 1

    best_research: LoggedRun | None = None
    best_submittable: LoggedRun | None = None
    if version_runs and active_direction is not None:
        reverse = active_direction == "maximize"
        sorted_runs = sorted(version_runs, key=lambda r: r.score, reverse=reverse)
        best_research = sorted_runs[0]
        state.best_experiment_id = best_research.experiment_id
        state.best_score = best_research.score
        state.best_metric = best_research.metric
        state.best_direction = active_direction  # type: ignore[assignment]
        state.best_validation_version = active_version
        sub_runs = [r for r in sorted_runs if r.has_test_preds]
        if sub_runs:
            best_submittable = sub_runs[0]
            state.best_submittable_experiment_id = best_submittable.experiment_id
            state.best_submittable_score = best_submittable.score
        else:
            state.best_submittable_experiment_id = None
            state.best_submittable_score = None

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
        rebuilt_best_experiment_id=best_research.experiment_id if best_research else None,
        rebuilt_best_submittable_id=best_submittable.experiment_id if best_submittable else None,
    )


def refresh_competition_status(
    paths: CompetitionPaths,
    *,
    kaggle_adapter: KaggleAdapter | None = None,
) -> dict[str, Any]:
    """Fetch latest competition rank, team count, leaderboard, quota, and medal analysis."""
    adapter = kaggle_adapter or KaggleAdapter()
    metadata = load_competition_metadata(paths)
    state = load_pipeline_state(paths)
    warnings: list[str] = []
    any_ok = False

    try:
        info = adapter.find_competition(paths.slug)
        if info is not None:
            any_ok = True
            metadata.category = info.get("category") or metadata.category
            metadata.reward = info.get("reward") or metadata.reward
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
            any_ok = True
            metadata.num_allowed_submissions_now = limits["numAllowedNow"]
    except KaggleCliError as exc:
        warnings.append(f"limits_failed: {exc}")

    top_score_float: float | None = None
    try:
        lb = adapter.leaderboard(paths.slug, page_size=20)
        if lb and lb[0].get("score") is not None:
            any_ok = True
            metadata.top_lb_score = str(lb[0]["score"])
            try:
                top_score_float = float(metadata.top_lb_score)
            except ValueError:
                top_score_float = None
    except KaggleCliError as exc:
        warnings.append(f"leaderboard_failed: {exc}")

    if any_ok:
        metadata.last_refreshed_at = utc_now_iso()
    save_competition_metadata(paths, metadata)

    user_score_float: float | None = None
    if metadata.public_lb_score:
        try:
            user_score_float = float(metadata.public_lb_score)
        except ValueError:
            user_score_float = None

    lb_analysis = analyze_leaderboard_position(
        category=metadata.category,
        reward=metadata.reward,
        team_count=metadata.team_count,
        user_rank=metadata.user_rank,
        user_score=user_score_float,
        top_score=top_score_float,
        direction=state.best_direction,
        best_cv=state.best_score,
        is_stale=not any_ok,
        fetched_at=metadata.last_refreshed_at or metadata.fetched_at,
    )
    record_lb_snapshot(paths, lb_analysis)
    refresh_status_md(paths)
    record_event(
        paths,
        "competition.refreshed",
        details={
            "user_rank": metadata.user_rank,
            "team_count": metadata.team_count,
            "top_lb_score": metadata.top_lb_score,
            "num_allowed_submissions_now": metadata.num_allowed_submissions_now,
            "is_stale": not any_ok,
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
        "is_stale": not any_ok,
        "leaderboard_analysis": lb_analysis,
        "warnings": warnings,
    }


def stop_competition(
    paths: CompetitionPaths,
    *,
    colab_adapter: ColabAdapter | None = None,
    reason: str = "user_requested_stop",
) -> str | None:
    """Terminate active HMA process group, stop owned Colab VM, and checkpoint safely."""
    killed_pid: int | None = None
    if paths.active_pid_file.is_file():
        try:
            pid_info = read_json(paths.active_pid_file)
            pid = pid_info.get("pid")
            if isinstance(pid, int) and terminate_process_group(pid):
                killed_pid = pid
        except (OSError, ValueError):
            pass
        paths.active_pid_file.unlink(missing_ok=True)

    stopped: str | None = None
    colab_error: str | None = None
    state = load_pipeline_state(paths)
    if state.owned_colab_session and colab_adapter is not None:
        owned = state.owned_colab_session
        try:
            colab_adapter.stop(owned, paths=paths)
            stopped = owned
        except Exception as exc:
            # Never skip checkpoint/state persistence even if GPU release fails!
            colab_error = str(exc)[:300]
            record_event(
                paths,
                "colab.stop_failed",
                details={"session_name": owned, "error": colab_error},
            )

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
        details={
            "reason": reason,
            "killed_hma_pid": killed_pid,
            "stopped_colab_session": stopped,
            "colab_stop_error": colab_error,
        },
    )
    return stopped


def _execute_hma_segment(
    paths: CompetitionPaths,
    *,
    cfg: AppConfig,
    flame_chase_path: Path,
    eval_cmd_executable: str,
    config_path: Path | None,
    profile_name: Literal["test", "prod"],
    compute: Literal["local", "cpu", "colab"],
    selected_gpu: str,
    experiments_per_turn: int,
    segment_seconds: float,
    review_reserve_seconds: float,
    review_turn_seconds: float,
    rest_seconds: float,
    plan_text: str,
    budget: SessionBudgetTracker,
    owned_session: str | None,
    task_prompt: str | None,
    humanize_adapter: HumanizeAdapter | None,
) -> tuple[str, FixedKRunResult]:
    active_profile = cfg.get_profile(profile_name)
    session_id = f"hma-{uuid.uuid4().hex[:8]}"
    session_dir = paths.sessions / session_id
    gate_dir = session_dir / "gate"
    hma_run_dir = session_dir / "hma"
    logs_dir = session_dir / "logs"

    state = load_pipeline_state(paths)
    state.phase = "EXPLORING"
    state.active_session_id = session_id
    save_pipeline_state(paths, state)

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
        isolation_mode=cfg.compute.isolation_mode,
        allow_unisolated_eval=active_profile.allow_unisolated_eval,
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
        f"Work on Kaggle competition '{paths.slug}'. "
        "Read AGENTS.md, STATUS.md, STRATEGY.md, KNOWLEDGE.md, and HANDOFF.md first. "
        f"Current strategy focus:\n{plan_text}\n"
        "Do NOT re-run identical previous experiments. "
        "Evaluate each candidate using:\n"
        f"`{eval_cmd}`\n"
        "The trusted gate executes your script, logs MLflow, and returns structured CV feedback "
        "(cv_score, fold_scores, delta_from_best, improved). "
        "Only valid, non-duplicate experiments count toward session handoff."
    )
    prompt = task_prompt.replace("{eval_cmd}", eval_cmd) if task_prompt else default_prompt

    hz = humanize_adapter or HumanizeAdapter(
        flame_chase_path=flame_chase_path,
        uvx_executable=cfg.hma.hmz_executable,
        hmz_version=cfg.hma.hmz_version,
    )
    max_turns_allowed = max(1, min(3, budget.remaining_agent_invocations))
    with GateServer(flame_chase_path=flame_chase_path, gate_paths=gate_paths, port=port):
        result = hz.run_fixed_k(
            workspace=paths.workspace,
            task_prompt=prompt,
            first_model=active_profile.agy_model,
            second_model=active_profile.agy_secondary_model,
            gate_config_file=gate_paths.gate_config_file,
            run_dir=hma_run_dir,
            logs_dir=logs_dir,
            max_valid_submissions_per_session=experiments_per_turn,
            active_time_limit_seconds=segment_seconds,
            review_reserve_seconds=review_reserve_seconds,
            review_turn_seconds=review_turn_seconds,
            finalize_reserve_seconds=10.0,
            cleanup_reserve_seconds=15.0,
            rest_seconds=rest_seconds,
            poll_seconds=0.5,
            profile=active_profile,
            budget=budget,
            pid_file=paths.active_pid_file,
            max_expected_turns=max_turns_allowed,
        )
    return session_id, result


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
    allow_gpu: bool | None = None,
    k: int | None = None,
    duration_seconds: int | None = None,
    review_reserve_seconds: int = 90,
    review_turn_seconds: int = 45,
    rest_seconds: float = 1.0,
    refresh: bool = False,
    gather_intel: bool = False,
    use_ai_strategy: bool = True,
    max_segments: int = 1,
    task_prompt: str | None = None,
    kaggle_adapter: KaggleAdapter | None = None,
    nvidia_adapter: NvidiaKaggleAdapter | None = None,
    agy_adapter: AntigravityAdapter | None = None,
    colab_adapter: ColabAdapter | None = None,
    humanize_adapter: HumanizeAdapter | None = None,
) -> ResumeSummary:
    """Execute reconciled outer strategy loop starting fresh HMA fixed-k segments."""
    if not paths.pipeline_file.is_file():
        raise FileNotFoundError(f"Competition {paths.slug!r} is not initialized.")
    if not paths.validation_file.is_file():
        raise FileNotFoundError(f"Validation contract missing for {paths.slug!r}.")

    active_profile = cfg.get_profile(profile)
    selected_gpu = "CPU" if compute in {"local", "cpu"} else (gpu or cfg.compute.gpu or "CPU")
    total_wall = float(
        duration_seconds
        if duration_seconds is not None
        else cfg.execution.default_duration_minutes * 60
    )
    finalize_reserve = float(cfg.execution.finalize_reserve_minutes * 60)
    if finalize_reserve >= total_wall:
        finalize_reserve = max(0.0, total_wall * 0.2)

    budget = SessionBudgetTracker(
        paths=paths,
        profile=active_profile,
        compute=cfg.compute,
        total_wall_seconds=total_wall,
        finalize_reserve_seconds=finalize_reserve,
        allow_gpu=allow_gpu,
    )
    if compute in {"cpu", "colab"}:
        budget.check_gpu_allowed(selected_gpu)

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

    with run_lock(paths):
        reconciliation = reconcile_competition_state(paths, colab_adapter=c_adapter)
        if refresh:
            refresh_competition_status(paths, kaggle_adapter=kaggle_adapter)
        else:
            refresh_status_md(paths)

        if gather_intel:
            nv = nvidia_adapter or NvidiaKaggleAdapter(
                skill_repo_path=cfg.research.nvidia_kaggle_path
            )
            nv.gather_research(
                paths,
                max_public_notebooks=cfg.research.max_public_notebooks,
                max_discussions=cfg.research.max_discussions,
                kaggle_fallback=kaggle_adapter or KaggleAdapter(),
            )

        owned_session: str | None = None
        balance_before: float | None = None
        measured_rate: float | None = None
        if compute in {"cpu", "colab"} and c_adapter is not None:
            try:
                usage = c_adapter.usage()
                balance_before = usage.balance_cu
                measured_rate = usage.usage_rate_per_hr
            except ColabCliError:
                balance_before = None
            budget.check_cu_for_segment(
                gpu=selected_gpu,
                balance_cu=balance_before,
                planned_minutes=budget.remaining_total_seconds / 60.0,
                measured_rate_per_hr=measured_rate,
            )

        last_session_id = ""
        last_result: FixedKRunResult | None = None
        last_objective = ""
        last_used_ai = False
        knowledge_updated = False
        segments_completed = 0
        stop_reason = "segment_completed"
        provision_start = 0.0

        try:
            if compute in {"cpu", "colab"} and c_adapter is not None:
                provision_start = budget.elapsed_seconds
                owned_session = f"ka-{paths.slug[:20]}-{uuid.uuid4().hex[:6]}"
                c_adapter.provision(owned_session, gpu=selected_gpu, paths=paths)

            for seg_idx in range(max(1, max_segments)):
                if seg_idx > 0 and budget.remaining_exploration_seconds < 120.0:
                    stop_reason = "time_budget_exhausted"
                    break
                if budget.remaining_agent_invocations < 1:
                    stop_reason = "agent_budget_exhausted"
                    break

                # Detect stagnation from MLflow history for active validation version.
                stagnated = False
                stag_count = 0
                if paths.mlflow_db.is_file():
                    contract = load_validation_contract(paths)
                    runs = MLflowTracker(paths).list_runs(validation_version=contract.version)
                    stagnated, stag_count = detect_stagnation(
                        runs,
                        direction=contract.direction,
                        threshold=cfg.research.stagnation_experiments,
                    )

                max_seg_min = max(1, int(budget.remaining_total_seconds // 60) or 1)
                cap_min = min(max_seg_min, cfg.hma.segment_minutes)
                try:
                    plan, used_ai = generate_strategy_plan(
                        paths,
                        adapter=agy_adapter,
                        model=active_profile.agy_model,
                        max_segment_minutes=cap_min,
                        stagnated=stagnated,
                        stagnation_count=stag_count,
                        profile=active_profile,
                        budget=budget,
                        use_ai=use_ai_strategy and budget.remaining_agent_invocations >= 2,
                    )
                except BudgetExceededError:
                    stop_reason = "agent_budget_exhausted"
                    break

                last_objective = plan.objective
                last_used_ai = used_ai
                seg_seconds = min(
                    float(plan.segment_minutes * 60),
                    max(120.0, budget.remaining_total_seconds),
                )
                eff_review_reserve = min(float(review_reserve_seconds), seg_seconds * 0.45)
                eff_review_turn = min(
                    float(review_turn_seconds), max(10.0, eff_review_reserve - 30.0)
                )

                plan_text = (
                    f"Objective: {plan.objective}\n"
                    f"Hypotheses: {', '.join(plan.hypotheses)}\n"
                    f"Avoid: {', '.join(plan.avoid)}"
                )
                try:
                    last_session_id, last_result = _execute_hma_segment(
                        paths,
                        cfg=cfg,
                        flame_chase_path=flame_chase_path,
                        eval_cmd_executable=eval_cmd_executable,
                        config_path=config_path,
                        profile_name=profile,
                        compute=compute,
                        selected_gpu=selected_gpu,
                        experiments_per_turn=experiments_per_turn,
                        segment_seconds=seg_seconds,
                        review_reserve_seconds=eff_review_reserve,
                        review_turn_seconds=eff_review_turn,
                        rest_seconds=rest_seconds,
                        plan_text=plan_text,
                        budget=budget,
                        owned_session=owned_session,
                        task_prompt=task_prompt,
                        humanize_adapter=humanize_adapter,
                    )
                except BudgetExceededError:
                    stop_reason = "agent_budget_exhausted"
                    break
                segments_completed += 1
                if last_result.status != "complete":
                    stop_reason = f"hma_{last_result.status}"
                    break
        except KeyboardInterrupt:
            stop_reason = "keyboard_interrupt"
            raise
        except BaseException:
            stop_reason = "segment_error"
            raise
        finally:
            if owned_session is not None and c_adapter is not None and cfg.compute.stop_on_exit:
                balance_after: float | None = None
                try:
                    c_adapter.stop(owned_session, paths=paths)
                except Exception as exc:
                    record_event(
                        paths,
                        "colab.stop_failed",
                        details={"session_name": owned_session, "error": str(exc)[:300]},
                    )
                try:
                    balance_after = c_adapter.usage().balance_cu
                except Exception:
                    balance_after = None
                elapsed_vm = max(0.0, budget.elapsed_seconds - provision_start)
                budget.record_cu_spent(
                    gpu=selected_gpu,
                    elapsed_seconds=elapsed_vm,
                    balance_before=balance_before,
                    balance_after=balance_after,
                )

            knowledge_updated = update_knowledge_summary(
                paths,
                adapter=agy_adapter,
                model=active_profile.agy_model,
                profile=active_profile,
                budget=budget,
                use_ai=(
                    use_ai_strategy
                    and stop_reason == "segment_completed"
                    and budget.remaining_agent_invocations >= 1
                ),
            )
            end_state = load_pipeline_state(paths)
            end_state.phase = "PAUSED"
            end_state.active_session_id = None
            save_pipeline_state(paths, end_state)
            save_checkpoint(
                paths,
                last_action=(
                    f"探索区間 `{last_session_id or 'none'}` を終了"
                    f"（accepted={last_result.accepted if last_result else 0}）。"
                ),
                stop_reason=stop_reason,
                next_steps=[f"`kaggle-agent resume {paths.slug}` で次区間を開始する。"],
                artifacts=["STATUS.md", "STRATEGY.md", "KNOWLEDGE.md", "HANDOFF.md"],
                commit_message=f"Save checkpoint after {last_session_id or 'segment'}",
            )

    if last_result is None:
        last_result = FixedKRunResult(
            exit_code=1,
            status=stop_reason,
            accepted=0,
            turns=0,
            selected_submission_id=None,
            models_seen=[],
            sessions_seen=[],
            turn_rows=[],
            review=None,
        )
    return ResumeSummary(
        session_id=last_session_id,
        colab_session=owned_session,
        reconciliation=reconciliation,
        strategy_objective=last_objective,
        strategy_used_ai=last_used_ai,
        knowledge_updated=knowledge_updated,
        hma_result=last_result,
        segments_completed=segments_completed,
        budget_snapshot=budget.snapshot(),
    )
