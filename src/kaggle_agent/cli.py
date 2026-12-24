"""Typer CLI entry point for kaggle-agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from kaggle_agent.adapters.colab import ColabAdapter
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.budget import (
    BudgetExceededError,
    SessionBudgetTracker,
    compute_time_budget,
)
from kaggle_agent.config import load_config, normalize_slug
from kaggle_agent.doctor import run_doctor
from kaggle_agent.evaluation.auto_contract import (
    UnsupportedCompetitionError,
    propose_and_create_contract,
)
from kaggle_agent.evaluation.contract import (
    CvStrategy,
    create_validation_contract,
    format_contract_summary,
    load_validation_contract,
)
from kaggle_agent.evaluation.gate import evaluate_script_via_gate_route
from kaggle_agent.evaluation.metrics import TaskType
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.isolation import IsolationError
from kaggle_agent.memory import refresh_status_md
from kaggle_agent.pipeline import (
    _validate_backend_isolation_preflight,
    reconcile_competition_state,
    refresh_competition_status,
    run_resume_segment,
    stop_competition,
)
from kaggle_agent.prepare import (
    CompetitionAlreadyInitializedError,
    ContractOptions,
    initialize_competition,
)
from kaggle_agent.report import generate_report_md
from kaggle_agent.state import (
    CompetitionPaths,
    LockHeldError,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    record_event,
    run_lock,
    save_pipeline_state,
)
from kaggle_agent.strategy import generate_strategy_plan
from kaggle_agent.submission import (
    DuplicateSubmissionError,
    SubmissionError,
    build_submission_candidate,
    reconcile_submissions,
    submit_candidate,
)

app = typer.Typer(
    name="kaggle-agent",
    help="Autonomous Kaggle competition research pipeline.",
    no_args_is_help=True,
)


def _resolve_paths(slug_or_url: str, config_path: Path | None) -> tuple[CompetitionPaths, Path]:
    cfg = load_config(config_path)
    comp_dir = cfg.resolve_competitions_dir()
    slug = normalize_slug(slug_or_url)
    return CompetitionPaths.for_slug(comp_dir, slug), comp_dir


def _ka_executable() -> str:
    ka_exe = Path(sys.executable).parent / "kaggle-agent"
    return str(ka_exe) if ka_exe.is_file() else "kaggle-agent"


@app.command("init")
def cmd_init(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
    skip_download: Annotated[
        bool, typer.Option("--skip-download", help="Skip downloading competition data files.")
    ] = False,
    skip_metadata: Annotated[
        bool, typer.Option("--skip-metadata", help="Skip querying Kaggle competition metadata.")
    ] = False,
    task_type: Annotated[
        TaskType | None, typer.Option("--task-type", help="Task type for validation contract.")
    ] = None,
    target: Annotated[str | None, typer.Option("--target", help="Target column name.")] = None,
    id_column: Annotated[
        list[str] | None, typer.Option("--id-column", help="ID column name (repeatable).")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Evaluation metric name.")] = None,
    n_splits: Annotated[int | None, typer.Option("--n-splits", help="Number of CV folds.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="CV split random seed.")] = None,
) -> None:
    """Initialize a competition workspace, download data, and optionally create a CV contract."""
    cfg = load_config(config)
    contract_opts: ContractOptions | None = None
    if any(v is not None for v in (task_type, target, metric, id_column)):
        if not (task_type and target and metric and id_column):
            typer.echo(
                "Error: --task-type, --target, --metric, and --id-column "
                "must all be provided together.",
                err=True,
            )
            raise typer.Exit(code=2)
        contract_opts = ContractOptions(
            task_type=task_type,
            target=target,
            id_columns=list(id_column),
            metric=metric,
            n_splits=n_splits if n_splits is not None else cfg.evaluation.default_n_splits,
            seed=seed if seed is not None else cfg.evaluation.seed,
        )

    try:
        paths, metadata, contract = initialize_competition(
            slug_or_url,
            config=cfg,
            download_data=not skip_download,
            fetch_metadata=not skip_metadata,
            contract_options=contract_opts,
        )
    except CompetitionAlreadyInitializedError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload: dict[str, object] = {
        "slug": paths.slug,
        "root": str(paths.root),
        "workspace": str(paths.workspace),
        "data_files": len(metadata.files),
        "validation_contract": format_contract_summary(contract) if contract else None,
    }
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("contract")
def cmd_contract(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    task_type: Annotated[
        TaskType, typer.Option("--task-type", help="regression|binary|multiclass")
    ],
    target: Annotated[str, typer.Option("--target", help="Target column name.")],
    id_column: Annotated[list[str], typer.Option("--id-column", help="ID column (repeatable).")],
    metric: Annotated[str, typer.Option("--metric", help="Trusted metric name.")],
    event_column: Annotated[
        str | None, typer.Option("--event-column", help="Event indicator column for survival.")
    ] = None,
    cv_strategy: Annotated[
        CvStrategy | None,
        typer.Option("--cv-strategy", help="kfold|stratified_kfold|group_kfold"),
    ] = None,
    group_column: Annotated[
        str | None, typer.Option("--group-column", help="Group column for group_kfold.")
    ] = None,
    n_splits: Annotated[int | None, typer.Option("--n-splits", help="Number of CV folds.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed.")] = None,
    version: Annotated[
        int | None,
        typer.Option("--version", help="Explicit version (auto-bumps when omitted and changed)."),
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Create or version a fixed validation contract and folds manifest."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    try:
        contract = create_validation_contract(
            paths,
            task_type=task_type,
            target=target,
            event_column=event_column,
            id_columns=list(id_column),
            metric=metric,
            cv_strategy=cv_strategy,
            group_column=group_column,
            n_splits=n_splits if n_splits is not None else cfg.evaluation.default_n_splits,
            seed=seed if seed is not None else cfg.evaluation.seed,
            version=version,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    state = load_pipeline_state(paths)
    state.phase = "PREPARED"
    save_pipeline_state(paths, state)
    record_event(
        paths,
        "validation.contract_created",
        details={
            "version": contract.version,
            "metric": contract.metric,
            "cv_strategy": contract.cv_strategy,
            "n_splits": contract.n_splits,
        },
    )
    typer.echo(json.dumps(format_contract_summary(contract), ensure_ascii=False, indent=2))


@app.command("evaluate")
def cmd_evaluate(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    script: Annotated[Path, typer.Option("--script", help="Training script path.")],
    hypothesis: Annotated[
        str | None, typer.Option("--hypothesis", help="Short hypothesis note.")
    ] = None,
    change_summary: Annotated[
        str | None, typer.Option("--change-summary", help="Summary of changes vs baseline.")
    ] = None,
    params_json: Annotated[
        str | None, typer.Option("--params", help="Optional JSON object of experiment parameters.")
    ] = None,
    backend: Annotated[
        Literal["local", "colab"], typer.Option("--backend", help="Execution backend.")
    ] = "local",
    colab_session: Annotated[
        str | None,
        typer.Option("--colab-session", help="Existing Colab session name to reuse."),
    ] = None,
    gate_route: Annotated[
        Path | None,
        typer.Option("--gate-route", help="Optional path to .fixed-interrupt/route.json."),
    ] = None,
    profile: Annotated[
        Literal["test", "prod"], typer.Option("--profile", help="Isolation/safety profile.")
    ] = "test",
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Run a fold-by-fold evaluation (local, Colab, or via trusted gate) and log to MLflow."""
    cfg = load_config(config)
    active_profile = cfg.get_profile(profile)
    if gate_route is not None:
        resp = evaluate_script_via_gate_route(
            gate_route,
            script,
            hypothesis=hypothesis,
            change_summary=change_summary,
            timeout=cfg.execution.max_experiment_minutes * 60.0 + 120.0,
        )
        typer.echo(json.dumps(resp, ensure_ascii=False, indent=2))
        return

    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.validation_file.is_file():
        typer.echo(
            f"Validation contract missing for {paths.slug!r}. Run `kaggle-agent contract` first.",
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_params = json.loads(params_json) if params_json else {}
    if not isinstance(parsed_params, dict):
        typer.echo("Error: --params must be a JSON object.", err=True)
        raise typer.Exit(code=2)

    colab_adapter: ColabAdapter | None = None
    if backend == "colab":
        if not colab_session:
            typer.echo("Error: --colab-session is required when --backend colab.", err=True)
            raise typer.Exit(code=2)
        colab_adapter = ColabAdapter(
            executable=cfg.compute.colab_executable,
            auth=cfg.compute.colab_auth,
            timeout_seconds=cfg.execution.max_experiment_minutes * 60.0,
        )

    evaluator = LocalEvaluator(
        paths,
        timeout_seconds=cfg.execution.max_experiment_minutes * 60.0,
        colab_adapter=colab_adapter,
        colab_session=colab_session if backend == "colab" else None,
        isolation_mode=cfg.compute.isolation_mode,
        allow_unisolated_eval=active_profile.allow_unisolated_eval,
        allow_weak_colab_isolation=active_profile.allow_weak_colab_isolation,
        docker_image=cfg.compute.docker_image,
    )
    result = evaluator.run_experiment(
        script,
        params=parsed_params,
        hypothesis=hypothesis,
        change_summary=change_summary,
    )
    typer.echo(result.model_dump_json(indent=2))


@app.command("colab-status")
def cmd_colab_status(
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Show Google Colab compute unit balance and active sessions."""
    cfg = load_config(config)
    adapter = ColabAdapter(executable=cfg.compute.colab_executable, auth=cfg.compute.colab_auth)
    usage = adapter.usage()
    sessions = adapter.sessions()
    typer.echo(
        json.dumps(
            {
                "balance_cu": usage.balance_cu,
                "usage_rate_per_hr": usage.usage_rate_per_hr,
                "active_assignments": usage.active_assignments,
                "active_sessions": sessions,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("explore")
def cmd_explore(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    flame_chase_path: Annotated[
        Path | None,
        typer.Option("--flame-chase", help="Path to local humanfia/flame-chase checkout."),
    ] = None,
    profile: Annotated[
        Literal["test", "prod"], typer.Option("--profile", help="Model budget profile.")
    ] = "test",
    compute: Annotated[
        Literal["local", "cpu", "colab"],
        typer.Option("--compute", help="Execution backend: local, cpu, or colab (GPU)."),
    ] = "cpu",
    gpu: Annotated[str | None, typer.Option("--gpu", help="Explicit Colab GPU.")] = None,
    allow_gpu: Annotated[
        bool | None, typer.Option("--allow-gpu/--no-allow-gpu", help="Explicit GPU authorization.")
    ] = None,
    allow_weak_colab_isolation: Annotated[
        bool | None,
        typer.Option(
            "--allow-weak-colab-isolation/--no-allow-weak-colab-isolation",
            help="Explicitly allow Colab single-VM-user execution (labels stay local).",
        ),
    ] = None,
    k: Annotated[
        int | None, typer.Option("--k", min=1, help="Accepted experiments per HMA turn.")
    ] = None,
    duration_seconds: Annotated[
        int, typer.Option("--duration-seconds", min=120, help="Total wall-clock seconds.")
    ] = 240,
    review_reserve_seconds: Annotated[int, typer.Option("--review-reserve-seconds", min=30)] = 80,
    review_turn_seconds: Annotated[int, typer.Option("--review-turn-seconds", min=10)] = 45,
    rest_seconds: Annotated[float, typer.Option("--rest-seconds", min=0, max=60)] = 1.0,
    task_prompt: Annotated[
        str | None, typer.Option("--task", help="Override task prompt sent to HMA chasers.")
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Run one HMA fixed-k exploration segment using the unified strategy runner."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)

    try:
        summary = run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc_path,
            eval_cmd_executable=_ka_executable(),
            config_path=config,
            profile=profile,
            compute=compute,
            gpu=gpu,
            allow_gpu=allow_gpu,
            allow_weak_colab_isolation=allow_weak_colab_isolation,
            k=k,
            duration_seconds=duration_seconds,
            review_reserve_seconds=review_reserve_seconds,
            review_turn_seconds=review_turn_seconds,
            rest_seconds=rest_seconds,
            refresh=False,
            use_ai_strategy=False,
            max_segments=1,
            task_prompt=task_prompt,
        )
    except (BudgetExceededError, IsolationError, LockHeldError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "session_id": summary.session_id,
                "colab_session": summary.colab_session,
                "exit_code": summary.hma_result.exit_code,
                "status": summary.hma_result.status,
                "accepted": summary.hma_result.accepted,
                "turns": summary.hma_result.turns,
                "selected_submission_id": summary.hma_result.selected_submission_id,
                "models_seen": summary.hma_result.models_seen,
                "sessions_seen": summary.hma_result.sessions_seen,
                "turn_rows": summary.hma_result.turn_rows,
                "budget": summary.budget_snapshot,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("status")
def cmd_status(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Refresh public rank, leaderboard, and quota.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Show local competition state without invoking any AI model."""
    paths, _ = _resolve_paths(slug_or_url, config)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    refresh_warnings: list[str] = []
    lb_analysis: dict[str, object] | None = None
    if refresh:
        refreshed = refresh_competition_status(paths)
        refresh_warnings = list(refreshed.get("warnings", []))
        lb_analysis = refreshed.get("leaderboard_analysis")
    else:
        refresh_status_md(paths)

    state = load_pipeline_state(paths)
    meta = load_competition_metadata(paths)
    statuses = latest_experiment_statuses(paths)
    payload: dict[str, object] = {
        "slug": state.slug,
        "phase": state.phase,
        "best_experiment_id": state.best_experiment_id,
        "best_score": state.best_score,
        "best_submittable_experiment_id": state.best_submittable_experiment_id,
        "best_submittable_score": state.best_submittable_score,
        "best_metric": state.best_metric,
        "best_direction": state.best_direction,
        "best_validation_version": state.best_validation_version,
        "next_experiment_seq": state.next_experiment_seq,
        "owned_colab_session": state.owned_colab_session,
        "last_stop_reason": state.last_stop_reason,
        "last_checkpoint_at": state.last_checkpoint_at,
        "experiment_counts": {
            "total": len(statuses),
            "committed": sum(1 for s in statuses.values() if s == "COMMITTED"),
            "failed": sum(1 for s in statuses.values() if s == "FAILED"),
            "interrupted": sum(1 for s in statuses.values() if s == "INTERRUPTED"),
        },
        "deadline": meta.deadline,
        "team_count": meta.team_count,
        "user_rank": meta.user_rank,
        "top_lb_score": meta.top_lb_score,
        "num_allowed_submissions_now": meta.num_allowed_submissions_now,
        "last_refreshed_at": meta.last_refreshed_at,
        "leaderboard_analysis": lb_analysis,
        "validation_contract_ready": paths.validation_file.is_file(),
        "refresh_warnings": refresh_warnings,
    }
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("plan")
def cmd_plan(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    profile: Annotated[
        Literal["test", "prod"], typer.Option("--profile", help="Model budget profile.")
    ] = "test",
    max_segment_minutes: Annotated[
        int, typer.Option("--max-segment-minutes", min=1, help="Max segment minutes.")
    ] = 60,
    no_ai: Annotated[
        bool, typer.Option("--no-ai", help="Use last safe plan without invoking agy.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Update STRATEGY.md and state/latest_plan.json using Strategist."""
    cfg = load_config(config)
    active_profile = cfg.get_profile(profile)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    plan, used_ai = generate_strategy_plan(
        paths,
        model=active_profile.agy_model,
        max_segment_minutes=max_segment_minutes,
        profile=active_profile,
        use_ai=not no_ai,
    )
    typer.echo(
        json.dumps(
            {"used_ai": used_ai, "plan": plan.model_dump(mode="json")},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("reconcile")
def cmd_reconcile(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    skip_colab: Annotated[
        bool, typer.Option("--skip-colab", help="Skip checking/stopping orphaned Colab VMs.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Reconcile events log against MLflow, verify hashes, and clean owned orphan VMs."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)
    adapter = (
        None
        if skip_colab
        else ColabAdapter(executable=cfg.compute.colab_executable, auth=cfg.compute.colab_auth)
    )
    report = reconcile_competition_state(paths, colab_adapter=adapter)
    typer.echo(
        json.dumps(
            {
                "repaired_committed": report.repaired_committed,
                "marked_interrupted": report.marked_interrupted,
                "stopped_orphan_colab": report.stopped_orphan_colab,
                "contract_verified": report.contract_verified,
                "rebuilt_best_experiment_id": report.rebuilt_best_experiment_id,
                "rebuilt_best_submittable_id": report.rebuilt_best_submittable_id,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("stop")
def cmd_stop(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    reason: Annotated[str, typer.Option("--reason", help="Stop reason note.")] = "user_requested",
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Safely terminate active HMA process, stop owned Colab VM, and checkpoint state."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)
    adapter = ColabAdapter(executable=cfg.compute.colab_executable, auth=cfg.compute.colab_auth)
    stopped = stop_competition(paths, colab_adapter=adapter, reason=reason)
    typer.echo(
        json.dumps(
            {"slug": paths.slug, "phase": "PAUSED", "stopped_colab_session": stopped},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("resume")
def cmd_resume(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    flame_chase_path: Annotated[
        Path | None,
        typer.Option("--flame-chase", help="Path to local humanfia/flame-chase checkout."),
    ] = None,
    profile: Annotated[
        Literal["test", "prod"], typer.Option("--profile", help="Model budget profile.")
    ] = "test",
    compute: Annotated[
        Literal["local", "cpu", "colab"],
        typer.Option("--compute", help="Execution backend: local, cpu, or colab (GPU)."),
    ] = "cpu",
    gpu: Annotated[str | None, typer.Option("--gpu", help="Explicit Colab GPU.")] = None,
    allow_gpu: Annotated[
        bool | None, typer.Option("--allow-gpu/--no-allow-gpu", help="Explicit GPU authorization.")
    ] = None,
    allow_weak_colab_isolation: Annotated[
        bool | None,
        typer.Option(
            "--allow-weak-colab-isolation/--no-allow-weak-colab-isolation",
            help="Explicitly allow Colab single-VM-user execution (labels stay local).",
        ),
    ] = None,
    k: Annotated[
        int | None, typer.Option("--k", min=1, help="Accepted experiments per HMA turn.")
    ] = None,
    duration_seconds: Annotated[
        int | None, typer.Option("--duration-seconds", min=120, help="Total wall-clock seconds.")
    ] = None,
    max_segments: Annotated[
        int | None,
        typer.Option("--max-segments", min=1, help="Optional cap on outer strategy segments."),
    ] = None,
    review_reserve_seconds: Annotated[int, typer.Option("--review-reserve-seconds", min=30)] = 90,
    review_turn_seconds: Annotated[int, typer.Option("--review-turn-seconds", min=10)] = 45,
    rest_seconds: Annotated[float, typer.Option("--rest-seconds", min=0, max=60)] = 1.0,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Refresh Kaggle metadata/quota/LB before resuming.")
    ] = False,
    gather_intel: Annotated[
        bool, typer.Option("--gather-intel", help="Refresh public research intel before resuming.")
    ] = False,
    no_ai_strategy: Annotated[
        bool, typer.Option("--no-ai-strategy", help="Skip headless agy calls for plan/knowledge.")
    ] = False,
    task_prompt: Annotated[
        str | None, typer.Option("--task", help="Override task prompt sent to HMA chasers.")
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Reconcile saved competition state, update strategy, and start fresh HMA segments."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)

    try:
        summary = run_resume_segment(
            paths,
            cfg=cfg,
            flame_chase_path=fc_path,
            eval_cmd_executable=_ka_executable(),
            config_path=config,
            profile=profile,
            compute=compute,
            gpu=gpu,
            allow_gpu=allow_gpu,
            allow_weak_colab_isolation=allow_weak_colab_isolation,
            k=k,
            duration_seconds=duration_seconds,
            review_reserve_seconds=review_reserve_seconds,
            review_turn_seconds=review_turn_seconds,
            rest_seconds=rest_seconds,
            refresh=refresh,
            gather_intel=gather_intel,
            use_ai_strategy=not no_ai_strategy,
            max_segments=max_segments,
            task_prompt=task_prompt,
        )
    except (BudgetExceededError, IsolationError, LockHeldError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "session_id": summary.session_id,
                "colab_session": summary.colab_session,
                "segments_completed": summary.segments_completed,
                "reconciliation": {
                    "repaired_committed": summary.reconciliation.repaired_committed,
                    "marked_interrupted": summary.reconciliation.marked_interrupted,
                    "stopped_orphan_colab": summary.reconciliation.stopped_orphan_colab,
                    "contract_verified": summary.reconciliation.contract_verified,
                    "rebuilt_best_experiment_id": summary.reconciliation.rebuilt_best_experiment_id,
                    "rebuilt_best_submittable_id": (
                        summary.reconciliation.rebuilt_best_submittable_id
                    ),
                },
                "strategy_objective": summary.strategy_objective,
                "strategy_used_ai": summary.strategy_used_ai,
                "knowledge_updated": summary.knowledge_updated,
                "hma_status": summary.hma_result.status,
                "accepted": summary.hma_result.accepted,
                "turns": summary.hma_result.turns,
                "models_seen": summary.hma_result.models_seen,
                "sessions_seen": summary.hma_result.sessions_seen,
                "budget": summary.budget_snapshot,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("doctor")
def cmd_doctor(
    flame_chase_path: Annotated[
        Path | None, typer.Option("--flame-chase", help="Path to local flame-chase checkout.")
    ] = None,
    check_colab: Annotated[
        bool, typer.Option("--check-colab", help="Also query Colab CU balance and active VMs.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Check installed tools, versions, write permissions, and safety configuration."""
    cfg = load_config(config)
    report = run_doctor(cfg, flame_chase_path=flame_chase_path, check_colab_usage=check_colab)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise typer.Exit(code=1)


@app.command("report")
def cmd_report(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    top: Annotated[int, typer.Option("--top", min=1, help="Top N experiments to include.")] = 10,
    output: Annotated[
        Path | None, typer.Option("--output", help="Optional path to write the Markdown report.")
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Generate a Japanese Markdown competition report from MLflow and local state."""
    paths, _ = _resolve_paths(slug_or_url, config)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)
    md = generate_report_md(paths, top_n=top)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        typer.echo(f"Report written to {output}")
    else:
        typer.echo(md)


@app.command("submit")
def cmd_submit(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    candidate: Annotated[
        str | None,
        typer.Option("--candidate", help="Experiment ID (defaults to best submittable)."),
    ] = None,
    approve: Annotated[
        bool,
        typer.Option("--approve", help="Explicit approval to submit the audited CSV to Kaggle."),
    ] = False,
    approved_sha256: Annotated[
        str | None,
        typer.Option("--approved-sha256", help="Verify exact SHA-256 of the approved candidate."),
    ] = None,
    message: Annotated[
        str | None, typer.Option("--message", "-m", help="Submission description message.")
    ] = None,
    reconcile: Annotated[
        bool, typer.Option("--reconcile", help="Reconcile pending local entries with Kaggle.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Audit and (only with --approve) submit a candidate CSV to Kaggle."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    if reconcile:
        result = reconcile_submissions(paths)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        return

    try:
        result = submit_candidate(
            paths,
            experiment_id=candidate,
            approve=approve,
            approved_sha256=approved_sha256,
            message=message,
            max_submissions_per_session=cfg.submission.max_submissions_per_session,
        )
    except (SubmissionError, DuplicateSubmissionError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("experiments")
def cmd_experiments(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    top: Annotated[
        int, typer.Option("--top", min=1, help="Number of top experiments to return.")
    ] = 10,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """List top committed experiments from MLflow for the active validation version."""
    paths, _ = _resolve_paths(slug_or_url, config)
    if not paths.mlflow_db.is_file():
        typer.echo(json.dumps([], ensure_ascii=False))
        return

    direction: str | None = None
    version: int | None = None
    if paths.validation_file.is_file():
        contract = load_validation_contract(paths)
        direction = contract.direction
        version = contract.version
    tracker = MLflowTracker(paths)
    runs = tracker.list_runs(direction=direction, top=top, validation_version=version)
    typer.echo(
        json.dumps(
            [
                {
                    "experiment_id": r.experiment_id,
                    "score": r.score,
                    "metric": r.metric,
                    "direction": r.direction,
                    "validation_version": r.validation_version,
                    "has_test_preds": r.has_test_preds,
                    "status": r.status,
                    "run_id": r.run_id,
                    "git_commit": r.git_commit,
                    "duration_seconds": r.duration_seconds,
                }
                for r in runs
            ],
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("run")
def cmd_run(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    task_type: Annotated[
        TaskType | None, typer.Option("--task-type", help="regression|binary|multiclass")
    ] = None,
    target: Annotated[str | None, typer.Option("--target", help="Target column name.")] = None,
    id_column: Annotated[
        list[str] | None, typer.Option("--id-column", help="ID column name (repeatable).")
    ] = None,
    metric: Annotated[str | None, typer.Option("--metric", help="Trusted metric name.")] = None,
    n_splits: Annotated[int | None, typer.Option("--n-splits", help="CV folds.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="CV split seed.")] = None,
    flame_chase_path: Annotated[
        Path | None, typer.Option("--flame-chase", help="Path to local flame-chase checkout.")
    ] = None,
    profile: Annotated[
        Literal["test", "prod"], typer.Option("--profile", help="Model budget profile.")
    ] = "test",
    compute: Annotated[
        Literal["local", "cpu", "colab"],
        typer.Option("--compute", help="Execution backend: local, cpu, or colab (GPU)."),
    ] = "cpu",
    gpu: Annotated[str | None, typer.Option("--gpu", help="Explicit Colab GPU.")] = None,
    allow_gpu: Annotated[
        bool | None, typer.Option("--allow-gpu/--no-allow-gpu", help="Explicit GPU authorization.")
    ] = None,
    allow_weak_colab_isolation: Annotated[
        bool | None,
        typer.Option(
            "--allow-weak-colab-isolation/--no-allow-weak-colab-isolation",
            help="Explicitly allow Colab single-VM-user execution (labels stay local).",
        ),
    ] = None,
    k: Annotated[int | None, typer.Option("--k", min=1, help="Experiments per HMA turn.")] = None,
    duration_seconds: Annotated[
        int | None, typer.Option("--duration-seconds", min=120, help="Total wall-clock seconds.")
    ] = None,
    max_segments: Annotated[
        int | None,
        typer.Option("--max-segments", min=1, help="Optional cap on outer strategy segments."),
    ] = None,
    review_reserve_seconds: Annotated[int, typer.Option("--review-reserve-seconds", min=30)] = 90,
    review_turn_seconds: Annotated[int, typer.Option("--review-turn-seconds", min=10)] = 45,
    rest_seconds: Annotated[float, typer.Option("--rest-seconds", min=0, max=60)] = 1.0,
    no_ai_strategy: Annotated[
        bool, typer.Option("--no-ai-strategy", help="Skip headless agy calls for plan/knowledge.")
    ] = False,
    skip_download: Annotated[
        bool, typer.Option("--skip-download", help="Skip downloading competition data.")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Initialize a new competition (auto-contract supported) and run to an audited candidate."""
    cfg = load_config(config)
    active_profile = cfg.get_profile(profile)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if paths.pipeline_file.is_file():
        typer.echo(
            f"Competition {paths.slug!r} is already initialized. "
            f"Use `kaggle-agent resume {paths.slug}` to continue without wiping history.",
            err=True,
        )
        raise typer.Exit(code=1)

    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)

    effective_weak_colab = (
        active_profile.allow_weak_colab_isolation
        if allow_weak_colab_isolation is None
        else allow_weak_colab_isolation
    )
    selected_gpu = "CPU" if compute in {"local", "cpu"} else (gpu or cfg.compute.gpu or "CPU")
    try:
        # Validate isolation policy, GPU permission, and time budget BEFORE init/AI/Colab!
        _validate_backend_isolation_preflight(
            cfg,
            compute=compute,
            allow_unisolated_local=active_profile.allow_unisolated_eval,
            allow_weak_colab=effective_weak_colab,
        )
        eff_allow_gpu = active_profile.allow_gpu if allow_gpu is None else allow_gpu
        if compute in {"cpu", "colab"} and selected_gpu.upper() != "CPU" and not eff_allow_gpu:
            raise BudgetExceededError(
                f"GPU allocation ({selected_gpu}) is forbidden by the active profile. "
                "Explicit permission (--allow-gpu) is required."
            )
        total_wall, finalize_reserve, _ = compute_time_budget(
            requested_seconds=float(duration_seconds) if duration_seconds is not None else None,
            profile=active_profile,
            execution=cfg.execution,
        )
    except (IsolationError, BudgetExceededError) as exc:
        typer.echo(f"Preflight rejected: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    contract_opts: ContractOptions | None = None
    if any(v is not None for v in (task_type, target, metric, id_column)):
        if not (task_type and target and metric and id_column):
            typer.echo(
                "Error: --task-type, --target, --metric, and --id-column "
                "must all be provided together.",
                err=True,
            )
            raise typer.Exit(code=2)
        contract_opts = ContractOptions(
            task_type=task_type,
            target=target,
            id_columns=list(id_column),
            metric=metric,
            n_splits=n_splits if n_splits is not None else cfg.evaluation.default_n_splits,
            seed=seed if seed is not None else cfg.evaluation.seed,
        )

    try:
        with run_lock(paths):
            paths, _, contract = initialize_competition(
                slug_or_url,
                config=cfg,
                download_data=not skip_download,
                fetch_metadata=True,
                contract_options=contract_opts,
            )
            shared_budget = SessionBudgetTracker(
                paths=paths,
                profile=active_profile,
                compute=cfg.compute,
                total_wall_seconds=total_wall,
                finalize_reserve_seconds=finalize_reserve,
                allow_gpu=allow_gpu,
                activate_session=True,
            )
            if contract is None:
                if no_ai_strategy:
                    typer.echo(
                        json.dumps(
                            {
                                "slug": paths.slug,
                                "status": "INITIALIZED_NEEDS_CONTRACT",
                                "next_step": f"kaggle-agent contract {paths.slug} --task-type ...",
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                    return
                try:
                    contract = propose_and_create_contract(
                        paths,
                        model=active_profile.agy_model,
                        default_n_splits=n_splits or cfg.evaluation.default_n_splits,
                        seed=seed or cfg.evaluation.seed,
                        profile=active_profile,
                        budget=shared_budget,
                    )
                except UnsupportedCompetitionError as exc:
                    typer.echo(
                        f"Unsupported competition for automatic contract: {exc}", err=True
                    )
                    raise typer.Exit(code=1) from exc

            summary = run_resume_segment(
                paths,
                cfg=cfg,
                flame_chase_path=fc_path,
                eval_cmd_executable=_ka_executable(),
                config_path=config,
                profile=profile,
                compute=compute,
                gpu=gpu,
                allow_gpu=allow_gpu,
                allow_weak_colab_isolation=effective_weak_colab,
                k=k,
                duration_seconds=duration_seconds,
                review_reserve_seconds=review_reserve_seconds,
                review_turn_seconds=review_turn_seconds,
                rest_seconds=rest_seconds,
                refresh=True,
                gather_intel=True,
                use_ai_strategy=not no_ai_strategy,
                max_segments=max_segments,
                budget=shared_budget,
                _lock_held=True,
            )
    except LockHeldError as exc:
        typer.echo(f"Already running: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (BudgetExceededError, IsolationError) as exc:
        typer.echo(f"Budget/isolation error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    candidate_info: dict[str, object] | None = None
    state = load_pipeline_state(paths)
    best_cand = state.best_submittable_experiment_id or state.best_experiment_id
    if best_cand and contract.sample_submission_file:
        exp_id, cand_path, audit = build_submission_candidate(paths, best_cand)
        candidate_info = {
            "experiment_id": exp_id,
            "candidate_path": str(cand_path),
            "valid": audit.valid,
            "sha256": audit.sha256,
            "submitted": False,
        }

    typer.echo(
        json.dumps(
            {
                "slug": paths.slug,
                "session_id": summary.session_id,
                "segments_completed": summary.segments_completed,
                "status": summary.hma_result.status,
                "accepted": summary.hma_result.accepted,
                "best_experiment_id": state.best_experiment_id,
                "best_submittable_experiment_id": state.best_submittable_experiment_id,
                "best_score": state.best_score,
                "candidate": candidate_info,
                "budget": summary.budget_snapshot,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
