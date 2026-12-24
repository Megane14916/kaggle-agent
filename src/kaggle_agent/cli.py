"""Typer CLI entry point for kaggle-agent."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Annotated, Literal

import typer

from kaggle_agent.adapters.colab import ColabAdapter
from kaggle_agent.adapters.humanize import HumanizeAdapter
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import load_config, normalize_slug
from kaggle_agent.doctor import run_doctor
from kaggle_agent.evaluation.contract import (
    create_validation_contract,
    format_contract_summary,
    load_validation_contract,
)
from kaggle_agent.evaluation.gate import (
    GateServer,
    evaluate_script_via_gate_route,
    find_free_port,
    prepare_gate_paths,
)
from kaggle_agent.evaluation.metrics import TaskType
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.memory import refresh_status_md
from kaggle_agent.pipeline import (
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
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    record_event,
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
    n_splits: Annotated[int | None, typer.Option("--n-splits", help="Number of CV folds.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed.")] = None,
    version: Annotated[int, typer.Option("--version", help="Contract version.")] = 1,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Create or version a fixed validation contract and folds manifest."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    contract = create_validation_contract(
        paths,
        task_type=task_type,
        target=target,
        id_columns=list(id_column),
        metric=metric,
        n_splits=n_splits if n_splits is not None else cfg.evaluation.default_n_splits,
        seed=seed if seed is not None else cfg.evaluation.seed,
        version=version,
    )
    state = load_pipeline_state(paths)
    state.phase = "PREPARED"
    save_pipeline_state(paths, state)
    record_event(
        paths,
        "validation.contract_created",
        details={
            "version": contract.version,
            "metric": contract.metric,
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
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Run a fold-by-fold evaluation (local, Colab, or via trusted gate) and log to MLflow."""
    if gate_route is not None:
        # Delegate execution to the trusted GateServer so the fenced agent never touches
        # Colab credentials, MLflow DB, or trusted evaluation data directly.
        cfg = load_config(config)
        resp = evaluate_script_via_gate_route(
            gate_route,
            script,
            timeout=cfg.execution.max_experiment_minutes * 60.0 + 120.0,
        )
        typer.echo(json.dumps(resp, ensure_ascii=False, indent=2))
        return

    cfg = load_config(config)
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
    )
    result = evaluator.run_experiment(
        script,
        params=parsed_params,
        hypothesis=hypothesis,
        gate_route_path=gate_route,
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
        typer.Option(
            "--compute", help="Execution backend: local, cpu (Colab CPU), or colab (GPU)."
        ),
    ] = "cpu",
    gpu: Annotated[
        str | None, typer.Option("--gpu", help="Explicit Colab GPU (e.g. L4, T4).")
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
    """Run an HMA fixed-k exploration session reusing one Colab runtime and logging to MLflow."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.validation_file.is_file():
        typer.echo(f"Validation contract missing for {paths.slug!r}.", err=True)
        raise typer.Exit(code=1)

    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)

    test_profile = cfg.profiles.test if profile == "test" else None
    first_model = cfg.profiles.test.agy_model
    second_model = cfg.profiles.test.agy_secondary_model
    experiments_per_turn = k if k is not None else cfg.hma.experiments_per_turn

    session_id = f"hma-{uuid.uuid4().hex[:8]}"
    session_dir = paths.sessions / session_id
    gate_dir = session_dir / "gate"
    hma_run_dir = session_dir / "hma"
    logs_dir = session_dir / "logs"

    colab_adapter: ColabAdapter | None = None
    owned_session: str | None = None
    try:
        if compute in {"cpu", "colab"}:
            selected_gpu = "CPU" if compute == "cpu" else (gpu or cfg.compute.gpu)
            colab_adapter = ColabAdapter(
                executable=cfg.compute.colab_executable,
                auth=cfg.compute.colab_auth,
                timeout_seconds=cfg.execution.max_experiment_minutes * 60.0,
            )
            owned_session = f"ka-{paths.slug[:20]}-{session_id[-6:]}"
            colab_adapter.provision(owned_session, gpu=selected_gpu, paths=paths)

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
        ka_exe = Path(sys.executable).parent / "kaggle-agent"
        ka_cmd = str(ka_exe) if ka_exe.is_file() else "kaggle-agent"
        eval_cmd_parts = [
            ka_cmd,
            "evaluate",
            paths.slug,
            "--script",
            "<YOUR_SCRIPT.py>",
            "--gate-route",
            ".fixed-interrupt/route.json",
        ]
        if config is not None:
            eval_cmd_parts.extend(["--config", str(config.resolve())])
        eval_cmd = " ".join(eval_cmd_parts)

        default_prompt = (
            f"Work on Kaggle competition '{paths.slug}'. "
            "Read AGENTS.md, TASK.md, and inspect src/. "
            "Create or modify a training script conforming to --fold-spec and evaluate it using:\n"
            f"`{eval_cmd}`\n"
            "This command runs CV, records the result in MLflow, and submits the validated OOF "
            "to the blind evaluator gate. Only valid, non-duplicate experiments count."
        )
        prompt = task_prompt.replace("{eval_cmd}", eval_cmd) if task_prompt else default_prompt
        adapter = HumanizeAdapter(flame_chase_path=fc_path, uvx_executable=cfg.hma.hmz_executable)
        with GateServer(flame_chase_path=fc_path, gate_paths=gate_paths, port=port):
            result = adapter.run_fixed_k(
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
    finally:
        if owned_session is not None and colab_adapter is not None and cfg.compute.stop_on_exit:
            colab_adapter.stop(owned_session, paths=paths)

    typer.echo(
        json.dumps(
            {
                "session_id": session_id,
                "colab_session": owned_session,
                "exit_code": result.exit_code,
                "status": result.status,
                "accepted": result.accepted,
                "turns": result.turns,
                "selected_submission_id": result.selected_submission_id,
                "models_seen": result.models_seen,
                "sessions_seen": result.sessions_seen,
                "turn_rows": result.turn_rows,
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
    if refresh:
        refreshed = refresh_competition_status(paths)
        refresh_warnings = list(refreshed.get("warnings", []))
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
        "best_metric": state.best_metric,
        "best_direction": state.best_direction,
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
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

    plan, used_ai = generate_strategy_plan(
        paths,
        model=cfg.profiles.test.agy_model,
        max_segment_minutes=max_segment_minutes,
        test_profile=cfg.profiles.test if profile == "test" else None,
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
    """Safely stop owned Colab runtime, checkpoint notes, and mark competition PAUSED."""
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
    gpu: Annotated[
        str | None, typer.Option("--gpu", help="Explicit Colab GPU (e.g. L4, T4).")
    ] = None,
    k: Annotated[
        int | None, typer.Option("--k", min=1, help="Accepted experiments per HMA turn.")
    ] = None,
    duration_seconds: Annotated[
        int, typer.Option("--duration-seconds", min=120, help="Total wall-clock seconds.")
    ] = 300,
    review_reserve_seconds: Annotated[int, typer.Option("--review-reserve-seconds", min=30)] = 90,
    review_turn_seconds: Annotated[int, typer.Option("--review-turn-seconds", min=10)] = 45,
    rest_seconds: Annotated[float, typer.Option("--rest-seconds", min=0, max=60)] = 1.0,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Refresh Kaggle metadata/quota/LB before resuming.")
    ] = False,
    no_ai_strategy: Annotated[
        bool, typer.Option("--no-ai-strategy", help="Skip headless agy calls for plan/knowledge.")
    ] = False,
    task_prompt: Annotated[
        str | None, typer.Option("--task", help="Override task prompt sent to HMA chasers.")
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Reconcile saved competition state, update strategy, and start a fresh HMA segment."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)
    ka_exe = Path(sys.executable).parent / "kaggle-agent"
    ka_cmd = str(ka_exe) if ka_exe.is_file() else "kaggle-agent"

    summary = run_resume_segment(
        paths,
        cfg=cfg,
        flame_chase_path=fc_path,
        eval_cmd_executable=ka_cmd,
        config_path=config,
        profile=profile,
        compute=compute,
        gpu=gpu,
        k=k,
        duration_seconds=duration_seconds,
        review_reserve_seconds=review_reserve_seconds,
        review_turn_seconds=review_turn_seconds,
        rest_seconds=rest_seconds,
        refresh=refresh,
        use_ai_strategy=not no_ai_strategy,
        task_prompt=task_prompt,
    )
    typer.echo(
        json.dumps(
            {
                "session_id": summary.session_id,
                "colab_session": summary.colab_session,
                "reconciliation": {
                    "repaired_committed": summary.reconciliation.repaired_committed,
                    "marked_interrupted": summary.reconciliation.marked_interrupted,
                    "stopped_orphan_colab": summary.reconciliation.stopped_orphan_colab,
                    "contract_verified": summary.reconciliation.contract_verified,
                },
                "strategy_objective": summary.strategy_objective,
                "strategy_used_ai": summary.strategy_used_ai,
                "knowledge_updated": summary.knowledge_updated,
                "hma_status": summary.hma_result.status,
                "accepted": summary.hma_result.accepted,
                "turns": summary.hma_result.turns,
                "models_seen": summary.hma_result.models_seen,
                "sessions_seen": summary.hma_result.sessions_seen,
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
        str | None, typer.Option("--candidate", help="Experiment ID (defaults to best CV).")
    ] = None,
    approve: Annotated[
        bool,
        typer.Option("--approve", help="Explicit approval to submit the audited CSV to Kaggle."),
    ] = False,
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
            message=message,
            max_submissions_per_session=cfg.submission.max_submissions_per_session,
        )
    except (SubmissionError, DuplicateSubmissionError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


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
    k: Annotated[int | None, typer.Option("--k", min=1, help="Experiments per HMA turn.")] = None,
    duration_seconds: Annotated[
        int, typer.Option("--duration-seconds", min=120, help="Total wall-clock seconds.")
    ] = 300,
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
    """Initialize a new competition and run to an audited submission candidate (never submits)."""
    cfg = load_config(config)
    paths = CompetitionPaths.for_slug(cfg.resolve_competitions_dir(), slug_or_url)
    if paths.pipeline_file.is_file():
        typer.echo(
            f"Competition {paths.slug!r} is already initialized. "
            f"Use `kaggle-agent resume {paths.slug}` to continue without wiping history.",
            err=True,
        )
        raise typer.Exit(code=1)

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

    paths, _, contract = initialize_competition(
        slug_or_url,
        config=cfg,
        download_data=not skip_download,
        fetch_metadata=True,
        contract_options=contract_opts,
    )
    if contract is None:
        typer.echo(
            json.dumps(
                {
                    "slug": paths.slug,
                    "status": "INITIALIZED_NEEDS_CONTRACT",
                    "next_step": f"kaggle-agent contract {paths.slug} --task-type ... --target ...",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is None:
        typer.echo("Error: --flame-chase path (or [hma].flame_chase_path) is required.", err=True)
        raise typer.Exit(code=2)
    ka_exe = Path(sys.executable).parent / "kaggle-agent"
    ka_cmd = str(ka_exe) if ka_exe.is_file() else "kaggle-agent"

    summary = run_resume_segment(
        paths,
        cfg=cfg,
        flame_chase_path=fc_path,
        eval_cmd_executable=ka_cmd,
        config_path=config,
        profile=profile,
        compute=compute,
        gpu=gpu,
        k=k,
        duration_seconds=duration_seconds,
        review_reserve_seconds=review_reserve_seconds,
        review_turn_seconds=review_turn_seconds,
        rest_seconds=rest_seconds,
        refresh=True,
        use_ai_strategy=not no_ai_strategy,
    )

    candidate_info: dict[str, object] | None = None
    state = load_pipeline_state(paths)
    if state.best_experiment_id and contract.sample_submission_file:
        exp_id, cand_path, audit = build_submission_candidate(paths, state.best_experiment_id)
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
                "status": summary.hma_result.status,
                "accepted": summary.hma_result.accepted,
                "best_experiment_id": state.best_experiment_id,
                "best_score": state.best_score,
                "candidate": candidate_info,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("experiments")
def cmd_experiments(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    top: Annotated[
        int, typer.Option("--top", min=1, help="Number of top experiments to return.")
    ] = 10,
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """List top committed experiments from MLflow."""
    paths, _ = _resolve_paths(slug_or_url, config)
    if not paths.mlflow_db.is_file():
        typer.echo(json.dumps([], ensure_ascii=False))
        return

    direction: str | None = None
    if paths.validation_file.is_file():
        direction = load_validation_contract(paths).direction
    tracker = MLflowTracker(paths)
    runs = tracker.list_runs(direction=direction, top=top)
    typer.echo(
        json.dumps(
            [
                {
                    "experiment_id": r.experiment_id,
                    "score": r.score,
                    "metric": r.metric,
                    "direction": r.direction,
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
