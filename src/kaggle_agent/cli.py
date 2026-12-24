"""Typer CLI entry point for kaggle-agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import load_config, normalize_slug
from kaggle_agent.evaluation.contract import (
    create_validation_contract,
    format_contract_summary,
    load_validation_contract,
)
from kaggle_agent.evaluation.metrics import TaskType
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.prepare import (
    CompetitionAlreadyInitializedError,
    ContractOptions,
    initialize_competition,
)
from kaggle_agent.state import (
    CompetitionPaths,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    record_event,
    save_pipeline_state,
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
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Run a local fold-by-fold evaluation and log results to MLflow."""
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

    evaluator = LocalEvaluator(
        paths,
        timeout_seconds=cfg.execution.max_experiment_minutes * 60.0,
    )
    result = evaluator.run_experiment(script, params=parsed_params, hypothesis=hypothesis)
    typer.echo(result.model_dump_json(indent=2))


@app.command("status")
def cmd_status(
    slug_or_url: Annotated[str, typer.Argument(help="Kaggle competition slug or URL.")],
    config: Annotated[Path | None, typer.Option("--config", help="Path to config.toml.")] = None,
) -> None:
    """Show local competition state without invoking any AI model."""
    paths, _ = _resolve_paths(slug_or_url, config)
    if not paths.pipeline_file.is_file():
        typer.echo(f"Competition {paths.slug!r} is not initialized.", err=True)
        raise typer.Exit(code=1)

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
        "experiment_counts": {
            "total": len(statuses),
            "committed": sum(1 for s in statuses.values() if s == "COMMITTED"),
            "failed": sum(1 for s in statuses.values() if s == "FAILED"),
            "interrupted": sum(1 for s in statuses.values() if s == "INTERRUPTED"),
        },
        "deadline": meta.deadline,
        "team_count": meta.team_count,
        "user_rank": meta.user_rank,
        "validation_contract_ready": paths.validation_file.is_file(),
    }
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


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
