"""Local MLflow tracking adapter (SQLite backend + local artifact store)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from kaggle_agent.state import CompetitionPaths

_EXP_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class LoggedRun:
    run_id: str
    experiment_id: str
    status: str
    score: float
    metric: str
    direction: str
    git_commit: str | None
    duration_seconds: float | None


class MLflowTracker:
    """Per-competition MLflow tracker storing metadata in local SQLite and local artifacts."""

    def __init__(self, paths: CompetitionPaths) -> None:
        self.paths = paths
        self.paths.tracking.mkdir(parents=True, exist_ok=True)
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = f"sqlite:///{self.paths.mlflow_db.resolve().as_posix()}"
        self.artifact_uri = self.paths.artifacts_dir.resolve().as_uri()
        self.experiment_name = f"kaggle-{self.paths.slug}"
        self._client = MlflowClient(tracking_uri=self.tracking_uri)
        self._mlflow_exp_id = self._ensure_experiment()

    def _ensure_experiment(self) -> str:
        existing = self._client.get_experiment_by_name(self.experiment_name)
        if existing is not None:
            return existing.experiment_id
        return self._client.create_experiment(
            self.experiment_name,
            artifact_location=self.artifact_uri,
        )

    def log_evaluation(
        self,
        *,
        experiment_id: str,
        validation_version: int,
        metric: str,
        direction: str,
        score: float,
        fold_scores: list[float],
        duration_seconds: float,
        git_commit: str | None,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        artifacts: list[Path] | None = None,
    ) -> str:
        """Record a completed, validated experiment run in MLflow and return the run ID."""
        run_tags: dict[str, str] = {
            "kaggle_agent.experiment_id": experiment_id,
            "kaggle_agent.status": "COMMITTED",
            "kaggle_agent.validation_version": str(validation_version),
            "kaggle_agent.metric": metric,
            "kaggle_agent.direction": direction,
        }
        if git_commit:
            run_tags["kaggle_agent.git_commit"] = git_commit
        if tags:
            run_tags.update(tags)

        # Configure client-level tracking cleanly without mutating global server state.
        run = self._client.create_run(
            experiment_id=self._mlflow_exp_id,
            run_name=experiment_id,
            tags=run_tags,
        )
        run_id = run.info.run_id
        try:
            self._client.log_param(run_id, "experiment_id", experiment_id)
            self._client.log_param(run_id, "validation_version", validation_version)
            self._client.log_param(run_id, "metric", metric)
            self._client.log_param(run_id, "direction", direction)
            for key, value in (params or {}).items():
                self._client.log_param(run_id, key, str(value)[:500])

            self._client.log_metric(run_id, "cv_score", float(score))
            self._client.log_metric(run_id, f"cv_{metric}", float(score))
            self._client.log_metric(run_id, "duration_seconds", float(duration_seconds))
            for idx, fold_score in enumerate(fold_scores):
                self._client.log_metric(run_id, f"fold_score_{idx}", float(fold_score))

            for artifact in artifacts or []:
                if artifact.is_file():
                    self._client.log_artifact(run_id, str(artifact))

            self._client.set_terminated(run_id, status="FINISHED")
        except BaseException:
            self._client.set_terminated(run_id, status="FAILED")
            raise
        return run_id

    def list_runs(self, *, direction: str | None = None, top: int | None = None) -> list[LoggedRun]:
        """List committed runs, optionally sorted by CV score in optimization direction."""
        runs = self._client.search_runs(
            experiment_ids=[self._mlflow_exp_id],
            filter_string="attributes.status = 'FINISHED'",
            max_results=1000,
        )
        items: list[LoggedRun] = []
        for run in runs:
            metrics = run.data.metrics
            tags = run.data.tags
            if "cv_score" not in metrics:
                continue
            run_dir = tags.get("kaggle_agent.direction", "minimize")
            items.append(
                LoggedRun(
                    run_id=run.info.run_id,
                    experiment_id=tags.get("kaggle_agent.experiment_id", run.info.run_name or ""),
                    status=tags.get("kaggle_agent.status", run.info.status),
                    score=float(metrics["cv_score"]),
                    metric=tags.get("kaggle_agent.metric", "unknown"),
                    direction=run_dir,
                    git_commit=tags.get("kaggle_agent.git_commit"),
                    duration_seconds=metrics.get("duration_seconds"),
                )
            )
        if direction is not None:
            reverse = direction == "maximize"
            items.sort(key=lambda r: r.score, reverse=reverse)
        else:
            items.sort(key=lambda r: r.experiment_id)
        if top is not None:
            return items[:top]
        return items

    def find_run_by_experiment_id(self, experiment_id: str) -> str | None:
        """Look up an existing MLflow run ID by logical experiment ID (for reconciliation)."""
        if not _EXP_ID_RE.match(experiment_id):
            raise ValueError(f"Unsafe experiment_id for filter query: {experiment_id!r}")
        runs = self._client.search_runs(
            experiment_ids=[self._mlflow_exp_id],
            filter_string=f"tags.`kaggle_agent.experiment_id` = '{experiment_id}'",
            max_results=5,
        )
        return runs[0].info.run_id if runs else None

    @staticmethod
    def mlflow_version() -> str:
        return mlflow.__version__
