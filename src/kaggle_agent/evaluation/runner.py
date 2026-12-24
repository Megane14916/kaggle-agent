"""Local per-fold experiment evaluator backed by trusted metrics and MLflow."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.evaluation.contract import (
    PredictionValidationError,
    ValidationContract,
    load_validation_contract,
    sha256_file,
    validate_prediction_df,
    verify_contract_integrity,
)
from kaggle_agent.evaluation.metrics import get_metric, is_better_score
from kaggle_agent.state import (
    CompetitionPaths,
    allocate_experiment_id,
    atomic_write_json,
    competition_lock,
    load_pipeline_state,
    record_event,
    save_pipeline_state,
)


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    status: str
    validation_version: int
    metric: str
    direction: str
    score: float
    fold_scores: list[float]
    mlflow_run_id: str
    git_commit: str | None = None
    duration_seconds: float
    artifact_manifest: str


class ExperimentExecutionError(RuntimeError):
    """Raised when a training script fails, times out, or produces invalid outputs."""


def _workspace_git_commit(workspace: Path) -> str | None:
    if not (workspace / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit or None


class LocalEvaluator:
    """Runs a training script per fold in isolated temp dirs and scores with trusted metrics."""

    def __init__(
        self,
        paths: CompetitionPaths,
        *,
        python_executable: str | None = None,
        timeout_seconds: float = 1200.0,
    ) -> None:
        self.paths = paths
        self.python_executable = python_executable or sys.executable
        self.timeout_seconds = timeout_seconds

    def run_experiment(
        self,
        script_path: Path,
        *,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        hypothesis: str | None = None,
    ) -> EvaluationResult:
        resolved_script = script_path.resolve()
        if not resolved_script.is_file():
            raise FileNotFoundError(f"Training script not found: {resolved_script}")

        with competition_lock(self.paths):
            contract = load_validation_contract(self.paths)
            verify_contract_integrity(self.paths, contract)
            exp_id = allocate_experiment_id(self.paths)
            return self._execute_locked(
                exp_id=exp_id,
                script_path=resolved_script,
                contract=contract,
                params=params or {},
                tags=tags or {},
                hypothesis=hypothesis,
            )

    def _execute_locked(
        self,
        *,
        exp_id: str,
        script_path: Path,
        contract: ValidationContract,
        params: dict[str, Any],
        tags: dict[str, str],
        hypothesis: str | None,
    ) -> EvaluationResult:
        metric_spec = get_metric(contract.metric)
        git_commit = _workspace_git_commit(self.paths.workspace)
        script_sha = sha256_file(script_path)
        exp_dir = self.paths.sessions / "evaluations" / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        record_event(
            self.paths,
            "experiment.queued",
            experiment_id=exp_id,
            status="QUEUED",
            details={
                "script": str(script_path),
                "script_sha256": script_sha,
                "validation_version": contract.version,
                "hypothesis": hypothesis,
            },
        )
        started = time.monotonic()
        record_event(
            self.paths,
            "experiment.running",
            experiment_id=exp_id,
            status="RUNNING",
        )

        try:
            train_df = pd.read_csv(self.paths.data / contract.train_file)
            folds_df = pd.read_parquet(self.paths.trusted / contract.folds_manifest)
            if len(folds_df) != len(train_df):
                raise ExperimentExecutionError(
                    f"Folds manifest row count ({len(folds_df)}) "
                    f"!= train row count ({len(train_df)})."
                )

            test_path = self.paths.data / contract.test_file if contract.test_file else None
            test_df = pd.read_csv(test_path) if (test_path and test_path.is_file()) else None

            fold_col = folds_df["fold"].to_numpy()
            oof_preds = np.full(len(train_df), np.nan, dtype=np.float64)
            fold_scores: list[float] = []
            test_fold_preds: list[np.ndarray] = []

            for fold_idx in range(contract.n_splits):
                train_mask = fold_col != fold_idx
                valid_mask = fold_col == fold_idx
                if not np.any(valid_mask):
                    raise ExperimentExecutionError(f"Fold {fold_idx} has zero validation rows.")

                with tempfile.TemporaryDirectory(prefix=f"{exp_id}-f{fold_idx}-") as tmp_dir_str:
                    fold_dir = Path(tmp_dir_str)
                    fold_train_path = fold_dir / "train.csv"
                    fold_valid_path = fold_dir / "valid_features.csv"
                    fold_test_path = fold_dir / "test.csv"
                    pred_out_path = fold_dir / "valid_preds.csv"
                    test_pred_out_path = fold_dir / "test_preds.csv"
                    model_dir = fold_dir / "model"
                    model_dir.mkdir()

                    train_df.loc[train_mask].to_csv(fold_train_path, index=False)
                    # Never expose the target column in the validation features file.
                    valid_features = train_df.loc[valid_mask].drop(columns=[contract.target])
                    valid_features.to_csv(fold_valid_path, index=False)

                    spec_payload: dict[str, Any] = {
                        "experiment_id": exp_id,
                        "fold": fold_idx,
                        "n_splits": contract.n_splits,
                        "task_type": contract.task_type,
                        "target": contract.target,
                        "id_columns": contract.id_columns,
                        "metric": contract.metric,
                        "direction": contract.direction,
                        "seed": contract.seed,
                        "prediction_column": contract.prediction_column,
                        "train_path": str(fold_train_path),
                        "valid_features_path": str(fold_valid_path),
                        "prediction_output_path": str(pred_out_path),
                        "model_artifact_dir": str(model_dir),
                        "params": params,
                    }
                    if test_df is not None:
                        test_df.to_csv(fold_test_path, index=False)
                        spec_payload["test_path"] = str(fold_test_path)
                        spec_payload["test_prediction_output_path"] = str(test_pred_out_path)
                    else:
                        spec_payload["test_path"] = None
                        spec_payload["test_prediction_output_path"] = None

                    fold_spec_path = fold_dir / "fold_spec.json"
                    atomic_write_json(fold_spec_path, spec_payload)

                    proc = subprocess.run(
                        [
                            self.python_executable,
                            str(script_path),
                            "--fold-spec",
                            str(fold_spec_path),
                        ],
                        cwd=fold_dir,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                    )
                    if proc.returncode != 0:
                        raise ExperimentExecutionError(
                            f"Fold {fold_idx} script exited with {proc.returncode}: "
                            f"{(proc.stderr or proc.stdout).strip()[:2000]}"
                        )
                    if not pred_out_path.is_file():
                        raise PredictionValidationError(
                            f"Fold {fold_idx}: script did not write {pred_out_path.name}."
                        )

                    pred_df = pd.read_csv(pred_out_path)
                    expected_valid_ids = train_df.loc[valid_mask, contract.id_columns]
                    valid_values = validate_prediction_df(
                        pred_df,
                        expected_valid_ids,
                        contract,
                        label=f"fold {fold_idx} valid predictions",
                    )
                    y_valid = train_df.loc[valid_mask, contract.target].to_numpy(dtype=np.float64)
                    fold_score = metric_spec.fn(y_valid, valid_values)
                    fold_scores.append(fold_score)
                    oof_preds[valid_mask] = valid_values

                    if test_df is not None and test_pred_out_path.is_file():
                        test_pred_df = pd.read_csv(test_pred_out_path)
                        expected_test_ids = test_df[contract.id_columns]
                        test_values = validate_prediction_df(
                            test_pred_df,
                            expected_test_ids,
                            contract,
                            label=f"fold {fold_idx} test predictions",
                        )
                        test_fold_preds.append(test_values)

            oof_frame = train_df[contract.id_columns].copy()
            oof_frame[contract.prediction_column] = oof_preds
            oof_values = validate_prediction_df(
                oof_frame,
                train_df[contract.id_columns],
                contract,
                label="assembled OOF predictions",
            )
            y_all = train_df[contract.target].to_numpy(dtype=np.float64)
            overall_score = metric_spec.fn(y_all, oof_values)

            oof_path = exp_dir / "oof.csv"
            oof_frame.to_csv(oof_path, index=False)

            artifacts: list[Path] = [oof_path]
            manifest_files: dict[str, str] = {
                "oof.csv": sha256_file(oof_path),
                "script": script_sha,
            }

            if test_df is not None and len(test_fold_preds) == contract.n_splits:
                avg_test = np.mean(np.stack(test_fold_preds, axis=0), axis=0)
                if contract.metric == "accuracy" and contract.task_type == "binary":
                    avg_test = (avg_test >= 0.5).astype(np.int64)
                test_frame = test_df[contract.id_columns].copy()
                test_frame[contract.prediction_column] = avg_test
                test_out_path = exp_dir / "test_preds.csv"
                test_frame.to_csv(test_out_path, index=False)
                artifacts.append(test_out_path)
                manifest_files["test_preds.csv"] = sha256_file(test_out_path)

            script_snapshot = exp_dir / f"script_{script_path.name}"
            script_snapshot.write_bytes(script_path.read_bytes())
            artifacts.append(script_snapshot)

            duration_seconds = round(time.monotonic() - started, 3)

            manifest_path = exp_dir / "artifact_manifest.json"
            atomic_write_json(
                manifest_path,
                {
                    "experiment_id": exp_id,
                    "validation_version": contract.version,
                    "data_sha256": contract.data_sha256,
                    "folds_sha256": contract.folds_sha256,
                    "files": manifest_files,
                },
            )
            artifacts.append(manifest_path)

            record_event(
                self.paths,
                "experiment.evaluated",
                experiment_id=exp_id,
                status="EVALUATED",
                details={
                    "score": overall_score,
                    "fold_scores": fold_scores,
                    "metric": contract.metric,
                    "direction": contract.direction,
                },
            )

            tracker = MLflowTracker(self.paths)
            run_tags = {**tags}
            if hypothesis:
                run_tags["kaggle_agent.hypothesis"] = hypothesis[:250]
            run_params = {
                **params,
                "script_name": script_path.name,
                "script_sha256": script_sha,
                "n_splits": contract.n_splits,
            }
            mlflow_run_id = tracker.log_evaluation(
                experiment_id=exp_id,
                validation_version=contract.version,
                metric=contract.metric,
                direction=contract.direction,
                score=overall_score,
                fold_scores=fold_scores,
                duration_seconds=duration_seconds,
                git_commit=git_commit,
                params=run_params,
                tags=run_tags,
                artifacts=artifacts,
            )

            state = load_pipeline_state(self.paths)
            if is_better_score(overall_score, state.best_score, contract.direction):
                state.best_experiment_id = exp_id
                state.best_score = overall_score
                state.best_metric = contract.metric
                state.best_direction = contract.direction
            save_pipeline_state(self.paths, state)

            record_event(
                self.paths,
                "experiment.committed",
                experiment_id=exp_id,
                status="COMMITTED",
                details={
                    "score": overall_score,
                    "mlflow_run_id": mlflow_run_id,
                    "artifact_manifest": str(manifest_path),
                    "duration_seconds": duration_seconds,
                },
            )

            return EvaluationResult(
                experiment_id=exp_id,
                status="evaluated",
                validation_version=contract.version,
                metric=contract.metric,
                direction=contract.direction,
                score=overall_score,
                fold_scores=fold_scores,
                mlflow_run_id=mlflow_run_id,
                git_commit=git_commit,
                duration_seconds=duration_seconds,
                artifact_manifest=str(manifest_path),
            )
        except subprocess.TimeoutExpired as exc:
            record_event(
                self.paths,
                "experiment.interrupted",
                experiment_id=exp_id,
                status="INTERRUPTED",
                details={"reason": "timeout", "timeout_seconds": self.timeout_seconds},
            )
            raise ExperimentExecutionError(
                f"Experiment {exp_id} timed out after {self.timeout_seconds}s."
            ) from exc
        except KeyboardInterrupt:
            record_event(
                self.paths,
                "experiment.interrupted",
                experiment_id=exp_id,
                status="INTERRUPTED",
                details={"reason": "keyboard_interrupt"},
            )
            raise
        except BaseException as exc:
            record_event(
                self.paths,
                "experiment.failed",
                experiment_id=exp_id,
                status="FAILED",
                details={"error_type": type(exc).__name__, "message": str(exc)[:500]},
            )
            raise


def load_result_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
