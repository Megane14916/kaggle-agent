"""Per-fold experiment evaluator backed by trusted metrics, isolation, bundles, and MLflow."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from kaggle_agent.adapters.colab import ColabAdapter
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.evaluation.contract import (
    PredictionValidationError,
    ValidationContract,
    load_validation_contract,
    sha256_file,
    validate_prediction_df,
    verify_contract_integrity,
)
from kaggle_agent.evaluation.gate import submit_to_gate_route
from kaggle_agent.evaluation.metrics import get_metric, is_better_score
from kaggle_agent.isolation import (
    IsolationMode,
    build_isolated_command,
    build_sanitized_env,
    resolve_isolation,
)
from kaggle_agent.state import (
    CompetitionPaths,
    allocate_experiment_id,
    atomic_write_json,
    competition_lock,
    load_pipeline_state,
    record_event,
    save_pipeline_state,
)

_IGNORED_BUNDLE_PARTS = {"__pycache__", ".git", ".pytest_cache", ".venv", ".mypy_cache"}
_KEY_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "pydantic", "mlflow")


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    status: str
    validation_version: int
    metric: str
    direction: str
    score: float
    fold_scores: list[float]
    fold_std: float
    best_score_before: float | None = None
    best_score_after: float
    delta_from_best: float | None = None
    improved: bool
    mlflow_run_id: str
    git_commit: str | None = None
    git_dirty: bool = False
    isolation_level: str = "restricted_env"
    duration_seconds: float
    artifact_manifest: str
    backend: str = "local"
    colab_session: str | None = None
    gate_submission_id: str | None = None
    has_test_preds: bool = False


class ExperimentExecutionError(RuntimeError):
    """Raised when a training script fails, times out, or produces invalid outputs."""


def _workspace_git_info(workspace: Path) -> tuple[str | None, bool, str | None]:
    if not (workspace / ".git").exists():
        return None, False, None
    head_proc = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    commit = head_proc.stdout.strip() if head_proc.returncode == 0 else None
    diff_proc = subprocess.run(
        ["git", "-C", str(workspace), "diff", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    diff_text = diff_proc.stdout if diff_proc.returncode == 0 else ""
    status_proc = subprocess.run(
        ["git", "-C", str(workspace), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    dirty = bool(status_proc.returncode == 0 and status_proc.stdout.strip())
    return (commit or None), dirty, (diff_text if diff_text.strip() else None)


def _collect_environment_versions() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for pkg in _KEY_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def create_source_bundle(source_dir: Path, dest_archive: Path) -> list[str]:
    """Archive multi-file source code deterministically, skipping caches, data, and secrets."""
    included: list[str] = []
    dest_archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_archive, "w:gz") as tf:
        for file_path in sorted(source_dir.rglob("*")):
            if not file_path.is_file() or file_path.is_symlink():
                continue
            rel = file_path.relative_to(source_dir)
            if any(part in _IGNORED_BUNDLE_PARTS for part in rel.parts):
                continue
            if (
                rel.name.startswith(".env")
                or rel.name.endswith(".key")
                or rel.name == "kaggle.json"
            ):
                continue
            tf.add(file_path, arcname=rel.as_posix(), recursive=False)
            included.append(rel.as_posix())
    return included


def safe_extract_bundle(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a source tar.gz bundle rejecting traversal paths and symlinks."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts or member.issym() or member.islnk():
                raise ExperimentExecutionError(f"Unsafe source bundle member: {member.name!r}")
            target = (dest_dir / rel).resolve()
            if not target.is_relative_to(dest_dir.resolve()):
                raise ExperimentExecutionError(f"Bundle path escapes dest dir: {member.name!r}")
        tf.extractall(dest_dir, filter="data")


def _remaining_or_raise(deadline: float, exp_id: str, total_seconds: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise ExperimentExecutionError(
            f"Experiment {exp_id} exceeded total wall-clock budget ({total_seconds:.1f}s)."
        )
    return remaining


class LocalEvaluator:
    """Runs a script (plus optional multi-file src bundle) per fold with strict scoring."""

    def __init__(
        self,
        paths: CompetitionPaths,
        *,
        python_executable: str | None = None,
        timeout_seconds: float = 1200.0,
        colab_adapter: ColabAdapter | None = None,
        colab_session: str | None = None,
        isolation_mode: IsolationMode = "auto",
        allow_unisolated_eval: bool = True,
    ) -> None:
        self.paths = paths
        self.python_executable = python_executable or sys.executable
        self.timeout_seconds = timeout_seconds
        if (colab_adapter is None) != (colab_session is None):
            raise ValueError("colab_adapter and colab_session must be provided together.")
        self.colab_adapter = colab_adapter
        self.colab_session = colab_session
        self.isolation_mode = isolation_mode
        self.allow_unisolated_eval = allow_unisolated_eval

    def run_experiment(
        self,
        script_path: Path,
        *,
        source_dir: Path | None = None,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        hypothesis: str | None = None,
        change_summary: str | None = None,
        gate_route_path: Path | None = None,
    ) -> EvaluationResult:
        resolved_script = script_path.resolve()
        if not resolved_script.is_file():
            raise FileNotFoundError(f"Training script not found: {resolved_script}")
        if resolved_script.is_symlink():
            raise ExperimentExecutionError(f"Refusing symlink training script: {resolved_script}")

        with competition_lock(self.paths):
            contract = load_validation_contract(self.paths)
            verify_contract_integrity(self.paths, contract)
            exp_id = allocate_experiment_id(self.paths)
            resolved_src = (
                source_dir.resolve()
                if source_dir is not None and source_dir.is_dir()
                else (self.paths.src_dir if self.paths.src_dir.is_dir() else None)
            )
            return self._execute_locked(
                exp_id=exp_id,
                script_path=resolved_script,
                source_dir=resolved_src,
                contract=contract,
                params=params or {},
                tags=tags or {},
                hypothesis=hypothesis,
                change_summary=change_summary,
                gate_route_path=gate_route_path,
            )

    def _execute_locked(
        self,
        *,
        exp_id: str,
        script_path: Path,
        source_dir: Path | None,
        contract: ValidationContract,
        params: dict[str, Any],
        tags: dict[str, str],
        hypothesis: str | None,
        change_summary: str | None,
        gate_route_path: Path | None,
    ) -> EvaluationResult:
        metric_spec = get_metric(contract.metric)
        backend_name = "colab" if self.colab_adapter is not None else "local"
        isolation_plan = (
            resolve_isolation(self.isolation_mode, allow_unisolated=self.allow_unisolated_eval)
            if backend_name == "local"
            else None
        )
        isolation_level = (
            isolation_plan.level if isolation_plan is not None else "colab_remote_sanitized_env"
        )
        git_commit, git_dirty, git_diff = _workspace_git_info(self.paths.workspace)
        script_sha = sha256_file(script_path)
        exp_dir = self.paths.sessions / "evaluations" / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot multi-file source code + environment versions + git diff for reproducibility.
        source_bundle_path: Path | None = None
        bundled_files: list[str] = []
        if source_dir is not None and source_dir.is_dir():
            bundle_candidate = exp_dir / "source_bundle.tar.gz"
            bundled_files = create_source_bundle(source_dir, bundle_candidate)
            if bundled_files:
                source_bundle_path = bundle_candidate
        env_path = exp_dir / "environment.json"
        atomic_write_json(env_path, _collect_environment_versions())
        diff_path: Path | None = None
        if git_diff:
            diff_path = exp_dir / "git_diff.patch"
            diff_path.write_text(git_diff, encoding="utf-8")

        record_event(
            self.paths,
            "experiment.queued",
            experiment_id=exp_id,
            status="QUEUED",
            details={
                "script": str(script_path),
                "script_sha256": script_sha,
                "validation_version": contract.version,
                "backend": backend_name,
                "isolation_level": isolation_level,
                "colab_session": self.colab_session,
                "hypothesis": hypothesis,
                "change_summary": change_summary,
                "bundled_file_count": len(bundled_files),
            },
        )
        started = time.monotonic()
        # Single wall-clock deadline spanning data sync, prep, and ALL folds!
        exp_deadline = started + self.timeout_seconds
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

            remote_train_csv = ""
            remote_folds_parquet = ""
            remote_test_csv: str | None = None
            if self.colab_adapter is not None and self.colab_session is not None:
                _remaining_or_raise(exp_deadline, exp_id, self.timeout_seconds)
                remote_split_dir = f"/content/kaggle_agent/{self.paths.slug}/_trusted_split"
                remote_train_csv = f"{remote_split_dir}/{contract.train_file}"
                remote_folds_parquet = f"{remote_split_dir}/{contract.folds_manifest}"
                files_to_sync = [
                    (self.paths.data / contract.train_file, remote_train_csv),
                    (self.paths.trusted / contract.folds_manifest, remote_folds_parquet),
                ]
                if test_path is not None and test_path.is_file() and contract.test_file:
                    remote_test_csv = f"{remote_split_dir}/{contract.test_file}"
                    files_to_sync.append((test_path, remote_test_csv))
                sync_key = f"{contract.data_sha256}:{contract.folds_sha256}"
                uploaded = self.colab_adapter.ensure_data_synced(
                    self.colab_session,
                    self.paths,
                    sync_key,
                    files_to_sync,
                )
                record_event(
                    self.paths,
                    "colab.data_synced",
                    experiment_id=exp_id,
                    details={"session": self.colab_session, "uploaded": uploaded},
                )

            fold_col = folds_df["fold"].to_numpy()
            oof_preds = np.full(len(train_df), np.nan, dtype=np.float64)
            fold_scores: list[float] = []
            test_fold_preds: list[np.ndarray] = []

            for fold_idx in range(contract.n_splits):
                remaining_secs = _remaining_or_raise(exp_deadline, exp_id, self.timeout_seconds)
                train_mask = fold_col != fold_idx
                valid_mask = fold_col == fold_idx
                if not np.any(valid_mask):
                    raise ExperimentExecutionError(f"Fold {fold_idx} has zero validation rows.")

                with tempfile.TemporaryDirectory(prefix=f"{exp_id}-f{fold_idx}-") as tmp_dir_str:
                    fold_dir = Path(tmp_dir_str)
                    pred_out_path = fold_dir / "valid_preds.csv"
                    test_pred_out_path = fold_dir / "test_preds.csv"

                    spec_template: dict[str, Any] = {
                        "experiment_id": exp_id,
                        "fold": fold_idx,
                        "n_splits": contract.n_splits,
                        "task_type": contract.task_type,
                        "target": contract.target,
                        "id_columns": contract.id_columns,
                        "metric": contract.metric,
                        "direction": contract.direction,
                        "cv_strategy": contract.cv_strategy,
                        "seed": contract.seed,
                        "prediction_column": contract.prediction_column,
                        "params": params,
                    }

                    if self.colab_adapter is not None and self.colab_session is not None:
                        self.colab_adapter.execute_remote_fold(
                            self.colab_session,
                            slug=self.paths.slug,
                            exp_id=exp_id,
                            fold_idx=fold_idx,
                            script_path=script_path,
                            remote_train_csv=remote_train_csv,
                            remote_folds_parquet=remote_folds_parquet,
                            remote_test_csv=remote_test_csv,
                            spec_template=spec_template,
                            local_valid_pred_out=pred_out_path,
                            local_test_pred_out=(
                                test_pred_out_path if test_df is not None else None
                            ),
                            timeout_seconds=remaining_secs,
                            source_bundle_path=source_bundle_path,
                        )
                    else:
                        assert isolation_plan is not None
                        fold_train_path = fold_dir / "train.csv"
                        fold_valid_path = fold_dir / "valid_features.csv"
                        fold_test_path = fold_dir / "test.csv"
                        fold_script_copy = fold_dir / script_path.name
                        fold_script_copy.write_bytes(script_path.read_bytes())
                        model_dir = fold_dir / "model"
                        model_dir.mkdir()
                        extra_pp: str | None = None
                        if source_bundle_path is not None:
                            src_extract = fold_dir / "src"
                            safe_extract_bundle(source_bundle_path, src_extract)
                            extra_pp = str(src_extract)

                        train_df.loc[train_mask].to_csv(fold_train_path, index=False)
                        valid_features = train_df.loc[valid_mask].drop(columns=[contract.target])
                        valid_features.to_csv(fold_valid_path, index=False)

                        spec_payload = {
                            **spec_template,
                            "train_path": str(fold_train_path),
                            "valid_features_path": str(fold_valid_path),
                            "prediction_output_path": str(pred_out_path),
                            "model_artifact_dir": str(model_dir),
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

                        py_env_root = Path(self.python_executable).resolve().parents[1]
                        cmd = build_isolated_command(
                            isolation_plan,
                            python_executable=self.python_executable,
                            script_path=fold_script_copy,
                            fold_spec_path=fold_spec_path,
                            fold_dir=fold_dir,
                            python_env_root=py_env_root,
                        )
                        proc = subprocess.run(
                            cmd,
                            cwd=fold_dir,
                            env=build_sanitized_env(fold_dir, extra_pythonpath=extra_pp),
                            check=False,
                            capture_output=True,
                            text=True,
                            timeout=remaining_secs,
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
            fold_std = float(np.std(fold_scores)) if len(fold_scores) > 1 else 0.0

            oof_path = exp_dir / "oof.csv"
            oof_frame.to_csv(oof_path, index=False)

            artifacts: list[Path] = [oof_path, env_path]
            manifest_files: dict[str, str] = {
                "oof.csv": sha256_file(oof_path),
                "script": script_sha,
                "environment.json": sha256_file(env_path),
            }
            if source_bundle_path is not None:
                artifacts.append(source_bundle_path)
                manifest_files["source_bundle.tar.gz"] = sha256_file(source_bundle_path)
            if diff_path is not None:
                artifacts.append(diff_path)
                manifest_files["git_diff.patch"] = sha256_file(diff_path)

            has_test_preds = False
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
                has_test_preds = True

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
                    "seed": contract.seed,
                    "isolation_level": isolation_level,
                    "git_commit": git_commit,
                    "git_dirty": git_dirty,
                    "bundled_files": bundled_files,
                    "files": manifest_files,
                },
            )
            artifacts.append(manifest_path)

            # Compare only against experiments sharing the same validation_version.
            state = load_pipeline_state(self.paths)
            same_version = state.best_validation_version in (None, contract.version)
            best_before = state.best_score if same_version else None
            improved = is_better_score(overall_score, best_before, contract.direction)
            delta_from_best = (
                float(overall_score - best_before) if best_before is not None else None
            )
            best_after = overall_score if improved else float(best_before)

            record_event(
                self.paths,
                "experiment.evaluated",
                experiment_id=exp_id,
                status="EVALUATED",
                details={
                    "score": overall_score,
                    "fold_scores": fold_scores,
                    "fold_std": fold_std,
                    "improved": improved,
                    "metric": contract.metric,
                    "direction": contract.direction,
                },
            )

            tracker = MLflowTracker(self.paths)
            run_tags = {
                **tags,
                "kaggle_agent.backend": backend_name,
                "kaggle_agent.isolation_level": isolation_level,
                "kaggle_agent.has_test_preds": "true" if has_test_preds else "false",
                "kaggle_agent.git_dirty": "true" if git_dirty else "false",
            }
            if self.colab_session:
                run_tags["kaggle_agent.colab_session"] = self.colab_session
            if hypothesis:
                run_tags["kaggle_agent.hypothesis"] = hypothesis[:250]
            if change_summary:
                run_tags["kaggle_agent.change_summary"] = change_summary[:250]
            run_params = {
                **params,
                "backend": backend_name,
                "script_name": script_path.name,
                "script_sha256": script_sha,
                "n_splits": contract.n_splits,
                "cv_strategy": contract.cv_strategy,
                "seed": contract.seed,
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

            if improved:
                state.best_experiment_id = exp_id
                state.best_score = overall_score
                state.best_metric = contract.metric
                state.best_direction = contract.direction
                state.best_validation_version = contract.version
            if has_test_preds:
                prev_sub_best = state.best_submittable_score if same_version else None
                if is_better_score(overall_score, prev_sub_best, contract.direction):
                    state.best_submittable_experiment_id = exp_id
                    state.best_submittable_score = overall_score
            save_pipeline_state(self.paths, state)

            record_event(
                self.paths,
                "experiment.committed",
                experiment_id=exp_id,
                status="COMMITTED",
                details={
                    "score": overall_score,
                    "fold_std": fold_std,
                    "improved": improved,
                    "delta_from_best": delta_from_best,
                    "has_test_preds": has_test_preds,
                    "mlflow_run_id": mlflow_run_id,
                    "artifact_manifest": str(manifest_path),
                    "duration_seconds": duration_seconds,
                    "backend": backend_name,
                    "isolation_level": isolation_level,
                    "colab_session": self.colab_session,
                },
            )

            gate_submission_id: str | None = None
            if gate_route_path is not None:
                gate_resp = submit_to_gate_route(gate_route_path, oof_path)
                sid = gate_resp.get("submission_id")
                gate_submission_id = str(sid) if sid is not None else None
                record_event(
                    self.paths,
                    "gate.accepted",
                    experiment_id=exp_id,
                    details={"submission_id": gate_submission_id},
                )

            return EvaluationResult(
                experiment_id=exp_id,
                status="evaluated",
                validation_version=contract.version,
                metric=contract.metric,
                direction=contract.direction,
                score=overall_score,
                fold_scores=fold_scores,
                fold_std=fold_std,
                best_score_before=best_before,
                best_score_after=best_after,
                delta_from_best=delta_from_best,
                improved=improved,
                mlflow_run_id=mlflow_run_id,
                git_commit=git_commit,
                git_dirty=git_dirty,
                isolation_level=isolation_level,
                duration_seconds=duration_seconds,
                artifact_manifest=str(manifest_path),
                backend=backend_name,
                colab_session=self.colab_session,
                gate_submission_id=gate_submission_id,
                has_test_preds=has_test_preds,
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
