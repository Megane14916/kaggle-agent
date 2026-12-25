"""Per-fold experiment evaluator backed by trusted metrics, isolation, bundles, and MLflow."""

from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.metadata
import json
import platform
import shutil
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
from kaggle_agent.adapters.tracking import LoggedRun, MLflowTracker
from kaggle_agent.budget import BudgetExceededError, check_persisted_cu_budget
from kaggle_agent.evaluation.contract import (
    PredictionValidationError,
    ValidationContract,
    load_validation_contract,
    sha256_file,
    validate_prediction_df,
    verify_contract_integrity,
)
from kaggle_agent.evaluation.gate import submit_to_gate_route
from kaggle_agent.evaluation.metrics import get_metric, is_better_score, score_predictions
from kaggle_agent.isolation import (
    IsolationError,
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
    is_stop_requested,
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
    fingerprint: str | None = None


class ExperimentExecutionError(RuntimeError):
    """Raised when a training script fails, times out, or produces invalid outputs."""


class DuplicateExperimentError(RuntimeError):
    """Raised BEFORE training when an identical committed experiment already exists."""

    def __init__(self, fingerprint: str, existing_run: LoggedRun) -> None:
        self.fingerprint = fingerprint
        self.existing_run = existing_run
        super().__init__(
            f"Duplicate experiment detected before training "
            f"(fingerprint={fingerprint[:12]}, existing={existing_run.experiment_id}, "
            f"score={existing_run.score:.6f})."
        )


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


def _iter_source_files(source_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for file_path in sorted(source_dir.rglob("*")):
        if not file_path.is_file() or file_path.is_symlink():
            continue
        rel = file_path.relative_to(source_dir)
        if any(part in _IGNORED_BUNDLE_PARTS for part in rel.parts):
            continue
        if rel.name.startswith(".env") or rel.name.endswith(".key") or rel.name == "kaggle.json":
            continue
        found.append((rel.as_posix(), file_path))
    return found


def _script_depends_on_source_dir(script_path: Path, source_dir: Path | None) -> bool:
    """Return True if script_path imports a module/package in source_dir (or dynamically)."""
    if source_dir is None or not source_dir.is_dir():
        return False
    local_names = {
        p.stem if p.is_file() else p.name
        for p in source_dir.iterdir()
        if (p.is_file() and p.suffix == ".py") or (p.is_dir() and not p.name.startswith("__"))
    }
    if not local_names:
        return False
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in local_names or top == "importlib":
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return True
            if node.module:
                top = node.module.split(".", 1)[0]
                if top in local_names or top == "importlib":
                    return True
    return False


def compute_experiment_fingerprint(
    *,
    script_sha256: str,
    source_dir: Path | None,
    params: dict[str, Any],
    contract: ValidationContract,
    backend: str,
) -> str:
    """Compute a deterministic content fingerprint independent of mtimes/tar metadata."""
    source_digests: list[dict[str, str]] = []
    if source_dir is not None and source_dir.is_dir():
        for rel_name, fpath in _iter_source_files(source_dir):
            source_digests.append({"path": rel_name, "sha256": sha256_file(fpath)})
    payload = {
        "script_sha256": script_sha256,
        "source_files": source_digests,
        "params": params,
        "validation_version": contract.version,
        "cv_strategy": contract.cv_strategy,
        "metric": contract.metric,
        "seed": contract.seed,
        "data_sha256": contract.data_sha256,
        "folds_sha256": contract.folds_sha256,
        "backend": backend,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_source_bundle(source_dir: Path, dest_archive: Path) -> list[str]:
    """Archive multi-file source code deterministically (zeroed mtime/uid/gid), skipping secrets."""
    included: list[str] = []
    dest_archive.parent.mkdir(parents=True, exist_ok=True)
    with dest_archive.open("wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out:
            with tarfile.open(fileobj=gz_out, mode="w") as tf:
                for rel_name, file_path in _iter_source_files(source_dir):
                    data = file_path.read_bytes()
                    info = tarfile.TarInfo(name=rel_name)
                    info.size = len(data)
                    info.mode = 0o644
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    import io

                    tf.addfile(info, io.BytesIO(data))
                    included.append(rel_name)
    return included


def restore_experiment_code(paths: CompetitionPaths, experiment_id: str, dest_dir: Path) -> Path:
    """Restore saved script and multi-file source bundle from an experiment's artifacts."""
    eval_dir = paths.sessions / "evaluations" / experiment_id
    manifest_path = eval_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"artifact_manifest.json not found for {experiment_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    bundle = eval_dir / "source_bundle.tar.gz"
    if bundle.is_file():
        expected = manifest.get("files", {}).get("source_bundle.tar.gz")
        if expected and sha256_file(bundle) != expected:
            raise ExperimentExecutionError(
                f"source_bundle.tar.gz hash mismatch for {experiment_id}"
            )
        safe_extract_bundle(bundle, dest_dir / "src")
    script_files = sorted(eval_dir.glob("script_*.py"))
    if not script_files:
        raise FileNotFoundError(f"Saved script snapshot not found for {experiment_id}")
    restored_script = dest_dir / script_files[0].name.removeprefix("script_")
    shutil.copyfile(script_files[0], restored_script)
    return restored_script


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
        allow_weak_colab_isolation: bool | None = None,
        docker_image: str = "python:3.12-slim",
        max_session_cu: float | None = None,
        max_competition_cu: float | None = None,
        budget_session_id: str | None = None,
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
        # Separate Colab weak-isolation flag from local sandbox requirement.
        self.allow_weak_colab_isolation = (
            allow_unisolated_eval
            if allow_weak_colab_isolation is None
            else allow_weak_colab_isolation
        )
        self.docker_image = docker_image
        self.max_session_cu = max_session_cu
        self.max_competition_cu = max_competition_cu
        self.budget_session_id = budget_session_id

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
        allow_duplicate: bool = False,
        max_deadline_monotonic: float | None = None,
        display_script_name: str | None = None,
    ) -> EvaluationResult:
        resolved_script = script_path.resolve()
        if not resolved_script.is_file():
            raise FileNotFoundError(f"Training script not found: {resolved_script}")
        if resolved_script.is_symlink():
            raise ExperimentExecutionError(f"Refusing symlink training script: {resolved_script}")
        if is_stop_requested(self.paths):
            raise ExperimentExecutionError("Stop requested before starting experiment.")

        with competition_lock(self.paths):
            contract = load_validation_contract(self.paths)
            verify_contract_integrity(self.paths, contract)
            backend_name = "colab" if self.colab_adapter is not None else "local"
            if backend_name == "colab" and not self.allow_weak_colab_isolation:
                raise IsolationError(
                    "Colab execution runs as a single VM user (strong OS isolation unavailable) "
                    "and allow_weak_colab_isolation=False forbids running on Colab. "
                    "Enable allow_weak_colab_isolation=true or pass --allow-weak-colab-isolation."
                )
            resolved_src = (
                source_dir.resolve()
                if source_dir is not None and source_dir.is_dir()
                else (self.paths.src_dir if self.paths.src_dir.is_dir() else None)
            )
            script_sha = sha256_file(resolved_script)
            run_params = params or {}
            fp_source_dir = (
                source_dir.resolve()
                if source_dir is not None and source_dir.is_dir()
                else (
                    resolved_src
                    if _script_depends_on_source_dir(resolved_script, resolved_src)
                    else None
                )
            )
            fingerprint = compute_experiment_fingerprint(
                script_sha256=script_sha,
                source_dir=fp_source_dir,
                params=run_params,
                contract=contract,
                backend=backend_name,
            )
            if not allow_duplicate and self.paths.mlflow_db.is_file():
                existing = MLflowTracker(self.paths).find_committed_by_fingerprint(
                    fingerprint, validation_version=contract.version
                )
                if existing is not None:
                    record_event(
                        self.paths,
                        "experiment.duplicate_skipped",
                        details={
                            "fingerprint": fingerprint,
                            "existing_experiment_id": existing.experiment_id,
                            "existing_score": existing.score,
                        },
                    )
                    raise DuplicateExperimentError(fingerprint, existing)

            exp_id = allocate_experiment_id(self.paths)
            return self._execute_locked(
                exp_id=exp_id,
                script_path=resolved_script,
                script_sha=script_sha,
                fingerprint=fingerprint,
                source_dir=resolved_src,
                contract=contract,
                params=run_params,
                tags=tags or {},
                hypothesis=hypothesis,
                change_summary=change_summary,
                gate_route_path=gate_route_path,
                max_deadline_monotonic=max_deadline_monotonic,
                display_script_name=display_script_name,
            )

    def _execute_locked(
        self,
        *,
        exp_id: str,
        script_path: Path,
        script_sha: str,
        fingerprint: str,
        source_dir: Path | None,
        contract: ValidationContract,
        params: dict[str, Any],
        tags: dict[str, str],
        hypothesis: str | None,
        change_summary: str | None,
        gate_route_path: Path | None,
        max_deadline_monotonic: float | None,
        display_script_name: str | None = None,
    ) -> EvaluationResult:
        metric_spec = get_metric(contract.metric)
        backend_name = "colab" if self.colab_adapter is not None else "local"
        isolation_plan = (
            resolve_isolation(self.isolation_mode, allow_unisolated=self.allow_unisolated_eval)
            if backend_name == "local"
            else None
        )
        isolation_level = (
            isolation_plan.level if isolation_plan is not None else "colab_label_stripped_env"
        )
        git_commit, git_dirty, git_diff = _workspace_git_info(self.paths.workspace)
        exp_dir = self.paths.sessions / "evaluations" / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot the exact script & multi-file source bundle BEFORE any fold runs so
        # mid-run edits to workspace cannot mutate what gets evaluated or logged.
        script_snapshot = exp_dir / f"script_{script_path.name}"
        script_snapshot.write_bytes(script_path.read_bytes())
        source_bundle_path: Path | None = None
        bundled_files: list[str] = []
        if source_dir is not None and source_dir.is_dir():
            bundle_candidate = exp_dir / "source_bundle.tar.gz"
            bundled_files = create_source_bundle(source_dir, bundle_candidate)
            if bundled_files:
                source_bundle_path = bundle_candidate
        env_path = exp_dir / "environment.json"
        if backend_name == "local":
            atomic_write_json(env_path, _collect_environment_versions())
        diff_path: Path | None = None
        if git_diff:
            diff_path = exp_dir / "git_diff.patch"
            diff_path.write_text(git_diff, encoding="utf-8")

        script_text = script_path.read_text(encoding="utf-8", errors="ignore")
        domain_warnings: list[str] = []
        if (
            "sort=False" in script_text
            and "groupby(" in script_text
            and ".to_numpy(" in script_text
        ):
            domain_warnings.append(
                "row_order_hazard: groupby(..., sort=False) mixed with .to_numpy() detected; "
                "use sort=True and explicit .map() to stay row-order invariant."
            )
            record_event(
                self.paths,
                "experiment.domain_warning",
                experiment_id=exp_id,
                details={"warnings": domain_warnings},
            )
        record_event(
            self.paths,
            "experiment.queued",
            experiment_id=exp_id,
            status="QUEUED",
            details={
                "script": str(script_path),
                "script_sha256": script_sha,
                "fingerprint": fingerprint,
                "validation_version": contract.version,
                "backend": backend_name,
                "isolation_level": isolation_level,
                "colab_session": self.colab_session,
                "hypothesis": hypothesis,
                "change_summary": change_summary,
                "bundled_file_count": len(bundled_files),
                "domain_warnings": domain_warnings,
            },
        )
        started = time.monotonic()
        # Single wall-clock deadline spanning data sync, prep, and ALL folds,
        # further clamped to the outer run's monotonic deadline when provided.
        exp_deadline = started + self.timeout_seconds
        if max_deadline_monotonic is not None:
            exp_deadline = min(exp_deadline, max_deadline_monotonic)
        effective_budget_secs = max(0.0, exp_deadline - started)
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

            # On Colab, cache ONLY unlabeled test.csv on the VM; per-fold train/valid_features
            # are uploaded per fold with validation targets kept strictly local!
            remote_test_csv: str | None = None
            if self.colab_adapter is not None and self.colab_session is not None:
                _remaining_or_raise(exp_deadline, exp_id, effective_budget_secs)
                if test_path is not None and test_path.is_file() and contract.test_file:
                    remote_cache_dir = f"/content/kaggle_agent/{self.paths.slug}/cache"
                    remote_test_csv = f"{remote_cache_dir}/{contract.test_file}"
                    test_sha = sha256_file(test_path)
                    sync_timeout = _remaining_or_raise(exp_deadline, exp_id, effective_budget_secs)
                    uploaded = self.colab_adapter.ensure_data_synced(
                        self.colab_session,
                        self.paths,
                        f"test_only:{test_sha}",
                        [(test_path, remote_test_csv)],
                        timeout_seconds=sync_timeout,
                    )
                    record_event(
                        self.paths,
                        "colab.data_synced",
                        experiment_id=exp_id,
                        details={
                            "session": self.colab_session,
                            "uploaded": uploaded,
                            "scope": "test_only_labels_local",
                        },
                    )

            # Preload optional auxiliary relational tables (e.g. train/VS.csv, test/VS.csv).
            aux_train_dir = self.paths.data / "train"
            aux_test_dir = self.paths.data / "test"
            aux_train_tables: dict[str, pd.DataFrame] = {}
            if aux_train_dir.is_dir():
                for csv_p in sorted(aux_train_dir.glob("*.csv")):
                    aux_train_tables[csv_p.name] = pd.read_csv(csv_p)
            aux_test_tables: dict[str, Path] = {}
            if aux_test_dir.is_dir():
                for csv_p in sorted(aux_test_dir.glob("*.csv")):
                    aux_test_tables[csv_p.name] = csv_p

            drop_cols = [contract.target]
            if contract.event_column:
                drop_cols.append(contract.event_column)

            fold_col = folds_df["fold"].to_numpy()
            oof_preds = np.full(len(train_df), np.nan, dtype=np.float64)
            fold_scores: list[float] = []
            test_fold_preds: list[np.ndarray] = []

            for fold_idx in range(contract.n_splits):
                if is_stop_requested(self.paths):
                    raise ExperimentExecutionError("Stop requested during experiment folds.")
                if (
                    self.colab_adapter is not None
                    and self.max_session_cu is not None
                    and self.max_competition_cu is not None
                ):
                    cu_res = check_persisted_cu_budget(
                        self.paths,
                        expected_session_id=self.budget_session_id,
                        max_session_cu=self.max_session_cu,
                        max_competition_cu=self.max_competition_cu,
                    )
                    if not cu_res.get("ok", True):
                        raise BudgetExceededError(str(cu_res.get("reason", "CU budget exceeded.")))
                remaining_secs = _remaining_or_raise(exp_deadline, exp_id, effective_budget_secs)
                train_mask = fold_col != fold_idx
                valid_mask = fold_col == fold_idx
                if not np.any(valid_mask):
                    raise ExperimentExecutionError(f"Fold {fold_idx} has zero validation rows.")

                with tempfile.TemporaryDirectory(prefix=f"{exp_id}-f{fold_idx}-") as tmp_dir_str:
                    fold_dir = Path(tmp_dir_str)
                    pred_out_path = fold_dir / "valid_preds.csv"
                    test_pred_out_path = fold_dir / "test_preds.csv"
                    fold_train_path = fold_dir / "train.csv"
                    fold_valid_path = fold_dir / "valid_features.csv"

                    train_df.loc[train_mask].to_csv(fold_train_path, index=False)
                    valid_features = train_df.loc[valid_mask].drop(columns=drop_cols)
                    valid_features.to_csv(fold_valid_path, index=False)

                    # Build leak-free per-fold auxiliary tables filtered strictly by ID!
                    aux_bundle_path: Path | None = None
                    if aux_train_tables or aux_test_tables:
                        id_col0 = contract.id_columns[0]
                        train_ids = set(train_df.loc[train_mask, id_col0].astype(str))
                        valid_ids = set(train_df.loc[valid_mask, id_col0].astype(str))
                        fold_aux_train = fold_dir / "train"
                        fold_aux_valid = fold_dir / "valid"
                        fold_aux_test = fold_dir / "test"
                        fold_aux_train.mkdir()
                        fold_aux_valid.mkdir()
                        fold_aux_test.mkdir()
                        for tname, tdf in aux_train_tables.items():
                            if id_col0 in tdf.columns:
                                key_s = tdf[id_col0].astype(str)
                                tdf.loc[key_s.isin(train_ids)].to_csv(
                                    fold_aux_train / tname, index=False
                                )
                                tdf.loc[key_s.isin(valid_ids)].to_csv(
                                    fold_aux_valid / tname, index=False
                                )
                        for tname, tpath in aux_test_tables.items():
                            shutil.copyfile(tpath, fold_aux_test / tname)
                        if self.colab_adapter is not None:
                            aux_bundle_path = fold_dir / "aux_bundle.tar.gz"
                            with tarfile.open(aux_bundle_path, "w:gz") as tf:
                                for sub_dir_name in ("train", "valid", "test"):
                                    sd = fold_dir / sub_dir_name
                                    for csv_f in sorted(sd.glob("*.csv")):
                                        tf.add(csv_f, arcname=f"{sub_dir_name}/{csv_f.name}")

                    spec_template: dict[str, Any] = {
                        "experiment_id": exp_id,
                        "fold": fold_idx,
                        "n_splits": contract.n_splits,
                        "task_type": contract.task_type,
                        "target": contract.target,
                        "event_column": contract.event_column,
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
                            script_path=script_snapshot,
                            remote_test_csv=remote_test_csv,
                            spec_template=spec_template,
                            local_valid_pred_out=pred_out_path,
                            local_test_pred_out=(
                                test_pred_out_path if test_df is not None else None
                            ),
                            timeout_seconds=remaining_secs,
                            source_bundle_path=source_bundle_path,
                            local_fold_train_csv=fold_train_path,
                            local_fold_valid_features_csv=fold_valid_path,
                            local_env_out=env_path if fold_idx == 0 else None,
                            aux_bundle_path=aux_bundle_path,
                        )
                    else:
                        assert isolation_plan is not None
                        fold_test_path = fold_dir / "test.csv"
                        fold_script_copy = fold_dir / script_path.name
                        fold_script_copy.write_bytes(script_snapshot.read_bytes())
                        model_dir = fold_dir / "model"
                        model_dir.mkdir()
                        extra_pp: str | None = None
                        has_src_dir = False
                        if source_bundle_path is not None:
                            src_extract = fold_dir / "src"
                            safe_extract_bundle(source_bundle_path, src_extract)
                            extra_pp = str(src_extract)
                            has_src_dir = True

                        use_docker_paths = isolation_plan.level == "docker"
                        if use_docker_paths:
                            spec_payload = {
                                **spec_template,
                                "train_path": "/work/train.csv",
                                "valid_features_path": "/work/valid_features.csv",
                                "prediction_output_path": "/work/valid_preds.csv",
                                "model_artifact_dir": "/work/model",
                                "train_aux_dir": "/work/train" if aux_train_tables else None,
                                "valid_aux_dir": "/work/valid" if aux_train_tables else None,
                                "test_aux_dir": "/work/test" if aux_test_tables else None,
                            }
                            if test_df is not None:
                                test_df.to_csv(fold_test_path, index=False)
                                spec_payload["test_path"] = "/work/test.csv"
                                spec_payload["test_prediction_output_path"] = "/work/test_preds.csv"
                            else:
                                spec_payload["test_path"] = None
                                spec_payload["test_prediction_output_path"] = None
                        else:
                            spec_payload = {
                                **spec_template,
                                "train_path": str(fold_train_path),
                                "valid_features_path": str(fold_valid_path),
                                "prediction_output_path": str(pred_out_path),
                                "model_artifact_dir": str(model_dir),
                                "train_aux_dir": (
                                    str(fold_dir / "train") if aux_train_tables else None
                                ),
                                "valid_aux_dir": (
                                    str(fold_dir / "valid") if aux_train_tables else None
                                ),
                                "test_aux_dir": (
                                    str(fold_dir / "test") if aux_test_tables else None
                                ),
                            }
                            if test_df is not None:
                                test_df.to_csv(fold_test_path, index=False)
                                spec_payload["test_path"] = str(fold_test_path)
                                spec_payload["test_prediction_output_path"] = str(
                                    test_pred_out_path
                                )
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
                            docker_image=self.docker_image,
                            has_src_dir=has_src_dir,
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
                    e_valid = (
                        train_df.loc[valid_mask, contract.event_column].to_numpy(dtype=np.float64)
                        if contract.event_column
                        else None
                    )
                    fold_score = score_predictions(
                        metric_spec, y_valid, valid_values, event_observed=e_valid
                    )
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
            e_all = (
                train_df[contract.event_column].to_numpy(dtype=np.float64)
                if contract.event_column
                else None
            )
            overall_score = score_predictions(
                metric_spec, y_all, oof_values, event_observed=e_all
            )
            fold_std = float(np.std(fold_scores)) if len(fold_scores) > 1 else 0.0

            oof_path = exp_dir / "oof.csv"
            oof_frame.to_csv(oof_path, index=False)

            if not env_path.is_file():
                atomic_write_json(
                    env_path,
                    {
                        "backend": backend_name,
                        "note": "remote environment capture unavailable",
                    },
                )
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

            artifacts.append(script_snapshot)

            duration_seconds = round(time.monotonic() - started, 3)

            manifest_path = exp_dir / "artifact_manifest.json"
            atomic_write_json(
                manifest_path,
                {
                    "experiment_id": exp_id,
                    "fingerprint": fingerprint,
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
                "kaggle_agent.fingerprint": fingerprint,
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
                "script_name": (
                    Path(display_script_name).name if display_script_name else script_path.name
                ),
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
                fingerprint=fingerprint,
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
