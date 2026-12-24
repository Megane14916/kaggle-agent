"""Validation contract, deterministic fold generation, data manifest, and prediction checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from kaggle_agent.evaluation.metrics import Direction, MetricSpec, TaskType, get_metric
from kaggle_agent.state import CompetitionPaths, atomic_write_json, read_json, utc_now_iso

CvStrategy = Literal["kfold", "stratified_kfold", "group_kfold"]


class PredictionValidationError(ValueError):
    """Raised when a model prediction artifact violates the validation contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DataFileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class DataManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slug: str
    created_at: str = Field(default_factory=utc_now_iso)
    files: list[DataFileEntry] = Field(default_factory=list)
    manifest_sha256: str = Field(min_length=64, max_length=64)


def build_data_manifest(paths: CompetitionPaths) -> DataManifest:
    """Compute SHA-256 digests for all files in the competition data directory."""
    entries: list[DataFileEntry] = []
    if paths.data.exists():
        for file_path in sorted(p for p in paths.data.rglob("*") if p.is_file()):
            rel_name = file_path.relative_to(paths.data).as_posix()
            entries.append(
                DataFileEntry(
                    name=rel_name,
                    size_bytes=file_path.stat().st_size,
                    sha256=sha256_file(file_path),
                )
            )
    combined = hashlib.sha256(
        "\n".join(f"{e.name}:{e.size_bytes}:{e.sha256}" for e in entries).encode("utf-8")
    ).hexdigest()
    manifest = DataManifest(
        slug=paths.slug,
        files=entries,
        manifest_sha256=combined,
    )
    atomic_write_json(paths.data_manifest_file, manifest.model_dump(mode="json"))
    return manifest


class ValidationContract(BaseModel):
    """Fixed per-competition evaluation contract stored in `trusted/validation.json`."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1)
    task_type: TaskType
    target: str = Field(min_length=1)
    event_column: str | None = None
    id_columns: list[str] = Field(min_length=1)
    metric: str
    direction: Direction
    cv_strategy: CvStrategy = "kfold"
    group_column: str | None = None
    n_splits: int = Field(ge=2)
    train_file: str = "train.csv"
    test_file: str | None = "test.csv"
    sample_submission_file: str | None = "sample_submission.csv"
    folds_manifest: str = "folds.parquet"
    folds_sha256: str = Field(min_length=64, max_length=64)
    data_sha256: str = Field(min_length=64, max_length=64)
    seed: int = 42
    leakage_notes: list[str] = Field(default_factory=list)
    prediction_column: str = "pred"
    prediction_schema_version: int = 1

    @model_validator(mode="after")
    def validate_metric_compatibility(self) -> ValidationContract:
        spec = get_metric(self.metric)
        if spec.direction != self.direction:
            raise ValueError(
                f"Metric {self.metric!r} has direction {spec.direction!r}, got {self.direction!r}."
            )
        if self.task_type not in spec.task_types:
            raise ValueError(
                f"Metric {self.metric!r} is incompatible with task_type {self.task_type!r}."
            )
        if self.cv_strategy == "group_kfold" and not self.group_column:
            raise ValueError("group_kfold requires a non-empty group_column.")
        if self.group_column and self.group_column == self.target:
            raise ValueError("group_column must not equal target column.")
        if self.task_type == "survival" and not self.event_column:
            raise ValueError("survival task_type requires a non-empty event_column.")
        if self.event_column and (
            self.event_column == self.target or self.event_column in self.id_columns
        ):
            raise ValueError("event_column must be distinct from target and id_columns.")
        return self


def create_validation_contract(
    paths: CompetitionPaths,
    *,
    task_type: TaskType,
    target: str,
    event_column: str | None = None,
    id_columns: list[str],
    metric: str,
    n_splits: int = 5,
    seed: int = 42,
    version: int | None = None,
    auto_bump_version: bool = False,
    cv_strategy: CvStrategy | None = None,
    group_column: str | None = None,
    leakage_notes: list[str] | None = None,
    train_file: str = "train.csv",
    test_file: str | None = "test.csv",
    sample_submission_file: str | None = "sample_submission.csv",
) -> ValidationContract:
    """Create and persist a fixed CV fold manifest and validation contract.

    Prevents silently overwriting an existing contract version with different settings:
    - If an identical contract already exists, returns it unchanged (no version bump).
    - If settings differ and `auto_bump_version=True` (or `version is None`), increments version.
    - If settings differ and an explicit `version <= existing.version` is given, raises ValueError.
    """
    spec = get_metric(metric)
    if task_type not in spec.task_types:
        raise ValueError(f"Metric {metric!r} does not support task_type {task_type!r}.")

    train_path = paths.data / train_file
    if not train_path.is_file():
        raise FileNotFoundError(f"Training file not found: {train_path}")

    # Always compute manifest over actual current data files.
    manifest = build_data_manifest(paths)

    train_df = pd.read_csv(train_path)
    required_cols = [*id_columns, target]
    if event_column:
        required_cols.append(event_column)
    if group_column:
        required_cols.append(group_column)
    missing_cols = [c for c in required_cols if c not in train_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {train_file}: {missing_cols}")
    if target in id_columns:
        raise ValueError(f"Target column {target!r} must not be in id_columns.")
    if train_df.duplicated(subset=id_columns).any():
        raise ValueError(f"Duplicate ID keys found in {train_file} for columns {id_columns}.")
    if train_df[target].isna().any():
        raise ValueError(f"Target column {target!r} contains missing values.")

    if task_type == "binary":
        unique_targets = set(train_df[target].unique().tolist())
        if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
            raise ValueError(
                f"Binary target {target!r} must contain both classes 0 and 1, "
                f"got {sorted(unique_targets)}."
            )
    if task_type == "survival":
        if not event_column:
            raise ValueError("survival task_type requires event_column.")
        if train_df[event_column].isna().any():
            raise ValueError(f"Event column {event_column!r} contains missing values.")
        unique_events = set(train_df[event_column].unique().tolist())
        if not unique_events.issubset({0, 1}) or len(unique_events) < 2:
            raise ValueError(
                f"Survival event column {event_column!r} must contain both 0 and 1, "
                f"got {sorted(unique_events)}."
            )

    chosen_strategy: CvStrategy
    if cv_strategy is not None:
        chosen_strategy = cv_strategy
    elif group_column is not None:
        chosen_strategy = "group_kfold"
    elif task_type in {"binary", "multiclass", "survival"}:
        chosen_strategy = "stratified_kfold"
    else:
        chosen_strategy = "kfold"

    folds = np.full(len(train_df), -1, dtype=np.int32)
    if chosen_strategy == "group_kfold":
        if not group_column:
            raise ValueError("group_kfold requires group_column.")
        groups = train_df[group_column]
        if groups.isna().any():
            raise ValueError(f"group_column {group_column!r} contains missing values.")
        if groups.nunique() < n_splits:
            raise ValueError(
                f"group_column {group_column!r} has only {groups.nunique()} unique groups "
                f"for n_splits={n_splits}."
            )
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(train_df, train_df[target], groups=groups)
    elif chosen_strategy == "stratified_kfold":
        if task_type not in {"binary", "multiclass", "survival"}:
            raise ValueError("stratified_kfold requires binary, multiclass, or survival.")
        strat_col = event_column if task_type == "survival" else target
        assert strat_col is not None
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(train_df, train_df[strat_col])
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(train_df)

    for fold_idx, (_, valid_idx) in enumerate(split_iter):
        folds[valid_idx] = fold_idx

    if (folds < 0).any():
        raise RuntimeError("Fold assignment left unassigned rows.")

    fold_frame = train_df[id_columns].copy()
    fold_frame["row_index"] = np.arange(len(train_df), dtype=np.int64)
    fold_frame["fold"] = folds

    resolved_test = test_file if (test_file and (paths.data / test_file).is_file()) else None
    resolved_sample = (
        sample_submission_file
        if (sample_submission_file and (paths.data / sample_submission_file).is_file())
        else None
    )

    # Compare against existing contract before mutating files so identical retries stay clean
    # and different conditions never silently overwrite the same version number!
    target_version = 1 if version is None else version
    if paths.validation_file.is_file():
        existing = load_validation_contract(paths)
        same_spec = (
            existing.task_type == task_type
            and existing.target == target
            and existing.event_column == event_column
            and existing.id_columns == id_columns
            and existing.metric == metric
            and existing.direction == spec.direction
            and existing.cv_strategy == chosen_strategy
            and existing.group_column == group_column
            and existing.n_splits == n_splits
            and existing.seed == seed
            and existing.train_file == train_file
            and existing.test_file == resolved_test
            and existing.sample_submission_file == resolved_sample
            and existing.data_sha256 == manifest.manifest_sha256
        )
        if same_spec and (version is None or version == existing.version):
            return existing
        if not same_spec:
            if version is None or auto_bump_version:
                target_version = existing.version + 1
            elif version <= existing.version:
                raise ValueError(
                    f"Cannot overwrite validation contract v{existing.version} with different "
                    f"settings (requested v{version}). Use version={existing.version + 1} or "
                    "auto_bump_version=True."
                )

    paths.trusted.mkdir(parents=True, exist_ok=True)
    fold_frame.to_parquet(paths.folds_file, index=False)
    folds_sha = sha256_file(paths.folds_file)

    contract = ValidationContract(
        version=target_version,
        task_type=task_type,
        target=target,
        event_column=event_column,
        id_columns=id_columns,
        metric=metric,
        direction=spec.direction,
        cv_strategy=chosen_strategy,
        group_column=group_column,
        n_splits=n_splits,
        train_file=train_file,
        test_file=resolved_test,
        sample_submission_file=resolved_sample,
        folds_manifest=paths.folds_file.name,
        folds_sha256=folds_sha,
        data_sha256=manifest.manifest_sha256,
        seed=seed,
        leakage_notes=list(leakage_notes or []),
    )
    atomic_write_json(paths.validation_file, contract.model_dump(mode="json"))
    return contract


def load_validation_contract(paths: CompetitionPaths) -> ValidationContract:
    contract = ValidationContract.model_validate(read_json(paths.validation_file))
    return contract


def verify_contract_integrity(paths: CompetitionPaths, contract: ValidationContract) -> None:
    """Verify folds manifest hash AND re-hash actual files inside `data/` against the contract."""
    folds_path = paths.trusted / contract.folds_manifest
    if not folds_path.is_file():
        raise FileNotFoundError(f"Folds manifest missing: {folds_path}")
    actual_folds_sha = sha256_file(folds_path)
    if actual_folds_sha != contract.folds_sha256:
        raise ValueError(
            f"Folds manifest hash mismatch: "
            f"expected {contract.folds_sha256}, got {actual_folds_sha}."
        )
    # Recompute SHA-256 of actual files on disk (do not trust cached data_manifest.json alone!).
    entries: list[DataFileEntry] = []
    if paths.data.exists():
        for file_path in sorted(p for p in paths.data.rglob("*") if p.is_file()):
            rel_name = file_path.relative_to(paths.data).as_posix()
            entries.append(
                DataFileEntry(
                    name=rel_name,
                    size_bytes=file_path.stat().st_size,
                    sha256=sha256_file(file_path),
                )
            )
    actual_data_sha = hashlib.sha256(
        "\n".join(f"{e.name}:{e.size_bytes}:{e.sha256}" for e in entries).encode("utf-8")
    ).hexdigest()
    if actual_data_sha != contract.data_sha256:
        raise ValueError(
            f"Actual data directory hash mismatch: "
            f"expected {contract.data_sha256}, got {actual_data_sha}."
        )


def _normalize_id_frame(df: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    normalized = pd.DataFrame(index=df.index)
    for col in id_columns:
        normalized[col] = df[col].astype(str)
    return normalized


def validate_prediction_df(
    pred_df: pd.DataFrame,
    expected_ids: pd.DataFrame,
    contract: ValidationContract,
    *,
    label: str = "predictions",
) -> np.ndarray:
    """Strictly validate prediction IDs, order, row count, NaN/Inf, dtype, and value range.

    Returns the validated numeric prediction vector as a float64 numpy array.
    """
    metric_spec: MetricSpec = get_metric(contract.metric)
    required_cols = [*contract.id_columns, contract.prediction_column]
    missing_cols = [c for c in required_cols if c not in pred_df.columns]
    if missing_cols:
        raise PredictionValidationError(
            f"{label}: missing required columns {missing_cols}; expected {required_cols}."
        )

    if len(pred_df) != len(expected_ids):
        raise PredictionValidationError(
            f"{label}: row count mismatch: expected {len(expected_ids)}, got {len(pred_df)}."
        )

    if pred_df[contract.id_columns].isna().any().any():
        raise PredictionValidationError(f"{label}: ID columns contain missing values.")

    if pred_df.duplicated(subset=contract.id_columns).any():
        raise PredictionValidationError(f"{label}: duplicate ID rows detected.")

    actual_ids = _normalize_id_frame(pred_df, contract.id_columns).reset_index(drop=True)
    ref_ids = _normalize_id_frame(expected_ids, contract.id_columns).reset_index(drop=True)
    if not actual_ids.equals(ref_ids):
        raise PredictionValidationError(
            f"{label}: ID values or row order do not match expected IDs."
        )

    raw_series = pred_df[contract.prediction_column]
    if raw_series.isna().any():
        raise PredictionValidationError(
            f"{label}: prediction column {contract.prediction_column!r} contains missing values."
        )

    if pd.api.types.is_bool_dtype(raw_series):
        raise PredictionValidationError(
            f"{label}: prediction column {contract.prediction_column!r} must be numeric, not bool."
        )

    try:
        values = raw_series.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise PredictionValidationError(
            f"{label}: prediction column {contract.prediction_column!r} is not numeric: {exc}"
        ) from exc

    if not np.all(np.isfinite(values)):
        raise PredictionValidationError(
            f"{label}: prediction column {contract.prediction_column!r} contains NaN or Inf."
        )

    if metric_spec.requires_probability and (np.any(values < 0.0) or np.any(values > 1.0)):
        raise PredictionValidationError(
            f"{label}: metric {contract.metric!r} requires probabilities in [0, 1]."
        )

    if metric_spec.requires_non_negative and np.any(values < 0.0):
        raise PredictionValidationError(
            f"{label}: metric {contract.metric!r} requires non-negative predictions."
        )

    if contract.metric == "accuracy" and contract.task_type == "binary":
        unique_vals = set(np.unique(values).tolist())
        if not unique_vals.issubset({0.0, 1.0}):
            raise PredictionValidationError(
                f"{label}: binary accuracy expects class labels in {{0, 1}}, "
                f"got {sorted(unique_vals)[:10]}."
            )

    return values


def format_contract_summary(contract: ValidationContract) -> dict[str, Any]:
    return {
        "version": contract.version,
        "task_type": contract.task_type,
        "target": contract.target,
        "id_columns": contract.id_columns,
        "metric": contract.metric,
        "direction": contract.direction,
        "n_splits": contract.n_splits,
        "seed": contract.seed,
        "data_sha256": contract.data_sha256,
        "folds_sha256": contract.folds_sha256,
    }
