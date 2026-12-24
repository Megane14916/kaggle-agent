"""Trusted evaluation metrics registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

Direction = Literal["minimize", "maximize"]
TaskType = Literal["regression", "binary", "multiclass"]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: Direction
    task_types: tuple[TaskType, ...]
    fn: Callable[[np.ndarray, np.ndarray], float]
    requires_probability: bool = False
    requires_non_negative: bool = False


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(root_mean_squared_error(y_true, y_pred))


def _rmse_log_price(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.any(y_true < 0) or np.any(y_pred < 0):
        raise ValueError("rmse_log_price requires non-negative targets and predictions.")
    return float(root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def _log_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return float(log_loss(y_true, clipped, labels=[0, 1]))


def _roc_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_pred))


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))


METRICS: dict[str, MetricSpec] = {
    "rmse": MetricSpec(
        name="rmse",
        direction="minimize",
        task_types=("regression",),
        fn=_rmse,
    ),
    "rmse_log_price": MetricSpec(
        name="rmse_log_price",
        direction="minimize",
        task_types=("regression",),
        fn=_rmse_log_price,
        requires_non_negative=True,
    ),
    "mae": MetricSpec(
        name="mae",
        direction="minimize",
        task_types=("regression",),
        fn=_mae,
    ),
    "log_loss": MetricSpec(
        name="log_loss",
        direction="minimize",
        task_types=("binary",),
        fn=_log_loss,
        requires_probability=True,
    ),
    "roc_auc": MetricSpec(
        name="roc_auc",
        direction="maximize",
        task_types=("binary",),
        fn=_roc_auc,
        requires_probability=True,
    ),
    "accuracy": MetricSpec(
        name="accuracy",
        direction="maximize",
        task_types=("binary", "multiclass"),
        fn=_accuracy,
    ),
}


def get_metric(name: str) -> MetricSpec:
    spec = METRICS.get(name)
    if spec is None:
        supported = ", ".join(sorted(METRICS))
        raise ValueError(f"Unsupported metric {name!r}. Supported metrics: {supported}")
    return spec


def is_better_score(candidate: float, current_best: float | None, direction: Direction) -> bool:
    if current_best is None:
        return True
    if direction == "minimize":
        return candidate < current_best
    return candidate > current_best
