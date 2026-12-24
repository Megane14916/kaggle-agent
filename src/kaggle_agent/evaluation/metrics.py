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
TaskType = Literal["regression", "binary", "multiclass", "survival"]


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


def harrell_cindex(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """Exact Harrell's C-index matching `lifelines.utils.concordance_index(t, -risk, e)`.

    Higher `risk_scores` means higher risk of event (shorter survival time).
    Permissible pairs:
    - T_i < T_j with E_i == 1
    - T_i == T_j with E_i == 1 and E_j == 0
    Equal-time event pairs (T_i == T_j and E_i == E_j == 1) are excluded.
    """
    t = np.asarray(event_times, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.float64)
    r = np.asarray(risk_scores, dtype=np.float64)
    if not (len(t) == len(e) == len(r)):
        raise ValueError("harrell_cindex inputs must have equal length.")

    event_idx = np.flatnonzero(e == 1.0)
    if len(event_idx) == 0:
        raise ValueError("harrell_cindex requires at least one observed event.")

    concordant = 0.0
    permissible = 0.0
    for i in event_idx:
        ti = t[i]
        ri = r[i]
        mask = (ti < t) | ((ti == t) & (e == 0.0))
        n_comp = int(np.count_nonzero(mask))
        if n_comp == 0:
            continue
        rj = r[mask]
        concordant += float(np.count_nonzero(ri > rj)) + 0.5 * float(np.count_nonzero(ri == rj))
        permissible += float(n_comp)

    if permissible == 0.0:
        raise ValueError("harrell_cindex has zero permissible pairs.")
    return float(concordant / permissible)


def _cindex_placeholder(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise RuntimeError(
        "harrell_cindex requires (event_times, event_observed, risk_scores); "
        "call score_predictions() instead of fn()."
    )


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
    "harrell_cindex": MetricSpec(
        name="harrell_cindex",
        direction="maximize",
        task_types=("survival",),
        fn=_cindex_placeholder,
    ),
}


def score_predictions(
    spec: MetricSpec,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    event_observed: np.ndarray | None = None,
) -> float:
    """Dispatch standard or survival metrics cleanly."""
    if spec.name == "harrell_cindex":
        if event_observed is None:
            raise ValueError("harrell_cindex requires event_observed array.")
        return harrell_cindex(y_true, event_observed, y_pred)
    return float(spec.fn(y_true, y_pred))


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
