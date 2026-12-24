"""Official Kaggle competition medal threshold calculation and leaderboard tracking (§4.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kaggle_agent.state import CompetitionPaths, append_jsonl, utc_now_iso

# Categories that do NOT award competition medals per Kaggle progression rules.
_NON_MEDAL_CATEGORIES = frozenset(
    {"getting started", "playground", "community", "inclass", "knowledge", "kudos"}
)


def is_medal_eligible(category: str | None, reward: str | None = None) -> bool | None:
    """Return True/False when category clearly determines medal eligibility, else None."""
    if not category:
        return None
    cat = category.strip().lower()
    if cat in _NON_MEDAL_CATEGORIES:
        return False
    if reward and reward.strip().lower() in {"knowledge", "kudos", "swag"}:
        return False
    if cat in {"featured", "research", "masters", "recruitment"}:
        return True
    return None


@dataclass(frozen=True)
class MedalThresholds:
    gold_rank: int
    silver_rank: int
    bronze_rank: int


def compute_medal_thresholds(team_count: int) -> MedalThresholds | None:
    """Compute Kaggle official provisional medal rank cutoffs from team count."""
    if team_count < 1:
        return None
    if team_count < 100:
        return MedalThresholds(
            gold_rank=max(1, math.floor(team_count * 0.10)),
            silver_rank=max(1, math.floor(team_count * 0.20)),
            bronze_rank=max(1, math.floor(team_count * 0.40)),
        )
    if team_count < 250:
        return MedalThresholds(
            gold_rank=10,
            silver_rank=max(1, math.floor(team_count * 0.20)),
            bronze_rank=max(1, math.floor(team_count * 0.40)),
        )
    if team_count < 1000:
        return MedalThresholds(
            gold_rank=10 + math.floor(team_count * 0.002),
            silver_rank=50,
            bronze_rank=100,
        )
    return MedalThresholds(
        gold_rank=10 + math.floor(team_count * 0.002),
        silver_rank=max(1, math.floor(team_count * 0.05)),
        bronze_rank=max(1, math.floor(team_count * 0.10)),
    )


def analyze_leaderboard_position(
    *,
    category: str | None,
    reward: str | None,
    team_count: int | None,
    user_rank: int | None,
    user_score: float | None,
    top_score: float | None,
    direction: str | None,
    medal_scores: dict[str, float] | None = None,
    best_cv: float | None = None,
    is_stale: bool = False,
    fetched_at: str | None = None,
) -> dict[str, Any]:
    """Summarize rank percentile, medal thresholds (only if eligible), and CV/LB context."""
    eligible = is_medal_eligible(category, reward)
    thresholds = (
        compute_medal_thresholds(team_count)
        if (eligible is True and team_count is not None and team_count > 0)
        else None
    )
    percentile: float | None = None
    if user_rank is not None and user_rank > 0 and team_count is not None and team_count > 0:
        percentile = round((user_rank / team_count) * 100.0, 2)

    gaps: dict[str, float | None] = {}
    if user_score is not None and medal_scores:
        for medal_name in ("gold", "silver", "bronze"):
            target = medal_scores.get(medal_name)
            if target is not None:
                if direction == "minimize":
                    gaps[medal_name] = round(user_score - target, 6)
                elif direction == "maximize":
                    gaps[medal_name] = round(target - user_score, 6)

    cv_lb_delta: float | None = None
    if best_cv is not None and user_score is not None:
        cv_lb_delta = round(user_score - best_cv, 6)

    return {
        "medal_eligible": eligible,
        "team_count": team_count,
        "user_rank": user_rank if user_rank else None,
        "top_percent": percentile,
        "user_score": user_score,
        "top_score": top_score,
        "medal_thresholds": (
            {
                "gold_rank": thresholds.gold_rank,
                "silver_rank": thresholds.silver_rank,
                "bronze_rank": thresholds.bronze_rank,
            }
            if thresholds is not None
            else None
        ),
        "medal_score_gaps": gaps or None,
        "best_cv": best_cv,
        "cv_lb_delta": cv_lb_delta,
        "is_stale": is_stale,
        "fetched_at": fetched_at,
    }


def record_lb_snapshot(paths: CompetitionPaths, snapshot: dict[str, Any]) -> None:
    """Append a timestamped leaderboard/CV snapshot for progression tracking."""
    append_jsonl(paths.lb_history_file, {"recorded_at": utc_now_iso(), **snapshot})
