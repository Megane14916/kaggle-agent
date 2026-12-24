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
    """Official Kaggle progression medal rank cutoffs (None means 0 medals awarded)."""

    gold_rank: int | None
    silver_rank: int | None
    bronze_rank: int | None


def compute_medal_thresholds(team_count: int) -> MedalThresholds | None:
    """Compute Kaggle official provisional medal rank cutoffs from team count.

    Per Kaggle's Progression System docs, percentages are ALWAYS rounded down:
    - 0-99 teams:   gold=floor(10%) (None if <10 teams), silver=floor(20%), bronze=floor(40%)
    - 100-249:      gold=10, silver=floor(20%), bronze=floor(40%)
    - 250-999:      gold=10+floor(0.2%), silver=50, bronze=100
    - 1000+ teams:  gold=10+floor(0.2%), silver=floor(5%), bronze=floor(10%)
    """
    if team_count < 1:
        return None
    if team_count < 100:
        gold = math.floor(team_count * 0.10)
        silver = math.floor(team_count * 0.20)
        bronze = math.floor(team_count * 0.40)
        return MedalThresholds(
            gold_rank=gold if gold >= 1 else None,
            silver_rank=silver if silver >= 1 else None,
            bronze_rank=bronze if bronze >= 1 else None,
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


def summarize_user_submissions(
    submissions: list[dict[str, Any]],
    *,
    direction: str | None,
) -> dict[str, Any]:
    """Extract latest Public LB score, best Public LB score, and matched description/date."""
    scored: list[tuple[str, float, str]] = []
    for row in submissions:
        raw_score = row.get("publicScore")
        if raw_score is None or str(raw_score).strip() == "":
            continue
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            continue
        ts = str(row.get("date") or row.get("submissionDate") or "")
        desc = str(row.get("description") or "")
        scored.append((ts, score, desc))

    if not scored:
        return {
            "latest_public_score": None,
            "latest_description": None,
            "best_public_score": None,
            "best_description": None,
            "submission_count": len(submissions),
        }

    scored.sort(key=lambda item: item[0])
    latest_ts, latest_score, latest_desc = scored[-1]
    if direction == "maximize":
        best_item = max(scored, key=lambda item: item[1])
    else:
        best_item = min(scored, key=lambda item: item[1])
    return {
        "latest_public_score": latest_score,
        "latest_description": latest_desc,
        "latest_submitted_at": latest_ts or None,
        "best_public_score": best_item[1],
        "best_description": best_item[2],
        "submission_count": len(submissions),
    }


def analyze_leaderboard_position(
    *,
    category: str | None,
    reward: str | None,
    team_count: int | None,
    user_rank: int | None,
    user_score: float | None,
    best_user_score: float | None = None,
    top_score: float | None,
    direction: str | None,
    medal_scores: dict[str, float] | None = None,
    matched_cv: float | None = None,
    matched_experiment_id: str | None = None,
    best_cv: float | None = None,
    is_stale: bool = False,
    fetched_at: str | None = None,
    field_status: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize rank percentile, provisional medal cutoffs & gaps, and matched CV/LB delta."""
    eligible = is_medal_eligible(category, reward)
    thresholds = (
        compute_medal_thresholds(team_count)
        if (eligible is True and team_count is not None and team_count > 0)
        else None
    )
    percentile: float | None = None
    if user_rank is not None and user_rank > 0 and team_count is not None and team_count > 0:
        percentile = round((user_rank / team_count) * 100.0, 2)

    ref_score = user_score if user_score is not None else best_user_score
    gaps: dict[str, float | None] = {}
    if ref_score is not None and medal_scores:
        for medal_name in ("gold", "silver", "bronze"):
            target = medal_scores.get(medal_name)
            if target is not None:
                if direction == "minimize":
                    gaps[medal_name] = round(ref_score - target, 6)
                elif direction == "maximize":
                    gaps[medal_name] = round(target - ref_score, 6)

    # Compare CV and Public LB ONLY when they correspond to the exact same candidate!
    matched_cv_lb_delta: float | None = None
    if matched_cv is not None and user_score is not None:
        matched_cv_lb_delta = round(user_score - matched_cv, 6)

    return {
        "medal_eligible": eligible,
        "provisional": True,
        "team_count": team_count,
        "user_rank": user_rank if user_rank else None,
        "top_percent": percentile,
        "user_score": user_score,
        "best_user_score": best_user_score,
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
        "medal_scores": medal_scores or None,
        "medal_score_gaps": gaps or None,
        "matched_experiment_id": matched_experiment_id,
        "matched_cv": matched_cv,
        "cv_lb_delta": matched_cv_lb_delta,
        "best_cv": best_cv,
        "is_stale": is_stale,
        "fetched_at": fetched_at,
        "field_status": field_status or None,
    }


def record_lb_snapshot(paths: CompetitionPaths, snapshot: dict[str, Any]) -> None:
    """Append a timestamped leaderboard/CV snapshot for progression tracking."""
    append_jsonl(paths.lb_history_file, {"recorded_at": utc_now_iso(), **snapshot})
