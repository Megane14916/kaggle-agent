"""Budget tracking and enforcement for AI invocations, wall time, and Colab CU."""

from __future__ import annotations

import time
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from kaggle_agent.config import AgentProfileConfig, ComputeConfig
from kaggle_agent.state import (
    CompetitionPaths,
    atomic_write_json,
    read_json,
    record_event,
    utc_now_iso,
)

# Conservative upper-bound estimates (CU/hr) used only when live rate measurement is unavailable.
CONSERVATIVE_CU_PER_HR: dict[str, float] = {
    "CPU": 0.0,
    "T4": 2.0,
    "L4": 5.0,
    "G4": 5.5,
    "A100": 15.0,
    "H100": 25.0,
}


class BudgetExceededError(RuntimeError):
    """Raised when an AI invocation, wall-clock, or Colab CU budget limit would be exceeded."""


class BudgetState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    competition_cu_spent: float = Field(default=0.0, ge=0.0)
    competition_agent_invocations: int = Field(default=0, ge=0)
    total_sessions: int = Field(default=0, ge=0)
    updated_at: str = Field(default_factory=utc_now_iso)


def load_budget_state(paths: CompetitionPaths) -> BudgetState:
    if not paths.budget_file.is_file():
        return BudgetState()
    return BudgetState.model_validate(read_json(paths.budget_file))


def save_budget_state(paths: CompetitionPaths, state: BudgetState) -> None:
    state.updated_at = utc_now_iso()
    atomic_write_json(paths.budget_file, state.model_dump(mode="json"))


def estimate_cu_rate(gpu: str | None, measured_rate: float | None = None) -> float:
    """Return measured CU/hr if available, else a conservative estimate for the GPU type."""
    if measured_rate is not None and measured_rate > 0:
        return float(measured_rate)
    key = (gpu or "CPU").upper()
    if key in CONSERVATIVE_CU_PER_HR:
        return CONSERVATIVE_CU_PER_HR[key]
    raise BudgetExceededError(f"Unknown GPU type {gpu!r}; cannot estimate CU rate safely.")


@dataclass
class SessionBudgetTracker:
    """Enforces session-level and competition-level AI, wall-clock, and CU limits."""

    paths: CompetitionPaths
    profile: AgentProfileConfig
    compute: ComputeConfig
    total_wall_seconds: float
    finalize_reserve_seconds: float
    max_agent_invocations: int | None = None
    max_session_cu: float | None = None
    max_competition_cu: float | None = None
    allow_gpu: bool | None = None
    session_agent_invocations: int = 0
    session_cu_spent: float = 0.0
    start_monotonic: float = 0.0

    def __post_init__(self) -> None:
        if self.start_monotonic <= 0.0:
            self.start_monotonic = time.monotonic()
        profile_wall = self.profile.max_duration_minutes * 60.0
        self.total_wall_seconds = min(self.total_wall_seconds, profile_wall)
        self.effective_max_invocations = (
            min(self.max_agent_invocations, self.profile.max_agent_invocations)
            if self.max_agent_invocations is not None
            else self.profile.max_agent_invocations
        )
        self.effective_max_session_cu = (
            min(self.max_session_cu, self.compute.max_session_cu)
            if self.max_session_cu is not None
            else self.compute.max_session_cu
        )
        self.effective_max_competition_cu = (
            min(self.max_competition_cu, self.compute.max_competition_cu)
            if self.max_competition_cu is not None
            else self.compute.max_competition_cu
        )
        self.effective_allow_gpu = (
            self.profile.allow_gpu if self.allow_gpu is None else self.allow_gpu
        )

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    @property
    def remaining_total_seconds(self) -> float:
        return max(0.0, self.total_wall_seconds - self.elapsed_seconds)

    @property
    def remaining_exploration_seconds(self) -> float:
        return max(0.0, self.remaining_total_seconds - self.finalize_reserve_seconds)

    @property
    def remaining_agent_invocations(self) -> int:
        return max(0, self.effective_max_invocations - self.session_agent_invocations)

    def reserve_agent_invocations(self, count: int, *, role: str) -> None:
        """Reserve `count` AI invocations across direct or indirect roles before launching."""
        if count < 1:
            raise ValueError("Invocation count must be >= 1.")
        if self.session_agent_invocations + count > self.effective_max_invocations:
            record_event(
                self.paths,
                "budget.agent_limit_reached",
                details={
                    "role": role,
                    "requested": count,
                    "used": self.session_agent_invocations,
                    "limit": self.effective_max_invocations,
                },
            )
            raise BudgetExceededError(
                f"Agent invocation budget exceeded for {role!r}: "
                f"used={self.session_agent_invocations}, requested={count}, "
                f"limit={self.effective_max_invocations}."
            )
        self.session_agent_invocations += count
        persisted = load_budget_state(self.paths)
        persisted.competition_agent_invocations += count
        save_budget_state(self.paths, persisted)
        record_event(
            self.paths,
            "budget.agent_reserved",
            details={
                "role": role,
                "count": count,
                "session_used": self.session_agent_invocations,
                "session_limit": self.effective_max_invocations,
            },
        )

    def refund_agent_invocations(self, count: int, *, role: str) -> None:
        """Refund unused reserved invocations (e.g. when a turn never ran)."""
        if count <= 0:
            return
        refund = min(count, self.session_agent_invocations)
        self.session_agent_invocations -= refund
        persisted = load_budget_state(self.paths)
        persisted.competition_agent_invocations = max(
            0, persisted.competition_agent_invocations - refund
        )
        save_budget_state(self.paths, persisted)
        record_event(
            self.paths,
            "budget.agent_refunded",
            details={"role": role, "count": refund},
        )

    def check_gpu_allowed(self, gpu: str | None) -> None:
        """Enforce explicit GPU authorization (forbidden under test profile by default)."""
        normalized = (gpu or "CPU").upper()
        if normalized != "CPU" and not self.effective_allow_gpu:
            raise BudgetExceededError(
                f"GPU allocation ({normalized}) is forbidden by the active profile. "
                "Explicit permission (--allow-gpu) is required."
            )

    def check_cu_for_segment(
        self,
        *,
        gpu: str | None,
        balance_cu: float | None,
        planned_minutes: float,
        measured_rate_per_hr: float | None = None,
    ) -> float:
        """Verify CU balance, session cap, and competition cap before provisioning/running."""
        self.check_gpu_allowed(gpu)
        normalized = (gpu or "CPU").upper()
        if normalized == "CPU":
            return 0.0

        if balance_cu is None and not self.compute.allow_estimated_cu:
            raise BudgetExceededError(
                "Colab CU balance is unavailable and allow_estimated_cu=False; refusing GPU run."
            )
        rate = estimate_cu_rate(normalized, measured_rate=measured_rate_per_hr)
        estimated_cu = rate * (max(planned_minutes, 0.0) / 60.0)

        if balance_cu is not None and balance_cu < estimated_cu:
            raise BudgetExceededError(
                f"Insufficient Colab CU balance: balance={balance_cu:.2f}, "
                f"estimated_needed={estimated_cu:.2f}."
            )
        if self.session_cu_spent + estimated_cu > self.effective_max_session_cu:
            raise BudgetExceededError(
                f"Session CU budget exceeded: spent={self.session_cu_spent:.2f}, "
                f"estimated={estimated_cu:.2f}, limit={self.effective_max_session_cu:.2f}."
            )
        persisted = load_budget_state(self.paths)
        if persisted.competition_cu_spent + estimated_cu > self.effective_max_competition_cu:
            raise BudgetExceededError(
                f"Competition CU budget exceeded: spent={persisted.competition_cu_spent:.2f}, "
                f"estimated={estimated_cu:.2f}, limit={self.effective_max_competition_cu:.2f}."
            )
        return estimated_cu

    def record_cu_spent(
        self,
        *,
        gpu: str | None,
        elapsed_seconds: float,
        balance_before: float | None,
        balance_after: float | None,
    ) -> float:
        """Record actual CU delta when measurable, else a conservative time-based estimate."""
        if (
            balance_before is not None
            and balance_after is not None
            and balance_before >= balance_after
        ):
            delta = balance_before - balance_after
            source = "measured"
        else:
            rate = estimate_cu_rate(gpu)
            delta = rate * (max(elapsed_seconds, 0.0) / 3600.0)
            source = "estimated"

        self.session_cu_spent += delta
        persisted = load_budget_state(self.paths)
        persisted.competition_cu_spent += delta
        save_budget_state(self.paths, persisted)
        record_event(
            self.paths,
            "budget.cu_recorded",
            details={
                "delta_cu": round(delta, 4),
                "source": source,
                "session_cu_spent": round(self.session_cu_spent, 4),
                "competition_cu_spent": round(persisted.competition_cu_spent, 4),
            },
        )
        return delta

    def snapshot(self) -> dict[str, object]:
        persisted = load_budget_state(self.paths)
        return {
            "session_agent_invocations": self.session_agent_invocations,
            "max_agent_invocations": self.effective_max_invocations,
            "remaining_agent_invocations": self.remaining_agent_invocations,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "remaining_total_seconds": round(self.remaining_total_seconds, 2),
            "remaining_exploration_seconds": round(self.remaining_exploration_seconds, 2),
            "session_cu_spent": round(self.session_cu_spent, 4),
            "max_session_cu": self.effective_max_session_cu,
            "competition_cu_spent": round(persisted.competition_cu_spent, 4),
            "max_competition_cu": self.effective_max_competition_cu,
            "allow_gpu": self.effective_allow_gpu,
        }
