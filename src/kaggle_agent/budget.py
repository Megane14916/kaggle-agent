"""Budget tracking and enforcement for AI invocations, wall time, and Colab CU."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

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
    # Active session invocation counter shared with GateServer (/turn/open) as single source.
    active_session_id: str | None = None
    active_session_invocations: int = Field(default=0, ge=0)
    active_session_invocation_limit: int = Field(default=0, ge=0)
    # Persisted active Colab VM tracking so sudden PC shutdowns can recover CU estimates.
    owned_vm_session: str | None = None
    owned_vm_gpu: str | None = None
    owned_vm_started_at: float | None = None
    owned_vm_last_accounted_at: float | None = None
    owned_vm_rate_cu_per_hr: float | None = None
    owned_vm_base_rate_cu_per_hr: float = Field(default=0.0, ge=0.0)
    owned_vm_last_balance_cu: float | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


def load_budget_state(paths: CompetitionPaths) -> BudgetState:
    if not paths.budget_file.is_file():
        return BudgetState()
    return BudgetState.model_validate(read_json(paths.budget_file))


def save_budget_state(paths: CompetitionPaths, state: BudgetState) -> None:
    state.updated_at = utc_now_iso()
    atomic_write_json(paths.budget_file, state.model_dump(mode="json"))


def estimate_cu_rate(gpu: str | None, measured_rate: float | None = None) -> float:
    """Return measured CU/hr if positive, else a conservative estimate for the GPU type."""
    if measured_rate is not None and measured_rate > 0:
        return float(measured_rate)
    key = (gpu or "CPU").upper()
    if key in CONSERVATIVE_CU_PER_HR:
        return CONSERVATIVE_CU_PER_HR[key]
    raise BudgetExceededError(f"Unknown GPU type {gpu!r}; cannot estimate CU rate safely.")


def recover_orphan_vm_cu(paths: CompetitionPaths, *, now_epoch: float | None = None) -> float:
    """Account for unrecorded CU spent by an orphaned VM left after a crash."""
    persisted = load_budget_state(paths)
    if not persisted.owned_vm_session or persisted.owned_vm_last_accounted_at is None:
        return 0.0
    now_ts = time.time() if now_epoch is None else now_epoch
    elapsed = max(0.0, now_ts - persisted.owned_vm_last_accounted_at)
    rate = estimate_cu_rate(persisted.owned_vm_gpu, measured_rate=persisted.owned_vm_rate_cu_per_hr)
    delta = rate * (elapsed / 3600.0)
    persisted.competition_cu_spent += delta
    persisted.owned_vm_session = None
    persisted.owned_vm_gpu = None
    persisted.owned_vm_started_at = None
    persisted.owned_vm_last_accounted_at = None
    persisted.owned_vm_rate_cu_per_hr = None
    persisted.owned_vm_base_rate_cu_per_hr = 0.0
    persisted.owned_vm_last_balance_cu = None
    save_budget_state(paths, persisted)
    if delta > 0:
        record_event(
            paths,
            "budget.orphan_vm_cu_recovered",
            details={"delta_cu": round(delta, 4), "elapsed_seconds": round(elapsed, 1)},
        )
    return delta


def try_consume_persisted_invocation(
    paths: CompetitionPaths,
    *,
    role: str,
    count: int = 1,
) -> tuple[bool, dict[str, Any]]:
    """Atomically check and charge AI invocation(s) against the persisted session budget.

    Used directly by GateServer on `POST /turn/open` so `flame-chase` cannot open any
    agent turn beyond the active session budget.
    """
    persisted = load_budget_state(paths)
    limit = persisted.active_session_invocation_limit
    used = persisted.active_session_invocations
    if limit <= 0 or used + count > limit:
        details = {
            "role": role,
            "requested": count,
            "used": used,
            "limit": limit,
        }
        record_event(paths, "budget.agent_limit_reached", details=details)
        return False, details
    persisted.active_session_invocations = used + count
    persisted.competition_agent_invocations += count
    save_budget_state(paths, persisted)
    details = {
        "role": role,
        "count": count,
        "session_used": persisted.active_session_invocations,
        "session_limit": limit,
    }
    record_event(paths, "budget.agent_charged", details=details)
    return True, details


@dataclass
class SessionBudgetTracker:
    """Single monotonic deadline + persisted AI/CU budget tracker for a whole run."""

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
    postprocess_overrun_seconds: float = 0.0
    start_monotonic: float = 0.0
    session_id: str = field(default_factory=lambda: f"sess-{int(time.time())}")
    _vm_active: bool = field(default=False, init=False, repr=False)
    _vm_gpu: str | None = field(default=None, init=False, repr=False)
    _vm_rate: float = field(default=0.0, init=False, repr=False)
    _vm_base_rate: float = field(default=0.0, init=False, repr=False)
    _vm_last_balance: float | None = field(default=None, init=False, repr=False)
    _vm_last_monotonic: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.start_monotonic <= 0.0:
            self.start_monotonic = time.monotonic()
        profile_wall = self.profile.max_duration_minutes * 60.0
        self.total_wall_seconds = min(self.total_wall_seconds, profile_wall)
        self.deadline_monotonic = self.start_monotonic + self.total_wall_seconds
        self.finalize_reserve_seconds = min(
            max(0.0, self.finalize_reserve_seconds),
            self.total_wall_seconds,
        )
        self.exploration_deadline_monotonic = (
            self.deadline_monotonic - self.finalize_reserve_seconds
        )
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
        # Initialize persisted active session limits so GateServer shares the exact same budget.
        persisted = load_budget_state(self.paths)
        persisted.total_sessions += 1
        persisted.active_session_id = self.session_id
        persisted.active_session_invocations = self.session_agent_invocations
        persisted.active_session_invocation_limit = self.effective_max_invocations
        save_budget_state(self.paths, persisted)

    def sync_invocations_from_persisted(self) -> int:
        """Pull invocations charged externally by GateServer into in-memory tracker."""
        persisted = load_budget_state(self.paths)
        if persisted.active_session_id == self.session_id:
            self.session_agent_invocations = max(
                self.session_agent_invocations,
                persisted.active_session_invocations,
            )
        return self.session_agent_invocations

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    @property
    def remaining_total_seconds(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())

    @property
    def remaining_exploration_seconds(self) -> float:
        return max(0.0, self.exploration_deadline_monotonic - time.monotonic())

    @property
    def remaining_agent_invocations(self) -> int:
        self.sync_invocations_from_persisted()
        return max(0, self.effective_max_invocations - self.session_agent_invocations)

    def require_time(self, min_seconds: float, *, stage: str, exploration: bool = True) -> float:
        """Ensure at least `min_seconds` remain before starting `stage`."""
        rem = self.remaining_exploration_seconds if exploration else self.remaining_total_seconds
        if rem < min_seconds:
            raise BudgetExceededError(
                f"Insufficient remaining time for {stage!r}: "
                f"remaining={rem:.1f}s < required={min_seconds:.1f}s."
            )
        return rem

    def phase_timeout(
        self,
        max_seconds: float,
        *,
        stage: str,
        exploration: bool = True,
        min_seconds: float = 1.0,
    ) -> float:
        """Return bounded timeout clamped strictly to the unified monotonic deadline."""
        rem = self.require_time(min_seconds, stage=stage, exploration=exploration)
        return min(max_seconds, rem)

    def record_postprocess_overrun(self) -> float:
        """Record any extra wall-clock time consumed by safe shutdown/GPU release."""
        over = max(0.0, time.monotonic() - self.deadline_monotonic)
        if over > 0:
            self.postprocess_overrun_seconds = round(over, 2)
            record_event(
                self.paths,
                "budget.postprocess_overrun",
                details={
                    "overrun_seconds": self.postprocess_overrun_seconds,
                    "total_wall_seconds": self.total_wall_seconds,
                },
            )
        return self.postprocess_overrun_seconds

    def reserve_agent_invocations(self, count: int, *, role: str) -> None:
        """Atomically charge `count` AI invocations before launching an agent."""
        if count < 1:
            raise ValueError("Invocation count must be >= 1.")
        self.sync_invocations_from_persisted()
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
        persisted.active_session_id = self.session_id
        persisted.active_session_invocations = self.session_agent_invocations
        persisted.active_session_invocation_limit = self.effective_max_invocations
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
        """Refund invocations ONLY when the caller guarantees the agent never launched."""
        if count <= 0:
            return
        self.sync_invocations_from_persisted()
        refund = min(count, self.session_agent_invocations)
        self.session_agent_invocations -= refund
        persisted = load_budget_state(self.paths)
        persisted.active_session_invocations = self.session_agent_invocations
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

    def mark_vm_started(
        self,
        *,
        session_name: str,
        gpu: str | None,
        balance_before: float | None,
        base_rate_before: float | None,
        rate_after: float | None,
    ) -> float:
        """Record VM start and isolate ONLY this VM's burn rate vs pre-existing VMs."""
        base_rate = float(base_rate_before) if (base_rate_before and base_rate_before > 0) else 0.0
        if rate_after is not None and rate_after > base_rate:
            vm_rate = float(rate_after - base_rate)
            source = "measured_delta"
        else:
            vm_rate = estimate_cu_rate(gpu)
            source = "estimated"
        now_ts = time.time()
        self._vm_active = True
        self._vm_gpu = gpu
        self._vm_rate = vm_rate
        self._vm_base_rate = base_rate
        self._vm_last_balance = balance_before
        self._vm_last_monotonic = time.monotonic()

        persisted = load_budget_state(self.paths)
        persisted.owned_vm_session = session_name
        persisted.owned_vm_gpu = gpu or "CPU"
        persisted.owned_vm_started_at = now_ts
        persisted.owned_vm_last_accounted_at = now_ts
        persisted.owned_vm_rate_cu_per_hr = vm_rate
        persisted.owned_vm_base_rate_cu_per_hr = base_rate
        persisted.owned_vm_last_balance_cu = balance_before
        save_budget_state(self.paths, persisted)
        record_event(
            self.paths,
            "budget.vm_started",
            details={
                "session_name": session_name,
                "gpu": gpu or "CPU",
                "vm_rate_cu_per_hr": round(vm_rate, 4),
                "base_rate_cu_per_hr": round(base_rate, 4),
                "rate_source": source,
            },
        )
        return vm_rate

    def checkpoint_vm_cu(
        self,
        *,
        current_balance: float | None = None,
        current_total_rate: float | None = None,
        raise_if_exceeded: bool = True,
    ) -> float:
        """Persist incremental CU spent since the last checkpoint and enforce caps mid-run."""
        if not self._vm_active:
            return 0.0
        now_mono = time.monotonic()
        elapsed = max(0.0, now_mono - self._vm_last_monotonic)
        self._vm_last_monotonic = now_mono

        # Prefer conservative rate isolation when other user runtimes might share the account.
        if current_total_rate is not None and current_total_rate > self._vm_base_rate:
            self._vm_rate = float(current_total_rate - self._vm_base_rate)

        estimated_delta = self._vm_rate * (elapsed / 3600.0)
        if (
            self._vm_base_rate == 0.0
            and self._vm_last_balance is not None
            and current_balance is not None
            and self._vm_last_balance >= current_balance
        ):
            measured_delta = self._vm_last_balance - current_balance
            delta = measured_delta if measured_delta > 0 else estimated_delta
            source = "measured" if measured_delta > 0 else "estimated"
        else:
            delta = estimated_delta
            source = "estimated_rate_isolated" if self._vm_base_rate > 0 else "estimated"

        if current_balance is not None:
            self._vm_last_balance = current_balance

        self.session_cu_spent += delta
        persisted = load_budget_state(self.paths)
        persisted.competition_cu_spent += delta
        persisted.owned_vm_last_accounted_at = time.time()
        persisted.owned_vm_rate_cu_per_hr = self._vm_rate
        if current_balance is not None:
            persisted.owned_vm_last_balance_cu = current_balance
        save_budget_state(self.paths, persisted)
        record_event(
            self.paths,
            "budget.cu_checkpoint",
            details={
                "delta_cu": round(delta, 4),
                "source": source,
                "session_cu_spent": round(self.session_cu_spent, 4),
                "competition_cu_spent": round(persisted.competition_cu_spent, 4),
            },
        )
        if raise_if_exceeded and (self._vm_gpu or "CPU").upper() != "CPU":
            if current_balance is not None and current_balance <= 0.05:
                raise BudgetExceededError(
                    f"Colab CU balance exhausted ({current_balance:.2f} CU remaining)."
                )
            if self.session_cu_spent >= self.effective_max_session_cu:
                raise BudgetExceededError(
                    f"Session CU budget reached: spent={self.session_cu_spent:.2f} "
                    f">= limit={self.effective_max_session_cu:.2f}."
                )
            if persisted.competition_cu_spent >= self.effective_max_competition_cu:
                raise BudgetExceededError(
                    f"Competition CU budget reached: spent={persisted.competition_cu_spent:.2f} "
                    f">= limit={self.effective_max_competition_cu:.2f}."
                )
        return delta

    def mark_vm_stopped(
        self,
        *,
        balance_after: float | None = None,
    ) -> float:
        """Finalize CU accounting for the active VM and clear persisted VM ownership."""
        delta = self.checkpoint_vm_cu(current_balance=balance_after, raise_if_exceeded=False)
        self._vm_active = False
        persisted = load_budget_state(self.paths)
        persisted.owned_vm_session = None
        persisted.owned_vm_gpu = None
        persisted.owned_vm_started_at = None
        persisted.owned_vm_last_accounted_at = None
        persisted.owned_vm_rate_cu_per_hr = None
        persisted.owned_vm_base_rate_cu_per_hr = 0.0
        persisted.owned_vm_last_balance_cu = None
        save_budget_state(self.paths, persisted)
        return delta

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

    def snapshot(self) -> dict[str, Any]:
        self.sync_invocations_from_persisted()
        persisted = load_budget_state(self.paths)
        return {
            "session_id": self.session_id,
            "session_agent_invocations": self.session_agent_invocations,
            "max_agent_invocations": self.effective_max_invocations,
            "remaining_agent_invocations": self.remaining_agent_invocations,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "remaining_total_seconds": round(self.remaining_total_seconds, 2),
            "remaining_exploration_seconds": round(self.remaining_exploration_seconds, 2),
            "postprocess_overrun_seconds": self.postprocess_overrun_seconds,
            "session_cu_spent": round(self.session_cu_spent, 4),
            "max_session_cu": self.effective_max_session_cu,
            "competition_cu_spent": round(persisted.competition_cu_spent, 4),
            "max_competition_cu": self.effective_max_competition_cu,
            "allow_gpu": self.effective_allow_gpu,
        }
