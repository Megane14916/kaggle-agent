"""Budget tracking and enforcement for AI invocations, wall time, and Colab CU."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from kaggle_agent.config import AgentProfileConfig, ComputeConfig, ExecutionConfig
from kaggle_agent.state import (
    CompetitionPaths,
    atomic_write_json,
    budget_lock,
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
    active_session_cu_spent: float = Field(default=0.0, ge=0.0)
    # Persisted active Colab VM tracking so sudden PC shutdowns / stop failures keep ownership.
    owned_vm_session: str | None = None
    owned_vm_gpu: str | None = None
    owned_vm_started_at: float | None = None
    owned_vm_last_accounted_at: float | None = None
    owned_vm_last_usage_poll_at: float | None = None
    owned_vm_rate_cu_per_hr: float | None = None
    owned_vm_base_rate_cu_per_hr: float = Field(default=0.0, ge=0.0)
    owned_vm_last_balance_cu: float | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


def compute_time_budget(
    *,
    requested_seconds: float | None,
    profile: AgentProfileConfig,
    execution: ExecutionConfig,
) -> tuple[float, float, float]:
    """Compute `(total_wall_seconds, finalize_reserve_seconds, exploration_seconds)`.

    Order (single source of truth):
    1. Take user-requested duration or `execution.default_duration_minutes`.
    2. Clamp strictly to `profile.max_duration_minutes`.
    3. Compute `finalize_reserve_seconds` against the *clamped* total wall clock,
       shrinking cleanly to 20% when the configured reserve would leave no exploration time.
    4. Validate that positive exploration time remains before launching anything.
    """
    raw_total = (
        float(requested_seconds)
        if requested_seconds is not None
        else float(execution.default_duration_minutes) * 60.0
    )
    if raw_total <= 0.0:
        raise BudgetExceededError(f"Requested duration must be positive (got {raw_total}s).")
    profile_cap = float(profile.max_duration_minutes) * 60.0
    total_wall = min(raw_total, profile_cap)

    raw_reserve = max(0.0, float(execution.finalize_reserve_minutes) * 60.0)
    if raw_reserve >= total_wall:
        finalize_reserve = total_wall * 0.2
    else:
        finalize_reserve = raw_reserve
    exploration = total_wall - finalize_reserve
    if exploration <= 0.0:
        raise BudgetExceededError(
            f"No exploration time available: total={total_wall:.1f}s, "
            f"finalize_reserve={finalize_reserve:.1f}s."
        )
    return total_wall, finalize_reserve, exploration


def load_budget_state(paths: CompetitionPaths) -> BudgetState:
    if not paths.budget_file.is_file():
        return BudgetState()
    return BudgetState.model_validate(read_json(paths.budget_file))


def save_budget_state(paths: CompetitionPaths, state: BudgetState) -> None:
    state.updated_at = utc_now_iso()
    atomic_write_json(paths.budget_file, state.model_dump(mode="json"))


def update_budget_state[T](
    paths: CompetitionPaths,
    mutator: Callable[[BudgetState], T],
) -> tuple[BudgetState, T]:
    """Perform a locked read-modify-write on `state/budget.json` without losing sibling fields."""
    with budget_lock(paths):
        state = load_budget_state(paths)
        result = mutator(state)
        save_budget_state(paths, state)
        return state, result


def estimate_cu_rate(gpu: str | None, measured_rate: float | None = None) -> float:
    """Return measured CU/hr if positive, else a conservative estimate for the GPU type."""
    if measured_rate is not None and measured_rate > 0:
        return float(measured_rate)
    key = (gpu or "CPU").upper()
    if key in CONSERVATIVE_CU_PER_HR:
        return CONSERVATIVE_CU_PER_HR[key]
    raise BudgetExceededError(f"Unknown GPU type {gpu!r}; cannot estimate CU rate safely.")


def recover_orphan_vm_cu(
    paths: CompetitionPaths,
    *,
    clear_ownership: bool = True,
    now_epoch: float | None = None,
) -> float:
    """Account for unrecorded CU spent by an orphaned VM without double counting retries.

    Only clears `owned_vm_*` when `clear_ownership=True` (i.e. confirmed stopped or gone).
    Always advances `owned_vm_last_accounted_at` so repeated calls never double-charge.
    """
    now_ts = time.time() if now_epoch is None else now_epoch

    def _mutate(persisted: BudgetState) -> tuple[float, float]:
        if not persisted.owned_vm_session or persisted.owned_vm_last_accounted_at is None:
            return 0.0, 0.0
        elapsed = max(0.0, now_ts - persisted.owned_vm_last_accounted_at)
        rate = estimate_cu_rate(
            persisted.owned_vm_gpu, measured_rate=persisted.owned_vm_rate_cu_per_hr
        )
        delta = rate * (elapsed / 3600.0)
        persisted.competition_cu_spent += delta
        persisted.owned_vm_last_accounted_at = now_ts
        if clear_ownership:
            persisted.owned_vm_session = None
            persisted.owned_vm_gpu = None
            persisted.owned_vm_started_at = None
            persisted.owned_vm_last_accounted_at = None
            persisted.owned_vm_last_usage_poll_at = None
            persisted.owned_vm_rate_cu_per_hr = None
            persisted.owned_vm_base_rate_cu_per_hr = 0.0
            persisted.owned_vm_last_balance_cu = None
        return delta, elapsed

    _, (delta, elapsed) = update_budget_state(paths, _mutate)
    if delta > 0:
        record_event(
            paths,
            "budget.orphan_vm_cu_recovered",
            details={
                "delta_cu": round(delta, 4),
                "elapsed_seconds": round(elapsed, 1),
                "cleared_ownership": clear_ownership,
            },
        )
    return delta


def try_consume_persisted_invocation(
    paths: CompetitionPaths,
    *,
    role: str,
    count: int = 1,
    expected_session_id: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Atomically check and charge AI invocation(s) against the persisted session budget.

    Rejects stale callers whose `expected_session_id` does not match `active_session_id`.
    """

    def _mutate(persisted: BudgetState) -> tuple[bool, dict[str, Any]]:
        if (
            expected_session_id is not None
            and persisted.active_session_id != expected_session_id
        ):
            return False, {
                "role": role,
                "error": "stale_session_id",
                "expected_session_id": expected_session_id,
                "active_session_id": persisted.active_session_id,
            }
        limit = persisted.active_session_invocation_limit
        used = persisted.active_session_invocations
        if limit <= 0 or used + count > limit:
            return False, {
                "role": role,
                "requested": count,
                "used": used,
                "limit": limit,
            }
        persisted.active_session_invocations = used + count
        persisted.competition_agent_invocations += count
        return True, {
            "role": role,
            "count": count,
            "session_used": persisted.active_session_invocations,
            "session_limit": limit,
        }

    _, (ok, details) = update_budget_state(paths, _mutate)
    event_name = "budget.agent_charged" if ok else "budget.agent_limit_reached"
    record_event(paths, event_name, details=details)
    return ok, details


def check_persisted_cu_budget(
    paths: CompetitionPaths,
    *,
    expected_session_id: str | None = None,
    max_session_cu: float,
    max_competition_cu: float,
    current_balance: float | None = None,
    current_total_rate: float | None = None,
    polled_live: bool = False,
    min_remaining_cu: float = 0.05,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Checkpoint and verify persisted CU budgets before starting a new experiment/fold."""
    now_ts = time.time() if now_epoch is None else now_epoch

    def _mutate(persisted: BudgetState) -> dict[str, Any]:
        if (
            expected_session_id is not None
            and persisted.active_session_id != expected_session_id
        ):
            return {
                "ok": False,
                "reason": "stale_session_id",
                "active_session_id": persisted.active_session_id,
            }
        if not persisted.owned_vm_session:
            return {
                "ok": True,
                "delta_cu": 0.0,
                "session_cu_spent": persisted.active_session_cu_spent,
                "competition_cu_spent": persisted.competition_cu_spent,
            }
        gpu = (persisted.owned_vm_gpu or "CPU").upper()
        base_rate = persisted.owned_vm_base_rate_cu_per_hr
        rate = estimate_cu_rate(gpu, measured_rate=persisted.owned_vm_rate_cu_per_hr)
        if current_total_rate is not None and current_total_rate > base_rate:
            rate = float(current_total_rate - base_rate)
            persisted.owned_vm_rate_cu_per_hr = rate

        last_ts = persisted.owned_vm_last_accounted_at or now_ts
        elapsed = max(0.0, now_ts - last_ts)
        est_delta = rate * (elapsed / 3600.0)
        if (
            base_rate == 0.0
            and persisted.owned_vm_last_balance_cu is not None
            and current_balance is not None
            and persisted.owned_vm_last_balance_cu >= current_balance
        ):
            meas = persisted.owned_vm_last_balance_cu - current_balance
            delta = meas if meas > 0 else est_delta
        else:
            delta = est_delta

        persisted.owned_vm_last_accounted_at = now_ts
        if polled_live:
            persisted.owned_vm_last_usage_poll_at = now_ts
        if current_balance is not None:
            persisted.owned_vm_last_balance_cu = current_balance
        persisted.active_session_cu_spent += delta
        persisted.competition_cu_spent += delta

        if gpu != "CPU":
            if current_balance is not None and current_balance <= min_remaining_cu:
                return {
                    "ok": False,
                    "reason": f"Colab CU balance exhausted ({current_balance:.2f} CU remaining).",
                    "delta_cu": delta,
                }
            if persisted.active_session_cu_spent >= max_session_cu:
                return {
                    "ok": False,
                    "reason": (
                        f"Session CU budget reached: spent={persisted.active_session_cu_spent:.2f} "
                        f">= limit={max_session_cu:.2f}."
                    ),
                    "delta_cu": delta,
                }
            if persisted.competition_cu_spent >= max_competition_cu:
                return {
                    "ok": False,
                    "reason": (
                        f"Competition CU budget reached: "
                        f"spent={persisted.competition_cu_spent:.2f} "
                        f">= limit={max_competition_cu:.2f}."
                    ),
                    "delta_cu": delta,
                }
        return {
            "ok": True,
            "delta_cu": delta,
            "session_cu_spent": persisted.active_session_cu_spent,
            "competition_cu_spent": persisted.competition_cu_spent,
            "balance_cu": persisted.owned_vm_last_balance_cu,
        }

    _, res = update_budget_state(paths, _mutate)
    return res


@dataclass
class SessionBudgetTracker:
    """Single monotonic deadline + locked persisted AI/CU budget tracker for a whole run."""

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
    session_id: str = field(default_factory=lambda: f"sess-{uuid.uuid4().hex[:10]}")
    activate_session: bool = True
    _vm_active: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.start_monotonic <= 0.0:
            self.start_monotonic = time.monotonic()
        # Apply profile wall-clock cap FIRST, then adjust finalize_reserve against clamped total!
        profile_wall = float(self.profile.max_duration_minutes) * 60.0
        self.total_wall_seconds = min(float(self.total_wall_seconds), profile_wall)
        if self.total_wall_seconds <= 0.0:
            raise BudgetExceededError("Total wall-clock budget must be positive.")
        raw_reserve = max(0.0, float(self.finalize_reserve_seconds))
        self.finalize_reserve_seconds = (
            self.total_wall_seconds * 0.2 if raw_reserve >= self.total_wall_seconds else raw_reserve
        )
        self.deadline_monotonic = self.start_monotonic + self.total_wall_seconds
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
        if self.activate_session:
            self.bind_session()

    def bind_session(self) -> None:
        """Register this tracker as the active session in `budget.json` (call under run_lock)."""

        def _mutate(persisted: BudgetState) -> None:
            persisted.total_sessions += 1
            persisted.active_session_id = self.session_id
            persisted.active_session_invocations = self.session_agent_invocations
            persisted.active_session_invocation_limit = self.effective_max_invocations
            persisted.active_session_cu_spent = self.session_cu_spent

        update_budget_state(self.paths, _mutate)

    def sync_from_persisted(self) -> None:
        """Pull invocations and CU charged externally by GateServer into in-memory tracker."""
        with budget_lock(self.paths):
            persisted = load_budget_state(self.paths)
        if persisted.active_session_id == self.session_id:
            self.session_agent_invocations = max(
                self.session_agent_invocations,
                persisted.active_session_invocations,
            )
            self.session_cu_spent = max(
                self.session_cu_spent,
                persisted.active_session_cu_spent,
            )

    def sync_invocations_from_persisted(self) -> int:
        self.sync_from_persisted()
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
        self.sync_from_persisted()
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

        def _mutate(persisted: BudgetState) -> tuple[bool, int, int]:
            if persisted.active_session_id == self.session_id:
                used = max(self.session_agent_invocations, persisted.active_session_invocations)
            else:
                used = self.session_agent_invocations
            if used + count > self.effective_max_invocations:
                return False, used, self.effective_max_invocations
            new_used = used + count
            persisted.active_session_id = self.session_id
            persisted.active_session_invocations = new_used
            persisted.active_session_invocation_limit = self.effective_max_invocations
            persisted.competition_agent_invocations += count
            return True, new_used, self.effective_max_invocations

        _, (ok, val, limit) = update_budget_state(self.paths, _mutate)
        if not ok:
            record_event(
                self.paths,
                "budget.agent_limit_reached",
                details={"role": role, "requested": count, "used": val, "limit": limit},
            )
            raise BudgetExceededError(
                f"Agent invocation budget exceeded for {role!r}: "
                f"used={val}, requested={count}, limit={limit}."
            )
        self.session_agent_invocations = val
        record_event(
            self.paths,
            "budget.agent_reserved",
            details={
                "role": role,
                "count": count,
                "session_used": val,
                "session_limit": limit,
            },
        )

    def refund_agent_invocations(self, count: int, *, role: str) -> None:
        """Refund invocations ONLY when the caller guarantees the agent never launched."""
        if count <= 0:
            return

        def _mutate(persisted: BudgetState) -> int:
            used = (
                max(self.session_agent_invocations, persisted.active_session_invocations)
                if persisted.active_session_id == self.session_id
                else self.session_agent_invocations
            )
            refund = min(count, used)
            persisted.active_session_invocations = used - refund
            persisted.competition_agent_invocations = max(
                0, persisted.competition_agent_invocations - refund
            )
            return used - refund

        _, new_used = update_budget_state(self.paths, _mutate)
        self.session_agent_invocations = new_used
        record_event(self.paths, "budget.agent_refunded", details={"role": role, "count": count})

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
        self.sync_from_persisted()
        if self.session_cu_spent + estimated_cu > self.effective_max_session_cu:
            raise BudgetExceededError(
                f"Session CU budget exceeded: spent={self.session_cu_spent:.2f}, "
                f"estimated={estimated_cu:.2f}, limit={self.effective_max_session_cu:.2f}."
            )
        with budget_lock(self.paths):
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

        def _mutate(persisted: BudgetState) -> None:
            persisted.owned_vm_session = session_name
            persisted.owned_vm_gpu = gpu or "CPU"
            persisted.owned_vm_started_at = now_ts
            persisted.owned_vm_last_accounted_at = now_ts
            persisted.owned_vm_last_usage_poll_at = now_ts
            persisted.owned_vm_rate_cu_per_hr = vm_rate
            persisted.owned_vm_base_rate_cu_per_hr = base_rate
            persisted.owned_vm_last_balance_cu = balance_before

        update_budget_state(self.paths, _mutate)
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
        polled_live: bool = False,
        raise_if_exceeded: bool = True,
    ) -> float:
        """Persist incremental CU spent since last checkpoint and enforce caps mid-run."""
        res = check_persisted_cu_budget(
            self.paths,
            expected_session_id=self.session_id,
            max_session_cu=self.effective_max_session_cu,
            max_competition_cu=self.effective_max_competition_cu,
            current_balance=current_balance,
            current_total_rate=current_total_rate,
            polled_live=polled_live,
        )
        self.sync_from_persisted()
        delta = float(res.get("delta_cu", 0.0))
        if delta > 0:
            record_event(
                self.paths,
                "budget.cu_checkpoint",
                details={
                    "delta_cu": round(delta, 4),
                    "session_cu_spent": round(self.session_cu_spent, 4),
                    "competition_cu_spent": round(float(res.get("competition_cu_spent", 0.0)), 4),
                },
            )
        if raise_if_exceeded and not res.get("ok", True):
            raise BudgetExceededError(str(res.get("reason", "CU budget exceeded.")))
        return delta

    def mark_vm_stopped(
        self,
        *,
        balance_after: float | None = None,
        confirmed_stopped: bool = True,
    ) -> float:
        """Finalize CU accounting; clear VM ownership ONLY when stop is confirmed."""
        delta = self.checkpoint_vm_cu(
            current_balance=balance_after,
            polled_live=balance_after is not None,
            raise_if_exceeded=False,
        )
        if not confirmed_stopped:
            record_event(
                self.paths,
                "budget.vm_ownership_retained",
                details={"reason": "stop_unconfirmed"},
            )
            return delta
        self._vm_active = False

        def _clear(persisted: BudgetState) -> None:
            persisted.owned_vm_session = None
            persisted.owned_vm_gpu = None
            persisted.owned_vm_started_at = None
            persisted.owned_vm_last_accounted_at = None
            persisted.owned_vm_last_usage_poll_at = None
            persisted.owned_vm_rate_cu_per_hr = None
            persisted.owned_vm_base_rate_cu_per_hr = 0.0
            persisted.owned_vm_last_balance_cu = None

        update_budget_state(self.paths, _clear)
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

        def _mutate(persisted: BudgetState) -> float:
            persisted.active_session_cu_spent += delta
            persisted.competition_cu_spent += delta
            return persisted.competition_cu_spent

        _, comp_total = update_budget_state(self.paths, _mutate)
        self.session_cu_spent += delta
        record_event(
            self.paths,
            "budget.cu_recorded",
            details={
                "delta_cu": round(delta, 4),
                "source": source,
                "session_cu_spent": round(self.session_cu_spent, 4),
                "competition_cu_spent": round(comp_total, 4),
            },
        )
        return delta

    def snapshot(self) -> dict[str, Any]:
        self.sync_from_persisted()
        with budget_lock(self.paths):
            persisted = load_budget_state(self.paths)
        return {
            "session_id": self.session_id,
            "session_agent_invocations": self.session_agent_invocations,
            "max_agent_invocations": self.effective_max_invocations,
            "remaining_agent_invocations": self.remaining_agent_invocations,
            "total_wall_seconds": round(self.total_wall_seconds, 2),
            "finalize_reserve_seconds": round(self.finalize_reserve_seconds, 2),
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
