"""Competition directory layout, atomic persistence, locking, and state records."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kaggle_agent.config import normalize_slug

ExperimentStatus = Literal[
    "QUEUED",
    "RUNNING",
    "EVALUATED",
    "COMMITTED",
    "FAILED",
    "INTERRUPTED",
]

PipelinePhase = Literal[
    "INITIALIZED",
    "PREPARED",
    "PLANNED",
    "PROVISIONED",
    "EXPLORING",
    "REVIEWING",
    "FINALIZED",
    "PAUSED",
    "FINISHED",
    "FAILED",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write formatted JSON."""
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON object line to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            rows.append(json.loads(raw))
    return rows


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LockHeldError(RuntimeError):
    """Raised when another active process already holds the competition lock."""


class ProcessLock:
    """File-based process lock with stale-PID recovery."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner = self._read_owner()
                if owner is not None and _pid_is_alive(owner):
                    raise LockHeldError(
                        f"Competition lock is held by active PID {owner}: {self.lock_path}"
                    ) from None
                # Stale lock left by a crashed process: remove and retry once.
                self.lock_path.unlink(missing_ok=True)
                continue
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        {"pid": os.getpid(), "acquired_at": utc_now_iso()},
                        handle,
                        sort_keys=True,
                    )
                self._acquired = True
                return
        raise LockHeldError(f"Could not acquire lock after stale-lock cleanup: {self.lock_path}")

    def release(self) -> None:
        if self._acquired:
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False

    def _read_owner(self) -> int | None:
        try:
            payload = json.loads(self.lock_path.read_text(encoding="utf-8"))
            pid = payload.get("pid")
            return pid if isinstance(pid, int) and not isinstance(pid, bool) else None
        except (OSError, ValueError, AttributeError):
            return None

    def __enter__(self) -> ProcessLock:
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


@dataclass(frozen=True)
class CompetitionPaths:
    """Canonical per-competition directory tree separating AI workspace from trusted state."""

    root: Path

    @classmethod
    def for_slug(cls, competitions_dir: Path, slug_or_url: str) -> CompetitionPaths:
        slug = normalize_slug(slug_or_url)
        return cls(root=(competitions_dir / slug).resolve())

    @property
    def slug(self) -> str:
        return self.root.name

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def research_dir(self) -> Path:
        return self.workspace / "research"

    @property
    def src_dir(self) -> Path:
        return self.workspace / "src"

    @property
    def trusted(self) -> Path:
        return self.root / "trusted"

    @property
    def validation_file(self) -> Path:
        return self.trusted / "validation.json"

    @property
    def folds_file(self) -> Path:
        return self.trusted / "folds.parquet"

    @property
    def data_manifest_file(self) -> Path:
        return self.trusted / "data_manifest.json"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def tracking(self) -> Path:
        return self.root / "tracking"

    @property
    def mlflow_db(self) -> Path:
        return self.tracking / "mlflow.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.tracking / "artifacts"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def competition_file(self) -> Path:
        return self.state / "competition.json"

    @property
    def pipeline_file(self) -> Path:
        return self.state / "pipeline.json"

    @property
    def submissions_file(self) -> Path:
        return self.state / "submissions.jsonl"

    @property
    def events_file(self) -> Path:
        return self.state / "events.jsonl"

    @property
    def latest_plan_file(self) -> Path:
        return self.state / "latest_plan.json"

    @property
    def budget_file(self) -> Path:
        return self.state / "budget.json"

    @property
    def lb_history_file(self) -> Path:
        return self.state / "lb_history.jsonl"

    @property
    def active_pid_file(self) -> Path:
        return self.state / "active_process.json"

    @property
    def stop_request_file(self) -> Path:
        return self.state / "stop_request.json"

    @property
    def public_intel_file(self) -> Path:
        return self.research_dir / "PUBLIC_INTEL.md"

    @property
    def lock_file(self) -> Path:
        """Per-evaluation lock (separate from outer run_lock_file to avoid deadlocks)."""
        return self.state / "eval.lock"

    @property
    def run_lock_file(self) -> Path:
        """Outer run/resume single-instance lock."""
        return self.state / "run.lock"

    @property
    def submission_lock_file(self) -> Path:
        """Exclusive lock covering submission audit -> quota -> persist -> submit."""
        return self.state / "submission.lock"

    @property
    def budget_lock_file(self) -> Path:
        """Short-lived mutex protecting budget.json read-modify-write across processes."""
        return self.state / "budget.lock"

    @property
    def intel_manifest_file(self) -> Path:
        return self.research_dir / "intel_manifest.json"

    @property
    def sessions(self) -> Path:
        return self.root / "sessions"

    def ensure_dirs(self) -> None:
        for directory in (
            self.workspace,
            self.research_dir,
            self.src_dir,
            self.trusted,
            self.data,
            self.tracking,
            self.artifacts_dir,
            self.state,
            self.sessions,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class CompetitionMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    slug: str
    ref: str | None = None
    category: str | None = None
    reward: str | None = None
    deadline: str | None = None
    team_count: int | None = None
    user_has_entered: bool | None = None
    user_rank: int | None = None
    public_lb_score: str | None = None
    top_lb_score: str | None = None
    num_allowed_submissions_now: int | None = None
    medal_eligible: bool | None = None
    files: list[dict[str, Any]] = Field(default_factory=list)
    pages: list[str] = Field(default_factory=list)
    fetched_at: str = Field(default_factory=utc_now_iso)
    last_refreshed_at: str | None = None
    field_status: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PipelineState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str
    phase: PipelinePhase = "INITIALIZED"
    next_experiment_seq: int = Field(default=1, ge=1)
    active_session_id: str | None = None
    owned_colab_session: str | None = None
    best_experiment_id: str | None = None
    best_score: float | None = None
    best_submittable_experiment_id: str | None = None
    best_submittable_score: float | None = None
    best_metric: str | None = None
    best_direction: Literal["minimize", "maximize"] | None = None
    best_validation_version: int | None = None
    last_stop_reason: str | None = None
    last_checkpoint_at: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


def load_pipeline_state(paths: CompetitionPaths) -> PipelineState:
    return PipelineState.model_validate(read_json(paths.pipeline_file))


def save_pipeline_state(paths: CompetitionPaths, state: PipelineState) -> None:
    state.updated_at = utc_now_iso()
    atomic_write_json(paths.pipeline_file, state.model_dump(mode="json"))


def load_competition_metadata(paths: CompetitionPaths) -> CompetitionMetadata:
    return CompetitionMetadata.model_validate(read_json(paths.competition_file))


def save_competition_metadata(paths: CompetitionPaths, metadata: CompetitionMetadata) -> None:
    atomic_write_json(paths.competition_file, metadata.model_dump(mode="json"))


def record_event(
    paths: CompetitionPaths,
    event_type: str,
    *,
    experiment_id: str | None = None,
    status: ExperimentStatus | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "event_type": event_type,
    }
    if experiment_id is not None:
        event["experiment_id"] = experiment_id
    if status is not None:
        event["status"] = status
    if details:
        event["details"] = details
    append_jsonl(paths.events_file, event)
    return event


def allocate_experiment_id(paths: CompetitionPaths) -> str:
    """Allocate a monotonic, competition-unique experiment identifier (e.g., exp-00001)."""
    state = load_pipeline_state(paths)
    exp_id = f"exp-{state.next_experiment_seq:05d}"
    state.next_experiment_seq += 1
    save_pipeline_state(paths, state)
    return exp_id


def latest_experiment_statuses(paths: CompetitionPaths) -> dict[str, ExperimentStatus]:
    """Reconstruct the latest status per experiment from the append-only event log."""
    statuses: dict[str, ExperimentStatus] = {}
    for row in read_jsonl(paths.events_file):
        exp_id = row.get("experiment_id")
        status = row.get("status")
        if isinstance(exp_id, str) and isinstance(status, str):
            statuses[exp_id] = status  # type: ignore[assignment]
    return statuses


@contextmanager
def competition_lock(paths: CompetitionPaths) -> Iterator[ProcessLock]:
    lock = ProcessLock(paths.lock_file)
    with lock:
        yield lock


@contextmanager
def run_lock(paths: CompetitionPaths) -> Iterator[ProcessLock]:
    lock = ProcessLock(paths.run_lock_file)
    with lock:
        yield lock


@contextmanager
def submission_lock(paths: CompetitionPaths) -> Iterator[ProcessLock]:
    lock = ProcessLock(paths.submission_lock_file)
    with lock:
        yield lock


@contextmanager
def budget_lock(paths: CompetitionPaths) -> Iterator[None]:
    """Serialize short `budget.json` read-modify-write operations without failing on contention."""
    paths.budget_lock_file.parent.mkdir(parents=True, exist_ok=True)
    with paths.budget_lock_file.open("a+b") as handle:
        if os.name == "posix":
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        else:
            import msvcrt
            import time

            deadline = time.monotonic() + 10.0
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LockHeldError(
                            f"Timed out waiting for budget lock: {paths.budget_lock_file}"
                        ) from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def request_stop(
    paths: CompetitionPaths,
    *,
    reason: str = "user_requested",
) -> dict[str, Any]:
    """Persist a pipeline-wide stop request checked before every stage and turn."""
    payload = {"requested_at": utc_now_iso(), "reason": reason}
    atomic_write_json(paths.stop_request_file, payload)
    record_event(paths, "pipeline.stop_requested", details=payload)
    return payload


def read_stop_request(paths: CompetitionPaths) -> dict[str, Any] | None:
    if not paths.stop_request_file.is_file():
        return None
    try:
        data = read_json(paths.stop_request_file)
        return data if isinstance(data, dict) else {"reason": "stop_requested"}
    except (OSError, ValueError):
        return {"reason": "stop_requested"}


def is_stop_requested(paths: CompetitionPaths) -> bool:
    return paths.stop_request_file.is_file()


def clear_stop_request(paths: CompetitionPaths) -> None:
    """Clear any stale stop request when starting a brand new user-initiated run/resume."""
    paths.stop_request_file.unlink(missing_ok=True)


def get_process_start_time(pid: int) -> str | None:
    """Return an OS process start-time token to guard against PID reuse."""
    if pid <= 0:
        return None
    if os.name == "posix":
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 2 :].split()
                if len(fields) > 19:
                    # Field 22 (index 19 after comm) is starttime in clock ticks since boot.
                    return f"linux:{fields[19]}"
        except OSError:
            return None
    return None
