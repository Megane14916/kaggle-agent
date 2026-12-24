"""Configuration models and Kaggle slug normalization."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_COMP_URL_PATH_RE = re.compile(r"^/competitions/([^/?#]+)")


def normalize_slug(value: str) -> str:
    """Normalize a bare Kaggle competition slug or competition URL.

    Raises:
        ValueError: If the value cannot be parsed into a safe competition slug.
    """
    raw = value.strip()
    if not raw:
        raise ValueError("Competition slug or URL must not be empty.")

    candidate = raw
    if "://" in raw or raw.startswith("kaggle.com/") or raw.startswith("www.kaggle.com/"):
        url = raw if "://" in raw else f"https://{raw}"
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host not in {"kaggle.com", "www.kaggle.com"}:
            raise ValueError(f"Unsupported Kaggle host: {host!r}")
        match = _COMP_URL_PATH_RE.match(parsed.path)
        if not match:
            raise ValueError(f"URL does not contain a competition slug: {raw!r}")
        candidate = match.group(1)

    candidate = candidate.strip("/").lower()
    if ".." in candidate or "/" in candidate or "\\" in candidate:
        raise ValueError(f"Unsafe competition slug: {raw!r}")
    if not _SLUG_RE.match(candidate):
        raise ValueError(
            f"Invalid competition slug {candidate!r}: "
            "expected lowercase alphanumeric words joined by '-'."
        )
    return candidate


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    competitions_dir: Path = Path("competitions")


class AgentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategist: str = "agy"
    first: str = "agy"
    second: str = "agy"


class TestProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agy_model: str = "gemini-4-hydrogen-low"
    agy_secondary_model: str = "gemini-helium-low"
    codex_model: str = "gpt-5.4-mini"
    codex_reasoning_effort: str = "low"
    allow_model_fallback: bool = False
    max_agent_invocations: int = Field(default=6, ge=1)
    max_duration_minutes: int = Field(default=10, ge=1)


class ProfilesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    test: TestProfileConfig = Field(default_factory=TestProfileConfig)


class HmaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["fixed_k"] = "fixed_k"
    experiments_per_turn: int = Field(default=5, ge=1)
    segment_minutes: int = Field(default=60, ge=1)
    flame_chase_path: Path | None = None
    hmz_executable: str = "uvx"


class ComputeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["local", "colab"] = "colab"
    gpu: str | None = "L4"
    colab_executable: str = "colab"
    colab_auth: Literal["adc", "oauth2"] = "adc"
    stop_on_exit: bool = True
    max_session_cu: float = Field(default=15.0, gt=0)
    max_competition_cu: float = Field(default=100.0, gt=0)


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default_duration_minutes: int = Field(default=60, ge=1)
    finalize_reserve_minutes: int = Field(default=10, ge=0)
    max_experiment_minutes: int = Field(default=20, ge=1)


class ResearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_public_notebooks: int = Field(default=10, ge=0)
    max_discussions: int = Field(default=20, ge=0)
    stagnation_experiments: int = Field(default=10, ge=1)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = 42
    default_n_splits: int = Field(default=5, ge=2)


class SubmissionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    auto_submit: bool = False
    max_submissions_per_session: int = Field(default=1, ge=1)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paths: PathsConfig = Field(default_factory=PathsConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    profiles: ProfilesConfig = Field(default_factory=ProfilesConfig)
    hma: HmaConfig = Field(default_factory=HmaConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    submission: SubmissionConfig = Field(default_factory=SubmissionConfig)

    def resolve_competitions_dir(self, base_dir: Path | None = None) -> Path:
        root = base_dir if base_dir is not None else Path.cwd()
        path = self.paths.competitions_dir
        return path if path.is_absolute() else (root / path).resolve()


def load_config(path: Path | None = None) -> AppConfig:
    """Load configuration from a TOML file, or return defaults if omitted."""
    if path is None:
        default_path = Path("config.toml")
        if default_path.is_file():
            path = default_path
        else:
            return AppConfig()
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")
    data = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
    cfg = AppConfig.model_validate(data)
    if not cfg.paths.competitions_dir.is_absolute():
        cfg.paths.competitions_dir = (resolved_path.parent / cfg.paths.competitions_dir).resolve()
    return cfg
