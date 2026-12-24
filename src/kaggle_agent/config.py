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


class AgentProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agy_model: str = Field(min_length=1)
    agy_secondary_model: str = Field(min_length=1)
    codex_model: str = "gpt-5.4-mini"
    codex_reasoning_effort: Literal["low", "medium", "high"] = "low"
    allow_model_fallback: bool = False
    allow_gpu: bool = False
    allow_unisolated_eval: bool = False
    allow_weak_colab_isolation: bool = False
    max_agent_invocations: int = Field(default=6, ge=1)
    max_duration_minutes: int = Field(default=10, ge=1)

    @property
    def allowed_agy_models(self) -> set[str]:
        return {self.agy_model, self.agy_secondary_model}


# Backwards-compatible alias kept for existing imports (note: starts with Test so pytest
# ignores it only because Pydantic BaseModel defines __init__).
TestProfileConfig = AgentProfileConfig


class ProfilesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    test: AgentProfileConfig = Field(
        default_factory=lambda: AgentProfileConfig(
            agy_model="gemini-4-hydrogen-low",
            agy_secondary_model="gemini-helium-low",
            codex_model="gpt-5.4-mini",
            codex_reasoning_effort="low",
            allow_model_fallback=False,
            allow_gpu=False,
            allow_unisolated_eval=True,
            allow_weak_colab_isolation=True,
            max_agent_invocations=6,
            max_duration_minutes=10,
        )
    )
    prod: AgentProfileConfig = Field(
        default_factory=lambda: AgentProfileConfig(
            agy_model="gemini-4-hydrogen-medium",
            agy_secondary_model="gemini-helium-medium",
            codex_model="gpt-5.4-mini",
            codex_reasoning_effort="medium",
            allow_model_fallback=False,
            allow_gpu=True,
            allow_unisolated_eval=False,
            allow_weak_colab_isolation=False,
            max_agent_invocations=100,
            max_duration_minutes=360,
        )
    )


class HmaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["fixed_k"] = "fixed_k"
    experiments_per_turn: int = Field(default=5, ge=1)
    segment_minutes: int = Field(default=60, ge=1)
    flame_chase_path: Path | None = None
    hmz_executable: str = "uvx"
    hmz_version: str = "0.4.5"
    flame_chase_ref: str = "37ba49f0257919e535c05675b1390878e7a1c6b9"


class ComputeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["local", "colab"] = "colab"
    gpu: str | None = "L4"
    colab_executable: str = "colab"
    colab_auth: Literal["adc", "oauth2"] = "adc"
    stop_on_exit: bool = True
    allow_estimated_cu: bool = True
    max_session_cu: float = Field(default=15.0, gt=0)
    max_competition_cu: float = Field(default=100.0, gt=0)
    isolation_mode: Literal["auto", "bwrap", "docker", "restricted_env"] = "auto"
    docker_image: str = "python:3.12-slim"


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
    nvidia_kaggle_path: Path | None = None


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

    def get_profile(self, name: Literal["test", "prod"]) -> AgentProfileConfig:
        if name == "test":
            return self.profiles.test
        if name == "prod":
            return self.profiles.prod
        raise ValueError(f"Unknown profile: {name!r}")

    def resolve_competitions_dir(self, base_dir: Path | None = None) -> Path:
        root = base_dir if base_dir is not None else Path.cwd()
        path = self.paths.competitions_dir
        return path if path.is_absolute() else (root / path).resolve()


def _resolve_optional_path(path: Path | None, base_dir: Path) -> Path | None:
    if path is None or path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_config(path: Path | None = None) -> AppConfig:
    """Load configuration from a TOML file, resolving relative paths against the file's dir."""
    if path is None:
        local_override = Path("config.local.toml")
        default_path = Path("config.toml")
        if local_override.is_file():
            path = local_override
        elif default_path.is_file():
            path = default_path
        else:
            return AppConfig()
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")
    data = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
    cfg = AppConfig.model_validate(data)
    base_dir = resolved_path.parent
    if not cfg.paths.competitions_dir.is_absolute():
        cfg.paths.competitions_dir = (base_dir / cfg.paths.competitions_dir).resolve()
    cfg.hma.flame_chase_path = _resolve_optional_path(cfg.hma.flame_chase_path, base_dir)
    cfg.research.nvidia_kaggle_path = _resolve_optional_path(
        cfg.research.nvidia_kaggle_path, base_dir
    )
    return cfg
