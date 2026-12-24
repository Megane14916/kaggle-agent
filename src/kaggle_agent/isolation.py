"""Untrusted training-code execution isolation using OS tools when available."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

IsolationMode = Literal["auto", "bwrap", "docker", "restricted_env"]
EffectiveIsolation = Literal["bwrap", "docker", "restricted_env"]

# Only allow benign runtime variables into untrusted training subprocesses.
_SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TERM", "TZ", "PYTHONUNBUFFERED", "SYSTEMROOT")
_SECRET_PREFIXES = (
    "KAGGLE_",
    "GOOGLE_",
    "CLOUDSDK_",
    "AWS_",
    "AZURE_",
    "GCP_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "AGY_",
    "GITHUB_",
    "GH_",
    "MLFLOW_",
    "HF_",
    "WANDB_",
)


class IsolationError(RuntimeError):
    """Raised when a requested isolation backend is unavailable or rejected by policy."""


@dataclass(frozen=True)
class IsolationPlan:
    level: EffectiveIsolation
    strong_isolation: bool
    warning: str | None = None


def build_sanitized_env(fold_dir: Path, *, extra_pythonpath: str | None = None) -> dict[str, str]:
    """Construct a minimal environment stripping credentials and pinning writable paths."""
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    # Defensively ensure no secret-like keys ever slip through.
    for key in list(env):
        if any(key.upper().startswith(prefix) for prefix in _SECRET_PREFIXES):
            env.pop(key, None)
    home_dir = fold_dir / ".home"
    tmp_dir = fold_dir / ".tmp"
    cache_dir = home_dir / ".cache"
    cfg_dir = home_dir / ".config"
    for d in (home_dir, tmp_dir, cache_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["XDG_CONFIG_HOME"] = str(cfg_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath
    return env


def _docker_ready() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        proc = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_isolation(
    requested: IsolationMode = "auto",
    *,
    allow_unisolated: bool = False,
) -> IsolationPlan:
    """Resolve an available isolation backend without inventing a custom sandbox."""
    has_bwrap = shutil.which("bwrap") is not None
    if requested == "bwrap":
        if not has_bwrap:
            raise IsolationError("Requested isolation backend 'bwrap' is not installed.")
        return IsolationPlan(level="bwrap", strong_isolation=True)

    if requested == "docker":
        if not _docker_ready():
            raise IsolationError("Requested isolation backend 'docker' daemon is not available.")
        return IsolationPlan(level="docker", strong_isolation=True)

    if requested == "auto":
        if has_bwrap:
            return IsolationPlan(level="bwrap", strong_isolation=True)
        if _docker_ready():
            return IsolationPlan(level="docker", strong_isolation=True)

    if not allow_unisolated:
        raise IsolationError(
            "No OS sandbox/container (bwrap or running docker) is available, and "
            "allow_unisolated_eval=False forbids falling back to restricted_env."
        )
    return IsolationPlan(
        level="restricted_env",
        strong_isolation=False,
        warning=(
            "Running untrusted training code with sanitized env vars only (no OS container "
            "isolation). Do not treat this mode as production-safe against hostile code."
        ),
    )


def build_isolated_command(
    plan: IsolationPlan,
    *,
    python_executable: str,
    script_path: Path,
    fold_spec_path: Path,
    fold_dir: Path,
    python_env_root: Path | None = None,
    docker_image: str = "python:3.12-slim",
    has_src_dir: bool = False,
) -> list[str]:
    """Wrap the fold training command with `bwrap` or `docker` when selected."""
    inner = [python_executable, str(script_path), "--fold-spec", str(fold_spec_path)]
    if plan.level == "bwrap":
        cmd = [
            "bwrap",
            "--die-with-parent",
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/etc",
            "/etc",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(fold_dir),
            str(fold_dir),
            "--chdir",
            str(fold_dir),
        ]
        if Path("/lib64").exists():
            cmd.extend(["--ro-bind", "/lib64", "/lib64"])
        if Path("/bin").exists():
            cmd.extend(["--ro-bind", "/bin", "/bin"])
        if python_env_root is not None and python_env_root.exists():
            cmd.extend(["--ro-bind", str(python_env_root), str(python_env_root)])
        return [*cmd, "--", *inner]

    if plan.level == "docker":
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=512m",
            "--mount",
            f"type=bind,src={fold_dir},dst=/work",
            "-w",
            "/work",
            "-e",
            "HOME=/work/.home",
            "-e",
            "TMPDIR=/work/.tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
        ]
        if has_src_dir:
            cmd.extend(["-e", "PYTHONPATH=/work/src"])
        cmd.extend(
            [
                docker_image,
                "python",
                f"/work/{script_path.name}",
                "--fold-spec",
                f"/work/{fold_spec_path.name}",
            ]
        )
        return cmd

    return inner
