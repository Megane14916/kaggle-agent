"""Environment and safety diagnostics (`kaggle-agent doctor`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from kaggle_agent.adapters.colab import ColabAdapter, ColabCliError
from kaggle_agent.adapters.nvidia_kaggle import NvidiaKaggleAdapter
from kaggle_agent.config import AppConfig
from kaggle_agent.isolation import IsolationError, resolve_isolation


def _probe_version(executable: str, args: list[str]) -> tuple[bool, str]:
    resolved = shutil.which(executable)
    if resolved is None:
        return False, "NOT FOUND"
    try:
        proc = subprocess.run(
            [resolved, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"ERROR: {exc}"
    out = (proc.stdout or proc.stderr or "").strip().splitlines()
    first = out[0] if out else f"exit={proc.returncode}"
    return proc.returncode == 0, f"{resolved} ({first})"


def run_doctor(
    cfg: AppConfig,
    *,
    flame_chase_path: Path | None = None,
    check_colab_usage: bool = False,
) -> dict[str, Any]:
    """Run read-only environment, tool version, auth, and safety-config checks."""
    checks: dict[str, dict[str, Any]] = {}
    checks["python"] = {"ok": sys.version_info >= (3, 12), "detail": sys.version.split()[0]}

    for name, exe, args in (
        ("git", "git", ["--version"]),
        ("uv", "uv", ["--version"]),
        ("uvx", "uvx", ["--version"]),
        ("agy", "agy", ["--version"]),
        ("kaggle", "kaggle", ["--version"]),
        ("colab", cfg.compute.colab_executable, ["version"]),
    ):
        ok, detail = _probe_version(exe, args)
        checks[name] = {"ok": ok, "detail": detail}

    comp_dir = cfg.resolve_competitions_dir()
    writable = False
    write_detail = ""
    try:
        comp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=comp_dir, prefix=".doctor-", delete=True):
            writable = True
        write_detail = str(comp_dir)
    except OSError as exc:
        write_detail = str(exc)
    checks["competitions_dir_writable"] = {"ok": writable, "detail": write_detail}

    fc_path = flame_chase_path or cfg.hma.flame_chase_path
    if fc_path is not None:
        fc_ok = (fc_path / "_fixed_interrupt" / "evaluator.py").is_file()
        checks["flame_chase"] = {"ok": fc_ok, "detail": str(fc_path)}
    else:
        checks["flame_chase"] = {"ok": False, "detail": "not configured"}

    checks["safety_policy"] = {
        "ok": (not cfg.submission.auto_submit) and (not cfg.profiles.test.allow_model_fallback),
        "detail": (
            f"auto_submit={cfg.submission.auto_submit}, "
            f"test.allow_model_fallback={cfg.profiles.test.allow_model_fallback}, "
            f"test.allow_gpu={cfg.profiles.test.allow_gpu}, "
            f"prod.allow_unisolated_eval={cfg.profiles.prod.allow_unisolated_eval}"
        ),
    }

    try:
        iso_plan = resolve_isolation(cfg.compute.isolation_mode, allow_unisolated=True)
        checks["isolation_local"] = {
            "ok": iso_plan.strong_isolation or cfg.profiles.test.allow_unisolated_eval,
            "detail": (
                f"level={iso_plan.level}, strong={iso_plan.strong_isolation}, "
                f"prod_allow_unisolated_local={cfg.profiles.prod.allow_unisolated_eval}, "
                f"test_allow_unisolated_local={cfg.profiles.test.allow_unisolated_eval}"
                + (f" ({iso_plan.warning})" if iso_plan.warning else "")
            ),
        }
    except IsolationError as exc:
        checks["isolation_local"] = {"ok": False, "detail": str(exc)}

    checks["isolation_colab"] = {
        "ok": cfg.profiles.prod.allow_weak_colab_isolation
        or cfg.profiles.test.allow_weak_colab_isolation,
        "detail": (
            "level=colab_label_stripped_env, strong=False, "
            f"prod_allow_weak_colab={cfg.profiles.prod.allow_weak_colab_isolation}, "
            f"test_allow_weak_colab={cfg.profiles.test.allow_weak_colab_isolation}"
        ),
    }

    nv_adapter = NvidiaKaggleAdapter(skill_repo_path=cfg.research.nvidia_kaggle_path)
    nv_ready = nv_adapter.is_available() and nv_adapter.has_token()
    if nv_adapter.is_available() and not nv_adapter.has_token():
        nv_detail = f"{nv_adapter.scripts_dir} (missing KAGGLE_API_TOKEN)"
    elif nv_adapter.is_available():
        nv_detail = str(nv_adapter.scripts_dir)
    else:
        nv_detail = "not configured (using Kaggle CLI topics fallback)"
    checks["nvidia_kaggle"] = {"ok": nv_ready, "detail": nv_detail}

    if check_colab_usage:
        adapter = ColabAdapter(executable=cfg.compute.colab_executable, auth=cfg.compute.colab_auth)
        try:
            usage = adapter.usage()
            sessions = adapter.sessions()
            checks["colab_usage"] = {
                "ok": True,
                "detail": (
                    f"balance_cu={usage.balance_cu}, "
                    f"usage_rate={usage.usage_rate_per_hr}/hr, "
                    f"active_sessions={sessions}"
                ),
            }
        except ColabCliError as exc:
            checks["colab_usage"] = {"ok": False, "detail": str(exc)[:300]}

    non_blocking = {"flame_chase", "nvidia_kaggle", "isolation_local", "isolation_colab"}
    overall_ok = all(entry["ok"] for key, entry in checks.items() if key not in non_blocking)
    return {"ok": overall_ok, "checks": checks}
