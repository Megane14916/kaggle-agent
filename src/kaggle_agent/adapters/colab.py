"""Thin adapter around the Google Colab CLI (`colab --auth=adc`)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.state import (
    CompetitionPaths,
    load_pipeline_state,
    record_event,
    save_pipeline_state,
)

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]

SUPPORTED_GPUS = frozenset({"T4", "L4", "G4", "H100", "A100"})
_SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", re.I)
_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.I)
_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+")


class ColabCliError(RuntimeError):
    """Raised when a Colab CLI invocation fails or returns unexpected output."""


@dataclass(frozen=True)
class ColabUsage:
    balance_cu: float | None
    usage_rate_per_hr: float | None
    active_assignments: int | None
    raw_output: str


def _default_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, **kwargs)


def validate_session_name(name: str) -> str:
    if not _SESSION_NAME_RE.match(name):
        raise ValueError(
            f"Invalid Colab session name {name!r}: use alphanumeric, '.', '_', or '-'."
        )
    return name


def parse_usage(output: str) -> ColabUsage:
    balance_m = _BALANCE_RE.search(output)
    rate_m = _RATE_RE.search(output)
    active_m = _ACTIVE_RE.search(output)
    return ColabUsage(
        balance_cu=float(balance_m.group(1)) if balance_m else None,
        usage_rate_per_hr=float(rate_m.group(1)) if rate_m else None,
        active_assignments=int(active_m.group(1)) if active_m else None,
        raw_output=output,
    )


def parse_sessions(output: str) -> list[str]:
    if "no active sessions found" in output.lower():
        return []
    names: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("[colab]"):
            continue
        match = _SESSION_LINE_RE.match(stripped)
        if match:
            token = match.group(1)
            if token != "?":
                names.append(token)
    return names


@dataclass
class ColabAdapter:
    """Manages a single reusable Google Colab runtime per run via the official CLI."""

    executable: str = "colab"
    auth: str = "adc"
    timeout_seconds: float = 1200.0
    runner: CommandRunner = _default_runner

    def ensure_available(self) -> str:
        resolved = shutil.which(self.executable)
        if resolved is None:
            raise ColabCliError(f"Colab CLI executable {self.executable!r} was not found on PATH.")
        return resolved

    def _run(
        self, args: list[str], *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        # `--auth=<mode>` is a global flag and must precede the subcommand.
        argv = [self.executable, f"--auth={self.auth}", *args]
        proc = self.runner(argv, timeout=timeout or self.timeout_seconds)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise ColabCliError(f"Colab CLI failed (exit {proc.returncode}) for {argv!r}: {detail}")
        return proc

    def usage(self) -> ColabUsage:
        proc = self._run(["usage"], timeout=60.0)
        return parse_usage((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def sessions(self) -> list[str]:
        proc = self._run(["sessions"], timeout=60.0)
        return parse_sessions(proc.stdout or "")

    def provision(
        self,
        session_name: str,
        *,
        gpu: str | None = None,
        paths: CompetitionPaths | None = None,
    ) -> str:
        """Allocate a CPU or explicitly validated GPU session; never silently falls back."""
        name = validate_session_name(session_name)
        args = ["new", "-s", name]
        if gpu is not None and gpu.upper() != "CPU":
            normalized_gpu = gpu.upper()
            if normalized_gpu not in SUPPORTED_GPUS:
                raise ValueError(
                    f"Unsupported Colab GPU {gpu!r}. Supported: {sorted(SUPPORTED_GPUS)} or CPU."
                )
            args.extend(["--gpu", normalized_gpu])

        # Persist ownership BEFORE requesting the VM so a crash mid-provision can still be cleaned.
        if paths is not None:
            state = load_pipeline_state(paths)
            state.owned_colab_session = name
            save_pipeline_state(paths, state)
            record_event(
                paths,
                "colab.provisioning",
                details={"session_name": name, "gpu": gpu or "CPU"},
            )

        self._run(args, timeout=300.0)
        if paths is not None:
            record_event(
                paths,
                "colab.provisioned",
                details={"session_name": name, "gpu": gpu or "CPU"},
            )
        return name

    def stop(self, session_name: str, *, paths: CompetitionPaths | None = None) -> None:
        """Stop ONLY the explicitly named session owned by this run."""
        name = validate_session_name(session_name)
        if paths is not None:
            state = load_pipeline_state(paths)
            if state.owned_colab_session and state.owned_colab_session != name:
                raise ColabCliError(
                    f"Refusing to stop session {name!r}: owned session is "
                    f"{state.owned_colab_session!r}."
                )
        self._run(["stop", "-s", name], timeout=120.0)
        if paths is not None:
            state = load_pipeline_state(paths)
            if state.owned_colab_session == name:
                state.owned_colab_session = None
                save_pipeline_state(paths, state)
            record_event(paths, "colab.stopped", details={"session_name": name})

    def status(self, session_name: str) -> str:
        name = validate_session_name(session_name)
        proc = self._run(["status", "-s", name], timeout=60.0)
        return (proc.stdout or "").strip()

    def upload(self, session_name: str, local_path: Path, remote_path: str) -> None:
        name = validate_session_name(session_name)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local upload file not found: {local_path}")
        self._run(["upload", "-s", name, str(local_path), remote_path], timeout=300.0)

    def download(self, session_name: str, remote_path: str, local_path: Path) -> None:
        name = validate_session_name(session_name)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(["download", "-s", name, remote_path, str(local_path)], timeout=300.0)

    def exec_python_file(
        self,
        session_name: str,
        script_path: Path,
        *,
        timeout_seconds: float | None = None,
    ) -> str:
        name = validate_session_name(session_name)
        if not script_path.is_file():
            raise FileNotFoundError(f"Remote exec script not found: {script_path}")
        proc = self._run(
            ["exec", "-s", name, "-f", str(script_path)],
            timeout=timeout_seconds or self.timeout_seconds,
        )
        return proc.stdout or ""

    def ensure_data_synced(
        self,
        session_name: str,
        paths: CompetitionPaths,
        data_manifest_sha256: str,
        files_to_sync: list[tuple[Path, str]],
    ) -> bool:
        """Hash-check remote data marker; upload files only when missing or outdated.

        Returns True if an upload occurred, False if the cached remote copy was reused.
        """
        remote_root = f"/content/kaggle_agent/{paths.slug}"
        marker_path = f"{remote_root}/data_manifest.sha256"

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import pathlib\n"
                f"p = pathlib.Path({marker_path!r})\n"
                f"expected = {data_manifest_sha256!r}\n"
                "if p.is_file() and p.read_text().strip() == expected:\n"
                "    print('CACHE_HIT')\n"
                "else:\n"
                "    print('CACHE_MISS')\n"
            )
            check_script = Path(tf.name)
        try:
            out = self.exec_python_file(session_name, check_script, timeout_seconds=60.0)
        finally:
            check_script.unlink(missing_ok=True)

        if "CACHE_HIT" in out:
            return False

        # Ensure parent dirs exist on the remote VM before uploading files.
        dirs_needed = sorted(
            {remote_root, *{str(Path(r).parent.as_posix()) for _, r in files_to_sync}}
        )
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import pathlib\n"
                f"for d in {dirs_needed!r}:\n"
                "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
                "print('DIRS_READY')\n"
            )
            mkdir_script = Path(tf.name)
        try:
            self.exec_python_file(session_name, mkdir_script, timeout_seconds=60.0)
        finally:
            mkdir_script.unlink(missing_ok=True)

        for local_file, remote_dest in files_to_sync:
            self.upload(session_name, local_file, remote_dest)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import pathlib\n"
                f"p = pathlib.Path({marker_path!r})\n"
                "p.parent.mkdir(parents=True, exist_ok=True)\n"
                f"p.write_text({data_manifest_sha256!r} + '\\n')\n"
                "print('MARKER_WRITTEN')\n"
            )
            mark_script = Path(tf.name)
        try:
            self.exec_python_file(session_name, mark_script, timeout_seconds=60.0)
        finally:
            mark_script.unlink(missing_ok=True)
        return True

    def execute_remote_fold(
        self,
        session_name: str,
        *,
        slug: str,
        exp_id: str,
        fold_idx: int,
        script_path: Path,
        remote_train_csv: str,
        remote_folds_parquet: str,
        remote_test_csv: str | None,
        spec_template: dict[str, Any],
        local_valid_pred_out: Path,
        local_test_pred_out: Path | None,
        timeout_seconds: float,
        source_bundle_path: Path | None = None,
    ) -> None:
        """Prepare an isolated fold directory on Colab, run the script with timeout, fetch preds."""
        remote_fold_dir = f"/content/kaggle_agent/{slug}/runs/{exp_id}/fold_{fold_idx}"
        remote_script = f"{remote_fold_dir}/train_script.py"
        remote_bundle = f"{remote_fold_dir}/source_bundle.tar.gz"
        remote_valid_pred = f"{remote_fold_dir}/valid_preds.csv"
        remote_test_pred = f"{remote_fold_dir}/test_preds.csv"

        # Build remote bootstrap script that splits strictly using trusted folds.parquet
        # and drops the target column from valid_features.csv before running the script.
        wrapper_payload = {
            "remote_fold_dir": remote_fold_dir,
            "remote_script": remote_script,
            "remote_train_csv": remote_train_csv,
            "remote_folds_parquet": remote_folds_parquet,
            "remote_test_csv": remote_test_csv,
            "remote_valid_pred": remote_valid_pred,
            "remote_test_pred": remote_test_pred if remote_test_csv else None,
            "fold_idx": fold_idx,
            "timeout_seconds": timeout_seconds,
            "spec_template": spec_template,
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                f"import json, pathlib, subprocess, sys\n"
                f"import pandas as pd\n"
                f"cfg = json.loads({json.dumps(wrapper_payload)!r})\n"
                f"d = pathlib.Path(cfg['remote_fold_dir'])\n"
                f"d.mkdir(parents=True, exist_ok=True)\n"
                f"print('FOLD_DIR_READY')\n"
            )
            prep_script = Path(tf.name)
        try:
            self.exec_python_file(session_name, prep_script, timeout_seconds=60.0)
        finally:
            prep_script.unlink(missing_ok=True)

        self.upload(session_name, script_path, remote_script)
        if source_bundle_path is not None and source_bundle_path.is_file():
            self.upload(session_name, source_bundle_path, remote_bundle)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import json, os, pathlib, subprocess, sys, tarfile\n"
                "import pandas as pd\n"
                f"cfg = json.loads({json.dumps(wrapper_payload)!r})\n"
                "d = pathlib.Path(cfg['remote_fold_dir'])\n"
                "(d / 'model').mkdir(exist_ok=True)\n"
                "bundle_path = d / 'source_bundle.tar.gz'\n"
                "if bundle_path.is_file():\n"
                "    with tarfile.open(bundle_path, 'r:gz') as tf:\n"
                "        for m in tf.getmembers():\n"
                "            bad = m.name.startswith('/') or '..' in m.name.split('/')\n"
                "            if bad or m.issym() or m.islnk():\n"
                "                raise ValueError(f'Unsafe archive member: {m.name}')\n"
                "        tf.extractall(d / 'src', filter='data')\n"
                "train_df = pd.read_csv(cfg['remote_train_csv'])\n"
                "folds_df = pd.read_parquet(cfg['remote_folds_parquet'])\n"
                "fold_col = folds_df['fold'].to_numpy()\n"
                "fidx = int(cfg['fold_idx'])\n"
                "spec = dict(cfg['spec_template'])\n"
                "train_path = d / 'train.csv'\n"
                "valid_path = d / 'valid_features.csv'\n"
                "train_df.loc[fold_col != fidx].to_csv(train_path, index=False)\n"
                "train_df.loc[fold_col == fidx].drop(columns=[spec['target']]).to_csv("
                "valid_path, index=False)\n"
                "spec['train_path'] = str(train_path)\n"
                "spec['valid_features_path'] = str(valid_path)\n"
                "spec['prediction_output_path'] = cfg['remote_valid_pred']\n"
                "spec['model_artifact_dir'] = str(d / 'model')\n"
                "if cfg['remote_test_csv']:\n"
                "    spec['test_path'] = cfg['remote_test_csv']\n"
                "    spec['test_prediction_output_path'] = cfg['remote_test_pred']\n"
                "else:\n"
                "    spec['test_path'] = None\n"
                "    spec['test_prediction_output_path'] = None\n"
                "spec_path = d / 'fold_spec.json'\n"
                "spec_path.write_text(json.dumps(spec, indent=2), encoding='utf-8')\n"
                "safe_env = {k: v for k, v in os.environ.items() "
                "if k in ('PATH','LANG','LC_ALL','TERM','TZ','PYTHONUNBUFFERED')}\n"
                "safe_env['HOME'] = str(d / '.home')\n"
                "safe_env['TMPDIR'] = str(d / '.tmp')\n"
                "(d / '.home').mkdir(exist_ok=True)\n"
                "(d / '.tmp').mkdir(exist_ok=True)\n"
                "if (d / 'src').is_dir():\n"
                "    safe_env['PYTHONPATH'] = str(d / 'src')\n"
                "proc = subprocess.run(\n"
                "    [sys.executable, cfg['remote_script'], '--fold-spec', str(spec_path)],\n"
                "    cwd=str(d),\n"
                "    env=safe_env,\n"
                "    capture_output=True,\n"
                "    text=True,\n"
                "    timeout=float(cfg['timeout_seconds']),\n"
                ")\n"
                "if proc.returncode != 0:\n"
                "    msg = (proc.stderr or proc.stdout)[-1500:]\n"
                "    raise RuntimeError(f'Remote fold failed (rc={proc.returncode}): {msg}')\n"
                "has_test = bool(cfg['remote_test_pred'] and "
                "pathlib.Path(cfg['remote_test_pred']).is_file())\n"
                "print('FOLD_OK|' + ('HAS_TEST' if has_test else 'NO_TEST'))\n"
            )
            run_script = Path(tf.name)
        try:
            out = self.exec_python_file(
                session_name, run_script, timeout_seconds=timeout_seconds + 60.0
            )
        finally:
            run_script.unlink(missing_ok=True)

        if "FOLD_OK|" not in out:
            raise ColabCliError(f"Remote fold {fold_idx} did not confirm success: {out[:500]}")

        self.download(session_name, remote_valid_pred, local_valid_pred_out)
        if local_test_pred_out is not None and "FOLD_OK|HAS_TEST" in out:
            self.download(session_name, remote_test_pred, local_test_pred_out)
