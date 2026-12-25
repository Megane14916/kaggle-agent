"""Thin adapter around the Google Colab CLI (`colab --auth=adc`)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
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


def is_session_not_found_error(exc: BaseException) -> bool:
    """Return True when Colab CLI reports that the named session no longer exists."""
    msg = str(exc).lower()
    return "session" in msg and "not found" in msg


def strip_colab_banner(output: str) -> str:
    """Remove noisy Colab CLI update-check banner lines so real tracebacks stay visible."""
    kept: list[str] = []
    for line in output.splitlines():
        s = line.strip()
        if (
            s.startswith("[colab] A new version of Colab CLI")
            or s.startswith("[colab] Run 'colab update'")
            or "enable_update_check" in s
        ):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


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

    def upload(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        name = validate_session_name(session_name)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local upload file not found: {local_path}")
        effective = min(300.0, timeout_seconds) if timeout_seconds is not None else 300.0
        if effective <= 0.0:
            raise ColabCliError("No remaining time budget for Colab upload.")
        self._run(["upload", "-s", name, str(local_path), remote_path], timeout=effective)

    def download(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        name = validate_session_name(session_name)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        for attempt in range(3):
            remaining = deadline - time.monotonic() if deadline is not None else 300.0
            effective = min(300.0, remaining)
            if effective <= 0.0:
                raise ColabCliError("No remaining time budget for Colab download.")
            try:
                self._run(["download", "-s", name, remote_path, str(local_path)], timeout=effective)
                return
            except ColabCliError as exc:
                msg = str(exc)
                transient = any(
                    tok in msg
                    for tok in ("502", "503", "504", "Service Unavailable", "Bad Gateway")
                )
                if not transient or attempt >= 2:
                    raise
                backoff = min(2.0 * (attempt + 1), max(0.0, remaining - 1.0))
                if backoff <= 0.0:
                    raise
                time.sleep(backoff)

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
        effective = timeout_seconds if timeout_seconds is not None else self.timeout_seconds
        if effective <= 0.0:
            raise ColabCliError("No remaining time budget for Colab exec.")
        proc = self._run(
            ["exec", "-s", name, "-f", str(script_path)],
            timeout=effective,
        )
        return proc.stdout or ""

    def ensure_data_synced(
        self,
        session_name: str,
        paths: CompetitionPaths,
        data_manifest_sha256: str,
        files_to_sync: list[tuple[Path, str]],
        *,
        timeout_seconds: float | None = None,
    ) -> bool:
        """Hash-check remote data marker; upload files only when missing or outdated.

        Returns True if an upload occurred, False if the cached remote copy was reused.
        """
        import time

        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None

        def _rem(cap: float) -> float:
            if deadline is None:
                return cap
            left = deadline - time.monotonic()
            if left <= 0.0:
                raise ColabCliError("No remaining time budget for Colab data sync.")
            return min(cap, left)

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
            out = self.exec_python_file(session_name, check_script, timeout_seconds=_rem(60.0))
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
            self.exec_python_file(session_name, mkdir_script, timeout_seconds=_rem(60.0))
        finally:
            mkdir_script.unlink(missing_ok=True)

        for local_file, remote_dest in files_to_sync:
            self.upload(session_name, local_file, remote_dest, timeout_seconds=_rem(300.0))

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
            self.exec_python_file(session_name, mark_script, timeout_seconds=_rem(60.0))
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
        remote_train_csv: str | None = None,
        remote_folds_parquet: str | None = None,
        remote_test_csv: str | None,
        spec_template: dict[str, Any],
        local_valid_pred_out: Path,
        local_test_pred_out: Path | None,
        timeout_seconds: float,
        source_bundle_path: Path | None = None,
        local_fold_train_csv: Path | None = None,
        local_fold_valid_features_csv: Path | None = None,
        local_env_out: Path | None = None,
        aux_bundle_path: Path | None = None,
    ) -> None:
        """Run one fold on Colab without exposing validation targets or prior fold files.

        Preferred mode uploads per-fold `train.csv` (train rows only) and
        `valid_features.csv` (target column dropped locally) so validation labels NEVER leave
        the trusted host, records Colab's actual environment, and removes the fold directory
        after collecting predictions.
        """
        remote_fold_dir = f"/content/kaggle_agent/{slug}/runs/{exp_id}/fold_{fold_idx}"
        remote_script = f"{remote_fold_dir}/train_script.py"
        remote_bundle = f"{remote_fold_dir}/source_bundle.tar.gz"
        remote_aux = f"{remote_fold_dir}/aux_bundle.tar.gz"
        remote_train_local = f"{remote_fold_dir}/train.csv"
        remote_valid_local = f"{remote_fold_dir}/valid_features.csv"
        remote_valid_pred = f"{remote_fold_dir}/valid_preds.csv"
        remote_test_pred = f"{remote_fold_dir}/test_preds.csv"
        remote_env_json = f"{remote_fold_dir}/remote_env.json"

        per_fold_isolated = (
            local_fold_train_csv is not None and local_fold_valid_features_csv is not None
        )
        wrapper_payload = {
            "remote_fold_dir": remote_fold_dir,
            "remote_script": remote_script,
            "remote_train_csv": remote_train_local if per_fold_isolated else remote_train_csv,
            "remote_valid_features_csv": remote_valid_local if per_fold_isolated else None,
            "remote_folds_parquet": None if per_fold_isolated else remote_folds_parquet,
            "remote_test_csv": remote_test_csv,
            "remote_valid_pred": remote_valid_pred,
            "remote_test_pred": remote_test_pred if remote_test_csv else None,
            "remote_env_json": remote_env_json,
            "per_fold_isolated": per_fold_isolated,
            "fold_idx": fold_idx,
            "timeout_seconds": timeout_seconds,
            "spec_template": spec_template,
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import json, pathlib\n"
                f"cfg = json.loads({json.dumps(wrapper_payload)!r})\n"
                "d = pathlib.Path(cfg['remote_fold_dir'])\n"
                "d.mkdir(parents=True, exist_ok=True)\n"
                "print('FOLD_DIR_READY')\n"
            )
            prep_script = Path(tf.name)
        import time

        fold_deadline = time.monotonic() + timeout_seconds

        def _rem(cap: float) -> float:
            left = fold_deadline - time.monotonic()
            if left <= 0.0:
                raise ColabCliError("No remaining time budget for remote Colab fold.")
            return min(cap, left)

        try:
            self.exec_python_file(session_name, prep_script, timeout_seconds=_rem(60.0))
        finally:
            prep_script.unlink(missing_ok=True)

        self.upload(session_name, script_path, remote_script, timeout_seconds=_rem(300.0))
        if source_bundle_path is not None and source_bundle_path.is_file():
            self.upload(
                session_name, source_bundle_path, remote_bundle, timeout_seconds=_rem(300.0)
            )
        if aux_bundle_path is not None and aux_bundle_path.is_file():
            self.upload(session_name, aux_bundle_path, remote_aux, timeout_seconds=_rem(300.0))
        if per_fold_isolated:
            assert local_fold_train_csv is not None and local_fold_valid_features_csv is not None
            self.upload(
                session_name,
                local_fold_train_csv,
                remote_train_local,
                timeout_seconds=_rem(300.0),
            )
            self.upload(
                session_name,
                local_fold_valid_features_csv,
                remote_valid_local,
                timeout_seconds=_rem(300.0),
            )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "import importlib.metadata, json, os, pathlib, platform, shutil\n"
                "import subprocess, sys, tarfile\n"
                "import pandas as pd\n"
                f"cfg = json.loads({json.dumps(wrapper_payload)!r})\n"
                "d = pathlib.Path(cfg['remote_fold_dir'])\n"
                "(d / 'model').mkdir(exist_ok=True)\n"
                "# Record actual Colab runtime environment & GPU.\n"
                "pkgs = {}\n"
                "for name in (\n"
                "    'numpy','pandas','pyarrow','scikit-learn',\n"
                "    'lightgbm','xgboost','catboost','torch','pydantic',\n"
                "):\n"
                "    try:\n"
                "        pkgs[name] = importlib.metadata.version(name)\n"
                "    except importlib.metadata.PackageNotFoundError:\n"
                "        pass\n"
                "gpu_name = None\n"
                "try:\n"
                "    nv = subprocess.run(\n"
                "        ['nvidia-smi','--query-gpu=name','--format=csv,noheader'],\n"
                "        capture_output=True, text=True, timeout=5,\n"
                "    )\n"
                "    if nv.returncode == 0 and nv.stdout.strip():\n"
                "        gpu_name = nv.stdout.strip().splitlines()[0]\n"
                "except Exception:\n"
                "    pass\n"
                "env_info = {\n"
                "    'backend': 'colab',\n"
                "    'python': platform.python_version(),\n"
                "    'platform': platform.platform(),\n"
                "    'gpu': gpu_name,\n"
                "    'packages': pkgs,\n"
                "}\n"
                "pathlib.Path(cfg['remote_env_json']).write_text(\n"
                "    json.dumps(env_info, indent=2), encoding='utf-8'\n"
                ")\n"
                "bundle_path = d / 'source_bundle.tar.gz'\n"
                "if bundle_path.is_file():\n"
                "    with tarfile.open(bundle_path, 'r:gz') as tf:\n"
                "        for m in tf.getmembers():\n"
                "            bad = m.name.startswith('/') or '..' in m.name.split('/')\n"
                "            if bad or m.issym() or m.islnk():\n"
                "                raise ValueError(f'Unsafe archive member: {m.name}')\n"
                "        tf.extractall(d / 'src', filter='data')\n"
                "spec = dict(cfg['spec_template'])\n"
                "if cfg['per_fold_isolated']:\n"
                "    train_path = pathlib.Path(cfg['remote_train_csv'])\n"
                "    valid_path = pathlib.Path(cfg['remote_valid_features_csv'])\n"
                "else:\n"
                "    train_df = pd.read_csv(cfg['remote_train_csv'])\n"
                "    folds_df = pd.read_parquet(cfg['remote_folds_parquet'])\n"
                "    fold_col = folds_df['fold'].to_numpy()\n"
                "    fidx = int(cfg['fold_idx'])\n"
                "    train_path = d / 'train.csv'\n"
                "    valid_path = d / 'valid_features.csv'\n"
                "    train_df.loc[fold_col != fidx].to_csv(train_path, index=False)\n"
                "    vdf = train_df.loc[fold_col == fidx].drop(columns=[spec['target']])\n"
                "    vdf.to_csv(valid_path, index=False)\n"
                "spec['train_path'] = str(train_path)\n"
                "spec['valid_features_path'] = str(valid_path)\n"
                "spec['prediction_output_path'] = cfg['remote_valid_pred']\n"
                "spec['model_artifact_dir'] = str(d / 'model')\n"
                "aux_path = d / 'aux_bundle.tar.gz'\n"
                "if aux_path.is_file():\n"
                "    with tarfile.open(aux_path, 'r:gz') as tf:\n"
                "        tf.extractall(d, filter='data')\n"
                "    spec['train_aux_dir'] = str(d / 'train') if (d / 'train').is_dir() else None\n"
                "    spec['valid_aux_dir'] = str(d / 'valid') if (d / 'valid').is_dir() else None\n"
                "    spec['test_aux_dir'] = str(d / 'test') if (d / 'test').is_dir() else None\n"
                "if cfg['remote_test_csv']:\n"
                "    spec['test_path'] = cfg['remote_test_csv']\n"
                "    spec['test_prediction_output_path'] = cfg['remote_test_pred']\n"
                "else:\n"
                "    spec['test_path'] = None\n"
                "    spec['test_prediction_output_path'] = None\n"
                "spec_path = d / 'fold_spec.json'\n"
                "spec_path.write_text(json.dumps(spec, indent=2), encoding='utf-8')\n"
                "allow_keys = (\n"
                "    'PATH','LANG','LC_ALL','TERM','TZ',\n"
                "    'PYTHONUNBUFFERED','CUDA_VISIBLE_DEVICES',\n"
                ")\n"
                "safe_env = {k: v for k, v in os.environ.items() if k in allow_keys}\n"
                "secret_pfx = (\n"
                "    'KAGGLE_','GOOGLE_','CLOUDSDK_','OPENAI_',\n"
                "    'GEMINI_','AGY_','HF_','WANDB_','MLFLOW_',\n"
                ")\n"
                "for key in list(safe_env):\n"
                "    if key.upper().startswith(secret_pfx):\n"
                "        safe_env.pop(key, None)\n"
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
                "rp = cfg['remote_test_pred']\n"
                "has_test = bool(rp and pathlib.Path(rp).is_file())\n"
                "print('FOLD_OK|' + ('HAS_TEST' if has_test else 'NO_TEST'))\n"
            )
            run_script = Path(tf.name)
        try:
            exec_budget = _rem(timeout_seconds)
            wrapper_payload["timeout_seconds"] = exec_budget
            out = self.exec_python_file(session_name, run_script, timeout_seconds=exec_budget)
            if "FOLD_OK|" not in out:
                cleaned = strip_colab_banner(out)
                detail = cleaned[-800:] if cleaned else out[-500:]
                raise ColabCliError(f"Remote fold {fold_idx} did not confirm success: {detail}")

            self.download(
                session_name, remote_valid_pred, local_valid_pred_out, timeout_seconds=_rem(300.0)
            )
            if local_test_pred_out is not None and "FOLD_OK|HAS_TEST" in out:
                self.download(
                    session_name,
                    remote_test_pred,
                    local_test_pred_out,
                    timeout_seconds=_rem(300.0),
                )
            if local_env_out is not None:
                try:
                    self.download(
                        session_name, remote_env_json, local_env_out, timeout_seconds=_rem(60.0)
                    )
                except ColabCliError:
                    pass
        finally:
            run_script.unlink(missing_ok=True)
            # Clean up per-fold training data and execution files on the VM so nothing lingers.
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as cf:
                cf.write(
                    "import shutil, pathlib\n"
                    f"shutil.rmtree(pathlib.Path({remote_fold_dir!r}), ignore_errors=True)\n"
                    "print('FOLD_CLEANED')\n"
                )
                clean_script = Path(cf.name)
            try:
                self.exec_python_file(session_name, clean_script, timeout_seconds=30.0)
            except ColabCliError:
                pass
            finally:
                clean_script.unlink(missing_ok=True)
