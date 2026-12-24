"""Adapter around the official Kaggle CLI (verified against Kaggle CLI 2.2.6)."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.config import normalize_slug

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class KaggleCliError(RuntimeError):
    """Raised when a Kaggle CLI call fails or returns unexpected output."""


class KaggleRulesNotAcceptedError(KaggleCliError):
    """Raised when competition access is blocked until rules are accepted on Kaggle."""


def _default_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, **kwargs)


@dataclass
class KaggleAdapter:
    """Thin, deterministic wrapper around the official `kaggle` CLI."""

    executable: str = "kaggle"
    timeout_seconds: float = 300.0
    runner: CommandRunner = _default_runner

    def ensure_available(self) -> str:
        resolved = shutil.which(self.executable)
        if resolved is None:
            raise KaggleCliError(
                f"Kaggle CLI executable {self.executable!r} was not found on PATH."
            )
        return resolved

    def _run(
        self, args: list[str], *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        argv = [self.executable, *args]
        proc = self.runner(argv, timeout=timeout or self.timeout_seconds)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            lowered = detail.lower()
            if "403" in lowered or "forbidden" in lowered or "must accept" in lowered:
                raise KaggleRulesNotAcceptedError(
                    f"Access denied by Kaggle for {' '.join(args[:3])}. "
                    "Accept the competition rules in your browser before downloading data. "
                    f"Detail: {detail}"
                )
            raise KaggleCliError(
                f"Kaggle CLI failed (exit {proc.returncode}) for {argv!r}: {detail}"
            )
        return proc

    def _parse_json_stdout(self, raw: str, args: list[str]) -> Any:
        text = raw.strip()
        if not text:
            return []
        # Kaggle CLI 2.2.6 may emit "Next Page Token = ..." before OR after JSON.
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            idx_candidates = [i for i in (text.find("["), text.find("{")) if i != -1]
            if idx_candidates:
                sliced = text[min(idx_candidates) :]
                try:
                    value, _ = json.JSONDecoder().raw_decode(sliced)
                    return value
                except json.JSONDecodeError as exc:
                    raise KaggleCliError(
                        f"Could not parse JSON from Kaggle CLI output for {args!r}: {exc}"
                    ) from exc
            raise KaggleCliError(
                f"Could not parse JSON from Kaggle CLI output for {args!r}: {text[:200]!r}"
            ) from None

    def _run_json(self, args: list[str]) -> Any:
        proc = self._run([*args, "--format", "json"])
        return self._parse_json_stdout(proc.stdout, args)

    def find_competition(self, slug_or_url: str) -> dict[str, Any] | None:
        slug = normalize_slug(slug_or_url)
        rows = self._run_json(["competitions", "list", "--search", slug])
        if not isinstance(rows, list):
            return None
        target_suffix = f"/competitions/{slug}"
        for row in rows:
            if not isinstance(row, dict):
                continue
            ref = str(row.get("ref", "")).rstrip("/").lower()
            if ref.endswith(target_suffix) or ref == slug:
                return row
        return None

    def list_pages(self, slug_or_url: str) -> list[str]:
        slug = normalize_slug(slug_or_url)
        rows = self._run_json(["competitions", "pages", slug])
        if not isinstance(rows, list):
            return []
        names: list[str] = []
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("name"), str):
                names.append(row["name"])
        return names

    def fetch_page(self, slug_or_url: str, page_name: str) -> str:
        slug = normalize_slug(slug_or_url)
        rows = self._run_json(
            ["competitions", "pages", slug, "--page-name", page_name, "--content"]
        )
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            content = rows[0].get("content")
            if isinstance(content, str):
                return content
        if isinstance(rows, dict) and isinstance(rows.get("content"), str):
            return rows["content"]
        return ""

    def list_files(self, slug_or_url: str, *, page_size: int = 200) -> list[dict[str, Any]]:
        slug = normalize_slug(slug_or_url)
        rows = self._run_json(["competitions", "files", slug, "--page-size", str(page_size)])
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    def download_data(
        self,
        slug_or_url: str,
        dest_dir: Path,
        *,
        unzip: bool = True,
        force: bool = False,
    ) -> None:
        slug = normalize_slug(slug_or_url)
        dest_dir.mkdir(parents=True, exist_ok=True)
        args = ["competitions", "download", slug, "-p", str(dest_dir)]
        if unzip:
            args.append("--unzip")
        if force:
            args.append("--force")
        self._run(args)

    def submission_limits(self, slug_or_url: str) -> dict[str, Any]:
        slug = normalize_slug(slug_or_url)
        proc = self._run(["competitions", "submission-limits", slug, "--json"])
        raw = proc.stdout.strip()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def submissions(self, slug_or_url: str) -> list[dict[str, Any]]:
        slug = normalize_slug(slug_or_url)
        proc = self._run(["competitions", "submissions", slug, "--format", "json"])
        raw = proc.stdout.strip()
        if not raw or "no submissions found" in raw.lower():
            return []
        rows = self._parse_json_stdout(raw, ["competitions", "submissions", slug])
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    def leaderboard(
        self,
        slug_or_url: str,
        *,
        page_size: int = 20,
        page_token: str | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        slug = normalize_slug(slug_or_url)
        rows, _ = self.leaderboard_page(
            slug, page_size=page_size, page_token=page_token, timeout=timeout
        )
        return rows

    def leaderboard_page(
        self,
        slug_or_url: str,
        *,
        page_size: int = 20,
        page_token: str | None = None,
        timeout: float | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Fetch one leaderboard page and return `(rows, next_page_token)`."""
        slug = normalize_slug(slug_or_url)
        args = [
            "competitions",
            "leaderboard",
            slug,
            "--show",
            "--page-size",
            str(min(200, max(1, page_size))),
        ]
        if page_token:
            args.extend(["--page-token", page_token])
        proc = self._run([*args, "--format", "json"], timeout=timeout)
        raw = proc.stdout or ""
        next_token: str | None = None
        for line in raw.splitlines()[:3]:
            stripped = line.strip()
            if stripped.lower().startswith("next page token ="):
                tok = stripped.split("=", 1)[1].strip()
                if tok:
                    next_token = tok
                break
        parsed = self._parse_json_stdout(raw, args)
        rows = [row for row in parsed if isinstance(row, dict)] if isinstance(parsed, list) else []
        return rows, next_token

    def leaderboard_scores_at_ranks(
        self,
        slug_or_url: str,
        target_ranks: dict[str, int],
        *,
        max_pages: int = 10,
        timeout: float | None = None,
    ) -> tuple[float | None, dict[str, float]]:
        """Fetch top-1 score and provisional medal cutoff scores using bounded paging."""
        wanted = {k: v for k, v in target_ranks.items() if v is not None and v >= 1}
        if not wanted:
            rows = self.leaderboard(slug_or_url, page_size=20, timeout=timeout)
            top = _safe_float(rows[0].get("score")) if rows else None
            return top, {}

        max_rank = max(wanted.values())
        collected: list[dict[str, Any]] = []
        token: str | None = None
        for _ in range(max_pages):
            rows, next_token = self.leaderboard_page(
                slug_or_url, page_size=200, page_token=token, timeout=timeout
            )
            if not rows:
                break
            collected.extend(rows)
            if len(collected) >= max_rank or not next_token:
                break
            token = next_token

        top_score = _safe_float(collected[0].get("score")) if collected else None
        medal_scores: dict[str, float] = {}
        for name, rank in wanted.items():
            idx = rank - 1
            if 0 <= idx < len(collected):
                val = _safe_float(collected[idx].get("score"))
                if val is not None:
                    medal_scores[name] = val
        return top_score, medal_scores

    def topics(self, slug_or_url: str, *, page_size: int = 20) -> list[dict[str, Any]]:
        slug = normalize_slug(slug_or_url)
        rows = self._run_json(
            ["competitions", "topics", "list", slug, "--page-size", str(page_size)]
        )
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    def submit(self, slug_or_url: str, file_path: Path, message: str) -> str:
        """Submit a pre-audited CSV file to Kaggle. Caller must enforce explicit approval."""
        slug = normalize_slug(slug_or_url)
        if file_path.is_symlink() or not file_path.is_file():
            raise KaggleCliError(f"Submission file must be a regular file: {file_path}")
        if not message.strip():
            raise ValueError("Submission message must not be empty.")
        proc = self._run(
            ["competitions", "submit", slug, "-f", str(file_path), "-m", message.strip()],
            timeout=120.0,
        )
        return (proc.stdout or proc.stderr or "").strip()


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
