"""Long-term workspace memory, deterministic STATUS generation, bounded context, and checkpoints."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from kaggle_agent.adapters.tracking import LoggedRun, MLflowTracker
from kaggle_agent.evaluation.contract import load_validation_contract
from kaggle_agent.state import (
    CompetitionMetadata,
    CompetitionPaths,
    PipelineState,
    atomic_write_text,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    save_pipeline_state,
    utc_now_iso,
)

# Initial target: <= ~12,000 tokens (~36,000 characters conservatively).
DEFAULT_CONTEXT_CHAR_BUDGET = 36_000


def _read_text_clipped(path: Path, max_chars: int) -> str:
    if not path.is_file():
        return "（未作成）"
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 40].rstrip() + "\n...（長すぎるため以降省略）"


def render_status_md(
    metadata: CompetitionMetadata,
    state: PipelineState,
    *,
    statuses: dict[str, str],
    top_runs: list[LoggedRun],
) -> str:
    """Deterministically generate STATUS.md from factual state and MLflow runs."""
    best_line = (
        f"{state.best_experiment_id} "
        f"({state.best_metric}: {state.best_score:.6f}, {state.best_direction})"
        if state.best_experiment_id and state.best_score is not None
        else "なし"
    )
    committed = sum(1 for s in statuses.values() if s == "COMMITTED")
    failed = sum(1 for s in statuses.values() if s == "FAILED")
    interrupted = sum(1 for s in statuses.values() if s == "INTERRUPTED")

    lines = [
        f"# STATUS: {metadata.slug}",
        "",
        f"- フェーズ: {state.phase}",
        f"- 最高 CV: {best_line}",
        f"- 次回実験番号: exp-{state.next_experiment_seq:05d}",
        f"- 実験件数: 合計 {len(statuses)} / 完了 {committed} / 失敗 {failed} / 中断 {interrupted}",
        f"- 締切: {metadata.deadline or 'unknown'}",
        f"- 参加チーム数: {metadata.team_count if metadata.team_count is not None else 'unknown'}",
        f"- 最新順位 (Public LB): {metadata.user_rank if metadata.user_rank else 'unknown'}",
        f"- Public LB 最高スコア (Top 1): {metadata.top_lb_score or 'unknown'}",
        (
            f"- 残り提出可能回数: {metadata.num_allowed_submissions_now}"
            if metadata.num_allowed_submissions_now is not None
            else "- 残り提出可能回数: unknown"
        ),
        f"- 前回の停止理由: {state.last_stop_reason or 'なし'}",
        f"- 所有 Colab セッション: {state.owned_colab_session or 'なし'}",
        f"- 外部情報更新日時 (UTC): {metadata.last_refreshed_at or metadata.fetched_at}",
        f"- 更新日時 (UTC): {utc_now_iso()}",
        "",
        "## 上位実験（MLflow 正本）",
        "",
    ]
    if top_runs:
        for run in top_runs:
            dur = f"{run.duration_seconds:.1f}s" if run.duration_seconds is not None else "unknown"
            lines.append(
                f"- `{run.experiment_id}`: {run.metric}={run.score:.6f} ({run.direction}, {dur})"
            )
    else:
        lines.append("- （完了済み実験なし）")
    lines.append("")
    return "\n".join(lines)


def refresh_status_md(paths: CompetitionPaths, *, top_n: int = 10) -> str:
    """Recompute and atomically write workspace/STATUS.md from factual sources."""
    metadata = load_competition_metadata(paths)
    state = load_pipeline_state(paths)
    statuses = latest_experiment_statuses(paths)
    top_runs: list[LoggedRun] = []
    if paths.mlflow_db.is_file():
        direction = (
            load_validation_contract(paths).direction if paths.validation_file.is_file() else None
        )
        top_runs = MLflowTracker(paths).list_runs(direction=direction, top=top_n)
    content = render_status_md(metadata, state, statuses=statuses, top_runs=top_runs)
    atomic_write_text(paths.workspace / "STATUS.md", content)
    return content


def build_bounded_context(
    paths: CompetitionPaths,
    *,
    max_chars: int = DEFAULT_CONTEXT_CHAR_BUDGET,
    top_n: int = 10,
) -> str:
    """Build a bounded context snapshot for Strategist / memory summarization.

    Includes only TASK, STATUS, KNOWLEDGE, STRATEGY, HANDOFF, and top MLflow run facts.
    """
    refresh_status_md(paths, top_n=top_n)
    per_doc_limits = [
        ("STATUS.md", paths.workspace / "STATUS.md", 4_000),
        ("STRATEGY.md", paths.workspace / "STRATEGY.md", 5_000),
        ("HANDOFF.md", paths.workspace / "HANDOFF.md", 4_000),
        ("KNOWLEDGE.md", paths.workspace / "KNOWLEDGE.md", 8_000),
        ("TASK.md", paths.workspace / "TASK.md", 10_000),
    ]
    sections: list[str] = []
    used = 0
    for title, doc_path, limit in per_doc_limits:
        remaining = max_chars - used
        if remaining <= 200:
            break
        budget = min(limit, remaining - 64)
        body = _read_text_clipped(doc_path, budget)
        block = f"## {title}\n\n{body}\n"
        sections.append(block)
        used += len(block)

    combined = "\n".join(sections)
    if len(combined) > max_chars:
        return combined[:max_chars]
    return combined


def render_strategy_md(plan: dict[str, Any], *, updated_at: str | None = None) -> str:
    stamp = updated_at or utc_now_iso()
    hypotheses = "\n".join(f"- {h}" for h in plan.get("hypotheses", [])) or "- （なし）"
    avoid = "\n".join(f"- {a}" for a in plan.get("avoid", [])) or "- （なし）"
    evidence = ", ".join(f"`{r}`" for r in plan.get("evidence_refs", [])) or "なし"
    return "\n".join(
        [
            "# STRATEGY",
            "",
            f"- 更新日時 (UTC): {stamp}",
            f"- 目標区間時間: {plan.get('segment_minutes', 'unknown')} 分",
            f"- 提出方針: {plan.get('submission_intent', 'none')}",
            f"- 根拠実験 ID: {evidence}",
            "",
            "## 目的",
            "",
            str(plan.get("objective", "")),
            "",
            "## 根拠",
            "",
            str(plan.get("rationale", "")),
            "",
            "## 優先仮説",
            "",
            hypotheses,
            "",
            "## 探索しない手法",
            "",
            avoid,
            "",
        ]
    )


def write_handoff_md(
    paths: CompetitionPaths,
    *,
    last_action: str,
    stop_reason: str,
    next_steps: list[str],
    artifacts: list[str] | None = None,
) -> None:
    state = load_pipeline_state(paths)
    best = (
        f"{state.best_experiment_id} ({state.best_metric}={state.best_score:.6f})"
        if state.best_experiment_id and state.best_score is not None
        else "なし"
    )
    next_lines = "\n".join(f"- {s}" for s in next_steps) or "- `resume` で新規区間を開始する。"
    artifact_lines = "\n".join(f"- `{a}`" for a in (artifacts or [])) or "- `STATUS.md` / MLflow DB"
    text = "\n".join(
        [
            "# HANDOFF",
            "",
            f"- 更新日時 (UTC): {utc_now_iso()}",
            f"- 停止理由: {stop_reason}",
            f"- 最高 CV 候補: {best}",
            f"- 次回実験番号: exp-{state.next_experiment_seq:05d}",
            "",
            "## 最後の作業",
            "",
            last_action,
            "",
            "## 次に実行すること",
            "",
            next_lines,
            "",
            "## 関連成果物",
            "",
            artifact_lines,
            "",
        ]
    )
    atomic_write_text(paths.workspace / "HANDOFF.md", text)


def commit_workspace_notes(workspace: Path, message: str) -> str | None:
    """Safely commit markdown notes in workspace Git repo (never stages data or secrets)."""
    if not (workspace / ".git").exists():
        return None
    note_files = [
        name
        for name in ("STATUS.md", "KNOWLEDGE.md", "STRATEGY.md", "HANDOFF.md")
        if (workspace / name).is_file()
    ]
    if not note_files:
        return None
    subprocess.run(
        ["git", "-C", str(workspace), "add", "--", *note_files],
        check=False,
        capture_output=True,
        text=True,
    )
    diff_proc = subprocess.run(
        ["git", "-C", str(workspace), "diff", "--cached", "--quiet"],
        check=False,
        capture_output=True,
        text=True,
    )
    if diff_proc.returncode == 0:
        return None
    commit_proc = subprocess.run(
        [
            "git",
            "-C",
            str(workspace),
            "-c",
            "user.name=kaggle-agent",
            "-c",
            "user.email=kaggle-agent@local",
            "commit",
            "-m",
            message,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if commit_proc.returncode != 0:
        return None
    head = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return head.stdout.strip() if head.returncode == 0 else None


def save_checkpoint(
    paths: CompetitionPaths,
    *,
    last_action: str,
    stop_reason: str,
    next_steps: list[str],
    artifacts: list[str] | None = None,
    commit_message: str = "Update competition checkpoint notes",
) -> str | None:
    """Update STATUS.md, HANDOFF.md, pipeline checkpoint timestamp, and commit workspace notes."""
    state = load_pipeline_state(paths)
    state.last_stop_reason = stop_reason
    state.last_checkpoint_at = utc_now_iso()
    save_pipeline_state(paths, state)
    refresh_status_md(paths)
    write_handoff_md(
        paths,
        last_action=last_action,
        stop_reason=stop_reason,
        next_steps=next_steps,
        artifacts=artifacts,
    )
    return commit_workspace_notes(paths.workspace, commit_message)
