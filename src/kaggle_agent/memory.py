"""Long-term workspace memory, deterministic STATUS generation, bounded context, and checkpoints."""

from __future__ import annotations

import json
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
    read_jsonl,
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


def _latest_lb_snapshot(paths: CompetitionPaths) -> dict[str, Any] | None:
    rows = read_jsonl(paths.lb_history_file)
    return rows[-1] if rows else None


def render_status_md(
    metadata: CompetitionMetadata,
    state: PipelineState,
    *,
    statuses: dict[str, str],
    top_runs: list[LoggedRun],
    recent_runs: list[LoggedRun] | None = None,
    failed_events: list[dict[str, Any]] | None = None,
    lb_snapshot: dict[str, Any] | None = None,
) -> str:
    """Deterministically generate STATUS.md from factual state, LB analysis, and MLflow runs."""
    best_line = (
        f"{state.best_experiment_id} "
        f"({state.best_metric}: {state.best_score:.6f}, {state.best_direction})"
        if state.best_experiment_id and state.best_score is not None
        else "なし"
    )
    sub_best_line = (
        f"{state.best_submittable_experiment_id} ({state.best_submittable_score:.6f})"
        if state.best_submittable_experiment_id and state.best_submittable_score is not None
        else "なし"
    )
    committed = sum(1 for s in statuses.values() if s == "COMMITTED")
    failed = sum(1 for s in statuses.values() if s == "FAILED")
    interrupted = sum(1 for s in statuses.values() if s == "INTERRUPTED")

    lines = [
        f"# STATUS: {metadata.slug}",
        "",
        "（このファイルはプログラムが事実情報から自動生成します。AI 要約ではありません。）",
        "",
        f"- フェーズ: {state.phase}",
        f"- 最高 CV（研究）: {best_line}",
        f"- 最高 CV（提出可能・test予測あり）: {sub_best_line}",
        f"- 評価契約バージョン: {state.best_validation_version or '未確定'}",
        f"- 次回実験番号: exp-{state.next_experiment_seq:05d}",
        f"- 実験件数: 合計 {len(statuses)} / 完了 {committed} / 失敗 {failed} / 中断 {interrupted}",
        f"- 締切: {metadata.deadline or 'unknown'}",
        f"- 参加チーム数: {metadata.team_count if metadata.team_count is not None else 'unknown'}",
        f"- 最新順位 (Public LB): {metadata.user_rank if metadata.user_rank else 'unknown'}",
        f"- 最新 Public LB スコア: {metadata.public_lb_score or 'unknown'}",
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
    ]
    if lb_snapshot:
        lines.extend(["## リーダーボード分析（暫定目安・Public LB 診断用）", ""])
        if lb_snapshot.get("is_stale"):
            lines.append(
                f"- **注意**: 一部または全部の情報が古い可能性があります"
                f"（取得日時: {lb_snapshot.get('fetched_at') or 'unknown'}）。"
            )
        if lb_snapshot.get("top_percent") is not None:
            lines.append(f"- 上位位置: 上位 {lb_snapshot['top_percent']}%")
        eligible = lb_snapshot.get("medal_eligible")
        lines.append(
            f"- メダル対象: {eligible if eligible is not None else 'unknown'}"
        )
        thresholds = lb_snapshot.get("medal_thresholds")
        medal_scores = lb_snapshot.get("medal_scores") or {}
        medal_gaps = lb_snapshot.get("medal_score_gaps") or {}
        if thresholds:
            lines.append("- メダル境界（開催中の暫定値）:")
            for medal, key in (("Gold", "gold"), ("Silver", "silver"), ("Bronze", "bronze")):
                rank = thresholds.get(f"{key}_rank")
                sc = medal_scores.get(key)
                gap = medal_gaps.get(key)
                if rank is None:
                    lines.append(f"  - {medal}: 対象外（チーム数不足）")
                else:
                    sc_txt = f"{sc:.6f}" if isinstance(sc, (int, float)) else "unknown"
                    gap_txt = f"{gap:+.6f}" if isinstance(gap, (int, float)) else "unknown"
                    lines.append(f"  - {medal}: {rank}位 (スコア={sc_txt}, 自分との差={gap_txt})")
        matched_exp = lb_snapshot.get("matched_experiment_id")
        if matched_exp and lb_snapshot.get("cv_lb_delta") is not None:
            lines.append(
                f"- 同一候補 CV vs Public LB (`{matched_exp}`): "
                f"CV={lb_snapshot.get('matched_cv'):.6f}, "
                f"LB={lb_snapshot.get('user_score'):.6f}, "
                f"差={lb_snapshot['cv_lb_delta']:+.6f}"
            )
        field_status = metadata.field_status or lb_snapshot.get("field_status") or {}
        stale_fields = [k for k, v in field_status.items() if not v.get("ok")]
        if stale_fields:
            lines.append(f"- 取得失敗/未更新フィールド: {', '.join(stale_fields)}")
        lines.append("")

    lines.extend(["## 上位実験（MLflow 正本・観測事実）", ""])
    valid_top_runs = [run for run in top_runs if not getattr(run, "lb_rejected", False)]
    if valid_top_runs:
        for run in valid_top_runs:
            dur = f"{run.duration_seconds:.1f}s" if run.duration_seconds is not None else "unknown"
            sub = "testあり" if run.has_test_preds else "testなし"
            hyp = f" | 仮説: {run.hypothesis}" if run.hypothesis else ""
            lines.append(
                f"- `{run.experiment_id}`: {run.metric}={run.score:.6f} "
                f"({run.direction}, {dur}, {sub}){hyp}"
            )
    else:
        lines.append("- （完了済み実験なし）")

    if recent_runs:
        lines.extend(["", "## 最近の実験（改善なし含む・MLflow 正本）", ""])
        for run in recent_runs:
            lines.append(f"- `{run.experiment_id}`: {run.metric}={run.score:.6f}")

    if failed_events:
        lines.extend(["", "## 最近の失敗・中断イベント", ""])
        for ev in failed_events[-5:]:
            msg = str(ev.get("details", {}).get("message", ""))[:160]
            lines.append(f"- `{ev.get('experiment_id')}` status=`{ev.get('status')}` {msg}")
    lines.append("")
    return "\n".join(lines)


def refresh_status_md(paths: CompetitionPaths, *, top_n: int = 10) -> str:
    """Recompute and atomically write workspace/STATUS.md from factual sources."""
    metadata = load_competition_metadata(paths)
    state = load_pipeline_state(paths)
    statuses = latest_experiment_statuses(paths)
    top_runs: list[LoggedRun] = []
    recent_runs: list[LoggedRun] = []
    if paths.mlflow_db.is_file():
        direction = None
        version = None
        if paths.validation_file.is_file():
            contract = load_validation_contract(paths)
            direction = contract.direction
            version = contract.version
        tracker = MLflowTracker(paths)
        all_runs = tracker.list_runs(validation_version=version)
        recent_runs = all_runs[-5:] if all_runs else []
        valid_runs = [run for run in all_runs if not getattr(run, "lb_rejected", False)]
        if direction is not None:
            valid_runs.sort(key=lambda r: r.score, reverse=(direction == "maximize"))
        else:
            valid_runs.sort(key=lambda r: r.experiment_id)
        top_runs = valid_runs[:top_n]

    failed_events = [
        ev for ev in read_jsonl(paths.events_file) if ev.get("status") in {"FAILED", "INTERRUPTED"}
    ]
    content = render_status_md(
        metadata,
        state,
        statuses=statuses,
        top_runs=top_runs,
        recent_runs=recent_runs,
        failed_events=failed_events,
        lb_snapshot=_latest_lb_snapshot(paths),
    )
    atomic_write_text(paths.workspace / "STATUS.md", content)
    return content


def build_bounded_context(
    paths: CompetitionPaths,
    *,
    max_chars: int = DEFAULT_CONTEXT_CHAR_BUDGET,
    top_n: int = 10,
) -> str:
    """Build a bounded context snapshot for Strategist / memory summarization.

    Includes facts (STATUS, intel manifest) separately from AI summaries (KNOWLEDGE, STRATEGY).
    """
    refresh_status_md(paths, top_n=top_n)
    per_doc_limits = [
        ("STATUS.md (事実・MLflow正本・LB分析)", paths.workspace / "STATUS.md", 6_000),
        ("STRATEGY.md (前回方針)", paths.workspace / "STRATEGY.md", 4_000),
        ("HANDOFF.md (引き継ぎ)", paths.workspace / "HANDOFF.md", 3_000),
        ("KNOWLEDGE.md (AI整理済み知見)", paths.workspace / "KNOWLEDGE.md", 7_000),
        ("research/PUBLIC_INTEL.md (非信頼外部情報ダイジェスト)", paths.public_intel_file, 6_000),
        ("research/intel_manifest.json (出典メタデータ)", paths.intel_manifest_file, 1_500),
        ("TASK.md (概要・規約)", paths.workspace / "TASK.md", 8_000),
    ]
    sections: list[str] = []
    used = 0
    for title, doc_path, limit in per_doc_limits:
        if not doc_path.is_file() and doc_path in {
            paths.intel_manifest_file,
            paths.public_intel_file,
        }:
            continue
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


def dump_intel_summary(paths: CompetitionPaths) -> dict[str, Any] | None:
    if not paths.intel_manifest_file.is_file():
        return None
    return json.loads(paths.intel_manifest_file.read_text(encoding="utf-8"))
