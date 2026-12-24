"""Human-readable Japanese competition report generation from factual state and MLflow."""

from __future__ import annotations

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.evaluation.contract import load_validation_contract
from kaggle_agent.state import (
    CompetitionPaths,
    latest_experiment_statuses,
    load_competition_metadata,
    load_pipeline_state,
    read_jsonl,
)


def generate_report_md(paths: CompetitionPaths, *, top_n: int = 10) -> str:
    """Build a Markdown summary report from MLflow runs, state, and submission history."""
    meta = load_competition_metadata(paths)
    state = load_pipeline_state(paths)
    statuses = latest_experiment_statuses(paths)
    submissions = read_jsonl(paths.submissions_file)

    direction = None
    metric = state.best_metric or "unknown"
    if paths.validation_file.is_file():
        contract = load_validation_contract(paths)
        direction = contract.direction
        metric = contract.metric

    top_runs = (
        MLflowTracker(paths).list_runs(direction=direction, top=top_n)
        if paths.mlflow_db.is_file()
        else []
    )
    committed = sum(1 for s in statuses.values() if s == "COMMITTED")
    failed = sum(1 for s in statuses.values() if s == "FAILED")
    interrupted = sum(1 for s in statuses.values() if s == "INTERRUPTED")

    best_line = (
        f"`{state.best_experiment_id}` ({metric}: `{state.best_score:.6f}`, {state.best_direction})"
        if state.best_experiment_id and state.best_score is not None
        else "なし"
    )
    quota = (
        str(meta.num_allowed_submissions_now)
        if meta.num_allowed_submissions_now is not None
        else "unknown"
    )
    lines = [
        f"# レポート: {meta.slug}",
        "",
        "## サマリー",
        "",
        f"- フェーズ: `{state.phase}`",
        f"- 最高 CV: {best_line}",
        f"- 実験件数: 合計 {len(statuses)} / 完了 {committed} / 失敗 {failed} / 中断 {interrupted}",
        f"- 締切: {meta.deadline or 'unknown'}",
        f"- 参加チーム数: {meta.team_count if meta.team_count is not None else 'unknown'}",
        f"- 最新順位 (Public LB): {meta.user_rank if meta.user_rank else 'unknown'}",
        f"- Public LB 最高スコア: {meta.top_lb_score or 'unknown'}",
        f"- 残り提出可能回数: {quota}",
        f"- 前回停止理由: {state.last_stop_reason or 'なし'}",
        f"- 所有 Colab セッション: {state.owned_colab_session or 'なし'}",
        "",
        "## 上位実験（MLflow）",
        "",
    ]
    if top_runs:
        lines.append("| 実験 ID | 指標 | スコア | 方向 | 実行時間 | Git Commit |")
        lines.append("|---|---|---:|---|---:|---|")
        for r in top_runs:
            dur = f"{r.duration_seconds:.1f}s" if r.duration_seconds is not None else "-"
            commit = f"`{r.git_commit[:7]}`" if r.git_commit else "-"
            lines.append(
                f"| `{r.experiment_id}` | {r.metric} | {r.score:.6f} "
                f"| {r.direction} | {dur} | {commit} |"
            )
    else:
        lines.append("- （完了済み実験なし）")

    lines.extend(["", "## 提出履歴（最新 10 件）", ""])
    if submissions:
        for row in submissions[-10:]:
            lines.append(
                f"- `{row.get('experiment_id')}` status=`{row.get('status')}` "
                f"sha256=`{str(row.get('candidate_sha256', ''))[:12]}` "
                f"public_score=`{row.get('public_score', '-')}`"
            )
    else:
        lines.append("- （提出履歴なし）")
    lines.append("")
    return "\n".join(lines)
