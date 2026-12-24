from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from kaggle_agent.adapters.antigravity import AntigravityAdapter
from kaggle_agent.config import AppConfig, TestProfileConfig
from kaggle_agent.memory import build_bounded_context, save_checkpoint
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.strategy import generate_strategy_plan, update_knowledge_summary


def test_bounded_context_enforces_char_limit(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "ctx-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    (paths.workspace / "KNOWLEDGE.md").write_text("X" * 50_000, encoding="utf-8")
    ctx = build_bounded_context(paths, max_chars=5_000)
    assert len(ctx) <= 5_000
    assert "## STATUS.md" in ctx
    assert "## KNOWLEDGE.md" in ctx


def test_generate_strategy_plan_valid_and_over_budget_fallback(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "strat-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )

    def ok_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        plan = {
            "objective": "特徴量改善",
            "rationale": "誤差分析に基づき相互作用を追加する",
            "hypotheses": ["カテゴリ×数値の統計量"],
            "avoid": ["同一特徴の再試行"],
            "segment_minutes": 20,
            "submission_intent": "none",
            "evidence_refs": ["exp-00001"],
        }
        env = {"status": "SUCCESS", "response": json.dumps(plan), "structured_output": plan}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    plan, used_ai = generate_strategy_plan(
        paths,
        adapter=AntigravityAdapter(runner=ok_runner),
        model="gemini-4-hydrogen-low",
        max_segment_minutes=30,
        test_profile=TestProfileConfig(
            agy_model="gemini-4-hydrogen-low",
            agy_secondary_model="gemini-helium-low",
        ),
    )
    assert used_ai is True
    assert plan.objective == "特徴量改善"
    assert "特徴量改善" in (paths.workspace / "STRATEGY.md").read_text(encoding="utf-8")

    # Over-budget plan must be rejected and fall back to the previous valid plan.
    def over_budget_runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        plan = {
            "objective": "予算超過計画",
            "rationale": "長すぎる区間",
            "hypotheses": ["何か"],
            "avoid": [],
            "segment_minutes": 999,
            "submission_intent": "none",
            "evidence_refs": [],
        }
        env = {"status": "SUCCESS", "response": json.dumps(plan), "structured_output": plan}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    fb_plan, used_ai2 = generate_strategy_plan(
        paths,
        adapter=AntigravityAdapter(runner=over_budget_runner),
        model="gemini-4-hydrogen-low",
        max_segment_minutes=30,
        test_profile=TestProfileConfig(
            agy_model="gemini-4-hydrogen-low",
            agy_secondary_model="gemini-helium-low",
        ),
    )
    assert used_ai2 is False
    assert fb_plan.objective == "特徴量改善"


def test_update_knowledge_summary_and_checkpoint_commit(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "mem-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )

    def runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        md = (
            "## 確立した知見\n- `exp-00001`: ベースライン完了\n\n"
            "## データの特徴・評価上の注意点\n- 固定CVを使用\n\n"
            "## 失敗した手法・原因・再検討条件\n- なし\n\n"
            "## 有望な仮説\n- Ridge alpha 調整\n\n"
            "## 反証・訂正された知見\n- なし\n"
        )
        env = {"status": "SUCCESS", "response": md}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")

    updated = update_knowledge_summary(
        paths,
        adapter=AntigravityAdapter(runner=runner),
        model="gemini-4-hydrogen-low",
        test_profile=TestProfileConfig(
            agy_model="gemini-4-hydrogen-low",
            agy_secondary_model="gemini-helium-low",
        ),
    )
    assert updated is True
    commit = save_checkpoint(
        paths,
        last_action="テスト停止",
        stop_reason="unit_test",
        next_steps=["resume する"],
    )
    assert commit is not None
    assert "テスト停止" in (paths.workspace / "HANDOFF.md").read_text(encoding="utf-8")
