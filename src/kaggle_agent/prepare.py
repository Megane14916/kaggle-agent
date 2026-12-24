"""Competition workspace initialization and preparation."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_agent.adapters.kaggle import KaggleAdapter
from kaggle_agent.config import AppConfig, normalize_slug
from kaggle_agent.evaluation.contract import (
    ValidationContract,
    build_data_manifest,
    create_validation_contract,
)
from kaggle_agent.evaluation.metrics import TaskType
from kaggle_agent.state import (
    CompetitionMetadata,
    CompetitionPaths,
    PipelineState,
    atomic_write_text,
    competition_lock,
    record_event,
    save_competition_metadata,
    save_pipeline_state,
    utc_now_iso,
)

WORKSPACE_GITIGNORE = """# Never commit data, tracking DBs, artifacts, or credentials
data/
../data/
../tracking/
../trusted/
.env
.env.*
*.key
kaggle.json
__pycache__/
*.py[cod]
"""


class CompetitionAlreadyInitializedError(FileExistsError):
    """Raised when `init` is invoked on a competition directory that already exists."""


@dataclass(frozen=True)
class ContractOptions:
    task_type: TaskType
    target: str
    id_columns: list[str]
    metric: str
    n_splits: int = 5
    seed: int = 42
    train_file: str = "train.csv"
    test_file: str | None = "test.csv"
    sample_submission_file: str | None = "sample_submission.csv"


def _find_templates_dir() -> Path:
    # Editable/repo checkout: <repo>/src/kaggle_agent/prepare.py -> <repo>/templates
    repo_candidate = Path(__file__).resolve().parents[2] / "templates"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "templates"
    if cwd_candidate.is_dir():
        return cwd_candidate
    raise FileNotFoundError("Could not locate templates/ directory.")


def _pick_page_name(page_names: list[str], target: str) -> str | None:
    target_lower = target.lower()
    for name in page_names:
        if name.lower() == target_lower:
            return name
    return None


def _render_task_md(metadata: CompetitionMetadata, page_sections: dict[str, str]) -> str:
    lines = [
        f"# TASK: {metadata.slug}",
        "",
        "## 基本情報",
        "",
        f"- URL: {metadata.ref or 'unknown'}",
        f"- カテゴリ: {metadata.category or 'unknown'}",
        f"- 報酬: {metadata.reward or 'unknown'}",
        f"- 締切: {metadata.deadline or 'unknown'}",
        f"- 参加チーム数: {metadata.team_count if metadata.team_count is not None else 'unknown'}",
        f"- 規約参加済み: "
        f"{metadata.user_has_entered if metadata.user_has_entered is not None else 'unknown'}",
        f"- 取得日時 (UTC): {metadata.fetched_at}",
        "",
        "## ファイル一覧",
        "",
    ]
    if metadata.files:
        for f in metadata.files:
            lines.append(f"- `{f.get('name', 'unknown')}` ({f.get('size', 'unknown')} bytes)")
    else:
        lines.append("- （未取得）")

    for title, content in page_sections.items():
        if content.strip():
            lines.extend(["", f"## {title}", "", content.strip()])
    lines.append("")
    return "\n".join(lines)


def _render_status_md(metadata: CompetitionMetadata, state: PipelineState) -> str:
    best_line = (
        f"{state.best_experiment_id} "
        f"({state.best_metric}: {state.best_score:.6f}, {state.best_direction})"
        if state.best_experiment_id and state.best_score is not None
        else "なし"
    )
    return "\n".join(
        [
            f"# STATUS: {metadata.slug}",
            "",
            f"- フェーズ: {state.phase}",
            f"- 最高 CV: {best_line}",
            f"- 次回実験番号: exp-{state.next_experiment_seq:05d}",
            f"- 最新順位 (Public LB): {metadata.user_rank if metadata.user_rank else 'unknown'}",
            f"- 更新日時 (UTC): {state.updated_at}",
            "",
        ]
    )


def _init_workspace_git(workspace: Path) -> None:
    if (workspace / ".git").exists():
        return
    subprocess.run(["git", "-C", str(workspace), "init", "-q"], check=False, capture_output=True)
    atomic_write_text(workspace / ".gitignore", WORKSPACE_GITIGNORE)


def initialize_competition(
    slug_or_url: str,
    *,
    config: AppConfig,
    base_dir: Path | None = None,
    kaggle: KaggleAdapter | None = None,
    download_data: bool = True,
    fetch_metadata: bool = True,
    contract_options: ContractOptions | None = None,
) -> tuple[CompetitionPaths, CompetitionMetadata, ValidationContract | None]:
    """Initialize a competition workspace, metadata, data, git repo, and optional CV contract."""
    slug = normalize_slug(slug_or_url)
    competitions_dir = config.resolve_competitions_dir(base_dir)
    paths = CompetitionPaths.for_slug(competitions_dir, slug)

    if paths.pipeline_file.exists():
        raise CompetitionAlreadyInitializedError(
            f"Competition {slug!r} is already initialized at {paths.root}. "
            "Existing data and history were preserved."
        )

    # Allow safe retry if a previous initialization failed partway before writing pipeline.json.
    paths.ensure_dirs()
    with competition_lock(paths):
        metadata = CompetitionMetadata(slug=slug, fetched_at=utc_now_iso())
        page_sections: dict[str, str] = {}

        if fetch_metadata or download_data:
            adapter = kaggle or KaggleAdapter()
            adapter.ensure_available()

            if fetch_metadata:
                info = adapter.find_competition(slug)
                if info is not None:
                    metadata.ref = info.get("ref")
                    metadata.category = info.get("category")
                    metadata.reward = info.get("reward")
                    metadata.deadline = info.get("deadline")
                    team_count = info.get("teamCount")
                    metadata.team_count = int(team_count) if isinstance(team_count, int) else None
                    entered = info.get("userHasEntered")
                    metadata.user_has_entered = bool(entered) if isinstance(entered, bool) else None
                    rank = info.get("userRank")
                    metadata.user_rank = int(rank) if isinstance(rank, int) else None

                page_names = adapter.list_pages(slug)
                metadata.pages = page_names
                for key in ("description", "evaluation", "rules", "data-description"):
                    actual_name = _pick_page_name(page_names, key)
                    if actual_name is not None:
                        content = adapter.fetch_page(slug, actual_name)
                        page_sections[actual_name] = content
                        atomic_write_text(
                            paths.research_dir / f"page_{key}.txt",
                            content,
                        )
                metadata.files = adapter.list_files(slug)

            if download_data:
                already_present = any(p.is_file() for p in paths.data.iterdir())
                if not already_present:
                    adapter.download_data(slug, paths.data, unzip=True)

        # Build data manifest (hashes empty list if data wasn't downloaded yet).
        build_data_manifest(paths)

        # Populate workspace templates.
        templates_dir = _find_templates_dir()
        for tmpl_name in ("AGENTS.md", "KNOWLEDGE.md", "STRATEGY.md", "HANDOFF.md"):
            shutil.copyfile(templates_dir / tmpl_name, paths.workspace / tmpl_name)
        shutil.copyfile(
            templates_dir / "baseline_tabular.py",
            paths.src_dir / "baseline.py",
        )
        atomic_write_text(paths.workspace / "TASK.md", _render_task_md(metadata, page_sections))

        contract: ValidationContract | None = None
        phase = "INITIALIZED"
        if contract_options is not None:
            contract = create_validation_contract(
                paths,
                task_type=contract_options.task_type,
                target=contract_options.target,
                id_columns=contract_options.id_columns,
                metric=contract_options.metric,
                n_splits=contract_options.n_splits,
                seed=contract_options.seed,
                train_file=contract_options.train_file,
                test_file=contract_options.test_file,
                sample_submission_file=contract_options.sample_submission_file,
            )
            phase = "PREPARED"

        state = PipelineState(slug=slug, phase=phase)  # type: ignore[arg-type]
        save_competition_metadata(paths, metadata)
        save_pipeline_state(paths, state)
        atomic_write_text(paths.workspace / "STATUS.md", _render_status_md(metadata, state))
        _init_workspace_git(paths.workspace)

        details: dict[str, Any] = {
            "download_data": download_data,
            "fetch_metadata": fetch_metadata,
            "file_count": len(metadata.files),
        }
        if contract is not None:
            details["validation_version"] = contract.version
            details["metric"] = contract.metric
        record_event(paths, "competition.initialized", details=details)
        return paths, metadata, contract
