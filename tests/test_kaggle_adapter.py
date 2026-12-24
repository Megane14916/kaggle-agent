from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError, KaggleRulesNotAcceptedError


class FakeRunner:
    def __init__(self, responses: dict[tuple[str, ...], subprocess.CompletedProcess[str]]) -> None:
        self.responses = responses
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        key = tuple(argv)
        if key not in self.responses:
            raise AssertionError(f"Unexpected argv: {argv}")
        return self.responses[key]


def _ok(argv: list[str], stdout: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def _err(argv: list[str], stderr: str, code: int = 1) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, code, stdout="", stderr=stderr)


def test_find_competition_pages_files_and_download(tmp_path: Path) -> None:
    slug = "house-prices-advanced-regression-techniques"
    responses = {
        ("kaggle", "competitions", "list", "--search", slug, "--format", "json"): _ok(
            [],
            json.dumps(
                [
                    {
                        "ref": f"https://www.kaggle.com/competitions/{slug}-other",
                        "teamCount": 5,
                    },
                    {
                        "ref": f"https://www.kaggle.com/competitions/{slug}",
                        "category": "Getting Started",
                        "reward": "Knowledge",
                        "teamCount": 4321,
                        "userHasEntered": True,
                        "userRank": 0,
                    },
                ]
            ),
        ),
        ("kaggle", "competitions", "pages", slug, "--format", "json"): _ok(
            [],
            json.dumps([{"name": "Description"}, {"name": "Evaluation"}]),
        ),
        (
            "kaggle",
            "competitions",
            "pages",
            slug,
            "--page-name",
            "Evaluation",
            "--content",
            "--format",
            "json",
        ): _ok([], json.dumps([{"name": "Evaluation", "content": "RMSE on log price"}])),
        ("kaggle", "competitions", "files", slug, "--page-size", "200", "--format", "json"): _ok(
            [],
            json.dumps([{"name": "train.csv", "size": 100}]),
        ),
        ("kaggle", "competitions", "download", slug, "-p", str(tmp_path), "--unzip"): _ok([], ""),
    }
    runner = FakeRunner(responses)
    adapter = KaggleAdapter(runner=runner)

    info = adapter.find_competition(f"https://www.kaggle.com/competitions/{slug}")
    assert info is not None
    assert info["teamCount"] == 4321
    assert adapter.list_pages(slug) == ["Description", "Evaluation"]
    assert adapter.fetch_page(slug, "Evaluation") == "RMSE on log price"
    assert adapter.list_files(slug) == [{"name": "train.csv", "size": 100}]
    adapter.download_data(slug, tmp_path, unzip=True)
    assert len(runner.calls) == 5


def test_rules_not_accepted_raises_specific_error(tmp_path: Path) -> None:
    slug = "private-comp"
    runner = FakeRunner(
        {
            ("kaggle", "competitions", "download", slug, "-p", str(tmp_path), "--unzip"): _err(
                [], "403 Forbidden - You must accept this competition's rules"
            )
        }
    )
    adapter = KaggleAdapter(runner=runner)
    with pytest.raises(KaggleRulesNotAcceptedError):
        adapter.download_data(slug, tmp_path)


def test_invalid_json_raises_cli_error() -> None:
    runner = FakeRunner(
        {("kaggle", "competitions", "pages", "demo", "--format", "json"): _ok([], "not-json")}
    )
    adapter = KaggleAdapter(runner=runner)
    with pytest.raises(KaggleCliError):
        adapter.list_pages("demo")
