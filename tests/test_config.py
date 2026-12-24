from __future__ import annotations

from pathlib import Path

import pytest

from kaggle_agent.config import load_config, normalize_slug


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "house-prices-advanced-regression-techniques",
            "house-prices-advanced-regression-techniques",
        ),
        (
            "  House-Prices-Advanced-Regression-Techniques/  ",
            "house-prices-advanced-regression-techniques",
        ),
        (
            "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques",
            "house-prices-advanced-regression-techniques",
        ),
        (
            "https://kaggle.com/competitions/titanic/overview?tab=rules",
            "titanic",
        ),
        (
            "kaggle.com/competitions/spaceship-titanic/data",
            "spaceship-titanic",
        ),
    ],
)
def test_normalize_slug_valid(raw: str, expected: str) -> None:
    assert normalize_slug(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "../evil",
        "foo/bar",
        "https://evil.example.com/competitions/titanic",
        "https://www.kaggle.com/datasets/owner/name",
        "titanic; rm -rf /",
        "invalid_slug_underscore",
    ],
)
def test_normalize_slug_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_slug(raw)


def test_load_repo_config() -> None:
    cfg = load_config(Path("config.toml"))
    assert cfg.profiles.test.allow_model_fallback is False
    assert cfg.profiles.test.max_agent_invocations == 6
    assert cfg.submission.auto_submit is False
    assert cfg.hma.mode == "fixed_k"
