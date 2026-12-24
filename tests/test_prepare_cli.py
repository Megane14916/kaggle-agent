from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from kaggle_agent.cli import app

runner = CliRunner()


def test_cli_init_contract_evaluate_status_experiments(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[paths]\ncompetitions_dir = "competitions"\n', encoding="utf-8")

    init_res = runner.invoke(
        app,
        [
            "init",
            "https://www.kaggle.com/competitions/cli-demo",
            "--skip-download",
            "--skip-metadata",
            "--config",
            str(cfg_path),
        ],
    )
    assert init_res.exit_code == 0, init_res.stdout
    init_data = json.loads(init_res.stdout)
    assert init_data["slug"] == "cli-demo"

    # Re-running init must fail without wiping existing data.
    dup_res = runner.invoke(
        app,
        ["init", "cli-demo", "--skip-download", "--skip-metadata", "--config", str(cfg_path)],
    )
    assert dup_res.exit_code == 1

    # Write dummy tabular dataset and build validation contract.
    data_dir = tmp_path / "competitions" / "cli-demo" / "data"
    rng = np.random.default_rng(0)
    pd.DataFrame(
        {
            "Id": np.arange(1, 31),
            "x": rng.normal(size=30),
            "y": rng.uniform(10, 100, size=30),
        }
    ).to_csv(data_dir / "train.csv", index=False)
    from kaggle_agent.evaluation.contract import build_data_manifest
    from kaggle_agent.state import CompetitionPaths

    build_data_manifest(CompetitionPaths.for_slug(tmp_path / "competitions", "cli-demo"))

    contract_res = runner.invoke(
        app,
        [
            "contract",
            "cli-demo",
            "--task-type",
            "regression",
            "--target",
            "y",
            "--id-column",
            "Id",
            "--metric",
            "rmse",
            "--n-splits",
            "3",
            "--config",
            str(cfg_path),
        ],
    )
    assert contract_res.exit_code == 0, contract_res.stdout

    baseline = tmp_path / "competitions" / "cli-demo" / "workspace" / "src" / "baseline.py"
    eval_res = runner.invoke(
        app,
        [
            "evaluate",
            "cli-demo",
            "--script",
            str(baseline),
            "--hypothesis",
            "cli smoke baseline",
            "--config",
            str(cfg_path),
        ],
    )
    assert eval_res.exit_code == 0, eval_res.stdout
    eval_data = json.loads(eval_res.stdout)
    assert eval_data["experiment_id"] == "exp-00001"
    assert eval_data["status"] == "evaluated"

    status_res = runner.invoke(app, ["status", "cli-demo", "--config", str(cfg_path)])
    assert status_res.exit_code == 0, status_res.stdout
    status_data = json.loads(status_res.stdout)
    assert status_data["best_experiment_id"] == "exp-00001"
    assert status_data["experiment_counts"]["committed"] == 1

    exp_res = runner.invoke(
        app, ["experiments", "cli-demo", "--top", "5", "--config", str(cfg_path)]
    )
    assert exp_res.exit_code == 0, exp_res.stdout
    exp_list = json.loads(exp_res.stdout)
    assert len(exp_list) == 1
    assert exp_list[0]["experiment_id"] == "exp-00001"
