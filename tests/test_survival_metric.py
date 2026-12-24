"""Tests for Harrell's C-index survival metric, contract, and aux-table leakage isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.metrics import harrell_cindex
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.prepare import initialize_competition


def test_harrell_cindex_exact_definition() -> None:
    t = np.array([10.0, 20.0, 20.0, 30.0, 40.0])
    e = np.array([1, 1, 0, 1, 0])
    # Higher risk should correspond to shorter time.
    good_risk = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    bad_risk = -good_risk
    tied_risk = np.zeros(5)

    assert harrell_cindex(t, e, good_risk) == pytest.approx(1.0)
    assert harrell_cindex(t, e, bad_risk) == pytest.approx(0.0)
    assert harrell_cindex(t, e, tied_risk) == pytest.approx(0.5)

    # Equal-time events are excluded from permissible pairs.
    t_eq = np.array([10.0, 10.0, 20.0])
    e_eq = np.array([1, 1, 0])
    # Only permissible pairs: (0, 2) and (1, 2).
    assert harrell_cindex(t_eq, e_eq, np.array([0.1, 0.9, 0.5])) == pytest.approx(0.5)


def test_survival_contract_drops_both_targets_and_filters_aux_tables(tmp_path) -> None:
    paths, _, _ = initialize_competition(
        "surv-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    train_df = pd.DataFrame(
        {
            "USUBJID": [f"p{i}" for i in range(10)],
            "x": [float(i) for i in range(10)],
            "PROGRESS": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "PROGRESSDAY": [100 + i * 20 for i in range(10)],
        }
    )
    train_df.to_csv(paths.data / "train.csv", index=False)
    (paths.data / "train").mkdir(exist_ok=True)
    pd.DataFrame(
        {
            "USUBJID": [f"p{i}" for i in range(10)],
            "HR": [60.0 + i for i in range(10)],
        }
    ).to_csv(paths.data / "train" / "VS.csv", index=False)
    build_data_manifest(paths)

    contract = create_validation_contract(
        paths,
        task_type="survival",
        target="PROGRESSDAY",
        event_column="PROGRESS",
        id_columns=["USUBJID"],
        metric="harrell_cindex",
        n_splits=2,
    )
    assert contract.cv_strategy == "stratified_kfold"
    assert contract.direction == "maximize"

    script = paths.src_dir / "surv.py"
    script.write_text(
        """import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
tr = pd.read_csv(spec["train_path"])
va = pd.read_csv(spec["valid_features_path"])
assert "PROGRESSDAY" not in va.columns
assert "PROGRESS" not in va.columns
# Verify aux table contains ONLY IDs belonging to that split!
tr_aux = pd.read_csv(Path(spec["train_aux_dir"]) / "VS.csv")
va_aux = pd.read_csv(Path(spec["valid_aux_dir"]) / "VS.csv")
assert set(tr_aux["USUBJID"]).isdisjoint(set(va_aux["USUBJID"]))
assert set(va_aux["USUBJID"]) == set(va["USUBJID"])
out = va[["USUBJID"]].copy()
out[spec["prediction_column"]] = -va["x"]
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )
    ev = LocalEvaluator(paths, allow_unisolated_eval=True)
    res = ev.run_experiment(script)
    assert res.metric == "harrell_cindex"
    assert res.score == pytest.approx(1.0)
