from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kaggle_agent.evaluation.contract import (
    PredictionValidationError,
    build_data_manifest,
    create_validation_contract,
    validate_prediction_df,
    verify_contract_integrity,
)
from kaggle_agent.state import CompetitionPaths


def _make_regression_comp(tmp_path: Path) -> tuple[CompetitionPaths, pd.DataFrame]:
    paths = CompetitionPaths.for_slug(tmp_path, "reg-demo")
    paths.ensure_dirs()
    train_df = pd.DataFrame(
        {
            "Id": [10, 20, 30, 40, 50, 60],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "SalePrice": [100.0, 150.0, 200.0, 250.0, 300.0, 350.0],
        }
    )
    train_df.to_csv(paths.data / "train.csv", index=False)
    build_data_manifest(paths)
    return paths, train_df


def test_create_contract_and_verify_integrity(tmp_path: Path) -> None:
    paths, _ = _make_regression_comp(tmp_path)
    contract = create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=3,
        seed=42,
    )
    assert contract.direction == "minimize"
    verify_contract_integrity(paths, contract)

    # Tampering with folds.parquet must be detected.
    folds_df = pd.read_parquet(paths.folds_file)
    folds_df["fold"] = 0
    folds_df.to_parquet(paths.folds_file, index=False)
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_contract_integrity(paths, contract)


def test_validate_prediction_df_rejects_invalid_cases(tmp_path: Path) -> None:
    paths, train_df = _make_regression_comp(tmp_path)
    contract = create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=3,
    )
    expected = train_df[["Id"]]

    valid = pd.DataFrame({"Id": train_df["Id"], "pred": [100.0] * 6})
    arr = validate_prediction_df(valid, expected, contract)
    assert arr.shape == (6,)

    # Missing column
    with pytest.raises(PredictionValidationError, match="missing required columns"):
        validate_prediction_df(pd.DataFrame({"Id": train_df["Id"]}), expected, contract)

    # Row count mismatch
    with pytest.raises(PredictionValidationError, match="row count mismatch"):
        validate_prediction_df(valid.iloc[:5], expected, contract)

    # Wrong order
    reordered = valid.iloc[::-1].reset_index(drop=True)
    with pytest.raises(PredictionValidationError, match="order"):
        validate_prediction_df(reordered, expected, contract)

    # Duplicate ID
    dup = valid.copy()
    dup.loc[5, "Id"] = 10
    with pytest.raises(PredictionValidationError, match="duplicate"):
        validate_prediction_df(dup, expected, contract)

    # NaN prediction
    nan_df = valid.copy()
    nan_df.loc[0, "pred"] = np.nan
    with pytest.raises(PredictionValidationError, match="missing"):
        validate_prediction_df(nan_df, expected, contract)

    # Inf prediction
    inf_df = valid.copy()
    inf_df.loc[0, "pred"] = np.inf
    with pytest.raises(PredictionValidationError, match="NaN or Inf"):
        validate_prediction_df(inf_df, expected, contract)

    # Non-numeric prediction
    str_df = pd.DataFrame({"Id": train_df["Id"], "pred": ["abc"] * 6})
    with pytest.raises(PredictionValidationError, match="not numeric"):
        validate_prediction_df(str_df, expected, contract)

    # Negative prediction for rmse_log_price
    neg_df = valid.copy()
    neg_df.loc[2, "pred"] = -1.0
    with pytest.raises(PredictionValidationError, match="non-negative"):
        validate_prediction_df(neg_df, expected, contract)


def test_validate_probability_range_for_binary(tmp_path: Path) -> None:
    paths = CompetitionPaths.for_slug(tmp_path, "bin-demo")
    paths.ensure_dirs()
    train_df = pd.DataFrame(
        {
            "Id": [1, 2, 3, 4, 5, 6],
            "x": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
            "target": [0, 0, 0, 1, 1, 1],
        }
    )
    train_df.to_csv(paths.data / "train.csv", index=False)
    contract = create_validation_contract(
        paths,
        task_type="binary",
        target="target",
        id_columns=["Id"],
        metric="roc_auc",
        n_splits=3,
    )
    bad = pd.DataFrame({"Id": train_df["Id"], "pred": [0.1, 0.2, 0.3, 0.4, 0.5, 1.2]})
    with pytest.raises(PredictionValidationError, match=r"\[0, 1\]"):
        validate_prediction_df(bad, train_df[["Id"]], contract)
