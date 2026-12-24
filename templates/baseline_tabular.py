#!/usr/bin/env python3
"""Minimal tabular baseline conforming to the kaggle-agent fold_spec contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(features: pd.DataFrame, task_type: str, seed: int) -> Pipeline:
    numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in features.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    if task_type == "regression":
        estimator = Ridge(alpha=1.0)
    else:
        estimator = LogisticRegression(max_iter=1000, random_state=seed)
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-spec", required=True, type=Path)
    args = parser.parse_args()

    spec = json.loads(args.fold_spec.read_text(encoding="utf-8"))
    target = spec["target"]
    id_columns = spec["id_columns"]
    pred_col = spec["prediction_column"]
    task_type = spec["task_type"]
    metric = spec["metric"]
    seed = int(spec["seed"])

    train_df = pd.read_csv(spec["train_path"])
    valid_df = pd.read_csv(spec["valid_features_path"])

    feature_cols = [c for c in train_df.columns if c not in {*id_columns, target}]
    x_train = train_df[feature_cols]
    y_train = train_df[target]
    x_valid = valid_df[feature_cols]

    model = build_pipeline(x_train, task_type, seed)
    if task_type == "regression" and metric == "rmse_log_price":
        y_fit = np.log1p(np.clip(y_train.to_numpy(dtype=np.float64), 0.0, None))
        model.fit(x_train, y_fit)
        valid_pred = np.clip(np.expm1(model.predict(x_valid)), 0.0, None)
    elif task_type == "binary" and metric in {"log_loss", "roc_auc"}:
        model.fit(x_train, y_train)
        valid_pred = model.predict_proba(x_valid)[:, 1]
    else:
        model.fit(x_train, y_train)
        valid_pred = model.predict(x_valid)

    out_valid = valid_df[id_columns].copy()
    out_valid[pred_col] = valid_pred
    Path(spec["prediction_output_path"]).parent.mkdir(parents=True, exist_ok=True)
    out_valid.to_csv(spec["prediction_output_path"], index=False)

    if spec.get("test_path") and spec.get("test_prediction_output_path"):
        test_df = pd.read_csv(spec["test_path"])
        x_test = test_df[feature_cols]
        if task_type == "regression" and metric == "rmse_log_price":
            test_pred = np.clip(np.expm1(model.predict(x_test)), 0.0, None)
        elif task_type == "binary" and metric in {"log_loss", "roc_auc"}:
            test_pred = model.predict_proba(x_test)[:, 1]
        else:
            test_pred = model.predict(x_test)
        out_test = test_df[id_columns].copy()
        out_test[pred_col] = test_pred
        out_test.to_csv(spec["test_prediction_output_path"], index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
