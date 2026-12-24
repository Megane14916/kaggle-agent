from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import PredictionValidationError
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import latest_experiment_statuses, load_pipeline_state


def _write_dummy_regression(data_dir: Path) -> None:
    rng = np.random.default_rng(7)
    n_train, n_test = 60, 15
    x1 = rng.normal(size=n_train)
    cat = rng.choice(["A", "B", "C"], size=n_train)
    price = np.exp(
        10.0 + 0.3 * x1 + np.where(cat == "B", 0.2, 0.0) + rng.normal(scale=0.1, size=n_train)
    )
    pd.DataFrame(
        {"Id": np.arange(1, n_train + 1), "x1": x1, "cat": cat, "SalePrice": price}
    ).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(
        {
            "Id": np.arange(1001, 1001 + n_test),
            "x1": rng.normal(size=n_test),
            "cat": rng.choice(["A", "B", "C"], size=n_test),
        }
    ).to_csv(data_dir / "test.csv", index=False)


def _write_dummy_binary(data_dir: Path) -> None:
    rng = np.random.default_rng(11)
    n_train = 60
    x1 = rng.normal(size=n_train)
    prob = 1.0 / (1.0 + np.exp(-2.0 * x1))
    y = rng.binomial(1, prob)
    pd.DataFrame({"Id": np.arange(1, n_train + 1), "x1": x1, "target": y}).to_csv(
        data_dir / "train.csv", index=False
    )


def test_local_evaluator_regression_and_mlflow(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths, _, contract = initialize_competition(
        "dummy-reg",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    assert contract is None
    _write_dummy_regression(paths.data)
    # Re-initialize manifest + contract on dummy data.
    from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract

    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=3,
        seed=42,
    )

    evaluator = LocalEvaluator(paths)
    result = evaluator.run_experiment(
        paths.src_dir / "baseline.py",
        params={"model": "ridge"},
        hypothesis="Initial linear baseline",
    )
    assert result.experiment_id == "exp-00001"
    assert result.status == "evaluated"
    assert result.metric == "rmse_log_price"
    assert result.direction == "minimize"
    assert len(result.fold_scores) == 3
    assert np.isfinite(result.score)

    eval_dir = paths.sessions / "evaluations" / result.experiment_id
    oof = pd.read_csv(eval_dir / "oof.csv")
    assert list(oof.columns) == ["Id", "pred"]
    assert len(oof) == 60
    test_preds = pd.read_csv(eval_dir / "test_preds.csv")
    assert len(test_preds) == 15

    tracker = MLflowTracker(paths)
    runs = tracker.list_runs(direction="minimize", top=5)
    assert len(runs) == 1
    assert runs[0].experiment_id == "exp-00001"
    assert tracker.find_run_by_experiment_id("exp-00001") == result.mlflow_run_id

    state = load_pipeline_state(paths)
    assert state.best_experiment_id == "exp-00001"
    assert latest_experiment_statuses(paths)["exp-00001"] == "COMMITTED"


def test_local_evaluator_binary_classification(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths, _, _ = initialize_competition(
        "dummy-bin",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    _write_dummy_binary(paths.data)
    from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract

    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="binary",
        target="target",
        id_columns=["Id"],
        metric="roc_auc",
        n_splits=3,
        seed=42,
    )

    result = LocalEvaluator(paths).run_experiment(paths.src_dir / "baseline.py")
    assert result.metric == "roc_auc"
    assert result.direction == "maximize"
    assert 0.5 < result.score <= 1.0


def test_local_evaluator_rejects_bad_predictions_and_records_failure(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths, _, _ = initialize_competition(
        "dummy-bad",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    _write_dummy_regression(paths.data)
    from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract

    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=3,
    )

    bad_script = paths.src_dir / "bad.py"
    bad_script.write_text(
        """import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
valid = pd.read_csv(spec["valid_features_path"])
out = valid[spec["id_columns"]].copy()
out[spec["prediction_column"]] = float("nan")
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )

    with pytest.raises(PredictionValidationError):
        LocalEvaluator(paths).run_experiment(bad_script)

    assert latest_experiment_statuses(paths)["exp-00001"] == "FAILED"
    assert load_pipeline_state(paths).best_experiment_id is None


def test_local_evaluator_does_not_leak_target_to_valid_features(tmp_path: Path) -> None:
    cfg = AppConfig()
    paths, _, _ = initialize_competition(
        "dummy-leak",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    _write_dummy_regression(paths.data)
    from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract

    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=3,
    )

    spy_script = paths.src_dir / "spy.py"
    spy_script.write_text(
        """import argparse, json, sys
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
valid = pd.read_csv(spec["valid_features_path"])
if spec["target"] in valid.columns:
    sys.exit("TARGET LEAKED!")
out = valid[spec["id_columns"]].copy()
out[spec["prediction_column"]] = 100.0
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )

    res = LocalEvaluator(paths).run_experiment(spy_script)
    assert res.status == "evaluated"


def test_initialize_competition_refuses_overwrite(tmp_path: Path) -> None:
    cfg = AppConfig()
    initialize_competition(
        "dup-comp",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    with pytest.raises(FileExistsError):
        initialize_competition(
            "dup-comp",
            config=cfg,
            base_dir=tmp_path,
            download_data=False,
            fetch_metadata=False,
        )
