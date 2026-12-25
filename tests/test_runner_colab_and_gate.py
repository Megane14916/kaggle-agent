from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.runner import LocalEvaluator
from kaggle_agent.prepare import initialize_competition


class FakeColabAdapter:
    """Reuses a single mock session and records sync/fold calls."""

    def __init__(self) -> None:
        self.sync_calls: list[str] = []
        self.fold_calls: list[tuple[str, int]] = []
        self._synced_keys: set[str] = set()

    def ensure_data_synced(
        self,
        session_name: str,
        paths: Any,
        data_manifest_sha256: str,
        files_to_sync: list[tuple[Path, str]],
        *,
        timeout_seconds: float | None = None,
    ) -> bool:
        self.sync_calls.append(session_name)
        if data_manifest_sha256 in self._synced_keys:
            return False
        self._synced_keys.add(data_manifest_sha256)
        return True

    def execute_remote_fold(
        self,
        session_name: str,
        *,
        slug: str,
        exp_id: str,
        fold_idx: int,
        script_path: Path,
        remote_train_csv: str | None = None,
        remote_folds_parquet: str | None = None,
        remote_test_csv: str | None,
        spec_template: dict[str, Any],
        local_valid_pred_out: Path,
        local_test_pred_out: Path | None,
        timeout_seconds: float,
        source_bundle_path: Path | None = None,
        local_fold_train_csv: Path | None = None,
        local_fold_valid_features_csv: Path | None = None,
        local_env_out: Path | None = None,
        aux_bundle_path: Path | None = None,
    ) -> None:
        self.fold_calls.append((session_name, fold_idx))
        # Verify validation target column is NEVER uploaded in per-fold valid_features.csv!
        assert local_fold_train_csv is not None and local_fold_train_csv.is_file()
        assert local_fold_valid_features_csv is not None and local_fold_valid_features_csv.is_file()
        vdf = pd.read_csv(local_fold_valid_features_csv)
        assert spec_template["target"] not in vdf.columns
        if local_env_out is not None:
            local_env_out.write_text(
                '{"backend": "colab", "python": "3.12.0", "gpu": "T4", "packages": {}}',
                encoding="utf-8",
            )
        out = vdf[spec_template["id_columns"]].copy()
        out[spec_template["prediction_column"]] = 100.0 + fold_idx
        out.to_csv(local_valid_pred_out, index=False)


paths_global_train: dict[str, Path] = {}
paths_global_folds: dict[str, Path] = {}


def test_colab_backend_reuses_runtime_and_skips_reupload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig()
    paths, _, _ = initialize_competition(
        "colab-reuse-demo",
        config=cfg,
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    pd.DataFrame(
        {
            "Id": [1, 2, 3, 4, 5, 6],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [100.0, 102.0, 101.0, 103.0, 104.0, 105.0],
        }
    ).to_csv(paths.data / "train.csv", index=False)
    pd.DataFrame({"Id": [101, 102], "x": [7.0, 8.0]}).to_csv(
        paths.data / "test.csv", index=False
    )
    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=3,
    )
    paths_global_train[paths.slug] = paths.data / "train.csv"
    paths_global_folds[paths.slug] = paths.folds_file

    gate_calls: list[Path] = []
    monkeypatch.setattr(
        "kaggle_agent.evaluation.runner.submit_to_gate_route",
        lambda route, artifact: gate_calls.append(artifact) or {"submission_id": "sub-00001"},
    )

    fake_colab = FakeColabAdapter()
    evaluator = LocalEvaluator(
        paths,
        colab_adapter=fake_colab,  # type: ignore[arg-type]
        colab_session="ka-reused-vm",
    )
    r1 = evaluator.run_experiment(
        paths.src_dir / "baseline.py",
        gate_route_path=tmp_path / "route.json",
    )
    r2 = evaluator.run_experiment(
        paths.src_dir / "baseline.py",
        gate_route_path=tmp_path / "route.json",
        allow_duplicate=True,
    )

    assert r1.backend == "colab"
    assert r1.colab_session == "ka-reused-vm"
    assert r1.gate_submission_id == "sub-00001"
    assert r2.experiment_id == "exp-00002"
    assert fake_colab.sync_calls == ["ka-reused-vm", "ka-reused-vm"]
    assert len(fake_colab.fold_calls) == 6
    assert len(gate_calls) == 2

    runs = MLflowTracker(paths).list_runs(direction="minimize")
    assert len(runs) == 2
