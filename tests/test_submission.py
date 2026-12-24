from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import load_pipeline_state, read_jsonl, save_pipeline_state
from kaggle_agent.submission import (
    DuplicateSubmissionError,
    SubmissionError,
    audit_submission_csv,
    build_submission_candidate,
    reconcile_submissions,
    submit_candidate,
)


def _setup_comp_with_candidate(tmp_path: Path, slug: str = "sub-demo") -> tuple[Any, Path]:
    paths, _, _ = initialize_competition(
        slug,
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    pd.DataFrame(
        {"Id": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0], "SalePrice": [10.0, 20.0, 30.0, 40.0]}
    ).to_csv(paths.data / "train.csv", index=False)
    pd.DataFrame({"Id": [101, 102], "x": [5.0, 6.0]}).to_csv(paths.data / "test.csv", index=False)
    pd.DataFrame({"Id": [101, 102], "SalePrice": [0.0, 0.0]}).to_csv(
        paths.data / "sample_submission.csv", index=False
    )
    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=2,
    )
    eval_dir = paths.sessions / "evaluations" / "exp-00001"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": [101, 102], "pred": [12.5, 35.0]}).to_csv(
        eval_dir / "test_preds.csv", index=False
    )
    state = load_pipeline_state(paths)
    state.best_experiment_id = "exp-00001"
    state.best_score = 0.2
    state.best_metric = "rmse_log_price"
    state.best_direction = "minimize"
    save_pipeline_state(paths, state)
    return paths, paths.data / "sample_submission.csv"


def test_audit_submission_rejects_invalid_formats(tmp_path: Path) -> None:
    paths, sample_path = _setup_comp_with_candidate(tmp_path, "audit-demo")
    from kaggle_agent.evaluation.contract import load_validation_contract

    contract = load_validation_contract(paths)

    bad_col = tmp_path / "bad_col.csv"
    pd.DataFrame({"Id": [101, 102], "Wrong": [1.0, 2.0]}).to_csv(bad_col, index=False)
    assert not audit_submission_csv(bad_col, sample_path, contract).valid

    bad_order = tmp_path / "bad_order.csv"
    pd.DataFrame({"Id": [102, 101], "SalePrice": [1.0, 2.0]}).to_csv(bad_order, index=False)
    assert not audit_submission_csv(bad_order, sample_path, contract).valid

    bad_neg = tmp_path / "bad_neg.csv"
    pd.DataFrame({"Id": [101, 102], "SalePrice": [-1.0, 2.0]}).to_csv(bad_neg, index=False)
    assert not audit_submission_csv(bad_neg, sample_path, contract).valid

    bad_nan = tmp_path / "bad_nan.csv"
    pd.DataFrame({"Id": [101, 102], "SalePrice": [float("nan"), 2.0]}).to_csv(bad_nan, index=False)
    assert not audit_submission_csv(bad_nan, sample_path, contract).valid


def test_submit_requires_approval_prevents_dup_and_checks_quota(tmp_path: Path) -> None:
    paths, _ = _setup_comp_with_candidate(tmp_path, "sub-flow")
    exp_id, cand_path, audit = build_submission_candidate(paths)
    assert exp_id == "exp-00001"
    assert audit.valid is True
    assert cand_path.is_file()

    # Without approve=True, never touches Kaggle.
    preview = submit_candidate(paths, approve=False)
    assert preview["status"] == "APPROVAL_REQUIRED"
    assert preview["submitted"] is False

    # Quota exhausted must fail before sending.
    def zero_quota(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "submission-limits" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"numAllowedNow": 0}), stderr=""
            )
        raise AssertionError(f"Should not submit when quota=0: {argv}")

    with pytest.raises(SubmissionError, match="exhausted"):
        submit_candidate(paths, approve=True, kaggle_adapter=KaggleAdapter(runner=zero_quota))

    # Successful approved submit records PENDING_REQUEST then PENDING.
    def ok_submit(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "submission-limits" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"numAllowedNow": 5}), stderr=""
            )
        if "submit" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout="Successfully submitted to sub-flow", stderr=""
            )
        raise AssertionError(f"Unexpected: {argv}")

    res = submit_candidate(
        paths, approve=True, message="my-sub-001", kaggle_adapter=KaggleAdapter(runner=ok_submit)
    )
    assert res["submitted"] is True
    assert res["status"] == "PENDING"
    ledger = read_jsonl(paths.submissions_file)
    assert [r["status"] for r in ledger] == ["PENDING_REQUEST", "PENDING"]

    # Duplicate submission must be blocked.
    with pytest.raises(DuplicateSubmissionError):
        submit_candidate(
            paths,
            approve=True,
            message="my-sub-002",
            kaggle_adapter=KaggleAdapter(runner=ok_submit),
        )

    # Reconcile updates status/score from remote Kaggle history.
    def remote_hist(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        rows = [
            {
                "ref": 999,
                "description": "my-sub-001",
                "status": "complete",
                "publicScore": "0.14500",
            }
        ]
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(rows), stderr="")

    rec = reconcile_submissions(paths, kaggle_adapter=KaggleAdapter(runner=remote_hist))
    assert len(rec["reconciled"]) == 1
    assert rec["reconciled"][0]["public_score"] == "0.14500"
    assert rec["reconciled"][0]["status"] == "COMPLETE"


def test_submit_network_error_marks_pending_reconcile_without_retry(tmp_path: Path) -> None:
    paths, _ = _setup_comp_with_candidate(tmp_path, "sub-neterr")

    def flaky_submit(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "submission-limits" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"numAllowedNow": 5}), stderr=""
            )
        raise KaggleCliError("connection dropped")

    with pytest.raises(SubmissionError, match="unconfirmed"):
        submit_candidate(
            paths,
            approve=True,
            message="lost-resp",
            kaggle_adapter=KaggleAdapter(runner=flaky_submit),
        )
    ledger = read_jsonl(paths.submissions_file)
    assert [r["status"] for r in ledger] == ["PENDING_REQUEST", "PENDING_RECONCILE"]

    # Blind retry must be blocked as duplicate until reconciled.
    with pytest.raises(DuplicateSubmissionError):
        submit_candidate(
            paths,
            approve=True,
            message="lost-resp",
            kaggle_adapter=KaggleAdapter(runner=flaky_submit),
        )
