from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.config import AppConfig
from kaggle_agent.evaluation.contract import (
    build_data_manifest,
    create_validation_contract,
    sha256_file,
)
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.state import (
    atomic_write_json,
    load_pipeline_state,
    read_jsonl,
    save_pipeline_state,
)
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
        version=1,
    )
    eval_dir = paths.sessions / "evaluations" / "exp-00001"
    eval_dir.mkdir(parents=True, exist_ok=True)
    oof_preds = eval_dir / "oof.csv"
    pd.DataFrame({"Id": [1, 2, 3, 4], "pred": [11.0, 19.0, 31.0, 39.0]}).to_csv(
        oof_preds, index=False
    )
    test_preds = eval_dir / "test_preds.csv"
    pd.DataFrame({"Id": [101, 102], "pred": [12.5, 35.0]}).to_csv(test_preds, index=False)
    atomic_write_json(
        eval_dir / "artifact_manifest.json",
        {
            "experiment_id": "exp-00001",
            "validation_version": 1,
            "files": {
                "oof.csv": sha256_file(oof_preds),
                "test_preds.csv": sha256_file(test_preds),
            },
        },
    )
    MLflowTracker(paths).log_evaluation(
        experiment_id="exp-00001",
        validation_version=1,
        metric="rmse_log_price",
        direction="minimize",
        score=0.2,
        fold_scores=[0.19, 0.21],
        duration_seconds=1.0,
        git_commit=None,
        tags={"kaggle_agent.has_test_preds": "true"},
    )
    state = load_pipeline_state(paths)
    state.best_experiment_id = "exp-00001"
    state.best_submittable_experiment_id = "exp-00001"
    state.best_score = 0.2
    state.best_submittable_score = 0.2
    state.best_metric = "rmse_log_price"
    state.best_direction = "minimize"
    state.best_validation_version = 1
    save_pipeline_state(paths, state)
    return paths, paths.data / "sample_submission.csv"


def test_audit_submission_rejects_invalid_formats(tmp_path: Path) -> None:
    paths, sample_path = _setup_comp_with_candidate(tmp_path, "audit-demo")
    from kaggle_agent.evaluation.contract import load_validation_contract

    contract = load_validation_contract(paths)

    for name, df in (
        ("bad_col", pd.DataFrame({"Id": [101, 102], "Wrong": [1.0, 2.0]})),
        ("bad_order", pd.DataFrame({"Id": [102, 101], "SalePrice": [1.0, 2.0]})),
        ("bad_neg", pd.DataFrame({"Id": [101, 102], "SalePrice": [-1.0, 2.0]})),
        ("bad_nan", pd.DataFrame({"Id": [101, 102], "SalePrice": [float("nan"), 2.0]})),
    ):
        p = tmp_path / f"{name}.csv"
        df.to_csv(p, index=False)
        assert not audit_submission_csv(p, sample_path, contract).valid


def test_submit_requires_approval_quota_hash_session_cap_and_provenance(tmp_path: Path) -> None:
    paths, _ = _setup_comp_with_candidate(tmp_path, "sub-flow")
    exp_id, cand_path, audit = build_submission_candidate(paths)
    assert exp_id == "exp-00001"
    assert audit.valid is True
    assert cand_path.is_file()

    # Without approve=True, never touches Kaggle.
    preview = submit_candidate(paths, approve=False)
    assert preview["status"] == "APPROVAL_REQUIRED"
    assert preview["submitted"] is False

    # Missing approved_sha256 with approve=True must be rejected (fail-closed).
    with pytest.raises(SubmissionError, match="approved-sha256"):
        submit_candidate(paths, approve=True)

    # Mismatched approved_sha256 must be rejected.
    with pytest.raises(SubmissionError, match="hash mismatch"):
        submit_candidate(paths, approve=True, approved_sha256="0" * 64)

    # Session submission cap enforced.
    with pytest.raises(SubmissionError, match="Session submission limit"):
        submit_candidate(
            paths,
            approve=True,
            approved_sha256=audit.sha256,
            max_submissions_per_session=1,
            session_submissions_used=1,
        )

    # Unknown quota (numAllowedNow missing) must fail before sending.
    def unknown_quota(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({}), stderr="")

    with pytest.raises(SubmissionError, match="could not be confirmed"):
        submit_candidate(
            paths,
            approve=True,
            approved_sha256=audit.sha256,
            kaggle_adapter=KaggleAdapter(runner=unknown_quota),
        )

    # Quota exhausted must fail before sending.
    def zero_quota(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"numAllowedNow": 0}), stderr=""
        )

    with pytest.raises(SubmissionError, match="exhausted"):
        submit_candidate(
            paths,
            approve=True,
            approved_sha256=audit.sha256,
            kaggle_adapter=KaggleAdapter(runner=zero_quota),
        )

    # Approved submit succeeds and records PENDING_REQUEST -> PENDING.
    def ok_submit(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "submission-limits" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"numAllowedNow": 5}), stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="Successfully submitted", stderr="")

    res = submit_candidate(
        paths,
        approve=True,
        approved_sha256=audit.sha256,
        message="my-sub-001",
        kaggle_adapter=KaggleAdapter(runner=ok_submit),
    )
    assert res["submitted"] is True
    assert [r["status"] for r in read_jsonl(paths.submissions_file)] == [
        "PENDING_REQUEST",
        "PENDING",
    ]

    # Duplicate submission blocked.
    with pytest.raises(DuplicateSubmissionError):
        submit_candidate(
            paths,
            approve=True,
            approved_sha256=audit.sha256,
            message="my-sub-002",
            kaggle_adapter=KaggleAdapter(runner=ok_submit),
        )

    # Reconcile updates remote status & score.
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


def test_submit_rejects_tampered_artifact_or_wrong_validation_version(tmp_path: Path) -> None:
    paths, _ = _setup_comp_with_candidate(tmp_path, "sub-tamper")
    test_preds = paths.sessions / "evaluations" / "exp-00001" / "test_preds.csv"
    test_preds.write_text("Id,pred\n101,999.0\n102,999.0\n", encoding="utf-8")
    with pytest.raises(SubmissionError, match="hash mismatch"):
        build_submission_candidate(paths, "exp-00001")

    # Wrong validation contract version also rejected.
    paths2, _ = _setup_comp_with_candidate(tmp_path, "sub-ver")
    create_validation_contract(
        paths2,
        task_type="regression",
        target="SalePrice",
        id_columns=["Id"],
        metric="rmse_log_price",
        n_splits=2,
        version=2,
    )
    with pytest.raises(SubmissionError, match="v1"):
        build_submission_candidate(paths2, "exp-00001")


def test_submit_network_error_marks_pending_reconcile_without_retry(tmp_path: Path) -> None:
    paths, _ = _setup_comp_with_candidate(tmp_path, "sub-neterr")
    _, _, audit = build_submission_candidate(paths)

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
            approved_sha256=audit.sha256,
            message="lost-resp",
            kaggle_adapter=KaggleAdapter(runner=flaky_submit),
        )
    assert [r["status"] for r in read_jsonl(paths.submissions_file)] == [
        "PENDING_REQUEST",
        "PENDING_RECONCILE",
    ]
    with pytest.raises(DuplicateSubmissionError):
        submit_candidate(
            paths,
            approve=True,
            approved_sha256=audit.sha256,
            message="lost-resp",
            kaggle_adapter=KaggleAdapter(runner=flaky_submit),
        )
