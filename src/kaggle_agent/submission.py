"""Submission candidate generation, strict audit, dedup ledger, and approval flow (§12)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kaggle_agent.adapters.kaggle import KaggleAdapter, KaggleCliError
from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.evaluation.contract import (
    ValidationContract,
    load_validation_contract,
    sha256_file,
)
from kaggle_agent.evaluation.metrics import get_metric
from kaggle_agent.state import (
    CompetitionPaths,
    append_jsonl,
    load_pipeline_state,
    read_jsonl,
    record_event,
    submission_lock,
    utc_now_iso,
)


class SubmissionError(RuntimeError):
    """Raised when submission generation, audit, approval, or quota checks fail."""


class DuplicateSubmissionError(SubmissionError):
    """Raised when an identical candidate hash was already submitted or is pending."""


@dataclass(frozen=True)
class SubmissionAuditResult:
    valid: bool
    errors: list[str]
    sha256: str | None
    row_count: int
    columns: list[str]


def _normalize_id_frame(df: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in id_columns:
        out[col] = df[col].astype(str)
    return out


def audit_submission_csv(
    candidate_path: Path,
    sample_path: Path,
    contract: ValidationContract,
) -> SubmissionAuditResult:
    """Strictly audit a submission CSV against sample_submission.csv and validation contract."""
    errors: list[str] = []
    if candidate_path.is_symlink() or not candidate_path.is_file():
        return SubmissionAuditResult(False, ["candidate file missing or symlink"], None, 0, [])
    if not sample_path.is_file():
        return SubmissionAuditResult(False, ["sample submission file missing"], None, 0, [])

    sample_df = pd.read_csv(sample_path)
    cand_df = pd.read_csv(candidate_path)
    cols = list(cand_df.columns)
    expected_cols = list(sample_df.columns)
    if cols != expected_cols:
        errors.append(f"column mismatch: expected {expected_cols}, got {cols}")
    if len(cand_df) != len(sample_df):
        errors.append(f"row count mismatch: expected {len(sample_df)}, got {len(cand_df)}")

    id_cols = contract.id_columns
    pred_cols = [c for c in expected_cols if c not in id_cols]
    if not pred_cols:
        errors.append("sample submission has no prediction columns")

    if all(c in cand_df.columns for c in id_cols) and all(c in sample_df.columns for c in id_cols):
        if cand_df[id_cols].isna().any().any():
            errors.append("ID columns contain missing values")
        elif cand_df.duplicated(subset=id_cols).any():
            errors.append("duplicate ID rows detected")
        elif len(cand_df) == len(sample_df):
            a = _normalize_id_frame(cand_df, id_cols).reset_index(drop=True)
            b = _normalize_id_frame(sample_df, id_cols).reset_index(drop=True)
            if not a.equals(b):
                errors.append("ID values or row order do not match sample submission")

    metric_spec = get_metric(contract.metric)
    for pcol in pred_cols:
        if pcol not in cand_df.columns:
            continue
        series = cand_df[pcol]
        if series.isna().any():
            errors.append(f"prediction column {pcol!r} contains missing values")
            continue
        if pd.api.types.is_bool_dtype(series):
            errors.append(f"prediction column {pcol!r} must be numeric, not bool")
            continue
        try:
            vals = series.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            errors.append(f"prediction column {pcol!r} is not numeric")
            continue
        if not np.all(np.isfinite(vals)):
            errors.append(f"prediction column {pcol!r} contains NaN or Inf")
            continue
        if metric_spec.requires_probability and (np.any(vals < 0.0) or np.any(vals > 1.0)):
            errors.append(f"prediction column {pcol!r} has values outside [0, 1]")
        if metric_spec.requires_non_negative and np.any(vals < 0.0):
            errors.append(f"prediction column {pcol!r} has negative values")

    digest = sha256_file(candidate_path)
    return SubmissionAuditResult(
        valid=len(errors) == 0,
        errors=errors,
        sha256=digest,
        row_count=len(cand_df),
        columns=cols,
    )


def _verify_candidate_provenance(
    paths: CompetitionPaths,
    experiment_id: str,
    contract: ValidationContract,
    test_preds_path: Path,
) -> None:
    """Fail-closed provenance check: manifest, hashes, contract version, and MLflow run."""
    eval_dir = paths.sessions / "evaluations" / experiment_id
    manifest_path = eval_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise SubmissionError(
            f"Missing artifact_manifest.json for candidate {experiment_id}; refusing submit."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SubmissionError(
            f"Invalid artifact_manifest.json for {experiment_id}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise SubmissionError(f"artifact_manifest.json for {experiment_id} must be a JSON object.")

    manifest_ver = manifest.get("validation_version")
    if manifest_ver is None or isinstance(manifest_ver, bool):
        raise SubmissionError(
            f"artifact_manifest.json for {experiment_id} missing validation_version."
        )
    if int(manifest_ver) != contract.version:
        raise SubmissionError(
            f"Candidate {experiment_id} was evaluated under validation contract "
            f"v{manifest_ver}, but active contract is v{contract.version}."
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise SubmissionError(
            f"artifact_manifest.json for {experiment_id} missing 'files' digest map."
        )
    expected_test_hash = files_map.get("test_preds.csv")
    if not isinstance(expected_test_hash, str) or len(expected_test_hash) != 64:
        raise SubmissionError(
            f"artifact_manifest.json for {experiment_id} missing valid test_preds.csv SHA-256."
        )
    actual_test_hash = sha256_file(test_preds_path)
    if actual_test_hash != expected_test_hash:
        raise SubmissionError(
            f"Artifact hash mismatch for {experiment_id}/test_preds.csv: "
            f"expected {expected_test_hash}, got {actual_test_hash}."
        )

    expected_oof_hash = files_map.get("oof.csv")
    oof_path = eval_dir / "oof.csv"
    if not isinstance(expected_oof_hash, str) or len(expected_oof_hash) != 64:
        raise SubmissionError(
            f"artifact_manifest.json for {experiment_id} missing valid oof.csv SHA-256."
        )
    if not oof_path.is_file():
        raise SubmissionError(f"Missing oof.csv for candidate {experiment_id}; refusing submit.")
    actual_oof_hash = sha256_file(oof_path)
    if actual_oof_hash != expected_oof_hash:
        raise SubmissionError(
            f"Artifact hash mismatch for {experiment_id}/oof.csv: "
            f"expected {expected_oof_hash}, got {actual_oof_hash}."
        )

    if not paths.mlflow_db.is_file():
        raise SubmissionError(
            f"MLflow tracking database missing ({paths.mlflow_db}); cannot verify {experiment_id}."
        )
    tracker = MLflowTracker(paths)
    runs = {r.experiment_id: r for r in tracker.list_runs()}
    run = runs.get(experiment_id)
    if run is None:
        raise SubmissionError(
            f"Candidate {experiment_id} is not a finished, committed MLflow experiment."
        )
    if run.validation_version is None or run.validation_version != contract.version:
        raise SubmissionError(
            f"MLflow validation_version mismatch for {experiment_id}: "
            f"v{run.validation_version} != v{contract.version}."
        )


def build_submission_candidate(
    paths: CompetitionPaths,
    experiment_id: str | None = None,
    *,
    verify_provenance: bool = True,
) -> tuple[str, Path, SubmissionAuditResult]:
    """Generate and audit a submission CSV from a committed experiment's `test_preds.csv`."""
    contract = load_validation_contract(paths)
    state = load_pipeline_state(paths)
    target_exp = experiment_id or state.best_submittable_experiment_id or state.best_experiment_id
    if not target_exp:
        raise SubmissionError("No candidate experiment ID specified and no best experiment found.")
    if not contract.sample_submission_file:
        raise SubmissionError("Validation contract does not specify a sample_submission_file.")

    sample_path = paths.data / contract.sample_submission_file
    eval_dir = paths.sessions / "evaluations" / target_exp
    test_preds_path = eval_dir / "test_preds.csv"
    if not test_preds_path.is_file():
        raise SubmissionError(f"test_preds.csv not found for {target_exp}: {test_preds_path}")

    if verify_provenance:
        _verify_candidate_provenance(paths, target_exp, contract, test_preds_path)

    sample_df = pd.read_csv(sample_path)
    pred_cols = [c for c in sample_df.columns if c not in contract.id_columns]
    if len(pred_cols) != 1:
        raise SubmissionError(
            f"Automatic mapping supports single prediction column, got {pred_cols}."
        )
    target_pred_col = pred_cols[0]

    preds_df = pd.read_csv(test_preds_path)
    out_df = preds_df[contract.id_columns].copy()
    out_df[target_pred_col] = preds_df[contract.prediction_column]
    out_df = out_df[list(sample_df.columns)]

    cand_dir = paths.sessions / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    out_path = cand_dir / f"{target_exp}_submission.csv"
    out_df.to_csv(out_path, index=False)

    audit = audit_submission_csv(out_path, sample_path, contract)
    record_event(
        paths,
        "submission.candidate_audited",
        experiment_id=target_exp,
        details={
            "path": str(out_path),
            "valid": audit.valid,
            "sha256": audit.sha256,
            "errors": audit.errors,
        },
    )
    return target_exp, out_path, audit


def _known_hashes(paths: CompetitionPaths) -> dict[str, dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(paths.submissions_file):
        digest = row.get("candidate_sha256")
        if isinstance(digest, str) and digest:
            seen[digest] = row
    return seen


def count_ledger_submissions(paths: CompetitionPaths, *, utc_day: str | None = None) -> int:
    """Count distinct submissions in the persisted ledger for the active UTC day or pending.

    Because this reads `state/submissions.jsonl` directly, restarting the CLI cannot reset
    `max_submissions_per_session`.
    """
    day = utc_day or utc_now_iso()[:10]
    active_statuses = {
        "PENDING_REQUEST",
        "PENDING_RECONCILE",
        "PENDING",
        "COMPLETE",
        "SUCCEEDED",
        "SUBMITTED",
    }
    latest_by_hash: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(paths.submissions_file):
        digest = row.get("candidate_sha256")
        if isinstance(digest, str) and digest:
            latest_by_hash[digest] = row
    count = 0
    for row in latest_by_hash.values():
        status = str(row.get("status", "")).upper()
        if status not in active_statuses:
            continue
        ts = str(row.get("timestamp", ""))
        if status in {"PENDING_REQUEST", "PENDING_RECONCILE", "PENDING"} or ts.startswith(day):
            count += 1
    return count


def submit_candidate(
    paths: CompetitionPaths,
    *,
    experiment_id: str | None = None,
    approve: bool = False,
    approved_sha256: str | None = None,
    message: str | None = None,
    kaggle_adapter: KaggleAdapter | None = None,
    max_submissions_per_session: int = 1,
    session_submissions_used: int | None = None,
    verify_provenance: bool = True,
) -> dict[str, Any]:
    """Audit and (only with explicit `approve=True` + SHA-256) submit a candidate CSV to Kaggle.

    Holds `submission.lock` across duplicate check -> quota check -> intent write -> submit.
    """
    with submission_lock(paths):
        target_exp, cand_path, audit = build_submission_candidate(
            paths, experiment_id, verify_provenance=verify_provenance
        )
        if not audit.valid or not audit.sha256:
            raise SubmissionError(f"Submission audit failed for {target_exp}: {audit.errors}")

        if approve:
            if not approved_sha256 or not approved_sha256.strip():
                raise SubmissionError(
                    "Explicit --approved-sha256 matching the audited candidate is required "
                    "when --approve is set."
                )
        if approved_sha256 is not None and audit.sha256 != approved_sha256.strip().lower():
            raise SubmissionError(
                f"Approved hash mismatch: expected {approved_sha256}, actual {audit.sha256}."
            )

        known = _known_hashes(paths)
        if audit.sha256 in known:
            prev_status = known[audit.sha256].get("status", "UNKNOWN")
            raise DuplicateSubmissionError(
                f"Candidate {target_exp} (sha256={audit.sha256[:12]}) already exists in ledger "
                f"with status={prev_status!r}."
            )

        sub_message = (message or f"kaggle-agent {target_exp} ({audit.sha256[:10]})").strip()
        if not approve:
            return {
                "status": "APPROVAL_REQUIRED",
                "submitted": False,
                "slug": paths.slug,
                "experiment_id": target_exp,
                "candidate_path": str(cand_path),
                "candidate_sha256": audit.sha256,
                "row_count": audit.row_count,
                "message": sub_message,
            }

        if max_submissions_per_session < 1:
            raise SubmissionError("max_submissions_per_session must be >= 1.")
        ledger_used = count_ledger_submissions(paths)
        effective_used = max(ledger_used, session_submissions_used or 0)
        if effective_used >= max_submissions_per_session:
            raise SubmissionError(
                f"Session submission limit reached: "
                f"used={effective_used} (ledger={ledger_used}), "
                f"limit={max_submissions_per_session}."
            )

        adapter = kaggle_adapter or KaggleAdapter()
        try:
            limits = adapter.submission_limits(paths.slug)
        except KaggleCliError as exc:
            raise SubmissionError(
                f"Could not verify submission quota before submit: {exc}"
            ) from exc

        allowed_now = limits.get("numAllowedNow")
        if not isinstance(allowed_now, int) or isinstance(allowed_now, bool):
            raise SubmissionError(
                f"Submission quota could not be confirmed (got {allowed_now!r}); refusing submit."
            )
        if allowed_now <= 0:
            raise SubmissionError("Daily submission quota is exhausted (numAllowedNow=0).")

        # Record intent BEFORE sending to Kaggle so lost responses never trigger blind resubmits.
        append_jsonl(
            paths.submissions_file,
            {
                "timestamp": utc_now_iso(),
                "slug": paths.slug,
                "experiment_id": target_exp,
                "candidate_path": str(cand_path),
                "candidate_sha256": audit.sha256,
                "message": sub_message,
                "status": "PENDING_REQUEST",
            },
        )
        record_event(
            paths,
            "submission.requested",
            experiment_id=target_exp,
            details={"candidate_sha256": audit.sha256, "message": sub_message},
        )

        try:
            cli_output = adapter.submit(paths.slug, cand_path, sub_message)
        except KaggleCliError as exc:
            append_jsonl(
                paths.submissions_file,
                {
                    "timestamp": utc_now_iso(),
                    "slug": paths.slug,
                    "experiment_id": target_exp,
                    "candidate_path": str(cand_path),
                    "candidate_sha256": audit.sha256,
                    "message": sub_message,
                    "status": "PENDING_RECONCILE",
                    "error": str(exc)[:500],
                },
            )
            record_event(
                paths,
                "submission.unconfirmed",
                experiment_id=target_exp,
                details={"candidate_sha256": audit.sha256, "error": str(exc)[:300]},
            )
            raise SubmissionError(
                "Submission response was unconfirmed. Reconcile against Kaggle history before "
                f"retrying. Detail: {exc}"
            ) from exc

        append_jsonl(
            paths.submissions_file,
            {
                "timestamp": utc_now_iso(),
                "slug": paths.slug,
                "experiment_id": target_exp,
                "candidate_path": str(cand_path),
                "candidate_sha256": audit.sha256,
                "message": sub_message,
                "status": "PENDING",
                "cli_response": cli_output[:500],
            },
        )
        record_event(
            paths,
            "submission.submitted",
            experiment_id=target_exp,
            details={"candidate_sha256": audit.sha256},
        )
        return {
            "status": "PENDING",
            "submitted": True,
            "slug": paths.slug,
            "experiment_id": target_exp,
            "candidate_path": str(cand_path),
            "candidate_sha256": audit.sha256,
            "message": sub_message,
            "cli_response": cli_output,
        }


def reconcile_submissions(
    paths: CompetitionPaths,
    *,
    kaggle_adapter: KaggleAdapter | None = None,
) -> dict[str, Any]:
    """Match local submission ledger entries with official Kaggle submission history."""
    with submission_lock(paths):
        adapter = kaggle_adapter or KaggleAdapter()
        remote_rows = adapter.submissions(paths.slug)
        local_rows = read_jsonl(paths.submissions_file)
        latest_by_hash: dict[str, dict[str, Any]] = {}
        for row in local_rows:
            digest = row.get("candidate_sha256")
            if isinstance(digest, str):
                latest_by_hash[digest] = row

        reconciled: list[dict[str, Any]] = []
        for digest, row in latest_by_hash.items():
            if row.get("status") not in {"PENDING_REQUEST", "PENDING_RECONCILE", "PENDING"}:
                continue
            msg = str(row.get("message", ""))
            matched = next(
                (r for r in remote_rows if msg and msg in str(r.get("description", ""))),
                None,
            )
            if matched is not None:
                public_score = matched.get("publicScore")
                remote_status = str(matched.get("status", "pending")).upper()
                new_row = {
                    "timestamp": utc_now_iso(),
                    "slug": paths.slug,
                    "experiment_id": row.get("experiment_id"),
                    "candidate_sha256": digest,
                    "message": msg,
                    "status": remote_status,
                    "remote_ref": matched.get("ref"),
                    "public_score": public_score,
                }
                append_jsonl(paths.submissions_file, new_row)
                reconciled.append(new_row)

        return {
            "remote_count": len(remote_rows),
            "reconciled": reconciled,
        }
