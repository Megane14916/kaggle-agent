from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from kaggle_agent.adapters.tracking import MLflowTracker
from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.gate import (
    GateError,
    GateServer,
    evaluate_script_via_gate_route,
    fetch_feedback_via_gate_route,
    find_free_port,
    prepare_gate_paths,
    submit_to_gate_route,
)
from kaggle_agent.state import (
    CompetitionPaths,
    PipelineState,
    atomic_write_json,
    save_pipeline_state,
)

FLAME_CHASE_DIR = Path("/tmp/phase0-hmz/flame-chase")


def _setup_demo_comp(tmp_path: Path) -> tuple[CompetitionPaths, Path, Path]:
    paths = CompetitionPaths.for_slug(tmp_path, "gate-demo")
    paths.ensure_dirs()
    train_df = pd.DataFrame(
        {"Id": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]}
    )
    train_df.to_csv(paths.data / "train.csv", index=False)
    save_pipeline_state(paths, PipelineState(slug="gate-demo", phase="PREPARED"))
    build_data_manifest(paths)
    create_validation_contract(
        paths,
        task_type="regression",
        target="y",
        id_columns=["Id"],
        metric="rmse",
        n_splits=2,
    )
    good_oof = tmp_path / "good_oof.csv"
    pd.DataFrame({"Id": [1, 2, 3, 4], "pred": [11.0, 21.0, 29.0, 39.0]}).to_csv(
        good_oof, index=False
    )
    bad_oof = tmp_path / "bad_oof.csv"
    pd.DataFrame({"Id": [1, 2, 3, 4], "pred": [11.0, float("nan"), 29.0, 39.0]}).to_csv(
        bad_oof, index=False
    )
    return paths, good_oof, bad_oof


def test_prepare_gate_paths_rejects_inside_workspace(tmp_path: Path) -> None:
    paths, _, _ = _setup_demo_comp(tmp_path)
    with pytest.raises(ValueError, match="outside workspace"):
        prepare_gate_paths(paths, paths.workspace / "gate", port=18999)


@pytest.mark.skipif(
    not (FLAME_CHASE_DIR / "_fixed_interrupt" / "evaluator.py").is_file(),
    reason="flame-chase checkout not available at /tmp/phase0-hmz/flame-chase",
)
def test_gate_blocks_direct_submit_and_withholds_scores_endpoint(tmp_path: Path) -> None:
    paths, good_oof, _ = _setup_demo_comp(tmp_path)
    port = find_free_port()
    gp = prepare_gate_paths(paths, tmp_path / "trusted_gate", port=port)

    with GateServer(flame_chase_path=FLAME_CHASE_DIR, gate_paths=gp, port=port) as server:
        opened = server.control_call(
            "open", {"id": "turn-0", "limit": 1, "deadline_epoch": time.time() + 60}
        )
        route_file = tmp_path / "route.json"
        atomic_write_json(route_file, {"url": server.url, "token": opened["token"]})

        # /scores stays withheld for flame-chase blind ledger compatibility.
        req = urllib.request.Request(
            f"{server.url}/scores", headers={"X-Turn-Token": opened["token"]}
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=3)
        assert exc_info.value.code == 403

        # Direct POST /submit must be rejected so forged OOF CSVs cannot count toward k.
        with pytest.raises(GateError, match="direct_submit_disabled"):
            submit_to_gate_route(route_file, good_oof)
        assert server.control_call("status", {})["accepted"] == 0
        server.control_call("close", {"id": "turn-0"})


@pytest.mark.skipif(
    not (FLAME_CHASE_DIR / "_fixed_interrupt" / "evaluator.py").is_file(),
    reason="flame-chase checkout not available at /tmp/phase0-hmz/flame-chase",
)
def test_gate_evaluate_returns_cv_feedback_and_ignores_invalid_runs(tmp_path: Path) -> None:
    paths, _, _ = _setup_demo_comp(tmp_path)
    good_script = tmp_path / "good.py"
    good_script.write_text(
        """import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fold-spec", required=True)
spec = json.loads(Path(p.parse_args().fold_spec).read_text())
valid = pd.read_csv(spec["valid_features_path"])
out = valid[spec["id_columns"]].copy()
out[spec["prediction_column"]] = 25.0
out.to_csv(spec["prediction_output_path"], index=False)
""",
        encoding="utf-8",
    )
    bad_script = tmp_path / "bad.py"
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
    port = find_free_port()
    gp = prepare_gate_paths(
        paths,
        tmp_path / "trusted_eval_gate",
        port=port,
        backend="local",
        allow_unisolated_eval=True,
    )
    with GateServer(flame_chase_path=FLAME_CHASE_DIR, gate_paths=gp, port=port) as server:
        opened = server.control_call(
            "open", {"id": "eval-turn-0", "limit": 1, "deadline_epoch": time.time() + 60}
        )
        route_file = tmp_path / "route_eval.json"
        atomic_write_json(route_file, {"url": server.url, "token": opened["token"]})

        # Invalid script must NOT increment accepted count.
        with pytest.raises(GateError):
            evaluate_script_via_gate_route(route_file, bad_script, timeout=60.0)
        assert server.control_call("status", {})["accepted"] == 0

        # Valid script returns real trusted CV feedback and exhausts k=1.
        resp = evaluate_script_via_gate_route(
            route_file,
            good_script,
            hypothesis="constant baseline",
            timeout=60.0,
        )
        assert resp["status"] == "accepted"
        assert resp["improved"] is True
        assert "cv_score" in resp
        assert len(resp["fold_scores"]) == 2
        assert "fold_std" in resp
        assert "duration_seconds" in resp
        assert server.control_call("status", {})["exhausted"] is True

        # Second call inside k=1 turn must be rejected.
        with pytest.raises(GateError):
            evaluate_script_via_gate_route(route_file, good_script, timeout=60.0)

        # GET /feedback exposes history (both failed and accepted) to Researcher.
        fb = fetch_feedback_via_gate_route(route_file)
        assert len(fb["experiments"]) == 2
        assert fb["experiments"][0]["status"] == "failed"
        assert fb["experiments"][1]["status"] == "accepted"

        server.control_call("close", {"id": "eval-turn-0"})

    # Internal ledger remains blind (no score inside mle-submissions.jsonl? wait raw_score kept).
    assert gp.ledger_file.is_file()
    ledger_rows = [json.loads(line) for line in gp.ledger_file.read_text().splitlines()]
    assert len(ledger_rows) == 1

    runs = MLflowTracker(paths).list_runs(direction="minimize")
    assert len(runs) == 1
