from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from kaggle_agent.evaluation.contract import build_data_manifest, create_validation_contract
from kaggle_agent.evaluation.gate import (
    GateError,
    GateServer,
    evaluate_script_via_gate_route,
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
def test_gate_server_fixed_k_blind_dedup_and_rlock(tmp_path: Path) -> None:
    paths, good_oof, bad_oof = _setup_demo_comp(tmp_path)
    port = find_free_port()
    gp = prepare_gate_paths(paths, tmp_path / "trusted_gate", port=port)

    with GateServer(flame_chase_path=FLAME_CHASE_DIR, gate_paths=gp, port=port) as server:
        opened = server.control_call(
            "open", {"id": "turn-0", "limit": 1, "deadline_epoch": time.time() + 60}
        )
        route_file = tmp_path / "route.json"
        atomic_write_json(route_file, {"url": server.url, "token": opened["token"]})

        # /scores must stay withheld (blind feedback).
        req = urllib.request.Request(
            f"{server.url}/scores", headers={"X-Turn-Token": opened["token"]}
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=3)
        assert exc_info.value.code == 403

        # Invalid OOF (NaN) must be rejected and NOT count toward k.
        with pytest.raises(GateError):
            submit_to_gate_route(route_file, bad_oof)
        assert server.control_call("status", {})["accepted"] == 0

        # Valid OOF must be accepted cleanly (proves RLock avoids deadlock!) with blind response.
        resp = submit_to_gate_route(route_file, good_oof)
        assert resp["status"] == "accepted"
        assert "score" not in resp
        assert "raw_score" not in resp

        status = server.control_call("status", {})
        assert status["accepted"] == 1
        assert status["exhausted"] is True

        # Second submission in the same k=1 turn must be rejected.
        with pytest.raises(GateError):
            submit_to_gate_route(route_file, good_oof)

        closed = server.control_call("close", {"id": "turn-0"})
        assert closed["closed"] is True
        assert closed["accepted"] == 1

        # Private score log recorded the real RMSE (= 1.0).
        score_rows = [
            json.loads(line) for line in gp.scores_file.read_text(encoding="utf-8").splitlines()
        ]
        assert len(score_rows) == 1
        assert abs(score_rows[0]["score"] - 1.0) < 1e-9


@pytest.mark.skipif(
    not (FLAME_CHASE_DIR / "_fixed_interrupt" / "evaluator.py").is_file(),
    reason="flame-chase checkout not available at /tmp/phase0-hmz/flame-chase",
)
def test_gate_evaluate_endpoint_runs_trusted_eval_and_logs_mlflow(tmp_path: Path) -> None:
    from kaggle_agent.adapters.tracking import MLflowTracker

    paths, _, _ = _setup_demo_comp(tmp_path)
    script = tmp_path / "simple.py"
    script.write_text(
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
    port = find_free_port()
    gp = prepare_gate_paths(paths, tmp_path / "trusted_eval_gate", port=port, backend="local")
    with GateServer(flame_chase_path=FLAME_CHASE_DIR, gate_paths=gp, port=port) as server:
        opened = server.control_call(
            "open", {"id": "eval-turn-0", "limit": 1, "deadline_epoch": time.time() + 60}
        )
        route_file = tmp_path / "route_eval.json"
        atomic_write_json(route_file, {"url": server.url, "token": opened["token"]})

        resp = evaluate_script_via_gate_route(route_file, script, timeout=60.0)
        assert resp["status"] == "accepted"
        assert resp["experiment_id"] == "exp-00001"
        assert "score" not in resp
        assert server.control_call("status", {})["exhausted"] is True

        # Second call inside k=1 turn must be rejected.
        with pytest.raises(GateError):
            evaluate_script_via_gate_route(route_file, script, timeout=60.0)

        server.control_call("close", {"id": "eval-turn-0"})

    runs = MLflowTracker(paths).list_runs(direction="minimize")
    assert len(runs) == 1
    assert runs[0].experiment_id == "exp-00001"
