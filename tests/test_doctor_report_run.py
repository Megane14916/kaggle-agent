from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from kaggle_agent.cli import app
from kaggle_agent.config import AppConfig
from kaggle_agent.doctor import run_doctor
from kaggle_agent.prepare import initialize_competition
from kaggle_agent.report import generate_report_md
from kaggle_agent.state import record_event

runner = CliRunner()


def test_doctor_reports_safety_policy_and_write_check(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.paths.competitions_dir = tmp_path / "comps"
    report = run_doctor(cfg)
    assert "python" in report["checks"]
    assert report["checks"]["competitions_dir_writable"]["ok"] is True
    assert report["checks"]["safety_policy"]["ok"] is True


def test_report_includes_facts_after_failure_or_interruption(tmp_path: Path) -> None:
    paths, _, _ = initialize_competition(
        "rep-demo",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    record_event(paths, "experiment.failed", experiment_id="exp-00001", status="FAILED")
    record_event(paths, "experiment.interrupted", experiment_id="exp-00002", status="INTERRUPTED")
    md = generate_report_md(paths)
    assert "# レポート: rep-demo" in md
    assert "失敗 1" in md
    assert "中断 1" in md


def test_cli_run_refuses_overwrite_of_existing_competition(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[paths]\ncompetitions_dir = "competitions"\n', encoding="utf-8")
    initialize_competition(
        "existing-comp",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    res = runner.invoke(app, ["run", "existing-comp", "--config", str(cfg_path)])
    assert res.exit_code == 1
    assert "resume" in res.output.lower()


def test_cli_report_and_doctor_smoke(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[paths]\ncompetitions_dir = "competitions"\n', encoding="utf-8")
    initialize_competition(
        "cli-rep",
        config=AppConfig(),
        base_dir=tmp_path,
        download_data=False,
        fetch_metadata=False,
    )
    rep_path = tmp_path / "report.md"
    rep_res = runner.invoke(
        app, ["report", "cli-rep", "--output", str(rep_path), "--config", str(cfg_path)]
    )
    assert rep_res.exit_code == 0, rep_res.output
    assert rep_path.is_file()
    assert "cli-rep" in rep_path.read_text(encoding="utf-8")

    # Verify submit CLI without --approve never crashes on missing candidate improperly
    bad_sub = runner.invoke(app, ["submit", "cli-rep", "--config", str(cfg_path)])
    assert bad_sub.exit_code == 1
    assert json.loads(json.dumps({"ok": True}))["ok"] is True
