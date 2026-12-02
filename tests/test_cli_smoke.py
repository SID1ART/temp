"""CLI smoke tests: every Phase 1 command runs, and later phases fail loudly."""

from __future__ import annotations

import yaml
from typer.testing import CliRunner

from drone_agent.cli import app
from drone_agent.db import connect, count_rows, init_db

runner = CliRunner()


def _invoke(cfg_path, *args):
    return runner.invoke(app, list(args), env={"DRONE_AGENT_CONFIG": str(cfg_path)})


def test_simulate_writes_a_reproducible_patrol(config_path, tmp_path):
    result = _invoke(config_path, "simulate", "--out", str(tmp_path / "patrol.json"))
    assert result.exit_code == 0
    assert "Wrote 294 frames" in result.output
    assert "293 unique" in result.output
    assert (tmp_path / "patrol.json").is_file()


def test_full_chain_simulate_ingest_alerts_query_search_visits(cli_config):
    out_json = cli_config.parent / "patrol.json"

    simulated = _invoke(cli_config, "simulate", "--out", str(out_json))
    assert simulated.exit_code == 0

    ingested = _invoke(cli_config, "ingest", "--input", str(out_json))
    assert ingested.exit_code == 0
    assert "frames inserted" in ingested.output
    # The author's detection rules are now implemented; 8 alerts total:
    # 3 health + 5 detection (night_person, loitering, restricted_zone_entry, reentry)
    assert "alerts               8" in ingested.output

    alerts = _invoke(cli_config, "alerts")
    assert alerts.exit_code == 0
    assert "low_battery" in alerts.output

    explained = _invoke(cli_config, "alerts", "--explain")
    assert explained.exit_code == 0
    assert "evidence=" in explained.output

    queried = _invoke(cli_config, "query", "--object", "truck")
    assert queried.exit_code == 0
    assert "Blue Ford F150 at garage" in queried.output

    searched = _invoke(cli_config, "search", "delivery van")
    assert searched.exit_code == 0
    assert "Delivery Van" in searched.output

    count = _invoke(cli_config, "visits", "--subject", "blue f150", "--count")
    assert count.exit_code == 0
    assert count.output.strip() == "2"


def test_time_only_from_and_to_roll_past_midnight(cli_config):
    out_json = cli_config.parent / "patrol.json"
    _invoke(cli_config, "simulate", "--out", str(out_json))
    _invoke(cli_config, "ingest", "--input", str(out_json))

    result = _invoke(cli_config, "query", "--zone", "dock", "--from", "00:12", "--to", "00:12:20")
    assert result.exit_code == 0
    assert "Person at dock" in result.output


def test_demo_pipeline_fast_runs_all_five_steps(cli_config):
    result = _invoke(cli_config, "demo", "--scenario", "pipeline", "--fast")
    assert result.exit_code == 0
    for step in range(1, 6):
        assert f"STEP {step}/5" in result.output
    assert "Patrol summary" in result.output
    # The author's detection rules are now implemented; the warning panel is gone.
    # Instead we see 8 alerts: 3 health + 5 detection.
    assert "alerts total" in result.output and "8" in result.output
    assert "loitering CRITICAL" in result.output


def test_demo_search_agent_scenario_runs_offline(cli_config):
    out_json = cli_config.parent / "patrol.json"
    _invoke(cli_config, "simulate", "--out", str(out_json))
    _invoke(cli_config, "ingest", "--input", str(out_json))

    result = _invoke(cli_config, "demo", "--scenario", "search-agent", "--fast")
    assert result.exit_code == 0
    assert "STEP 1/5" in result.output
    assert "STEP 5/5" in result.output
    assert "visit_count=2" in result.output
    assert "LLM not configured" in result.output


def test_demo_reset_removes_generated_state(cli_config):
    _invoke(cli_config, "demo", "--scenario", "pipeline", "--fast")
    result = _invoke(cli_config, "demo", "--reset")
    assert result.exit_code == 0
    assert "reset: removed" in result.output


def test_demo_reset_clears_the_database_and_the_next_run_rebuilds(cli_config):
    _invoke(cli_config, "demo", "--scenario", "pipeline", "--fast")
    db_path = cli_config.parent / "data" / "drone.db"
    assert db_path.is_file()

    _invoke(cli_config, "demo", "--reset")
    assert not db_path.exists()

    # The next run rebuilds the derived tables from scratch.
    _invoke(cli_config, "demo", "--scenario", "pipeline", "--fast")
    conn = connect(db_path)
    try:
        init_db(conn)
        assert count_rows(conn, "summaries") > 0
    finally:
        conn.close()


def test_unknown_demo_scenario_is_an_error(cli_config):
    result = _invoke(cli_config, "demo", "--scenario", "nope", "--fast")
    assert result.exit_code == 2
    assert "unknown scenario" in result.output


def test_unimplemented_commands_exit_with_status_two(cli_config):
    for args in (("benchmark",),):
        result = _invoke(cli_config, *args)
        assert result.exit_code == 2, args
        assert "not implemented yet" in result.output


def test_process_video_without_a_clip_reports_clearly(cli_config):
    """The command exists now; a missing clip must be a clear error."""
    result = _invoke(cli_config, "process-video", "--video", str(cli_config.parent / "no.mp4"))

    assert result.exit_code == 2
    # Either the vision extras are missing or the clip does not exist.
    assert "not installed" in result.output or "video not found" in result.output


def test_the_read_commands_accept_a_database_option(cli_config, tmp_path):
    """``--db`` lets an analyst query the clip database after a run."""
    other_db = tmp_path / "other.db"
    conn = connect(other_db)
    try:
        init_db(conn)
    finally:
        conn.close()

    for args in (
        ("alerts",),
        ("query",),
        ("search", "anything"),
        ("visits",),
        ("summary",),
    ):
        result = _invoke(cli_config, *args, "--db", str(other_db))
        assert result.exit_code == 0, args


def test_the_video_demo_scenario_is_offered(cli_config):
    """The scenario must at least be recognised.

    ``cli_config`` points ``vision.video`` at a path inside ``tmp_path`` that
    does not exist, so the scenario reports the missing clip instead of
    running the model.
    """
    result = _invoke(cli_config, "demo", "--scenario", "video", "--fast")

    assert result.exit_code in (0, 2)
    assert "unknown scenario" not in result.output


def test_agent_without_a_key_reports_clearly(cli_config):
    result = _invoke(cli_config, "agent", "what happened at the gate?")
    assert result.exit_code == 2
    assert "LLM not configured" in result.output
    assert "LLM_MODEL" in result.output
    assert "LLM_API_KEY" in result.output


def test_summary_runs_on_an_empty_database(cli_config):
    result = _invoke(cli_config, "summary")
    assert result.exit_code == 0
    assert "summary row(s)" in result.output
    assert "no frames yet" in result.output


def test_missing_input_is_reported_not_crashed(cli_config):
    result = _invoke(cli_config, "ingest", "--input", str(cli_config.parent / "nope.json"))
    assert result.exit_code == 2
    assert "input not found" in result.output


def test_invalid_time_is_reported(cli_config):
    result = _invoke(cli_config, "query", "--from", "not-a-time")
    assert result.exit_code != 0
    assert "invalid time" in result.output


def test_config_error_is_reported(tmp_path):
    result = _invoke(tmp_path / "missing.yaml", "simulate")
    assert result.exit_code == 2
    assert "config error" in result.output


def test_yaml_config_is_copied_with_absolute_paths(config_path, tmp_path, cli_config):
    """Guard: the fixture must not accidentally mutate the repo config."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert raw["paths"]["db"] == "data/drone.db"

    copied = yaml.safe_load(cli_config.read_text(encoding="utf-8"))
    assert str(tmp_path) in copied["paths"]["db"]
