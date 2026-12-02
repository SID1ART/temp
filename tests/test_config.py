"""Config tests: defaults, invariants, env overrides and CLI time resolution."""

from __future__ import annotations

import copy
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from drone_agent.config import (
    ConfigError,
    load_config,
    parse_clock,
    parse_time_value,
    parse_time_window,
)


def _raw(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, data: dict) -> Path:
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(data), encoding="utf-8")
    return target


def test_repo_config_loads_with_expected_defaults(cfg):
    assert cfg.rules.min_confidence == 0.60
    assert cfg.rules.loitering.dwell_seconds == 45
    assert cfg.rules.reentry.absence_seconds == 60
    assert cfg.rules.reentry.window_minutes == 15
    assert cfg.rules.battery.warning_pct == 20
    assert cfg.rules.battery.critical_pct == 10
    assert cfg.rules.altitude.min_m == 25
    assert cfg.rules.altitude.max_m == 45
    assert cfg.rules.telemetry_gap.max_gap_seconds == 40
    assert cfg.rules.night_window.start == "22:00"
    assert cfg.rules.night_window.end == "06:00"
    assert cfg.visits.absence_seconds == 60
    assert cfg.embeddings.backend == "st"
    assert cfg.embeddings.dim == 384
    assert cfg.vector.backend == "auto"
    assert cfg.patrol_start == datetime(2026, 12, 1, 23, 50, tzinfo=UTC)


def test_repo_config_exposes_the_vision_block(cfg):
    vision = cfg.vision
    assert vision.tracking_fps == 10
    assert vision.diff_threshold == 3.0
    assert vision.diff_downscale == 0.25
    assert vision.baseline_every_s == 30
    assert vision.attributes.min_saturation == 60
    assert vision.attributes.central_fraction == 0.5
    assert vision.attributes.black_max_value == 45
    assert vision.attributes.white_min_value == 200
    assert set(vision.zones) == {"main_gate", "dock", "perimeter_fence"}
    assert vision.captioner.events == [
        "new_track",
        "zone_entry",
        "dwell_threshold",
        "motion",
        "baseline",
    ]


def test_vision_block_is_optional(tmp_path, config_path):
    """An older config without ``vision:`` still loads with the defaults."""
    data = copy.deepcopy(_raw(config_path))
    data.pop("vision")
    cfg = load_config(_write(tmp_path, data))
    assert cfg.vision.tracking_fps == 10
    assert cfg.vision.attributes.min_saturation == 60
    assert cfg.vision.attributes.central_fraction == 0.5
    assert cfg.vision.attributes.black_max_value == 45
    assert cfg.vision.attributes.white_min_value == 200
    assert cfg.vision.zone_max_absent_frames == 30


def test_vision_zone_max_absent_frames_must_be_positive(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["vision"]["zone_max_absent_frames"] = 0
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "zone_max_absent_frames" in str(excinfo.value)


def test_vision_zone_must_be_normalised(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["vision"]["zones"]["main_gate"] = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0]]
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "normalised" in str(excinfo.value)


def test_vision_zone_needs_three_vertices(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["vision"]["zones"]["main_gate"] = [[0.0, 0.0], [1.0, 1.0]]
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "at least 3" in str(excinfo.value)


def test_vision_attribute_value_bands_must_be_ordered(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["vision"]["attributes"]["black_max_value"] = 210
    data["vision"]["attributes"]["white_min_value"] = 200
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "black_max_value" in str(excinfo.value)


def test_unknown_key_is_rejected(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["not_a_real_setting"] = 1
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "not_a_real_setting" in str(excinfo.value)


def test_degenerate_night_window_is_rejected(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["rules"]["night_window"] = {"start": "06:00", "end": "06:00", "tz": "UTC"}
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "night_window" in str(excinfo.value)


def test_battery_critical_must_be_below_warning(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["rules"]["battery"] = {"warning_pct": 20, "critical_pct": 30}
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "critical_pct" in str(excinfo.value)


def test_altitude_band_must_be_ordered(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["rules"]["altitude"] = {"min_m": 50, "max_m": 25}
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "altitude" in str(excinfo.value)


def test_frame_interval_must_be_below_dwell_threshold(tmp_path, config_path):
    data = copy.deepcopy(_raw(config_path))
    data["simulator"]["frame_interval_s"] = 60
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "frame_interval_s" in str(excinfo.value)


def test_env_overrides_llm_fields(config_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openrouter/some-model")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    cfg = load_config(config_path)
    assert cfg.llm.model == "openrouter/some-model"
    assert cfg.llm.provider == "openrouter"
    assert cfg.llm.configured is True
    assert "test-key-not-real" not in repr(cfg.llm)


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_parse_clock_accepts_hh_mm_and_seconds():
    assert parse_clock("22:00").hour == 22
    assert parse_clock("06:30:15").second == 15
    with pytest.raises(ConfigError):
        parse_clock("25:00")


def test_time_only_before_patrol_rolls_forward_one_day(cfg):
    # Patrol starts 23:50 on 1 Dec; "00:00" must mean 2 Dec, not 8h earlier.
    resolved = parse_time_value("00:00", patrol_start=cfg.patrol_start)
    assert resolved == datetime(2026, 12, 2, 0, 0, tzinfo=UTC)


def test_time_only_after_patrol_stays_on_the_same_day(cfg):
    resolved = parse_time_value("23:55", patrol_start=cfg.patrol_start)
    assert resolved == datetime(2026, 12, 1, 23, 55, tzinfo=UTC)


def test_time_only_with_explicit_date_never_rolls(cfg):
    resolved = parse_time_value(
        "00:00", patrol_start=cfg.patrol_start, on_date=date(2026, 12, 5)
    )
    assert resolved == datetime(2026, 12, 5, 0, 0, tzinfo=UTC)


def test_iso_timestamps_are_honoured_verbatim(cfg):
    resolved = parse_time_value("2026-12-01T23:59:00Z", patrol_start=cfg.patrol_start)
    assert resolved == datetime(2026, 12, 1, 23, 59, tzinfo=UTC)


def test_naive_iso_timestamp_is_rejected(cfg):
    with pytest.raises(ConfigError):
        parse_time_value("2026-12-01T23:59:00", patrol_start=cfg.patrol_start)


def test_time_window_preserves_missing_bounds(cfg):
    start, end = parse_time_window(None, "00:05", patrol_start=cfg.patrol_start)
    assert start is None
    assert end == datetime(2026, 12, 2, 0, 5, tzinfo=UTC)


def test_reversed_time_window_is_rejected(cfg):
    with pytest.raises(ConfigError):
        parse_time_window("00:10", "00:05", patrol_start=cfg.patrol_start)
