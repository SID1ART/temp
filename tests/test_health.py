"""Drone-health rule tests: bands, re-arm and the strict gap comparison."""

from __future__ import annotations

from datetime import timedelta

import pytest

from drone_agent.health import (
    ALTITUDE_MSG,
    BATTERY_CRITICAL_MSG,
    BATTERY_WARNING_MSG,
    TELEMETRY_GAP_MSG,
    HealthMonitor,
)


@pytest.fixture
def monitor(cfg):
    return HealthMonitor(cfg.rules)


def test_battery_warns_then_escalates_without_spamming(cfg, make_frame):
    monitor = HealthMonitor(cfg.rules)
    start = cfg.patrol_start

    assert monitor.check(make_frame(ts=start, battery_pct=25)) == []

    warning = monitor.check(make_frame(ts=start + timedelta(seconds=5), battery_pct=19))
    assert len(warning) == 1
    assert warning[0].rule_id == "low_battery"
    assert warning[0].severity == "WARNING"
    assert warning[0].message == "Battery 19.0%, return to dock."
    assert warning[0].evidence == {"measured": 19, "threshold": 20}

    # Stable inside the same band: no repeat.
    assert monitor.check(make_frame(ts=start + timedelta(seconds=10), battery_pct=17)) == []

    critical = monitor.check(make_frame(ts=start + timedelta(seconds=15), battery_pct=9))
    assert len(critical) == 1
    assert critical[0].severity == "CRITICAL"
    assert critical[0].message == "Battery 9.0%, return to dock now."

    # Stay critical, do not re-fire.
    assert monitor.check(make_frame(ts=start + timedelta(seconds=20), battery_pct=8)) == []


def test_battery_rearms_after_recovery(cfg, make_frame):
    monitor = HealthMonitor(cfg.rules)
    start = cfg.patrol_start
    monitor.check(make_frame(ts=start, battery_pct=18))
    assert monitor.check(make_frame(ts=start + timedelta(seconds=5), battery_pct=40)) == []
    again = monitor.check(make_frame(ts=start + timedelta(seconds=10), battery_pct=18))
    assert len(again) == 1
    assert again[0].severity == "WARNING"


def test_altitude_fires_once_per_breach_and_rearms(cfg, make_frame):
    monitor = HealthMonitor(cfg.rules)
    start = cfg.patrol_start

    assert monitor.check(make_frame(ts=start, altitude_m=32)) == []

    breach = monitor.check(make_frame(ts=start + timedelta(seconds=5), altitude_m=62))
    assert len(breach) == 1
    assert breach[0].rule_id == "altitude_out_of_range"
    assert breach[0].message == "Altitude 62 m outside 25-45 m band."
    assert breach[0].evidence == {"measured": 62, "threshold_min": 25, "threshold_max": 45}

    assert monitor.check(make_frame(ts=start + timedelta(seconds=10), altitude_m=63)) == []
    assert monitor.check(make_frame(ts=start + timedelta(seconds=15), altitude_m=32)) == []

    again = monitor.check(make_frame(ts=start + timedelta(seconds=20), altitude_m=62))
    assert len(again) == 1


def test_telemetry_gap_is_strictly_greater_than_threshold(cfg, make_frame):
    monitor = HealthMonitor(cfg.rules)
    start = cfg.patrol_start
    assert cfg.rules.telemetry_gap.max_gap_seconds == 40

    monitor.check(make_frame(ts=start))
    assert monitor.check(make_frame(ts=start + timedelta(seconds=40))) == []
    alert = monitor.check(make_frame(ts=start + timedelta(seconds=81)))
    assert len(alert) == 1
    assert alert[0].rule_id == "telemetry_gap"
    assert alert[0].message == "No telemetry for 41 s."


def test_sixty_second_gap_reports_the_observed_interval(cfg, make_frame):
    monitor = HealthMonitor(cfg.rules)
    start = cfg.patrol_start
    monitor.check(make_frame(ts=start))
    alert = monitor.check(make_frame(ts=start + timedelta(seconds=60)))
    assert alert[0].message == "No telemetry for 60 s."


def test_message_templates_match_the_brief(cfg):
    assert BATTERY_WARNING_MSG.format(measured=19) == "Battery 19.0%, return to dock."
    assert BATTERY_CRITICAL_MSG.format(measured=9) == "Battery 9.0%, return to dock now."
    assert ALTITUDE_MSG.format(measured=62, min_m=25, max_m=45) == (
        "Altitude 62 m outside 25-45 m band."
    )
    assert TELEMETRY_GAP_MSG.format(measured=45) == "No telemetry for 45 s."
