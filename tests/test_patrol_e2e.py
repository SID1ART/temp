"""End-to-end patrol test with the real rule engine (author-owned rules).

This module is marked ``rules_core`` because it exercises the decisions the
author writes, and it fails until they land. Unlike the unit tests, it never
validates the engine in isolation: it ingests the full 25-minute patrol and
asserts the complete alert list the scripted events should produce, including
the negatives.

The expected list is the story told by ``simulator.SCRIPT``:

* the blue F150 arrives at 23:56 and returns as T7 at 00:09 -> one re-entry;
* a person dwells at the main gate from 00:00:20 -> night_person WARNING, then
  loitering CRITICAL once 45 s of dwell has passed (00:01);
* a 0.40-confidence person at the perimeter fence -> gated, no alert;
* a white delivery van passes once -> no alert;
* a person enters the dock at 00:12 -> night_person plus restricted_zone_entry;
* a 62 m frame at 00:06 -> altitude_out_of_range;
* a 45 s observed telemetry interval at 00:11 -> telemetry_gap;
* battery crosses 20 % at 00:13:50 -> low_battery WARNING.

Times are asserted to the minute on purpose: at 5-second frame spacing, a dwell
threshold of 45 s can fire at 00:01:05 or 00:01:10 depending on strict ``>`` or
``>=``, and both are the same human event. Everything else is exact.
"""

from __future__ import annotations

import pytest

from drone_agent.db import fetch_alerts
from drone_agent.ingest import ingest_frames
from drone_agent.rules import RuleEngine
from drone_agent.simulator import generate_patrol

pytestmark = pytest.mark.rules_core

EXPECTED = [
    ("00:00", "night_person", "WARNING"),
    ("00:01", "loitering", "CRITICAL"),
    ("00:06", "altitude_out_of_range", "WARNING"),
    ("00:09", "vehicle_reentry", "WARNING"),
    ("00:11", "telemetry_gap", "WARNING"),
    ("00:12", "night_person", "WARNING"),
    ("00:12", "restricted_zone_entry", "WARNING"),
    ("00:13", "low_battery", "WARNING"),
]


def _patrol_alerts(cfg, conn):
    """Ingest the full patrol and return the stored alerts.

    Ingest uses ``strict_rules=True`` so an unimplemented stub fails the calling
    test with its own message instead of quietly returning health alerts only.
    """
    report = ingest_frames(
        generate_patrol(cfg),
        conn,
        cfg,
        engine=RuleEngine(cfg.rules),
        strict_rules=True,
    )
    assert report.rules_status == "ok"
    return fetch_alerts(conn)


def test_full_patrol_produces_exactly_the_scripted_alerts(cfg, conn):
    observed = [
        (alert.timestamp.strftime("%H:%M"), alert.rule_id, alert.severity)
        for alert in _patrol_alerts(cfg, conn)
    ]
    assert observed == EXPECTED


def test_person_escalation_is_one_episode_with_two_rows(cfg, conn):
    person = [
        alert
        for alert in _patrol_alerts(cfg, conn)
        if alert.rule_id in {"night_person", "loitering"} and alert.zone == "main_gate"
    ]
    assert [alert.rule_id for alert in person] == ["night_person", "loitering"]
    assert len({alert.episode_id for alert in person}) == 1
    assert person[0].severity == "WARNING"
    assert person[1].severity == "CRITICAL"


def test_negatives_never_alert(cfg, conn):
    alerts = _patrol_alerts(cfg, conn)
    # P9 is below min_confidence, V2 passes once and T1's first entry is not a return.
    assert all(alert.track_id != "P9" for alert in alerts)
    assert all(alert.track_id != "V2" for alert in alerts)
    assert sum(alert.rule_id == "vehicle_reentry" for alert in alerts) == 1

    reentry = next(alert for alert in alerts if alert.rule_id == "vehicle_reentry")
    assert reentry.message == (
        "Blue Ford F150 re-entered via main gate, 00:09 (first seen 23:56)."
    )


def test_restricted_zone_fires_once_for_the_dock(cfg, conn):
    restricted = [
        alert for alert in _patrol_alerts(cfg, conn) if alert.rule_id == "restricted_zone_entry"
    ]
    assert len(restricted) == 1
    assert restricted[0].zone == "dock"
    assert restricted[0].message == "Person entered dock zone, 00:12."


def test_health_alerts_report_the_measured_values(cfg, conn):
    by_rule = {alert.rule_id: alert for alert in _patrol_alerts(cfg, conn)}

    assert by_rule["telemetry_gap"].message == "No telemetry for 45 s."
    assert by_rule["altitude_out_of_range"].message == "Altitude 62 m outside 25-45 m band."
    assert by_rule["low_battery"].message.startswith("Battery ")
    assert by_rule["low_battery"].evidence["threshold"] == 20
