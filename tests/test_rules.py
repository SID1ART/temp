"""Rule tests.

Two kinds of test live here:

* ``rules_core`` tests describe the behaviour the author owns. They fail until
  the corresponding stubs in ``rules.py`` are implemented, which makes
  ``pytest -m rules_core`` a readable to-do list rather than an abstraction.
* unmarked tests cover the shared infrastructure (cooldown, graduated bands,
  check selection). These must pass from Phase 0 onwards.

Nothing here needs a database, a network or a model download.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from drone_agent.rules import RuleEngine

BASE = datetime.fromisoformat("2026-12-02T00:00:00+00:00")


def _at(seconds: float) -> datetime:
    return BASE + timedelta(seconds=seconds)


def _person_frames(make_frame, make_detection, *, count: int, start_s: float = 20, step: int = 5):
    """A person standing still in main gate, one frame every ``step`` seconds."""
    frames = []
    for index in range(count):
        ts = _at(start_s + index * step)
        frames.append(
            make_frame(
                frame_id=100 + index,
                ts=ts,
                zone="main_gate",
                detections=[make_detection(track_id="P1", zone="main_gate", confidence=0.92)],
            )
        )
    return frames


# --------------------------------------------------------------------------- #
# Shared infrastructure: must pass now
# --------------------------------------------------------------------------- #


def test_only_core_checks_run_when_optional_rules_are_disabled(cfg):
    engine = RuleEngine(cfg.rules)
    names = [check.__name__ for check in engine._active_checks()]
    assert names == [
        "_check_night_person",
        "_check_loitering",
        "_check_restricted_zone",
        "_check_reentry",
    ]


def test_cooldown_suppresses_then_allows_a_repeat(cfg, make_frame):
    engine = RuleEngine(cfg.rules)
    episode = "person:P1:main_gate:2026-12-02T00:00:00+00:00"

    first = engine._emit(
        rule_id="night_person",
        severity="WARNING",
        frame=make_frame(frame_id=1, ts=_at(0)),
        message="Person detected on property at night, main gate, 00:00.",
        episode_id=episode,
    )
    suppressed = engine._emit(
        rule_id="night_person",
        severity="WARNING",
        frame=make_frame(frame_id=2, ts=_at(60)),
        message="Person detected on property at night, main gate, 00:01.",
        episode_id=episode,
    )
    reopened = engine._emit(
        rule_id="night_person",
        severity="WARNING",
        frame=make_frame(frame_id=3, ts=_at(370)),
        message="Person detected on property at night, main gate, 00:06.",
        episode_id=episode,
    )

    assert first is not None
    assert suppressed is None
    assert reopened is not None
    assert reopened.evidence["repeat_index"] == 2
    assert engine.stats.emitted == 2
    assert engine.stats.suppressed_by_cooldown == 1


def test_band_state_escalates_once_and_rearms(cfg):
    engine = RuleEngine(cfg.rules)
    bands = [(20, "WARNING"), (10, "CRITICAL")]

    assert engine._band_state("low_battery", 25.0, bands) is None
    assert engine._band_state("low_battery", 18.0, bands) == "WARNING"
    assert engine._band_state("low_battery", 19.0, bands) is None      # still WARNING
    assert engine._band_state("low_battery", 9.0, bands) == "CRITICAL"
    assert engine._band_state("low_battery", 8.0, bands) is None       # still CRITICAL
    assert engine._band_state("low_battery", 26.0, bands) is None      # re-armed
    assert engine._band_state("low_battery", 18.0, bands) == "WARNING"
    assert engine.stats.escalated == 1


def test_night_window_wraps_midnight_and_uses_configured_timezone(cfg):
    engine = RuleEngine(cfg.rules)
    assert engine._is_night(_at(0)) is True            # 00:00
    assert engine._is_night(_at(23 * 3600)) is True    # 23:00
    assert engine._is_night(_at(12 * 3600)) is False   # 12:00


# --------------------------------------------------------------------------- #
# Author-owned behaviour: deliberately failing until rules.py is implemented
# --------------------------------------------------------------------------- #


@pytest.mark.rules_core
def test_confidence_gate_ignores_low_confidence(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frame = make_frame(
        frame_id=1,
        ts=_at(0),
        detections=[make_detection(track_id="P9", zone="main_gate", confidence=0.40)],
    )
    assert engine.process(frame) == []
    assert engine.stats.gated_low_confidence == 1


@pytest.mark.rules_core
def test_night_person_emits_one_warning(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frame = make_frame(
        frame_id=1,
        ts=_at(20),
        detections=[make_detection(track_id="P1", zone="main_gate", confidence=0.92)],
    )
    alerts = engine.process(frame)
    assert len(alerts) == 1
    assert alerts[0].rule_id == "night_person"
    assert alerts[0].severity == "WARNING"
    assert alerts[0].message == "Person detected on property at night, main gate, 00:00."


@pytest.mark.rules_core
def test_loitering_escalates_the_same_episode(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    alerts = []
    # 00:00:20 -> 00:01:10, crossing the 45 s dwell threshold at 00:01:05.
    for frame in _person_frames(make_frame, make_detection, count=11):
        alerts.extend(engine.process(frame))

    by_rule = {alert.rule_id: alert for alert in alerts}
    assert set(by_rule) == {"night_person", "loitering"}
    assert by_rule["night_person"].severity == "WARNING"
    assert by_rule["loitering"].severity == "CRITICAL"
    assert by_rule["loitering"].message == "Person loitering at main gate, 00:01."
    assert by_rule["night_person"].episode_id == by_rule["loitering"].episode_id


@pytest.mark.rules_core
def test_loitering_does_not_fire_before_the_dwell_threshold(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    alerts = []
    # 00:00:20 -> 00:00:55 is 35 s of dwell, under the 45 s threshold.
    for frame in _person_frames(make_frame, make_detection, count=8):
        alerts.extend(engine.process(frame))
    assert [alert.rule_id for alert in alerts] == ["night_person"]


@pytest.mark.rules_core
def test_restricted_zone_entry_fires_once(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frame = make_frame(
        frame_id=500,
        ts=_at(12 * 60),
        zone="perimeter_fence",
        detections=[
            make_detection(track_id="P2", zone="perimeter_fence", confidence=0.88)
        ],
    )
    alerts = [a for a in engine.process(frame) if a.rule_id == "restricted_zone_entry"]
    assert len(alerts) == 1
    assert alerts[0].message == "Person entered perimeter fence zone, 00:12."


@pytest.mark.rules_core
def test_restricted_zone_ignores_low_confidence(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frame = make_frame(
        frame_id=501,
        ts=_at(4 * 60 + 40),
        zone="perimeter_fence",
        detections=[
            make_detection(track_id="P9", zone="perimeter_fence", confidence=0.40)
        ],
    )
    assert engine.process(frame) == []


@pytest.mark.rules_core
def test_reentry_fires_for_same_vehicle_under_new_track_id(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    first = make_frame(
        frame_id=1,
        ts=datetime.fromisoformat("2026-12-01T23:56:00+00:00"),
        detections=[
            make_detection(
                track_id="T1", label="truck", zone="main_gate",
                confidence=0.93, color="blue", make="ford f150",
            )
        ],
    )
    returning = make_frame(
        frame_id=200,
        ts=datetime.fromisoformat("2026-12-02T00:09:00+00:00"),
        detections=[
            make_detection(
                track_id="T7", label="truck", zone="main_gate",
                confidence=0.91, color="blue", make="ford f150",
            )
        ],
    )
    alerts = engine.process(first) + engine.process(returning)
    reentry = [alert for alert in alerts if alert.rule_id == "vehicle_reentry"]
    assert len(reentry) == 1
    assert reentry[0].message == (
        "Blue Ford F150 re-entered via main gate, 00:09 (first seen 23:56)."
    )


@pytest.mark.rules_core
def test_reentry_ignores_a_different_vehicle(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    first = make_frame(
        frame_id=1,
        ts=datetime.fromisoformat("2026-12-01T23:56:00+00:00"),
        detections=[
            make_detection(
                track_id="T1", label="truck", zone="main_gate",
                confidence=0.93, color="blue", make="ford f150",
            )
        ],
    )
    other = make_frame(
        frame_id=200,
        ts=datetime.fromisoformat("2026-12-02T00:09:00+00:00"),
        detections=[
            make_detection(
                track_id="T8", label="truck", zone="main_gate",
                confidence=0.90, color="red", make="toyota hilux",
            )
        ],
    )
    alerts = engine.process(first) + engine.process(other)
    assert [alert.rule_id for alert in alerts if alert.rule_id == "vehicle_reentry"] == []


@pytest.mark.rules_core
def test_episode_id_is_stable_for_one_presence(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    alerts = []
    for frame in _person_frames(make_frame, make_detection, count=3):
        alerts.extend(engine.process(frame))
    assert len({alert.episode_id for alert in alerts}) == 1
    assert alerts[0].episode_id.startswith("person:P1:main_gate:")


# --------------------------------------------------------------------------- #
# Deferred rules: interface exists, logic deliberately absent
# --------------------------------------------------------------------------- #


@pytest.mark.skip(reason="deferred: vehicle_blocking_gate is disabled in config.yaml")
def test_vehicle_blocking_gate_deferred():
    ...


@pytest.mark.skip(reason="deferred: group_of_people_night is disabled in config.yaml")
def test_group_of_people_night_deferred():
    ...


# --------------------------------------------------------------------------- #
# Behaviour added with the implementation: dropouts, new tracks, windows
# --------------------------------------------------------------------------- #


def _truck(make_frame, make_detection, ts, track_id, *, color="blue", make="ford f150", fid=1):
    return make_frame(
        frame_id=fid,
        ts=ts,
        zone="main_gate",
        detections=[
            make_detection(
                track_id=track_id, label="truck", zone="main_gate",
                confidence=0.9, color=color, make=make,
            )
        ],
    )


def test_one_empty_frame_does_not_split_a_dwell_episode(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frames = _person_frames(make_frame, make_detection, count=11)
    frames[5] = make_frame(frame_id=999, ts=frames[5].timestamp, zone="main_gate", detections=[])
    alerts = []
    for frame in frames:
        alerts.extend(engine.process(frame))
    assert sorted(a.rule_id for a in alerts) == ["loitering", "night_person"]
    assert len({a.episode_id for a in alerts}) == 1


def test_a_long_absence_starts_a_new_episode(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    first = _person_frames(make_frame, make_detection, count=2, start_s=20)
    later = _person_frames(make_frame, make_detection, count=2, start_s=20 + 60)
    ids = []
    for frame in first + later:
        ids.extend(a.episode_id for a in engine.process(frame) if a.rule_id == "night_person")
    assert len(ids) == 2 and ids[0] != ids[1]


def test_loitering_threshold_is_inclusive(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    alerts = []
    for frame in _person_frames(make_frame, make_detection, count=10):  # 20 s .. 65 s
        alerts.extend(engine.process(frame))
    loitering = [a for a in alerts if a.rule_id == "loitering"]
    assert len(loitering) == 1 and loitering[0].evidence["measured_seconds"] == 45.0


def test_same_track_returning_after_a_gap_is_not_a_reentry(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    t0 = datetime.fromisoformat("2026-12-02T12:00:00+00:00")
    out = engine.process(_truck(make_frame, make_detection, t0, "T1"))
    out += engine.process(_truck(make_frame, make_detection, t0 + timedelta(minutes=5), "T1"))
    assert [a for a in out if a.rule_id == "vehicle_reentry"] == []


def test_brief_dropout_with_new_track_id_is_not_a_reentry(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    t0 = datetime.fromisoformat("2026-12-02T12:00:00+00:00")
    out = engine.process(_truck(make_frame, make_detection, t0, "T1"))
    out += engine.process(_truck(make_frame, make_detection, t0 + timedelta(seconds=10), "T2"))
    assert [a for a in out if a.rule_id == "vehicle_reentry"] == []


def test_reentry_after_the_window_is_not_reported(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    t0 = datetime.fromisoformat("2026-12-02T12:00:00+00:00")
    out = engine.process(_truck(make_frame, make_detection, t0, "T1"))
    late = t0 + timedelta(minutes=cfg.rules.reentry.window_minutes + 5)
    out += engine.process(_truck(make_frame, make_detection, late, "T2"))
    assert [a for a in out if a.rule_id == "vehicle_reentry"] == []


def test_reentry_by_day_still_fires(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    t0 = datetime.fromisoformat("2026-12-02T12:00:00+00:00")
    out = engine.process(_truck(make_frame, make_detection, t0, "T1"))
    out += engine.process(_truck(make_frame, make_detection, t0 + timedelta(minutes=6), "T2"))
    assert [a.rule_id for a in out] == ["vehicle_reentry"]


def test_confidence_gate_is_inclusive_at_the_threshold(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    exact = make_detection(track_id="P1", zone="main_gate", confidence=cfg.rules.min_confidence)
    assert engine._passes_confidence(exact) is True