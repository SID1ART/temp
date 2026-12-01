"""Event log formatting: exact strings, pinned so the demo cannot drift."""

from __future__ import annotations

from datetime import UTC, datetime

from drone_agent.eventlog import EventLogger, format_alert, format_event
from drone_agent.models import Alert, Detection, FrameRecord


def _frame(ts: str = "2026-12-02T00:12:00+00:00", detections=None, **overrides):
    payload = dict(
        frame_id=1,
        timestamp=datetime.fromisoformat(ts),
        zone="garage",
        lat=51.5074,
        lon=-0.1278,
        altitude_m=30,
        battery_pct=90,
        caption="Frame 1: Blue Ford F150 at garage.",
        detections=[] if detections is None else detections,
    )
    payload.update(overrides)
    return FrameRecord(**payload)


def _detection(**overrides):
    payload = dict(
        track_id="T1",
        label="truck",
        confidence=0.93,
        zone="garage",
        attributes={"color": "blue", "make": "ford f150"},
    )
    payload.update(overrides)
    return Detection(**payload)


def test_format_event_names_the_object_and_the_zone():
    line = format_event(_frame(), _detection())
    assert line == "Blue Ford F150 spotted at garage, 00:12."


def test_format_event_renders_midnight_as_zero_zero():
    frame = _frame(ts="2026-12-02T00:00:00+00:00", zone="main_gate")
    line = format_event(frame, _detection(label="person", attributes={}, zone=None))
    assert line == "Person spotted at main gate, 00:00."


def test_format_alert_is_pipe_delimited_and_explains_itself():
    alert = Alert(
        timestamp=datetime(2026, 12, 2, 0, 1, tzinfo=UTC),
        rule_id="loitering",
        severity="CRITICAL",
        zone="main_gate",
        message="Person loitering at main gate, 00:01.",
        episode_id="person:P1:main_gate:2026-12-02T00:00:20+00:00",
    )
    assert format_alert(alert) == (
        "00:01 | CRITICAL | loitering | main gate | "
        "Person loitering at main gate, 00:01."
    )


def test_format_alert_handles_a_missing_zone():
    alert = Alert(
        timestamp=datetime(2026, 12, 2, 0, 2, tzinfo=UTC),
        rule_id="telemetry_gap",
        severity="WARNING",
        message="No telemetry for 45 s.",
        episode_id="drone:telemetry_gap:2026-12-02T00:01:15+00:00",
    )
    assert "| unknown zone |" in format_alert(alert)


def test_event_logger_writes_a_file_without_duplicating_lines(tmp_path, caplog):
    path = tmp_path / "events.log"
    path.write_text("stale\n", encoding="utf-8")

    logger = EventLogger(path)
    written = logger.log_frame(_frame(detections=[_detection()]))
    assert written == ["Blue Ford F150 spotted at garage, 00:12."]
    logger.log_alert(
        Alert(
            timestamp=datetime(2026, 12, 2, 0, 12, tzinfo=UTC),
            rule_id="restricted_zone_entry",
            severity="WARNING",
            zone="dock",
            message="Person entered dock zone, 00:12.",
            episode_id="person:P3:dock:2026-12-02T00:12:00+00:00",
        )
    )

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "Blue Ford F150 spotted at garage, 00:12.",
        "00:12 | WARNING | restricted_zone_entry | dock | "
        "Person entered dock zone, 00:12.",
    ]


def test_event_logger_without_a_path_only_logs(caplog):
    with caplog.at_level("INFO"):
        lines = EventLogger().log_frame(_frame(detections=[_detection()]))
    assert lines == ["Blue Ford F150 spotted at garage, 00:12."]
    assert "Blue Ford F150 spotted at garage, 00:12." in caplog.text
