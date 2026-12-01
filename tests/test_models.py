"""Model contract tests: normalisation, UTC enforcement, episode identity."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from drone_agent.models import (
    Alert,
    Detection,
    RuleStats,
    human_zone,
    normalise_text,
)


def test_detection_signature_is_normalised(make_detection):
    det = make_detection(
        label="Truck",
        track_id="T1",
        color="Blue",
        make="Ford   F150",
    )
    assert det.signature() == ("truck", "blue", "ford f150")
    assert det.signature_key() == "truck|blue|ford f150"


def test_detection_attributes_are_trimmed_and_lowercased(make_detection):
    det = make_detection(color="  Blue ", make=" FOrd F150 ", type=" Pickup ")
    assert det.attributes == {"color": "blue", "make": "ford f150", "type": "pickup"}


def test_detection_subject_reads_like_a_report(make_detection):
    assert make_detection(label="truck", color="blue", make="ford f150").subject() == (
        "Blue Ford F150"
    )
    assert make_detection(label="person").subject() == "Person"


def test_confidence_bounds_are_enforced():
    with pytest.raises(ValidationError):
        Detection(track_id="X1", label="person", confidence=1.4)
    with pytest.raises(ValidationError):
        Detection(track_id="X1", label="person", confidence=-0.1)


def test_naive_timestamp_is_rejected(make_frame):
    with pytest.raises(ValidationError):
        make_frame(ts=datetime(2026, 12, 2, 0, 0, 0))


def test_timestamps_are_normalised_to_utc(make_frame):
    frame = make_frame(ts="2026-12-02T01:00:00+01:00")
    assert frame.timestamp == datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
    assert frame.timestamp.utcoffset().total_seconds() == 0


def test_midnight_clock_renders_as_00_00(make_frame):
    frame = make_frame(ts="2026-12-02T00:00:20+00:00")
    assert frame.hhmm == "00:00"


def test_alert_requires_an_episode_id(make_frame):
    frame = make_frame()
    with pytest.raises(ValidationError):
        Alert(
            timestamp=frame.timestamp,
            rule_id="night_person",
            severity="WARNING",
            message="Person detected on property at night, main gate, 00:00.",
        )


def test_alert_accepts_numeric_and_text_evidence(make_frame):
    frame = make_frame()
    alert = Alert(
        timestamp=frame.timestamp,
        rule_id="loitering",
        severity="CRITICAL",
        message="Person loitering at main gate, 00:01.",
        episode_id="person:P1:main_gate:2026-12-02T00:00:20+00:00",
        evidence={"measured_seconds": 62, "threshold_seconds": 45.0, "rule_note": None},
    )
    assert alert.evidence["measured_seconds"] == 62
    assert alert.evidence["rule_note"] is None


def test_with_detections_does_not_mutate_the_original(make_frame, make_detection):
    original = make_frame(detections=[make_detection()])
    filtered = original.with_detections([])
    assert len(original.detections) == 1
    assert filtered.detections == []


def test_human_zone_and_normalise_text_helpers():
    assert human_zone("main_gate") == "main gate"
    assert human_zone(None) == "unknown zone"
    assert normalise_text("  Ford \t F150 \n") == "ford f150"


def test_rule_stats_reset_clears_counters():
    stats = RuleStats(emitted=4, gated_low_confidence=2)
    stats.reset()
    assert stats.emitted == 0
    assert stats.gated_low_confidence == 0


def test_frame_caption_is_required(make_frame):
    with pytest.raises(ValidationError):
        make_frame(caption=" ")
