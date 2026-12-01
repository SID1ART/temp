"""Ingest tests: ordering, de-duplication, alert persistence and visits."""

from __future__ import annotations

from datetime import timedelta

import pytest

from drone_agent.db import count_rows, fetch_window, get_meta
from drone_agent.ingest import (
    RULES_NOT_IMPLEMENTED,
    RULES_OK,
    ingest_frames,
    segment_visits,
)
from drone_agent.models import Alert, RuleStats
from drone_agent.simulator import generate_patrol


class FakeEngine:
    """Stands in for the author-owned RuleEngine without touching its stubs."""

    def __init__(self, alerts_by_frame: dict[int, list[Alert]] | None = None) -> None:
        self.stats = RuleStats()
        self.processed: list[int] = []
        self._alerts = alerts_by_frame or {}

    def process(self, frame):
        self.processed.append(frame.frame_id)
        self.stats.frames_seen += 1
        return list(self._alerts.get(frame.frame_id, []))

    def flush(self):
        return []


class RaisingEngine(FakeEngine):
    """Mimics the unimplemented stubs until the author fills them in."""

    def process(self, frame):
        raise NotImplementedError("RuleEngine._passes_confidence is author-owned")


def _truck(make_detection, track_id="T1", **attributes):
    return make_detection(
        track_id=track_id,
        label="truck",
        zone="main_gate",
        confidence=0.93,
        color=attributes.get("color", "blue"),
        make=attributes.get("make", "ford f150"),
    )


def test_out_of_order_frames_are_sorted(cfg, conn, make_frame):
    later = make_frame(frame_id=2, ts="2026-12-02T00:00:05+00:00")
    earlier = make_frame(frame_id=1, ts="2026-12-02T00:00:00+00:00")

    report = ingest_frames([later, earlier], conn, cfg, engine=FakeEngine())

    assert report.reordered == 1
    rows = fetch_window(conn, limit=10)
    assert [row["frame_id"] for row in rows] == [1, 2]


def test_reordered_counts_arrivals_not_positional_shift(cfg, conn, make_frame):
    first = make_frame(frame_id=1, ts="2026-12-02T00:00:00+00:00")
    third = make_frame(frame_id=3, ts="2026-12-02T00:00:10+00:00")
    second = make_frame(frame_id=2, ts="2026-12-02T00:00:05+00:00")

    report = ingest_frames([first, third, second], conn, cfg, engine=FakeEngine())

    assert report.reordered == 1
    rows = fetch_window(conn, limit=10)
    assert [row["frame_id"] for row in rows] == [1, 2, 3]


def test_sorted_input_reports_zero_reordered(cfg, conn, make_frame):
    frames = [
        make_frame(frame_id=index, ts=f"2026-12-02T00:00:0{index}+00:00")
        for index in range(3)
    ]
    report = ingest_frames(frames, conn, cfg, engine=FakeEngine())
    assert report.reordered == 0


def test_duplicate_at_the_end_is_not_counted_as_reordered(cfg, conn, make_frame):
    first = make_frame(frame_id=1, ts="2026-12-02T00:00:00+00:00")
    later = make_frame(frame_id=2, ts="2026-12-02T00:00:05+00:00")

    report = ingest_frames([first, later, first], conn, cfg, engine=FakeEngine())

    assert report.reordered == 0
    assert report.duplicates_skipped == 1


def test_patrol_reports_one_reordered_frame(cfg, conn):
    report = ingest_frames(generate_patrol(cfg), conn, cfg, engine=FakeEngine())
    assert report.reordered == 1


def test_duplicate_frame_ids_are_skipped_once(cfg, conn, make_frame):
    frame = make_frame(frame_id=7)
    report = ingest_frames([frame, frame, frame], conn, cfg, engine=FakeEngine())
    assert report.frames_inserted == 1
    assert report.duplicates_skipped == 2
    assert count_rows(conn, "frames") == 1


def test_reingest_is_idempotent(cfg, conn, make_frame):
    frames = [make_frame(frame_id=1), make_frame(frame_id=2, ts="2026-12-02T00:00:05+00:00")]
    ingest_frames(frames, conn, cfg, engine=FakeEngine())
    second = ingest_frames(frames, conn, cfg, engine=FakeEngine())
    assert second.frames_inserted == 0
    assert second.duplicates_skipped == 2
    assert count_rows(conn, "frames") == 2


def test_empty_frame_inserts_no_objects(cfg, conn, make_frame):
    frames = [make_frame(frame_id=1, detections=[])]
    report = ingest_frames(frames, conn, cfg, engine=FakeEngine())
    assert report.detections_inserted == 0
    assert count_rows(conn, "objects") == 0


def test_engine_alerts_are_persisted(cfg, conn, make_frame):
    frame = make_frame(frame_id=1)
    alert = Alert(
        timestamp=frame.timestamp,
        rule_id="night_person",
        severity="WARNING",
        message="Person detected on property at night, main gate, 00:00.",
        episode_id="person:P1:main_gate:2026-12-02T00:00:00+00:00",
        frame_id=1,
    )
    report = ingest_frames(
        [frame], conn, cfg, engine=FakeEngine(alerts_by_frame={1: [alert]})
    )
    assert report.alerts == [alert]
    assert count_rows(conn, "alerts") == 1


def test_strict_mode_raises_on_unimplemented_rules(cfg, conn, make_frame):
    with pytest.raises(NotImplementedError):
        ingest_frames([make_frame()], conn, cfg, engine=RaisingEngine(), strict_rules=True)


def test_tolerant_mode_records_the_status(cfg, conn, make_frame):
    report = ingest_frames([make_frame()], conn, cfg, engine=RaisingEngine())
    assert report.rules_status == RULES_NOT_IMPLEMENTED
    assert report.rules_status != RULES_OK


def test_visits_split_when_absence_exceeds_threshold(cfg):
    make = lambda frame_id, offset: _visit_frame(cfg, frame_id, offset)  # noqa: E731
    visits = segment_visits([make(1, 0), make(2, 5), make(3, 780)], cfg.visits.absence_seconds)
    assert len(visits) == 2
    assert visits[0].frame_count == 2
    assert visits[1].frame_count == 1
    assert visits[0].signature == "truck|blue|ford f150"


def test_patrol_ingest_records_two_f150_visits_and_health_alerts(cfg, conn):
    patrol = generate_patrol(cfg)
    report = ingest_frames(patrol, conn, cfg, engine=RaisingEngine())

    assert report.rules_status == RULES_NOT_IMPLEMENTED
    visits = conn.execute(
        "SELECT COUNT(*) AS n FROM visits WHERE signature = ?", ("truck|blue|ford f150",)
    ).fetchone()["n"]
    assert visits == 2

    rule_ids = {
        row["rule_id"] for row in conn.execute("SELECT rule_id FROM alerts").fetchall()
    }
    assert rule_ids == {"low_battery", "altitude_out_of_range", "telemetry_gap"}


def test_patrol_start_is_written_to_meta(cfg, conn):
    report = ingest_frames(generate_patrol(cfg), conn, cfg, engine=FakeEngine())
    assert report.frames_inserted == 293
    assert get_meta(conn, "patrol_start") is not None
    assert get_meta(conn, "patrol_start").startswith("2026-12-01T23:50:00")


def test_counters_match_the_database(cfg, conn):
    report = ingest_frames(generate_patrol(cfg), conn, cfg, engine=FakeEngine())
    assert report.frames_inserted == count_rows(conn, "frames")
    assert report.visits_recorded == count_rows(conn, "visits")
    assert report.frames_inserted + report.duplicates_skipped == report.frames_read


def _visit_frame(cfg, frame_id: int, offset_s: int):
    from drone_agent.models import Detection, FrameRecord

    return FrameRecord(
        frame_id=frame_id,
        timestamp=cfg.patrol_start + timedelta(seconds=offset_s),
        zone="main_gate",
        lat=51.5,
        lon=-0.12,
        altitude_m=32,
        battery_pct=90,
        caption=f"Frame {frame_id}: Blue Ford F150 at main gate.",
        detections=[
            Detection(
                track_id="T1",
                label="truck",
                confidence=0.93,
                zone="main_gate",
                attributes={"color": "blue", "make": "ford f150"},
            )
        ],
    )


def test_visit_records_carry_zone_progression(cfg):
    visits = segment_visits(
        [_visit_frame(cfg, 1, 0), _visit_frame(cfg, 2, 5)],
        cfg.visits.absence_seconds,
    )
    assert visits[0].zone_first == "main_gate"
    assert visits[0].start_ts == cfg.patrol_start
    assert visits[0].end_ts == cfg.patrol_start + timedelta(seconds=5)
