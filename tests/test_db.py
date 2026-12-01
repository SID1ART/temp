"""Schema tests: constraints, FTS synchronisation and deliberate omissions."""

from __future__ import annotations

import json
import sqlite3

import pytest

from drone_agent.db import (
    connect,
    count_rows,
    fetch_frame,
    fetch_window,
    get_meta,
    init_db,
    insert_alerts,
    insert_frames,
    insert_visits,
    schema_version,
    set_meta,
)
from drone_agent.models import Alert, VisitRecord


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "test.db")
    init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def frame_factory(make_frame, make_detection):
    def _make(frame_id=1, ts="2026-12-02T00:00:00+00:00", caption=None, detections=None):
        return make_frame(
            frame_id=frame_id,
            ts=ts,
            caption=caption,
            detections=detections if detections is not None else [make_detection()],
        )

    return _make


def test_init_is_idempotent(conn):
    assert schema_version(conn) == 1
    assert init_db(conn) == 1
    assert count_rows(conn, "frames") == 0


def test_meta_round_trip(conn):
    assert get_meta(conn, "patrol_start") is None
    set_meta(conn, "patrol_start", "2026-12-01T23:50:00+00:00")
    set_meta(conn, "patrol_start", "2026-12-01T23:50:00+00:00")
    assert get_meta(conn, "patrol_start") == "2026-12-01T23:50:00+00:00"


def test_frames_require_telemetry_first(conn, frame_factory):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO frames(frame_id, caption, source) VALUES (?, ?, ?)",
            (1, "orphan", "sim"),
        )


def test_insert_frames_and_objects_counts(conn, frame_factory, make_detection):
    frames = [
        frame_factory(
            frame_id=1,
            detections=[make_detection(track_id="T1", label="truck")],
        ),
        frame_factory(
            frame_id=2,
            ts="2026-12-02T00:00:05+00:00",
            detections=[
                make_detection(track_id="T1", label="truck"),
                make_detection(track_id="P1", label="person"),
            ],
        ),
    ]
    inserted_frames, inserted_objects = insert_frames(conn, frames)
    assert inserted_frames == 2
    assert inserted_objects == 3
    assert count_rows(conn, "frames") == 2
    assert count_rows(conn, "objects") == 3


def test_duplicate_frame_id_is_rejected(conn, frame_factory):
    insert_frames(conn, [frame_factory(frame_id=1)])
    with pytest.raises(sqlite3.IntegrityError):
        insert_frames(conn, [frame_factory(frame_id=1)])


def test_fts_tracks_insert_update_and_delete(conn, frame_factory):
    def matches(term: str) -> int:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM frames_fts WHERE frames_fts MATCH ?", (term,)
        ).fetchone()
        return int(row["n"])

    insert_frames(conn, [frame_factory(frame_id=1, caption="Frame 1: Blue Ford F150 at garage.")])
    assert matches("f150") == 1

    conn.execute("UPDATE frames SET caption = ? WHERE frame_id = ?", ("Frame 1: nothing here.", 1))
    assert matches("f150") == 0
    assert matches("nothing") == 1

    conn.execute("DELETE FROM frames WHERE frame_id = 1")
    assert matches("nothing") == 0


def test_alerts_allow_two_rules_in_one_episode_and_a_repeat(conn):
    """The brief's "one per episode" and "fires again after cooldown" coexist here."""
    episode = "person:P1:main_gate:2026-12-02T00:00:20+00:00"
    base = dict(
        timestamp="2026-12-02T00:00:20+00:00",
        zone="main_gate",
        track_id="P1",
        episode_id=episode,
        frame_id=None,
    )
    alerts = [
        Alert(rule_id="night_person", severity="WARNING", message="night", **base),
        Alert(rule_id="loitering", severity="CRITICAL", message="loiter", **base),
        Alert(
            rule_id="night_person",
            severity="WARNING",
            message="night again",
            evidence={"repeat_index": 2},
            **base,
        ),
    ]
    assert insert_alerts(conn, alerts) == 3
    rows = conn.execute(
        "SELECT rule_id, severity, evidence_json FROM alerts ORDER BY alert_id"
    ).fetchall()
    assert [row["severity"] for row in rows] == ["WARNING", "CRITICAL", "WARNING"]
    assert json.loads(rows[2]["evidence_json"])["repeat_index"] == 2


def test_alerts_require_a_valid_severity(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO alerts(timestamp, rule_id, severity, message, episode_id) "
            "VALUES (?, ?, ?, ?, ?)",
            ("2026-12-02T00:00:00+00:00", "loitering", "SEVERE", "bad", "e1"),
        )


def test_visits_upsert_is_idempotent(conn):
    visit = VisitRecord(
        signature="truck|blue|ford f150",
        label="truck",
        color="blue",
        make="ford f150",
        zone_first="main_gate",
        zone_last="garage",
        start_ts="2026-12-01T23:56:00+00:00",
        end_ts="2026-12-02T00:03:00+00:00",
        frame_count=10,
        detection_count=10,
    )
    assert insert_visits(conn, [visit]) == 1
    assert insert_visits(conn, [visit]) == 1
    assert count_rows(conn, "visits") == 1


def test_fetch_window_is_ordered_and_bounded(conn, frame_factory):
    start = frame_factory(frame_id=1, ts="2026-12-01T23:50:00+00:00")
    middle = frame_factory(frame_id=2, ts="2026-12-02T00:00:00+00:00")
    end = frame_factory(frame_id=3, ts="2026-12-02T00:10:00+00:00")
    insert_frames(conn, [end, start, middle])

    rows = fetch_window(conn, start=start.timestamp, end=middle.timestamp, limit=10)
    assert [row["frame_id"] for row in rows] == [1, 2]

    assert fetch_frame(conn, 2)["caption"].startswith("Frame 2:")
    assert fetch_frame(conn, 99) is None


def test_count_rows_rejects_unknown_tables(conn):
    with pytest.raises(ValueError):
        count_rows(conn, "alerts; DROP TABLE frames")


def test_no_unique_constraint_on_episode_and_rule(conn):
    """A repeat row for the same (episode_id, rule_id) must be accepted."""
    params = (
        "2026-12-02T00:00:20+00:00", "night_person", "WARNING",
        "main_gate", "P1", "night", None,
        "person:P1:main_gate:2026-12-02T00:00:20+00:00", "{}",
    )
    insert = (
        "INSERT INTO alerts(timestamp, rule_id, severity, zone, track_id, message, "
        "frame_id, episode_id, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    conn.execute(insert, params)
    conn.execute(insert, params)
    assert count_rows(conn, "alerts") == 2
