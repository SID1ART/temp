"""Summaries: exact templates, relative boundaries, idempotence and LLM fallback."""

from __future__ import annotations

from datetime import UTC, datetime

from drone_agent.db import count_rows, fetch_summaries, insert_alerts, insert_frames, set_meta
from drone_agent.ingest import ingest_frames
from drone_agent.models import Alert
from drone_agent.simulator import generate_patrol
from drone_agent.summarizer import (
    build_summaries,
    count_by_level,
    format_level_counts,
    patrol_bounds,
    video_summary,
    write_summaries,
)

PATROL_START = "2026-12-02T00:00:00+00:00"


def _seed(conn, make_frame, make_detection):
    set_meta(conn, "patrol_start", PATROL_START)
    insert_frames(
        conn,
        [
            make_frame(
                frame_id=1,
                ts="2026-12-02T00:00:10+00:00",
                zone="main_gate",
                detections=[make_detection(track_id="P1", label="person")],
            ),
            make_frame(
                frame_id=2,
                ts="2026-12-02T00:00:20+00:00",
                zone="dock",
                detections=[make_detection(track_id="P1", label="person", zone="dock")],
            ),
            make_frame(
                frame_id=3,
                ts="2026-12-02T00:00:30+00:00",
                zone="main_gate",
                detections=[make_detection(track_id="T1", label="truck")],
            ),
        ],
    )
    insert_alerts(
        conn,
        [
            Alert(
                timestamp=datetime(2026, 12, 2, 0, 0, 15, tzinfo=UTC),
                rule_id="night_person",
                severity="WARNING",
                message="Person P1 at main_gate at night.",
                episode_id="night_person:P1:main_gate:2026-12-02T00:00:10+00:00",
                zone="main_gate",
                track_id="P1",
                frame_id=1,
            )
        ],
    )


def test_patrol_bounds_come_from_meta(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)
    start, last = patrol_bounds(conn, cfg)
    assert start == datetime.fromisoformat(PATROL_START)
    assert last == datetime.fromisoformat("2026-12-02T00:00:30+00:00")


def test_interval_summary_text_is_exact(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)
    rows = build_summaries(conn, cfg)
    interval = [row for row in rows if row.level == "interval"]

    assert len(interval) == 1
    assert interval[0].text == (
        "00:00-00:01: 3 frames, 1 person, 1 truck, 1 alert (night_person WARNING)."
    )


def test_rolling_and_final_rows_are_built(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)
    rows = build_summaries(conn, cfg)
    rolling = [row for row in rows if row.level == "rolling"]
    final = [row for row in rows if row.level == "final"]

    assert len(rolling) == 1
    assert rolling[0].start_ts == datetime.fromisoformat(PATROL_START)
    assert rolling[0].end_ts == datetime.fromisoformat("2026-12-02T00:01:00+00:00")
    assert len(final) == 1
    assert final[0].text == (
        "The 1-minute patrol logged 3 frames and 1 alert, "
        "the most severe being night_person WARNING at 00:00."
    )


def test_writing_twice_is_idempotent(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)
    rows = build_summaries(conn, cfg)

    assert write_summaries(conn, rows) == len(rows)
    first_count = count_rows(conn, "summaries")
    assert write_summaries(conn, rows) == len(rows)
    assert count_rows(conn, "summaries") == first_count
    assert len(fetch_summaries(conn, "interval")) == 1


def test_empty_database_builds_nothing(conn, cfg):
    assert build_summaries(conn, cfg) == []
    assert video_summary(conn, cfg) == "The patrol has no frames yet."


def _frames_in_window(conn, row) -> int:
    """Frames the database holds inside one summary window."""
    return int(
        conn.execute(
            "SELECT COUNT(*) AS n FROM telemetry WHERE timestamp >= ? AND timestamp < ?",
            (row.start_ts.isoformat(), row.end_ts.isoformat()),
        ).fetchone()["n"]
    )


def test_partial_final_interval_is_kept_and_counted(conn, cfg, make_frame):
    """A last frame inside a bucket still gets its own (partial) interval row."""
    set_meta(conn, "patrol_start", PATROL_START)
    insert_frames(
        conn,
        [
            make_frame(frame_id=1, ts="2026-12-02T00:00:10+00:00"),
            make_frame(frame_id=2, ts="2026-12-02T00:01:10+00:00"),
            make_frame(frame_id=3, ts="2026-12-02T00:02:10+00:00"),
            make_frame(frame_id=4, ts="2026-12-02T00:02:30+00:00"),
        ],
    )

    rows = build_summaries(conn, cfg)
    interval = [row for row in rows if row.level == "interval"]

    # Three boundaries (00:00, 00:01, 00:02), so 2 * 3 + 1 = 7 rows.
    assert count_by_level(rows) == {"interval": 3, "rolling": 3, "final": 1}
    assert len(rows) == 7
    assert format_level_counts(rows) == "3 interval, 3 rolling, 1 final"

    # The final bucket is partial: it ends on the next boundary and holds the
    # two tail frames. Dropping it would lose them from every interval summary.
    assert interval[-1].start_ts == datetime.fromisoformat("2026-12-02T00:02:00+00:00")
    assert interval[-1].end_ts == datetime.fromisoformat("2026-12-02T00:03:00+00:00")
    assert interval[-1].text == "00:02-00:03: 2 frames, no objects, 0 alerts."
    assert interval[-1].end_ts > datetime.fromisoformat("2026-12-02T00:02:30+00:00")

    # No frame is dropped: the buckets account for all four telemetry rows.
    assert sum(_frames_in_window(conn, row) for row in interval) == 4

    # The rolling level has one window per boundary too.
    assert len([row for row in rows if row.level == "rolling"]) == len(interval)

    # A filtered view reports only the levels it contains.
    final = [row for row in rows if row.level == "final"]
    assert format_level_counts(final) == "1 final"


def test_seeded_patrol_produces_53_summary_rows(conn, cfg):
    """The documented count for the shipped patrol: 26 + 26 + 1 = 53."""
    report = ingest_frames(generate_patrol(cfg), conn, cfg)
    assert report.frames_inserted == 293

    rows = build_summaries(conn, cfg)
    interval = [row for row in rows if row.level == "interval"]

    assert count_by_level(rows) == {"interval": 26, "rolling": 26, "final": 1}
    assert len(rows) == 53
    assert format_level_counts(rows) == "26 interval, 26 rolling, 1 final"

    # The last bucket is the partial minute that holds the final frame.
    assert interval[-1].start_ts == datetime.fromisoformat("2026-12-02T00:15:00+00:00")
    assert interval[-1].end_ts == datetime.fromisoformat("2026-12-02T00:16:00+00:00")
    assert interval[-1].text == "00:15-00:16: 1 frame, no objects, 0 alerts."

    # Every telemetry frame is accounted for by exactly one interval bucket.
    assert sum(_frames_in_window(conn, row) for row in interval) == 293

    # The final row ends at the last observed frame, not on the next boundary.
    final = [row for row in rows if row.level == "final"][0]
    assert final.start_ts == datetime.fromisoformat("2026-12-01T23:50:00+00:00")
    assert final.end_ts == datetime.fromisoformat("2026-12-02T00:15:00+00:00")


def test_video_summary_uses_the_template_without_a_key(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)

    def never_called(_prompt: str) -> str:  # pragma: no cover - must not run
        raise AssertionError("the LLM must not be called when no key is configured")

    assert video_summary(conn, cfg, llm=never_called) == (
        "The 1-minute patrol logged 3 frames and 1 alert, "
        "the most severe being night_person WARNING at 00:00."
    )


def _configured(cfg):
    return cfg.model_copy(
        update={
            "llm": cfg.llm.model_copy(update={"model": "test/model", "api_key": "secret"})
        }
    )


def test_video_summary_uses_the_configured_llm_once(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return "  The patrol logged three frames and one night alert.  "

    result = video_summary(conn, _configured(cfg), llm=fake_llm)

    assert result == "The patrol logged three frames and one night alert."
    assert len(prompts) == 1
    assert "the most severe being night_person WARNING at 00:00" in prompts[0]
    assert "add nothing" in prompts[0]


def test_video_summary_falls_back_when_the_llm_fails(conn, cfg, make_frame, make_detection):
    _seed(conn, make_frame, make_detection)

    def broken(_prompt: str) -> str:
        raise RuntimeError("provider down")

    assert video_summary(conn, _configured(cfg), llm=broken) == (
        "The 1-minute patrol logged 3 frames and 1 alert, "
        "the most severe being night_person WARNING at 00:00."
    )
