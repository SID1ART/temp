"""Search tests over a fully ingested patrol."""

from __future__ import annotations

from datetime import timedelta

import pytest

from drone_agent.config import load_config
from drone_agent.db import connect, init_db
from drone_agent.ingest import ingest_frames
from drone_agent.models import RuleStats
from drone_agent.search import (
    by_object,
    by_object_text,
    by_time,
    by_zone,
    fts,
    hybrid,
    list_visits,
    vector,
    visit_count,
)
from drone_agent.simulator import generate_patrol


class NoopEngine:
    def __init__(self) -> None:
        self.stats = RuleStats()

    def process(self, frame):
        self.stats.frames_seen += 1
        return []

    def flush(self):
        return []


@pytest.fixture(scope="module")
def patrol_db(tmp_path_factory):
    cfg = load_config()
    connection = connect(tmp_path_factory.mktemp("search") / "patrol.db")
    init_db(connection)
    ingest_frames(generate_patrol(cfg), connection, cfg, engine=NoopEngine())
    yield connection
    connection.close()


def test_by_object_finds_both_f150_visits(patrol_db):
    frames = by_object(patrol_db, "truck", limit=500)
    assert len(frames) > 80
    assert all("F150" in frame.caption for frame in frames)
    assert frames[0].timestamp.strftime("%H:%M") == "23:56"
    assert frames[-1].timestamp.strftime("%H:%M") == "00:09"


def test_attribute_filter_is_exact_and_normalised(patrol_db):
    blue = by_object(patrol_db, "TRUCK", attributes={"color": " Blue "}, limit=500)
    assert len(blue) > 80
    none = by_object(patrol_db, "truck", attributes={"color": "red"}, limit=500)
    assert none == []


def test_free_text_object_query_finds_blue_f150_only(patrol_db):
    matches = by_object_text(patrol_db, "blue f150", limit=500)
    assert matches
    assert all("Blue Ford F150" in frame.caption for frame in matches)
    assert len(by_object_text(patrol_db, "white van", limit=500)) > 0
    assert by_object_text(patrol_db, "red ferrari", limit=500) == []


def test_time_window_spans_midnight(patrol_db):
    patrol_start = load_config().patrol_start
    frames = by_time(
        patrol_db,
        start=patrol_start + timedelta(minutes=10),
        end=patrol_start + timedelta(minutes=10, seconds=50),
    )
    assert len(frames) == 11
    assert frames[0].timestamp.strftime("%H:%M") == "00:00"
    assert frames[-1].timestamp.strftime("%H:%M") == "00:00"


def test_by_zone_returns_dock_frames_including_the_person(patrol_db):
    frames = by_zone(patrol_db, "dock", limit=500)
    assert frames
    person_frames = [frame for frame in frames if "Person at dock" in frame.caption]
    assert len(person_frames) == 5
    assert person_frames[0].timestamp.strftime("%H:%M:%S") == "00:12:00"
    assert person_frames[-1].timestamp.strftime("%H:%M:%S") == "00:12:20"


def test_fts_finds_the_delivery_van(patrol_db):
    frames = fts(patrol_db, "delivery van")
    assert frames
    assert all("Delivery Van" in frame.caption for frame in frames)


def test_fts_neutralises_punctuation(patrol_db):
    assert fts(patrol_db, "person near the gate!!!") == []


def test_visit_count_answers_the_blue_f150_question(patrol_db):
    assert visit_count(patrol_db, "blue f150") == 2
    assert visit_count(patrol_db, "truck|blue|ford f150") == 2
    assert visit_count(patrol_db, "white van") == 1


def test_list_visits_is_ordered_and_carries_zones(patrol_db):
    visits = list_visits(patrol_db, "blue f150")
    assert len(visits) == 2
    assert visits[0].zone_first == "main_gate"
    assert visits[0].zone_last == "garage"
    assert visits[0].start_ts < visits[1].start_ts


def test_results_are_sorted_and_limited(patrol_db):
    frames = by_time(patrol_db, limit=5)
    assert len(frames) == 5
    timestamps = [frame.timestamp for frame in frames]
    assert timestamps == sorted(timestamps)


def test_invalid_attribute_name_is_rejected(patrol_db):
    with pytest.raises(ValueError):
        by_object(patrol_db, "truck", attributes={"color'); DROP TABLE frames;--": "blue"})


def test_vector_and_hybrid_report_phase_two(patrol_db):
    with pytest.raises(NotImplementedError):
        vector(patrol_db, "person at the gate")
    with pytest.raises(NotImplementedError):
        hybrid(patrol_db, "person at the gate")
