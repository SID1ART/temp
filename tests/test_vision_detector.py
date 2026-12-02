"""Detector: class mapping, tracking, zones, dwell and captioning events.

The suite is offline. A fake model returns synthetic ``boxes`` objects, so no
weights are downloaded and no video is decoded. Real ``supervision.PolygonZone``
objects are used, because the zone/dwell semantics are exactly what these tests
need to pin down.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pytest.importorskip("supervision")

from drone_agent.vision.detector import (  # noqa: E402 - after importorskip
    Detector,
    DetectorStats,
)
from drone_agent.vision.sampler import SampledFrame  # noqa: E402

pytestmark = pytest.mark.vision

WIDTH, HEIGHT = 640, 480
INSIDE_GATE = [[100, 100, 200, 300]]
OUTSIDE_ALL = [[10, 10, 50, 40]]
DOCK = [[450, 300, 550, 400]]


class FakeBoxes:
    """The subset of Ultralytics' ``Results.boxes`` the detector reads."""

    def __init__(self, xyxy, conf, cls, ids):
        self.xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=float).reshape(-1)
        self.cls = np.asarray(cls, dtype=int).reshape(-1)
        self.id = None if ids is None else np.asarray(ids, dtype=float).reshape(-1)


class FakeModel:
    """Fake YOLO model: one ``Results`` object per ``track`` call."""

    names = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls: list[dict] = []

    def track(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=self.frames.pop(0))]


def _empty() -> FakeBoxes:
    return FakeBoxes([], [], [], None)


def _boxes(rows) -> FakeBoxes:
    """Build boxes from ``(xyxy, confidence, class_id, track_id)`` rows."""
    return FakeBoxes(
        [row[0] for row in rows],
        [row[1] for row in rows],
        [row[2] for row in rows],
        [row[3] for row in rows],
    )


def _config(
    cfg,
    *,
    dwell=None,
    min_crossing=None,
    max_absent=None,
    zones=None,
    classes=None,
):
    vision = cfg.vision
    if dwell is not None:
        vision = vision.model_copy(
            update={"captioner": vision.captioner.model_copy(update={"dwell_threshold_s": dwell})}
        )
    if classes is not None:
        vision = vision.model_copy(
            update={"detector": vision.detector.model_copy(update={"classes": classes})}
        )
    updates = {}
    if min_crossing is not None:
        updates["zone_min_crossing"] = min_crossing
    if max_absent is not None:
        updates["zone_max_absent_frames"] = max_absent
    if zones is not None:
        updates["zones"] = zones
    if updates:
        vision = vision.model_copy(update=updates)
    return cfg.model_copy(update={"vision": vision})


def _detector(cfg, frames, **overrides) -> Detector:
    return Detector(_config(cfg, **overrides), model=FakeModel(frames))


def _frame(index: int, timestamp_s: float | None = None, image=None) -> SampledFrame:
    if image is None:
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if timestamp_s is None:
        timestamp_s = float(index)
    return SampledFrame(
        index=index,
        timestamp_s=timestamp_s,
        image=image,
        motion=False,
        is_baseline=index == 0,
    )


def _run(detector: Detector, frames: list[SampledFrame]):
    return [detector.process(frame) for frame in frames]


def test_class_names_resolve_to_model_ids(cfg):
    detector = _detector(cfg, [], classes=["person", "truck"])
    assert detector._class_ids == [0, 7]


def test_unknown_class_name_raises(cfg):
    with pytest.raises(ValueError, match="not in model names"):
        _detector(cfg, [], classes=["person", "forklift"])


def test_empty_result_yields_no_objects_or_events(cfg):
    detector = _detector(cfg, [_empty()])
    result = detector.process(_frame(0))

    assert result.objects == ()
    assert result.events == ()
    assert result.untracked == 0
    assert detector.stats.frames == 1


def test_tracked_box_is_converted_with_zone_and_colour(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])])
    result = detector.process(_frame(0))

    obj = result.objects[0]
    assert obj.track_id == 7
    assert obj.label == "person"
    assert obj.confidence == pytest.approx(0.9)
    assert obj.xyxy == (100.0, 100.0, 200.0, 300.0)
    assert obj.zones == ("main_gate",)
    assert obj.dwell_s["main_gate"] == pytest.approx(0.0)
    assert obj.color == "black"  # the synthetic frame is black


def test_box_without_a_tracker_id_is_counted_not_emitted(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, None)])])
    result = detector.process(_frame(0))

    assert result.objects == ()
    assert result.untracked == 1
    assert detector.stats.untracked == 1


def test_new_track_is_emitted_once(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])] * 3)
    results = _run(detector, [_frame(i) for i in range(3)])

    assert [event.kind for event in results[0].events] == ["new_track"]
    assert results[1].events == ()
    assert results[2].events == ()
    assert detector.stats.new_tracks == 1


def test_zone_entry_after_the_crossing_threshold(cfg):
    detector = _detector(
        cfg,
        [
            _boxes([(OUTSIDE_ALL[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
        ],
        min_crossing=2,
    )
    results = _run(detector, [_frame(i) for i in range(4)])

    assert results[0].objects[0].zones == ()
    assert results[1].objects[0].zones == ()
    assert results[2].objects[0].zones == ("main_gate",)
    assert [event.kind for event in results[2].events] == ["zone_entry"]
    assert results[3].events == ()


def test_track_first_seen_inside_gets_new_track_but_no_duplicate_entry(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])] * 3)
    results = _run(detector, [_frame(i) for i in range(3)])

    assert [event.kind for event in results[0].events] == ["new_track"]
    assert all(
        event.kind != "zone_entry" for result in results for event in result.events
    )


def test_dwell_threshold_fires_once_per_stay(cfg):
    detector = _detector(
        cfg,
        [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])] * 4,
        min_crossing=1,
        dwell=2.0,
    )
    results = _run(detector, [_frame(i) for i in range(4)])

    dwell_events = [
        event
        for result in results
        for event in result.events
        if event.kind == "dwell_threshold"
    ]
    assert len(dwell_events) == 1
    assert dwell_events[0].timestamp_s == pytest.approx(2.0)
    assert dwell_events[0].zone == "main_gate"
    assert dwell_events[0].dwell_s == pytest.approx(2.0)


def test_dwell_resets_after_a_confirmed_exit(cfg):
    detector = _detector(
        cfg,
        [
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(OUTSIDE_ALL[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
        ],
        min_crossing=1,
        dwell=2.0,
    )
    results = _run(detector, [_frame(i) for i in range(7)])

    kinds = [[event.kind for event in result.events] for result in results]
    assert kinds[2] == ["dwell_threshold"]
    assert kinds[4] == ["zone_entry"]
    assert kinds[6] == ["dwell_threshold"]
    assert detector.stats.zone_entries == 1
    assert detector.stats.dwell_events == 2


def test_short_absence_keeps_the_dwell_clock(cfg):
    detector = _detector(
        cfg,
        [
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _empty(),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
        ],
        min_crossing=1,
        max_absent=3,
        dwell=2.0,
    )
    results = _run(detector, [_frame(i) for i in range(4)])

    assert results[3].objects[0].dwell_s["main_gate"] == pytest.approx(3.0)
    assert all(
        event.kind != "zone_entry" for result in results for event in result.events
    )
    assert [event.kind for event in results[3].events] == ["dwell_threshold"]


def test_long_absence_resets_the_dwell_and_reports_an_entry(cfg):
    detector = _detector(
        cfg,
        [
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
            _empty(),
            _empty(),
            _boxes([(INSIDE_GATE[0], 0.9, 0, 7)]),
        ],
        min_crossing=1,
        max_absent=2,
        dwell=2.0,
    )
    results = _run(detector, [_frame(i) for i in range(5)])

    assert results[4].objects[0].dwell_s["main_gate"] == pytest.approx(0.0)
    assert [event.kind for event in results[4].events] == ["zone_entry"]


def test_two_overlapping_zones_are_independent(cfg):
    zones = {
        "left": [[0.0, 0.0], [0.7, 0.0], [0.7, 1.0], [0.0, 1.0]],
        "right": [[0.3, 0.0], [1.0, 0.0], [1.0, 1.0], [0.3, 1.0]],
    }
    # Bottom centre at x=300 is inside both overlapping polygons.
    both = [250, 100, 350, 300]
    detector = _detector(
        cfg,
        [_boxes([(both, 0.9, 0, 7)])] * 3,
        zones=zones,
        min_crossing=1,
        dwell=2.0,
    )
    results = _run(detector, [_frame(i) for i in range(3)])

    assert results[2].objects[0].zones == ("left", "right")
    assert results[2].objects[0].dwell_s == {
        "left": pytest.approx(2.0),
        "right": pytest.approx(2.0),
    }
    assert [event.zone for event in results[2].events] == ["left", "right"]


def test_zones_scale_to_a_smaller_frame(cfg):
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    detector = _detector(cfg, [_boxes([([50, 50, 100, 150], 0.9, 0, 7)])])
    result = detector.process(_frame(0, image=image))

    assert result.objects[0].zones == ("main_gate",)


def test_colour_comes_from_the_box_crop(cfg):
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x1, y1, x2, y2 = INSIDE_GATE[0]
    image[y1:y2, x1:x2] = (255, 0, 0)  # BGR blue
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])])
    result = detector.process(_frame(0, image=image))

    assert result.objects[0].color == "blue"


def test_to_detection_merges_caption_attributes_and_keeps_pixel_colour(cfg):
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x1, y1, x2, y2 = INSIDE_GATE[0]
    image[y1:y2, x1:x2] = (255, 0, 0)
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])])
    result = detector.process(_frame(0, image=image))

    detection = result.objects[0].to_detection(
        {"make": "ford f150", "type": "truck", "color": "red"}
    )
    assert detection.track_id == "V7"
    assert detection.label == "person"
    assert detection.zone == "main_gate"
    assert detection.attributes == {
        "color": "blue",
        "make": "ford f150",
        "type": "truck",
    }


def test_objects_and_events_are_sorted(cfg):
    detector = _detector(
        cfg,
        [
            _boxes(
                [
                    (INSIDE_GATE[0], 0.8, 0, 9),
                    (INSIDE_GATE[0], 0.9, 2, 3),
                ]
            )
        ],
    )
    result = detector.process(_frame(0))

    assert [obj.track_id for obj in result.objects] == [3, 9]
    assert [event.track_id for event in result.events] == [3, 9]
    assert [event.kind for event in result.events] == ["new_track", "new_track"]


def test_stats_summary_reports_the_run(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])] * 2)
    _run(detector, [_frame(0), _frame(1)])

    assert isinstance(detector.stats, DetectorStats)
    summary = detector.stats.summary()
    assert "frames=2" in summary
    assert "tracks=1" in summary
    assert "new=1" in summary


def test_missing_rule_zone_is_logged(cfg, caplog):
    zones = dict(cfg.vision.zones)
    zones.pop("dock")
    config = _config(cfg, zones=zones)

    with caplog.at_level(logging.WARNING):
        Detector(config, model=FakeModel([]))

    assert "dock" in caplog.text
    assert "missing rule zone" in caplog.text


def test_resolution_change_mid_stream_raises(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])] * 2)
    detector.process(_frame(0))
    smaller = np.zeros((240, 320, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="resolution changed"):
        detector.process(_frame(1, image=smaller))


def test_close_is_idempotent_and_blocks_processing(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])])
    detector.close()
    detector.close()

    with pytest.raises(RuntimeError, match="after close"):
        detector.process(_frame(0))


def test_track_ids_are_prefixed_for_the_database(cfg):
    detector = _detector(cfg, [_boxes([(INSIDE_GATE[0], 0.9, 0, 7)])])
    detection = detector.process(_frame(0)).objects[0].to_detection()

    assert detection.track_id == "V7"
    assert detection.zone == "main_gate"
