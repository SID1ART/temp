"""Captioner: triggers, budget, cache, templates, attributes and stats.

The suite never imports torch or transformers. A fake backend returns canned
text, and the captioner is given a deterministic clock and RSS reader, so the
budget, warm-up exclusion and peak-memory logic are all testable offline.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("supervision")

from drone_agent.vision.captioner import (  # noqa: E402
    Caption,
    CaptionCache,
    Captioner,
    caption_attributes,
    template_caption,
)
from drone_agent.vision.detector import (  # noqa: E402
    FrameDetections,
    TrackedObject,
    VisionEvent,
)
from drone_agent.vision.sampler import SampledFrame  # noqa: E402

pytestmark = pytest.mark.vision

IMAGE = np.zeros((120, 160, 3), dtype=np.uint8)


class FakeBackend:
    """Canned caption backend that records calls."""

    name = "fake/model"

    def __init__(self, texts: list[str] | None = None) -> None:
        self.texts = list(texts or [])
        self.calls: list[str] = []
        self.closed = False

    def caption(self, image, prompt: str) -> str:
        self.calls.append(prompt)
        return self.texts.pop(0) if self.texts else "a person at the gate"

    def close(self) -> None:
        self.closed = True


class TickingClock:
    """Each call advances one second, so warm-up and latency are predictable."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def _object(
    track_id: int = 1,
    label: str = "car",
    *,
    xyxy: tuple[float, float, float, float] = (0, 0, 10, 10),
    color: str | None = "blue",
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        label=label,
        confidence=0.9,
        xyxy=xyxy,
        color=color,
        zones=(),
        dwell_s={},
    )


def _event(kind: str, track_id: int = 1, zone: str | None = None) -> VisionEvent:
    return VisionEvent(
        kind=kind,  # type: ignore[arg-type]
        timestamp_s=0.0,
        track_id=track_id,
        label="car",
        zone=zone,
    )


def _detections(
    *,
    index: int = 0,
    objects: tuple[TrackedObject, ...] = (),
    events: tuple[VisionEvent, ...] = (),
    motion: bool = False,
    baseline: bool = False,
) -> FrameDetections:
    return FrameDetections(
        index=index,
        timestamp_s=float(index),
        motion=motion,
        is_baseline=baseline,
        objects=objects,
        events=events,
        untracked=0,
    )


def _frame(index: int = 0) -> SampledFrame:
    return SampledFrame(
        index=index,
        timestamp_s=float(index),
        image=IMAGE,
        motion=False,
        is_baseline=False,
    )


def _config(cfg, **updates):
    captioner = cfg.vision.captioner.model_copy(update=updates)
    return cfg.model_copy(
        update={"vision": cfg.vision.model_copy(update={"captioner": captioner})}
    )


def _captioner(cfg, backend, **updates) -> Captioner:
    return Captioner(
        _config(cfg, **updates),
        backend=backend,
        cache=CaptionCache.in_memory(),
        clock=TickingClock(),
        rss_reader=lambda: 100.0,
    )


# --------------------------------------------------------------------------- #
# Trigger selection
# --------------------------------------------------------------------------- #


def test_event_trigger_wins_over_motion(cfg):
    captioner = _captioner(cfg, FakeBackend())
    detections = _detections(
        events=(_event("zone_entry"),), motion=True, baseline=True
    )

    assert captioner.trigger(detections) == "zone_entry"


def test_motion_trigger_is_used_when_no_event(cfg):
    captioner = _captioner(cfg, FakeBackend())

    assert captioner.trigger(_detections(motion=True)) == "motion"


def test_baseline_trigger_is_used_when_no_event_or_motion(cfg):
    captioner = _captioner(cfg, FakeBackend())

    assert captioner.trigger(_detections(baseline=True)) == "baseline"


def test_trigger_can_be_disabled_by_config(cfg):
    captioner = _captioner(
        cfg, FakeBackend(), events=["new_track", "zone_entry", "dwell_threshold"]
    )

    assert captioner.trigger(_detections(motion=True, baseline=True)) is None


def test_no_trigger_returns_none(cfg):
    captioner = _captioner(cfg, FakeBackend())

    assert captioner.trigger(_detections()) is None


# --------------------------------------------------------------------------- #
# Budget and cache
# --------------------------------------------------------------------------- #


def test_ambient_budget_is_half_of_max_captions(cfg):
    backend = FakeBackend()
    captioner = _captioner(cfg, backend, max_captions=4)
    frames = [_frame(i) for i in range(5)]

    for frame in frames:
        captioner.caption(frame, _detections(index=frame.index, motion=True))

    assert len(backend.calls) == 2
    assert captioner.stats.ambient_captions == 2
    assert captioner.stats.template_captions == 3


def test_event_budget_uses_the_remainder(cfg):
    backend = FakeBackend()
    captioner = _captioner(cfg, backend, max_captions=4)
    frames = [_frame(i) for i in range(5)]

    for frame in frames:
        captioner.caption(
            frame,
            _detections(index=frame.index, events=(_event("new_track"),)),
        )

    assert len(backend.calls) == 2  # 4 - 2 ambient slots
    assert captioner.stats.event_captions == 2
    assert captioner.stats.template_captions == 3


def test_max_captions_caps_the_total(cfg):
    backend = FakeBackend()
    captioner = _captioner(cfg, backend, max_captions=3)
    frames = [_frame(i) for i in range(4)]

    for frame in frames:
        captioner.caption(
            frame,
            _detections(index=frame.index, events=(_event("zone_entry"),)),
        )

    assert len(backend.calls) == 2  # ambient quota 1, event quota 2
    assert captioner.stats.real_captions == 2


def test_caption_is_cached_per_frame(cfg):
    backend = FakeBackend(["a blue truck at the gate"])
    captioner = _captioner(cfg, backend)
    frame = _frame(0)
    detections = _detections(index=0, events=(_event("new_track"),))

    first = captioner.caption(frame, detections)
    second = captioner.caption(frame, detections)

    assert first.text == second.text
    assert len(backend.calls) == 1
    assert captioner.stats.cache_hits == 1


def test_persistent_cache_round_trips(tmp_path, cfg):
    path = tmp_path / "captions.json"
    first = Captioner(
        _config(cfg),
        backend=FakeBackend(["a blue ford f150 truck"]),
        cache=CaptionCache(path, "video-hash", "fake/model", "rev", "prompt"),
        clock=TickingClock(),
        rss_reader=lambda: 100.0,
    )
    frame = _frame(0)
    detections = _detections(index=0, events=(_event("new_track"),))
    first_caption = first.caption(frame, detections)
    first.close()

    failing = FakeBackend()
    second = Captioner(
        _config(cfg),
        backend=failing,
        cache=CaptionCache(path, "video-hash", "fake/model", "rev", "prompt"),
        clock=TickingClock(),
        rss_reader=lambda: 100.0,
    )
    second_caption = second.caption(frame, detections)

    assert second_caption.text == first_caption.text
    assert second_caption.cached is True
    assert second_caption.latency_s == 0.0
    assert failing.calls == []
    assert second.stats.cache_hits == 1


def test_cache_key_changes_with_prompt(tmp_path):
    base = CaptionCache(tmp_path / "a.json", "hash", "model", "rev", "prompt one")
    other = CaptionCache(tmp_path / "b.json", "hash", "model", "rev", "prompt two")

    assert base.key(7) != other.key(7)


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #


def test_template_for_untriggered_frame(cfg):
    backend = FakeBackend()
    captioner = _captioner(cfg, backend)
    objects = (_object(label="person", color=None),)

    caption = captioner.caption(
        _frame(0), _detections(objects=objects), zone="main_gate"
    )

    assert caption.text == "Person at the main gate."
    assert caption.vlm_model == "template"
    assert caption.trigger == "none"
    assert backend.calls == []


def test_template_uses_the_object_subject():
    caption = template_caption((_object(label="truck", color="blue"),), "dock")

    assert caption == "Blue Truck at the dock."


def test_template_counts_multiple_objects():
    caption = template_caption(
        (_object(label="person"), _object(2, "person"), _object(3, "car")),
        "main_gate",
    )

    assert caption == "2 people, 1 car at the main gate."


def test_template_with_no_objects_is_explicit():
    assert template_caption((), "dock") == "No objects detected at the dock."


def test_template_omits_an_unknown_zone():
    assert template_caption((), None) == "No objects detected."


def test_real_caption_stores_the_backend_name(cfg):
    captioner = _captioner(cfg, FakeBackend(["a blue truck"]))
    caption = captioner.caption(
        _frame(0),
        _detections(
            index=0,
            objects=(_object(label="truck"),),
            events=(_event("new_track"),),
        ),
        zone="dock",
    )

    assert caption.vlm_model == "fake/model"
    assert caption.text == "a blue truck"


def test_empty_model_caption_falls_back_and_releases_the_slot(cfg):
    backend = FakeBackend(["   "])
    captioner = _captioner(cfg, backend, max_captions=2)

    first = captioner.caption(
        _frame(0), _detections(index=0, events=(_event("new_track"),))
    )
    second = captioner.caption(
        _frame(1), _detections(index=1, events=(_event("new_track"),))
    )

    assert first.vlm_model == "template"
    assert second.vlm_model == "fake/model"
    assert captioner.stats.real_captions == 1


# --------------------------------------------------------------------------- #
# Attributes
# --------------------------------------------------------------------------- #


def test_attributes_attach_to_a_vehicle_primary(cfg):
    objects = (_object(label="truck"),)
    caption = Caption(
        frame_index=0,
        timestamp_s=0.0,
        text="a blue ford f150 truck at the dock",
        vlm_model="fake/model",
        trigger="new_track",
        track_id=1,
    )

    attrs = caption_attributes(objects, caption, ["truck"])

    assert attrs == {1: {"make": "ford f150", "type": "truck"}}


def test_person_primary_never_gets_vehicle_attributes(cfg):
    objects = (_object(label="person", xyxy=(0, 0, 100, 100)),)
    caption = Caption(
        frame_index=0,
        timestamp_s=0.0,
        text="a blue ford f150 truck",
        vlm_model="fake/model",
        trigger="new_track",
        track_id=None,
    )

    assert caption_attributes(objects, caption, ["truck"]) == {}


def test_attributes_follow_the_event_track(cfg):
    objects = (
        _object(1, "car", xyxy=(0, 0, 100, 100)),
        _object(2, "truck", xyxy=(0, 0, 10, 10)),
    )
    caption = Caption(
        frame_index=0,
        timestamp_s=0.0,
        text="a ford f150 truck",
        vlm_model="fake/model",
        trigger="new_track",
        track_id=2,
    )

    attrs = caption_attributes(objects, caption, ["car", "truck"])

    assert list(attrs) == [2]
    assert attrs[2]["make"] == "ford f150"


def test_absent_make_stays_absent(cfg):
    objects = (_object(label="truck"),)
    caption = Caption(
        frame_index=0,
        timestamp_s=0.0,
        text="a blue truck",
        vlm_model="fake/model",
        trigger="new_track",
        track_id=1,
    )

    attrs = caption_attributes(objects, caption, ["truck"])

    assert "make" not in attrs[1]
    assert attrs[1]["type"] == "truck"


# --------------------------------------------------------------------------- #
# Plan, latency, lifecycle
# --------------------------------------------------------------------------- #


def test_build_backend_template_is_none(cfg):
    from drone_agent.vision.captioner import build_backend

    assert build_backend(_config(cfg, backend="template")) is None


def test_florence_requires_remote_code_and_a_pinned_revision(cfg):
    from drone_agent.vision.captioner import build_backend

    with pytest.raises(ValueError, match="allow_remote_code"):
        build_backend(_config(cfg, backend="florence2"))
    with pytest.raises(ValueError, match="pinned revision"):
        build_backend(
            _config(
                cfg,
                backend="florence2",
                allow_remote_code=True,
                model_revision=None,
            )
        )


def test_unknown_backend_raises(cfg):
    from drone_agent.vision.captioner import build_backend

    with pytest.raises(ValueError, match="unknown"):
        build_backend(_config(cfg, backend="not-a-backend"))


def test_plan_caps_and_estimates(cfg):
    captioner = _captioner(
        cfg, FakeBackend(), max_captions=10, expected_latency_s=2.0
    )

    plan = captioner.plan(100)

    assert plan.upper_bound == 100
    assert plan.planned == 10
    assert plan.estimated_s == pytest.approx(20.0)
    assert plan.over_budget is False


def test_plan_flags_over_budget_without_aborting(cfg):
    captioner = _captioner(
        cfg,
        FakeBackend(),
        max_captions=10,
        expected_latency_s=10.0,
        max_caption_minutes=1.0,
    )

    plan = captioner.plan(100)

    assert plan.over_budget is True
    assert plan.planned == 10


def test_latency_excludes_the_warmup_call(cfg):
    captioner = _captioner(cfg, FakeBackend())
    for index in range(3):
        captioner.caption(
            _frame(index),
            _detections(index=index, events=(_event("new_track"),)),
        )

    assert captioner.stats.warmup_s == pytest.approx(1.0)
    assert captioner.stats.latencies == [1.0, 1.0]
    assert captioner.stats.mean_latency() == pytest.approx(1.0)


def test_close_flushes_and_disables_the_backend(cfg, tmp_path):
    backend = FakeBackend()
    cache = CaptionCache(tmp_path / "c.json", "h", "m", "r", "p")
    captioner = Captioner(
        _config(cfg),
        backend=backend,
        cache=cache,
        clock=TickingClock(),
        rss_reader=lambda: 100.0,
    )
    captioner.caption(
        _frame(0), _detections(index=0, events=(_event("new_track"),))
    )
    captioner.close()
    captioner.close()

    assert backend.closed is True
    assert cache._path.is_file()


def test_stats_summary_reports_the_run(cfg):
    captioner = _captioner(cfg, FakeBackend())
    captioner.caption(
        _frame(0), _detections(index=0, events=(_event("new_track"),))
    )

    summary = captioner.stats.summary()

    assert "real=1" in summary
    assert "template=0" in summary
    assert "peak_rss=" in summary
