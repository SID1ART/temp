"""The video pipeline: clip in, frame records and a video database out.

The suite is offline. A tiny real clip is written with OpenCV, and the
detector and the captioner are replaced by fakes, so no weights are
downloaded and no model is loaded. The contract these tests pin down:

* every tracked frame becomes a ``FrameRecord`` with ``source="video"``;
* the telemetry is synthetic and deterministic;
* the caption budget is respected and the template fallback always yields a
  caption;
* a clip goes into ``paths.video_db`` and never into the patrol database;
* only captioned frames get an ``image_path``, and the path is relative.
"""

from __future__ import annotations

from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.db import connect, init_db  # noqa: E402
from drone_agent.models import FrameRecord  # noqa: E402
from drone_agent.vision.captioner import (  # noqa: E402
    Caption,
    CaptionerStats,
    CaptionPlan,
)
from drone_agent.vision.detector import (  # noqa: E402
    DetectorStats,
    FrameDetections,
    TrackedObject,
    VisionEvent,
    configure_ultralytics_threads,
)
from drone_agent.vision.pipeline import (  # noqa: E402
    process_video,
    run_video_pipeline,
)

pytestmark = pytest.mark.vision

WIDTH, HEIGHT = 64, 48
_CODECS = (("mp4v", ".mp4"), ("MJPG", ".avi"), ("FFV1", ".avi"))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _write_video(tmp_path: Path, frames: list[np.ndarray], fps: float) -> Path:
    """Write frames to a small video and return its path."""
    for fourcc, suffix in _CODECS:
        target = tmp_path / f"clip{suffix}"
        writer = cv2.VideoWriter(
            str(target), cv2.VideoWriter_fourcc(*fourcc), fps, (WIDTH, HEIGHT)
        )
        if not writer.isOpened():
            writer.release()
            continue
        for frame in frames:
            writer.write(frame)
        writer.release()
        if target.is_file() and target.stat().st_size > 0:
            return target
    pytest.skip("no working OpenCV video encoder is available")


def _moving_clip(tmp_path: Path, count: int = 12) -> Path:
    """Write a clip whose content changes, so motion is detected."""
    frames = []
    for step in range(count):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:, :, 0] = (step * 17) % 256
        frame[10:30, 5 + step : 20 + step, 1] = 255
        frames.append(frame)
    return _write_video(tmp_path, frames, fps=10.0)


class FakeDetector:
    """Reports one person in a fixed zone, plus one new-track event."""

    def __init__(self, *, zone: str | None = "main_gate", with_event: bool = True):
        self.stats = DetectorStats()
        self._zone = zone
        self._with_event = with_event
        self._seen = 0
        self.closed = False

    def process(self, frame) -> FrameDetections:
        self._seen += 1
        self.stats.frames += 1
        self.stats.detections += 1
        self.stats.tracks = 1
        obj = TrackedObject(
            track_id=1,
            label="person",
            confidence=0.9,
            xyxy=(10.0, 10.0, 30.0, 40.0),
            color="blue",
            zones=(self._zone,) if self._zone else (),
            dwell_s={self._zone: 12.5} if self._zone else {},
        )
        events = (
            (VisionEvent(kind="new_track", timestamp_s=frame.timestamp_s, track_id=1,
                         label="person"),)
            if self._with_event and self._seen == 1
            else ()
        )
        return FrameDetections(
            index=frame.index,
            timestamp_s=frame.timestamp_s,
            motion=frame.motion,
            is_baseline=frame.is_baseline,
            objects=(obj,),
            events=events,
            untracked=0,
        )

    def close(self) -> None:
        self.closed = True


class FakeCaptioner:
    """A captioner that returns a fixed caption and counts its calls."""

    def __init__(self, *, real: bool = True, max_calls: int = 3):
        self.stats = CaptionerStats()
        self._real = real
        self._max_calls = max_calls
        self.calls = 0
        self.closed = False

    def plan(self, tracked_upper_bound: int) -> CaptionPlan:
        planned = min(self._max_calls, tracked_upper_bound)
        return CaptionPlan(
            upper_bound=tracked_upper_bound,
            planned=planned,
            estimated_s=planned * 23.0,
            over_budget=False,
        )

    def caption(self, frame, detections, zone: str | None = None) -> Caption:
        self.calls += 1
        if self._real and self.calls <= self._max_calls:
            self.stats.real_captions += 1
            self.stats.record_latency(1.5)
            return Caption(
                frame_index=frame.index,
                timestamp_s=frame.timestamp_s,
                text="A person in blue near the gate.",
                vlm_model="fake-model",
                trigger="new_track",
                track_id=1,
                latency_s=1.5,
            )
        self.stats.template_captions += 1
        return Caption(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            text="Frame: person at main_gate.",
            vlm_model="template",
            trigger="baseline",
        )

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_every_tracked_frame_becomes_a_video_record(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    assert result.frames
    assert all(frame.source == "video" for frame in result.frames)
    assert all(isinstance(frame, FrameRecord) for frame in result.frames)
    assert [frame.frame_id for frame in result.frames] == sorted(
        frame.frame_id for frame in result.frames
    )


def test_the_captions_reach_the_records(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    assert result.frames[0].caption
    assert result.frames[0].vlm_model == "fake-model"
    assert result.frames[-1].vlm_model == "template"


def test_the_telemetry_is_synthetic_and_utc(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    first = result.frames[0]
    assert first.timestamp.utcoffset().total_seconds() == 0
    assert first.timestamp.hour == 14
    assert first.timestamp.minute == 30
    assert first.battery_pct <= 100.0


def test_the_battery_falls_across_the_clip(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path, count=20)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    readings = [frame.battery_pct for frame in result.frames]
    assert readings == sorted(readings, reverse=True)


def test_the_zone_comes_from_the_detected_object(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    assert {frame.zone for frame in result.frames} == {"main_gate"}


def test_the_zone_falls_back_to_the_frame_centre(video_cfg, tmp_path):
    """With no object in a zone, the camera centre decides."""
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg,
        clip,
        detector=FakeDetector(zone=None, with_event=False),
        captioner=FakeCaptioner(),
        annotate=False,
    )

    # The centre of the test frame sits inside the main_gate polygon.
    assert result.frames[0].zone == "main_gate"


def test_the_fallback_zone_is_used_when_the_centre_is_in_no_zone(video_cfg, tmp_path):
    """When neither an object nor the frame centre is in a zone."""
    cfg = video_cfg.model_copy(
        update={
            "vision": video_cfg.vision.model_copy(
                update={
                    "zones": {
                        "corner": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]]
                    }
                }
            )
        }
    )
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        cfg,
        clip,
        detector=FakeDetector(zone=None, with_event=False),
        captioner=FakeCaptioner(),
        annotate=False,
    )

    assert result.frames[0].zone == cfg.vision.telemetry.fallback_zone


def test_the_detections_become_records(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    detection = result.frames[0].detections[0]
    assert detection.label == "person"
    assert detection.track_id == "V1"
    assert detection.zone == "main_gate"
    assert detection.attributes["color"] == "blue"


def test_only_captioned_frames_get_an_image_path(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    captioned = [f for f in result.frames if f.vlm_model != "template"]
    templates = [f for f in result.frames if f.vlm_model == "template"]
    assert captioned, "the fake captioner should have produced real captions"
    assert all(frame.image_path for frame in captioned)
    assert all(frame.image_path is None for frame in templates)


def test_the_image_path_is_relative_to_the_data_directory(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    path = next(f.image_path for f in result.frames if f.image_path)
    assert not Path(path).is_absolute()
    assert path.startswith("output/frames/")
    assert (video_cfg.paths.data_dir / path).is_file()


def test_the_gating_counters_add_up(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    stats = result.stats
    assert stats.frames_read >= stats.frames_tracked > 0
    assert stats.frames_motion + stats.frames_no_motion == stats.frames_tracked
    assert stats.frames_vlm + stats.frames_template == stats.frames_captioned
    assert stats.frames_captioned == len(result.frames)


def test_the_caption_plan_is_reported(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    assert result.caption_plan is not None
    assert result.caption_plan.upper_bound > 0
    assert result.caption_plan.planned <= result.caption_plan.upper_bound


def test_a_missing_clip_is_an_error(video_cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_video_pipeline(
            video_cfg,
            tmp_path / "nope.mp4",
            detector=FakeDetector(),
            captioner=FakeCaptioner(),
            annotate=False,
        )


def test_the_video_database_is_separate_from_the_patrol_database(video_cfg, tmp_path):
    """A clip must never land in the simulated patrol database."""
    clip = _moving_clip(tmp_path)

    run = process_video(
        video_cfg,
        clip,
        detector=FakeDetector(),
        captioner=FakeCaptioner(),
        annotate=False,
    )

    assert run.db_path == video_cfg.paths.video_db
    assert run.db_path != video_cfg.paths.db
    assert video_cfg.paths.video_db.is_file()
    assert not video_cfg.paths.db.exists()

    video_conn = connect(video_cfg.paths.video_db)
    try:
        init_db(video_conn)
        sources = {
            row["source"]
            for row in video_conn.execute("SELECT DISTINCT source FROM frames")
        }
        assert sources == {"video"}
    finally:
        video_conn.close()


def test_the_frames_land_in_the_video_database(video_cfg, tmp_path):
    clip = _moving_clip(tmp_path)
    pipeline = process_video(
        video_cfg,
        clip,
        detector=FakeDetector(),
        captioner=FakeCaptioner(),
        annotate=False,
    )

    assert pipeline.ingest_report is not None
    assert pipeline.ingest_report.frames_inserted == len(pipeline.pipeline.frames)

    conn = connect(video_cfg.paths.video_db)
    try:
        rows = conn.execute(
            "SELECT frame_id, caption, source, vlm_model, image_path FROM frames"
        ).fetchall()
    finally:
        conn.close()
    assert rows
    assert all(row["source"] == "video" for row in rows)


def test_the_template_mode_needs_no_model(video_cfg, tmp_path):
    """``--template`` forces the deterministic fallback."""
    clip = _moving_clip(tmp_path)

    run = process_video(video_cfg, clip, template=True, annotate=False)

    assert run.pipeline.frames
    assert all(frame.vlm_model == "template" for frame in run.pipeline.frames)
    assert all(frame.image_path is None for frame in run.pipeline.frames)


def test_the_ultralytics_thread_budget_is_aligned(video_cfg):
    """The detector must not shrink the thread budget behind our back.

    ``ultralytics.utils.torch_utils.select_device`` calls
    ``torch.set_num_threads(cpu_threads(NUM_THREADS))`` on CPU, and
    ``NUM_THREADS`` defaults to 8 - which would silently make the caption
    latency differ from the one ``scripts/compare_captioners.py`` measures.
    """
    ultralytics_utils = pytest.importorskip("ultralytics.utils")
    torch_utils = pytest.importorskip("ultralytics.utils.torch_utils")

    configure_ultralytics_threads(video_cfg.vision.captioner.torch_threads)

    requested = video_cfg.vision.captioner.torch_threads
    assert requested == ultralytics_utils.NUM_THREADS
    assert requested == torch_utils.NUM_THREADS


def test_the_pipeline_reports_the_configured_thread_count(video_cfg, tmp_path):
    """The printed thread count has to be the effective one."""
    clip = _moving_clip(tmp_path)

    result = run_video_pipeline(
        video_cfg, clip, detector=FakeDetector(), captioner=FakeCaptioner(), annotate=False
    )

    assert result.stats.torch_threads == video_cfg.vision.captioner.torch_threads
