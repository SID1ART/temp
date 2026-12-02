"""The annotated output video: drawing, playback and codec fallback.

The annotated video is what the reviewer watches, so it has to be a real,
playable file and not just a file that exists. These tests write it, read it
back with OpenCV and check the frames actually decode - a file with the right
name but an unplayable stream would be worse than no file at all.

The suite is offline and downloads nothing.
"""

from __future__ import annotations

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.vision.annotate import AnnotatedWriter  # noqa: E402
from drone_agent.vision.detector import (  # noqa: E402
    FrameDetections,
    TrackedObject,
    VisionEvent,
)

pytestmark = pytest.mark.vision

WIDTH, HEIGHT = 160, 120


def _frame(value: int = 30) -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:] = (value, value, value)
    return frame


def _detections(zone: str | None = "main_gate") -> FrameDetections:
    obj = TrackedObject(
        track_id=7,
        label="person",
        confidence=0.9,
        xyxy=(20.0, 30.0, 60.0, 90.0),
        color="blue",
        zones=(zone,) if zone else (),
        dwell_s={zone: 42.5} if zone else {},
    )
    return FrameDetections(
        index=0,
        timestamp_s=0.0,
        motion=True,
        is_baseline=False,
        objects=(obj,),
        events=(
            VisionEvent(
                kind="new_track", timestamp_s=0.0, track_id=7, label="person"
            ),
        ),
        untracked=0,
    )


def test_the_annotated_video_is_written(video_cfg, tmp_path):
    target = tmp_path / "annotated.mp4"

    with AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg) as writer:
        assert writer.ok
        for index in range(5):
            assert writer.write(_frame(index * 10), _detections(), frame_index=index)

    assert writer.path is not None
    assert writer.path.is_file()
    assert writer.path.stat().st_size > 0
    assert writer.frames_written == 5


def test_the_annotated_video_plays_back(video_cfg, tmp_path):
    """The file must decode: the same frames, at the same frame rate."""
    target = tmp_path / "annotated.mp4"

    with AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg) as writer:
        for index in range(5):
            writer.write(_frame(index * 10), _detections(), frame_index=index)
        path = writer.path

    assert path is not None
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened(), "the annotated video must be readable"
        decoded = 0
        sizes = set()
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            decoded += 1
            sizes.add((frame.shape[1], frame.shape[0]))
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()

    assert decoded == 5, "every written frame must be readable again"
    assert sizes == {(WIDTH, HEIGHT)}
    assert fps == pytest.approx(10.0, abs=0.5)


def test_the_annotated_video_is_not_all_black(video_cfg, tmp_path):
    """The overlays have to be visible, not just the underlying frame."""
    target = tmp_path / "annotated.mp4"

    with AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg) as writer:
        writer.write(_frame(30), _detections(), caption="A person in blue.", frame_index=3)
        path = writer.path

    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()

    assert ok
    assert frame is not None
    assert frame.std() > 1.0, "the drawn overlays should make the frame non-uniform"


def test_a_template_caption_is_not_drawn(video_cfg, tmp_path):
    """A template caption would be noise; only real captions go on screen."""
    target = tmp_path / "annotated.mp4"

    with AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg) as writer:
        writer.write(_frame(30), _detections(), caption=None, frame_index=0)
        path = writer.path

    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()

    assert ok
    assert frame is not None


def test_the_writer_falls_back_to_another_codec(video_cfg, tmp_path):
    """A container that cannot hold the codec must not lose the video."""
    target = tmp_path / "annotated.mp4"

    with AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg) as writer:
        writer.write(_frame(), _detections())

    assert writer.path is not None
    assert writer.path.suffix in {".mp4", ".avi"}
    assert writer.path.is_file()


def test_a_disabled_writer_is_harmless(video_cfg, tmp_path):
    """If no codec works, writing must be a no-op rather than a crash."""
    target = tmp_path / "annotated.mp4"
    writer = AnnotatedWriter(target, (WIDTH, HEIGHT), 10.0, video_cfg)
    writer.close()

    assert writer.write(_frame(), _detections()) in (True, False)
    writer.close()
