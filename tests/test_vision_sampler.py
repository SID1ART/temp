"""Frame sampler: tracking-rate delivery, motion/baseline flags and stats.

Every test writes a tiny real video and decodes it with OpenCV, so the sampler
is exercised through the same code path the pipeline uses. No models are
downloaded and nothing touches the network.

The key contract: detection and tracking receive **every** frame at
``tracking_fps``. A stationary clip must therefore yield a continuous stream;
the difference score only sets a ``motion`` flag, it never drops a frame.
"""

from __future__ import annotations

from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.vision.sampler import (  # noqa: E402 - after importorskip
    FrameSampler,
    SampledFrame,
    SamplerStats,
)

pytestmark = pytest.mark.vision

#: Codecs tried in order. Solid or high-contrast frames survive all three, so
#: the tests do not depend on a particular lossy/lossless build.
_CODECS = (("mp4v", ".mp4"), ("MJPG", ".avi"), ("FFV1", ".avi"))

WIDTH, HEIGHT = 64, 48


def _write_video(tmp_path: Path, frames: list[np.ndarray], fps: float) -> Path:
    """Write frames to a small video and return its path."""
    for fourcc, suffix in _CODECS:
        target = tmp_path / f"clip{suffix}"
        writer = cv2.VideoWriter(
            str(target),
            cv2.VideoWriter_fourcc(*fourcc),
            fps,
            (WIDTH, HEIGHT),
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


def _solid(value: int) -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:] = (value, value, value)
    return frame


def _with_vision(cfg, **overrides):
    """Copy the app config with a few ``vision`` sampler fields overridden."""
    return cfg.model_copy(
        update={"vision": cfg.vision.model_copy(update=overrides)}
    )


def _collect(path: Path, cfg) -> tuple[list[SampledFrame], SamplerStats]:
    sampler = FrameSampler(path, cfg)
    frames = list(sampler)
    return frames, sampler.stats


def test_tracking_fps_decimation_and_timestamps(tmp_path, cfg):
    """30 fps tracked at 2 fps evaluates every 15th frame at index/fps time."""
    frames = [_solid(i * 4 % 256) for i in range(60)]
    path = _write_video(tmp_path, frames, fps=30.0)
    config = _with_vision(
        cfg, tracking_fps=2.0, diff_threshold=5.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == [0, 15, 30, 45]
    assert [frame.timestamp_s for frame in kept] == pytest.approx([0.0, 0.5, 1.0, 1.5])
    assert stats.source_fps == pytest.approx(30.0)
    assert stats.frames_read == 60
    assert stats.frames_tracked == 4
    assert stats.frames_motion == 3  # every frame after the first changed
    assert stats.duration_s == pytest.approx(2.0)


def test_stationary_clip_still_delivers_every_tracked_frame(tmp_path, cfg):
    """A person who never moves must keep producing frames for the tracker."""
    path = _write_video(tmp_path, [_solid(40)] * 10, fps=10.0)
    config = _with_vision(
        cfg, tracking_fps=10.0, diff_threshold=1.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == list(range(10))
    assert all(frame.motion is False for frame in kept)
    assert stats.frames_read == 10
    assert stats.frames_tracked == 10
    assert stats.frames_motion == 0


def test_motion_flag_is_set_on_change_but_never_drops_a_frame(tmp_path, cfg):
    """Only the black-to-white transition is motion; all ten frames arrive."""
    frames = [_solid(0)] * 5 + [_solid(255)] * 5
    path = _write_video(tmp_path, frames, fps=10.0)
    config = _with_vision(
        cfg, tracking_fps=10.0, diff_threshold=10.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == list(range(10))
    assert [frame.motion for frame in kept] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert stats.frames_tracked == 10
    assert stats.frames_motion == 1
    assert kept[0].diff_score == pytest.approx(0.0)
    assert kept[5].diff_score > 200.0
    assert kept[6].diff_score == pytest.approx(0.0)


def test_baseline_clock_marks_frames_without_dropping_any(tmp_path, cfg):
    """A baseline is flagged every 0.5 s; every frame is still delivered."""
    path = _write_video(tmp_path, [_solid(40)] * 10, fps=10.0)
    config = _with_vision(
        cfg, tracking_fps=10.0, diff_threshold=1.0, baseline_every_s=0.5
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == list(range(10))
    assert [frame.is_baseline for frame in kept] == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert stats.frames_tracked == 10


def test_stats_are_consistent_and_caption_counter_adds_up(tmp_path, cfg):
    frames = [_solid(0)] * 5 + [_solid(255)] * 5
    path = _write_video(tmp_path, frames, fps=10.0)
    config = _with_vision(
        cfg, tracking_fps=10.0, diff_threshold=10.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert stats.frames_tracked == len(kept)
    assert stats.frames_motion <= stats.frames_tracked
    assert stats.frames_read >= stats.frames_tracked
    assert stats.frames_captioned == 0

    stats.mark_captioned(2)
    assert stats.frames_captioned == 2
    with pytest.raises(ValueError):
        stats.mark_captioned(-1)


def test_sampler_is_single_pass_and_context_manager_closes(tmp_path, cfg):
    """Iterating twice yields nothing the second time; the context manager closes."""
    path = _write_video(tmp_path, [_solid(20)] * 3, fps=10.0)
    config = _with_vision(
        cfg, tracking_fps=10.0, diff_threshold=1.0, baseline_every_s=1000.0
    )

    with FrameSampler(path, config) as sampler:
        first = list(sampler)
        second = list(sampler)

    assert len(first) == 3
    assert second == []


def test_missing_video_raises_file_not_found(tmp_path, cfg):
    with pytest.raises(FileNotFoundError):
        FrameSampler(tmp_path / "does-not-exist.mp4", cfg)


def test_sampler_rejects_a_non_positive_tracking_fps(tmp_path, cfg):
    path = _write_video(tmp_path, [_solid(10)] * 2, fps=10.0)
    # ``model_copy`` skips validation, so this proves the sampler's own guard.
    config = _with_vision(cfg, tracking_fps=0.0)
    with pytest.raises(ValueError, match="tracking_fps"):
        FrameSampler(path, config)
