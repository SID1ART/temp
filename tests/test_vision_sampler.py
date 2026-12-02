"""Frame sampler: FPS decimation, difference gate, baseline clock and stats.

Every test writes a tiny real video and decodes it with OpenCV, so the gate
logic is exercised through the same code path the pipeline uses. No models are
downloaded and nothing touches the network.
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


def test_fps_decimation_and_timestamps(tmp_path, cfg):
    """30 fps sampled at 2 fps evaluates every 15th frame at index/fps time."""
    frames = [_solid(i * 4 % 256) for i in range(60)]
    path = _write_video(tmp_path, frames, fps=30.0)
    config = _with_vision(
        cfg, sample_fps=2.0, diff_threshold=5.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == [0, 15, 30, 45]
    assert [frame.timestamp_s for frame in kept] == pytest.approx([0.0, 0.5, 1.0, 1.5])
    assert stats.source_fps == pytest.approx(30.0)
    assert stats.frames_read == 60
    assert stats.frames_sampled == 4
    assert stats.frames_kept == 4
    assert stats.frames_skipped_diff == 0
    assert stats.duration_s == pytest.approx(2.0)


def test_identical_frames_are_skipped(tmp_path, cfg):
    """The first frame is kept; the nine identical ones are dropped."""
    path = _write_video(tmp_path, [_solid(40)] * 10, fps=10.0)
    config = _with_vision(
        cfg, sample_fps=10.0, diff_threshold=1.0, baseline_every_s=1000.0
    )

    kept, stats = _collect(path, config)

    assert len(kept) == 1
    assert kept[0].index == 0
    assert kept[0].is_baseline is True
    assert stats.frames_read == 10
    assert stats.frames_sampled == 10
    assert stats.frames_kept == 1
    assert stats.frames_skipped_diff == 9


def test_baseline_frame_is_retained_even_when_nothing_moves(tmp_path, cfg):
    """A baseline is forced every 0.5 s despite zero frame difference."""
    path = _write_video(tmp_path, [_solid(40)] * 10, fps=10.0)
    config = _with_vision(
        cfg, sample_fps=10.0, diff_threshold=1.0, baseline_every_s=0.5
    )

    kept, stats = _collect(path, config)

    assert [frame.index for frame in kept] == [0, 5]
    assert [frame.timestamp_s for frame in kept] == pytest.approx([0.0, 0.5])
    assert all(frame.is_baseline for frame in kept)
    assert stats.frames_kept == 2
    assert stats.frames_skipped_diff == 8


def test_change_above_threshold_is_kept(tmp_path, cfg):
    """A large change is kept even when no baseline is due."""
    frames = [_solid(0)] * 5 + [_solid(255)] * 5
    path = _write_video(tmp_path, frames, fps=10.0)
    config = _with_vision(
        cfg, sample_fps=10.0, diff_threshold=10.0, baseline_every_s=1000.0
    )

    kept, _ = _collect(path, config)

    assert [frame.index for frame in kept] == [0, 5]
    assert [frame.is_baseline for frame in kept] == [True, False]
    assert kept[0].diff_score is None
    assert kept[1].diff_score is not None
    assert kept[1].diff_score > 10.0


def test_stats_are_consistent_and_sent_to_vlm_is_tracked(tmp_path, cfg):
    """Sampled frames split into kept plus skipped, and the VLM counter adds up."""
    frames = [_solid(0)] * 5 + [_solid(255)] * 5
    path = _write_video(tmp_path, frames, fps=10.0)
    config = _with_vision(
        cfg, sample_fps=10.0, diff_threshold=10.0, baseline_every_s=1000.0
    )

    _, stats = _collect(path, config)

    assert stats.frames_sampled == stats.frames_kept + stats.frames_skipped_diff
    assert stats.frames_read >= stats.frames_sampled
    assert stats.frames_sent_to_vlm == 0

    stats.mark_sent_to_vlm(2)
    assert stats.frames_sent_to_vlm == 2
    with pytest.raises(ValueError):
        stats.mark_sent_to_vlm(-1)


def test_sampler_is_single_pass_and_context_manager_closes(tmp_path, cfg):
    """Iterating twice yields nothing the second time; the context manager closes."""
    path = _write_video(tmp_path, [_solid(20)] * 3, fps=10.0)
    config = _with_vision(
        cfg, sample_fps=10.0, diff_threshold=1.0, baseline_every_s=1000.0
    )

    with FrameSampler(path, config) as sampler:
        first = list(sampler)
        second = list(sampler)

    assert len(first) == 1
    assert second == []


def test_missing_video_raises_file_not_found(tmp_path, cfg):
    with pytest.raises(FileNotFoundError):
        FrameSampler(tmp_path / "does-not-exist.mp4", cfg)


def test_sampler_rejects_a_non_positive_sample_fps(tmp_path, cfg):
    path = _write_video(tmp_path, [_solid(10)] * 2, fps=10.0)
    # ``model_copy`` skips validation, so this proves the sampler's own guard.
    config = _with_vision(cfg, sample_fps=0.0)
    with pytest.raises(ValueError, match="sample_fps"):
        FrameSampler(path, config)
