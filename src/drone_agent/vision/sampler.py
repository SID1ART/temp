"""Frame sampling for the real-video pipeline.

Three deterministic gates run in order:

1. **FPS decimation** — only every ``round(source_fps / sample_fps)``-th decoded
   frame is evaluated, so a 30 fps clip sampled at 2 fps is inspected 15x less
   often.
2. **Frame difference** — the mean absolute difference between the downscaled
   greyscale frame and the last *kept* frame. A frame below the configured
   threshold is dropped as near-identical, so a stationary camera does not send
   the same picture to the VLM over and over.
3. **Baseline clock** — every ``baseline_every_s`` seconds the frame is kept
   even when nothing moved, so the scene still gets a periodic caption.

Timestamps are derived from the decoded frame index and the container's fps.
The wall clock is never read, so two runs over the same file produce identical
timestamps and counts.

The class is a single-pass iterator. ``stats`` is populated as frames are
consumed and is final once iteration ends; ``frames_sent_to_vlm`` is bumped by
the caller (the captioner) through :meth:`SamplerStats.mark_sent_to_vlm`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import AppConfig

logger = logging.getLogger(__name__)

__all__ = ["FrameSampler", "SampledFrame", "SamplerStats"]


@dataclass(frozen=True, eq=False)
class SampledFrame:
    """A frame that passed the sampling gates.

    ``index`` is the 0-based index in the source video and ``timestamp_s`` is
    ``index / source_fps`` — never the wall clock. ``diff_score`` is the mean
    absolute grey difference against the previous kept frame, or ``None`` for
    the very first frame (which has nothing to compare with).
    """

    index: int
    timestamp_s: float
    image: np.ndarray
    is_baseline: bool
    diff_score: float | None


@dataclass
class SamplerStats:
    """Counters printed by the §18.3 gating output.

    ``frames_read`` counts every decoded frame; ``frames_sampled`` counts those
    that survived FPS decimation; ``frames_kept`` is what the detector sees;
    ``frames_skipped_diff`` is the difference gate's rejections. Invariant:
    ``frames_sampled == frames_kept + frames_skipped_diff``.
    """

    source_fps: float = 0.0
    duration_s: float = 0.0
    frames_read: int = 0
    frames_sampled: int = 0
    frames_skipped_diff: int = 0
    frames_kept: int = 0
    frames_sent_to_vlm: int = 0

    def mark_sent_to_vlm(self, count: int = 1) -> None:
        """Record that ``count`` kept frames were captioned."""
        if count < 0:
            raise ValueError("count must not be negative")
        self.frames_sent_to_vlm += count

    def summary(self) -> str:
        """One-line breakdown for logs and the CLI."""
        return (
            f"read={self.frames_read} sampled={self.frames_sampled} "
            f"kept={self.frames_kept} skipped_diff={self.frames_skipped_diff} "
            f"sent_to_vlm={self.frames_sent_to_vlm}"
        )


class FrameSampler:
    """Decode a video, apply the three gates and yield kept frames.

    Parameters come from ``cfg.vision``; nothing here is hardcoded. The capture
    is released automatically when iteration finishes, and the instance can also
    be used as a context manager::

        with FrameSampler("data/clip.mp4", cfg) as sampler:
            for frame in sampler:
                ...
        print(sampler.stats.summary())

    Raises:
        FileNotFoundError: the video path does not exist.
        ValueError: OpenCV cannot open the file or it reports a non-positive fps.
    """

    def __init__(self, path: str | Path, cfg: AppConfig) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")

        vision = cfg.vision
        if vision.sample_fps <= 0:
            raise ValueError("vision.sample_fps must be positive")
        self._sample_fps = vision.sample_fps
        self._diff_threshold = vision.diff_threshold
        self._diff_downscale = vision.diff_downscale
        self._baseline_every_s = vision.baseline_every_s

        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"cannot open video: {self.path}")
        self._capture = capture

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if source_fps <= 0:
            capture.release()
            raise ValueError(f"video reports a non-positive fps: {self.path}")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.source_fps = source_fps
        #: Decode every ``stride``-th frame. ``round`` gives the fps closest to
        #: the request when the ratio is not integral.
        self.stride = max(1, round(source_fps / self._sample_fps))
        self.stats = SamplerStats(
            source_fps=source_fps,
            duration_s=(frame_count / source_fps) if frame_count > 0 else 0.0,
        )

        self._previous_gray: np.ndarray | None = None
        self._last_baseline_s: float | None = None
        self._closed = False

        logger.info(
            "sampling %s: %.3f fps, every %d frame(s) (~%.2f fps), baseline %.1f s",
            self.path,
            source_fps,
            self.stride,
            source_fps / self.stride,
            self._baseline_every_s,
        )

    # -- iteration ---------------------------------------------------------- #

    def __iter__(self) -> Iterator[SampledFrame]:
        """Yield kept frames in presentation order."""
        if self._closed:
            return
        try:
            index = 0
            while True:
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    break
                self.stats.frames_read += 1
                if index % self.stride == 0:
                    sampled = self._gate(index, frame)
                    if sampled is not None:
                        yield sampled
                index += 1
        finally:
            self.close()
            logger.info("sampling finished: %s", self.stats.summary())

    def _gate(self, index: int, frame: np.ndarray) -> SampledFrame | None:
        """Apply the difference and baseline gates to one decimated frame."""
        self.stats.frames_sampled += 1
        timestamp_s = index / self.source_fps
        gray = self._downscaled_gray(frame)

        if self._previous_gray is None:
            # Nothing to compare against: the first frame is always a baseline.
            diff_score = None
            is_baseline = True
        else:
            diff_score = self._mean_abs_diff(gray, self._previous_gray)
            baseline_due = (
                self._last_baseline_s is None
                or timestamp_s - self._last_baseline_s >= self._baseline_every_s
            )
            if not baseline_due and diff_score < self._diff_threshold:
                self.stats.frames_skipped_diff += 1
                return None
            is_baseline = baseline_due

        self.stats.frames_kept += 1
        self._previous_gray = gray
        if is_baseline:
            self._last_baseline_s = timestamp_s
        return SampledFrame(
            index=index,
            timestamp_s=timestamp_s,
            image=frame,
            is_baseline=is_baseline,
            diff_score=diff_score,
        )

    def _downscaled_gray(self, frame: np.ndarray) -> np.ndarray:
        """Greyscale frame, downscaled before the difference to save CPU."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._diff_downscale >= 1.0:
            return gray
        height = max(1, round(gray.shape[0] * self._diff_downscale))
        width = max(1, round(gray.shape[1] * self._diff_downscale))
        return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _mean_abs_diff(current: np.ndarray, previous: np.ndarray) -> float:
        """Mean absolute grey difference in the 0-255 range.

        ``int16`` avoids the ``uint8`` wrap that would turn a large drop into a
        small number.
        """
        delta = current.astype(np.int16) - previous.astype(np.int16)
        return float(np.abs(delta).mean())

    # -- lifecycle ---------------------------------------------------------- #

    def close(self) -> None:
        """Release the OpenCV capture. Safe to call more than once."""
        if not self._closed:
            self._capture.release()
            self._closed = True

    def __enter__(self) -> FrameSampler:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
