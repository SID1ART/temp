"""Frame sampling for the real-video pipeline.

The sampler has two jobs and keeps them separate:

* **deliver frames for detection and tracking** — every ``round(source_fps /
  tracking_fps)``-th decoded frame is yielded, ungated. ByteTrack needs a
  continuous stream, so a stationary person must still produce a frame at the
  tracking rate even when nothing in the picture changes.
* **annotate each frame** — a per-frame ``motion`` flag (mean absolute
  difference against the previous tracked frame, downscaled first) and a
  ``is_baseline`` flag (one frame every ``baseline_every_s`` seconds). These
  flags do **not** drop frames; the pipeline uses them later, together with
  tracker events, to choose captioning candidates.

Timestamps are derived from the decoded frame index and the container's fps.
The wall clock is never read, so two runs over the same file produce identical
timestamps and counts.

The class is a single-pass iterator. ``stats`` is populated as frames are
consumed and is final once iteration ends; ``frames_captioned`` is bumped by
the caller (the captioner) through :meth:`SamplerStats.mark_captioned`.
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
    """One frame delivered to detection and tracking.

    ``index`` is the 0-based index in the source video and ``timestamp_s`` is
    ``index / source_fps`` - never the wall clock. ``motion`` is ``True`` when
    the downscaled greyscale frame differs from the previous tracked frame by
    at least ``diff_threshold``; ``diff_score`` is that raw mean absolute
    difference, kept so the threshold can be calibrated from a real clip. The
    first frame has no predecessor, so both are ``0.0``/``False``.
    ``is_baseline`` marks the first frame and one frame every
    ``baseline_every_s`` seconds.
    """

    index: int
    timestamp_s: float
    image: np.ndarray
    motion: bool
    is_baseline: bool
    diff_score: float = 0.0


@dataclass
class SamplerStats:
    """Counters printed by the §18.3 gating output.

    ``frames_read`` counts every decoded frame; ``frames_tracked`` counts the
    frames delivered to detection/tracking; ``frames_motion`` counts those
    whose ``motion`` flag is set; ``frames_captioned`` is bumped by the
    captioner. Invariant: ``frames_motion <= frames_tracked``.
    """

    source_fps: float = 0.0
    duration_s: float = 0.0
    frames_read: int = 0
    frames_tracked: int = 0
    frames_motion: int = 0
    frames_captioned: int = 0

    def mark_captioned(self, count: int = 1) -> None:
        """Record that ``count`` tracked frames were captioned."""
        if count < 0:
            raise ValueError("count must not be negative")
        self.frames_captioned += count

    def summary(self) -> str:
        """One-line breakdown for logs and the CLI."""
        return (
            f"read={self.frames_read} tracked={self.frames_tracked} "
            f"motion={self.frames_motion} captioned={self.frames_captioned}"
        )


class FrameSampler:
    """Decode a video and yield every tracked frame with its flags.

    Parameters come from ``cfg.vision``; nothing here is hardcoded. The capture
    is released automatically when iteration finishes, and the instance can also
    be used as a context manager::

        with FrameSampler("data/clip.mp4", cfg) as sampler:
            for frame in sampler:
                ...
        print(sampler.stats.summary())

    Raises:
        FileNotFoundError: the video path does not exist.
        ValueError: OpenCV cannot open the file, it reports a non-positive fps,
            or ``vision.tracking_fps`` is not positive.
    """

    def __init__(self, path: str | Path, cfg: AppConfig) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")

        vision = cfg.vision
        if vision.tracking_fps <= 0:
            raise ValueError("vision.tracking_fps must be positive")
        self._tracking_fps = vision.tracking_fps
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
        self.stride = max(1, round(source_fps / self._tracking_fps))
        self.stats = SamplerStats(
            source_fps=source_fps,
            duration_s=(frame_count / source_fps) if frame_count > 0 else 0.0,
        )

        self._previous_gray: np.ndarray | None = None
        self._last_baseline_s: float | None = None
        self._closed = False

        logger.info(
            "tracking %s at %.2f fps: every %d frame(s) of %.3f fps, baseline %.1f s",
            self.path,
            source_fps / self.stride,
            self.stride,
            source_fps,
            self._baseline_every_s,
        )

    # -- iteration ---------------------------------------------------------- #

    def __iter__(self) -> Iterator[SampledFrame]:
        """Yield every tracked frame in presentation order, with its flags."""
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
                    yield self._tracked_frame(index, frame)
                index += 1
        finally:
            self.close()
            logger.info("sampling finished: %s", self.stats.summary())

    def _tracked_frame(self, index: int, frame: np.ndarray) -> SampledFrame:
        """Build one tracked frame, setting the motion and baseline flags."""
        timestamp_s = index / self.source_fps
        gray = self._downscaled_gray(frame)
        diff_score = 0.0

        if self._previous_gray is None:
            # Nothing to compare against: no motion, but the first baseline.
            motion = False
            is_baseline = True
        else:
            diff_score = self._mean_abs_diff(gray, self._previous_gray)
            motion = diff_score >= self._diff_threshold
            is_baseline = (
                self._last_baseline_s is None
                or timestamp_s - self._last_baseline_s >= self._baseline_every_s
            )

        self.stats.frames_tracked += 1
        if motion:
            self.stats.frames_motion += 1
        self._previous_gray = gray
        if is_baseline:
            self._last_baseline_s = timestamp_s

        return SampledFrame(
            index=index,
            timestamp_s=timestamp_s,
            image=frame,
            motion=motion,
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
