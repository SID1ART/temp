"""Write an annotated copy of a clip for the demo recordings.

The annotated video is the human-readable half of the pipeline: it shows what
the detector saw and why the pipeline decided to spend a caption on a frame.

Each frame carries:

* the configured zone polygons, drawn in a stable colour per zone;
* a bounding box per tracked object, with the track id;
* the dwell timer for every zone the object is currently confirmed in;
* the caption text, but only when a real VLM produced it - a template
  caption would just be noise on screen;
* the UTC timestamp and the source frame index.

The writer tries a few codecs and keeps the first one that opens, because
OpenCV builds differ in which fourcc they accept. If none works the writer
stays disabled and the pipeline says so instead of failing the whole run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import AppConfig
from .detector import FrameDetections, TrackedObject

logger = logging.getLogger(__name__)

__all__ = ["AnnotatedWriter"]

#: ``(fourcc, suffix)`` pairs tried in order. The suffix is only used when the
#: requested path does not already end with it.
_CODEC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("mp4v", ".mp4"),
    ("avc1", ".mp4"),
    ("MJPG", ".avi"),
    ("FFV1", ".avi"),
)

#: Stable BGR colours for the object classes the detector is configured for.
_LABEL_COLOURS: dict[str, tuple[int, int, int]] = {
    "person": (60, 76, 231),
    "bicycle": (60, 180, 231),
    "car": (40, 190, 40),
    "motorcycle": (200, 120, 40),
    "bus": (40, 80, 200),
    "truck": (150, 60, 160),
}


def _colour_for(label: str) -> tuple[int, int, int]:
    """Return a stable BGR colour for an object label."""
    key = label.strip().lower()
    if key in _LABEL_COLOURS:
        return _LABEL_COLOURS[key]
    # Deterministic fallback: the same label always gets the same colour.
    digest = sum((index + 1) * ord(char) for index, char in enumerate(key))
    return (64 + digest % 160, 64 + (digest // 7) % 160, 64 + (digest // 13) % 160)


class AnnotatedWriter:
    """Draw the pipeline's view of a clip into a video file.

    Parameters:
        path: where the annotated video should be written. The suffix may be
            replaced if the requested container cannot hold the codec.
        size: ``(width, height)`` of the frames.
        fps: frame rate of the output.
        cfg: the resolved application config, used for the zone polygons.

    Use it as a context manager::

        with AnnotatedWriter(path, (w, h), fps, cfg) as writer:
            writer.write(image, detections, caption=caption)
    """

    def __init__(
        self,
        path: str | Path,
        size: tuple[int, int],
        fps: float,
        cfg: AppConfig,
    ) -> None:
        self._cfg = cfg
        self._size = (int(size[0]), int(size[1]))
        self._fps = float(fps) if fps and fps > 0 else 1.0
        self._requested = Path(path)
        self._path: Path | None = None
        self._writer: Any | None = None
        self._frames_written = 0
        self._open()

    # -- construction ------------------------------------------------------- #

    def _open(self) -> None:
        """Create the video writer with the first codec that works."""
        for fourcc, suffix in _CODEC_CANDIDATES:
            target = self._requested.with_suffix(suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(target),
                cv2.VideoWriter_fourcc(*fourcc),
                self._fps,
                self._size,
            )
            if writer.isOpened():
                self._writer = writer
                self._path = target
                if target != self._requested:
                    logger.warning(
                        "annotated video written as %s instead of %s (codec %s)",
                        target,
                        self._requested,
                        fourcc,
                    )
                logger.info(
                    "annotated video: %s (%s, %.2f fps, %dx%d)",
                    target,
                    fourcc,
                    self._fps,
                    self._size[0],
                    self._size[1],
                )
                return
            writer.release()
        logger.warning(
            "no usable video codec found; the annotated video will be skipped"
        )

    # -- properties --------------------------------------------------------- #

    @property
    def ok(self) -> bool:
        """True when a writer was opened and frames are being recorded."""
        return self._writer is not None

    @property
    def path(self) -> Path | None:
        """The file actually being written, or ``None`` when disabled."""
        return self._path

    @property
    def frames_written(self) -> int:
        """How many frames have been written so far."""
        return self._frames_written

    # -- drawing ------------------------------------------------------------ #

    def _scale(self) -> float:
        """Font scale that keeps the text readable at any resolution."""
        return max(0.4, self._size[1] / 720.0 * 0.6)

    def _put(
        self,
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        colour: tuple[int, int, int],
        *,
        thickness: int = 1,
    ) -> None:
        """Draw one line of text."""
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            self._scale(),
            colour,
            thickness,
            cv2.LINE_AA,
        )

    def _draw_zones(self, image: np.ndarray) -> None:
        """Draw the configured zone polygons."""
        width, height = self._size
        for index, (name, polygon) in enumerate(self._cfg.vision.zones.items()):
            points = np.array(
                [[int(x * width), int(y * height)] for x, y in polygon], dtype=np.int32
            ).reshape(-1, 1, 2)
            colour = (
                200,
                120 + (index * 40) % 120,
                60 + (index * 70) % 180,
            )
            cv2.polylines(image, [points], True, colour, 2, cv2.LINE_AA)
            cv2.putText(
                image,
                name,
                (int(points[0][0][0]), max(14, int(points[0][0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self._scale(),
                colour,
                2,
                cv2.LINE_AA,
            )

    def _draw_objects(
        self, image: np.ndarray, objects: tuple[TrackedObject, ...]
    ) -> None:
        """Draw a box, the track id and the dwell timer per object."""
        scale = self._scale()
        for obj in objects:
            x1, y1, x2, y2 = (int(value) for value in obj.xyxy)
            colour = _colour_for(obj.label)
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            label = f"{obj.label} #{obj.track_id}"
            cv2.putText(
                image,
                label,
                (x1, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                colour,
                2,
                cv2.LINE_AA,
            )
            dwell_text = " ".join(
                f"{zone} {obj.dwell_s[zone]:.0f}s"
                for zone in obj.zones
                if zone in obj.dwell_s
            )
            if dwell_text:
                cv2.putText(
                    image,
                    dwell_text,
                    (x1, y2 + int(14 + 8 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    colour,
                    1,
                    cv2.LINE_AA,
                )

    def _draw_banner(
        self, image: np.ndarray, caption: str | None, timestamp: str, frame_index: int
    ) -> None:
        """Draw the timestamp and, when present, the real caption."""
        scale = self._scale()
        self._put(image, f"{timestamp}  frame {frame_index}", (8, 18), (255, 255, 255))
        if not caption:
            return
        # Keep the caption to a single line that fits the frame width.
        budget = max(16, int(self._size[0] / (9 * scale)))
        text = caption if len(caption) <= budget else caption[: budget - 1] + "…"
        height = int(20 + 10 * scale)
        cv2.rectangle(image, (0, 0), (self._size[0], height), (20, 20, 20), -1)
        self._put(image, text, (8, int(height - 6)), (0, 230, 255), thickness=2)

    # -- public API --------------------------------------------------------- #

    def write(
        self,
        image: np.ndarray,
        detections: FrameDetections | None = None,
        *,
        caption: str | None = None,
        timestamp: str = "",
        frame_index: int = 0,
    ) -> bool:
        """Draw and write one frame. Returns True when a frame was written."""
        if self._writer is None:
            return False
        canvas = image.copy()
        self._draw_zones(canvas)
        if detections is not None:
            self._draw_objects(canvas, detections.objects)
        self._draw_banner(canvas, caption, timestamp, frame_index)
        self._writer.write(canvas)
        self._frames_written += 1
        return True

    def close(self) -> None:
        """Release the writer."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> AnnotatedWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
