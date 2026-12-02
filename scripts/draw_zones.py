"""Draw the configured zone polygons on one video frame and save a PNG.

This is a manual calibration aid, not part of the pipeline. Use it to check
that the normalised polygons in ``config.yaml`` actually cover the parts of the
scene you think they do before running the detector on the whole clip.

Examples::

    python scripts/draw_zones.py --video data/clip.mp4 --time 4.5
    python scripts/draw_zones.py --video data/clip.mp4 --index 120 --out data/output/zones.png

The polygons come from ``vision.zones`` and are scaled to the decoded frame,
exactly as :class:`drone_agent.vision.detector.Detector` scales them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from drone_agent.config import AppConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="path to the source clip")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config.yaml"),
        help="path to config.yaml (default: repo config)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, default=None, help="0-based frame index")
    group.add_argument("--time", type=float, default=None, help="timestamp in seconds")
    parser.add_argument(
        "--out",
        default=None,
        help="output PNG (default: <output>/zones_<index>.png)",
    )
    return parser.parse_args(argv)


def _probe(path: Path) -> tuple[float, int]:
    """Return ``(source_fps, frame_count)`` for the clip."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    if source_fps <= 0:
        raise SystemExit(f"clip reports a non-positive fps: {path}")
    return source_fps, frame_count


def _read_frame(path: Path, index: int) -> np.ndarray:
    """Decode one frame by index."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise SystemExit(f"cannot read frame {index} from {path}")
    return frame


def _draw(frame: np.ndarray, cfg: AppConfig) -> np.ndarray:
    """Return a copy of ``frame`` with every configured polygon and its name."""
    height, width = frame.shape[:2]
    canvas = frame.copy()
    for name, polygon in cfg.vision.zones.items():
        points = np.array(
            [[int(round(x * width)), int(round(y * height))] for x, y in polygon],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [points], isClosed=True, color=(0, 255, 0), thickness=2)
        centre = points.mean(axis=0).astype(int)
        cv2.putText(
            canvas,
            name,
            (int(centre[0]), int(centre[1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


def main(argv: list[str] | None = None) -> int:
    """Draw the zones on the requested frame and write a PNG."""
    args = _parse_args(argv)
    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")

    cfg = load_config(args.config)
    source_fps, frame_count = _probe(video)

    index = (
        int(round(args.time * source_fps))
        if args.time is not None
        else (args.index or 0)
    )
    if index < 0 or (frame_count > 0 and index >= frame_count):
        raise SystemExit(
            f"frame index {index} is outside the clip (0..{frame_count - 1})"
        )

    canvas = _draw(_read_frame(video, index), cfg)
    out = Path(args.out) if args.out else Path(cfg.paths.output) / f"zones_{index}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), canvas):
        raise SystemExit(f"cannot write {out}")
    print(f"wrote {out} (frame {index}, {canvas.shape[1]}x{canvas.shape[0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
