"""Manual detector smoke run: real YOLO weights, real clip, printed numbers.

This script is deliberately **not** collected by pytest: it downloads weights,
imports torch and decodes a video, none of which belong in the offline suite.

Acceptance run (the real clip is required)::

    python scripts/detector_smoke.py --video data/clip.mp4

If no clip is supplied and ``data/clip.mp4`` is missing, the script falls back
to a short clip built by repeating Ultralytics' ``bus.jpg`` sample. That
fallback only proves the wiring works; it is not an acceptance result because
the zone polygons are calibrated for the real footage.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from drone_agent.config import load_config
from drone_agent.vision.detector import Detector
from drone_agent.vision.sampler import FrameSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
BUS_URL = "https://ultralytics.com/images/bus.jpg"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=None, help="source clip (default: data/clip.mp4)")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config.yaml"),
        help="path to config.yaml (default: repo config)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stop after N tracked frames (0 = whole clip)",
    )
    return parser.parse_args(argv)


def _fallback_clip(destination: Path, frames: int = 60, fps: int = 10) -> Path:
    """Build a short clip by repeating the Ultralytics ``bus.jpg`` sample."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        try:
            urllib.request.urlretrieve(BUS_URL, destination.with_suffix(".jpg"))
        except OSError as exc:  # pragma: no cover - manual script
            raise SystemExit(f"cannot download the bus.jpg fallback: {exc}") from exc

    image = cv2.imread(str(destination.with_suffix(".jpg")))
    if image is None:  # pragma: no cover - manual script
        raise SystemExit("cannot decode the bus.jpg fallback")
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():  # pragma: no cover - manual script
        raise SystemExit(f"cannot open a video writer for {destination}")
    try:
        for _ in range(frames):
            writer.write(image)
    finally:
        writer.release()
    return destination


def _resolve_video(requested: str | None) -> tuple[Path, bool]:
    """Return ``(path, is_fallback)``."""
    if requested:
        path = Path(requested)
        if not path.is_file():
            raise SystemExit(f"video not found: {path}")
        return path, False
    default = REPO_ROOT / "data" / "clip.mp4"
    if default.is_file():
        return default, False
    return _fallback_clip(REPO_ROOT / "data" / "smoke_fallback.mp4"), True


def main(argv: list[str] | None = None) -> int:
    """Run the detector over a clip and print tracking and dwell numbers."""
    args = _parse_args(argv)
    cfg = load_config(args.config)
    video, is_fallback = _resolve_video(args.video)

    print(f"video: {video}{'  (FALLBACK run check, not acceptance)' if is_fallback else ''}")
    print(f"weights: {cfg.vision.detector.weights}")
    print(
        "tracking_fps="
        f"{cfg.vision.tracking_fps} conf={cfg.vision.detector.conf} "
        f"imgsz={cfg.vision.detector.imgsz} device={cfg.vision.detector.device}"
    )

    kinds: Counter[str] = Counter()
    processed = 0
    elapsed = 0.0

    with Detector(cfg) as detector, FrameSampler(video, cfg) as sampler:
        for frame in sampler:
            started = time.perf_counter()
            result = detector.process(frame)
            elapsed += time.perf_counter() - started
            processed += 1

            if result.events or result.objects:
                ids = ",".join(str(obj.track_id) for obj in result.objects) or "-"
                print(
                    f"t={result.timestamp_s:7.2f}s frame={result.index:5d} "
                    f"motion={int(result.motion)} objects={len(result.objects)} "
                    f"ids=[{ids}] untracked={result.untracked}"
                )
            for event in result.events:
                kinds[event.kind] += 1
                zone = f" zone={event.zone}" if event.zone else ""
                dwell = f" dwell={event.dwell_s:.2f}s" if event.dwell_s is not None else ""
                print(
                    f"  event {event.kind:15s} track={event.track_id} "
                    f"label={event.label}{zone}{dwell}"
                )

            if args.limit and processed >= args.limit:
                break
        detector_stats = detector.stats.summary()
        sampler_stats = sampler.stats.summary()

    fps = processed / elapsed if elapsed > 0 else 0.0
    print()
    print(f"detector: {detector_stats}")
    print(f"sampler:  {sampler_stats}")
    print(f"events:   {dict(sorted(kinds.items()))}")
    print(f"speed:    {processed} frames in {elapsed:.2f}s = {fps:.2f} detection fps")
    print(f"weights file: {_weights_path(cfg)}")
    print(f"versions: {_versions()}")
    return 0


def _weights_path(cfg) -> str:
    """Report where the weights file actually lives, if it has been cached."""
    name = Path(cfg.vision.detector.weights).name
    for candidate in (
        Path(cfg.vision.detector.weights),
        Path(cfg.paths.data_dir) / "models" / name,
        REPO_ROOT / name,
    ):
        if candidate.is_file():
            return f"{candidate} ({candidate.stat().st_size / 1e6:.1f} MB)"
    return f"{name} (not cached yet; Ultralytics will download it)"


def _versions() -> str:
    """Report the versions that matter for reproducing this run."""
    import supervision
    import torch
    import ultralytics

    return (
        f"ultralytics={ultralytics.__version__} supervision={supervision.__version__} "
        f"torch={torch.__version__} opencv={cv2.__version__} numpy={np.__version__}"
    )


if __name__ == "__main__":
    sys.exit(main())
