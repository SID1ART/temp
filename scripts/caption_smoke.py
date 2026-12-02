"""Load one captioning model and caption one frame, with timings and memory.

This is the manual smoke test used to decide whether a model is usable on this
machine before a full comparison run. It downloads weights on first use.

Examples::

    python scripts/caption_smoke.py --model microsoft/Florence-2-base \
        --revision 5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac --allow-remote-code

    python scripts/caption_smoke.py \
        --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
        --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import psutil

from drone_agent.config import load_config
from drone_agent.vision.captioner import build_backend

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model id")
    parser.add_argument("--revision", default=None, help="pinned commit revision")
    parser.add_argument("--video", default="data/clip.mp4", help="clip to sample")
    parser.add_argument("--frame", type=int, default=30, help="0-based frame index")
    parser.add_argument(
        "--allow-remote-code",
        action="store_true",
        help="required for Florence-2",
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config.yaml"),
        help="path to config.yaml",
    )
    return parser.parse_args(argv)


def _read_frame(path: Path, index: int):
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


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def main(argv: list[str] | None = None) -> int:
    """Load the model, caption a frame twice and print the measurements."""
    args = _parse_args(argv)
    video = REPO_ROOT / args.video if not Path(args.video).is_absolute() else Path(args.video)
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    frame = _read_frame(video, args.frame)

    cfg = load_config(args.config)
    backend_name = "florence2" if "florence" in args.model.lower() else "smolvlm"
    captioner = cfg.vision.captioner.model_copy(
        update={
            "backend": backend_name,
            "model": args.model,
            "model_revision": args.revision,
            "allow_remote_code": args.allow_remote_code,
        }
    )
    cfg = cfg.model_copy(
        update={"vision": cfg.vision.model_copy(update={"captioner": captioner})}
    )

    baseline = _rss_mb()
    started = time.perf_counter()
    try:
        backend = build_backend(cfg)
    except Exception as exc:  # noqa: BLE001 - smoke test reports the failure
        print(f"FAILED to load {args.model} at {args.revision}: {type(exc).__name__}: {exc}")
        return 1
    load_s = time.perf_counter() - started
    after_load = _rss_mb()
    if backend is None:
        raise SystemExit("build_backend returned no backend")
    peak = max(baseline, after_load)

    try:
        started = time.perf_counter()
        first = backend.caption(frame, cfg.vision.captioner.prompt)
        first_s = time.perf_counter() - started
        peak = max(peak, _rss_mb())
        started = time.perf_counter()
        second = backend.caption(frame, cfg.vision.captioner.prompt)
        second_s = time.perf_counter() - started
        peak = max(peak, _rss_mb())
    finally:
        backend.close()

    print(f"model: {args.model}")
    print(f"revision: {args.revision}")
    print(f"video: {video} frame={args.frame}")
    print(f"load: {load_s:.2f}s  rss baseline={baseline:.0f}MB after_load={after_load:.0f}MB")
    print(f"first caption: {first_s:.2f}s  {first!r}")
    print(f"second caption: {second_s:.2f}s  {second!r}")
    print(f"peak rss: {peak:.0f}MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
