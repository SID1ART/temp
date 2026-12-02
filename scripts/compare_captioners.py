"""Compare two captioners on the same frames and write MODEL_COMPARISON.md.

The official run is a manual step: point it at the final clip once it is in
``data/clips/``. Each model runs in its own subprocess, so the reported peak
RSS is per model rather than the sum of both models loaded together.

Examples::

    python scripts/compare_captioners.py --video data/clips/patrol.mp4
    python scripts/compare_captioners.py --video data/clip.mp4 --frames 20

The generated table deliberately leaves the ``correct?`` and ``notes`` columns
empty for the author's manual labels.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from drone_agent.config import AppConfig, load_config
from drone_agent.vision.captioner import build_backend, configure_torch_threads
from drone_agent.vision.detector import Detector
from drone_agent.vision.sampler import FrameSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="source clip")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config.yaml"),
        help="path to config.yaml",
    )
    parser.add_argument("--frames", type=int, default=20, help="frames per model")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "MODEL_COMPARISON.md"),
        help="markdown destination",
    )
    parser.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "docs" / "MODEL_COMPARISON.json"),
        help="machine-readable destination used by the demo scenario",
    )
    parser.add_argument("--worker-model", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-revision", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-indices", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-json", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Frame selection
# --------------------------------------------------------------------------- #


def _scan(cfg: AppConfig, video: Path) -> list[dict]:
    """Run the detector once and return per-frame metadata."""
    rows: list[dict] = []
    with Detector(cfg) as detector, FrameSampler(video, cfg) as sampler:
        for frame in sampler:
            result = detector.process(frame)
            rows.append(
                {
                    "index": frame.index,
                    "timestamp_s": frame.timestamp_s,
                    "objects": len(result.objects),
                    "events": len(result.events),
                }
            )
    return rows


def _evenly(items: list[int], count: int) -> list[int]:
    """Pick ``count`` items spread across a sorted list, including the ends."""
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    positions = np.linspace(0, len(items) - 1, count)
    return [items[int(round(position))] for position in positions]


def select_frames(rows: list[dict], target: int) -> tuple[list[int], dict[str, int]]:
    """Choose event frames first, then spaced detections, then empty frames."""
    if target <= 0:
        raise ValueError("target must be positive")
    all_indices = [row["index"] for row in rows]
    event_indices = [row["index"] for row in rows if row["events"] > 0]
    no_detection = [row["index"] for row in rows if row["objects"] == 0]
    with_objects = [row["index"] for row in rows if row["objects"] > 0]

    empty_target = min(len(no_detection), max(3, target // 5))
    empty = _evenly(no_detection, empty_target)

    event_target = min(len(event_indices), max(0, target - len(empty)))
    events = _evenly(event_indices, event_target)

    chosen = list(dict.fromkeys(events + empty))
    remaining = target - len(chosen)
    if remaining > 0:
        pool = [index for index in with_objects if index not in chosen]
        chosen.extend(_evenly(pool, remaining))
    if len(chosen) < target:
        pool = [index for index in all_indices if index not in chosen]
        chosen.extend(_evenly(pool, target - len(chosen)))

    chosen = sorted(dict.fromkeys(chosen))
    counts = {
        "event": sum(1 for index in chosen if index in event_indices),
        "no_detection": sum(1 for index in chosen if index in no_detection),
        "with_objects": sum(1 for index in chosen if index in with_objects),
    }
    return chosen, counts


def _read_frame(video: Path, index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise SystemExit(f"cannot read frame {index} from {video}")
    return frame


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #


def _run_worker(args: argparse.Namespace) -> int:
    """Load one model, warm up once, caption the selected frames, write JSON."""
    import psutil

    cfg = load_config(args.config)
    model = args.worker_model
    revision = args.worker_revision
    backend_name = "florence2" if "florence" in model.lower() else "smolvlm"
    captioner = cfg.vision.captioner.model_copy(
        update={
            "backend": backend_name,
            "model": model,
            "model_revision": revision,
            "allow_remote_code": backend_name == "florence2",
        }
    )
    cfg = cfg.model_copy(
        update={"vision": cfg.vision.model_copy(update={"captioner": captioner})}
    )
    # Set the thread count before the weights are loaded, so the measured
    # latency belongs to the same thread budget the pipeline uses.
    threads = configure_torch_threads(captioner.torch_threads)
    indices = [int(value) for value in args.worker_indices.split(",") if value]
    video = Path(args.video)

    process = psutil.Process()
    baseline = process.memory_info().rss / 1e6
    import time

    started = time.perf_counter()
    backend = build_backend(cfg)
    load_s = time.perf_counter() - started
    if backend is None:
        raise SystemExit("worker build_backend returned None")
    after_load = process.memory_info().rss / 1e6
    peak = max(baseline, after_load)

    try:
        # Warm up on the first selected frame and discard the measurement.
        backend.caption(_read_frame(video, indices[0]), captioner.prompt)
        peak = max(peak, process.memory_info().rss / 1e6)
        captions = []
        for index in indices:
            started = time.perf_counter()
            text = backend.caption(_read_frame(video, index), captioner.prompt)
            elapsed = time.perf_counter() - started
            peak = max(peak, process.memory_info().rss / 1e6)
            captions.append(
                {"index": index, "text": " ".join(str(text).split()), "latency_s": elapsed}
            )
    finally:
        backend.close()

    payload = {
        "model": model,
        "revision": revision,
        "load_s": load_s,
        "baseline_rss_mb": baseline,
        "after_load_rss_mb": after_load,
        "peak_rss_mb": peak,
        "torch_threads": threads,
        "captions": captions,
    }
    Path(args.worker_json).write_text(json.dumps(payload), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------- #
# Parent
# --------------------------------------------------------------------------- #


def _run_model(
    args: argparse.Namespace, model: str, revision: str | None, indices: list[int], out: Path
) -> dict:
    command = [
        sys.executable,
        str(SCRIPT),
        "--video",
        str(Path(args.video).resolve()),
        "--config",
        str(Path(args.config).resolve()),
        "--worker-model",
        model,
        "--worker-indices",
        ",".join(str(index) for index in indices),
        "--worker-json",
        str(out),
    ]
    if revision:
        command.extend(["--worker-revision", revision])
    print(f"running {model} ({len(indices)} frames)...", flush=True)
    # Ultralytics sets OMP_NUM_THREADS=1 when the parent builds the detector, and
    # subprocesses inherit it. Clearing it lets the worker use every CPU core,
    # otherwise every caption is ~6x slower than the same model in a clean
    # process and the latency comparison is not representative. The pipeline
    # clears the same variables, so the two measurements agree.
    env = os.environ.copy()
    env.pop("OMP_NUM_THREADS", None)
    env.pop("MKL_NUM_THREADS", None)
    completed = subprocess.run(
        command, cwd=REPO_ROOT, text=True, capture_output=True, env=env
    )
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
        raise SystemExit(f"worker failed for {model}")
    return json.loads(out.read_text(encoding="utf-8"))


def _versions() -> str:
    import psutil
    import torch
    import transformers

    return (
        f"Python {sys.version.split()[0]}, torch {torch.__version__}, "
        f"transformers {transformers.__version__}, psutil {psutil.__version__}"
    )


def _write_markdown(
    path: Path,
    args: argparse.Namespace,
    cfg: AppConfig,
    rows: list[dict],
    selected: list[int],
    counts: dict[str, int],
    results: list[dict],
) -> None:
    by_index = {row["index"]: row for row in rows}
    lines = [
        "# Model comparison",
        "",
        "> **PROVISIONAL until the labels are filled in.** The `correct?` and",
        "> `notes` columns are empty on purpose: fill them in by hand after",
        "> looking at the frames. The report was generated from",
        f"> {len(selected)} frames of `{args.video}`; if that is not the final",
        "> clip, regenerate it with",
        "> `python scripts/compare_captioners.py --video data/clips/<clip>.mp4`.",
        "",
        "Generated by `scripts/compare_captioners.py`. The `correct?` and",
        "`notes` columns are intentionally empty; fill them by hand after",
        "looking at the frames.",
        "",
        f"- Date: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- Clip: `{args.video}` (tracked frames: {len(rows)})",
        f"- Frames compared: {len(selected)} per model "
        f"(events: {counts['event']}, no detections: {counts['no_detection']}, "
        f"with objects: {counts['with_objects']})",
        f"- Tracking: `vision.tracking_fps={cfg.vision.tracking_fps}`, "
        f"prompt: {cfg.vision.captioner.prompt!r}",
        f"- Florence task: `{cfg.vision.captioner.florence_task}`",
        f"- Torch threads: `{cfg.vision.captioner.torch_threads or 'torch default'}` "
        f"(effective: {results[0].get('torch_threads', 0) if results else 0})",
        f"- Environment: {_versions()}",
        "",
        "## Summary",
        "",
        "| model | revision | load (s) | mean latency (s) | p95 latency (s) | peak RSS (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        latencies = [item["latency_s"] for item in result["captions"]]
        lines.append(
            f"| {result['model']} | `{result['revision'] or 'default'}` | "
            f"{result['load_s']:.1f} | {np.mean(latencies):.2f} | "
            f"{np.percentile(latencies, 95):.2f} | {result['peak_rss_mb']:.0f} |"
        )
    lines.extend(
        [
            "",
            "## Frames",
            "",
            "| # | frame | t (s) | objects | model | latency (s) | "
            "peak RSS (MB) | caption | correct? | notes |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    number = 0
    for index in selected:
        meta = by_index[index]
        for result in results:
            item = next(
                (entry for entry in result["captions"] if entry["index"] == index),
                None,
            )
            if item is None:
                continue
            number += 1
            caption = item["text"].replace("|", "\\|")
            lines.append(
                f"| {number} | {index} | {meta['timestamp_s']:.2f} | "
                f"{meta['objects']} | {result['model']} | "
                f"{item['latency_s']:.2f} | {result['peak_rss_mb']:.0f} | "
                f"{caption} |  |  |"
            )
    lines.extend(
        [
            "",
            "## How to reproduce",
            "",
            "```text",
            f"python scripts/compare_captioners.py --video {args.video} --frames {args.frames}",
            "```",
            "",
            "The per-model peak RSS comes from a separate subprocess per model, so",
            "it does not include the other model's memory. Latency excludes the",
            "first warm-up caption.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_json(path: Path, args: argparse.Namespace, cfg: AppConfig, results: list[dict]) -> None:
    """Write the machine-readable sidecar used by ``demo --scenario video``."""
    models = []
    for result in results:
        latencies = [item["latency_s"] for item in result["captions"]]
        models.append(
            {
                "model": result["model"],
                "revision": result["revision"],
                "load_s": result["load_s"],
                "mean_latency_s": float(np.mean(latencies)) if latencies else 0.0,
                "p95_latency_s": float(np.percentile(latencies, 95)) if latencies else 0.0,
                "peak_rss_mb": result["peak_rss_mb"],
                "torch_threads": result.get("torch_threads", 0),
                "frames": len(latencies),
            }
        )
    payload = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "video": str(args.video),
        "torch_threads": cfg.vision.captioner.torch_threads,
        "models": models,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Select frames, run both models in subprocesses and write the report."""
    args = _parse_args(argv)
    if args.worker_model:
        return _run_worker(args)

    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    cfg = load_config(args.config)

    rows = _scan(cfg, video)
    if not rows:
        raise SystemExit("no tracked frames; check vision.tracking_fps")
    selected, counts = select_frames(rows, args.frames)
    print(
        f"selected {len(selected)} frames: events={counts['event']} "
        f"no_detections={counts['no_detection']} with_objects={counts['with_objects']}"
    )
    print("indices:", selected)

    models = [
        (cfg.vision.captioner.model, cfg.vision.captioner.model_revision),
    ]
    comparison = (
        cfg.vision.captioner.comparison_model,
        cfg.vision.captioner.comparison_revision,
    )
    if comparison[0] and comparison[0] != models[0][0]:
        models.append(comparison)

    results = []
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "data" / "output") as temporary:
        for model, revision in models:
            out = Path(temporary) / f"{model.replace('/', '_')}.json"
            results.append(_run_model(args, model, revision, selected, out))

    path = Path(args.out)
    _write_markdown(path, args, cfg, rows, selected, counts, results)
    print(f"wrote {path}")
    json_path = Path(args.json_out)
    _write_json(json_path, args, cfg, results)
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
