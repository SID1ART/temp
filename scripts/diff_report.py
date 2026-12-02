"""Log the frame-difference score for every tracked frame of a clip.

Use this to calibrate ``vision.diff_threshold``. The sampler compares each
tracked frame with the previous tracked frame, so the scores are in per-stride
units: at 10 fps they describe ~100 ms of change, not one source frame.

The script prints a CSV-style table, writes ``data/output/diff_scores.csv`` and
reports percentiles plus how many frames would pass a range of candidate
thresholds. The threshold chosen from one clip is provisional; re-run this on
the final clip before treating it as calibrated.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from drone_agent.config import load_config
from drone_agent.vision.sampler import FrameSampler

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="path to the source clip")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config.yaml"),
        help="path to config.yaml (default: repo config)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="CSV destination (default: <output>/diff_scores.csv)",
    )
    return parser.parse_args(argv)


def _percentiles(scores: np.ndarray) -> dict[str, float]:
    return {
        name: float(np.percentile(scores, value))
        for name, value in (
            ("min", 0),
            ("p10", 10),
            ("p25", 25),
            ("p50", 50),
            ("p75", 75),
            ("p90", 90),
            ("p95", 95),
            ("max", 100),
        )
    }


def main(argv: list[str] | None = None) -> int:
    """Log the scores, write the CSV and print the distribution."""
    args = _parse_args(argv)
    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    cfg = load_config(args.config)

    rows: list[tuple[int, float, float, bool, bool]] = []
    with FrameSampler(video, cfg) as sampler:
        for frame in sampler:
            rows.append(
                (
                    frame.index,
                    frame.timestamp_s,
                    frame.diff_score,
                    frame.motion,
                    frame.is_baseline,
                )
            )
        stats = sampler.stats

    print("index,timestamp_s,diff_score,motion,is_baseline")
    for index, timestamp_s, score, motion, baseline in rows:
        print(
            f"{index},{timestamp_s:.3f},{score:.3f},"
            f"{int(motion)},{int(baseline)}"
        )

    out = (
        Path(args.out)
        if args.out
        else Path(cfg.paths.output) / "diff_scores.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "timestamp_s", "diff_score", "motion", "is_baseline"])
        writer.writerows(rows)

    # The first frame has no predecessor and is always 0.0; leaving it in would
    # drag every low percentile down.
    scores = np.array([row[2] for row in rows[1:]], dtype=float)
    print()
    print(f"video: {video}")
    print(f"tracked frames: {stats.frames_tracked}  source fps: {stats.source_fps:.2f}")
    print(f"csv: {out}")
    if scores.size == 0:
        print("no comparable frames (clip has fewer than two tracked frames)")
        return 0

    summary = _percentiles(scores)
    print(
        "distribution: "
        + "  ".join(f"{name}={value:.2f}" for name, value in summary.items())
    )
    print()
    print("candidate threshold -> frames passing")
    for threshold in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
        passing = int(np.count_nonzero(scores >= threshold))
        print(f"  {threshold:>2} -> {passing:>4} / {scores.size}")
    print()
    print(f"current config: vision.diff_threshold = {cfg.vision.diff_threshold}")
    print(
        "The value chosen from one clip is provisional; re-run on the final clip."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
