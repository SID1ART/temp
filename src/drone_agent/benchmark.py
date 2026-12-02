"""Scalability benchmark: synthetic frames with 384-d vectors.

This module measures the performance of the core query paths against
increasing frame counts. It uses the hashing embedder (deterministic,
no model load) so the benchmark is fast and offline.

Usage:
    python -m drone_agent benchmark           # via CLI
    python -c "from drone_agent.benchmark import run_benchmark; run_benchmark()"

The measured queries are:
- time:  timestamp range filter
- object: free-text object lookup (label + attributes)
- fts:   full-text search on caption text
- knn:   vector similarity search (k=5)
- hybrid: FTS + vector rank fusion

Each query runs `repeats` times; the report prints p50 and p95 latency.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from .config import AppConfig, load_config
from .db import connect, detect_vector_backend, init_db
from .embeddings import build_embedder, index_pending
from .models import Detection, FrameRecord
from .search import by_object_text, by_time, fts, hybrid, vector


@dataclass
class BenchmarkConfig:
    """Configuration for the benchmark run."""
    frame_counts: list[int]
    batch_size: int
    knn_k: int
    repeats: int


@dataclass
class QueryStats:
    """Latency percentiles for one query type."""
    p50_ms: float
    p95_ms: float
    mean_ms: float


@dataclass
class BenchmarkResult:
    """Complete benchmark results for one frame count."""
    frames: int
    insert_ms_per_batch: float
    index_ms_per_batch: float
    time_query: QueryStats
    object_query: QueryStats
    fts_query: QueryStats
    knn_query: QueryStats
    hybrid_query: QueryStats


# --------------------------------------------------------------------------- #
# Synthetic data generation
# --------------------------------------------------------------------------- #

LABELS = ["person", "car", "truck", "bus", "motorcycle", "bicycle", "van"]
ZONES = ["main_gate", "dock", "perimeter_fence", "garage", "driveway"]
COLORS = ["blue", "red", "white", "black", "grey", "green", "yellow"]
MAKES = ["ford f150", "toyota hilux", "delivery van", "truck", "van", "bus"]


def _random_frame(frame_id: int, base_ts: float) -> FrameRecord:
    """Generate one synthetic frame with 1-3 detections."""
    detections = []
    num_dets = random.randint(1, 3)
    for i in range(num_dets):
        label = random.choice(LABELS)
        zone = random.choice(ZONES)
        color = random.choice(COLORS)
        make = random.choice(MAKES) if label in {"car", "truck", "van", "bus"} else None
        attrs = {"color": color}
        if make:
            attrs["make"] = make
        detections.append(
            Detection(
                track_id=f"T{frame_id}_{i}",
                label=label,
                attributes=attrs,
                confidence=round(random.uniform(0.6, 0.99), 2),
                zone=zone,
            )
        )
    # Build a caption from the detections
    parts = []
    for det in detections:
        color = ""
        try:
            import json
            attrs = json.loads(det.attributes_json)
            color = attrs.get("color", "")
        except Exception:
            pass
        parts.append(f"{color} {det.label}")
    caption = ", ".join(parts) + "."
    return FrameRecord(
        frame_id=frame_id,
        timestamp=base_ts + frame_id * 5.0,  # 5 seconds between frames
        zone=random.choice(ZONES),
        lat=51.5 + random.uniform(-0.01, 0.01),
        lon=-0.1 + random.uniform(-0.01, 0.01),
        altitude_m=30.0 + random.uniform(-5, 5),
        battery_pct=max(0.0, 100.0 - frame_id * 0.1),
        caption=caption,
        source="sim",
        vlm_model="benchmark",
        detections=detections,
    )


def _bulk_insert_frames(conn, frames: list[FrameRecord], batch_size: int) -> float:
    """Insert frames in batches and return total ms."""
    from .db import insert_frames

    total_ms = 0.0
    for i in range(0, len(frames), batch_size):
        chunk = frames[i : i + batch_size]
        start = time.perf_counter()
        insert_frames(conn, chunk, batch_size=batch_size)
        total_ms += (time.perf_counter() - start) * 1000
    return total_ms


def _run_query(name: str, fn, *args, repeats: int, **kwargs) -> QueryStats:
    """Run a query `repeats` times and return p50/p95/mean in ms."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return QueryStats(
        p50_ms=times[len(times) // 2],
        p95_ms=times[int(len(times) * 0.95)],
        mean_ms=sum(times) / len(times),
    )


def run_benchmark(
    cfg: AppConfig | None = None,
    *,
    config_path: Path | None = None,
) -> list[BenchmarkResult]:
    """Run the full benchmark suite.

    Returns a list of BenchmarkResult, one per frame count.
    """
    if cfg is None:
        cfg = load_config(config_path)

    # Use hashing embedder for speed and determinism
    embeddings_cfg = cfg.embeddings.model_copy(update={"backend": "hashing"})
    cfg = cfg.model_copy(update={"embeddings": embeddings_cfg})

    results: list[BenchmarkResult] = []

    for frame_count in cfg.benchmark.frame_counts:
        print(f"\n=== {frame_count} frames ===")

        # Create fresh database
        db_path = Path(f"data/benchmark_{frame_count}.db")
        if db_path.exists():
            db_path.unlink()
        conn = connect(db_path)
        init_db(conn)

        try:
            # Generate frames
            print(f"  Generating {frame_count} frames...", end=" ", flush=True)
            gen_start = time.perf_counter()
            frames = [_random_frame(i, 1_700_000_000.0) for i in range(frame_count)]
            gen_ms = (time.perf_counter() - gen_start) * 1000
            print(f"{gen_ms:.0f} ms")

            # Bulk insert
            print(f"  Inserting (batch={cfg.benchmark.batch_size})...", end=" ", flush=True)
            insert_ms = _bulk_insert_frames(conn, frames, cfg.benchmark.batch_size)
            insert_per_batch = insert_ms / (frame_count / cfg.benchmark.batch_size)
            print(f"{insert_ms:.0f} ms total ({insert_per_batch:.1f} ms/batch)")

            # Build embedder and index vectors
            print("  Indexing vectors...", end=" ", flush=True)
            embedder = build_embedder(cfg)
            backend = detect_vector_backend(conn, cfg.vector.backend)
            index_start = time.perf_counter()
            indexed = index_pending(conn, cfg, embedder, backend)
            index_ms = (time.perf_counter() - index_start) * 1000
            index_per_batch = index_ms / (frame_count / cfg.benchmark.batch_size)
            print(f"{index_ms:.0f} ms total ({index_per_batch:.1f} ms/batch, {indexed} vectors)")

            # Prepare query parameters
            mid_frame = frame_count // 2
            mid_ts = frames[mid_frame].timestamp
            start_ts = mid_ts - timedelta(seconds=300)  # 5 minute window
            end_ts = mid_ts + timedelta(seconds=300)

            # Run queries
            print(f"  Running queries (repeats={cfg.benchmark.repeats})...")
            time_stats = _run_query(
                "time", by_time, conn, start_ts, end_ts, limit=cfg.benchmark.knn_k,
                repeats=cfg.benchmark.repeats,
            )
            object_stats = _run_query(
                "object", by_object_text, conn, "blue ford f150", limit=cfg.benchmark.knn_k,
                repeats=cfg.benchmark.repeats,
            )
            fts_stats = _run_query(
                "fts", fts, conn, "person", limit=cfg.benchmark.knn_k,
                repeats=cfg.benchmark.repeats,
            )
            knn_stats = _run_query(
                "knn", vector, conn,
                embedder.encode(["blue truck at dock"])[0],
                k=cfg.benchmark.knn_k,
                backend=backend,
                model=embedder.model_name,
                candidate_multiplier=cfg.vector.candidate_multiplier,
                repeats=cfg.benchmark.repeats,
            )
            hybrid_stats = _run_query(
                "hybrid", hybrid, conn,
                "blue truck at dock",
                embedder.encode(["blue truck at dock"])[0],
                k=cfg.benchmark.knn_k,
                backend=backend,
                model=embedder.model_name,
                candidate_multiplier=cfg.vector.candidate_multiplier,
                repeats=cfg.benchmark.repeats,
            )

            results.append(BenchmarkResult(
                frames=frame_count,
                insert_ms_per_batch=insert_per_batch,
                index_ms_per_batch=index_per_batch,
                time_query=time_stats,
                object_query=object_stats,
                fts_query=fts_stats,
                knn_query=knn_stats,
                hybrid_query=hybrid_stats,
            ))

        finally:
            conn.close()
            db_path.unlink(missing_ok=True)

    return results


def format_results(results: list[BenchmarkResult]) -> str:
    """Format benchmark results as a markdown table."""
    lines = [
        "# Benchmark Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Insert & Index",
        "",
        "| frames | insert ms/batch | index ms/batch |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.frames:,} | {r.insert_ms_per_batch:.1f} | {r.index_ms_per_batch:.1f} |")

    lines.extend([
        "",
        "## Query Latency (ms, p50 / p95 / mean)",
        "",
        "| frames | time | object | fts | knn | hybrid |",
        "|---|---|---|---|---|---|",
    ])
    for r in results:
        t = r.time_query
        o = r.object_query
        f = r.fts_query
        k = r.knn_query
        h = r.hybrid_query
        lines.append(
            f"| {r.frames:,} | "
            f"{t.p50_ms:.1f}/{t.p95_ms:.1f}/{t.mean_ms:.1f} | "
            f"{o.p50_ms:.1f}/{o.p95_ms:.1f}/{o.mean_ms:.1f} | "
            f"{f.p50_ms:.1f}/{f.p95_ms:.1f}/{f.mean_ms:.1f} | "
            f"{k.p50_ms:.1f}/{k.p95_ms:.1f}/{k.mean_ms:.1f} | "
            f"{h.p50_ms:.1f}/{h.p95_ms:.1f}/{h.mean_ms:.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - manual run
    cfg = load_config()
    res = run_benchmark(cfg)
    print("\n" + format_results(res))