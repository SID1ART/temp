"""The scripted demo.

The pipeline scenario is the recording path: simulate -> ingest -> alerts ->
explain -> summary. It is deterministic (seeded simulator, fixed config, no
wall clock) so re-recording produces the same lines.

While the author-owned rule stubs in ``rules.py`` still raise, the demo keeps
working with the drone-health rules only and shows a loud panel saying so. The
panel disappears by itself once the rules land; nothing here needs editing.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import AppConfig
from .db import (
    clear_derived_tables,
    connect,
    count_rows,
    detect_vector_backend,
    fetch_alerts,
    init_db,
)
from .embeddings import build_embedder, describe, index_pending
from .eventlog import format_alert
from .ingest import RULES_NOT_IMPLEMENTED, ingest_frames
from .models import human_zone
from .search import by_object_text, hybrid, vector
from .simulator import generate_patrol
from .summarizer import (
    build_summaries,
    format_level_counts,
    video_summary,
    write_summaries,
)

try:
    from .agent import LLMNotConfigured, ask

    # The agent package itself imports without LangChain; the framework itself
    # is the optional part, so probe for it instead of relying on the import.
    _AGENT_AVAILABLE = importlib.util.find_spec("langchain") is not None
except Exception:  # pragma: no cover - defensive: the package always imports
    _AGENT_AVAILABLE = False

__all__ = [
    "run_pipeline",
    "run_video_demo",
    "reset_outputs",
    "reset_video_outputs",
    "load_comparison",
    "warn_if_rules_unimplemented",
    "run_search_agent_demo",
    "SEVERITIES",
]

SEVERITIES = ("CRITICAL", "WARNING", "INFO")


def _banner(console: Console, step: int, total: int, title: str) -> None:
    console.rule(f"[bold]STEP {step}/{total} - {title}[/bold]", characters="=")


def _table(*columns: str) -> Table:
    """Create a table with the given column names."""
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for column in columns:
        table.add_column(column)
    return table


def _pause(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def warn_if_rules_unimplemented(report, console: Console) -> None:
    """Make the temporary gap visible in the terminal, not only in the log."""
    if report.rules_status != RULES_NOT_IMPLEMENTED:
        return
    console.print(
        Panel(
            "The author-owned rule stubs in rules.py are not implemented yet, so\n"
            "night_person, loitering, restricted_zone_entry and vehicle_reentry\n"
            "were skipped for this run. Drone-health rules (battery, altitude,\n"
            "telemetry gap) still ran. This panel disappears once rules.py lands.",
            title="WARNING: detection rules not implemented",
            border_style="yellow",
        )
    )


def reset_outputs(cfg: AppConfig, console: Console) -> None:
    """Remove generated state so the next run starts clean.

    The database file goes first; if it cannot be removed (for example because
    it is open), the derived tables — vectors and summaries — are cleared
    instead, so a rebuild never mixes old embeddings with new frames.
    """
    targets = [
        cfg.paths.db,
        Path(f"{cfg.paths.db}-wal"),
        Path(f"{cfg.paths.db}-shm"),
        cfg.paths.log,
        cfg.paths.data_dir / "patrol.json",
    ]
    removed = []
    for target in targets:
        if target.exists():
            target.unlink()
            removed.append(target.name)

    derived = {"frame_vectors": 0, "summaries": 0}
    if cfg.paths.db.exists():
        conn = connect(cfg.paths.db)
        try:
            init_db(conn)
            derived = clear_derived_tables(conn)
        finally:
            conn.close()

    console.print(f"reset: removed {len(removed)} file(s)")
    if any(derived.values()):
        console.print(
            f"reset: cleared {derived['frame_vectors']} vector(s) "
            f"and {derived['summaries']} summary row(s)"
        )


def _write_patrol(cfg: AppConfig) -> tuple[Path, int, int]:
    frames = generate_patrol(cfg)
    target = cfg.paths.data_dir / "patrol.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps([frame.model_dump(mode="json") for frame in frames], indent=2),
        encoding="utf-8",
    )
    return target, len(frames), len({frame.frame_id for frame in frames})


def _summary_table(conn, report) -> Table:
    table = Table(show_header=True, header_style="bold", title="Patrol summary")
    table.add_column("metric")
    table.add_column("value", justify="right")

    table.add_row("frames", str(count_rows(conn, "frames")))
    table.add_row("objects", str(count_rows(conn, "objects")))
    table.add_row("visits", str(count_rows(conn, "visits")))

    for severity in SEVERITIES:
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM alerts WHERE severity = ?", (severity,)
        ).fetchone()["n"]
        table.add_row(f"alerts {severity}", str(count))
    table.add_row("alerts total", str(count_rows(conn, "alerts")))

    stats = report.rule_stats
    table.add_row("confidence-gate rejections", str(stats.gated_low_confidence))
    table.add_row("cooldown suppressions", str(stats.suppressed_by_cooldown))
    return table


def reset_video_outputs(cfg: AppConfig, console: Console) -> None:
    """Remove the video database so the next clip run starts clean.

    The video database is separate from the simulated patrol database on
    purpose, so it gets its own reset helper.
    """
    targets = [
        cfg.paths.video_db,
        Path(f"{cfg.paths.video_db}-wal"),
        Path(f"{cfg.paths.video_db}-shm"),
    ]
    removed = 0
    for target in targets:
        if target.exists():
            target.unlink()
            removed += 1
    console.print(f"reset: removed {removed} video database file(s)")


def load_comparison(path: Path) -> dict | None:
    """Read the machine-readable model comparison, if it exists.

    ``scripts/compare_captioners.py`` writes the markdown report for the
    repository and a JSON sidecar for the terminal. When the sidecar is
    missing the caller says which script to run instead of inventing numbers.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _comparison_path() -> Path:
    """Locate ``docs/MODEL_COMPARISON.json`` without depending on the cwd.

    The source tree comes first (an editable install or a direct checkout),
    then the working directory (a wheel install run from the project
    directory).
    """
    candidates = (
        Path(__file__).resolve().parents[2] / "docs" / "MODEL_COMPARISON.json",
        Path.cwd() / "docs" / "MODEL_COMPARISON.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _comparison_table(comparison: dict) -> Table:
    """Build the terminal table for the model comparison."""
    table = Table(
        show_header=True,
        header_style="bold",
        title="Model comparison",
        title_justify="left",
    )
    table.add_column("model")
    table.add_column("revision")
    table.add_column("load (s)", justify="right")
    table.add_column("mean (s)", justify="right")
    table.add_column("p95 (s)", justify="right")
    table.add_column("peak RSS (MB)", justify="right")
    for row in comparison.get("models", []):
        table.add_row(
            str(row.get("model", "")),
            str(row.get("revision") or "default"),
            f"{float(row.get('load_s', 0.0)):.1f}",
            f"{float(row.get('mean_latency_s', 0.0)):.2f}",
            f"{float(row.get('p95_latency_s', 0.0)):.2f}",
            f"{float(row.get('peak_rss_mb', 0.0)):.0f}",
        )
    return table


def run_video_demo(
    cfg: AppConfig,
    console: Console,
    *,
    fast: bool = False,
    pause_seconds: float | None = None,
    template: bool = False,
) -> dict:
    """Run the video scenario: reset, plan, process, stats, alerts, comparison.

    The clip comes from ``vision.video``. The frames go into
    ``paths.video_db``, never into the simulated patrol database, so both can
    coexist.
    """
    seconds = (
        0.0
        if fast
        else (
            pause_seconds
            if pause_seconds is not None
            else cfg.demo.pause_seconds
        )
    )

    def pause() -> None:
        _pause(seconds)

    total = 6
    console.print()

    _banner(console, 1, total, "Reset the video database")
    reset_video_outputs(cfg, console)
    console.print(f"[dim]database: {cfg.paths.video_db}[/dim]")
    pause()

    _banner(console, 2, total, "Caption plan")
    captioner = cfg.vision.captioner
    console.print(
        f"backend [bold]{captioner.backend}[/bold] | model [bold]{captioner.model}[/bold]"
    )
    console.print(
        f"[dim]budget: {captioner.max_captions} call(s), "
        f"~{captioner.max_captions * captioner.expected_latency_s:.0f}s, "
        f"limit {captioner.max_caption_minutes:.0f} min[/dim]"
    )
    console.print(
        f"[dim]torch threads: {captioner.torch_threads or 'torch default'}[/dim]"
    )
    console.print(
        "[dim]the estimate is what the pipeline plans before it starts; "
        "the caption cache makes a re-run free[/dim]"
    )
    pause()

    _banner(console, 3, total, "Process the clip")
    try:
        from .vision.pipeline import process_video as run_video
    except ImportError as exc:
        console.print(
            f"[red]the vision extras are not installed:[/red] {exc}\n"
            "[dim]pip install -r requirements-vision.txt[/dim]"
        )
        return {}

    source = cfg.vision.video
    if not source.is_file():
        console.print(f"[red]video not found:[/red] {source}")
        console.print(
            "[dim]put a clip in data/clips/ and point vision.video at it[/dim]"
        )
        return {}

    console.print(f"[dim]clip: {source}[/dim]")
    run = run_video(cfg, source, template=template)

    stats = run.pipeline.stats
    gating = Table(show_header=True, header_style="bold", title="Gating stats")
    gating.add_column("counter")
    gating.add_column("value", justify="right")
    gating.add_row("frames read", str(stats.frames_read))
    gating.add_row("frames tracked", str(stats.frames_tracked))
    gating.add_row("motion frames", str(stats.frames_motion))
    gating.add_row("skipped by difference gate", str(stats.frames_no_motion))
    gating.add_row("sent to the VLM", str(stats.frames_vlm))
    gating.add_row("template captions", str(stats.frames_template))
    gating.add_row("caption cache hits", str(stats.frames_cached))
    gating.add_row("frames saved", str(stats.frames_saved))
    gating.add_row("detections", str(stats.detections))
    gating.add_row("torch threads", str(stats.torch_threads))
    gating.add_row("elapsed", f"{stats.elapsed_s:.1f}s")
    console.print(gating)

    caption_stats = run.pipeline.caption_stats
    if caption_stats is not None and caption_stats.latencies:
        console.print(
            f"[dim]caption latency in this pipeline: "
            f"mean {caption_stats.mean_latency():.1f}s, "
            f"p95 {caption_stats.p95_latency():.1f}s[/dim]"
        )
    if run.pipeline.annotated_video is not None:
        console.print(
            f"[bold]annotated video:[/bold] {run.pipeline.annotated_video} "
            f"({stats.annotated_frames} frame(s))"
        )
    pause()

    _banner(console, 4, total, "Search the clip")
    conn = _demo_conn(cfg, cfg.paths.video_db)
    try:
        frames = by_object_text(conn, "person", limit=5)
        for row in frames:
            console.print(
                f"  [cyan]{row.timestamp.strftime('%H:%M:%S')}[/cyan] "
                f"{human_zone(row.zone)}  {row.caption}",
                highlight=False,
            )
        console.print(f"[dim]{len(frames)} frame(s)[/dim]")
    finally:
        conn.close()
    pause()

    _banner(console, 5, total, "Alerts and summary")
    conn = _demo_conn(cfg, cfg.paths.video_db)
    try:
        stored = fetch_alerts(conn)
        for alert in stored:
            console.print(format_alert(alert), highlight=False)
        if not stored:
            console.print("[dim]no alerts[/dim]")
        summary_rows = build_summaries(conn, cfg)
        written = write_summaries(conn, summary_rows)
        console.print(f"[dim]wrote {written} summary row(s)[/dim]")
        console.print(f"[bold]One sentence:[/bold] {video_summary(conn, cfg)}")
        counts = {
            "frames": count_rows(conn, "frames"),
            "objects": count_rows(conn, "objects"),
            "visits": count_rows(conn, "visits"),
            "alerts": count_rows(conn, "alerts"),
            "summaries": count_rows(conn, "summaries"),
        }
    finally:
        conn.close()
    pause()

    _banner(console, 6, total, "Model comparison")
    comparison = load_comparison(_comparison_path())
    if comparison is None:
        console.print(
            "[dim]no comparison report yet; run "
            "scripts/compare_captioners.py --video <clip>[/dim]"
        )
    else:
        console.print(_comparison_table(comparison))
        console.print(
            f"[dim]generated {comparison.get('generated', 'unknown')}; "
            "the correct? column in docs/MODEL_COMPARISON.md is filled in by hand[/dim]"
        )

    return counts


def run_pipeline(cfg: AppConfig, console: Console, *, pause_seconds: float = 0.0) -> dict:
    """Run the five demo steps and return the counts used by the summary."""
    reset_outputs(cfg, console)
    console.print()

    _banner(console, 1, 5, "Simulate patrol")
    patrol_path, frame_count, unique_count = _write_patrol(cfg)
    console.print(
        f"Wrote [bold]{frame_count}[/bold] frames "
        f"([bold]{unique_count}[/bold] unique) to [cyan]{patrol_path}[/cyan]"
    )
    _pause(pause_seconds)

    _banner(console, 2, 5, "Ingest frames and evaluate rules")
    from .ingest import read_frames

    conn = connect(cfg.paths.db)
    init_db(conn)
    try:
        report = ingest_frames(read_frames(patrol_path), conn, cfg)
        console.print(
            f"Inserted [bold]{report.frames_inserted}[/bold] frames, "
            f"[bold]{report.detections_inserted}[/bold] detections, "
            f"[bold]{report.visits_recorded}[/bold] visits "
            f"({report.duplicates_skipped} duplicate(s) skipped, "
            f"{report.reordered} reordered)."
        )
        warn_if_rules_unimplemented(report, console)
        _pause(pause_seconds)

        _banner(console, 3, 5, "Alerts")
        stored = fetch_alerts(conn)
        if stored:
            for alert in stored:
                console.print(format_alert(alert), highlight=False)
        else:
            console.print("[dim]no alerts[/dim]")
        _pause(pause_seconds)

        _banner(console, 4, 5, "Explain")
        for alert in stored:
            console.print(
                f"  [cyan]{alert.rule_id}[/cyan] episode={alert.episode_id} "
                f"evidence={json.dumps(alert.evidence, sort_keys=True)}",
                highlight=False,
            )
        _pause(pause_seconds)

        _banner(console, 5, 5, "Summary")
        console.print(_summary_table(conn, report))
        summary_rows = build_summaries(conn, cfg)
        written = write_summaries(conn, summary_rows)
        breakdown = format_level_counts(summary_rows)
        suffix = f": {breakdown}" if breakdown else ""
        console.print(f"[dim]wrote {written} summary row(s){suffix}[/dim]")
        console.print(f"[bold]One sentence:[/bold] {video_summary(conn, cfg)}")
        counts = {
            "frames": count_rows(conn, "frames"),
            "objects": count_rows(conn, "objects"),
            "visits": count_rows(conn, "visits"),
            "alerts": count_rows(conn, "alerts"),
            "summaries": count_rows(conn, "summaries"),
            "rules_status": report.rules_status,
        }
    finally:
        conn.close()

    return counts


def _demo_conn(cfg: AppConfig, db: Path | None = None):
    conn = connect(db if db is not None else cfg.paths.db)
    init_db(conn)
    return conn


def run_search_agent_demo(cfg: AppConfig, console: Console, *, fast: bool = False) -> dict:
    """Semantic + hybrid + object search, alerts, summary, then the agent.

    Runs entirely offline when no LLM key is configured; the agent step is
    replaced by an honest one-liner so the recording never pretends an LLM
    answered. The step count is 6 with a key and 5 without one.
    """
    def pause():
        _pause(0.0 if fast else cfg.demo.pause_seconds)

    has_llm = bool(_AGENT_AVAILABLE and cfg.llm.model.strip() and cfg.llm.api_key)
    total = 6 if has_llm else 5

    console.print()

    _banner(console, 1, total, "Semantic search")
    console.print('[dim]query: "person near the dock"[/dim]')
    conn = _demo_conn(cfg)
    vector_ok = True
    embedder = None
    backend = None
    try:
        embedder = build_embedder(cfg)
        backend = detect_vector_backend(conn, cfg.vector.backend)
        indexed = index_pending(conn, cfg, embedder, backend)
        console.print(f"[dim]{describe(cfg, embedder, backend)} | vectors indexed: {indexed}[/dim]")
        rows = vector(
            conn,
            embedder.encode(["person near the dock"])[0],
            k=5,
            backend=backend,
            model=embedder.model_name,
            candidate_multiplier=cfg.vector.candidate_multiplier,
        )
        for row in rows:
            console.print(
                f"  [cyan]{row.timestamp.strftime('%H:%M:%S')}[/cyan] "
                f"{human_zone(row.zone)}  score={row.score:.3f}  {row.caption}",
                highlight=False,
            )
        console.print(f"[dim]{len(rows)} frame(s)[/dim]")
    except (ImportError, RuntimeError) as exc:
        # The vector stack is an optional extra; say so instead of crashing.
        vector_ok = False
        console.print(f"[yellow]semantic search unavailable: {exc}[/yellow]")
        console.print("[dim]install the search extra to enable it: pip install '.[search]'[/dim]")
    pause()

    _banner(console, 2, total, "Hybrid search (FTS + vector, rank fusion)")
    console.print('[dim]query: "blue f150 at the gate"[/dim]')
    if vector_ok:
        rows = hybrid(
            conn,
            "blue f150 at the gate",
            embedder.encode(["blue f150 at the gate"])[0],
            k=5,
            backend=backend,
            model=embedder.model_name,
            candidate_multiplier=cfg.vector.candidate_multiplier,
        )
        for row in rows:
            console.print(
                f"  [cyan]{row.timestamp.strftime('%H:%M:%S')}[/cyan] "
                f"{human_zone(row.zone)}  score={row.score:.3f}  {row.caption}",
                highlight=False,
            )
        console.print(f"[dim]{len(rows)} frame(s)[/dim]")
    else:
        console.print("[dim]skipped: the vector stack is not installed[/dim]")
    pause()

    try:
        _banner(console, 3, total, "Object search with visit count")
        console.print('[dim]query: "blue f150"[/dim]')
        from .search import visit_count as _visit_count

        frames = by_object_text(conn, "blue f150", limit=5)
        count = _visit_count(conn, "blue f150")
        for row in frames:
            console.print(
                f"  [cyan]{row.timestamp.strftime('%H:%M:%S')}[/cyan] "
                f"{human_zone(row.zone)}  {row.caption}",
                highlight=False,
            )
        console.print(f"[dim]{len(frames)} frame(s), visit_count={count}[/dim]")
        pause()

        _banner(console, 4, total, "Alerts")
        stored = fetch_alerts(conn)
        for alert in stored:
            console.print(format_alert(alert), highlight=False)
        if not stored:
            console.print("[dim]no alerts[/dim]")
        pause()

        _banner(console, 5, total, "Summary")
        rows = build_summaries(conn, cfg)
        written = write_summaries(conn, rows)
        for row in rows:
            console.print(
                f"  [cyan]{row.start_ts.strftime('%H:%M')}[/cyan] "
                f"{row.level:<9} {row.text}",
                highlight=False,
            )
        breakdown = format_level_counts(rows)
        suffix = f": {breakdown}" if breakdown else ""
        console.print(f"[dim]wrote {written} summary row(s){suffix}[/dim]")
        console.print(f"[bold]One sentence:[/bold] {video_summary(conn, cfg)}")
        counts = {
            "frames": count_rows(conn, "frames"),
            "objects": count_rows(conn, "objects"),
            "alerts": count_rows(conn, "alerts"),
            "summaries": count_rows(conn, "summaries"),
        }
    finally:
        conn.close()

    if has_llm:
        console.print()
        _banner(console, 6, total, "Analyst agent")
        agent_conn = connect(cfg.paths.db)
        init_db(agent_conn)
        try:
            from .agent.tools import build_tools as _build_tools

            tools = _build_tools(agent_conn, cfg, embedder, backend)
            answer = ask("How many times did the blue F150 enter?", cfg, tools)
            console.print(f"[bold]Agent:[/bold] {answer}")
        except (LLMNotConfigured, RuntimeError) as exc:
            console.print(f"[yellow]{exc}[/yellow]")
        finally:
            agent_conn.close()
    else:
        console.print()
        console.print(
            "[yellow]LLM not configured; showing deterministic summary instead.[/yellow]"
        )

    return counts


def run_benchmark_demo(cfg: AppConfig, console: Console, *, fast: bool = False) -> dict:
    """Run the benchmark demo: synthetic frames at three scales.

    This uses the hashing embedder (deterministic, no model download) and
    prints insert/index/query latency tables for 10k, 50k and 100k frames.
    """
    from .benchmark import format_results, run_benchmark

    def pause() -> None:
        _pause(0.0 if fast else cfg.demo.pause_seconds)

    total = 3
    console.print()

    _banner(console, 1, total, "Generate & insert 10k frames")
    console.print("[dim]uses hashing embedder; no model download[/dim]")
    results = run_benchmark(cfg)
    pause()

    _banner(console, 2, total, "Results at 10k / 50k / 100k")
    for r in results:
        console.print(f"[bold]{r.frames:,} frames[/bold]")
        table = _table("metric", "value")
        table.add_row("insert ms/batch", f"{r.insert_ms_per_batch:.1f}")
        table.add_row("index ms/batch", f"{r.index_ms_per_batch:.1f}")
        table.add_row(
            "time query (p50/p95/mean ms)",
            f"{r.time_query.p50_ms:.1f}/{r.time_query.p95_ms:.1f}/{r.time_query.mean_ms:.1f}",
        )
        table.add_row(
            "object query (p50/p95/mean ms)",
            f"{r.object_query.p50_ms:.1f}/{r.object_query.p95_ms:.1f}/{r.object_query.mean_ms:.1f}",
        )
        table.add_row(
            "fts query (p50/p95/mean ms)",
            f"{r.fts_query.p50_ms:.1f}/{r.fts_query.p95_ms:.1f}/{r.fts_query.mean_ms:.1f}",
        )
        table.add_row(
            "knn query (p50/p95/mean ms)",
            f"{r.knn_query.p50_ms:.1f}/{r.knn_query.p95_ms:.1f}/{r.knn_query.mean_ms:.1f}",
        )
        table.add_row(
            "hybrid query (p50/p95/mean ms)",
            f"{r.hybrid_query.p50_ms:.1f}/{r.hybrid_query.p95_ms:.1f}/{r.hybrid_query.mean_ms:.1f}",
        )
        console.print(table)
        console.print()
    pause()

    _banner(console, 3, total, "Markdown for docs/BENCHMARK.md")
    console.print(format_results(results))

    return {"frames_tested": sum(r.frames for r in results)}
