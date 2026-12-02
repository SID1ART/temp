"""Command line interface.

Presentation only: every command loads the config, delegates to a library
function and renders the result. No thresholds are duplicated here.

Commands that are not implemented yet (``benchmark``) exist and exit with
status 2 instead of silently doing nothing, so a scripted demo fails loudly
rather than appearing to work.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from datetime import date as date_type
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from . import demo as demo_module
from .agent import LLMNotConfigured, ask, build_tools
from .benchmark import format_results, run_benchmark
from .config import AppConfig, ConfigError, load_config, parse_time_window
from .db import (
    connect,
    detect_vector_backend,
    fetch_alerts,
    get_meta,
    init_db,
)
from .embeddings import build_embedder, describe, index_pending
from .ingest import ingest_frames, read_frames
from .models import FrameResult, human_zone
from .search import (
    by_object_text,
    by_time,
    by_zone,
    fts,
    hybrid,
    list_visits,
    vector,
    visit_count,
)
from .simulator import generate_patrol
from .summarizer import build_summaries, format_level_counts, video_summary, write_summaries

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Drone Security Analyst Agent: patrol telemetry, alerts and search.",
)

console = Console(emoji=False)

ConfigOption = typer.Option(None, "--config", help="Path to config.yaml (default: repo root).")

DbOption = typer.Option(
    None,
    "--db",
    help="Database to read (default: paths.db; use paths.video_db for a clip).",
)


def _cfg(path: Path | None) -> AppConfig:
    try:
        return load_config(path)
    except ConfigError as exc:
        console.print(f"[red]config error:[/red] {exc}")
        raise typer.Exit(2) from exc


def _open_db(cfg: AppConfig, db: Path | None = None) -> sqlite3.Connection:
    conn = connect(db if db is not None else cfg.paths.db)
    init_db(conn)
    return conn


def _patrol_start(cfg: AppConfig, conn: sqlite3.Connection):
    stored = get_meta(conn, "patrol_start")
    if stored:
        from datetime import datetime

        return datetime.fromisoformat(stored)
    return cfg.simulator.start


def _table(*columns: str) -> Table:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for column in columns:
        table.add_column(column)
    return table


def _print_frames(rows: list[FrameResult]) -> None:
    if not rows:
        console.print("[dim]no matching frames[/dim]")
        return
    scored = any(row.score is not None for row in rows)
    table = _table("time", "zone", "score", "caption") if scored else _table(
        "time", "zone", "caption"
    )
    for row in rows:
        score = f"{row.score:.3f}" if row.score is not None else ""
        if scored:
            table.add_row(
                row.timestamp.strftime("%H:%M:%S"), human_zone(row.zone), score, row.caption
            )
        else:
            table.add_row(
                row.timestamp.strftime("%H:%M:%S"), human_zone(row.zone), row.caption
            )
    console.print(table)
    console.print(f"[dim]{len(rows)} frame(s)[/dim]")


def _print_alerts(alerts, *, explain: bool = False) -> None:
    if not alerts:
        console.print("[dim]no alerts[/dim]")
        return
    table = _table("time", "severity", "rule", "zone", "message")
    for alert in alerts:
        table.add_row(
            alert.timestamp.strftime("%H:%M:%S"),
            alert.severity,
            alert.rule_id,
            human_zone(alert.zone),
            alert.message,
        )
    console.print(table)
    console.print(f"[dim]{len(alerts)} alert(s)[/dim]")

    if explain:
        console.print()
        console.print("[bold]Why these fired[/bold]")
        for alert in alerts:
            evidence = json.dumps(alert.evidence, sort_keys=True)
            console.print(
                f"  [cyan]{alert.timestamp.strftime('%H:%M:%S')}[/cyan] "
                f"{alert.rule_id}  episode={alert.episode_id}\n"
                f"    evidence={evidence}",
                highlight=False,
            )


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def simulate(
    out: Annotated[
        Path | None, typer.Option("--out", help="Where to write the patrol JSON.")
    ] = None,
    config: Path | None = ConfigOption,
) -> None:
    """Generate the deterministic patrol and write it as JSON."""
    cfg = _cfg(config)
    frames = generate_patrol(cfg)
    target = out or (cfg.paths.data_dir / "patrol.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps([frame.model_dump(mode="json") for frame in frames], indent=2),
        encoding="utf-8",
    )
    unique = len({frame.frame_id for frame in frames})
    console.print(
        f"Wrote [bold]{len(frames)}[/bold] frames "
        f"([bold]{unique}[/bold] unique) to [cyan]{target}[/cyan]"
    )


@app.command()
def ingest(
    input_path: Annotated[
        Path | None,
        typer.Option("--input", help="Patrol JSON to ingest (default: data/patrol.json)."),
    ] = None,
    strict_rules: bool = typer.Option(
        False,
        "--strict-rules",
        help="Fail instead of tolerating unimplemented rule stubs.",
    ),
    config: Path | None = ConfigOption,
) -> None:
    """Load frames into SQLite and evaluate the rule engine."""
    cfg = _cfg(config)
    source = input_path or (cfg.paths.data_dir / "patrol.json")
    if not source.is_file():
        console.print(f"[red]input not found:[/red] {source} (run `simulate` first)")
        raise typer.Exit(2)

    frames = read_frames(source)
    conn = _open_db(cfg)
    try:
        report = ingest_frames(frames, conn, cfg, strict_rules=strict_rules)
        embedder = build_embedder(cfg)
        backend = detect_vector_backend(conn, cfg.vector.backend)
        indexed = index_pending(conn, cfg, embedder, backend)
    finally:
        conn.close()

    table = _table("counter", "value")
    table.add_row("frames read", str(report.frames_read))
    table.add_row("frames inserted", str(report.frames_inserted))
    table.add_row("duplicates skipped", str(report.duplicates_skipped))
    table.add_row("reordered", str(report.reordered))
    table.add_row("detections inserted", str(report.detections_inserted))
    table.add_row("visits recorded", str(report.visits_recorded))
    table.add_row("alerts", str(len(report.alerts)))
    table.add_row("vectors indexed", str(indexed))
    console.print(table)
    console.print(describe(cfg, embedder, backend))

    demo_module.warn_if_rules_unimplemented(report, console)


@app.command()
def alerts(
    severity: str | None = typer.Option(
        None, "--severity", help="INFO, WARNING or CRITICAL."
    ),
    explain: bool = typer.Option(False, "--explain", help="Show evidence for each alert."),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """List stored alerts, oldest first."""
    cfg = _cfg(config)
    conn = _open_db(cfg, db)
    try:
        rows = fetch_alerts(conn, severity=severity.upper() if severity else None)
    finally:
        conn.close()
    _print_alerts(rows, explain=explain)


@app.command()
def query(
    object_label: str | None = typer.Option(
        None, "--object", help="Free-text object query, e.g. 'blue f150' or 'person'."
    ),
    zone: str | None = typer.Option(None, "--zone", help="Drone zone, e.g. dock."),
    from_: str | None = typer.Option(None, "--from", help="ISO-8601 timestamp or HH:MM."),
    to: str | None = typer.Option(None, "--to", help="ISO-8601 timestamp or HH:MM."),
    on_date: str | None = typer.Option(
        None, "--date", help="Anchor time-only --from/--to to this YYYY-MM-DD."
    ),
    limit: int = typer.Option(20, "--limit", help="Maximum rows."),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """Query frames by object, zone or time."""
    cfg = _cfg(config)
    conn = _open_db(cfg, db)
    try:
        anchor = date_type.fromisoformat(on_date) if on_date else None
        try:
            start, end = parse_time_window(
                from_, to, patrol_start=_patrol_start(cfg, conn), on_date=anchor
            )
        except (ConfigError, ValueError) as exc:
            console.print(f"[red]invalid time window:[/red] {exc}")
            raise typer.Exit(2) from exc
        if object_label is not None:
            rows = by_object_text(
                conn, object_label, zone=zone, start=start, end=end, limit=limit
            )
        elif zone is not None:
            rows = by_zone(conn, zone, start=start, end=end, limit=limit)
        else:
            rows = by_time(conn, start=start, end=end, limit=limit)
    finally:
        conn.close()
    _print_frames(rows)


@app.command()
def search(
    text: str = typer.Argument(..., help="Search text over frame captions."),
    limit: int = typer.Option(20, "--limit", help="Maximum rows."),
    semantic: bool = typer.Option(
        False, "--semantic", help="Vector search using the configured embedder."
    ),
    hybrid_mode: bool = typer.Option(
        False, "--hybrid", help="Fuse full-text and vector results with rank fusion."
    ),
    zone: str | None = typer.Option(None, "--zone", help="Drone zone, e.g. dock."),
    from_: str | None = typer.Option(None, "--from", help="ISO-8601 timestamp or HH:MM."),
    to: str | None = typer.Option(None, "--to", help="ISO-8601 timestamp or HH:MM."),
    on_date: str | None = typer.Option(
        None, "--date", help="Anchor time-only --from/--to to this YYYY-MM-DD."
    ),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """Full-text search, optionally semantic or hybrid."""
    if semantic and hybrid_mode:
        console.print("[red]choose either --semantic or --hybrid, not both[/red]")
        raise typer.Exit(2)

    cfg = _cfg(config)
    conn = _open_db(cfg, db)
    try:
        if semantic or hybrid_mode:
            anchor = date_type.fromisoformat(on_date) if on_date else None
            try:
                start, end = parse_time_window(
                    from_, to, patrol_start=_patrol_start(cfg, conn), on_date=anchor
                )
            except (ConfigError, ValueError) as exc:
                console.print(f"[red]invalid time window:[/red] {exc}")
                raise typer.Exit(2) from exc

            embedder = build_embedder(cfg)
            backend = detect_vector_backend(conn, cfg.vector.backend)
            index_pending(conn, cfg, embedder, backend)
            console.print(f"[dim]{describe(cfg, embedder, backend)}[/dim]")
            embedding = embedder.encode([text])[0]
            if hybrid_mode:
                rows = hybrid(
                    conn,
                    text,
                    embedding,
                    k=limit,
                    start=start,
                    end=end,
                    zone=zone,
                    backend=backend,
                    model=embedder.model_name,
                    candidate_multiplier=cfg.vector.candidate_multiplier,
                )
            else:
                rows = vector(
                    conn,
                    embedding,
                    k=limit,
                    start=start,
                    end=end,
                    zone=zone,
                    backend=backend,
                    model=embedder.model_name,
                    candidate_multiplier=cfg.vector.candidate_multiplier,
                )
        else:
            rows = fts(conn, text, limit=limit)
    finally:
        conn.close()
    _print_frames(rows)


@app.command()
def visits(
    subject: str | None = typer.Option(
        None, "--subject", help="Label or signature, e.g. 'blue f150'."
    ),
    count: bool = typer.Option(False, "--count", help="Print only the number of visits."),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """List logged visits (presence records, not alerts)."""
    cfg = _cfg(config)
    conn = _open_db(cfg, db)
    try:
        if count:
            if subject is None:
                console.print("[red]--count needs --subject[/red]")
                raise typer.Exit(2)
            console.print(visit_count(conn, subject))
            return
        rows = list_visits(conn, subject)
    finally:
        conn.close()

    table = _table("start", "end", "subject", "first zone", "last zone", "frames")
    for visit in rows:
        table.add_row(
            visit.start_ts.strftime("%H:%M:%S"),
            visit.end_ts.strftime("%H:%M:%S"),
            " ".join(part for part in (visit.color, visit.make) if part).title()
            or visit.label.title(),
            human_zone(visit.zone_first),
            human_zone(visit.zone_last),
            str(visit.frame_count),
        )
    console.print(table)
    console.print(f"[dim]{len(rows)} visit(s)[/dim]")


@app.command()
def demo(
    scenario: str = typer.Option("pipeline", "--scenario", help="Demo scenario to run."),
    fast: bool = typer.Option(False, "--fast", help="Do not pause between steps."),
    pause: float | None = typer.Option(
        None, "--pause", help="Seconds between steps (default: config demo.pause_seconds)."
    ),
    reset: bool = typer.Option(False, "--reset", help="Delete the database and start over."),
    template: bool = typer.Option(
        False, "--template", help="Video scenario: use template captions (no model)."
    ),
    config: Path | None = ConfigOption,
) -> None:
    """Run a scripted, deterministic demo."""
    cfg = _cfg(config)
    if reset:
        demo_module.reset_outputs(cfg, console)
        return
    if scenario == "pipeline":
        seconds = 0.0 if fast else (pause if pause is not None else cfg.demo.pause_seconds)
        demo_module.run_pipeline(cfg, console, pause_seconds=seconds)
    elif scenario == "search-agent":
        demo_module.run_search_agent_demo(cfg, console, fast=fast)
    elif scenario == "video":
        demo_module.run_video_demo(
            cfg, console, fast=fast, pause_seconds=pause, template=template
        )
    elif scenario == "benchmark":
        demo_module.run_benchmark_demo(cfg, console, fast=fast)
    else:
        console.print(
            f"[red]unknown scenario {scenario!r}[/red] "
            "(available: pipeline, search-agent, video, benchmark)"
        )
        raise typer.Exit(2)


def _not_yet(feature: str) -> None:
    console.print(f"[yellow]{feature}[/yellow]: not implemented yet.")
    raise typer.Exit(2)


@app.command()
def agent(
    question: str = typer.Argument(..., help="Question for the analyst agent."),
    show_tools: bool = typer.Option(
        False, "--show-tools", help="Print the six tool names and descriptions."
    ),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """Ask the analyst agent a question, answered only from tool results."""
    cfg = _cfg(config)
    if not cfg.llm.model.strip() or not cfg.llm.api_key:
        console.print(
            "[yellow]LLM not configured: set LLM_MODEL and LLM_API_KEY "
            "(or OPENROUTER_API_KEY). The model must support tool calling.[/yellow]"
        )
        raise typer.Exit(2)

    conn = _open_db(cfg, db)
    try:
        embedder = build_embedder(cfg)
        backend = detect_vector_backend(conn, cfg.vector.backend)
        indexed = index_pending(conn, cfg, embedder, backend)
        console.print(
            f"[dim]{describe(cfg, embedder, backend)} | vectors indexed: {indexed}[/dim]"
        )
        try:
            tools = build_tools(conn, cfg, embedder, backend)
        except RuntimeError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            raise typer.Exit(2) from None

        if show_tools:
            console.print("[bold]Tools:[/bold]")
            for tool in tools:
                console.print(f"  - {tool.name}: {tool.description}")
            console.print()

        try:
            answer = ask(question, cfg, tools)
        except LLMNotConfigured as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            raise typer.Exit(2) from None
        console.print(f"[bold]Agent:[/bold] {answer}")
    finally:
        conn.close()


@app.command()
def summary(
    level: str = typer.Option(
        "all", "--level", help="interval, rolling, final or all (default: all)."
    ),
    write: bool = typer.Option(
        False, "--write", help="Persist the summaries in the summaries table."
    ),
    db: Path | None = DbOption,
    config: Path | None = ConfigOption,
) -> None:
    """Print interval, rolling and final patrol summaries."""
    allowed = {"interval", "rolling", "final", "all"}
    if level not in allowed:
        console.print(f"[red]unknown level {level!r}[/red] (choose from {sorted(allowed)})")
        raise typer.Exit(2)

    cfg = _cfg(config)
    conn = _open_db(cfg, db)
    try:
        rows = build_summaries(conn, cfg)
        if level != "all":
            rows = [row for row in rows if row.level == level]
        written = write_summaries(conn, rows) if write else 0
        one_sentence = video_summary(conn, cfg)
    finally:
        conn.close()

    table = _table("start", "end", "level", "summary")
    for row in rows:
        table.add_row(
            row.start_ts.strftime("%H:%M"),
            row.end_ts.strftime("%H:%M"),
            row.level,
            row.text,
        )
    console.print(table)
    breakdown = format_level_counts(rows)
    suffix = f": {breakdown}" if breakdown else ""
    console.print(f"[dim]{len(rows)} summary row(s){suffix}[/dim]")
    if write:
        console.print(f"[dim]wrote {written} summary row(s){suffix}[/dim]")
    console.print(f"[bold]One sentence:[/bold] {one_sentence}")


@app.command("process-video")
def process_video(
    video: Annotated[
        Path | None,
        typer.Option("--video", help="Clip to process (default: vision.video)."),
    ] = None,
    no_annotate: bool = typer.Option(
        False, "--no-annotate", help="Do not write the annotated video."
    ),
    no_ingest: bool = typer.Option(
        False, "--no-ingest", help="Do not write the frames to the video database."
    ),
    template: bool = typer.Option(
        False, "--template", help="Use the deterministic template captions (no model)."
    ),
    config: Path | None = ConfigOption,
) -> None:
    """Process a real video clip into the video database."""
    if importlib.util.find_spec("cv2") is None:
        console.print(
            "[red]the vision extras are not installed[/red]: "
            "pip install -r requirements-vision.txt"
        )
        raise typer.Exit(2)

    cfg = _cfg(config)
    source = video if video is not None else cfg.vision.video
    if not source.is_file():
        console.print(f"[red]video not found:[/red] {source}")
        raise typer.Exit(2)

    console.print(f"[bold]clip:[/bold] {source}")
    console.print(f"[bold]database:[/bold] {cfg.paths.video_db}")
    console.print(
        f"[dim]torch threads: {cfg.vision.captioner.torch_threads or 'torch default'}"
        f" | caption backend: {cfg.vision.captioner.backend}[/dim]"
    )

    try:
        from .vision.pipeline import process_video as run_video
    except ImportError as exc:
        console.print(f"[red]the vision extras are not installed:[/red] {exc}")
        raise typer.Exit(2) from exc

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    )

    with progress:
        progress_task = progress.add_task("processing", total=None)

        def on_frame(index: int, _detections, _caption) -> None:
            progress.update(progress_task, advance=1, description=f"frame {index}")

        try:
            run = run_video(
                cfg,
                source,
                ingest=not no_ingest,
                annotate=not no_annotate,
                template=template,
                on_frame=on_frame,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            console.print(f"[red]pipeline failed:[/red] {exc}")
            raise typer.Exit(2) from exc

    stats = run.pipeline.stats
    plan = run.pipeline.caption_plan
    if plan is not None:
        console.print(
            f"[dim]caption plan: {plan.planned} call(s), "
            f"~{plan.estimated_s:.0f}s estimated, "
            f"over budget: {plan.over_budget}[/dim]"
        )

    table = _table("gating", "value")
    table.add_row("frames read", str(stats.frames_read))
    table.add_row("frames tracked", str(stats.frames_tracked))
    table.add_row("motion frames", str(stats.frames_motion))
    table.add_row("skipped by difference gate", str(stats.frames_no_motion))
    table.add_row("sent to the VLM", str(stats.frames_vlm))
    table.add_row("template captions", str(stats.frames_template))
    table.add_row("caption cache hits", str(stats.frames_cached))
    table.add_row("frames saved", str(stats.frames_saved))
    table.add_row("detections", str(stats.detections))
    table.add_row("torch threads", str(stats.torch_threads))
    table.add_row("elapsed", f"{stats.elapsed_s:.1f}s")
    console.print(table)

    caption_stats = run.pipeline.caption_stats
    if caption_stats is not None and caption_stats.latencies:
        console.print(
            f"[dim]caption latency in this pipeline: "
            f"mean {caption_stats.mean_latency():.1f}s, "
            f"p95 {caption_stats.p95_latency():.1f}s "
            f"(compare with docs/MODEL_COMPARISON.md)[/dim]"
        )

    if run.pipeline.annotated_video is not None:
        console.print(
            f"[bold]annotated video:[/bold] {run.pipeline.annotated_video} "
            f"({stats.annotated_frames} frame(s))"
        )
    elif not no_annotate:
        console.print("[yellow]no annotated video was written[/yellow]")

    if run.ingest_report is not None:
        report = run.ingest_report
        ingest_table = _table("counter", "value")
        ingest_table.add_row("frames inserted", str(report.frames_inserted))
        ingest_table.add_row("detections inserted", str(report.detections_inserted))
        ingest_table.add_row("visits recorded", str(report.visits_recorded))
        ingest_table.add_row("alerts", str(len(report.alerts)))
        ingest_table.add_row("vectors indexed", str(run.vectors_indexed))
        console.print(ingest_table)
        if run.embedder_description:
            console.print(f"[dim]{run.embedder_description}[/dim]")
        if run.vector_error:
            console.print(f"[dim]vector indexing skipped: {run.vector_error}[/dim]")
        demo_module.warn_if_rules_unimplemented(report, console)


@app.command()
def benchmark(
    config: Path | None = ConfigOption,
) -> None:
    """Run the scalability benchmark: synthetic frames with 384-d vectors.

    Measures insert, index and query latency (p50/p95) for time, object,
    FTS, KNN and hybrid queries at the configured frame counts.
    """
    cfg = _cfg(config)

    console.print("[bold]Running benchmark...[/bold]")
    console.print(f"[dim]frame counts: {cfg.benchmark.frame_counts}[/dim]")
    console.print(f"[dim]batch size: {cfg.benchmark.batch_size}[/dim]")
    console.print(f"[dim]repeats per query: {cfg.benchmark.repeats}[/dim]")
    console.print()

    try:
        results = run_benchmark(cfg)
    except Exception as exc:
        console.print(f"[red]benchmark failed:[/red] {exc}")
        raise typer.Exit(2) from exc

    # Print results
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

    # Also print markdown for docs
    console.print("[dim]Markdown for docs/BENCHMARK.md:[/dim]")
    console.print(format_results(results))


if __name__ == "__main__":  # pragma: no cover - exercised through the console script
    app()
