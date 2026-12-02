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
    "reset_outputs",
    "warn_if_rules_unimplemented",
    "run_search_agent_demo",
    "SEVERITIES",
]

SEVERITIES = ("CRITICAL", "WARNING", "INFO")


def _banner(console: Console, step: int, total: int, title: str) -> None:
    console.rule(f"[bold]STEP {step}/{total} - {title}[/bold]", characters="=")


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


def _demo_conn(cfg: AppConfig):
    conn = connect(cfg.paths.db)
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
