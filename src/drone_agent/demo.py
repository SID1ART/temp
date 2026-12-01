"""The scripted demo.

The pipeline scenario is the recording path: simulate -> ingest -> alerts ->
explain -> summary. It is deterministic (seeded simulator, fixed config, no
wall clock) so re-recording produces the same lines.

While the author-owned rule stubs in ``rules.py`` still raise, the demo keeps
working with the drone-health rules only and shows a loud panel saying so. The
panel disappears by itself once the rules land; nothing here needs editing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import AppConfig
from .db import connect, count_rows, fetch_alerts, init_db
from .eventlog import format_alert
from .ingest import RULES_NOT_IMPLEMENTED, ingest_frames
from .simulator import generate_patrol

__all__ = [
    "run_pipeline",
    "reset_outputs",
    "warn_if_rules_unimplemented",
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
    """Remove generated state so the next run starts clean."""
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
    console.print(f"reset: removed {len(removed)} file(s)")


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
        counts = {
            "frames": count_rows(conn, "frames"),
            "objects": count_rows(conn, "objects"),
            "visits": count_rows(conn, "visits"),
            "alerts": count_rows(conn, "alerts"),
            "rules_status": report.rules_status,
        }
    finally:
        conn.close()

    return counts
