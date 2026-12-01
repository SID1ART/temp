"""Deterministic interval, rolling and one-sentence patrol summaries.

Every window boundary is derived from ``meta.patrol_start`` (or the configured
simulator start when the database has no patrol yet) and every step is an exact
multiple of the configured interval, so re-running the same patrol produces
byte-identical rows.

The copy is template-first on purpose: it works offline, it is testable to the
character, and it is the fallback whenever an LLM is unavailable or fails. When
an LLM is configured, it is asked to rephrase the deterministic facts and to
add nothing.

How many rows there are
-----------------------
One row is written per interval boundary in ``[start, last]`` for each of the
``interval`` and ``rolling`` levels, plus one ``final`` row. With

    N = floor((last - start) / interval) + 1

boundaries that is ``2 * N + 1`` rows. The seeded 25-minute patrol runs from
23:50:00 to 00:15:00, so ``N = 26`` and ``summary --write`` writes **53**
rows: 26 interval, 26 rolling and 1 final.

The final boundary is deliberately kept even though its window is partial: the
bucket ``[00:15, 00:16)`` holds the last frame of the patrol, and dropping it
would leave that frame in no interval summary at all.

``end_ts`` carries one meaning per kind of row, and the two are not the same:

* ``interval`` and ``rolling`` rows use the **exclusive** upper bound of their
  window on the boundary grid, so the last rolling window ends at 00:16:00,
  one interval after the last frame;
* the ``final`` row uses the **last observed timestamp** (00:15:00), which is
  the end of the patrol itself.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta

from .config import AppConfig
from .db import get_meta, insert_summaries
from .models import SummaryRecord

logger = logging.getLogger(__name__)

__all__ = [
    "build_summaries",
    "write_summaries",
    "video_summary",
    "patrol_bounds",
    "count_by_level",
    "format_level_counts",
    "LEVEL_ORDER",
]

_SEVERITY_RANK = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}

#: Summary levels in the order they are reported.
LEVEL_ORDER = ("interval", "rolling", "final")


def patrol_bounds(conn, cfg: AppConfig) -> tuple[datetime, datetime | None]:
    """Return the patrol start and the last observed frame time (None if empty)."""
    stored = get_meta(conn, "patrol_start")
    start = datetime.fromisoformat(stored) if stored else cfg.simulator.start
    row = conn.execute("SELECT MAX(timestamp) AS last FROM telemetry").fetchone()
    last = None if row is None or row["last"] is None else datetime.fromisoformat(row["last"])
    return start, last


def _facts(conn, start: datetime, end: datetime) -> tuple[int, str, str]:
    frame_row = conn.execute(
        "SELECT COUNT(*) AS n FROM telemetry WHERE timestamp >= ? AND timestamp < ?",
        (start.isoformat(), end.isoformat()),
    ).fetchone()

    object_rows = conn.execute(
        "SELECT o.label AS label, COUNT(DISTINCT o.track_id) AS n "
        "FROM objects o JOIN telemetry t ON t.frame_id = o.frame_id "
        "WHERE t.timestamp >= ? AND t.timestamp < ? "
        "GROUP BY o.label ORDER BY o.label ASC",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    objects = ", ".join(f"{row['n']} {row['label']}" for row in object_rows) or "no objects"

    alert_rows = conn.execute(
        "SELECT rule_id, severity, COUNT(*) AS n FROM alerts "
        "WHERE timestamp >= ? AND timestamp < ? "
        "GROUP BY rule_id, severity ORDER BY rule_id ASC, severity ASC",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    total_alerts = sum(row["n"] for row in alert_rows)
    if not alert_rows:
        alerts = "0 alerts"
    else:
        detail = ", ".join(
            f"{row['rule_id']} {row['severity']}"
            + (f" x{row['n']}" if row["n"] > 1 else "")
            for row in alert_rows
        )
        alerts = f"{total_alerts} alert{'s' if total_alerts != 1 else ''} ({detail})"

    return int(frame_row["n"]), objects, alerts


def _window_text(start: datetime, end: datetime, conn) -> str:
    frames, objects, alerts = _facts(conn, start, end)
    noun = "frame" if frames == 1 else "frames"
    return f"{start:%H:%M}-{end:%H:%M}: {frames} {noun}, {objects}, {alerts}."


def _one_sentence(conn, start: datetime, last: datetime) -> str:
    frames = int(
        conn.execute("SELECT COUNT(*) AS n FROM telemetry").fetchone()["n"]
    )
    at = last if last is not None else start
    minutes = max(1, round((at - start).total_seconds() / 60))
    alerts = conn.execute("SELECT COUNT(*) AS n FROM alerts").fetchone()["n"]
    if not alerts:
        return f"The {minutes}-minute patrol logged {frames} frames with no alerts."

    rows = conn.execute(
        "SELECT timestamp, rule_id, severity FROM alerts"
    ).fetchall()
    top = min(
        rows,
        key=lambda row: (
            _SEVERITY_RANK.get(row["severity"], 99),
            row["timestamp"],
        ),
    )
    when = datetime.fromisoformat(top["timestamp"])
    alert_word = "alert" if alerts == 1 else "alerts"
    return (
        f"The {minutes}-minute patrol logged {frames} frames and {alerts} "
        f"{alert_word}, the most severe being {top['rule_id']} {top['severity']} "
        f"at {when:%H:%M}."
    )


def build_summaries(conn, cfg: AppConfig) -> list[SummaryRecord]:
    """Build interval, rolling and final summaries for the stored patrol."""
    start, last = patrol_bounds(conn, cfg)
    if last is None:
        return []

    interval = timedelta(seconds=cfg.summaries.interval_seconds)
    rolling = timedelta(seconds=cfg.summaries.rolling_seconds)

    rows: list[SummaryRecord] = []
    cursor = start
    while cursor <= last:
        end = cursor + interval
        rows.append(
            SummaryRecord(
                start_ts=cursor,
                end_ts=end,
                level="interval",
                text=_window_text(cursor, end, conn),
            )
        )
        cursor = end

    cursor = start + interval
    while cursor - interval <= last:
        rolling_start = max(cursor - rolling, start)
        rows.append(
            SummaryRecord(
                start_ts=rolling_start,
                end_ts=cursor,
                level="rolling",
                text=_window_text(rolling_start, cursor, conn),
            )
        )
        cursor += interval

    rows.append(
        SummaryRecord(
            start_ts=start,
            end_ts=last,
            level="final",
            text=_one_sentence(conn, start, last),
        )
    )
    return rows


def write_summaries(conn, rows: list[SummaryRecord]) -> int:
    """Persist summaries, replacing any previous text for the same window."""
    return insert_summaries(conn, rows)


def count_by_level(rows: Sequence[SummaryRecord]) -> dict[str, int]:
    """How many summary rows each level produced, in a stable order.

    The counts explain the total: for a patrol with ``N`` interval boundaries
    the result is ``N`` interval rows, ``N`` rolling rows and one final row.
    """
    counts = {level: 0 for level in LEVEL_ORDER}
    for row in rows:
        counts[row.level] = counts.get(row.level, 0) + 1
    return counts


def format_level_counts(rows: Sequence[SummaryRecord]) -> str:
    """Per-level breakdown, e.g. ``26 interval, 26 rolling, 1 final``.

    Levels with no rows are omitted, so a filtered view shows only the levels
    it actually contains.
    """
    counts = count_by_level(rows)
    return ", ".join(f"{count} {level}" for level, count in counts.items() if count)


def video_summary(
    conn,
    cfg: AppConfig,
    llm: Callable[[str], str] | None = None,
) -> str:
    """One sentence describing the patrol; optionally polished by an LLM.

    The LLM receives the deterministic sentence as the only facts and is told to
    add none. Any failure falls back to the deterministic sentence, so this
    never breaks the command or the demo.
    """
    start, last = patrol_bounds(conn, cfg)
    if last is None:
        return "The patrol has no frames yet."
    base = _one_sentence(conn, start, last)
    if llm is None or not cfg.llm.configured:
        return base

    prompt = (
        "Rewrite the patrol summary below as one sentence for a security analyst. "
        "Use only these facts and add nothing that is not stated.\n"
        f"FACTS: {base}\n"
    )
    try:
        text = llm(prompt).strip()
    except Exception as exc:  # noqa: BLE001 - any provider failure must fall back
        logger.warning("LLM summary failed (%s); using the deterministic summary", exc)
        return base
    return text or base
