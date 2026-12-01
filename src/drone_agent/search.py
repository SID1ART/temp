"""Query layer: time, object, zone, full-text and visits.

Every query is parameterised. The only string interpolation into SQL is a JSON
path for attribute filters, and the attribute key is validated against a strict
pattern first, so a caller cannot smuggle SQL through an attribute name.

Vector and hybrid search arrive in Phase 2 with the embedding pipeline; they
raise :class:`NotImplementedError` with that message rather than returning
something misleading.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime

from .db import fetch_window
from .models import FrameResult, VisitRecord, normalise_text

__all__ = [
    "by_time",
    "by_object",
    "by_object_text",
    "by_zone",
    "fts",
    "visit_count",
    "list_visits",
    "vector",
    "hybrid",
]

_ATTR_KEY = re.compile(r"^[a-z0-9_]+$")
_TOKEN = re.compile(r"[a-z0-9]+")


def _clamp(limit: int) -> int:
    return max(1, min(int(limit), 500))


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _to_result(row: sqlite3.Row) -> FrameResult:
    return FrameResult(
        frame_id=row["frame_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        zone=row["zone"],
        caption=row["caption"],
        image_path=row["image_path"],
        source=row["source"],
    )


def by_time(
    conn: sqlite3.Connection,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 20,
) -> list[FrameResult]:
    """Frames inside a time range, oldest first."""
    return [_to_result(row) for row in fetch_window(conn, start, end, _clamp(limit))]


def by_object(
    conn: sqlite3.Connection,
    label: str,
    zone: str | None = None,
    attributes: dict[str, str] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 20,
) -> list[FrameResult]:
    """Frames containing an object with this label, optionally filtered."""
    clauses = ["o.label = ?"]
    params: list[object] = [normalise_text(label)]

    if zone is not None:
        clauses.append("o.zone = ?")
        params.append(normalise_text(zone))

    for key, value in (attributes or {}).items():
        if not _ATTR_KEY.match(key):
            raise ValueError(f"invalid attribute name {key!r}")
        clauses.append(f"json_extract(o.attributes_json, '$.{key}') = ?")
        params.append(normalise_text(value))

    if start is not None:
        clauses.append("t.timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("t.timestamp <= ?")
        params.append(_iso(end))

    params.append(_clamp(limit))
    sql = (
        "SELECT DISTINCT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM objects o "
        "JOIN frames f ON f.frame_id = o.frame_id "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY t.timestamp ASC, f.frame_id ASC LIMIT ?"
    )
    return [_to_result(row) for row in conn.execute(sql, params).fetchall()]


def by_object_text(
    conn: sqlite3.Connection,
    text: str,
    zone: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 20,
) -> list[FrameResult]:
    """Free-text object lookup over label and attributes, e.g. ``"blue f150"``.

    Every alphanumeric token must appear in the object's label or in its
    normalised attributes, so ``"blue f150"`` finds the blue Ford F150 without
    the caller knowing that ``label`` is ``truck``. This is the convenience
    query behind ``drone query --object``; :func:`by_object` remains the exact
    filter for callers that already know the label.
    """
    tokens = _TOKEN.findall(normalise_text(text))
    if not tokens:
        raise ValueError("object text must contain at least one alphanumeric token")

    clauses = ["(o.label LIKE ? OR o.attributes_json LIKE ?)" for _ in tokens]
    params: list[object] = []
    for token in tokens:
        pattern = f"%{token}%"
        params.extend([pattern, pattern])

    if zone is not None:
        clauses.append("o.zone = ?")
        params.append(normalise_text(zone))
    if start is not None:
        clauses.append("t.timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("t.timestamp <= ?")
        params.append(_iso(end))

    params.append(_clamp(limit))
    sql = (
        "SELECT DISTINCT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM objects o "
        "JOIN frames f ON f.frame_id = o.frame_id "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY t.timestamp ASC, f.frame_id ASC LIMIT ?"
    )
    return [_to_result(row) for row in conn.execute(sql, params).fetchall()]


def by_zone(
    conn: sqlite3.Connection,
    zone: str,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 20,
) -> list[FrameResult]:
    """Frames taken while the drone was in this zone."""
    clauses = ["t.zone = ?"]
    params: list[object] = [normalise_text(zone)]
    if start is not None:
        clauses.append("t.timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("t.timestamp <= ?")
        params.append(_iso(end))
    params.append(_clamp(limit))
    sql = (
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM frames f JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY t.timestamp ASC, f.frame_id ASC LIMIT ?"
    )
    return [_to_result(row) for row in conn.execute(sql, params).fetchall()]


def fts(conn: sqlite3.Connection, query: str, limit: int = 20) -> list[FrameResult]:
    """Full-text search over captions, with user punctuation neutralised."""
    tokens = _TOKEN.findall(query.lower())
    if not tokens:
        return []
    match = " AND ".join(f'"{token}"' for token in tokens)
    sql = (
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        "WHERE frames_fts MATCH ? "
        "ORDER BY t.timestamp ASC, f.frame_id ASC LIMIT ?"
    )
    return [_to_result(row) for row in conn.execute(sql, (match, _clamp(limit))).fetchall()]


def _subject_clauses(subject: str) -> tuple[list[str], list[object]]:
    text = normalise_text(subject)
    if "|" in text:
        return ["signature = ?"], [text]
    tokens = _TOKEN.findall(text)
    if not tokens:
        raise ValueError("subject must contain at least one alphanumeric token")
    clauses = ["signature LIKE ?" for _ in tokens]
    return clauses, [f"%{token}%" for token in tokens]


def visit_count(
    conn: sqlite3.Connection,
    subject: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> int:
    """How many visits match a label or signature, e.g. ``"blue f150"``."""
    clauses, params = _subject_clauses(subject)
    if start is not None:
        clauses.append("end_ts >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("start_ts <= ?")
        params.append(_iso(end))
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM visits WHERE {' AND '.join(clauses)}", params
    ).fetchone()
    return int(row["n"])


def list_visits(
    conn: sqlite3.Connection,
    subject: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 50,
) -> list[VisitRecord]:
    """Visits in chronological order, optionally filtered by subject and time."""
    clauses: list[str] = []
    params: list[object] = []
    if subject:
        subject_clauses, subject_params = _subject_clauses(subject)
        clauses.extend(subject_clauses)
        params.extend(subject_params)
    if start is not None:
        clauses.append("end_ts >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("start_ts <= ?")
        params.append(_iso(end))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(_clamp(limit))
    rows = conn.execute(
        "SELECT signature, label, color, make, zone_first, zone_last, start_ts, end_ts, "
        f"frame_count, detection_count FROM visits {where} "
        "ORDER BY start_ts ASC LIMIT ?",
        params,
    ).fetchall()
    return [
        VisitRecord(
            signature=row["signature"],
            label=row["label"],
            color=row["color"] or "",
            make=row["make"] or "",
            zone_first=row["zone_first"],
            zone_last=row["zone_last"],
            start_ts=datetime.fromisoformat(row["start_ts"]),
            end_ts=datetime.fromisoformat(row["end_ts"]),
            frame_count=row["frame_count"],
            detection_count=row["detection_count"],
        )
        for row in rows
    ]


def vector(conn: sqlite3.Connection, query: str, k: int = 5) -> list[FrameResult]:
    raise NotImplementedError("vector search arrives in Phase 2 with the embeddings pipeline")


def hybrid(conn: sqlite3.Connection, query: str, k: int = 5) -> list[FrameResult]:
    raise NotImplementedError("hybrid search arrives in Phase 2 (FTS + vector rank fusion)")
