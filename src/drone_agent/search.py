"""Query layer: time, object, zone, full-text, vector/hybrid and visits.

Every query is parameterised. The only string interpolation into SQL is a JSON
path for attribute filters, and the attribute key is validated against a strict
pattern first, so a caller cannot smuggle SQL through an attribute name.

Vector search accepts an embedding from the caller: this module never downloads
a model. Two backends are supported. ``sqlite_vec`` uses the ``vec0`` mirror;
``numpy`` rank-sorts the stored float32 BLOBs and is the portable fallback.
"""

from __future__ import annotations

import json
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
_RRF_K = 60  # standard reciprocal-rank-fusion constant, not a tunable threshold


def _clamp(limit: int) -> int:
    return max(1, min(int(limit), 500))


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _to_result(row: sqlite3.Row, score: float | None = None) -> FrameResult:
    return FrameResult(
        frame_id=row["frame_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        zone=row["zone"],
        caption=row["caption"],
        image_path=row["image_path"],
        source=row["source"],
        score=score,
    )


def _filters(
    *,
    start: datetime | None,
    end: datetime | None,
    zone: str | None,
    label: str | None,
) -> tuple[list[str], list[object]]:
    """Shared WHERE fragments; callers must alias frames as ``f`` and telemetry as ``t``."""
    clauses: list[str] = []
    params: list[object] = []
    if start is not None:
        clauses.append("t.timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("t.timestamp <= ?")
        params.append(_iso(end))
    if zone is not None:
        clauses.append("t.zone = ?")
        params.append(normalise_text(zone))
    if label is not None:
        clauses.append(
            "EXISTS (SELECT 1 FROM objects o "
            "WHERE o.frame_id = f.frame_id AND o.label = ?)"
        )
        params.append(normalise_text(label))
    return clauses, params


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


def _vector_index_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'frame_vectors_vec'"
    ).fetchone()
    return row is not None


def _vector_sqlite_vec(
    conn: sqlite3.Connection,
    embedding: list[float],
    k: int,
    candidates: int,
    clauses: list[str],
    params: list[object],
) -> list[FrameResult]:
    if not _vector_index_exists(conn):
        raise RuntimeError(
            "the sqlite-vec index is missing; ingest frames first so vectors are indexed"
        )
    where = f" AND {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "WITH knn AS ("
        "  SELECT frame_id, distance FROM frame_vectors_vec "
        "  WHERE embedding MATCH ? AND k = ?"
        ") "
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source, knn.distance "
        "FROM knn "
        "JOIN frames f ON f.frame_id = knn.frame_id "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE 1 = 1{where} "
        "ORDER BY knn.distance ASC, f.frame_id ASC LIMIT ?"
    )
    rows = conn.execute(
        sql, [json.dumps(embedding), candidates, *params, k]
    ).fetchall()
    return [_to_result(row, 1.0 - float(row["distance"])) for row in rows]


def _vector_numpy(
    conn: sqlite3.Connection,
    embedding: list[float],
    k: int,
    clauses: list[str],
    params: list[object],
    model: str | None,
) -> list[FrameResult]:
    import numpy as np

    model_clause = "v.model = ?" if model is not None else "1 = 1"
    sql_params: list[object] = ([model] if model is not None else []) + params
    where = f" AND {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        "SELECT v.frame_id, v.vector, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM frame_vectors v "
        "JOIN frames f ON f.frame_id = v.frame_id "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE {model_clause}{where}",
        sql_params,
    ).fetchall()
    if not rows:
        return []

    query = np.asarray(embedding, dtype=np.float32)
    dim = int(query.shape[0])
    matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
    if matrix.shape[1] != dim:
        raise ValueError(
            f"stored vectors have dimension {matrix.shape[1]} but the query has {dim}"
        )

    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    query_norm = float(np.linalg.norm(query)) or 1.0
    scores = (matrix / norms[:, None]) @ (query / query_norm)
    best = np.argsort(-scores)[:k]
    return [
        _to_result(rows[index], float(scores[index]))
        for index in best
        if float(scores[index]) > 0.0
    ]


def vector(
    conn: sqlite3.Connection,
    embedding: list[float],
    *,
    k: int = 5,
    start: datetime | None = None,
    end: datetime | None = None,
    zone: str | None = None,
    label: str | None = None,
    backend: str = "numpy",
    model: str | None = None,
    candidate_multiplier: int = 5,
) -> list[FrameResult]:
    """Nearest frames to ``embedding``, optionally filtered, best first.

    ``backend`` must be ``"sqlite_vec"`` or ``"numpy"``; the caller gets it from
    :func:`drone_agent.db.detect_vector_backend`. Filters are applied to the
    candidate set, so the KNN pool is widened by ``candidate_multiplier`` to
    still return ``k`` rows when some candidates are filtered out.
    """
    if not embedding:
        raise ValueError("embedding must not be empty")
    if backend not in {"sqlite_vec", "numpy"}:
        raise ValueError(f"unknown vector backend {backend!r}")
    limit = _clamp(k)
    candidates = min(500, limit * max(1, int(candidate_multiplier)))
    clauses, params = _filters(start=start, end=end, zone=zone, label=label)
    if backend == "sqlite_vec":
        return _vector_sqlite_vec(conn, embedding, limit, candidates, clauses, params)
    return _vector_numpy(conn, embedding, limit, clauses, params, model)


def _fts_ranked(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    clauses: list[str],
    params: list[object],
) -> list[FrameResult]:
    tokens = _TOKEN.findall(query.lower())
    if not tokens:
        return []
    match = " AND ".join(f'"{token}"' for token in tokens)
    where = f" AND {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        "FROM frames_fts "
        "JOIN frames f ON f.frame_id = frames_fts.rowid "
        "JOIN telemetry t ON t.frame_id = f.frame_id "
        f"WHERE frames_fts MATCH ?{where} "
        "ORDER BY bm25(frames_fts), f.frame_id ASC LIMIT ?"
    )
    rows = conn.execute(sql, [match, *params, limit]).fetchall()
    return [_to_result(row) for row in rows]


def hybrid(
    conn: sqlite3.Connection,
    query_text: str,
    embedding: list[float],
    *,
    k: int = 5,
    start: datetime | None = None,
    end: datetime | None = None,
    zone: str | None = None,
    label: str | None = None,
    backend: str = "numpy",
    model: str | None = None,
    candidate_multiplier: int = 5,
    rrf_k: int = _RRF_K,
) -> list[FrameResult]:
    """Fuse FTS and vector rankings with reciprocal rank fusion.

    A frame found by both retrievers accumulates both ``1 / (rrf_k + rank)``
    terms, so agreement between lexical and semantic evidence wins. The fused
    ``score`` is stored on each :class:`FrameResult`.
    """
    limit = _clamp(k)
    pool = min(500, limit * max(1, int(candidate_multiplier)))
    clauses, params = _filters(start=start, end=end, zone=zone, label=label)

    lexical = _fts_ranked(conn, query_text, pool, clauses, params)
    semantic = vector(
        conn,
        embedding,
        k=pool,
        start=start,
        end=end,
        zone=zone,
        label=label,
        backend=backend,
        model=model,
        candidate_multiplier=candidate_multiplier,
    )

    fused: dict[int, tuple[FrameResult, float]] = {}
    for results in (lexical, semantic):
        for rank, result in enumerate(results, start=1):
            weight = 1.0 / (rrf_k + rank)
            current = fused.get(result.frame_id)
            if current is None:
                fused[result.frame_id] = (result, weight)
            else:
                fused[result.frame_id] = (current[0], current[1] + weight)

    ordered = sorted(
        fused.values(),
        key=lambda pair: (-pair[1], pair[0].timestamp, pair[0].frame_id),
    )
    return [result.model_copy(update={"score": score}) for result, score in ordered[:limit]]
