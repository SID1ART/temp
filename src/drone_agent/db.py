"""SQLite schema, connections and typed access helpers.

Design notes:

* timestamps are stored as ISO-8601 UTC text, which sorts lexicographically and
  round-trips through ``datetime.fromisoformat``;
* ``alerts`` deliberately has **no** ``UNIQUE(episode_id, rule_id)``: the brief
  asks both for "one alert per episode" and for an alert that fires again after
  the cooldown, and that contradiction is resolved in the rule engine with
  ``evidence.repeat_index`` (see brief §8);
* ``frames_fts`` is an FTS5 external-content table kept in sync by triggers, so
  callers never have to remember to update the index;
* schema version 2 adds ``frame_vectors`` as the source of truth (float32 BLOBs)
  and, when the sqlite-vec extension loads, an optional ``frame_vectors_vec``
  mirror for KNN. The BLOB table is always present so the numpy fallback works
  on the same database.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import struct
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path

from .models import Alert, FrameRecord, FrameVector, SummaryRecord, VisitRecord

logger = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "connect",
    "init_db",
    "schema_version",
    "get_meta",
    "set_meta",
    "insert_frames",
    "insert_alerts",
    "insert_visits",
    "fetch_frame",
    "fetch_window",
    "fetch_alerts",
    "insert_summaries",
    "fetch_summaries",
    "count_rows",
    "detect_vector_backend",
    "sqlite_vec_version",
    "ensure_vector_index",
    "upsert_vectors",
    "clear_vectors",
    "clear_summaries",
    "clear_derived_tables",
    "count_vectors",
    "pack_vector",
    "unpack_vector",
]

SCHEMA_VERSION = 2

_DDL_V1 = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry (
    frame_id   INTEGER PRIMARY KEY,
    timestamp  TEXT NOT NULL,
    zone       TEXT NOT NULL,
    lat        REAL NOT NULL,
    lon        REAL NOT NULL,
    altitude_m REAL NOT NULL,
    battery_pct REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id   INTEGER PRIMARY KEY REFERENCES telemetry(frame_id) ON DELETE CASCADE,
    image_path TEXT,
    caption    TEXT NOT NULL,
    source     TEXT NOT NULL CHECK (source IN ('sim', 'video')),
    vlm_model  TEXT
);

CREATE TABLE IF NOT EXISTS objects (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id        INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
    track_id        TEXT NOT NULL,
    label           TEXT NOT NULL,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    confidence      REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    zone            TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT NOT NULL,
    rule_id       TEXT NOT NULL,
    severity      TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    zone          TEXT,
    track_id      TEXT,
    message       TEXT NOT NULL,
    frame_id      INTEGER REFERENCES frames(frame_id),
    episode_id    TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS summaries (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts TEXT NOT NULL,
    end_ts   TEXT NOT NULL,
    level    TEXT NOT NULL CHECK (level IN ('interval', 'rolling', 'final')),
    text     TEXT NOT NULL,
    UNIQUE (start_ts, end_ts, level)
);

CREATE TABLE IF NOT EXISTS visits (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    signature       TEXT NOT NULL,
    label           TEXT NOT NULL,
    color           TEXT,
    make            TEXT,
    zone_first      TEXT,
    zone_last       TEXT,
    start_ts        TEXT NOT NULL,
    end_ts          TEXT NOT NULL,
    frame_count     INTEGER NOT NULL,
    detection_count INTEGER NOT NULL,
    UNIQUE (signature, start_ts)
);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    caption,
    content='frames',
    content_rowid='frame_id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
    INSERT INTO frames_fts(rowid, caption) VALUES (new.frame_id, new.caption);
END;

CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
    INSERT INTO frames_fts(frames_fts, rowid, caption) VALUES ('delete', old.frame_id, old.caption);
END;

CREATE TRIGGER IF NOT EXISTS frames_au AFTER UPDATE ON frames BEGIN
    INSERT INTO frames_fts(frames_fts, rowid, caption) VALUES ('delete', old.frame_id, old.caption);
    INSERT INTO frames_fts(rowid, caption) VALUES (new.frame_id, new.caption);
END;

CREATE INDEX IF NOT EXISTS idx_telemetry_ts   ON telemetry(timestamp);
CREATE INDEX IF NOT EXISTS idx_objects_label  ON objects(label, zone);
CREATE INDEX IF NOT EXISTS idx_objects_frame  ON objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_alerts_ts      ON alerts(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_rule_ts ON alerts(rule_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_episode ON alerts(episode_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_visits_sig     ON visits(signature, start_ts);
"""

_DDL_V2 = """
CREATE TABLE IF NOT EXISTS frame_vectors (
    frame_id   INTEGER PRIMARY KEY REFERENCES frames(frame_id) ON DELETE CASCADE,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL CHECK (dim > 0),
    vector     BLOB NOT NULL,
    created_ts TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vectors_model ON frame_vectors(model);
"""


def _iso(value: datetime) -> str:
    return value.isoformat()


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (and create the parent folder of) a database file."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def init_db(conn: sqlite3.Connection) -> int:
    """Create or migrate the schema. Idempotent; returns the schema version.

    Forward-only: a database at an older ``user_version`` is migrated one step
    at a time; a database from a newer release is refused rather than guessed
    at.
    """
    version = schema_version(conn)
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema version {version} is newer than supported {SCHEMA_VERSION}"
        )
    if version == 0:
        with conn:
            conn.executescript(_DDL_V1)
            conn.execute("PRAGMA user_version = 1")
        version = 1
    if version == 1:
        with conn:
            conn.executescript(_DDL_V2)
            conn.execute("PRAGMA user_version = 2")
        version = 2
    return version


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def insert_frames(
    conn: sqlite3.Connection,
    frames: Sequence[FrameRecord],
    *,
    batch_size: int = 1000,
) -> tuple[int, int]:
    """Insert frames with their detections in batches. Returns (frames, objects)."""
    inserted_frames = 0
    inserted_objects = 0
    for start in range(0, len(frames), batch_size):
        chunk = frames[start : start + batch_size]
        with conn:
            conn.executemany(
                "INSERT INTO telemetry(frame_id, timestamp, zone, lat, lon, "
                "altitude_m, battery_pct) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        frame.frame_id, _iso(frame.timestamp), frame.zone,
                        frame.lat, frame.lon, frame.altitude_m, frame.battery_pct,
                    )
                    for frame in chunk
                ],
            )
            conn.executemany(
                "INSERT INTO frames(frame_id, caption, source, vlm_model, image_path) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        frame.frame_id, frame.caption, frame.source, frame.vlm_model,
                        frame.image_path,
                    )
                    for frame in chunk
                ],
            )
            object_rows = [
                (
                    frame.frame_id, det.track_id, det.label,
                    json.dumps(det.attributes, sort_keys=True),
                    det.confidence, det.zone,
                )
                for frame in chunk
                for det in frame.detections
            ]
            conn.executemany(
                "INSERT INTO objects(frame_id, track_id, label, attributes_json, confidence, zone) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                object_rows,
            )
        inserted_frames += len(chunk)
        inserted_objects += len(object_rows)
    return inserted_frames, inserted_objects


def insert_alerts(conn: sqlite3.Connection, alerts: Iterable[Alert]) -> int:
    rows = [
        (
            _iso(alert.timestamp), alert.rule_id, alert.severity, alert.zone,
            alert.track_id, alert.message, alert.frame_id, alert.episode_id,
            json.dumps(alert.evidence, sort_keys=True),
        )
        for alert in alerts
    ]
    if not rows:
        return 0
    with conn:
        conn.executemany(
            "INSERT INTO alerts(timestamp, rule_id, severity, zone, track_id, message, "
            "frame_id, episode_id, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return len(rows)


def insert_visits(conn: sqlite3.Connection, visits: Iterable[VisitRecord]) -> int:
    rows = [
        (
            visit.signature, visit.label, visit.color, visit.make,
            visit.zone_first, visit.zone_last,
            _iso(visit.start_ts), _iso(visit.end_ts),
            visit.frame_count, visit.detection_count,
        )
        for visit in visits
    ]
    if not rows:
        return 0
    with conn:
        conn.executemany(
            "INSERT INTO visits(signature, label, color, make, zone_first, zone_last, "
            "start_ts, end_ts, frame_count, detection_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(signature, start_ts) DO UPDATE SET "
            "end_ts = excluded.end_ts, zone_last = excluded.zone_last, "
            "frame_count = excluded.frame_count, detection_count = excluded.detection_count",
            rows,
        )
    return len(rows)


def fetch_frame(conn: sqlite3.Connection, frame_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source, "
        "t.altitude_m, t.battery_pct "
        "FROM frames f JOIN telemetry t ON t.frame_id = f.frame_id WHERE f.frame_id = ?",
        (frame_id,),
    ).fetchone()


def fetch_objects_for_frames(
    conn: sqlite3.Connection, frame_ids: Sequence[int]
) -> list[sqlite3.Row]:
    """Objects belonging to these frames, grouped in frame order."""
    if not frame_ids:
        return []
    placeholders = ",".join("?" for _ in frame_ids)
    return conn.execute(
        f"SELECT frame_id, track_id, label, attributes_json, confidence, zone "
        f"FROM objects WHERE frame_id IN ({placeholders}) "
        "ORDER BY frame_id, id ASC",
        list(frame_ids),
    ).fetchall()


def fetch_window(
    conn: sqlite3.Connection,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 20,
) -> list[sqlite3.Row]:
    clauses, params = [], []
    if start is not None:
        clauses.append("t.timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("t.timestamp <= ?")
        params.append(_iso(end))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    return conn.execute(
        "SELECT f.frame_id, t.timestamp, t.zone, f.caption, f.image_path, f.source "
        f"FROM frames f JOIN telemetry t ON t.frame_id = f.frame_id {where} "
        "ORDER BY t.timestamp ASC, f.frame_id ASC LIMIT ?",
        params,
    ).fetchall()


def count_rows(conn: sqlite3.Connection, table: str) -> int:
    allowed = {
        "telemetry",
        "frames",
        "objects",
        "alerts",
        "summaries",
        "visits",
        "frame_vectors",
    }
    if table not in allowed:
        raise ValueError(f"unknown table {table!r}")
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])


def fetch_alerts(
    conn: sqlite3.Connection,
    *,
    severity: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 500,
) -> list[Alert]:
    """Alerts in chronological order, with evidence decoded back to a dict."""
    clauses: list[str] = []
    params: list[object] = []
    if severity is not None:
        clauses.append("severity = ?")
        params.append(severity)
    if start is not None:
        clauses.append("timestamp >= ?")
        params.append(_iso(start))
    if end is not None:
        clauses.append("timestamp <= ?")
        params.append(_iso(end))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    rows = conn.execute(
        "SELECT alert_id, timestamp, rule_id, severity, message, episode_id, zone, "
        f"track_id, frame_id, evidence_json FROM alerts {where} "
        "ORDER BY timestamp ASC, alert_id ASC LIMIT ?",
        params,
    ).fetchall()
    return [
        Alert(
            alert_id=row["alert_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            rule_id=row["rule_id"],
            severity=row["severity"],
            message=row["message"],
            episode_id=row["episode_id"],
            zone=row["zone"],
            track_id=row["track_id"],
            frame_id=row["frame_id"],
            evidence=json.loads(row["evidence_json"]),
        )
        for row in rows
    ]


def insert_summaries(conn: sqlite3.Connection, summaries: Iterable[SummaryRecord]) -> int:
    """Upsert summaries so re-running a patrol replaces rather than duplicates."""
    rows = [
        (_iso(summary.start_ts), _iso(summary.end_ts), summary.level, summary.text)
        for summary in summaries
    ]
    if not rows:
        return 0
    with conn:
        conn.executemany(
            "INSERT INTO summaries(start_ts, end_ts, level, text) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(start_ts, end_ts, level) DO UPDATE SET text = excluded.text",
            rows,
        )
    return len(rows)


def fetch_summaries(
    conn: sqlite3.Connection,
    level: str | None = None,
    limit: int = 500,
) -> list[SummaryRecord]:
    """Stored summaries, oldest first, optionally filtered by level."""
    if level is None:
        rows = conn.execute(
            "SELECT start_ts, end_ts, level, text FROM summaries "
            "ORDER BY start_ts ASC, end_ts ASC, level ASC LIMIT ?",
            (limit,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT start_ts, end_ts, level, text FROM summaries "
            "WHERE level = ? ORDER BY start_ts ASC, end_ts ASC LIMIT ?",
            (level, limit),
        ).fetchall()
    return [
        SummaryRecord(
            start_ts=datetime.fromisoformat(row["start_ts"]),
            end_ts=datetime.fromisoformat(row["end_ts"]),
            level=row["level"],
            text=row["text"],
        )
        for row in rows
    ]


# --------------------------------------------------------------------------- #
# Vectors
# --------------------------------------------------------------------------- #


def detect_vector_backend(conn: sqlite3.Connection, requested: str = "auto") -> str:
    """Return ``"sqlite_vec"`` or ``"numpy"``, loading the extension if asked.

    ``auto`` prefers sqlite-vec and degrades to numpy with a warning; an explicit
    ``sqlite_vec`` request raises instead of silently changing behaviour.
    """
    if requested not in {"auto", "sqlite_vec", "numpy"}:
        raise ValueError(f"unknown vector backend {requested!r}")
    if requested == "numpy":
        return "numpy"

    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
    except Exception as exc:  # ImportError, OSError, sqlite3.OperationalError
        if requested == "sqlite_vec":
            raise RuntimeError(
                f"vector.backend is sqlite_vec but the extension could not load: {exc}"
            ) from exc
        logger.warning("sqlite-vec unavailable (%s); using the numpy fallback", exc)
        return "numpy"
    finally:
        conn.enable_load_extension(False)
    return "sqlite_vec"


def sqlite_vec_version(conn: sqlite3.Connection) -> str | None:
    """The loaded extension version, or None when it is not loaded."""
    try:
        row = conn.execute("SELECT vec_version()").fetchone()
    except sqlite3.OperationalError:
        return None
    return None if row is None else str(row[0])


def _vector_json(vector: bytes) -> str:
    return json.dumps(unpack_vector(vector))


def pack_vector(values: Sequence[float]) -> bytes:
    """Pack floats into little-endian float32 bytes for portable storage."""
    return struct.pack(f"<{len(values)}f", *(float(value) for value in values))


def unpack_vector(blob: bytes) -> list[float]:
    """Inverse of :func:`pack_vector`."""
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def ensure_vector_index(conn: sqlite3.Connection, dim: int, backend: str) -> int:
    """Create the vec0 mirror when sqlite-vec is active and backfill it.

    Returns the number of rows copied into the mirror. The dimension comes from
    configuration and is validated, because it is interpolated into DDL.
    """
    dimension = int(dim)
    if dimension <= 0:
        raise ValueError("embedding dimension must be a positive integer")
    if backend != "sqlite_vec":
        return 0

    with conn:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS frame_vectors_vec USING vec0("
            "frame_id INTEGER PRIMARY KEY, "
            f"embedding float[{dimension}] distance_metric=cosine)"
        )
        rows = conn.execute(
            "SELECT frame_id, vector FROM frame_vectors "
            "WHERE frame_id NOT IN (SELECT frame_id FROM frame_vectors_vec)"
        ).fetchall()
        for row in rows:
            conn.execute(
                "INSERT INTO frame_vectors_vec(frame_id, embedding) VALUES (?, ?)",
                (row["frame_id"], _vector_json(row["vector"])),
            )
    return len(rows)


def upsert_vectors(
    conn: sqlite3.Connection,
    vectors: Iterable[FrameVector],
    *,
    backend: str = "numpy",
) -> int:
    """Insert or replace vectors in the BLOB table and, if active, the mirror."""
    records = list(vectors)
    if not records:
        return 0
    dims = {record.dim for record in records}
    if len(dims) != 1:
        raise ValueError("all vectors in one batch must share the same dimension")
    if backend == "sqlite_vec":
        ensure_vector_index(conn, records[0].dim, backend)

    rows = [
        (
            record.frame_id,
            record.model,
            record.dim,
            record.vector,
            _iso(record.created_ts),
        )
        for record in records
    ]
    with conn:
        conn.executemany(
            "INSERT INTO frame_vectors(frame_id, model, dim, vector, created_ts) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(frame_id) DO UPDATE SET "
            "model = excluded.model, dim = excluded.dim, "
            "vector = excluded.vector, created_ts = excluded.created_ts",
            rows,
        )
        if backend == "sqlite_vec":
            for record in records:
                conn.execute(
                    "DELETE FROM frame_vectors_vec WHERE frame_id = ?", (record.frame_id,)
                )
                conn.execute(
                    "INSERT INTO frame_vectors_vec(frame_id, embedding) VALUES (?, ?)",
                    (record.frame_id, _vector_json(record.vector)),
                )
    return len(records)


def clear_vectors(
    conn: sqlite3.Connection,
    model: str | None = None,
    *,
    backend: str = "numpy",
) -> int:
    """Delete stored vectors, optionally only for one model."""
    if model is None:
        frame_ids = [row["frame_id"] for row in conn.execute("SELECT frame_id FROM frame_vectors")]
    else:
        frame_ids = [
            row["frame_id"]
            for row in conn.execute("SELECT frame_id FROM frame_vectors WHERE model = ?", (model,))
        ]
    if not frame_ids:
        return 0

    with conn:
        if model is None:
            conn.execute("DELETE FROM frame_vectors")
        else:
            conn.execute("DELETE FROM frame_vectors WHERE model = ?", (model,))
        if backend == "sqlite_vec":
            conn.executemany(
                "DELETE FROM frame_vectors_vec WHERE frame_id = ?",
                [(frame_id,) for frame_id in frame_ids],
            )
    return len(frame_ids)


def clear_summaries(conn: sqlite3.Connection) -> int:
    """Delete stored summaries. Returns the number of rows removed."""
    count = int(conn.execute("SELECT COUNT(*) AS n FROM summaries").fetchone()["n"])
    if count:
        with conn:
            conn.execute("DELETE FROM summaries")
    return count


def clear_derived_tables(conn: sqlite3.Connection, *, backend: str = "numpy") -> dict[str, int]:
    """Clear the tables that are rebuilt from raw frames: vectors and summaries.

    Frames, objects, alerts and visits are the primary data and are left alone;
    this is what a demo reset needs when the database file itself is kept.
    """
    vectors = clear_vectors(conn, backend=backend)
    summaries = clear_summaries(conn)
    return {"frame_vectors": vectors, "summaries": summaries}


def count_vectors(conn: sqlite3.Connection, model: str | None = None) -> int:
    if model is None:
        row = conn.execute("SELECT COUNT(*) AS n FROM frame_vectors").fetchone()
    else:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM frame_vectors WHERE model = ?", (model,)
        ).fetchone()
    return int(row["n"])
