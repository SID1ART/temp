"""Schema version 2: forward-only migration, vector storage and backend probe."""

from __future__ import annotations

import importlib.util
import struct
from datetime import UTC, datetime

import pytest

from drone_agent.db import (
    SCHEMA_VERSION,
    clear_derived_tables,
    clear_vectors,
    connect,
    count_vectors,
    detect_vector_backend,
    ensure_vector_index,
    init_db,
    insert_frames,
    schema_version,
    sqlite_vec_version,
    upsert_vectors,
)
from drone_agent.models import FrameVector

HAS_SQLITE_VEC = importlib.util.find_spec("sqlite_vec") is not None


def _vector(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _record(frame_id: int = 1, values: list[float] | None = None) -> FrameVector:
    values = values or [0.0] * 384
    return FrameVector(
        frame_id=frame_id,
        model="test-model",
        dim=len(values),
        vector=_vector(values),
        created_ts=datetime(2026, 12, 2, tzinfo=UTC),
    )


def test_fresh_database_is_version_two(conn):
    assert SCHEMA_VERSION == 2
    assert schema_version(conn) == 2
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert "frame_vectors" in tables
    indexes = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    assert "idx_vectors_model" in indexes


def test_version_one_database_migrates_forward(tmp_path):
    connection = connect(tmp_path / "v1.db")
    init_db(connection)
    # Rewind to a believable version-1 database: v1 tables, no vector table.
    connection.execute("DROP TABLE frame_vectors")
    connection.execute("PRAGMA user_version = 1")
    connection.commit()
    assert schema_version(connection) == 1

    assert init_db(connection) == 2
    assert schema_version(connection) == 2
    exists = connection.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'frame_vectors'"
    ).fetchone()[0]
    assert exists == 1
    connection.close()


def test_forward_only_refuses_a_newer_database(conn):
    conn.execute("PRAGMA user_version = 99")
    conn.commit()
    with pytest.raises(RuntimeError, match="newer than supported"):
        init_db(conn)


def test_vector_round_trip_and_clear(conn, make_frame):
    insert_frames(conn, [make_frame(frame_id=1)])
    inserted = upsert_vectors(conn, [_record(1, [0.1] * 384)])
    assert inserted == 1
    assert count_vectors(conn) == 1
    assert count_vectors(conn, "test-model") == 1
    assert count_vectors(conn, "other-model") == 0

    (stored,) = conn.execute("SELECT vector FROM frame_vectors WHERE frame_id = 1")
    assert stored["vector"] == _vector([0.1] * 384)

    assert clear_vectors(conn, "missing-model") == 0
    assert clear_vectors(conn, "test-model") == 1
    assert count_vectors(conn) == 0


def test_removing_a_frame_cascades_to_its_vector(conn, make_frame):
    insert_frames(conn, [make_frame(frame_id=1)])
    upsert_vectors(conn, [_record(1)])
    conn.execute("DELETE FROM frames WHERE frame_id = 1")
    conn.commit()
    assert count_vectors(conn) == 0


def test_ensure_vector_index_rejects_a_bad_dimension(conn):
    with pytest.raises(ValueError, match="positive integer"):
        ensure_vector_index(conn, 0, "sqlite_vec")
    with pytest.raises(ValueError, match="positive integer"):
        ensure_vector_index(conn, -4, "sqlite_vec")


def test_ensure_vector_index_is_a_no_op_for_numpy(conn):
    assert ensure_vector_index(conn, 384, "numpy") == 0
    count = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'frame_vectors_vec'"
    ).fetchone()[0]
    assert count == 0


def test_explicit_numpy_backend_never_loads_the_extension(conn):
    assert detect_vector_backend(conn, "numpy") == "numpy"
    assert sqlite_vec_version(conn) is None


@pytest.mark.skipif(not HAS_SQLITE_VEC, reason="sqlite-vec is not installed")
def test_sqlite_vec_backend_loads_and_backfills(tmp_path, make_frame):
    connection = connect(tmp_path / "vec.db")
    init_db(connection)
    insert_frames(connection, [make_frame(frame_id=1), make_frame(frame_id=2)])

    backend = detect_vector_backend(connection, "auto")
    assert backend == "sqlite_vec"
    assert sqlite_vec_version(connection) == "v0.1.9"

    upsert_vectors(
        connection,
        [_record(1, [0.5] * 384), _record(2, [0.5] * 384)],
        backend="sqlite_vec",
    )
    assert ensure_vector_index(connection, 384, "sqlite_vec") == 0
    count = connection.execute("SELECT COUNT(*) FROM frame_vectors_vec").fetchone()[0]
    assert count == 2

    rows = connection.execute(
        "SELECT frame_id FROM frame_vectors_vec WHERE embedding MATCH ? AND k = 2",
        (str([0.5] * 384),),
    ).fetchall()
    assert {row[0] for row in rows} == {1, 2}

    assert clear_vectors(connection, backend="sqlite_vec") == 2
    assert connection.execute("SELECT COUNT(*) FROM frame_vectors_vec").fetchone()[0] == 0
    connection.close()


def test_unknown_backend_is_rejected(conn):
    with pytest.raises(ValueError, match="unknown vector backend"):
        detect_vector_backend(conn, "faiss")


def test_clearing_derived_tables_keeps_the_primary_data(conn, make_frame):
    insert_frames(conn, [make_frame(frame_id=1)])
    upsert_vectors(conn, [_record(1)])
    conn.execute(
        "INSERT INTO summaries(start_ts, end_ts, level, text) VALUES (?, ?, ?, ?)",
        (
            "2026-12-02T00:00:00+00:00",
            "2026-12-02T00:01:00+00:00",
            "interval",
            "one window",
        ),
    )
    conn.commit()

    cleared = clear_derived_tables(conn)

    assert cleared == {"frame_vectors": 1, "summaries": 1}
    assert count_vectors(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 1
