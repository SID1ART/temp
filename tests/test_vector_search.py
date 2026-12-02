"""Vector and hybrid search, on the numpy fallback and on sqlite-vec."""

from __future__ import annotations

import importlib.util
from datetime import datetime

import pytest

# The numpy fallback and the sqlite-vec extension are both optional; without
# one of them this module has nothing to compare.
pytest.importorskip("numpy")

from drone_agent.db import connect, detect_vector_backend, init_db, insert_frames  # noqa: E402
from drone_agent.embeddings import HashingEmbedder, index_pending  # noqa: E402
from drone_agent.search import hybrid, vector  # noqa: E402

HAS_SQLITE_VEC = importlib.util.find_spec("sqlite_vec") is not None


def _frames(make_frame, make_detection):
    return [
        make_frame(
            frame_id=1,
            ts="2026-12-02T00:00:00+00:00",
            zone="main_gate",
            caption="Frame 1: Blue Ford F150 at main_gate.",
            detections=[
                make_detection(
                    track_id="T1", label="truck", color="blue", make="ford", model="f150"
                )
            ],
        ),
        make_frame(
            frame_id=2,
            ts="2026-12-02T00:00:05+00:00",
            zone="main_gate",
            caption="Frame 2: Blue Ford F150 at main_gate.",
            detections=[
                make_detection(
                    track_id="T1", label="truck", color="blue", make="ford", model="f150"
                )
            ],
        ),
        make_frame(
            frame_id=3,
            ts="2026-12-02T00:01:00+00:00",
            zone="dock",
            caption="Frame 3: Person at dock.",
            detections=[make_detection(track_id="P1", label="person")],
        ),
        make_frame(
            frame_id=4,
            ts="2026-12-02T00:02:00+00:00",
            zone="garage",
            caption="Frame 4: White van at garage.",
            detections=[make_detection(track_id="V1", label="van", color="white")],
        ),
    ]


@pytest.fixture
def indexed(conn, cfg, make_frame, make_detection):
    insert_frames(conn, _frames(make_frame, make_detection))
    embedder = HashingEmbedder(cfg.embeddings.dim)
    index_pending(conn, cfg, embedder, "numpy")
    return conn, cfg, embedder


def _query(embedder, text: str) -> list[float]:
    return embedder.encode([text])[0]


def test_vector_returns_the_matching_frames(indexed):
    conn, cfg, embedder = indexed
    rows = vector(
        conn,
        _query(embedder, "blue f150"),
        k=5,
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert {row.frame_id for row in rows} <= {1, 2}
    assert rows, "expected at least one match"
    assert all(row.score is not None and row.score > 0 for row in rows)


def test_vector_applies_a_time_filter(indexed):
    conn, cfg, embedder = indexed
    rows = vector(
        conn,
        _query(embedder, "blue f150"),
        k=5,
        start=datetime.fromisoformat("2026-12-02T00:00:02+00:00"),
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert [row.frame_id for row in rows] == [2]


def test_vector_applies_a_zone_filter(indexed):
    conn, cfg, embedder = indexed
    rows = vector(
        conn,
        _query(embedder, "person"),
        k=5,
        zone="dock",
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert [row.frame_id for row in rows] == [3]


def test_vector_applies_a_label_filter(indexed):
    conn, cfg, embedder = indexed
    rows = vector(
        conn,
        _query(embedder, "person at dock"),
        k=5,
        label="person",
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert [row.frame_id for row in rows] == [3]


def test_hybrid_prefers_frames_found_by_both_retrievers(indexed):
    conn, cfg, embedder = indexed
    rows = hybrid(
        conn,
        "blue f150",
        _query(embedder, "blue f150"),
        k=5,
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert {row.frame_id for row in rows} == {1, 2}
    assert all(row.score is not None and row.score > 0 for row in rows)


def test_vector_rejects_an_unknown_backend(conn):
    with pytest.raises(ValueError, match="unknown vector backend"):
        vector(conn, [0.1, 0.2], backend="faiss")


def test_vector_rejects_a_dimension_mismatch(indexed):
    conn, _cfg, embedder = indexed
    with pytest.raises(ValueError, match="dimension"):
        vector(conn, [0.1] * 8, model=embedder.model_name)


def test_sqlite_vec_requires_an_index(conn):
    with pytest.raises(RuntimeError, match="index is missing"):
        vector(conn, [0.0] * 384, backend="sqlite_vec")


@pytest.mark.skipif(not HAS_SQLITE_VEC, reason="sqlite-vec is not installed")
def test_sqlite_vec_agrees_with_the_numpy_fallback(tmp_path, cfg, make_frame, make_detection):
    connection = connect(tmp_path / "vec.db")
    init_db(connection)
    insert_frames(connection, _frames(make_frame, make_detection))
    backend = detect_vector_backend(connection, "auto")
    if backend != "sqlite_vec":
        pytest.skip("sqlite-vec could not be loaded on this machine")

    embedder = HashingEmbedder(cfg.embeddings.dim)
    index_pending(connection, cfg, embedder, backend)
    query = _query(embedder, "blue f150")

    fast = vector(
        connection, query, k=2, backend="sqlite_vec", model=embedder.model_name
    )
    portable = vector(
        connection,
        query,
        k=2,
        backend="numpy",
        model=embedder.model_name,
        candidate_multiplier=cfg.vector.candidate_multiplier,
    )
    assert {row.frame_id for row in fast} == {row.frame_id for row in portable}
    connection.close()
