"""Embedding backends: determinism, laziness, honesty and incremental indexing."""

from __future__ import annotations

from drone_agent.db import count_vectors, insert_frames
from drone_agent.embeddings import (
    HashingEmbedder,
    MiniLMEmbedder,
    build_embedder,
    describe,
    index_pending,
)


def _hashing_cfg(cfg):
    return cfg.model_copy(
        update={"embeddings": cfg.embeddings.model_copy(update={"backend": "hashing"})}
    )


def test_hashing_is_deterministic_and_normalised():
    embedder = HashingEmbedder(64)
    first = embedder.encode(["Blue Ford F150 at the main gate"])
    second = embedder.encode(["Blue Ford F150 at the main gate"])

    assert first == second
    assert len(first[0]) == 64
    assert abs(sum(value * value for value in first[0]) - 1.0) < 1e-9
    assert first != embedder.encode(["white van inside the garage"])


def test_hashing_of_empty_text_is_a_zero_vector():
    assert HashingEmbedder(8).encode([""]) == [[0.0] * 8]


def test_hashing_is_explicitly_not_semantic():
    assert HashingEmbedder(8).semantic is False


def test_build_embedder_selects_hashing(cfg):
    embedder = build_embedder(_hashing_cfg(cfg))
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.semantic is False
    assert embedder.model_name == f"hashing-{cfg.embeddings.dim}"


def test_build_embedder_keeps_minilm_lazy(cfg):
    embedder = build_embedder(cfg)
    assert isinstance(embedder, MiniLMEmbedder)
    assert embedder.semantic is True
    assert embedder._model is None  # no model download at construction


def test_describe_flags_the_test_only_embedder(cfg):
    text = describe(cfg, HashingEmbedder(cfg.embeddings.dim), "numpy")
    assert "test-only, not semantic" in text
    assert "numpy" in text


def test_index_pending_is_incremental(conn, cfg, make_frame):
    insert_frames(
        conn,
        [
            make_frame(frame_id=1, caption="Frame 1: Blue Ford F150 at main_gate."),
            make_frame(frame_id=2, caption="Frame 2: Person at dock."),
        ],
    )
    embedder = HashingEmbedder(cfg.embeddings.dim)

    assert index_pending(conn, cfg, embedder, "numpy") == 2
    assert count_vectors(conn, embedder.model_name) == 2
    assert index_pending(conn, cfg, embedder, "numpy") == 0
