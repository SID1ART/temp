"""Text embedding backends and frame indexing.

Two embedders exist for two different jobs:

* :class:`MiniLMEmbedder` is the real one. ``sentence-transformers`` and the
  model weights are imported/loaded lazily on the first ``encode`` call, so
  importing the package, running the rules and executing the test suite stay
  fast and work without the ``search`` extra.
* :class:`HashingEmbedder` is deterministic, dependency-free and **not
  semantic**. It exists so the vector plumbing can be tested offline. The
  output says so wherever the active embedder is printed.

:func:`build_embedder` never silently falls back from MiniLM to hashing: a
demo that claims semantic search while running a hashed bag of words would be
dishonest, so a broken MiniLM install raises with the install command instead.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from .config import AppConfig
from .db import ensure_vector_index, pack_vector, upsert_vectors
from .models import FrameVector

logger = logging.getLogger(__name__)

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "MiniLMEmbedder",
    "build_embedder",
    "describe",
    "index_pending",
]

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Minimal contract the indexer and search need from an embedder."""

    model_name: str
    dim: int
    semantic: bool

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalised vector per input text."""


class MiniLMEmbedder:
    """Sentence-transformers backend, loaded on first use."""

    semantic = True

    def __init__(self, model_name: str, dim: int, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.dim = int(dim)
        self.batch_size = int(batch_size)
        self._model = None

    def _load(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "sentence-transformers is not installed; "
                "run `pip install -e '.[search]'` to use the MiniLM embedder"
            ) from exc
        # Keep the console clean: the hub progress bar and the "unauthenticated
        # requests" notice are noise in a recorded demo.
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        logger.info("loading embedding model %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            self._load()
        assert self._model is not None
        raw = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        rows = raw.tolist()
        if rows and isinstance(rows[0], float):
            rows = [rows]
        vectors = [[float(value) for value in row] for row in rows]
        for vector in vectors:
            if len(vector) != self.dim:
                raise RuntimeError(
                    f"embedding model {self.model_name!r} returned {len(vector)} dimensions "
                    f"but embeddings.dim is {self.dim}"
                )
        return vectors


class HashingEmbedder:
    """Deterministic hashed bag of words. Test-only, explicitly not semantic."""

    semantic = False

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.model_name = f"hashing-{self.dim}"

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in _TOKEN.findall(text.lower()):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                vector[bucket] += 1.0
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


def build_embedder(cfg: AppConfig) -> Embedder:
    """Build the configured embedder. No model is downloaded here."""
    if cfg.embeddings.backend == "hashing":
        return HashingEmbedder(cfg.embeddings.dim)
    return MiniLMEmbedder(
        cfg.embeddings.model,
        cfg.embeddings.dim,
        cfg.embeddings.batch_size,
    )


def index_pending(
    conn,
    cfg: AppConfig,
    embedder: Embedder,
    backend: str = "numpy",
) -> int:
    """Embed every frame that has no vector for the active model.

    Returns the number of frames indexed. Re-running is a no-op because the
    join skips frame ids already present for ``embedder.model_name``.
    """
    rows = conn.execute(
        "SELECT f.frame_id, f.caption FROM frames f "
        "LEFT JOIN frame_vectors v ON v.frame_id = f.frame_id AND v.model = ? "
        "WHERE v.frame_id IS NULL ORDER BY f.frame_id ASC",
        (embedder.model_name,),
    ).fetchall()
    if not rows:
        return 0

    vectors = embedder.encode([row["caption"] for row in rows])
    created = datetime.now(UTC)
    records = [
        FrameVector(
            frame_id=row["frame_id"],
            model=embedder.model_name,
            dim=embedder.dim,
            vector=pack_vector(vector),
            created_ts=created,
        )
        for row, vector in zip(rows, vectors, strict=True)
    ]
    ensure_vector_index(conn, embedder.dim, backend)
    return upsert_vectors(conn, records, backend=backend)


def describe(cfg: AppConfig, embedder: Embedder, backend: str) -> str:
    """One honest line naming the active embedder and vector backend."""
    kind = "semantic" if embedder.semantic else "test-only, not semantic"
    return f"Embedder: {embedder.model_name} ({kind}) | Vector backend: {backend}"
