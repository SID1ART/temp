"""Shared fixtures.

Phase 0 is contract-only: fixtures build models in memory. No database, no
simulator, no clock-dependent behaviour. That keeps this suite runnable
offline with no key and no model download.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from drone_agent.config import AppConfig, load_config
from drone_agent.db import connect, init_db
from drone_agent.models import Detection, FrameRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config_path() -> Path:
    return REPO_ROOT / "config.yaml"


@pytest.fixture(scope="session")
def cfg(config_path: Path) -> AppConfig:
    return load_config(config_path)


@pytest.fixture
def conn(tmp_path):
    """A fresh database with the Phase 1 schema."""
    connection = connect(tmp_path / "test.db")
    init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def cli_config(config_path: Path, tmp_path: Path) -> Path:
    """A copy of config.yaml whose generated paths point at ``tmp_path``."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw["paths"] = {
        "data_dir": str(data_dir),
        "db": str(data_dir / "drone.db"),
        "video_db": str(data_dir / "video.db"),
        "log": str(data_dir / "events.log"),
        "output": str(data_dir / "output"),
    }
    # Tests are offline: use the deterministic hashing embedder, never MiniLM.
    raw.setdefault("embeddings", {})["backend"] = "hashing"
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return target


@pytest.fixture
def video_cfg(cli_config: Path) -> AppConfig:
    """The CLI config with a fast tracking rate and known output paths.

    Used by the vision tests, which need a config whose generated files stay
    inside ``tmp_path``.
    """
    cfg = load_config(cli_config)
    vision = cfg.vision.model_copy(
        update={
            "tracking_fps": 10.0,
            "baseline_every_s": 1.0,
            "output": cfg.vision.output.model_copy(
                update={
                    "annotated_video": cfg.paths.output / "annotated.mp4",
                    "frames_dir": cfg.paths.output / "frames",
                    "save_frames": True,
                }
            ),
        }
    )
    return cfg.model_copy(update={"vision": vision})


@pytest.fixture
def make_detection():
    """Factory: a Detection with sensible defaults, overridable per test."""

    def _make(
        *,
        track_id: str = "P1",
        label: str = "person",
        zone: str | None = "main_gate",
        confidence: float = 0.92,
        **attributes: str,
    ) -> Detection:
        return Detection(
            track_id=track_id,
            label=label,
            zone=zone,
            confidence=confidence,
            attributes=attributes,
        )

    return _make


@pytest.fixture
def make_frame():
    """Factory: a FrameRecord at a given UTC timestamp with given detections."""

    def _make(
        *,
        frame_id: int = 1,
        ts: str = "2026-12-02T00:00:00+00:00",
        zone: str = "main_gate",
        detections: list[Detection] | None = None,
        battery_pct: float = 100.0,
        altitude_m: float = 32.0,
        caption: str | None = None,
        **overrides: Any,
    ) -> FrameRecord:
        when = ts if isinstance(ts, datetime) else datetime.fromisoformat(ts)
        payload: dict[str, Any] = {
            "frame_id": frame_id,
            "timestamp": when,
            "zone": zone,
            "lat": 51.5074,
            "lon": -0.1278,
            "altitude_m": altitude_m,
            "battery_pct": battery_pct,
            "caption": caption or f"Frame {frame_id}: test frame at {zone}.",
            "detections": detections or [],
        }
        payload.update(overrides)
        return FrameRecord(**payload)

    return _make
