"""Deterministic synthetic telemetry for a clip.

A video file carries no GPS, no altitude and no battery reading. To put a
clip through the same rule engine, search and agent as a simulated patrol,
the pipeline needs a telemetry stream - and it must be *deterministic*, so
the same clip always produces the same database.

Everything here is a pure function of the config and the frame timestamp:

* the clock starts at ``vision.telemetry.start`` and advances with the
  source timestamp (``index / source_fps``), never with the wall clock;
* the battery falls linearly from ``battery_start_pct`` to
  ``battery_end_pct`` across the clip;
* the position is the configured point, optionally jittered by a
  reproducible amount derived from the seed and the timestamp.

The jitter is deliberately ``0`` by default. A clip does not know where the
drone was, so pretending otherwise would be inventing evidence.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from ..config import VisionTelemetryConfig

__all__ = ["SyntheticTelemetry", "TelemetryPoint"]


@dataclass(frozen=True)
class TelemetryPoint:
    """One synthetic telemetry reading."""

    timestamp: datetime
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float


class SyntheticTelemetry:
    """Produce a telemetry point for any timestamp in a clip.

    Parameters:
        cfg: the ``vision.telemetry`` settings.
        duration_s: clip length in seconds, used to interpolate the battery.
        seed: overrides ``cfg.seed`` when given.

    The generator is stateless: the same ``(timestamp_s, duration_s, cfg)``
    always yields the same reading, whatever order the frames arrive in.
    """

    def __init__(
        self,
        cfg: VisionTelemetryConfig,
        duration_s: float,
        *,
        seed: int | None = None,
    ) -> None:
        self._cfg = cfg
        self._duration_s = max(0.0, float(duration_s))
        self._seed = cfg.seed if seed is None else seed

    @property
    def duration_s(self) -> float:
        """The clip length this generator was built for."""
        return self._duration_s

    @property
    def start(self) -> datetime:
        """The first timestamp of the clip, in UTC."""
        return self._cfg.start.astimezone(UTC)

    def battery_at(self, timestamp_s: float) -> float:
        """Battery percentage at ``timestamp_s``, linearly interpolated."""
        if self._duration_s <= 0:
            return self._cfg.battery_end_pct
        fraction = min(1.0, max(0.0, timestamp_s / self._duration_s))
        span = self._cfg.battery_end_pct - self._cfg.battery_start_pct
        value = self._cfg.battery_start_pct + span * fraction
        return max(0.0, min(100.0, value))

    def _jitter(self, timestamp_s: float) -> tuple[float, float]:
        """Deterministic position offset in degrees for this timestamp."""
        jitter = self._cfg.position_jitter_m
        if jitter <= 0:
            return 0.0, 0.0
        # Seeding on the timestamp keeps the value independent of call order,
        # so a re-run in a different order still produces the same track.
        rng = random.Random(f"{self._seed}:{timestamp_s:.6f}")
        metres_per_degree = 111_320.0
        span = jitter / metres_per_degree
        return rng.uniform(-span, span), rng.uniform(-span, span)

    def at(self, timestamp_s: float) -> TelemetryPoint:
        """Return the telemetry reading for ``timestamp_s`` seconds into the clip."""
        seconds = max(0.0, float(timestamp_s))
        timestamp = self.start + timedelta(seconds=seconds)
        dlat, dlon = self._jitter(seconds)
        return TelemetryPoint(
            timestamp=timestamp,
            lat=self._cfg.lat + dlat,
            lon=self._cfg.lon + dlon,
            altitude_m=self._cfg.altitude_m,
            battery_pct=self.battery_at(seconds),
        )
