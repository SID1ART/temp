"""Drone-health rules: battery, altitude and telemetry gaps.

These three rules are simple threshold checks, so they are implemented here
rather than in ``rules.py``, which the author owns (brief §19.2).

``HealthMonitor`` keeps only per-rule state: the last severity band reported
for the battery, whether the drone is currently outside its altitude band, and
the previous telemetry timestamp. Alerts are emitted once per breach, not once
per frame, so a four-minute battery descent does not produce 48 identical rows.

Duplication note: the small ``_band`` helper mirrors the hysteresis logic in
``RuleEngine._band_state``. It is duplicated on purpose -- ``rules.py`` is
author-owned and off-limits during Phase 1. Unifying the two belongs in the
cleanup after the rule engine is frozen.
"""

from __future__ import annotations

from datetime import datetime

from .config import RuleConfig
from .models import Alert, FrameRecord, Severity

__all__ = [
    "HealthMonitor",
    "BATTERY_WARNING_MSG",
    "BATTERY_CRITICAL_MSG",
    "ALTITUDE_MSG",
    "TELEMETRY_GAP_MSG",
]

BATTERY_WARNING_MSG = "Battery {measured:.0f}%, return to dock."
BATTERY_CRITICAL_MSG = "Battery {measured:.0f}%, return to dock now."
ALTITUDE_MSG = "Altitude {measured:.0f} m outside {min_m:.0f}-{max_m:.0f} m band."
TELEMETRY_GAP_MSG = "No telemetry for {measured:.0f} s."

_SEVERITY_RANK: dict[str, int] = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}


class HealthMonitor:
    """Per-frame threshold checks for the drone's own health."""

    def __init__(self, cfg: RuleConfig) -> None:
        self._cfg = cfg
        self._battery_band: Severity | None = None
        self._altitude_breach_start: datetime | None = None
        self._prev_timestamp: datetime | None = None

    def reset(self) -> None:
        self._battery_band = None
        self._altitude_breach_start = None
        self._prev_timestamp = None

    def check(self, frame: FrameRecord) -> list[Alert]:
        alerts: list[Alert] = []
        alerts.extend(self._check_battery(frame))
        alerts.extend(self._check_altitude(frame))
        alerts.extend(self._check_telemetry_gap(frame))
        self._prev_timestamp = frame.timestamp
        return alerts

    # -- rules ------------------------------------------------------------- #

    def _check_battery(self, frame: FrameRecord) -> list[Alert]:
        cfg = self._cfg.battery
        bands = [
            (cfg.warning_pct, "WARNING"),
            (cfg.critical_pct, "CRITICAL"),
        ]
        reached = self._band(frame.battery_pct, bands)
        if reached is None:
            return []

        template = BATTERY_WARNING_MSG if reached == "WARNING" else BATTERY_CRITICAL_MSG
        threshold = cfg.warning_pct if reached == "WARNING" else cfg.critical_pct
        self._battery_band = reached
        return [
            Alert(
                timestamp=frame.timestamp,
                rule_id="low_battery",
                severity=reached,
                message=template.format(measured=frame.battery_pct),
                episode_id=f"drone:battery:{reached.lower()}:{frame.timestamp.isoformat()}",
                zone=frame.zone,
                frame_id=frame.frame_id,
                evidence={
                    "measured": frame.battery_pct,
                    "threshold": threshold,
                },
            )
        ]

    def _check_altitude(self, frame: FrameRecord) -> list[Alert]:
        cfg = self._cfg.altitude
        outside = not (cfg.min_m <= frame.altitude_m <= cfg.max_m)
        if not outside:
            self._altitude_breach_start = None
            return []
        if self._altitude_breach_start is not None:
            return []  # already reported this breach

        self._altitude_breach_start = frame.timestamp
        return [
            Alert(
                timestamp=frame.timestamp,
                rule_id="altitude_out_of_range",
                severity="WARNING",
                message=ALTITUDE_MSG.format(
                    measured=frame.altitude_m, min_m=cfg.min_m, max_m=cfg.max_m
                ),
                episode_id=f"drone:altitude:{frame.timestamp.isoformat()}",
                zone=frame.zone,
                frame_id=frame.frame_id,
                evidence={
                    "measured": frame.altitude_m,
                    "threshold_min": cfg.min_m,
                    "threshold_max": cfg.max_m,
                },
            )
        ]

    def _check_telemetry_gap(self, frame: FrameRecord) -> list[Alert]:
        """Fire when the interval since the previous frame is strictly too long."""
        if self._prev_timestamp is None:
            return []
        delta = (frame.timestamp - self._prev_timestamp).total_seconds()
        threshold = self._cfg.telemetry_gap.max_gap_seconds
        if delta <= threshold:
            return []
        return [
            Alert(
                timestamp=frame.timestamp,
                rule_id="telemetry_gap",
                severity="WARNING",
                message=TELEMETRY_GAP_MSG.format(measured=delta),
                episode_id=f"drone:telemetry_gap:{self._prev_timestamp.isoformat()}",
                zone=frame.zone,
                frame_id=frame.frame_id,
                evidence={"measured": delta, "threshold": threshold},
            )
        ]

    # -- helpers ----------------------------------------------------------- #

    def _band(self, value: float, bands: list[tuple[float, Severity]]) -> Severity | None:
        """Hysteresis for descending thresholds: report each deeper band once."""
        crossed = [(threshold, severity) for threshold, severity in bands if value < threshold]
        reached: Severity | None = min(crossed, key=lambda item: item[0])[1] if crossed else None

        if reached is None:
            self._battery_band = None
            return None
        if (
            self._battery_band is not None
            and _SEVERITY_RANK[reached] <= _SEVERITY_RANK[self._battery_band]
        ):
            return None
        return reached
