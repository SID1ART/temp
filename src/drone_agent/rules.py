"""Rule engine: shared infrastructure plus the author-owned decision stubs.

What this module owns
---------------------
The plumbing that must behave identically no matter who writes the detection
logic:

* ``_emit``          - cooldown application, repeat accounting, alert creation
* ``_in_cooldown``   - the cooldown predicate
* ``_episode_for``   - the deterministic episode identifier
* ``_band_state``    - graduated thresholds (battery) with hysteresis
* ``_is_night``      - the configured night window, in the configured timezone
* ``format_message`` - every alert message template

What the author owns
--------------------
The five rule decisions and the three timing helpers are intentionally left
as stubs. Each raises :class:`NotImplementedError` with a pointer to the
contract it must satisfy, and each is covered by a test marked ``rules_core``
so the failure list doubles as a to-do list.

Design notes
------------
Frames may arrive out of order. ``ingest`` sorts them before feeding the
engine, and every temporal helper is expressed as a difference against an
absolute timestamp, never as "the previous frame", so a reordering mistake
degrades to a slightly early alert rather than a crash.

Alert identity is ``(rule_id, episode_id)``. An episode is one continuous
presence: the first sighting of a ``(track_id, zone)`` pair starts it. Within
the cooldown window only one row per pair is written; after the window a
repeat row is allowed and carries ``evidence["repeat_index"]``. Different
rules may share an episode id, which is exactly how ``night_person`` (WARNING)
and ``loitering`` (CRITICAL) form one visible escalation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

from .config import RuleConfig, parse_clock
from .models import (
    SEVERITY_ORDER,
    Alert,
    Detection,
    FrameRecord,
    RuleStats,
    Severity,
    human_zone,
)

logger = logging.getLogger(__name__)

__all__ = [
    "RuleEngine",
    "Clock",
    "SystemClock",
    "format_message",
    "NIGHT_PERSON_MSG",
    "LOITERING_MSG",
    "RESTRICTED_ZONE_MSG",
    "REENTRY_MSG",
    "VEHICLE_BLOCKING_MSG",
    "GROUP_NIGHT_MSG",
]

# --------------------------------------------------------------------------- #
# Message templates
#
# Wording lives here, not in the decision stubs, so the event log, --explain
# output and tests all quote the same sentence. Placeholders: {zone} is the
# human form ("main gate"), {hhmm} is UTC clock time.
# --------------------------------------------------------------------------- #

NIGHT_PERSON_MSG = "Person detected on property at night, {zone}, {hhmm}."
LOITERING_MSG = "Person loitering at {zone}, {hhmm}."
RESTRICTED_ZONE_MSG = "{subject} entered {zone} zone, {hhmm}."
REENTRY_MSG = "{subject} re-entered via {zone}, {hhmm} (first seen {first_hhmm})."
VEHICLE_BLOCKING_MSG = "{subject} blocking {zone}, {hhmm}."
GROUP_NIGHT_MSG = "{count} people at {zone} at night, {hhmm}."


def format_message(
    template: str,
    frame: FrameRecord,
    *,
    zone: str | None = None,
    **extra: object,
) -> str:
    """Render an alert template for ``frame``.

    ``zone`` defaults to the frame's zone; pass the detection's zone when the
    object is somewhere other than where the drone is.
    """
    values: dict[str, object] = {
        "hhmm": frame.hhmm,
        "zone": human_zone(zone if zone is not None else frame.zone),
    }
    values.update(extra)
    return template.format(**values)


# --------------------------------------------------------------------------- #
# Clock
# --------------------------------------------------------------------------- #


class Clock(Protocol):
    """Injectable time source, so tests never depend on wall time."""

    def now(self) -> datetime: ...


class SystemClock:
    """Default clock: timezone-aware UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)


# --------------------------------------------------------------------------- #
# Engine state
# --------------------------------------------------------------------------- #


@dataclass
class _Presence:
    """One continuous presence of a (track id, zone) pair."""

    first: datetime
    last: datetime


@dataclass
class _VehicleRecord:
    """What the engine remembers about one vehicle signature."""

    visit_first: datetime  # first sighting of the visit most recently seen
    last: datetime         # most recent sighting
    tracks: set[str]       # track ids seen during that visit


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


class RuleEngine:
    """Stateful, order-sensitive rule evaluation over a frame stream."""

    def __init__(self, cfg: RuleConfig, clock: Clock | None = None) -> None:
        self._cfg = cfg
        self._clock = clock or SystemClock()
        self._stats = RuleStats()
        self._cooldown: dict[tuple[str, str], datetime] = {}
        self._repeats: dict[tuple[str, str], int] = {}
        self._band: dict[str, Severity] = {}
        self._seen: dict[tuple[str, str], _Presence] = {}
        self._vehicles: dict[str, _VehicleRecord] = {}

    # -- introspection ----------------------------------------------------- #

    @property
    def cfg(self) -> RuleConfig:
        return self._cfg

    @property
    def stats(self) -> RuleStats:
        """Snapshot of the counters, safe for a caller to hold on to."""
        return self._stats.model_copy()

    def reset(self) -> None:
        """Forget all state. Used between ingest runs and demo scenarios."""
        self._cooldown.clear()
        self._repeats.clear()
        self._band.clear()
        self._seen.clear()
        self._vehicles.clear()
        self._stats.reset()

    # -- stream interface -------------------------------------------------- #

    def process(self, frame: FrameRecord) -> list[Alert]:
        """Evaluate one frame and return the alerts it raises.

        Low-confidence detections are removed before any rule sees them, so a
        0.40 screenshot of a person cannot trigger a night alert or a dwell
        timer. Once the stubs are implemented this method never raises; until
        then the stubs raise :class:`NotImplementedError` by design.
        """
        self._stats.frames_seen += 1
        self._stats.evaluated += len(frame.detections)

        passing = [det for det in frame.detections if self._passes_confidence(det)]
        self._stats.gated_low_confidence += len(frame.detections) - len(passing)

        filtered = frame.with_detections(passing)
        self._observe(filtered)
        alerts: list[Alert] = []
        for check in self._active_checks():
            alerts.extend(check(filtered))
        return alerts

    def flush(self) -> list[Alert]:
        """Finalise anything that needs end-of-stream context.

        Phase 0 keeps no open episodes, so this is empty. ``vehicle_blocking``
        (deferred) is the first rule that will need it.
        """
        return []

    def _active_checks(self) -> list[Callable[[FrameRecord], list[Alert]]]:
        checks: list[Callable[[FrameRecord], list[Alert]]] = [
            self._check_night_person,
            self._check_loitering,
            self._check_restricted_zone,
            self._check_reentry,
        ]
        if self._cfg.optional.vehicle_blocking_gate.enabled:
            checks.append(self._check_vehicle_blocking)
        if self._cfg.optional.group_of_people_night.enabled:
            checks.append(self._check_group_night)
        return checks

    # ------------------------------------------------------------------ #
    # Infrastructure (implemented here)
    # ------------------------------------------------------------------ #

    def _episode_for(self, detection: Detection, frame: FrameRecord) -> str:
        """Deterministic episode id shared by every rule about this presence.

        Built from the object's label, track id, zone and *first* sighting, so
        ``night_person`` and ``loitering`` produce the same id for the same
        person, and a re-ingest of the same data reproduces the same ids.
        """
        zone = detection.zone or frame.zone
        first = self._first_seen(detection.track_id, zone, frame.timestamp)
        return f"{detection.label}:{detection.track_id}:{zone}:{first.isoformat()}"

    def _in_cooldown(self, rule_id: str, episode_id: str, ts: datetime) -> bool:
        """True when this (rule, episode) fired less than ``cooldown_seconds`` ago.

        An out-of-order timestamp earlier than the last firing is treated as
        inside the window: suppressing a duplicate is safer than emitting one.
        """
        last = self._cooldown.get((rule_id, episode_id))
        if last is None:
            return False
        elapsed = (ts - last).total_seconds()
        if elapsed < 0:
            logger.debug(
                "out-of-order timestamp for %s/%s: %.1fs behind last firing",
                rule_id, episode_id, elapsed,
            )
            return True
        return elapsed < self._cfg.cooldown_seconds

    def _emit(
        self,
        *,
        rule_id: str,
        severity: Severity,
        frame: FrameRecord,
        message: str,
        evidence: dict[str, object] | None = None,
        detection: Detection | None = None,
        episode_id: str | None = None,
    ) -> Alert | None:
        """Create an alert unless the cooldown suppresses it.

        Returns ``None`` when suppressed, and increments the matching counter
        either way so the demo can show what the cooldown actually did.
        """
        if detection is None and episode_id is None:
            raise ValueError("_emit needs a detection or an explicit episode_id")
        episode = episode_id or self._episode_for(detection, frame)  # type: ignore[arg-type]
        key = (rule_id, episode)

        payload: dict[str, object] = dict(evidence or {})
        if self._in_cooldown(rule_id, episode, frame.timestamp):
            self._stats.suppressed_by_cooldown += 1
            logger.debug("suppressed %s for %s (cooldown)", rule_id, episode)
            return None

        repeat = self._repeats.get(key, 0) + 1
        self._repeats[key] = repeat
        if repeat > 1:
            payload.setdefault("repeat_index", repeat)

        self._cooldown[key] = frame.timestamp
        self._stats.emitted += 1

        zone = (detection.zone if detection and detection.zone else frame.zone)
        return Alert(
            timestamp=frame.timestamp,
            rule_id=rule_id,  # type: ignore[arg-type]
            severity=severity,
            message=message,
            episode_id=episode,
            zone=zone,
            track_id=detection.track_id if detection else None,
            frame_id=frame.frame_id,
            evidence=payload,  # type: ignore[arg-type]
        )

    def _band_state(
        self,
        rule_id: str,
        value: float,
        bands: Sequence[tuple[float, Severity]],
    ) -> Severity | None:
        """Graduated thresholds with hysteresis, for values where lower is worse.

        ``bands`` are ``(threshold, severity)`` pairs, e.g.
        ``[(20, "WARNING"), (10, "CRITICAL")]``. Returns the severity when
        ``value`` has just crossed into a band more severe than the last one
        reported for this rule, otherwise ``None``. Rising back above every
        threshold re-arms the rule, so a charging drone can warn again on the
        next descent.
        """
        if not bands:
            raise ValueError(f"{rule_id}: bands must not be empty")

        crossed = [(threshold, severity) for threshold, severity in bands if value < threshold]
        reached: Severity | None = min(crossed, key=lambda item: item[0])[1] if crossed else None
        previous = self._band.get(rule_id)

        if reached is None:
            self._band.pop(rule_id, None)
            return None

        if previous is not None and SEVERITY_ORDER[reached] <= SEVERITY_ORDER[previous]:
            return None

        self._band[rule_id] = reached
        if previous is not None:
            self._stats.escalated += 1
        return reached

    def _reset_band(self, rule_id: str) -> None:
        """Re-arm a graduated rule (used by binary checks such as altitude)."""
        self._band.pop(rule_id, None)

    def _is_night(self, ts: datetime) -> bool:
        """True when ``ts`` falls inside the configured night window.

        Evaluated in ``rules.night_window.tz`` and handles windows that wrap
        midnight (22:00-06:00). Shared by both night rules deliberately: if the
        two disagreed, one person could be "at night" for one rule and "by day"
        for the other.
        """
        window = self._cfg.night_window
        local = ts.astimezone(ZoneInfo(window.tz))
        clock = local.time()
        start = parse_clock(window.start)
        end = parse_clock(window.end)
        if start <= end:
            return start <= clock < end
        return clock >= start or clock < end

    # ------------------------------------------------------------------ #
    # Presence tracking and timing helpers
    # ------------------------------------------------------------------ #

    def _observe(self, frame: FrameRecord) -> None:
        """Record every (already confidence-gated) sighting, once per frame.

        This runs before any rule, so all rules agree on when a presence began.
        A track missing for longer than ``presence_gap_seconds`` starts a new
        presence; a shorter gap (an empty frame, a dropped detection) is
        bridged, so one person standing still is one episode, not several.
        """
        gap = self._cfg.presence_gap_seconds
        ts = frame.timestamp
        for det in frame.detections:
            key = (det.track_id, det.zone or frame.zone or "")
            presence = self._seen.get(key)
            if presence is None or (ts - presence.last).total_seconds() > gap:
                self._seen[key] = _Presence(first=ts, last=ts)
                continue
            presence.last = max(presence.last, ts)
            presence.first = min(presence.first, ts)

    def _first_seen(self, track_id: str, zone: str | None, ts: datetime) -> datetime:
        """Timestamp of the first sighting of the presence containing ``ts``.

        An unseen track, a timestamp before any recorded sighting, or a
        timestamp beyond ``presence_gap_seconds`` from the last sighting all
        mean "a new presence starting at ``ts``".
        """
        presence = self._seen.get((track_id, zone or ""))
        if presence is None or ts < presence.first:
            return ts
        if (ts - presence.last).total_seconds() > self._cfg.presence_gap_seconds:
            return ts
        return presence.first

    def _age_seconds(self, track_id: str, zone: str | None, ts: datetime) -> float:
        """Seconds this track has been continuously present in ``zone``."""
        if (track_id, zone or "") not in self._seen:
            return 0.0
        return max(0.0, (ts - self._first_seen(track_id, zone, ts)).total_seconds())

    def _absent_for(self, signature: str, ts: datetime) -> float | None:
        """Seconds since ``signature`` was last seen; ``None`` if never seen."""
        record = self._vehicles.get(signature)
        if record is None:
            return None
        return max(0.0, (ts - record.last).total_seconds())

    # ------------------------------------------------------------------ #
    # Rule decisions (core)
    # ------------------------------------------------------------------ #

    def _passes_confidence(self, det: Detection) -> bool:
        """True when the detection clears ``rules.min_confidence`` (>=)."""
        return det.confidence >= self._cfg.min_confidence

    def _night_evidence(self, frame: FrameRecord) -> dict[str, object]:
        window = self._cfg.night_window
        local = frame.timestamp.astimezone(ZoneInfo(window.tz))
        return {
            "local_time": local.strftime("%H:%M:%S"),
            "night_window": f"{window.start}-{window.end} {window.tz}",
        }

    def _check_night_person(self, frame: FrameRecord) -> list[Alert]:
        """WARNING for a person detected during the night window."""
        if not self._is_night(frame.timestamp):
            return []
        alerts: list[Alert] = []
        for det in frame.detections:
            if det.label != "person":
                continue
            alert = self._emit(
                rule_id="night_person",
                severity=self._cfg.night_person.severity,
                frame=frame,
                message=format_message(NIGHT_PERSON_MSG, frame, zone=det.zone),
                evidence=self._night_evidence(frame),
                detection=det,
            )
            if alert is not None:
                alerts.append(alert)
        return alerts

    def _check_loitering(self, frame: FrameRecord) -> list[Alert]:
        """A person in one zone for at least ``dwell_seconds`` (>=)."""
        cfg = self._cfg.loitering
        night = self._is_night(frame.timestamp)
        alerts: list[Alert] = []
        for det in frame.detections:
            if det.label != "person":
                continue
            zone = det.zone or frame.zone
            dwell = self._age_seconds(det.track_id, zone, frame.timestamp)
            if dwell < cfg.dwell_seconds:
                continue
            alert = self._emit(
                rule_id="loitering",
                severity=cfg.severity_night if night else cfg.severity_day,
                frame=frame,
                message=format_message(LOITERING_MSG, frame, zone=zone),
                evidence={
                    "measured_seconds": round(dwell, 1),
                    "threshold_seconds": cfg.dwell_seconds,
                },
                detection=det,
            )
            if alert is not None:
                alerts.append(alert)
        return alerts

    def _check_restricted_zone(self, frame: FrameRecord) -> list[Alert]:
        """A configured label inside a configured restricted zone."""
        cfg = self._cfg.restricted_zone_entry
        night = self._is_night(frame.timestamp)
        labels = {label.lower() for label in cfg.labels}
        alerts: list[Alert] = []
        for det in frame.detections:
            zone = det.zone or frame.zone
            if det.label.lower() not in labels or zone not in cfg.zones:
                continue
            alert = self._emit(
                rule_id="restricted_zone_entry",
                severity=cfg.severity_night if night else cfg.severity,
                frame=frame,
                message=format_message(
                    RESTRICTED_ZONE_MSG, frame, zone=zone, subject=det.subject()
                ),
                evidence={"zone": zone, "restricted_zones": ",".join(cfg.zones)},
                detection=det,
            )
            if alert is not None:
                alerts.append(alert)
        return alerts

    def _check_reentry(self, frame: FrameRecord) -> list[Alert]:
        """A vehicle signature returns, under a new track id, after an absence.

        Fires only when all of these hold: the vehicle was absent for at least
        ``absence_seconds`` (a brief dropout is not an exit), the absence was
        no longer than ``window_minutes``, and the track id is new (the same
        track reappearing is the same visit). Two vehicles with the same
        signature on site together never fire.
        """
        cfg = self._cfg.reentry
        ts = frame.timestamp
        vehicle_labels = {label.lower() for label in cfg.vehicle_labels}
        alerts: list[Alert] = []
        for det in frame.detections:
            if det.label.lower() not in vehicle_labels:
                continue
            signature = det.signature_key()
            absent = self._absent_for(signature, ts)
            record = self._vehicles.get(signature)
            if record is None:
                self._vehicles[signature] = _VehicleRecord(ts, ts, {det.track_id})
                continue

            returned = absent is not None and absent >= cfg.absence_seconds
            if returned and det.track_id not in record.tracks and absent <= cfg.window_minutes * 60:
                alert = self._emit(
                    rule_id="vehicle_reentry",
                    severity="WARNING",
                    frame=frame,
                    message=format_message(
                        REENTRY_MSG,
                        frame,
                        zone=det.zone,
                        subject=det.subject(),
                        first_hhmm=record.visit_first.astimezone(UTC).strftime("%H:%M"),
                    ),
                    evidence={
                        "absent_seconds": round(absent, 1),
                        "window_minutes": cfg.window_minutes,
                        "previous_track_ids": ",".join(sorted(record.tracks)),
                        "signature": signature,
                    },
                    detection=det,
                )
                if alert is not None:
                    alerts.append(alert)

            if returned:  # a new visit begins
                record.visit_first = ts
                record.tracks = {det.track_id}
            else:
                record.tracks.add(det.track_id)
            record.last = max(record.last, ts)
        return alerts

    # ------------------------------------------------------------------ #
    # Optional rules (deferred, disabled by default)
    # ------------------------------------------------------------------ #

    def _check_vehicle_blocking(self, frame: FrameRecord) -> list[Alert]:
        """Deferred: vehicle stationary in the gate beyond ``block_seconds``."""
        raise NotImplementedError(
            "vehicle_blocking_gate is deferred and disabled in config.yaml"
        )

    def _check_group_night(self, frame: FrameRecord) -> list[Alert]:
        """Deferred: a group of people at night in one zone."""
        raise NotImplementedError(
            "group_of_people_night is deferred and disabled in config.yaml"
        )