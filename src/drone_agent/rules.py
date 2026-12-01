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
    # Author-owned: timing helpers
    # ------------------------------------------------------------------ #

    def _first_seen(self, track_id: str, zone: str | None, ts: datetime) -> datetime:
        """Return the timestamp of the first sighting of ``(track_id, zone)``.

        Contract:
        * look at sightings at or before ``ts`` only;
        * one continuous presence, not the object's lifetime across visits --
          if the same track id disappears for longer than the absence window
          and comes back, that is a new episode;
        * must be deterministic for a replayed stream.
        """
        # TODO(user): track first-sighting timestamps per (track_id, zone).
        raise NotImplementedError("RuleEngine._first_seen is author-owned (see docstring)")

    def _age_seconds(self, track_id: str, zone: str | None, ts: datetime) -> float:
        """Seconds this track id has been continuously present in ``zone``.

        Contract: ``(ts - first_seen).total_seconds()`` for the current
        episode, never negative, and 0.0 for an unseen track.
        """
        # TODO(user): measure dwell time for the current episode.
        raise NotImplementedError("RuleEngine._age_seconds is author-owned (see docstring)")

    def _absent_for(self, signature: str, ts: datetime) -> float | None:
        """Seconds since ``signature`` was last seen, or None if never seen.

        Contract: the signature is ``Detection.signature_key()``. "Never seen"
        and "seen right now" must be distinguishable, so the return type is
        optional rather than a sentinel number.
        """
        # TODO(user): measure absence in seconds per vehicle signature.
        raise NotImplementedError("RuleEngine._absent_for is author-owned (see docstring)")

    # ------------------------------------------------------------------ #
    # Author-owned: rule decisions (core)
    # ------------------------------------------------------------------ #

    def _passes_confidence(self, det: Detection) -> bool:
        """True when the detection clears ``rules.min_confidence``.

        Contract: a strict comparison against the configured threshold; the
        engine counts everything rejected here as gated, so this must be a
        pure predicate with no side effects.
        """
        # TODO(user): compare detection confidence with rules.min_confidence.
        raise NotImplementedError(
            "RuleEngine._passes_confidence is author-owned (see docstring)"
        )

    def _check_night_person(self, frame: FrameRecord) -> list[Alert]:
        """Alert on a person during the night window.

        Contract: at most one WARNING per person episode (``_emit`` enforces
        the cooldown), message ``NIGHT_PERSON_MSG``, evidence carrying the
        local clock time and the configured window.
        """
        # TODO(user): decide when a person at night raises a WARNING.
        raise NotImplementedError("RuleEngine._check_night_person is author-owned")

    def _check_loitering(self, frame: FrameRecord) -> list[Alert]:
        """Alert when a person stays in one zone beyond ``dwell_seconds``.

        Contract: CRITICAL at night and WARNING by day, message
        ``LOITERING_MSG``, evidence carrying ``measured_seconds`` and
        ``threshold_seconds``. Shares the episode id with ``night_person`` for
        the same person, so the two rows read as one escalation.
        """
        # TODO(user): decide when dwell crosses rules.loitering.dwell_seconds.
        raise NotImplementedError("RuleEngine._check_loitering is author-owned")

    def _check_restricted_zone(self, frame: FrameRecord) -> list[Alert]:
        """Alert when a configured label enters a configured restricted zone.

        Contract: fire once per episode entry, message ``RESTRICTED_ZONE_MSG``
        with ``subject`` from ``Detection.subject()``; severity from
        ``severity`` by day and ``severity_night`` at night.
        """
        # TODO(user): decide when a label enters a restricted zone.
        raise NotImplementedError("RuleEngine._check_restricted_zone is author-owned")

    def _check_reentry(self, frame: FrameRecord) -> list[Alert]:
        """Alert when a vehicle signature returns after a real absence.

        Contract: only vehicles; absence measured in seconds via
        ``_absent_for`` and compared with ``absence_seconds``; the return must
        fall within ``window_minutes``; message ``REENTRY_MSG`` with
        ``first_hhmm`` from the earlier sighting. A different vehicle must not
        fire even if it occupies the same zone.
        """
        # TODO(user): decide when a returning vehicle signature is a re-entry.
        raise NotImplementedError("RuleEngine._check_reentry is author-owned")

    # ------------------------------------------------------------------ #
    # Author-owned: optional rules (deferred, disabled by default)
    # ------------------------------------------------------------------ #

    def _check_vehicle_blocking(self, frame: FrameRecord) -> list[Alert]:
        """Deferred: vehicle stationary in the gate beyond ``block_seconds``.

        Contract: only runs when ``rules.optional.vehicle_blocking_gate.enabled``;
        message ``VEHICLE_BLOCKING_MSG``.
        """
        # TODO(user): deferred rule: vehicle stationary in the gate.
        raise NotImplementedError(
            "vehicle_blocking_gate is deferred and disabled in config.yaml"
        )

    def _check_group_night(self, frame: FrameRecord) -> list[Alert]:
        """Deferred: a group of people at night in one zone.

        Contract: only runs when ``rules.optional.group_of_people_night.enabled``;
        message ``GROUP_NIGHT_MSG`` with the group size.
        """
        # TODO(user): deferred rule: group of people at night.
        raise NotImplementedError(
            "group_of_people_night is deferred and disabled in config.yaml"
        )
