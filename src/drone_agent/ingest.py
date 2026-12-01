"""Ingest: normalise, de-duplicate, persist, evaluate rules, segment visits.

Order matters and is deliberate:

1. sort by ``(timestamp, frame_id)`` so every temporal rule sees monotonic time;
2. drop duplicate frame ids (both inside the batch and against the database),
   which makes re-running an ingest idempotent;
3. insert frames and objects in one transaction;
4. feed the rule engine and the health monitor;
5. segment the object stream into visits, which are records rather than alerts.

The rule engine is called through its public ``process`` interface only. It is
author-owned, and its stubs raise ``NotImplementedError`` until implemented, so
ingest tolerates that by default and records ``report.rules_status``; the CLI
turns that into a visible warning panel. ``strict_rules=True`` re-raises for
callers that want a hard failure.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import AppConfig
from .db import insert_alerts, insert_frames, insert_visits, set_meta
from .health import HealthMonitor
from .models import Alert, FrameRecord, IngestReport, RuleStats, VisitRecord
from .rules import RuleEngine

logger = logging.getLogger(__name__)

__all__ = [
    "RULES_OK",
    "RULES_NOT_IMPLEMENTED",
    "ingest_frames",
    "read_frames",
    "segment_visits",
]

RULES_OK = "ok"
RULES_NOT_IMPLEMENTED = "not_implemented"


def read_frames(path: str | Path) -> list[FrameRecord]:
    """Load a simulated patrol JSON file into validated frame models."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON array of frames")
    return [FrameRecord.model_validate(item) for item in payload]


@dataclass
class _VisitBuilder:
    signature: str
    label: str
    color: str
    make: str
    zone_first: str | None
    zone_last: str | None
    start_ts: datetime
    end_ts: datetime
    frame_ids: set[int] = field(default_factory=set)
    detection_count: int = 0

    def touch(self, frame: FrameRecord, zone: str | None) -> None:
        self.end_ts = frame.timestamp
        self.zone_last = zone
        self.frame_ids.add(frame.frame_id)
        self.detection_count += 1

    def build(self) -> VisitRecord:
        return VisitRecord(
            signature=self.signature,
            label=self.label,
            color=self.color,
            make=self.make,
            zone_first=self.zone_first,
            zone_last=self.zone_last,
            start_ts=self.start_ts,
            end_ts=self.end_ts,
            frame_count=len(self.frame_ids),
            detection_count=self.detection_count,
        )


def segment_visits(
    frames: Iterable[FrameRecord],
    absence_seconds: float,
) -> list[VisitRecord]:
    """Group detections into visits: one continuous presence per signature.

    A gap longer than ``absence_seconds`` closes the visit and the next
    sighting opens a new one, which is exactly what makes "the blue F150
    entered twice today" a count rather than a judgement call.
    """
    open_visits: dict[str, _VisitBuilder] = {}
    closed: list[VisitRecord] = []

    for frame in sorted(frames, key=lambda item: (item.timestamp, item.frame_id)):
        for det in frame.detections:
            key = det.signature_key()
            zone = det.zone or frame.zone
            current = open_visits.get(key)
            if current is not None:
                gap = (frame.timestamp - current.end_ts).total_seconds()
                if gap > absence_seconds:
                    closed.append(current.build())
                    current = None
            if current is None:
                current = _VisitBuilder(
                    signature=key,
                    label=det.label,
                    color=det.attributes.get("color", ""),
                    make=det.attributes.get("make", ""),
                    zone_first=zone,
                    zone_last=zone,
                    start_ts=frame.timestamp,
                    end_ts=frame.timestamp,
                )
                open_visits[key] = current
            current.touch(frame, zone)

    closed.extend(builder.build() for builder in open_visits.values())
    return sorted(closed, key=lambda visit: (visit.start_ts, visit.signature))


def _count_out_of_order(frames: Iterable[FrameRecord]) -> int:
    """Count first-occurrence arrivals that arrive after a later frame.

    Comparing positions against the sorted list would report every element
    shifted by one when a single early frame (e.g. a duplicate appended at the
    end) moves. This counts actual inversion arrivals instead, and ignores
    duplicate ids because ``duplicates_skipped`` already owns those.
    """
    seen_ids: set[int] = set()
    high_water: tuple[datetime, int] | None = None
    count = 0
    for frame in frames:
        if frame.frame_id in seen_ids:
            continue
        seen_ids.add(frame.frame_id)
        key = (frame.timestamp, frame.frame_id)
        if high_water is not None and key < high_water:
            count += 1
        else:
            high_water = key
    return count


def ingest_frames(
    frames: Iterable[FrameRecord],
    conn,
    cfg: AppConfig,
    *,
    engine: RuleEngine | None = None,
    health: HealthMonitor | None = None,
    strict_rules: bool = False,
) -> IngestReport:
    """Persist frames, evaluate rules and record visits. Returns a report."""
    report = IngestReport()
    incoming = list(frames)
    report.frames_read = len(incoming)

    ordered = sorted(incoming, key=lambda item: (item.timestamp, item.frame_id))
    report.reordered = _count_out_of_order(incoming)

    seen: set[int] = set()
    unique: list[FrameRecord] = []
    for frame in ordered:
        if frame.frame_id in seen:
            report.duplicates_skipped += 1
            continue
        seen.add(frame.frame_id)
        unique.append(frame)

    existing = {
        int(row["frame_id"]) for row in conn.execute("SELECT frame_id FROM frames").fetchall()
    }
    if existing:
        kept = [frame for frame in unique if frame.frame_id not in existing]
        report.duplicates_skipped += len(unique) - len(kept)
        unique = kept

    report.frames_inserted, report.detections_inserted = insert_frames(conn, unique)

    engine = engine if engine is not None else RuleEngine(cfg.rules)
    health = health if health is not None else HealthMonitor(cfg.rules)

    alerts: list[Alert] = []
    status = RULES_OK
    for frame in unique:
        if status == RULES_OK:
            try:
                alerts.extend(engine.process(frame))
            except NotImplementedError as exc:
                if strict_rules:
                    raise
                status = RULES_NOT_IMPLEMENTED
                logger.warning(
                    "rule engine stubs are not implemented yet; continuing with "
                    "health rules only (%s)", exc,
                )
        alerts.extend(health.check(frame))

    if status == RULES_OK:
        alerts.extend(engine.flush())

    insert_alerts(conn, alerts)
    report.alerts = alerts
    report.rules_status = status

    stats = getattr(engine, "stats", None)
    if isinstance(stats, RuleStats):
        report.rule_stats = stats
        report.detections_gated = stats.gated_low_confidence

    visits = segment_visits(unique, cfg.visits.absence_seconds)
    report.visits_recorded = insert_visits(conn, visits)

    if unique:
        set_meta(conn, "patrol_start", min(frame.timestamp for frame in unique).isoformat())

    return report
