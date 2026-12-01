"""Human-readable log lines for observations and alerts.

Kept separate from the rules so the wording can be pinned by tests and reused
by the demo, the CLI and the report without three copies drifting apart.

Library code logs through :mod:`logging`; only the CLI prints.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .models import Alert, Detection, FrameRecord, human_zone

logger = logging.getLogger(__name__)

__all__ = ["format_event", "format_alert", "EventLogger"]


def format_event(frame: FrameRecord, detection: Detection) -> str:
    """``Blue Ford F150 spotted at garage, 00:12.``"""
    return (
        f"{detection.subject()} spotted at {human_zone(detection.zone or frame.zone)}, "
        f"{frame.hhmm}."
    )


def format_alert(alert: Alert) -> str:
    """``00:01 | CRITICAL | loitering | main gate | Person loitering at main gate, 00:01.``"""
    clock = alert.timestamp.strftime("%H:%M")
    return (
        f"{clock} | {alert.severity} | {alert.rule_id} | "
        f"{human_zone(alert.zone)} | {alert.message}"
    )


class EventLogger:
    """Append formatted lines to a file, and mirror them into ``logging``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text("", encoding="utf-8")

    def _write(self, line: str) -> str:
        logger.info(line)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return line

    def log_frame(self, frame: FrameRecord) -> list[str]:
        return [self._write(format_event(frame, det)) for det in frame.detections]

    def log_alert(self, alert: Alert) -> str:
        return self._write(format_alert(alert))
