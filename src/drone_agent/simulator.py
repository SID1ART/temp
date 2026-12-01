"""Deterministic patrol simulator.

Pure functions: no I/O, no wall clock, no unseeded randomness. Two calls with
the same config produce byte-identical frames, which is what makes the demo
re-recordable and the tests stable.

The scenario is data, not control flow: ``SCRIPT`` lists every object
appearance as a time range, and the generator asks "who is present at this
offset?" for each frame. Adding a story beat means adding one row.

Everything the rules need is scripted exactly once:

* the blue F150 arrives (23:56), leaves, and returns under a new track id
  (00:09) -- the re-entry case;
* a person dwells at the main gate for 130 s (00:00:20-00:02:30), crossing the
  45 s loitering threshold at 00:01:05;
* a 0.40-confidence person at the perimeter fence -- must be gated;
* a white delivery van passes once -- must not alert;
* a person briefly enters the dock (00:12) -- the restricted-zone case;
* battery falls 100 % -> 16 %, crossing 20 % at about 00:13:48;
* one frame with a 62 m altitude spike (00:06:00);
* a 40 s telemetry gap at 00:11:00, observed as a 45 s interval at 5 s
  frame spacing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import timedelta

from .config import AppConfig
from .models import Detection, FrameRecord

__all__ = ["ScriptedEvent", "SCRIPT", "generate_patrol", "ZONE_COORDS"]

# Base coordinates around a fictional property; only used for realism.
ZONE_COORDS: dict[str, tuple[float, float]] = {
    "main_gate": (51.50740, -0.12780),
    "garage": (51.50775, -0.12740),
    "driveway": (51.50755, -0.12760),
    "perimeter_fence": (51.50805, -0.12815),
    "dock": (51.50730, -0.12725),
}


@dataclass(frozen=True)
class ScriptedEvent:
    """One object's presence in one zone over a half-open time range.

    ``start_s``/``end_s`` are seconds from the patrol start. The range is
    ``[start_s, end_s)`` so two consecutive zones for the same track never
    overlap on the boundary frame.
    """

    start_s: float
    end_s: float
    track_id: str
    label: str
    zone: str
    attributes: dict[str, str] = field(default_factory=dict)
    confidence: str = "default"  # "default" | "low" (key into simulator.confidence)

    def active_at(self, offset_s: float) -> bool:
        return self.start_s <= offset_s < self.end_s

    def to_detection(self, cfg: AppConfig) -> Detection:
        confidence = (
            cfg.simulator.confidence.low
            if self.confidence == "low"
            else cfg.simulator.confidence.default
        )
        return Detection(
            track_id=self.track_id,
            label=self.label,
            zone=self.zone,
            confidence=confidence,
            attributes=dict(self.attributes),
        )


BLUE_F150 = {"color": "blue", "make": "ford f150"}
WHITE_VAN = {"color": "white", "make": "delivery van"}

# Seconds from 23:50:00. 25 minutes = 1500 s.
SCRIPT: tuple[ScriptedEvent, ...] = (
    # T1: enters the gate, parks at the garage, leaves at 00:03.
    ScriptedEvent(360, 390, "T1", "truck", "main_gate", BLUE_F150),
    ScriptedEvent(390, 780, "T1", "truck", "garage", BLUE_F150),
    # P1: dwells at the main gate for 130 s (00:00:20 -> 00:02:30).
    ScriptedEvent(620, 750, "P1", "person", "main_gate"),
    # P9: below the confidence gate, at a restricted zone (negative test).
    ScriptedEvent(880, 885, "P9", "person", "perimeter_fence", confidence="low"),
    # V2: white delivery van passes once (negative test).
    ScriptedEvent(1030, 1040, "V2", "van", "driveway", WHITE_VAN),
    # T7: the same F150 returns under a new track id (re-entry case).
    ScriptedEvent(1140, 1200, "T7", "truck", "main_gate", BLUE_F150),
    # P3: briefly enters the dock (restricted-zone case).
    ScriptedEvent(1320, 1345, "P3", "person", "dock"),
)


def _caption(frame_id: int, detections: list[Detection]) -> str:
    if not detections:
        return f"Frame {frame_id}: no objects detected."
    parts = ", ".join(f"{det.subject()} at {det.zone}" for det in detections)
    return f"Frame {frame_id}: {parts}."


def _battery_pct(cfg: AppConfig, offset_s: float) -> float:
    run_s = cfg.simulator.duration_min * 60
    start = cfg.simulator.battery.start_pct
    end = cfg.simulator.battery.end_pct
    return round(start + (end - start) * (offset_s / run_s), 2)


def _altitude_m(cfg: AppConfig, offset_s: float) -> float:
    spike = cfg.simulator.anomalies.altitude_spike
    if spike.at_s <= offset_s < spike.at_s + spike.frames * cfg.simulator.frame_interval_s:
        return spike.altitude_m
    return 30.0 + (offset_s % 7)


def _in_gap(cfg: AppConfig, offset_s: float) -> bool:
    gap = cfg.simulator.anomalies.telemetry_gap
    return gap.at_s <= offset_s < gap.at_s + gap.seconds


def generate_patrol(cfg: AppConfig) -> list[FrameRecord]:
    """Build the full patrol as a list of frames, then apply data anomalies."""
    sim = cfg.simulator
    step = sim.frame_interval_s
    run_s = sim.duration_min * 60
    rng = random.Random(sim.seed)

    frames: list[FrameRecord] = []
    offset = 0.0
    while offset <= run_s:
        if not _in_gap(cfg, offset):
            frame_id = int(offset // step) + 1
            detections = [
                event.to_detection(cfg) for event in SCRIPT if event.active_at(offset)
            ]
            if sim.anomalies.empty_every_n and frame_id % sim.anomalies.empty_every_n == 0:
                detections = []

            if detections:
                zone = detections[0].zone
            else:
                zone = sim.zones[(int(offset) // 60) % len(sim.zones)]
            base_lat, base_lon = ZONE_COORDS[zone]
            frames.append(
                FrameRecord(
                    frame_id=frame_id,
                    timestamp=sim.start + timedelta(seconds=offset),
                    zone=zone,
                    lat=round(base_lat + rng.uniform(-1e-5, 1e-5), 6),
                    lon=round(base_lon + rng.uniform(-1e-5, 1e-5), 6),
                    altitude_m=_altitude_m(cfg, offset),
                    battery_pct=_battery_pct(cfg, offset),
                    caption=_caption(frame_id, detections),
                    source="sim",
                    detections=detections,
                )
            )
        offset += step

    # A duplicate record: same frame_id, same content, appended out of place.
    if sim.anomalies.duplicate and len(frames) > 42:
        frames.append(frames[41])

    # One adjacent pair swapped: exercises ingest's re-sort without corrupting
    # the frame stream itself.
    if sim.anomalies.out_of_order and len(frames) > 101:
        frames[100], frames[101] = frames[101], frames[100]

    return frames
