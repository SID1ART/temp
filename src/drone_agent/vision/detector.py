"""Detection, ByteTrack tracking, zone membership and dwell events.

This module is the Phase 3b bridge between decoded frames and the project's
observation model. It deliberately does **not** decide whether an alert fires:
it measures what is in the frame, which zone it is in and how long it has been
there. The rule engine remains the only place where security decisions are
made.

Responsibilities, in order:

1. run YOLO on every tracked frame and let Ultralytics' ByteTrack assign ids;
2. test each tracked box against the configured zone polygons with
   ``supervision.PolygonZone``;
3. read confirmed dwell from ``PolygonZone.time_in_zone``;
4. measure the dominant colour of the box crop;
5. emit the three captioning events the rest of Phase 3 consumes:
   ``new_track``, ``zone_entry`` and ``dwell_threshold``.

Everything tunable comes from ``cfg.vision``. The only conventions here are the
event vocabulary, the ``V`` prefix on video track ids and the deterministic
ordering used to make runs reproducible.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import supervision as sv

from ..config import AppConfig
from ..models import Detection, normalise_text
from .attributes import dominant_color
from .captioner import configure_torch_threads
from .sampler import SampledFrame

logger = logging.getLogger(__name__)

__all__ = [
    "Detector",
    "DetectorStats",
    "FrameDetections",
    "TrackedObject",
    "VisionEvent",
    "configure_ultralytics_threads",
]

EventKind = Literal["new_track", "zone_entry", "dwell_threshold"]

_EVENT_ORDER: dict[str, int] = {
    "new_track": 0,
    "zone_entry": 1,
    "dwell_threshold": 2,
}

#: Config anchor name -> supervision anchor. The config validates the names.
_POSITION_BY_NAME: dict[str, sv.Position] = {
    "bottom_center": sv.Position.BOTTOM_CENTER,
    "bottom_left": sv.Position.BOTTOM_LEFT,
    "bottom_right": sv.Position.BOTTOM_RIGHT,
    "top_left": sv.Position.TOP_LEFT,
    "top_center": sv.Position.TOP_CENTER,
    "top_right": sv.Position.TOP_RIGHT,
    "center": sv.Position.CENTER,
    "center_left": sv.Position.CENTER_LEFT,
    "center_right": sv.Position.CENTER_RIGHT,
}


@dataclass(frozen=True)
class TrackedObject:
    """One tracked object in one frame, with its measured attributes.

    ``track_id`` is ByteTrack's integer id. ``xyxy`` is in source-frame pixels.
    ``color`` is the dominant colour of the central box crop, or ``None`` when
    the crop has no usable pixels. ``zones`` holds only zones whose entry has
    been confirmed by supervision; ``dwell_s`` holds the matching seconds.
    """

    track_id: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    color: str | None
    zones: tuple[str, ...]
    dwell_s: dict[str, float]

    def to_detection(self, attributes: Mapping[str, str] | None = None) -> Detection:
        """Convert to the project's frozen :class:`Detection`.

        Video track ids are prefixed with ``V`` so they cannot collide with the
        simulator's ``T1`` / ``P1`` ids if both sources share one database. The
        pixel-derived colour wins over anything a caption might later supply;
        make and type are expected to arrive through ``attributes``.
        """
        merged = {key: value for key, value in (attributes or {}).items() if value}
        if self.color:
            merged["color"] = self.color
        return Detection(
            track_id=f"V{self.track_id}",
            label=self.label,
            attributes=merged,
            confidence=float(min(max(self.confidence, 0.0), 1.0)),
            zone=self.zones[0] if self.zones else None,
        )


@dataclass(frozen=True)
class VisionEvent:
    """One captioning-relevant event, tied to a frame timestamp.

    ``zone`` is ``None`` for ``new_track``; ``dwell_s`` is set for
    ``zone_entry`` and ``dwell_threshold``. These are *caption triggers*, not
    alerts. The loitering rule computes its own dwell from the detections.
    """

    kind: EventKind
    timestamp_s: float
    track_id: int
    label: str
    zone: str | None = None
    dwell_s: float | None = None


@dataclass(frozen=True)
class FrameDetections:
    """Everything one tracked frame contributes to the pipeline."""

    index: int
    timestamp_s: float
    motion: bool
    is_baseline: bool
    objects: tuple[TrackedObject, ...]
    events: tuple[VisionEvent, ...]
    untracked: int


@dataclass
class DetectorStats:
    """Counters for the §18.3 gating output and the smoke script."""

    frames: int = 0
    detections: int = 0
    untracked: int = 0
    tracks: int = 0
    new_tracks: int = 0
    zone_entries: int = 0
    dwell_events: int = 0

    def summary(self) -> str:
        """One-line breakdown for logs and the CLI."""
        return (
            f"frames={self.frames} detections={self.detections} "
            f"untracked={self.untracked} tracks={self.tracks} "
            f"new={self.new_tracks} zone_entries={self.zone_entries} "
            f"dwell={self.dwell_events}"
        )


def configure_ultralytics_threads(requested: int) -> int:
    """Align Ultralytics' own thread budget with the configured one.

    ``ultralytics.utils.torch_utils.select_device`` calls
    ``torch.set_num_threads(cpu_threads(NUM_THREADS))`` whenever the device
    is CPU, and ``NUM_THREADS`` defaults to ``min(8, cpu_count() - 1)`` -
    8 on this 16-core machine. Left alone, the detector silently shrinks
    the thread budget after every inference, so the caption that follows
    would run with a different budget than
    ``scripts/compare_captioners.py`` measures.

    The constant is patched where it is defined and where
    ``torch_utils`` imported it by value, and the patch happens **before**
    any parallel work has started: ``torch.set_num_threads`` is documented
    as unsafe once threads are running, and calling it between the
    detection and the caption made a caption take half an hour instead of
    23 seconds.

    The ``OMP_NUM_THREADS``/``MKL_NUM_THREADS`` environment variables are
    cleared as well. Ultralytics sets ``OMP_NUM_THREADS=1`` when it is
    imported, and the comparison script clears the same variables for its
    worker, so dropping them here keeps the two measurements comparable.

    Returns:
        The effective torch intra-op thread count.
    """
    if requested <= 0:
        return 0
    try:
        import ultralytics.utils
        import ultralytics.utils.torch_utils
    except ImportError:  # pragma: no cover - ultralytics is a vision dependency
        return 0
    ultralytics.utils.NUM_THREADS = requested
    ultralytics.utils.torch_utils.NUM_THREADS = requested
    os.environ.pop("OMP_NUM_THREADS", None)
    os.environ.pop("MKL_NUM_THREADS", None)
    return configure_torch_threads(requested)


class Detector:
    """YOLO + ByteTrack + zone dwell for one video stream.

    Use one instance per video. ByteTrack state lives inside the Ultralytics
    model, so reusing an instance on a second file would mix tracker ids. The
    model is loaded lazily on first construction unless one is injected, which
    is what lets the tests run offline with a fake result object.

    Parameters:
        cfg: the resolved application config.
        model: optional pre-built model with Ultralytics' ``track``/``names``
            interface. Tests inject a fake; production leaves it ``None``.

    Raises:
        ValueError: a configured class name is not in the model's names, or a
            later frame changes resolution mid-stream.
        RuntimeError: :meth:`process` is called after :meth:`close`.
    """

    def __init__(self, cfg: AppConfig, model: Any | None = None) -> None:
        self._cfg = cfg
        self._vision = cfg.vision
        self._detector_cfg = cfg.vision.detector
        self._dwell_threshold = (
            self._vision.captioner.dwell_threshold_s
            if self._vision.captioner.dwell_threshold_s is not None
            else cfg.rules.loitering.dwell_seconds
        )
        self._zone_order = {name: i for i, name in enumerate(self._vision.zones)}

        self._model = model if model is not None else self._load_model()
        self._names = self._model_names(self._model)
        self._class_ids = self._resolve_class_ids()

        self._zones: dict[str, sv.PolygonZone] | None = None
        self._frame_size: tuple[int, int] | None = None
        self._known_tracks: set[int] = set()
        # Last confirmed dwell per (track, zone). Kept across short absences so
        # a one-frame miss does not look like a re-entry.
        self._last_dwell: dict[tuple[int, str], float] = {}
        self._dwell_emitted: set[tuple[int, str]] = set()
        self._closed = False
        self.stats = DetectorStats()

        self._warn_missing_rule_zones()
        logger.info(
            "detector ready: %s, classes=%s, conf=%.2f, zones=%s",
            self._detector_cfg.weights,
            self._detector_cfg.classes,
            self._detector_cfg.conf,
            list(self._vision.zones),
        )

    # -- construction helpers ---------------------------------------------- #

    def _load_model(self) -> Any:
        """Import Ultralytics lazily and load the configured weights."""
        from ultralytics import YOLO

        weights = Path(self._detector_cfg.weights)
        if weights.is_file():
            return YOLO(str(weights))

        # A weights file cached under data/models/ wins over a fresh download.
        cached = Path(self._cfg.paths.data_dir) / "models" / weights.name
        if cached.is_file():
            return YOLO(str(cached))
        return YOLO(self._detector_cfg.weights)

    @staticmethod
    def _model_names(model: Any) -> dict[int, str]:
        """Normalise Ultralytics' ``names`` mapping to ``{id: name}``."""
        raw = getattr(model, "names", {})
        if isinstance(raw, Mapping):
            return {int(key): str(value) for key, value in raw.items()}
        return {index: str(value) for index, value in enumerate(raw)}

    def _resolve_class_ids(self) -> list[int]:
        """Map configured class names to the model's numeric class ids."""
        by_name: dict[str, int] = {}
        for class_id, name in self._names.items():
            by_name.setdefault(normalise_text(name), class_id)

        missing = [
            name
            for name in self._detector_cfg.classes
            if normalise_text(name) not in by_name
        ]
        if missing:
            raise ValueError(
                "vision.detector.classes not in model names: "
                + ", ".join(sorted(missing))
            )
        return sorted({by_name[normalise_text(name)] for name in self._detector_cfg.classes})

    def _warn_missing_rule_zones(self) -> None:
        """Warn when a zone named by the rules is absent from ``vision.zones``."""
        rule_zones = set(self._cfg.rules.restricted_zone_entry.zones)
        rule_zones.add(self._cfg.rules.optional.vehicle_blocking_gate.zone)
        missing = sorted(rule_zones - set(self._vision.zones))
        if missing:
            logger.warning(
                "vision.zones is missing rule zone(s): %s; those rules cannot "
                "match video detections",
                ", ".join(missing),
            )

    # -- per-frame API ------------------------------------------------------ #

    def process(self, frame: SampledFrame) -> FrameDetections:
        """Detect, track, zone and attribute one already-sampled frame."""
        if self._closed:
            raise RuntimeError("Detector.process() called after close()")
        if self._zones is None:
            self._build_zones(frame.image.shape)
        elif frame.image.shape[:2] != self._frame_size:
            raise ValueError(
                "frame resolution changed mid-stream: "
                f"{self._frame_size} -> {frame.image.shape[:2]}"
            )

        detections, untracked = self._infer(frame.image)
        objects, events = self._analyse(frame, detections)

        self.stats.frames += 1
        self.stats.detections += len(objects)
        self.stats.untracked += untracked
        self.stats.tracks = len(self._known_tracks)

        return FrameDetections(
            index=frame.index,
            timestamp_s=frame.timestamp_s,
            motion=frame.motion,
            is_baseline=frame.is_baseline,
            objects=objects,
            events=events,
            untracked=untracked,
        )

    def _build_zones(self, shape: tuple[int, ...]) -> None:
        """Scale normalised polygons to this frame and build supervision zones."""
        height, width = shape[:2]
        anchors = tuple(
            _POSITION_BY_NAME[name] for name in self._vision.zone_anchors
        )
        zones: dict[str, sv.PolygonZone] = {}
        for name, polygon in self._vision.zones.items():
            points = np.array(
                [[x * width, y * height] for x, y in polygon], dtype=float
            )
            points = np.rint(points).astype(np.int64)
            zones[name] = sv.PolygonZone(
                polygon=points,
                triggering_anchors=anchors,
                minimum_crossing_threshold=self._vision.zone_min_crossing,
                max_absent_frames=self._vision.zone_max_absent_frames,
            )
        self._zones = zones
        self._frame_size = (height, width)

    def _infer(self, image: np.ndarray) -> tuple[sv.Detections, int]:
        """Run YOLO/ByteTrack and keep only boxes that carry a tracker id."""
        results = self._model.track(
            source=image,
            persist=True,
            tracker=self._detector_cfg.tracker,
            conf=self._detector_cfg.conf,
            iou=self._detector_cfg.iou,
            classes=self._class_ids,
            imgsz=self._detector_cfg.imgsz,
            device=self._detector_cfg.device,
            verbose=False,
        )
        result = results[0] if isinstance(results, (list, tuple)) else results
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return _empty_detections(), 0

        xyxy = _to_numpy(getattr(boxes, "xyxy", None))
        if xyxy is None or len(xyxy) == 0:
            return _empty_detections(), 0
        xyxy = xyxy.reshape(-1, 4)

        confidence = _to_numpy(getattr(boxes, "conf", None))
        class_id = _to_numpy(getattr(boxes, "cls", None))
        tracker = _to_numpy(getattr(boxes, "id", None))

        confidence = (
            confidence.reshape(-1).astype(float)
            if confidence is not None
            else np.ones(len(xyxy), dtype=float)
        )
        class_id = (
            class_id.reshape(-1).astype(int)
            if class_id is not None
            else np.zeros(len(xyxy), dtype=int)
        )
        tracker_ids = _tracker_ids(tracker, len(xyxy))

        kept = [i for i, track_id in enumerate(tracker_ids) if track_id is not None]
        untracked = len(xyxy) - len(kept)
        if not kept:
            return _empty_detections(), untracked

        detections = sv.Detections(
            xyxy=xyxy[kept].astype(float),
            confidence=confidence[kept],
            class_id=class_id[kept],
            tracker_id=np.array([tracker_ids[i] for i in kept], dtype=int),
        )
        return detections, untracked

    def _analyse(
        self,
        frame: SampledFrame,
        detections: sv.Detections,
    ) -> tuple[tuple[TrackedObject, ...], tuple[VisionEvent, ...]]:
        """Build objects, dwell readings and captioning events for one frame."""
        if self._zones is None:
            return (), ()

        tracker_ids = [int(value) for value in np.asarray(detections.tracker_id)]
        dwell_by_track: dict[int, dict[str, float]] = {
            track_id: {} for track_id in tracker_ids
        }
        # Trigger every zone on every frame, including empty ones: supervision
        # advances its absence counter from these calls, so skipping an empty
        # frame would stop max_absent_frames from ever expiring a lost track.
        for name, zone in self._zones.items():
            zone.trigger(detections, timestamp=frame.timestamp_s)
            if not tracker_ids:
                continue
            dwell = zone.time_in_zone(detections)
            for index, track_id in enumerate(tracker_ids):
                seconds = float(dwell[index])
                if np.isfinite(seconds):
                    dwell_by_track[track_id][name] = seconds

        if not tracker_ids:
            return (), ()

        objects: list[TrackedObject] = []
        for index, track_id in enumerate(tracker_ids):
            zones = tuple(
                name for name in self._vision.zones if name in dwell_by_track[track_id]
            )
            objects.append(
                TrackedObject(
                    track_id=track_id,
                    label=normalise_text(self._names.get(int(detections.class_id[index]), "")),
                    confidence=float(detections.confidence[index]),
                    xyxy=tuple(float(value) for value in detections.xyxy[index]),
                    color=self._colour(frame.image, detections.xyxy[index]),
                    zones=zones,
                    dwell_s={name: dwell_by_track[track_id][name] for name in zones},
                )
            )
        objects.sort(key=lambda obj: obj.track_id)

        new_ids = sorted(track_id for track_id in tracker_ids if track_id not in self._known_tracks)
        events = self._events(objects, new_ids, frame.timestamp_s)
        self._known_tracks.update(new_ids)
        return tuple(objects), events

    def _events(
        self,
        objects: list[TrackedObject],
        new_ids: list[int],
        timestamp_s: float,
    ) -> tuple[VisionEvent, ...]:
        """Emit new-track, zone-entry and dwell events in a stable order."""
        new_set = set(new_ids)
        events: list[VisionEvent] = [
            VisionEvent(
                kind="new_track",
                timestamp_s=timestamp_s,
                track_id=track_id,
                label=next(obj.label for obj in objects if obj.track_id == track_id),
            )
            for track_id in new_ids
        ]

        for obj in objects:
            is_new = obj.track_id in new_set
            for zone in obj.zones:
                key = (obj.track_id, zone)
                seconds = obj.dwell_s[zone]
                previous = self._last_dwell.get(key)

                # A new track is already covered by new_track. A known track
                # enters when the zone first appears or when dwell resets, which
                # is how a confirmed exit and a long absence both show up.
                if not is_new and (previous is None or seconds + 1e-9 < previous):
                    events.append(
                        VisionEvent(
                            kind="zone_entry",
                            timestamp_s=timestamp_s,
                            track_id=obj.track_id,
                            label=obj.label,
                            zone=zone,
                            dwell_s=seconds,
                        )
                    )

                if previous is not None and seconds + 1e-9 < previous:
                    self._dwell_emitted.discard(key)
                if seconds >= self._dwell_threshold and key not in self._dwell_emitted:
                    events.append(
                        VisionEvent(
                            kind="dwell_threshold",
                            timestamp_s=timestamp_s,
                            track_id=obj.track_id,
                            label=obj.label,
                            zone=zone,
                            dwell_s=seconds,
                        )
                    )
                    self._dwell_emitted.add(key)
                self._last_dwell[key] = seconds

        events.sort(
            key=lambda event: (
                event.track_id,
                _EVENT_ORDER[event.kind],
                self._zone_order.get(event.zone or "", len(self._zone_order)),
                event.zone or "",
            )
        )
        self.stats.new_tracks += len(new_ids)
        self.stats.zone_entries += sum(1 for event in events if event.kind == "zone_entry")
        self.stats.dwell_events += sum(
            1 for event in events if event.kind == "dwell_threshold"
        )
        return tuple(events)

    def _colour(self, image: np.ndarray, xyxy: np.ndarray) -> str | None:
        """Measure the dominant colour of the clipped box crop."""
        height, width = image.shape[:2]
        x1 = max(0, min(width - 1, int(round(float(xyxy[0])))))
        y1 = max(0, min(height - 1, int(round(float(xyxy[1])))))
        x2 = max(0, min(width, int(round(float(xyxy[2])))))
        y2 = max(0, min(height, int(round(float(xyxy[3])))))
        if x2 <= x1 or y2 <= y1:
            return None

        attrs = self._vision.attributes
        crop = np.ascontiguousarray(image[y1:y2, x1:x2])
        return dominant_color(
            crop,
            min_saturation=attrs.min_saturation,
            central_fraction=attrs.central_fraction,
            black_max_value=attrs.black_max_value,
            white_min_value=attrs.white_min_value,
        )

    # -- lifecycle ---------------------------------------------------------- #

    def close(self) -> None:
        """Drop the model reference. Safe to call more than once."""
        self._closed = True
        self._model = None

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Small conversion helpers
# --------------------------------------------------------------------------- #


def _to_numpy(value: Any) -> np.ndarray | None:
    """Convert a torch tensor, list or array to ``numpy`` without importing torch."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _tracker_ids(raw: np.ndarray | None, count: int) -> list[int | None]:
    """Turn ByteTrack's id array into ints, keeping missing ids as ``None``."""
    if raw is None:
        return [None] * count
    ids: list[int | None] = []
    for value in raw.reshape(-1):
        if value is None:
            ids.append(None)
            continue
        number = float(value)
        ids.append(int(number) if np.isfinite(number) else None)
    if len(ids) < count:
        ids.extend([None] * (count - len(ids)))
    return ids[:count]


def _empty_detections() -> sv.Detections:
    """An empty ``sv.Detections`` with all four arrays present."""
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=float),
        confidence=np.zeros((0,), dtype=float),
        class_id=np.zeros((0,), dtype=int),
        tracker_id=np.zeros((0,), dtype=int),
    )
