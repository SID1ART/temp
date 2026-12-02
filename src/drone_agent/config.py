"""Configuration loading, validation and CLI time parsing.

Rule: no tunable value is hardcoded anywhere else in the package. Every
threshold, window, limit and path comes from ``config.yaml`` through this
module, so a reviewer can audit the system's behaviour in one file.

Two behaviours worth knowing about:

* ``--from`` / ``--to`` accept full ISO-8601 timestamps or time-only values
  (``HH:MM[:SS]``). A time-only value earlier than the patrol's clock start
  rolls forward one day, so on a patrol that begins at 23:50 the value
  ``00:00`` means the next calendar day, not eight hours before the patrol.
* ``LLM_*`` environment variables override the YAML so no key ever lives in
  the repo. The resolved key is excluded from reprs and never logged.
* A ``.env`` file next to the config file is read for those same keys, so
  secrets can be kept out of version control on every platform. Real
  environment variables always win over the file.
* ``config.yaml`` is found in the source tree first and in the working
  directory second, so an editable install and a wheel install both work.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .models import EmbeddingBackend, Severity, UtcDatetime

__all__ = [
    "AppConfig",
    "ConfigError",
    "DEFAULT_CONFIG_PATH",
    "VisionConfig",
    "load_config",
    "parse_clock",
    "parse_time_value",
    "parse_time_window",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ConfigError(ValueError):
    """Raised when config.yaml is missing, malformed or internally inconsistent."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# Clock helpers
# --------------------------------------------------------------------------- #

_CLOCK_RE = re.compile(r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?$")


def parse_clock(value: str) -> time:
    """Parse ``HH:MM`` or ``HH:MM:SS`` into a :class:`datetime.time`."""
    match = _CLOCK_RE.match(value.strip())
    if not match:
        raise ConfigError(f"invalid clock value {value!r}: expected HH:MM or HH:MM:SS")
    hour, minute = int(match["hour"]), int(match["minute"])
    second = int(match["second"] or 0)
    if not (0 <= hour < 24 and 0 <= minute < 60 and 0 <= second < 60):
        raise ConfigError(f"clock value {value!r} is out of range")
    return time(hour=hour, minute=minute, second=second)


def parse_time_value(
    raw: str,
    *,
    patrol_start: datetime,
    on_date: date | None = None,
) -> datetime:
    """Resolve a CLI time string to a timezone-aware UTC datetime.

    Full ISO-8601 input is honoured as-is (a naive value is rejected). A
    time-only value is attached to ``on_date`` when given, otherwise to the
    patrol's date and then rolled forward one day if it precedes the patrol
    start. That roll is what makes ``00:00`` correct for a 23:50 patrol.
    """
    if patrol_start.tzinfo is None:
        raise ConfigError("patrol_start must be timezone-aware UTC")

    text = raw.strip()
    match = _CLOCK_RE.match(text)
    if match:
        clock = parse_clock(text)
        anchor = on_date or patrol_start.date()
        resolved = datetime(
            anchor.year, anchor.month, anchor.day,
            clock.hour, clock.minute, clock.second,
            tzinfo=UTC,
        )
        if on_date is None and resolved < patrol_start:
            resolved += timedelta(days=1)
        return resolved

    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigError(
            f"invalid time {raw!r}: use ISO-8601 (2026-12-02T00:05:00Z) or HH:MM[:SS]"
        ) from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise ConfigError(f"time {raw!r} must include a timezone (e.g. trailing Z)")
    return parsed.astimezone(UTC)


def parse_time_window(
    start_raw: str | None,
    end_raw: str | None,
    *,
    patrol_start: datetime,
    on_date: date | None = None,
) -> tuple[datetime | None, datetime | None]:
    """Parse an optional ``--from`` / ``--to`` pair, preserving None."""
    start = (
        parse_time_value(start_raw, patrol_start=patrol_start, on_date=on_date)
        if start_raw
        else None
    )
    end = (
        parse_time_value(end_raw, patrol_start=patrol_start, on_date=on_date)
        if end_raw
        else None
    )
    if start is not None and end is not None and end < start:
        raise ConfigError(
            f"--to ({end.isoformat()}) is earlier than --from ({start.isoformat()})"
        )
    return start, end


# --------------------------------------------------------------------------- #
# Simulator config
# --------------------------------------------------------------------------- #


class ConfidenceConfig(_Base):
    default: float = Field(default=0.92, ge=0.0, le=1.0)
    low: float = Field(default=0.40, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _low_below_default(self) -> ConfidenceConfig:
        if self.low >= self.default:
            raise ValueError("simulator.confidence.low must be below .default")
        return self


class BatteryCurveConfig(_Base):
    start_pct: float = Field(default=100, ge=0, le=100)
    end_pct: float = Field(default=16, ge=0, le=100)

    @model_validator(mode="after")
    def _declines(self) -> BatteryCurveConfig:
        if self.end_pct >= self.start_pct:
            raise ValueError("simulator.battery.end_pct must be below start_pct")
        return self


class AltitudeSpikeConfig(_Base):
    at_s: float = Field(default=960, ge=0)
    altitude_m: float = Field(default=62, gt=0)
    frames: int = Field(default=1, ge=1)


class TelemetryGapSimConfig(_Base):
    at_s: float = Field(default=1260, ge=0)
    seconds: float = Field(default=40, ge=0)


class AnomaliesConfig(_Base):
    out_of_order: bool = True
    duplicate: bool = True
    empty_every_n: int = Field(default=23, ge=0)
    altitude_spike: AltitudeSpikeConfig = Field(default_factory=AltitudeSpikeConfig)
    telemetry_gap: TelemetryGapSimConfig = Field(default_factory=TelemetryGapSimConfig)


class SimulatorConfig(_Base):
    seed: int = 7
    start: UtcDatetime
    duration_min: float = Field(default=25, gt=0)
    frame_interval_s: float = Field(default=5, gt=0)
    zones: list[str] = Field(min_length=1)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    battery: BatteryCurveConfig = Field(default_factory=BatteryCurveConfig)
    anomalies: AnomaliesConfig = Field(default_factory=AnomaliesConfig)

    @model_validator(mode="after")
    def _zones_unique(self) -> SimulatorConfig:
        normalised = [zone.strip().lower().replace(" ", "_") for zone in self.zones]
        if len(set(normalised)) != len(normalised):
            raise ValueError("simulator.zones must be unique")
        return self

    @model_validator(mode="after")
    def _anomalies_inside_run(self) -> SimulatorConfig:
        run_seconds = self.duration_min * 60
        gap_end = self.anomalies.telemetry_gap.at_s + self.anomalies.telemetry_gap.seconds
        if gap_end >= run_seconds:
            raise ValueError("simulator.anomalies.telemetry_gap must end inside the patrol")
        if self.anomalies.altitude_spike.at_s >= run_seconds:
            raise ValueError("simulator.anomalies.altitude_spike must fall inside the patrol")
        return self


# --------------------------------------------------------------------------- #
# Rule config
# --------------------------------------------------------------------------- #


class NightWindow(_Base):
    start: str = "22:00"
    end: str = "06:00"
    tz: str = "UTC"

    @model_validator(mode="after")
    def _valid(self) -> NightWindow:
        start, end = parse_clock(self.start), parse_clock(self.end)
        if start == end:
            raise ValueError("rules.night_window start and end must differ")
        try:
            ZoneInfo(self.tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"rules.night_window.tz {self.tz!r} is not a known timezone") from exc
        return self


class NightPersonConfig(_Base):
    severity: Severity = "WARNING"


class LoiteringConfig(_Base):
    dwell_seconds: float = Field(default=45, gt=0)
    severity_night: Severity = "CRITICAL"
    severity_day: Severity = "WARNING"


class RestrictedZoneEntryConfig(_Base):
    zones: list[str] = Field(default_factory=lambda: ["dock", "perimeter_fence"])
    labels: list[str] = Field(default_factory=lambda: ["person"])
    severity: Severity = "WARNING"
    severity_night: Severity = "WARNING"  # open decision; escalate at night by flipping this

    @model_validator(mode="after")
    def _non_empty(self) -> RestrictedZoneEntryConfig:
        if not self.zones:
            raise ValueError("rules.restricted_zone_entry.zones must not be empty")
        if not self.labels:
            raise ValueError("rules.restricted_zone_entry.labels must not be empty")
        return self


class ReentryConfig(_Base):
    window_minutes: float = Field(default=15, gt=0)
    absence_seconds: float = Field(default=60, gt=0)
    vehicle_labels: list[str] = Field(
        default_factory=lambda: ["car", "truck", "van", "bus", "motorcycle"]
    )


class BatteryConfig(_Base):
    warning_pct: float = Field(default=20, ge=0, le=100)
    critical_pct: float = Field(default=10, ge=0, le=100)

    @model_validator(mode="after")
    def _critical_below_warning(self) -> BatteryConfig:
        if self.critical_pct >= self.warning_pct:
            raise ValueError("rules.battery.critical_pct must be below warning_pct")
        return self


class AltitudeConfig(_Base):
    min_m: float = Field(default=25, gt=0)
    max_m: float = Field(default=45, gt=0)

    @model_validator(mode="after")
    def _band_ordered(self) -> AltitudeConfig:
        if self.min_m >= self.max_m:
            raise ValueError("rules.altitude.min_m must be below max_m")
        return self


class TelemetryGapConfig(_Base):
    max_gap_seconds: float = Field(default=40, gt=0)


class VehicleBlockingConfig(_Base):
    enabled: bool = False
    zone: str = "main_gate"
    block_seconds: float = Field(default=180, gt=0)


class GroupNightConfig(_Base):
    enabled: bool = False
    min_group: int = Field(default=3, ge=2)


class OptionalRulesConfig(_Base):
    vehicle_blocking_gate: VehicleBlockingConfig = Field(default_factory=VehicleBlockingConfig)
    group_of_people_night: GroupNightConfig = Field(default_factory=GroupNightConfig)


class RuleConfig(_Base):
    min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    cooldown_seconds: float = Field(default=300, ge=0)
    night_window: NightWindow = Field(default_factory=NightWindow)
    night_person: NightPersonConfig = Field(default_factory=NightPersonConfig)
    loitering: LoiteringConfig = Field(default_factory=LoiteringConfig)
    restricted_zone_entry: RestrictedZoneEntryConfig = Field(
        default_factory=RestrictedZoneEntryConfig
    )
    reentry: ReentryConfig = Field(default_factory=ReentryConfig)
    battery: BatteryConfig = Field(default_factory=BatteryConfig)
    altitude: AltitudeConfig = Field(default_factory=AltitudeConfig)
    telemetry_gap: TelemetryGapConfig = Field(default_factory=TelemetryGapConfig)
    optional: OptionalRulesConfig = Field(default_factory=OptionalRulesConfig)
    # A track missing for longer than this starts a new presence (new episode).
    # Shorter gaps (a dropped detection, an empty frame) are bridged.
    presence_gap_seconds: float = Field(default=15, gt=0)


class VisitsConfig(_Base):
    absence_seconds: float = Field(default=60, gt=0)


# --------------------------------------------------------------------------- #
# Search / embeddings / vector / summaries / LLM / demo / benchmark / paths
# --------------------------------------------------------------------------- #


class SearchConfig(_Base):
    default_limit: int = Field(default=20, ge=1)
    fts_tokenizer: str = "unicode61"


class EmbeddingsConfig(_Base):
    backend: EmbeddingBackend = "st"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = Field(default=384, ge=1)
    batch_size: int = Field(default=32, ge=1)


class VectorConfig(_Base):
    backend: Literal["auto", "sqlite_vec", "numpy"] = "auto"
    knn_k: int = Field(default=5, ge=1)
    candidate_multiplier: int = Field(default=5, ge=1)


class SummariesConfig(_Base):
    interval_seconds: float = Field(default=60, gt=0)
    rolling_seconds: float = Field(default=300, gt=0)


class LLMConfig(_Base):
    provider: str = "openrouter"
    model: str = ""
    base_url: str = ""
    timeout_s: float = Field(default=30, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    api_key: str | None = Field(default=None, exclude=True, repr=False)

    @property
    def configured(self) -> bool:
        """True when a model and a key are both present."""
        return bool(self.model.strip()) and bool(self.api_key)


class DemoConfig(_Base):
    pause_seconds: float = Field(default=3, ge=0)
    seed: int = 7


class AgentConfig(_Base):
    max_limit: int = Field(default=20, ge=1, le=100)
    context_seconds: float = Field(default=30, gt=0)


class BenchmarkConfig(_Base):
    frame_counts: list[int] = Field(default_factory=lambda: [10_000, 50_000, 100_000])
    batch_size: int = Field(default=1000, ge=1)
    knn_k: int = Field(default=5, ge=1)
    repeats: int = Field(default=20, ge=1)

    @model_validator(mode="after")
    def _ascending(self) -> BenchmarkConfig:
        if self.frame_counts != sorted(self.frame_counts):
            raise ValueError("benchmark.frame_counts must be ascending")
        if any(count <= 0 for count in self.frame_counts):
            raise ValueError("benchmark.frame_counts must be positive")
        return self


# --------------------------------------------------------------------------- #
# Vision config (Phase 3)
# --------------------------------------------------------------------------- #

ZoneAnchor = Literal[
    "bottom_center",
    "bottom_left",
    "bottom_right",
    "top_left",
    "top_center",
    "top_right",
    "center",
    "center_left",
    "center_right",
]

CaptionEvent = Literal[
    "new_track", "zone_entry", "dwell_threshold", "motion", "baseline"
]


class DetectorConfig(_Base):
    """YOLO + ByteTrack settings; consumed by ``vision/detector.py``."""

    weights: str = "yolo26n.pt"
    tracker: str = "bytetrack.yaml"
    #: Detection recall floor. Deliberately below ``rules.min_confidence``: the
    #: detector must keep tracks alive, and the rule gate decides what alerts.
    conf: float = Field(default=0.30, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, ge=32)
    classes: list[str] = Field(
        default_factory=lambda: [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "bus",
            "truck",
        ]
    )
    device: str = "cpu"

    @model_validator(mode="after")
    def _classes_valid(self) -> DetectorConfig:
        normalised = [name.strip().lower() for name in self.classes]
        if not normalised or any(not name for name in normalised):
            raise ValueError("vision.detector.classes must be a non-empty list")
        if len(set(normalised)) != len(normalised):
            raise ValueError("vision.detector.classes must be unique")
        return self


class CaptionerConfig(_Base):
    """VLM settings; consumed by ``vision/captioner.py``.

    Two models are configured because Phase 3c compares them: the pipeline
    default (``model``) and the comparison model. Florence-2 is remote code, so
    it is only allowed when ``allow_remote_code`` is explicitly enabled and a
    commit revision is pinned; the default pipeline model is SmolVLM2.
    """

    backend: Literal["auto", "florence2", "smolvlm", "template"] = "auto"
    model: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    model_revision: str | None = None
    fallback_model: str | None = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
    fallback_revision: str | None = None
    comparison_model: str = "microsoft/Florence-2-base"
    comparison_revision: str | None = None
    comparison_fallback_model: str | None = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
    comparison_fallback_revision: str | None = None
    florence_task: str = "<MORE_DETAILED_CAPTION>"
    allow_remote_code: bool = False
    max_new_tokens: int = Field(default=64, ge=1)
    prompt: str = (
        "Describe the main object in this frame in one short sentence. "
        "State its colour and its make or type if visible."
    )
    device: str = "auto"
    dtype: str = "auto"
    dwell_threshold_s: float | None = Field(default=None, gt=0)
    events: list[CaptionEvent] = Field(
        default_factory=lambda: [
            "new_track",
            "zone_entry",
            "dwell_threshold",
            "motion",
            "baseline",
        ]
    )
    #: Real VLM calls are capped; both buckets are part of this total. Ambient
    #: triggers (motion/baseline) may use at most half, events get the rest.
    #: The default is sized so the upfront estimate
    #: (``max_captions * expected_latency_s``) stays inside
    #: ``max_caption_minutes`` on the machine where the latency was measured.
    max_captions: int = Field(default=50, ge=1)
    #: Measured on the target machine and used only for the upfront estimate.
    expected_latency_s: float = Field(default=23.0, gt=0)
    max_caption_minutes: float = Field(default=20.0, gt=0)
    #: Persistent caption cache; resolved relative to the config file.
    cache_dir: Path = Path("data/cache")
    #: Labels that may receive make/type parsed from a caption. A person
    #: primary object never gets vehicle attributes.
    vehicle_labels: list[str] = Field(
        default_factory=lambda: ["car", "motorcycle", "bus", "truck"]
    )
    #: Intra-op thread count for torch. ``0`` leaves torch's own default
    #: alone. A concrete number makes the caption latency reproducible and
    #: comparable with ``scripts/compare_captioners.py``, which reads the
    #: same setting.
    torch_threads: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _events_valid(self) -> CaptionerConfig:
        if not self.prompt.strip():
            raise ValueError("vision.captioner.prompt must not be blank")
        if not self.events:
            raise ValueError("vision.captioner.events must be a non-empty list")
        if len(set(self.events)) != len(self.events):
            raise ValueError("vision.captioner.events must be unique")
        labels = [name.strip().lower() for name in self.vehicle_labels]
        if not labels or any(not name for name in labels):
            raise ValueError("vision.captioner.vehicle_labels must be non-empty")
        if len(set(labels)) != len(labels):
            raise ValueError("vision.captioner.vehicle_labels must be unique")
        if self.allow_remote_code and not (
            self.model_revision
            or self.comparison_revision
            or self.fallback_revision
        ):
            raise ValueError(
                "vision.captioner.allow_remote_code requires a pinned revision"
            )
        return self


class AttributesConfig(_Base):
    """Attribute extraction settings; consumed by ``vision/attributes.py``."""

    #: HSV saturation runs 0-255 in OpenCV; at or above this a pixel is chromatic.
    min_saturation: float = Field(default=60, ge=0, le=255)
    #: Fraction of the box taken from its centre, so the border background does
    #: not vote on the colour.
    central_fraction: float = Field(default=0.5, gt=0, le=1)
    #: Achromatic bands: value <= black_max is black, value >= white_min is
    #: white, and the values in between are grey.
    black_max_value: float = Field(default=45, ge=0, le=255)
    white_min_value: float = Field(default=200, ge=0, le=255)

    @model_validator(mode="after")
    def _value_bands_ordered(self) -> AttributesConfig:
        if self.black_max_value >= self.white_min_value:
            raise ValueError(
                "vision.attributes.black_max_value must be below white_min_value"
            )
        return self


class VisionTelemetryConfig(_Base):
    """Deterministic synthetic telemetry for a clip (Phase 3d)."""

    start: UtcDatetime = Field(
        default_factory=lambda: datetime(2026, 12, 2, 14, 30, tzinfo=UTC)
    )
    lat: float = 51.5074
    lon: float = -0.1278
    altitude_m: float = Field(default=32.0, gt=0)
    battery_start_pct: float = Field(default=100.0, ge=0, le=100)
    battery_end_pct: float = Field(default=16.0, ge=0, le=100)
    seed: int = 7
    #: Zone recorded on a frame when no object is in a zone and no zone
    #: contains the frame centre. A clip has no drone position, so the frame
    #: needs a label that is clearly "not in a named zone".
    fallback_zone: str = "transit"
    #: Half-width of the deterministic position jitter in metres. ``0`` keeps
    #: the position fixed, which is the honest default: a clip carries no GPS.
    position_jitter_m: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _battery_declines(self) -> VisionTelemetryConfig:
        if self.battery_end_pct >= self.battery_start_pct:
            raise ValueError(
                "vision.telemetry.battery_end_pct must be below battery_start_pct"
            )
        if not self.fallback_zone.strip():
            raise ValueError("vision.telemetry.fallback_zone must not be blank")
        return self


class VisionOutputConfig(_Base):
    """Where the annotated video and extracted frames are written."""

    annotated_video: Path = Path("data/output/clip_annotated.mp4")
    frames_dir: Path = Path("data/output/frames")
    save_frames: bool = True


def _default_zones() -> dict[str, list[list[float]]]:
    """Normalised polygons for the demo clip; overridden by config.yaml."""
    return {
        "main_gate": [[0.10, 0.10], [0.55, 0.10], [0.55, 0.90], [0.10, 0.90]],
        "dock": [[0.60, 0.55], [0.95, 0.55], [0.95, 0.95], [0.60, 0.95]],
        "perimeter_fence": [[0.60, 0.05], [0.95, 0.05], [0.95, 0.45], [0.60, 0.45]],
    }


class VisionConfig(_Base):
    """Everything the real-video pipeline can tune.

    Defaults mirror ``config.yaml`` so an older config file without a
    ``vision:`` block still loads; the shipped file sets every value
    explicitly. Polygons are normalised ``[0, 1]`` image coordinates and are
    validated here rather than at first use.
    """

    video: Path = Path("data/clip.mp4")
    tracking_fps: float = Field(default=10, gt=0)
    diff_threshold: float = Field(default=12, ge=0, le=255)
    diff_downscale: float = Field(default=0.25, gt=0, le=1)
    baseline_every_s: float = Field(default=30, gt=0)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    zones: dict[str, list[list[float]]] = Field(default_factory=_default_zones)
    zone_anchors: list[ZoneAnchor] = Field(default_factory=lambda: ["bottom_center"])
    zone_min_crossing: int = Field(default=2, ge=1)
    #: Frames a track may be missing before supervision drops its zone stay.
    #: Frame-based on purpose: it should match ByteTrack's ``track_buffer`` and
    #: therefore scales with ``tracking_fps``.
    zone_max_absent_frames: int = Field(default=30, ge=1)
    captioner: CaptionerConfig = Field(default_factory=CaptionerConfig)
    attributes: AttributesConfig = Field(default_factory=AttributesConfig)
    telemetry: VisionTelemetryConfig = Field(default_factory=VisionTelemetryConfig)
    output: VisionOutputConfig = Field(default_factory=VisionOutputConfig)

    @model_validator(mode="after")
    def _zones_valid(self) -> VisionConfig:
        if not self.zones:
            raise ValueError("vision.zones must not be empty")
        if not self.zone_anchors:
            raise ValueError("vision.zone_anchors must not be empty")
        for name, polygon in self.zones.items():
            if len(polygon) < 3:
                raise ValueError(
                    f"vision.zones.{name} needs at least 3 vertices, got {len(polygon)}"
                )
            for point in polygon:
                if len(point) != 2:
                    raise ValueError(
                        f"vision.zones.{name} vertices must be [x, y] pairs"
                    )
                x, y = point
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(
                        f"vision.zones.{name} vertices must be normalised to [0, 1]"
                    )
        return self


class PathsConfig(_Base):
    data_dir: Path = Path("data")
    db: Path = Path("data/drone.db")
    #: Video runs use their own database. A clip and a simulated patrol are
    #: different sources with different frame ids, and mixing them would make
    #: the duplicate-frame guard silently drop one of them.
    video_db: Path = Path("data/video.db")
    log: Path = Path("data/events.log")
    output: Path = Path("data/output")


class AppConfig(_Base):
    schema_version: int = 1
    simulator: SimulatorConfig
    rules: RuleConfig
    visits: VisitsConfig = Field(default_factory=VisitsConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    vector: VectorConfig = Field(default_factory=VectorConfig)
    summaries: SummariesConfig = Field(default_factory=SummariesConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    demo: DemoConfig = Field(default_factory=DemoConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @model_validator(mode="after")
    def _internally_consistent(self) -> AppConfig:
        interval = self.simulator.frame_interval_s
        dwell = self.rules.loitering.dwell_seconds
        if interval >= dwell:
            raise ValueError(
                "simulator.frame_interval_s must be below rules.loitering.dwell_seconds; "
                "otherwise a dwell alert can never be observed"
            )
        if self.summaries.rolling_seconds < self.summaries.interval_seconds:
            raise ValueError(
                "summaries.rolling_seconds must be >= summaries.interval_seconds"
            )
        if self.vector.knn_k > self.search.default_limit:
            raise ValueError("vector.knn_k must be <= search.default_limit")
        return self

    @property
    def patrol_start(self) -> datetime:
        """The patrol clock start used to resolve time-only CLI arguments."""
        return self.simulator.start


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

#: The config file in the source tree. This is the right answer for an
#: editable install and for running straight from a checkout, but not for a
#: wheel install (where ``__file__`` lives in ``site-packages``), so
#: :func:`load_config` also looks in the working directory.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


def _config_candidates() -> tuple[Path, ...]:
    """Locations searched for ``config.yaml`` when the caller named none.

    In order:

    1. the source-tree root - editable install or a direct checkout run;
    2. the current working directory - a wheel install run from the project
       directory, which is what the README's quick start does.

    ``DRONE_AGENT_CONFIG`` still wins over both.
    """
    return (DEFAULT_CONFIG_PATH, Path.cwd() / "config.yaml")

_ENV_FIELDS = {
    "LLM_PROVIDER": "provider",
    "LLM_MODEL": "model",
    "LLM_BASE_URL": "base_url",
}


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"{location}: {error['msg']}")
    return "; ".join(lines)


def _apply_env(cfg: AppConfig, dotenv: Mapping[str, str] | None = None) -> AppConfig:
    """Apply environment and ``.env`` overrides to the LLM settings.

    Real environment variables win over the ``.env`` file. Nothing is written
    back to ``os.environ``: the file is read, the values are applied to the
    config and then dropped, so loading a config never changes the state of
    the process.
    """
    file_values = dotenv or {}
    updates: dict[str, object] = {}
    for env_name, field_name in _ENV_FIELDS.items():
        value = os.environ.get(env_name) or file_values.get(env_name)
        if value:
            updates[field_name] = value
    api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or file_values.get("LLM_API_KEY")
        or file_values.get("OPENROUTER_API_KEY")
        or file_values.get("OPENAI_API_KEY")
    )
    if api_key:
        updates["api_key"] = api_key
    if not updates:
        return cfg
    return cfg.model_copy(update={"llm": cfg.llm.model_copy(update=updates)})


#: Environment variables a ``.env`` file may set. Anything else is ignored, so
#: a stray ``.env`` cannot smuggle settings into the process.
_DOTENV_KEYS = frozenset(
    {
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
    }
)


def _read_dotenv(base_dir: Path) -> dict[str, str]:
    """Read ``<base_dir>/.env`` and return the known keys it defines.

    A tiny, dependency-free ``.env`` reader so the documented workflow works
    the same on Windows, Linux and macOS. Only the known LLM keys are honoured
    and the values are never logged.
    """
    path = base_dir / ".env"
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - unreadable file is not fatal
        return {}
    values: dict[str, str] = {}
    for line in raw.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        key, _, value = entry.partition("=")
        key = key.strip()
        if key in _DOTENV_KEYS:
            values[key] = value.strip().strip('"').strip("'")
    return values


def _resolve_paths(cfg: AppConfig, base_dir: Path) -> AppConfig:
    def resolve(value: Path) -> Path:
        return value if value.is_absolute() else (base_dir / value)

    paths = cfg.paths.model_copy(
        update={name: resolve(getattr(cfg.paths, name)) for name in
                ("data_dir", "db", "video_db", "log", "output")}
    )
    vision_output = cfg.vision.output.model_copy(
        update={
            "annotated_video": resolve(cfg.vision.output.annotated_video),
            "frames_dir": resolve(cfg.vision.output.frames_dir),
        }
    )
    captioner = cfg.vision.captioner.model_copy(
        update={"cache_dir": resolve(cfg.vision.captioner.cache_dir)}
    )
    vision = cfg.vision.model_copy(
        update={
            "video": resolve(cfg.vision.video),
            "output": vision_output,
            "captioner": captioner,
        }
    )
    return cfg.model_copy(update={"paths": paths, "vision": vision})


def _merge_yaml(base: dict, override: dict) -> dict:
    """Deep-merge ``override`` into ``base`` and return a new mapping.

    Nested mappings are merged key by key; every other value is replaced
    outright. Neither input is mutated.
    """
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_yaml(current, value)
        else:
            merged[key] = value
    return merged


def _read_yaml_tree(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    """Read a YAML config, following an optional ``extends`` chain.

    ``extends`` names another config file, relative to the file that declares
    it. The parent is read first and the child is merged over it, so a child
    only has to state what it changes. A cycle is an error rather than an
    infinite loop.
    """
    resolved = path.resolve()
    if resolved in seen:
        raise ConfigError(f"config extends cycle at {path}")
    seen = seen | {resolved}

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")

    parent_ref = raw.pop("extends", None)
    if parent_ref is None:
        return raw
    if not isinstance(parent_ref, str) or not parent_ref.strip():
        raise ConfigError(f"{path}: 'extends' must be a non-empty path")
    parent_path = (path.parent / parent_ref).resolve()
    if not parent_path.is_file():
        raise ConfigError(f"{path}: extended config not found: {parent_path}")
    return _merge_yaml(_read_yaml_tree(parent_path, seen), raw)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load, validate and return the application config.

    ``path`` defaults to ``$DRONE_AGENT_CONFIG``; without that, ``config.yaml``
    is looked up in the source tree and then in the working directory, so both
    an editable install and a wheel install run from the project directory
    work. Relative paths inside the config resolve against that file's folder,
    so the app behaves the same regardless of the working directory.

    A config may name another one with ``extends:``; the named file is read
    first and this file is merged over it, so a variant only has to state
    what it changes. Paths still resolve against the folder of the file that
    was requested.
    """
    raw_path = path or os.environ.get("DRONE_AGENT_CONFIG")
    if raw_path:
        config_path = Path(raw_path)
    else:
        candidates = _config_candidates()
        config_path = next((c for c in candidates if c.is_file()), candidates[0])
    if not config_path.is_file():
        searched = ", ".join(str(c) for c in _config_candidates())
        raise ConfigError(f"config file not found: {config_path} (looked in: {searched})")

    # Secrets may live in a .env file next to the config. Real environment
    # variables take precedence over the file.
    dotenv = _read_dotenv(config_path.resolve().parent)

    raw = _read_yaml_tree(config_path)

    try:
        cfg = AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{config_path}: {_format_validation_error(exc)}") from exc

    return _apply_env(_resolve_paths(cfg, config_path.parent), dotenv)
