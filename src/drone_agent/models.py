"""Domain models shared by every phase.

These are the contract between the simulator, the database layer, the rule
engine, search and the agent. Nothing here does I/O and nothing here holds a
threshold: tunables live in ``config.yaml`` (see :mod:`drone_agent.config`).

Conventions enforced by this module:

* every timestamp is timezone-aware and normalised to UTC;
* object attributes (colour, make, ...) are lowercased and whitespace-collapsed
  at the model boundary, so ``"Blue"`` and ``"blue "`` are the same attribute
  everywhere downstream;
* zone identifiers stay snake_case internally, and are rendered as human text
  only at the presentation edge (:func:`human_zone`).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #

Severity = Literal["INFO", "WARNING", "CRITICAL"]

RuleId = Literal[
    "confidence_gate",
    "night_person",
    "loitering",
    "restricted_zone_entry",
    "vehicle_reentry",
    "low_battery",
    "altitude_out_of_range",
    "telemetry_gap",
    "vehicle_blocking_gate",
    "group_of_people_night",
]

VectorBackend = Literal["sqlite_vec", "numpy"]
EmbeddingBackend = Literal["st", "hashing"]
SourceKind = Literal["sim", "video"]
SummaryLevel = Literal["interval", "rolling", "final"]

SEVERITY_ORDER: dict[str, int] = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

_WHITESPACE = re.compile(r"\s+")

_FROZEN = ConfigDict(extra="forbid", frozen=True)


def normalise_text(value: str) -> str:
    """Lowercase, trim and collapse internal whitespace.

    ``"  Ford   F150 "`` becomes ``"ford f150"``. Applied to labels, zones and
    attribute values so exact-match filters and vehicle signatures cannot be
    split by casing or spacing.
    """
    return _WHITESPACE.sub(" ", value.strip()).lower()


def human_zone(zone: str | None) -> str:
    """Render ``main_gate`` as ``main gate`` for log and alert messages."""
    if not zone:
        return "unknown zone"
    return zone.replace("_", " ")


def _ensure_utc(value: datetime) -> datetime:
    """Reject naive datetimes and convert anything aware to UTC."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("timestamp must be timezone-aware (UTC), not naive")
    return value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_ensure_utc)]

EvidenceValue = float | int | str | None


# --------------------------------------------------------------------------- #
# Observation models
# --------------------------------------------------------------------------- #


class Detection(BaseModel):
    """One object seen in one frame, as produced by the simulator or a tracker."""

    model_config = _FROZEN

    track_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    attributes: dict[str, str] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    zone: str | None = None

    @field_validator("track_id")
    @classmethod
    def _trim_track_id(cls, value: str) -> str:
        return value.strip()

    @field_validator("label", "zone")
    @classmethod
    def _normalise_identifier(cls, value: str | None) -> str | None:
        return None if value is None else normalise_text(value)

    @field_validator("attributes")
    @classmethod
    def _normalise_attributes(cls, value: dict[str, str]) -> dict[str, str]:
        return {normalise_text(k): normalise_text(v) for k, v in value.items()}

    def signature(self) -> tuple[str, str, str]:
        """Normalised ``(label, colour, make)`` triple used for re-entry matching.

        A vehicle that leaves and returns with a new track id still produces the
        same signature, which is what makes repeat-visitor detection possible
        without a persistent identity.
        """
        return (
            normalise_text(self.label),
            normalise_text(self.attributes.get("color", "")),
            normalise_text(self.attributes.get("make", "")),
        )

    def signature_key(self) -> str:
        """String form of :meth:`signature`, used as a dict key and log field."""
        return "|".join(self.signature())

    def subject(self) -> str:
        """Human description: ``Blue Ford F150`` for vehicles, ``Person`` otherwise."""
        color = self.attributes.get("color", "").strip()
        make = self.attributes.get("make", "").strip()
        if color and make:
            return f"{color.title()} {make.title()}"
        if make:
            return make.title()
        return self.label.title()


class FrameRecord(BaseModel):
    """One sampled frame: telemetry, caption and the detections in it."""

    model_config = _FROZEN

    frame_id: int = Field(ge=0)
    timestamp: UtcDatetime
    zone: str = Field(min_length=1)
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float = Field(ge=0.0, le=100.0)
    caption: str = Field(min_length=1)
    source: SourceKind = "sim"
    vlm_model: str | None = None
    #: Path to the saved image, relative to ``paths.data_dir``. Only frames
    #: that received a real caption have one; a simulated frame has none.
    image_path: str | None = None
    detections: list[Detection] = Field(default_factory=list)

    @field_validator("zone")
    @classmethod
    def _normalise_zone(cls, value: str) -> str:
        return normalise_text(value)

    @field_validator("caption")
    @classmethod
    def _caption_not_blank(cls, value: str) -> str:
        """A whitespace-only caption would silently poison FTS and embeddings."""
        caption = value.strip()
        if not caption:
            raise ValueError("caption must not be blank")
        return caption

    @property
    def hhmm(self) -> str:
        """Clock time in UTC, e.g. ``00:01``."""
        return self.timestamp.strftime("%H:%M")

    def with_detections(self, detections: list[Detection]) -> FrameRecord:
        """Copy of this frame carrying a different detection list."""
        return self.model_copy(update={"detections": list(detections)})


class Alert(BaseModel):
    """A rule firing, with the evidence needed to explain it in the demo.

    ``episode_id`` groups related firings. ``night_person`` and ``loitering``
    for the same person share one episode id but are stored as two rows
    (WARNING first, CRITICAL after the dwell threshold), so the escalation is
    visible instead of overwriting history.
    """

    model_config = _FROZEN

    alert_id: int | None = None
    timestamp: UtcDatetime
    rule_id: RuleId
    severity: Severity
    message: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    zone: str | None = None
    track_id: str | None = None
    frame_id: int | None = None
    evidence: dict[str, EvidenceValue] = Field(default_factory=dict)


class FrameResult(BaseModel):
    """Projection returned by search queries."""

    model_config = _FROZEN

    frame_id: int
    timestamp: UtcDatetime
    zone: str
    caption: str
    image_path: str | None = None
    source: SourceKind = "sim"
    score: float | None = None  # vector/hybrid similarity; None for exact queries


class FrameVector(BaseModel):
    """One stored embedding: float32 bytes plus the model that produced it."""

    model_config = _FROZEN

    frame_id: int = Field(ge=0)
    model: str = Field(min_length=1)
    dim: int = Field(ge=1)
    vector: bytes = Field(min_length=1)
    created_ts: UtcDatetime


class SummaryRecord(BaseModel):
    """One stored summary window."""

    model_config = _FROZEN

    start_ts: UtcDatetime
    end_ts: UtcDatetime
    level: SummaryLevel
    text: str = Field(min_length=1)


class VisitRecord(BaseModel):
    """A logged visit: one continuous presence of one object signature.

    Visits are records, not alerts. They answer questions like "how many times
    did the blue F150 enter today" without turning normal traffic into noise.
    """

    model_config = _FROZEN

    signature: str
    label: str
    color: str = ""
    make: str = ""
    zone_first: str | None = None
    zone_last: str | None = None
    start_ts: UtcDatetime
    end_ts: UtcDatetime
    frame_count: int = Field(ge=0)
    detection_count: int = Field(ge=0)


class SearchFilters(BaseModel):
    """Optional filters shared by the search layer and the agent tools."""

    model_config = _FROZEN

    start: UtcDatetime | None = None
    end: UtcDatetime | None = None
    label: str | None = None
    zone: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)
    limit: int = Field(default=20, ge=1)

    @field_validator("label", "zone")
    @classmethod
    def _normalise_optional(cls, value: str | None) -> str | None:
        return None if value is None else normalise_text(value)

    @field_validator("attributes")
    @classmethod
    def _normalise_attributes(cls, value: dict[str, str]) -> dict[str, str]:
        return {normalise_text(k): normalise_text(v) for k, v in value.items()}


# --------------------------------------------------------------------------- #
# Reporting models
# --------------------------------------------------------------------------- #


class RuleStats(BaseModel):
    """Counters that make the confidence gate and cooldown visible in demos."""

    model_config = ConfigDict(extra="forbid")

    frames_seen: int = 0
    evaluated: int = 0
    gated_low_confidence: int = 0
    emitted: int = 0
    suppressed_by_cooldown: int = 0
    escalated: int = 0

    def reset(self) -> None:
        for field in type(self).model_fields:
            setattr(self, field, 0)


class IngestReport(BaseModel):
    """Result of one ingest run, used by the CLI summary table and tests."""

    model_config = ConfigDict(extra="forbid")

    frames_read: int = 0
    frames_inserted: int = 0
    duplicates_skipped: int = 0
    reordered: int = 0
    detections_inserted: int = 0
    detections_gated: int = 0
    visits_recorded: int = 0
    alerts: list[Alert] = Field(default_factory=list)
    rule_stats: RuleStats = Field(default_factory=RuleStats)
    vector_backend: VectorBackend = "numpy"
    embedding_backend: EmbeddingBackend | None = None
    rules_status: str = "ok"  # "ok" | "not_implemented"
