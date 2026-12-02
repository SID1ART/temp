"""VLM captioning with a template fallback, budget and persistent cache.

The captioner is deliberately separate from detection and from the rule engine:

* detection decides *what is in the frame*;
* the captioner decides *whether to spend a VLM call* on a frame and what text
  to attach to it;
* the rule engine decides *whether that observation is an alert*.

Every frame gets a caption. Frames selected by an event, motion or baseline get
a real VLM caption when the budget allows; every other frame gets a
deterministic template caption built from the detections, so the database
contract (``FrameRecord.caption`` is non-empty) always holds. The VLM is never
called for a template frame.

Two real backends are supported behind one protocol: SmolVLM2 (the pipeline
default) and Florence-2 (comparison only, remote code). Importing this module
does not import torch or transformers; the adapters import them lazily when a
real backend is constructed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..config import AppConfig
from ..models import normalise_text
from .attributes import parse_make_and_type

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .detector import FrameDetections, TrackedObject
    from .sampler import SampledFrame

logger = logging.getLogger(__name__)

__all__ = [
    "Caption",
    "CaptionBackend",
    "CaptionCache",
    "CaptionPlan",
    "Captioner",
    "CaptionerStats",
    "Florence2Captioner",
    "SmolVLMCaptioner",
    "caption_attributes",
    "configure_torch_threads",
    "template_caption",
]

_EVENT_TRIGGERS = ("new_track", "zone_entry", "dwell_threshold")
_AMBIENT_TRIGGERS = ("motion", "baseline")


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Caption:
    """One caption attached to one frame.

    ``vlm_model`` is the exact model id for a real caption and ``"template"``
    for the deterministic fallback. ``trigger`` records why the frame was a
    candidate, which is what makes the budget auditable. ``track_id`` is set
    for event triggers so parsed attributes can be attached to the right object.
    """

    frame_index: int
    timestamp_s: float
    text: str
    vlm_model: str
    trigger: str
    track_id: int | None = None
    latency_s: float | None = None
    cached: bool = False


@dataclass(frozen=True)
class CaptionPlan:
    """The upfront cost estimate for a clip."""

    upper_bound: int
    planned: int
    estimated_s: float
    over_budget: bool


@dataclass
class CaptionerStats:
    """Counters and resource readings for logs, the CLI and the comparison."""

    candidates: int = 0
    real_captions: int = 0
    template_captions: int = 0
    cache_hits: int = 0
    ambient_captions: int = 0
    event_captions: int = 0
    warmup_s: float = 0.0
    baseline_rss_mb: float = 0.0
    after_load_rss_mb: float = 0.0
    peak_rss_mb: float = 0.0
    latencies: list[float] = field(default_factory=list)

    def record_latency(self, seconds: float) -> None:
        """Record one measured caption, excluding the warm-up call."""
        self.latencies.append(seconds)

    def mean_latency(self) -> float:
        """Mean measured latency, or 0.0 before the first measurement."""
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0

    def p95_latency(self) -> float:
        """Nearest-rank p95 latency, or 0.0 before the first measurement."""
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        index = max(0, min(len(ordered) - 1, int(round(0.95 * len(ordered))) - 1))
        return ordered[index]

    def summary(self) -> str:
        """One-line breakdown for logs."""
        return (
            f"candidates={self.candidates} real={self.real_captions} "
            f"template={self.template_captions} cache={self.cache_hits} "
            f"ambient={self.ambient_captions} event={self.event_captions} "
            f"warmup={self.warmup_s:.2f}s mean={self.mean_latency():.2f}s "
            f"p95={self.p95_latency():.2f}s peak_rss={self.peak_rss_mb:.0f}MB"
        )


# --------------------------------------------------------------------------- #
# Persistent cache
# --------------------------------------------------------------------------- #


def _video_hash(path: Path) -> str:
    """SHA-256 of the video bytes, used as part of the cache key."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CaptionCache:
    """JSON-backed caption cache keyed by video, model, revision, prompt, frame.

    The in-process dictionary is the first lookup; the file survives across
    runs. Writes are atomic (temporary file plus ``os.replace``) so an
    interrupted run cannot leave a truncated JSON file behind. Template
    captions are never stored because they are deterministic and free.
    """

    def __init__(
        self,
        path: Path | None,
        video_hash: str,
        model: str,
        revision: str | None,
        prompt: str,
    ) -> None:
        self._path = path
        self._prefix = f"{video_hash}|{model}|{revision or ''}|{prompt}"
        self._entries: dict[str, str] = {}
        self._dirty = False
        if path is not None:
            self._load()

    @classmethod
    def in_memory(
        cls,
        video_hash: str = "memory",
        model: str = "memory",
        revision: str | None = None,
        prompt: str = "",
    ) -> CaptionCache:
        """A cache that never touches disk, used by the offline tests."""
        return cls(None, video_hash, model, revision, prompt)

    @classmethod
    def from_config(
        cls, cfg: AppConfig, video_path: Path, *, model: str | None = None
    ) -> CaptionCache:
        """Build a cache rooted at ``vision.captioner.cache_dir``."""
        captioner = cfg.vision.captioner
        path = Path(captioner.cache_dir) / "captions.json"
        try:
            digest = _video_hash(video_path)
        except OSError:
            logger.warning("cannot hash %s; caption cache disabled", video_path)
            return cls.in_memory()
        return cls(
            path,
            digest,
            model or captioner.model,
            captioner.model_revision,
            captioner.prompt,
        )

    def key(self, frame_index: int) -> str:
        """The opaque key for one frame under this cache's identity."""
        raw = f"{self._prefix}|{frame_index}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, frame_index: int) -> str | None:
        """Return a cached caption for a frame, if one exists."""
        return self._entries.get(self.key(frame_index))

    def put(self, frame_index: int, text: str) -> None:
        """Store a real caption for a frame; no-op for an in-memory cache."""
        if self._path is None:
            return
        self._entries[self.key(frame_index)] = text
        self._dirty = True

    def flush(self) -> None:
        """Write the cache atomically if it changed."""
        if self._path is None or not self._dirty:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        payload = {"version": 1, "entries": self._entries}
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self._path)
        self._dirty = False

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            entries = payload.get("entries", {})
            if isinstance(entries, dict):
                self._entries = {
                    str(key): str(value) for key, value in entries.items()
                }
        except (OSError, ValueError, TypeError):
            logger.warning("ignoring unreadable caption cache: %s", self._path)


# --------------------------------------------------------------------------- #
# Template captions
# --------------------------------------------------------------------------- #


def _plural(label: str) -> str:
    label = normalise_text(label)
    if label == "person":
        return "people"
    if label == "bus":
        return "buses"
    if label.endswith("s"):
        return label
    return f"{label}s"


def _location(zone: str | None) -> str:
    return f" at the {zone.replace('_', ' ')}" if zone else ""


def _describe(obj: TrackedObject) -> str:
    """Human phrase for a detection: ``Blue Truck`` or ``Person``."""
    label = obj.to_detection().label.title()
    color = (obj.color or "").strip()
    return f"{color.title()} {label}" if color else label


def template_caption(
    objects: tuple[TrackedObject, ...], zone: str | None = None
) -> str:
    """Build a deterministic caption from detections.

    One object uses its colour and label, so a blue truck reads as
    ``Blue Truck``. Several objects are counted by label. No objects produces
    an explicit negative caption instead of an empty string.
    """
    if not objects:
        return f"No objects detected{_location(zone)}."
    if len(objects) == 1:
        return f"{_describe(objects[0])}{_location(zone)}."

    counts = Counter(normalise_text(obj.label) for obj in objects)
    parts = [
        f"{count} {label if count == 1 else _plural(label)}"
        for label, count in counts.items()
    ]
    return f"{', '.join(parts)}{_location(zone)}."


def _primary_object(
    objects: tuple[TrackedObject, ...], track_id: int | None
) -> TrackedObject | None:
    """The object a caption describes: the event track, else the largest box."""
    if not objects:
        return None
    if track_id is not None:
        for obj in objects:
            if obj.track_id == track_id:
                return obj
    return max(objects, key=_box_area)


def _box_area(obj: TrackedObject) -> float:
    x1, y1, x2, y2 = obj.xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def caption_attributes(
    objects: tuple[TrackedObject, ...],
    caption: Caption,
    vehicle_labels: set[str] | list[str],
) -> dict[int, dict[str, str]]:
    """Parse make/type and attach them only to a vehicle primary object.

    A person can be the largest box in a frame, but a caption that mentions a
    truck must not turn that person into a truck. The parsed attributes are
    therefore returned only when the primary object's label is in
    ``vehicle_labels``; otherwise the mapping is empty and no ``make`` key is
    ever written as a blank string.
    """
    attributes = parse_make_and_type(caption.text)
    if not attributes:
        return {}
    primary = _primary_object(objects, caption.track_id)
    if primary is None:
        return {}
    labels = {normalise_text(label) for label in vehicle_labels}
    if normalise_text(primary.label) not in labels:
        return {}
    return {primary.track_id: attributes}


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #


class CaptionBackend(Protocol):
    """Minimal interface shared by the real models and the test fake."""

    name: str

    def caption(self, image: Any, prompt: str) -> str:
        """Return one caption for a BGR frame."""
        ...

    def close(self) -> None:
        """Release the model."""
        ...


def configure_torch_threads(requested: int) -> int:
    """Set torch's intra-op thread count and return the effective value.

    ``requested=0`` leaves torch's own default alone. A concrete number
    makes the caption latency reproducible and comparable with
    ``scripts/compare_captioners.py``, which reads the same setting.

    The call is safe to repeat and never raises: torch refuses to change the
    thread count in some states, and a caption must not fail because of that.
    A repeated call with the value already in force is a no-op, because
    ``torch.set_num_threads`` is documented as unsafe once parallel work has
    started.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a vision dependency
        return 0
    if requested > 0:
        try:
            if int(torch.get_num_threads()) != requested:
                torch.set_num_threads(requested)
        except (RuntimeError, ValueError) as exc:  # pragma: no cover - rare
            logger.warning("could not set torch threads to %d: %s", requested, exc)
    return int(torch.get_num_threads())


class _HuggingFaceBackend:
    """Shared device/dtype resolution and image conversion for HF models."""

    name: str

    def __init__(self, cfg: AppConfig, model_id: str, revision: str | None) -> None:
        self._cfg = cfg
        self.name = model_id
        self._revision = revision
        self._torch = self._import_torch()
        # Set the thread count before the weights are loaded so the measured
        # latency belongs to the configured thread budget.
        self.torch_threads = configure_torch_threads(cfg.vision.captioner.torch_threads)
        self._device = self._resolve_device(cfg.vision.captioner.device)
        self._dtype = self._resolve_dtype(cfg.vision.captioner.dtype)

    @staticmethod
    def _import_torch() -> Any:
        import torch

        return torch

    def _resolve_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        return "cuda" if self._torch.cuda.is_available() else "cpu"

    def _resolve_dtype(self, requested: str) -> Any:
        if requested == "float32":
            return self._torch.float32
        if requested == "bfloat16":
            return self._torch.bfloat16
        if requested == "auto":
            return (
                self._torch.bfloat16
                if self._device == "cuda"
                else self._torch.float32
            )
        raise ValueError(f"unsupported vision.captioner.dtype: {requested}")

    @staticmethod
    def _to_pil(image: Any) -> Any:
        import cv2
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)


class SmolVLMCaptioner(_HuggingFaceBackend):
    """SmolVLM2 image captioner, loaded lazily on the configured device."""

    def __init__(self, cfg: AppConfig, model_id: str, revision: str | None) -> None:
        super().__init__(cfg, model_id, revision)
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            model_id, revision=revision
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=self._dtype,
        )
        self._model.to(self._device)
        self._model.eval()

    def caption(self, image: Any, prompt: str) -> str:
        pil = self._to_pil(image)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self._processor(text=text, images=[pil], return_tensors="pt")
        inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self._cfg.vision.captioner.max_new_tokens,
                do_sample=False,
                num_beams=1,
            )
        prompt_length = inputs["input_ids"].shape[1]
        decoded = self._processor.batch_decode(
            generated[:, prompt_length:], skip_special_tokens=True
        )
        return decoded[0].strip() if decoded else ""

    def close(self) -> None:
        self._model = None


class Florence2Captioner(_HuggingFaceBackend):
    """Florence-2 captioner. Remote code is opt-in and revision-pinned."""

    def __init__(self, cfg: AppConfig, model_id: str, revision: str | None) -> None:
        captioner = cfg.vision.captioner
        if not captioner.allow_remote_code:
            raise ValueError(
                "Florence-2 needs vision.captioner.allow_remote_code=true"
            )
        if not revision:
            raise ValueError("Florence-2 requires a pinned revision")
        super().__init__(cfg, model_id, revision)
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            dtype=self._dtype,
        )
        self._model.to(self._device)
        self._model.eval()

    def caption(self, image: Any, prompt: str) -> str:
        task = self._cfg.vision.captioner.florence_task
        pil = self._to_pil(image)
        inputs = self._processor(text=task, images=pil, return_tensors="pt")
        inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self._torch.inference_mode():
            generated = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=self._cfg.vision.captioner.max_new_tokens,
                do_sample=False,
                num_beams=1,
            )
        text = self._processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = self._processor.post_process_generation(
            text, task=task, image_size=(pil.width, pil.height)
        )
        caption = parsed.get(task, text) if isinstance(parsed, dict) else text
        return str(caption).strip()

    def close(self) -> None:
        self._model = None


def build_backend(cfg: AppConfig) -> CaptionBackend | None:
    """Construct the configured backend, or ``None`` for template-only mode."""
    captioner = cfg.vision.captioner
    backend = captioner.backend
    if backend == "template":
        return None
    if backend == "auto":
        backend = (
            "florence2" if "florence" in captioner.model.lower() else "smolvlm"
        )
    if backend == "florence2":
        return Florence2Captioner(
            cfg, captioner.model, captioner.model_revision
        )
    if backend == "smolvlm":
        return SmolVLMCaptioner(cfg, captioner.model, captioner.model_revision)
    raise ValueError(f"unknown vision.captioner.backend: {backend}")


# --------------------------------------------------------------------------- #
# Captioner
# --------------------------------------------------------------------------- #


class Captioner:
    """Select caption candidates, enforce the budget, caption and cache.

    Parameters:
        cfg: the resolved application config.
        backend: optional backend. Tests inject a fake; production leaves it
            ``None`` so :func:`build_backend` constructs the configured model.
        video_path: clip used for the persistent cache key. Defaults to
            ``cfg.vision.video``.
        cache: optional cache. Tests use :meth:`CaptionCache.in_memory`.
        clock: optional ``perf_counter`` substitute, used by the tests.
        rss_reader: optional process-RSS reader in megabytes, used by the tests.
    """

    def __init__(
        self,
        cfg: AppConfig,
        backend: CaptionBackend | None = None,
        *,
        video_path: Path | None = None,
        cache: CaptionCache | None = None,
        clock: Callable[[], float] | None = None,
        rss_reader: Callable[[], float] | None = None,
    ) -> None:
        self._cfg = cfg
        self._captioner = cfg.vision.captioner
        self._events = set(self._captioner.events)
        self._vehicle_labels = {
            normalise_text(label) for label in self._captioner.vehicle_labels
        }
        self._clock = clock or time.perf_counter
        self._rss_reader = rss_reader or self._default_rss
        self._in_process: dict[int, Caption] = {}
        self._warmup_done = False
        self._ambient_used = 0
        self._event_used = 0
        self._ambient_quota = self._captioner.max_captions // 2
        self._event_quota = self._captioner.max_captions - self._ambient_quota
        self.stats = CaptionerStats()

        self.stats.baseline_rss_mb = self._rss_reader()
        self.stats.peak_rss_mb = self.stats.baseline_rss_mb
        self._backend = backend if backend is not None else build_backend(cfg)
        self._real_enabled = (
            self._backend is not None and self._captioner.backend != "template"
        )
        self.stats.after_load_rss_mb = self._rss_reader()
        self.stats.peak_rss_mb = max(
            self.stats.baseline_rss_mb, self.stats.after_load_rss_mb
        )

        if cache is not None:
            self._cache = cache
        elif self._real_enabled:
            self._cache = CaptionCache.from_config(
                cfg, Path(video_path or cfg.vision.video)
            )
        else:
            self._cache = CaptionCache.in_memory()

        logger.info(
            "captioner ready: backend=%s model=%s cap=%d ambient_quota=%d "
            "event_quota=%d events=%s",
            type(self._backend).__name__ if self._backend else "template",
            self._backend.name if self._backend else "template",
            self._captioner.max_captions,
            self._ambient_quota,
            self._event_quota,
            sorted(self._events),
        )

    # -- planning ----------------------------------------------------------- #

    def plan(self, tracked_upper_bound: int) -> CaptionPlan:
        """Return the upfront caption count and time estimate.

        The upper bound is the number of tracked frames in the clip, which is
        known before decoding (``ceil(duration_s * tracking_fps)``). The
        estimate is deliberately conservative: every possible frame at the
        measured per-caption cost, capped by ``max_captions``.
        """
        bound = max(0, int(tracked_upper_bound))
        planned = min(self._captioner.max_captions, bound)
        estimated = planned * self._captioner.expected_latency_s
        over = estimated > self._captioner.max_caption_minutes * 60.0
        if over:
            logger.warning(
                "caption plan exceeds budget: %d captions ~%.0fs > %.0fs; "
                "the hard cap still applies",
                planned,
                estimated,
                self._captioner.max_caption_minutes * 60.0,
            )
        logger.info(
            "caption plan: upper_bound=%d planned=%d estimate=%.1fs",
            bound,
            planned,
            estimated,
        )
        return CaptionPlan(
            upper_bound=bound,
            planned=planned,
            estimated_s=estimated,
            over_budget=over,
        )

    # -- selection ---------------------------------------------------------- #

    def trigger(self, detections: FrameDetections) -> str | None:
        """Return the first configured trigger for a frame, or ``None``."""
        present = {event.kind for event in detections.events}
        for kind in _EVENT_TRIGGERS:
            if kind in self._events and kind in present:
                return kind
        if "motion" in self._events and detections.motion:
            return "motion"
        if "baseline" in self._events and detections.is_baseline:
            return "baseline"
        return None

    def _reserve(self, trigger: str) -> bool:
        """Consume one slot from the trigger's bucket, or refuse it."""
        if self._ambient_used + self._event_used >= self._captioner.max_captions:
            return False
        if trigger in _AMBIENT_TRIGGERS:
            if self._ambient_used >= self._ambient_quota:
                return False
            self._ambient_used += 1
            return True
        if self._event_used >= self._event_quota:
            return False
        self._event_used += 1
        return True

    def _release(self, trigger: str) -> None:
        """Return a reserved slot when a model call produced no caption."""
        if trigger in _AMBIENT_TRIGGERS:
            self._ambient_used = max(0, self._ambient_used - 1)
        else:
            self._event_used = max(0, self._event_used - 1)

    # -- captioning --------------------------------------------------------- #

    def caption(
        self,
        frame: SampledFrame,
        detections: FrameDetections,
        zone: str | None = None,
    ) -> Caption:
        """Return one caption for a frame, real or template.

        The method always returns a caption. A frame with no trigger, no
        remaining budget, or an empty model response gets the deterministic
        template caption instead of an empty string.
        """
        trigger = self.trigger(detections)
        cached = self._in_process.get(frame.index)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached
        if trigger is None or not self._real_enabled:
            return self._template(frame, detections, zone, trigger)

        stored = self._cache.get(frame.index)
        if stored:
            caption = self._make_caption(
                frame, detections, stored, trigger, latency=0.0, cached=True
            )
            self.stats.cache_hits += 1
            self._in_process[frame.index] = caption
            return caption

        if not self._reserve(trigger):
            return self._template(frame, detections, zone, trigger)

        self.stats.candidates += 1
        started = self._clock()
        text = self._backend.caption(frame.image, self._captioner.prompt)  # type: ignore[union-attr]
        elapsed = self._clock() - started
        text = " ".join(str(text).split())
        if not text:
            logger.warning(
                "empty caption from %s at frame %d; using template",
                self._backend.name,  # type: ignore[union-attr]
                frame.index,
            )
            self._release(trigger)
            return self._template(frame, detections, zone, trigger)

        if not self._warmup_done:
            self.stats.warmup_s = elapsed
            self._warmup_done = True
        else:
            self.stats.record_latency(elapsed)
        self._cache.put(frame.index, text)
        self._cache.flush()

        if trigger in _AMBIENT_TRIGGERS:
            self.stats.ambient_captions += 1
        else:
            self.stats.event_captions += 1
        self.stats.real_captions += 1
        self.stats.peak_rss_mb = max(self.stats.peak_rss_mb, self._rss_reader())

        caption = self._make_caption(
            frame, detections, text, trigger, latency=elapsed
        )
        self._in_process[frame.index] = caption
        return caption

    def _make_caption(
        self,
        frame: SampledFrame,
        detections: FrameDetections,
        text: str,
        trigger: str,
        *,
        latency: float | None,
        cached: bool = False,
    ) -> Caption:
        return Caption(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            text=text,
            vlm_model=self._backend.name if self._backend else "template",  # type: ignore[union-attr]
            trigger=trigger,
            track_id=self._event_track(detections, trigger),
            latency_s=latency,
            cached=cached,
        )

    @staticmethod
    def _event_track(detections: FrameDetections, trigger: str) -> int | None:
        for event in detections.events:
            if event.kind == trigger:
                return event.track_id
        return None

    def _template(
        self,
        frame: SampledFrame,
        detections: FrameDetections,
        zone: str | None,
        trigger: str | None,
    ) -> Caption:
        self.stats.template_captions += 1
        return Caption(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            text=template_caption(detections.objects, zone),
            vlm_model="template",
            trigger=trigger or "none",
        )

    def attributes(
        self, detections: FrameDetections, caption: Caption
    ) -> dict[int, dict[str, str]]:
        """Parsed make/type for the caption, restricted to a vehicle primary."""
        return caption_attributes(
            detections.objects, caption, self._vehicle_labels
        )

    # -- lifecycle ---------------------------------------------------------- #

    def _default_rss(self) -> float:
        try:
            import psutil
        except ImportError:  # pragma: no cover - psutil is a vision dependency
            return 0.0
        return psutil.Process().memory_info().rss / 1e6

    def close(self) -> None:
        """Flush the cache and release the backend. Safe to call twice."""
        self._cache.flush()
        if self._backend is not None:
            self._backend.close()
        self._backend = None
        self._real_enabled = False

    def __enter__(self) -> Captioner:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
