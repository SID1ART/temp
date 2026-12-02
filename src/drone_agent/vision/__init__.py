"""Vision pipeline for the real-video upgrade.

Submodules are imported on demand, so the core install — which has no OpenCV —
can import :mod:`drone_agent` and every non-vision test without the vision
extras. Import the submodule you need directly::

    from drone_agent.vision.sampler import FrameSampler

The package holds ``sampler`` and ``attributes`` (frame handling), ``detector``
(YOLO + ByteTrack + zones), ``captioner`` (VLM captions with a template
fallback and a cache), ``telemetry`` (synthetic clip telemetry), ``annotate``
(the annotated output video) and ``pipeline`` (the orchestrator that glues
them together).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AnnotatedWriter",
    "Caption",
    "CaptionBackend",
    "CaptionCache",
    "CaptionPlan",
    "Captioner",
    "CaptionerStats",
    "Detector",
    "DetectorStats",
    "Florence2Captioner",
    "FrameDetections",
    "FrameSampler",
    "PipelineResult",
    "PipelineStats",
    "SampledFrame",
    "SamplerStats",
    "SmolVLMCaptioner",
    "SyntheticTelemetry",
    "TelemetryPoint",
    "TrackedObject",
    "VisionEvent",
    "caption_attributes",
    "configure_torch_threads",
    "configure_ultralytics_threads",
    "dominant_color",
    "parse_make_and_type",
    "run_video_pipeline",
    "template_caption",
]

#: Public name -> submodule that defines it.
_LAZY: dict[str, str] = {
    "AnnotatedWriter": "annotate",
    "Caption": "captioner",
    "CaptionBackend": "captioner",
    "CaptionCache": "captioner",
    "CaptionPlan": "captioner",
    "Captioner": "captioner",
    "CaptionerStats": "captioner",
    "Detector": "detector",
    "DetectorStats": "detector",
    "Florence2Captioner": "captioner",
    "FrameDetections": "detector",
    "FrameSampler": "sampler",
    "PipelineResult": "pipeline",
    "PipelineStats": "pipeline",
    "SampledFrame": "sampler",
    "SamplerStats": "sampler",
    "SmolVLMCaptioner": "captioner",
    "SyntheticTelemetry": "telemetry",
    "TelemetryPoint": "telemetry",
    "TrackedObject": "detector",
    "VisionEvent": "detector",
    "caption_attributes": "captioner",
    "configure_torch_threads": "captioner",
    "configure_ultralytics_threads": "detector",
    "dominant_color": "attributes",
    "parse_make_and_type": "attributes",
    "run_video_pipeline": "pipeline",
    "template_caption": "captioner",
}


def __getattr__(name: str) -> Any:
    """Import a public name from its submodule on first access."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
