"""Vision pipeline for the real-video upgrade (Phase 3).

Submodules are imported on demand, so the core install — which has no OpenCV —
can import :mod:`drone_agent` and every non-vision test without the vision
extras. Import the submodule you need directly::

    from drone_agent.vision.sampler import FrameSampler

Phase 3a ships ``sampler`` and ``attributes``; Phase 3b adds ``detector``;
Phase 3c adds ``captioner``. ``pipeline`` and ``annotate`` arrive in Phase 3d,
and the CLI surface in 3e.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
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
    "SampledFrame",
    "SamplerStats",
    "SmolVLMCaptioner",
    "TrackedObject",
    "VisionEvent",
    "caption_attributes",
    "dominant_color",
    "parse_make_and_type",
    "template_caption",
]

#: Public name -> submodule that defines it.
_LAZY: dict[str, str] = {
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
    "SampledFrame": "sampler",
    "SamplerStats": "sampler",
    "SmolVLMCaptioner": "captioner",
    "TrackedObject": "detector",
    "VisionEvent": "detector",
    "caption_attributes": "captioner",
    "dominant_color": "attributes",
    "parse_make_and_type": "attributes",
    "template_caption": "captioner",
}


def __getattr__(name: str) -> Any:
    """Import a public name from its submodule on first access."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
