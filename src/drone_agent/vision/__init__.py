"""Vision pipeline for the real-video upgrade (Phase 3).

Submodules are imported on demand, so the core install — which has no OpenCV —
can import :mod:`drone_agent` and every non-vision test without the vision
extras. Import the submodule you need directly::

    from drone_agent.vision.sampler import FrameSampler

Phase 3a ships ``sampler`` and ``attributes``; Phase 3b adds ``detector``.
``captioner``, ``pipeline``, ``annotate`` and ``compare`` arrive in later Phase 3
groups.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "Detector",
    "DetectorStats",
    "FrameDetections",
    "FrameSampler",
    "SampledFrame",
    "SamplerStats",
    "TrackedObject",
    "VisionEvent",
    "dominant_color",
    "parse_make_and_type",
]

#: Public name -> submodule that defines it.
_LAZY: dict[str, str] = {
    "Detector": "detector",
    "DetectorStats": "detector",
    "FrameDetections": "detector",
    "FrameSampler": "sampler",
    "SampledFrame": "sampler",
    "SamplerStats": "sampler",
    "TrackedObject": "detector",
    "VisionEvent": "detector",
    "dominant_color": "attributes",
    "parse_make_and_type": "attributes",
}


def __getattr__(name: str) -> Any:
    """Import a public name from its submodule on first access."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
