"""Attribute extraction: colour from pixels, make/type from a caption.

The pipeline has two attribute sources and keeps them separate on purpose:

* **colour** is measured from the object crop (:func:`dominant_color`);
* **make** and **type** are parsed from the VLM caption
  (:func:`parse_make_and_type`).

Both return only what they are confident about. A caption that never names a
manufacturer yields **no** ``make`` key at all, so ``Detection.signature()`` and
the re-entry rule see a genuinely absent attribute rather than an empty string
pretending to be one.

The type words mirror the simulator's labels (``truck``, ``van``, ``person`` …)
and the make table mirrors its attribute vocabulary (``ford f150``,
``delivery van``) plus common manufacturers. Those tables are vocabulary, not
thresholds; the tunables — saturation floor, central fraction and the
black/white value bands — all live under ``vision.attributes`` in
``config.yaml``.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from ..models import normalise_text

__all__ = ["dominant_color", "parse_make_and_type"]

# --------------------------------------------------------------------------- #
# Colour
# --------------------------------------------------------------------------- #

#: OpenCV hue bands (0-179) mapped to the project's colour vocabulary. Red
#: wraps around the circle, so it appears at both ends.
_HUE_RANGES: tuple[tuple[float, float, str], ...] = (
    (0.0, 10.0, "red"),
    (10.0, 22.0, "orange"),
    (22.0, 33.0, "yellow"),
    (33.0, 85.0, "green"),
    (85.0, 100.0, "teal"),
    (100.0, 130.0, "blue"),
    (130.0, 160.0, "purple"),
    (160.0, 170.0, "pink"),
    (170.0, 180.0, "red"),
)

#: Hues at or above this are the red end of the circle; they are shifted to
#: negative values before taking the median so a red crop does not average
#: across the circle into blue.
_RED_WRAP_HUE = 170.0


def dominant_color(
    crop: np.ndarray,
    *,
    min_saturation: float,
    central_fraction: float,
    black_max_value: float,
    white_min_value: float,
) -> str | None:
    """Name the dominant colour of the central region of a BGR crop.

    Only the middle ``central_fraction`` of the box is sampled, because the
    edges of a detector box usually contain background. Pixels whose HSV
    saturation reaches ``min_saturation`` are chromatic: their median hue is
    mapped to a palette word, with the red band unwrapped first so red does not
    average into blue. If no pixel is saturated enough, the crop is achromatic
    and classified by its median value: ``black`` at or below
    ``black_max_value``, ``white`` at or above ``white_min_value``, and ``grey``
    in between.

    Args:
        crop: an ``(H, W, 3)`` ``uint8`` BGR image, as OpenCV decodes it.
        min_saturation: HSV saturation floor, ``0-255`` (from
            ``vision.attributes.min_saturation``).
        central_fraction: fraction of the box taken from its centre,
            ``(0, 1]`` (from ``vision.attributes.central_fraction``).
        black_max_value: achromatic value at or below which the crop is
            ``black`` (from ``vision.attributes.black_max_value``).
        white_min_value: achromatic value at or above which the crop is
            ``white`` (from ``vision.attributes.white_min_value``).

    Returns:
        One of ``red``, ``orange``, ``yellow``, ``green``, ``teal``, ``blue``,
        ``purple``, ``pink``, ``white``, ``grey`` or ``black``; ``None`` for an
        empty or missing crop.

    Raises:
        ValueError: the crop is not a three-channel ``uint8`` image, or a band
            is out of range or inconsistent.
    """
    if not 0.0 <= min_saturation <= 255.0:
        raise ValueError("min_saturation must be within 0-255")
    if not 0.0 < central_fraction <= 1.0:
        raise ValueError("central_fraction must be within (0, 1]")
    if not 0.0 <= black_max_value <= 255.0:
        raise ValueError("black_max_value must be within 0-255")
    if not 0.0 <= white_min_value <= 255.0:
        raise ValueError("white_min_value must be within 0-255")
    if black_max_value >= white_min_value:
        raise ValueError("black_max_value must be below white_min_value")

    if crop is None or crop.size == 0:
        return None
    if crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("crop must be a BGR image with three channels")
    if crop.dtype != np.uint8:
        raise ValueError("crop must be uint8; convert the image before calling")

    centre = _central_region(crop, central_fraction)
    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    mask = saturation >= min_saturation
    if np.any(mask):
        hues = hsv[:, :, 0][mask].astype(np.float32)
        wrapped = np.where(hues >= _RED_WRAP_HUE, hues - 180.0, hues)
        hue = float(np.median(wrapped))
        if hue < 0.0:
            hue += 180.0
        return _hue_name(hue)

    value = float(np.median(hsv[:, :, 2]))
    if value <= black_max_value:
        return "black"
    if value >= white_min_value:
        return "white"
    return "grey"


def _central_region(crop: np.ndarray, fraction: float) -> np.ndarray:
    """Return the middle ``fraction`` of a crop, at least one pixel wide/tall."""
    height, width = crop.shape[:2]
    centre_h = max(1, round(height * fraction))
    centre_w = max(1, round(width * fraction))
    top = (height - centre_h) // 2
    left = (width - centre_w) // 2
    return crop[top : top + centre_h, left : left + centre_w]


def _hue_name(hue: float) -> str:
    """Map a 0-180 hue to the nearest palette word."""
    for low, high, name in _HUE_RANGES:
        if low <= hue < high:
            return name
    # Hue is in [0, 180) after wrapping, so this is only a numerical guard.
    return "red"


# --------------------------------------------------------------------------- #
# Make and type
# --------------------------------------------------------------------------- #

#: ``(canonical make, caption alias)``. Longer aliases win, so "ford f150"
#: beats a bare "ford". Canonical strings match the simulator's attributes.
_MAKE_ALIASES: tuple[tuple[str, str], ...] = (
    ("ford f150", "ford f150"),
    ("ford f150", "ford f-150"),
    ("ford f150", "f150"),
    ("ford f150", "f-150"),
    ("delivery van", "delivery van"),
    ("alfa romeo", "alfa romeo"),
    ("aston martin", "aston martin"),
    ("land rover", "land rover"),
    ("range rover", "range rover"),
    ("rolls royce", "rolls royce"),
    ("mercedes-benz", "mercedes-benz"),
    ("mercedes-benz", "mercedes benz"),
    ("mercedes-benz", "mercedes"),
    ("chevrolet", "chevrolet"),
    ("chevrolet", "chevy"),
    ("volkswagen", "volkswagen"),
    ("volkswagen", "vw"),
    ("ford", "ford"),
    ("toyota", "toyota"),
    ("honda", "honda"),
    ("tesla", "tesla"),
    ("bmw", "bmw"),
    ("audi", "audi"),
    ("nissan", "nissan"),
    ("hyundai", "hyundai"),
    ("kia", "kia"),
    ("volvo", "volvo"),
    ("jeep", "jeep"),
    ("dodge", "dodge"),
    ("subaru", "subaru"),
    ("mazda", "mazda"),
    ("lexus", "lexus"),
    ("peugeot", "peugeot"),
    ("renault", "renault"),
    ("vauxhall", "vauxhall"),
    ("fiat", "fiat"),
    ("citroen", "citroen"),
    ("skoda", "skoda"),
    ("porsche", "porsche"),
    ("jaguar", "jaguar"),
    ("suzuki", "suzuki"),
    ("mitsubishi", "mitsubishi"),
    ("chrysler", "chrysler"),
    ("cadillac", "cadillac"),
    ("ram", "ram"),
)

#: ``(canonical type, caption alias)``. Canonical types match the simulator's
#: object labels; longer aliases win, so "pickup truck" beats "truck".
_TYPE_ALIASES: tuple[tuple[str, str], ...] = (
    ("truck", "pickup truck"),
    ("truck", "pickup"),
    ("truck", "truck"),
    ("truck", "lorry"),
    ("van", "minivan"),
    ("van", "van"),
    ("car", "estate car"),
    ("car", "hatchback"),
    ("car", "sedan"),
    ("car", "saloon"),
    ("car", "suv"),
    ("car", "taxi"),
    ("car", "car"),
    ("motorcycle", "motorcycle"),
    ("motorcycle", "motorbike"),
    ("motorcycle", "scooter"),
    ("bicycle", "bicycle"),
    ("bicycle", "bike"),
    ("bus", "coach"),
    ("bus", "bus"),
    ("person", "person"),
    ("person", "people"),
    ("person", "human"),
    ("person", "man"),
    ("person", "woman"),
    ("person", "child"),
)


def _compile_aliases(
    aliases: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str, re.Pattern[str]], ...]:
    """Compile aliases to word-boundary patterns, tolerating extra whitespace."""
    compiled = []
    for canonical, alias in aliases:
        body = r"\s+".join(re.escape(part) for part in alias.split())
        compiled.append((canonical, alias, re.compile(rf"\b{body}\b")))
    return tuple(compiled)


_MAKE_PATTERNS = _compile_aliases(_MAKE_ALIASES)
_TYPE_PATTERNS = _compile_aliases(_TYPE_ALIASES)


def _best_match(text: str, patterns: tuple[tuple[str, str, re.Pattern[str]], ...]) -> str | None:
    """Return the canonical value of the longest alias present in ``text``."""
    best: tuple[str, str] | None = None
    for canonical, alias, pattern in patterns:
        if pattern.search(text) and (best is None or len(alias) > len(best[1])):
            best = (canonical, alias)
    return None if best is None else best[0]


def parse_make_and_type(caption: str | None) -> dict[str, str]:
    """Extract ``make`` and ``type`` from a free-text caption.

    The caption is normalised with the project's own
    :func:`drone_agent.models.normalise_text`, so casing and spacing match the
    rest of the system. Only attributes actually present are returned: a
    caption that never names a manufacturer produces no ``make`` key, which is
    what keeps a blank make genuinely absent rather than an empty string.

    Args:
        caption: the VLM caption, or ``None``.

    Returns:
        A dict with any of ``{"make": ..., "type": ...}``. Empty for a blank or
        object-free caption.
    """
    if not caption:
        return {}
    text = normalise_text(caption)
    if not text:
        return {}

    result: dict[str, str] = {}
    make = _best_match(text, _MAKE_PATTERNS)
    if make is not None:
        result["make"] = make
    vehicle_type = _best_match(text, _TYPE_PATTERNS)
    if vehicle_type is not None:
        result["type"] = vehicle_type
    return result
