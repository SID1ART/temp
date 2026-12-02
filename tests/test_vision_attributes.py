"""Attribute extraction: dominant colour from pixels, make/type from a caption.

Synthetic numpy crops only: no video, no model, no network.
"""

from __future__ import annotations

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.vision.attributes import (  # noqa: E402 - after importorskip
    dominant_color,
    parse_make_and_type,
)

pytestmark = pytest.mark.vision

MIN_SATURATION = 60.0


def _solid_bgr(bgr: tuple[int, int, int], size: int = 8) -> np.ndarray:
    crop = np.zeros((size, size, 3), dtype=np.uint8)
    crop[:] = bgr
    return crop


def _hsv(hue: int, saturation: int, value: int, size: int = 8) -> np.ndarray:
    hsv = np.zeros((size, size, 3), dtype=np.uint8)
    hsv[:] = (hue, saturation, value)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize(
    ("bgr", "expected"),
    [
        ((0, 0, 255), "red"),
        ((255, 0, 0), "blue"),
        ((0, 255, 0), "green"),
        ((0, 165, 255), "orange"),
        ((0, 255, 255), "yellow"),
    ],
)
def test_dominant_color_names_solid_crops(bgr, expected):
    assert dominant_color(_solid_bgr(bgr), min_saturation=MIN_SATURATION) == expected


def test_grey_crop_has_no_confident_colour():
    assert dominant_color(_solid_bgr((128, 128, 128)), min_saturation=MIN_SATURATION) is None


def test_min_saturation_is_honoured():
    """The same crop is grey at a high floor and blue at a low one."""
    crop = _hsv(hue=120, saturation=30, value=200)
    assert dominant_color(crop, min_saturation=60.0) is None
    assert dominant_color(crop, min_saturation=20.0) == "blue"


def test_red_wraps_around_the_hue_circle():
    """Hues near 0 and near 180 must read as red, not average into blue."""
    left = _hsv(hue=178, saturation=255, value=255)
    right = _hsv(hue=2, saturation=255, value=255)
    crop = np.concatenate([left, right], axis=1)
    assert dominant_color(crop, min_saturation=MIN_SATURATION) == "red"


def test_empty_and_missing_crops_return_none():
    assert dominant_color(None, min_saturation=MIN_SATURATION) is None
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert dominant_color(empty, min_saturation=MIN_SATURATION) is None


def test_invalid_crops_raise():
    with pytest.raises(ValueError, match="three channels"):
        dominant_color(np.zeros((4, 4), dtype=np.uint8), min_saturation=MIN_SATURATION)
    with pytest.raises(ValueError, match="uint8"):
        dominant_color(
            np.zeros((4, 4, 3), dtype=np.float32), min_saturation=MIN_SATURATION
        )
    with pytest.raises(ValueError, match="min_saturation"):
        dominant_color(_solid_bgr((0, 0, 255)), min_saturation=300)


def test_parses_a_named_make_and_type():
    caption = "A blue Ford F150 pickup truck parked at the main gate."
    assert parse_make_and_type(caption) == {"make": "ford f150", "type": "truck"}


def test_parses_the_simulators_delivery_van_vocabulary():
    caption = "A white delivery van passes once."
    assert parse_make_and_type(caption) == {"make": "delivery van", "type": "van"}


def test_caption_without_a_make_has_no_make_key():
    parsed = parse_make_and_type("A blue van parked by the gate.")
    assert parsed == {"type": "van"}
    assert "make" not in parsed


def test_caption_with_a_make_but_no_type():
    assert parse_make_and_type("A Ford parked near the gate.") == {"make": "ford"}


def test_type_only_caption():
    assert parse_make_and_type("A red car is visible.") == {"type": "car"}


def test_object_free_and_blank_captions_yield_nothing():
    assert parse_make_and_type("Frame 12: no objects detected.") == {}
    assert parse_make_and_type("") == {}
    assert parse_make_and_type(None) == {}
    assert parse_make_and_type("   \n\t ") == {}


def test_casing_and_spacing_are_normalised():
    caption = "  A  BLUE  FORD   F150  truck  "
    assert parse_make_and_type(caption) == {"make": "ford f150", "type": "truck"}


def test_substrings_are_not_treated_as_makes_or_types():
    # "affordable" contains the letters of "ford" and "carpet" contains "car",
    # but neither is a whole word.
    assert parse_make_and_type("An affordable carpet was seen.") == {}


def test_longest_type_alias_wins():
    # "pickup truck" is a truck; "pickup" alone must not become a type of its own.
    assert parse_make_and_type("A pickup truck.") == {"type": "truck"}
