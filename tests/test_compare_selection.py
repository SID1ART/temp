"""Offline tests for the comparison frame selector.

The comparison script is a manual tool, but its frame selection is pure logic
and must be deterministic and cover both event frames and frames with no
detections (the hallucination check). No model is loaded here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("supervision")

pytestmark = pytest.mark.vision

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_captioners.py"
_spec = importlib.util.spec_from_file_location("compare_captioners", _SCRIPT)
assert _spec is not None and _spec.loader is not None
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

select_frames = compare.select_frames


def _rows() -> list[dict]:
    """30 frames: five empty frames and events on 1, 7 and 14."""
    events = {1, 7, 14}
    empty = {2, 5, 9, 20, 25}
    return [
        {
            "index": index,
            "timestamp_s": index / 10,
            "objects": 0 if index in empty else 2,
            "events": 1 if index in events else 0,
        }
        for index in range(30)
    ]


def test_selection_is_sorted_unique_and_capped():
    chosen, _ = select_frames(_rows(), 10)

    assert len(chosen) == 10
    assert chosen == sorted(set(chosen))


def test_all_event_frames_are_selected_first():
    chosen, _ = select_frames(_rows(), 10)

    assert {1, 7, 14}.issubset(chosen)


def test_selection_includes_frames_without_detections():
    chosen, counts = select_frames(_rows(), 10)

    assert counts["no_detection"] >= 3
    assert set(chosen) & {2, 5, 9, 20, 25}


def test_target_larger_than_clip_returns_everything_once():
    chosen, _ = select_frames(_rows(), 100)

    assert chosen == list(range(30))


def test_no_detections_still_fills_the_target():
    rows = [
        {"index": index, "timestamp_s": index, "objects": 1, "events": 0}
        for index in range(12)
    ]

    chosen, counts = select_frames(rows, 6)

    assert len(chosen) == 6
    assert counts["no_detection"] == 0


def test_nonpositive_target_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        select_frames(_rows(), 0)
