"""Synthetic clip telemetry: deterministic UTC clock, battery and position.

A clip carries no GPS, no altitude and no battery reading. The pipeline
synthesises them so a clip can go through the same rules as a simulated
patrol. The contract these tests pin down:

* the clock starts at the configured UTC time and advances with the source
  timestamp, never with the wall clock;
* the battery falls monotonically from start to end across the clip;
* the same input always produces the same output, whatever order the frames
  arrive in.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from drone_agent.config import VisionTelemetryConfig
from drone_agent.vision.telemetry import SyntheticTelemetry


def _cfg(**overrides) -> VisionTelemetryConfig:
    base = {
        "start": datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        "lat": 51.5074,
        "lon": -0.1278,
        "altitude_m": 32.0,
        "battery_start_pct": 100.0,
        "battery_end_pct": 16.0,
        "seed": 7,
    }
    base.update(overrides)
    return VisionTelemetryConfig(**base)


def test_the_clock_starts_at_the_configured_utc_time():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    point = telemetry.at(0.0)

    assert point.timestamp == datetime(2026, 12, 2, 14, 30, tzinfo=UTC)


def test_the_clock_advances_with_the_source_timestamp():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    point = telemetry.at(2.5)

    assert point.timestamp == datetime(2026, 12, 2, 14, 30, 2, 500000, tzinfo=UTC)


def test_timestamps_are_always_utc():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    assert telemetry.at(1.0).timestamp.tzinfo is not None
    assert telemetry.at(1.0).timestamp.utcoffset().total_seconds() == 0


def test_the_battery_falls_linearly_across_the_clip():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    assert telemetry.battery_at(0.0) == pytest.approx(100.0)
    assert telemetry.battery_at(5.0) == pytest.approx(58.0)
    assert telemetry.battery_at(10.0) == pytest.approx(16.0)


def test_the_battery_never_increases():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=20.0)

    readings = [telemetry.battery_at(step / 2.0) for step in range(41)]

    assert readings == sorted(readings, reverse=True)


def test_the_battery_stays_inside_the_valid_range():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    assert 0.0 <= telemetry.battery_at(1_000.0) <= 100.0
    assert telemetry.battery_at(-5.0) == pytest.approx(100.0)


def test_a_zero_length_clip_still_reports_the_end_value():
    telemetry = SyntheticTelemetry(_cfg(), duration_s=0.0)

    assert telemetry.battery_at(0.0) == pytest.approx(16.0)


def test_the_position_is_fixed_by_default():
    """A clip has no GPS, so the shipped default must not invent movement."""
    telemetry = SyntheticTelemetry(_cfg(), duration_s=10.0)

    first = telemetry.at(0.0)
    later = telemetry.at(7.0)

    assert (first.lat, first.lon) == (later.lat, later.lon)
    assert first.lat == pytest.approx(51.5074)
    assert first.lon == pytest.approx(-0.1278)


def test_jitter_is_deterministic_and_bounded():
    cfg = _cfg(position_jitter_m=10.0)
    telemetry = SyntheticTelemetry(cfg, duration_s=10.0)

    first = telemetry.at(3.0)
    again = SyntheticTelemetry(cfg, duration_s=10.0).at(3.0)

    assert (first.lat, first.lon) == (again.lat, again.lon)
    assert abs(first.lat - cfg.lat) < 0.001
    assert abs(first.lon - cfg.lon) < 0.001


def test_jitter_does_not_depend_on_call_order():
    cfg = _cfg(position_jitter_m=10.0)
    telemetry = SyntheticTelemetry(cfg, duration_s=10.0)

    forward = [telemetry.at(step * 0.5).lat for step in range(6)]
    backward = [telemetry.at(step * 0.5).lat for step in reversed(range(6))]

    assert forward == list(reversed(backward))


def test_the_altitude_comes_from_the_config():
    telemetry = SyntheticTelemetry(_cfg(altitude_m=41.5), duration_s=10.0)

    assert telemetry.at(1.0).altitude_m == pytest.approx(41.5)
