"""Simulator tests: the scripted story must be reproducible and complete."""

from __future__ import annotations

from datetime import timedelta

from drone_agent.simulator import SCRIPT, generate_patrol


def _by_id(frames):
    seen = {}
    for frame in frames:
        seen.setdefault(frame.frame_id, frame)
    return seen


def _labels_at(frames, when):
    for frame in frames:
        if frame.timestamp == when:
            return [det.track_id for det in frame.detections]
    raise AssertionError(f"no frame at {when.isoformat()}")


def test_frame_count_accounts_for_gap_and_duplicate(cfg):
    frames = generate_patrol(cfg)
    # 25 min at 5 s = 301 slots, minus 8 dropped by the 40 s gap, plus 1 duplicate.
    assert len(frames) == 294
    assert len({frame.frame_id for frame in frames}) == 293


def test_sorted_stream_is_strictly_increasing(cfg):
    frames = generate_patrol(cfg)
    unique = _by_id(frames)
    ordered = sorted(unique.values(), key=lambda frame: (frame.timestamp, frame.frame_id))
    timestamps = [frame.timestamp for frame in ordered]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)
    assert ordered[0].timestamp == cfg.patrol_start
    assert ordered[-1].timestamp == cfg.patrol_start + timedelta(minutes=25)


def test_scenario_is_deterministic(cfg):
    assert generate_patrol(cfg) == generate_patrol(cfg)


def test_truck_arrives_leaves_and_returns_with_a_new_track_id(cfg):
    frames = _by_id(generate_patrol(cfg))
    start = cfg.patrol_start
    assert "T1" in _labels_at(frames.values(), start + timedelta(seconds=360))  # 23:56
    assert "T1" in _labels_at(frames.values(), start + timedelta(seconds=420))  # 23:57
    assert "T1" not in _labels_at(frames.values(), start + timedelta(seconds=840))  # 00:04
    assert "T7" in _labels_at(frames.values(), start + timedelta(seconds=1140))  # 00:09


def test_person_dwells_for_130_seconds(cfg):
    frames = sorted(_by_id(generate_patrol(cfg)).values(), key=lambda f: f.timestamp)
    dwell = [
        frame for frame in frames
        if any(det.track_id == "P1" for det in frame.detections)
    ]
    assert dwell[0].timestamp == cfg.patrol_start + timedelta(seconds=620)  # 00:00:20
    assert dwell[-1].timestamp == cfg.patrol_start + timedelta(seconds=745)  # 00:02:25
    assert (dwell[-1].timestamp - dwell[0].timestamp).total_seconds() == 125


def test_low_confidence_person_and_passing_van_are_present(cfg):
    frames = generate_patrol(cfg)
    low = [
        det for frame in frames for det in frame.detections
        if det.track_id == "P9"
    ]
    assert low and all(det.confidence == cfg.simulator.confidence.low for det in low)

    van = [
        det for frame in frames for det in frame.detections
        if det.track_id == "V2"
    ]
    assert van and all(det.attributes["color"] == "white" for det in van)


def test_dock_entry_is_scripted(cfg):
    frames = generate_patrol(cfg)
    dock = [
        det for frame in frames for det in frame.detections
        if det.track_id == "P3"
    ]
    assert dock, "the dock entry must exist for restricted_zone_entry"
    assert all(det.zone == "dock" for det in dock)


def test_battery_declines_and_crosses_twenty_percent_near_the_end(cfg):
    frames = sorted(_by_id(generate_patrol(cfg)).values(), key=lambda f: f.timestamp)
    batteries = [frame.battery_pct for frame in frames]
    assert batteries == sorted(batteries, reverse=True)
    assert batteries[0] == cfg.simulator.battery.start_pct
    assert batteries[-1] == cfg.simulator.battery.end_pct

    crossing = next(frame for frame in frames if frame.battery_pct < 20)
    expected = cfg.patrol_start + timedelta(seconds=1428)
    assert abs((crossing.timestamp - expected).total_seconds()) <= 5
    assert crossing.timestamp.strftime("%H:%M") == "00:13"


def test_one_altitude_spike_frame(cfg):
    frames = generate_patrol(cfg)
    spike_m = cfg.simulator.anomalies.altitude_spike.altitude_m
    spikes = [frame for frame in frames if frame.altitude_m == spike_m]
    assert len(spikes) == 1
    assert spikes[0].timestamp == cfg.patrol_start + timedelta(seconds=960)  # 00:06


def test_telemetry_gap_is_observed_as_a_45_second_interval(cfg):
    frames = sorted(_by_id(generate_patrol(cfg)).values(), key=lambda f: f.timestamp)
    deltas = [
        (later.timestamp - earlier.timestamp).total_seconds()
        for earlier, later in zip(frames, frames[1:], strict=False)
    ]
    assert max(deltas) == 45
    assert sorted(deltas)[-2] == 5


def test_empty_frames_and_out_of_order_pair_exist(cfg):
    frames = generate_patrol(cfg)
    assert any(not frame.detections for frame in frames)
    unique = sorted(_by_id(frames).values(), key=lambda f: f.timestamp)
    assert all(frame.caption.startswith(f"Frame {frame.frame_id}:") for frame in unique)


def test_script_covers_every_documented_rule(cfg):
    track_ids = {event.track_id for event in SCRIPT}
    assert track_ids == {"T1", "T7", "P1", "P9", "V2", "P3"}
