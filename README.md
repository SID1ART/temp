# Drone Security Analyst Agent

A take-home prototype of an agent that watches a simulated drone patrol, indexes
its frames, raises rule-based security alerts, and (from Phase 3) processes real
video with detection, tracking, zone dwell and vision-language captions.

Everything tunable lives in [`config.yaml`](config.yaml). No threshold, window
or path is hardcoded in the package.

## Install

Core (simulator, database, rules, search, CLI):

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -e .
```

Vision extras (detection, tracking, captions, annotation) are separate so the
core install stays small:

```bash
pip install -r requirements-vision.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Model weights download once on first use and are cached under `data/models/`.
`*.pt` is git-ignored; never commit weights.

## Quick start

```bash
python -m drone_agent simulate        # write data/patrol.json
python -m drone_agent ingest          # load it into data/drone.db
python -m drone_agent alerts          # list rule alerts
python -m drone_agent demo            # end-to-end walkthrough
```

Other commands: `query`, `search`, `visits`, `summary`, `agent` (stub until
Phase 4), `process-video` (stub until Phase 3e), `benchmark` (stub).

## Vision pipeline

Phase 3 is built in groups: sampler and attributes (3a), detector and zones
(3b), captioner (3c), pipeline and annotation (3d), CLI and demo (3e), model
comparison (3f).

### Detection confidence is deliberately below the rule gate

`vision.detector.conf` defaults to **0.30**, while `rules.min_confidence` is
**0.60**. The two thresholds answer different questions:

* the detector's job is **recall for the tracker**: a box it drops cannot be
  tracked, cannot accumulate dwell, and cannot produce a caption;
* the rule engine's job is **alert precision**: it decides which observations
  are trustworthy enough to raise an alert.

Keeping the detector gate lower keeps tracks alive through partial occlusion
and lets ByteTrack bridge a weak frame. The 0.60 rule gate still filters what
the analyst sees, so lowering the detector floor does not lower alert quality.

### Frame-based buffers scale with `vision.tracking_fps`

Two buffers are counted in frames, not seconds:

* Ultralytics ByteTrack `track_buffer` (default `30` in `bytetrack.yaml`);
* `vision.zone_max_absent_frames` (default `30`, matched to `track_buffer`).

At `vision.tracking_fps: 10` those 30 frames are about 3 seconds. If you lower
the tracking rate to 5 fps, the same buffers now span about 6 seconds; raise
the values if you need the original time tolerance. Keep
`zone_max_absent_frames` at or below the tracker's `track_buffer`, otherwise a
zone stay can outlive the track that owns it.

## Tests

```bash
pytest -m "not rules_core" -q     # everything except the author-owned rules
pytest -m rules_core -q           # fails by design until rules.py is implemented
ruff check src tests
```

The suite is offline: it uses synthetic frames and a fake detector model, never
downloads weights and never needs a network connection. The manual vision
scripts under `scripts/` are not collected by pytest.

## Licence note

Detection and tracking use [Ultralytics](https://github.com/ultralytics/ultralytics),
which is distributed under **AGPL-3.0**, and its YOLO model weights are subject
to the same terms. This matters if you plan to redistribute or host the
prototype as a service; review the licence before doing so. `supervision` is
MIT-licensed.

Captioning uses [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct),
which is **Apache-2.0** licensed. `microsoft/Florence-2-base` is **MIT**
licensed but is not usable with the transformers 5.x stack this project runs on
(its remote code expects a 4.x config field); it is configured only for
reference and the comparison falls back to SmolVLM2-256M. Model weights are
downloaded at first use and are not redistributed with this repository.
