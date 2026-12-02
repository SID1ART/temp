# Feature Specification

## Value to Property Owners

A drone security analyst agent turns routine aerial patrols into an auditable,
queryable security record — without a human watching a screen for 25 minutes.

**Before:** A guard reviews footage after an incident, scrubbing through hours
of video to find "when did that truck enter?"

**After:** The agent answers: *"The blue Ford F150 entered the main gate at
23:56 and again at 00:09. It dwelled 47 seconds at the dock at 00:12. No
restricted-zone entries. Battery warned at 19% at 00:13."*

**Value delivered:**

1. **Time to answer** — seconds instead of hours of manual review.
2. **Consistency** — the same rules apply every patrol; no fatigue, no missed
   events.
3. **Auditability** — every alert cites a frame ID and UTC timestamp; the
   annotated video shows exactly what the model saw.
4. **Cost** — runs on a single CPU box; no GPU, no cloud API for the core
   pipeline (only the optional LLM agent needs an API key).

---

## Requirement 1: Deterministic Patrol Simulation & Rule Evaluation

**User story:** As a property owner, I want a simulated 25-minute patrol that
exercises every rule so I can verify the system works before deploying a real
drone.

**Acceptance criteria:**

- `simulate` writes 294 frames (293 unique) with telemetry (GPS, altitude,
  battery), detections and scripted anomalies (out-of-order, duplicate,
  altitude spike, telemetry gap).
- `ingest` loads frames, evaluates all rules, inserts into SQLite.
- `alerts` lists every firing with rule ID, severity, message, episode ID,
  zone, track ID, frame ID and machine-readable evidence JSON.
- `--explain` prints the evidence JSON for every alert.
- `query --object "blue f150"` returns the two visits (23:56–00:02, 00:09–00:09).
- `visits --subject "blue f150"` returns count = 2.
- `summary --write` produces interval (1 min), rolling (5 min) and final
  summaries; one-sentence summary names the most severe alert.
- Re-running produces identical output (seeded simulator, greedy VLM decode).
- The three drone-health rules (battery, altitude, telemetry gap) fire on
  schedule; the four detection rules (night_person, loitering,
  restricted_zone_entry, vehicle_reentry) fire on their scripted events.

**Implemented in:** `simulator.py`, `ingest.py`, `rules.py`, `db.py`,
`search.py`, `summarizer.py`, `cli.py` (simulate, ingest, alerts, query,
visits, summary), `demo.py` (pipeline scenario).

---

## Requirement 2: Real Video Clip Pipeline

**User story:** As a property owner, I want to drop my own MP4 clip into the
system and get the same searchable, auditable output as the simulated patrol.

**Acceptance criteria:**

- `process-video --video data/clip.mp4` runs the full pipeline:
  - FrameSampler at 10 fps (configurable), motion/baseline flags.
  - Detector (YOLO + ByteTrack) at tracking rate, zones + dwell timers.
  - Captioner (SmolVLM2-500M) on event frames + ambient budget; template
    fallback for the rest.
  - Synthetic telemetry (UTC clock from frame index, linear battery decay,
    fixed position).
  - Frames written to `data/video.db` (never mixed with `data/drone.db`).
  - Annotated video written to `data/output/clip_annotated.mp4` (zones,
    boxes, track IDs, dwell timers, real captions only).
  - Gating stats printed: frames read/tracked/motion/skipped/VLM/template/
    cached/saved/detections/torch threads/elapsed.
  - Caption latency measured and compared to `scripts/compare_captioners.py`.
- `query --db data/video.db --object "person"` returns captioned frames.
- `alerts --db data/video.db --explain` shows evidence.
- `summary --db data/video.db` produces the same summary levels.
- Annotated video plays back (OpenCV decode test in CI).
- Caption cache in `data/cache/` makes re-runs free (keyed by video hash +
  model + revision + prompt + frame index).
- `demo --scenario video --fast` runs 6 steps: reset, caption plan, process,
  gating stats, search, alerts/summary, model comparison table.
- Public sample clip (`solutions_ci_demo.mp4`) is a wiring check only:
  licence unverified, not drone footage, must not appear in final recordings.

**Implemented in:** `vision/sampler.py`, `vision/detector.py`,
`vision/captioner.py`, `vision/telemetry.py`, `vision/annotate.py`,
`vision/pipeline.py`, `cli.py` (process-video, --db on all read commands),
`demo.py` (video scenario), `scripts/compare_captioners.py`.

---

## Requirement 3: Searchable, Agent-Queryable Record

**User story:** As a property owner, I want to ask questions about a patrol
or clip in natural language and get answers grounded in frame evidence.

**Acceptance criteria:**

- `search "person near the dock"` — semantic search returns frames with
  similarity scores (sqlite-vec + MiniLM).
- `search "blue f150 at the gate" --hybrid` — FTS + vector rank fusion.
- `query --object "blue f150"` — free-text object lookup (label + attributes).
- `agent --show-tools` lists 6 read-only tools:
  `search_frames`, `search_frames_semantic`, `get_frame_context`,
  `get_visits`, `get_alerts`, `get_summary`.
- `agent "How many times did the blue F150 enter?"` — agent calls tools,
  cites frame IDs and UTC timestamps, answers "2 visits".
- Without LLM key: deterministic one-sentence summary printed, no fake LLM
  answer.
- Vector backend: `sqlite-vec` when available, numpy fallback otherwise;
  active backend always printed.
- Hashing embedder (test-only) explicitly labeled "not semantic".

**Implemented in:** `embeddings.py` (MiniLM, Hashing), `search.py` (fts,
vector, hybrid), `agent/tools.py` (6 tools), `agent/agent.py` (LangGraph),
`cli.py` (search, agent), `demo.py` (search-agent scenario).

---

## What Is Explicitly Out of Scope

| Feature | Reason |
|---------|--------|
| Live drone telemetry ingest | Prototype scope is file-based (simulation + clip) |
| Multi-camera fusion | Single camera per clip; multi-clip is a concat problem |
| Real-time alerting | Batch-oriented; streaming would need a message bus |
| Multi-tenancy / RBAC | Single property per database; multi-site is a deployment concern |
| Custom rule authoring UI | Rules live in `rules.py`; author-owned, not user-editable |
| Mobile app / web dashboard | CLI + annotated video + JSON export cover review needs |
| Training / fine-tuning | Uses off-the-shelf YOLO + SmolVLM2; no data labelling pipeline |

---

## Configuration Knobs (All in `config.yaml`)

| Section | Key Decisions |
|---------|---------------|
| `simulator` | `seed`, `duration_min`, `frame_interval_s`, anomaly schedule |
| `rules` | `min_confidence: 0.60`, `cooldown_seconds: 300`, `night_window`, `loitering.dwell_seconds: 45`, `reentry.window_minutes: 15`, `absence_seconds: 60` |
| `vision` | `tracking_fps: 10`, `diff_threshold`, `detector.conf: 0.30`, `captioner.max_captions: 50`, `torch_threads: 12`, `zones` (normalised polygons) |
| `embeddings` | `backend: st` (MiniLM) or `hashing` (tests) |
| `vector` | `backend: auto` (sqlite-vec → numpy) |
| `summaries` | `interval_seconds: 60`, `rolling_seconds: 300` |
| `demo` | `pause_seconds: 3`, `seed: 7` |
| `benchmark` | `frame_counts: [10000, 50000, 100000]`, `batch_size: 1000`, `repeats: 20` |

---

## Demo Script (Reviewer Checklist)

| Video | Command | Key Frames |
|-------|---------|------------|
| 1 — Pipeline | `demo --scenario pipeline --fast` | simulate, ingest (8 alerts), alerts table, explain, summary |
| 2 — Video | `demo --scenario video --fast` | reset video DB, caption plan, gating stats, search, alerts, comparison table |
| 3 — Search+Agent | `demo --scenario search-agent --fast` | semantic, hybrid, object search, alerts, summary, agent |
| 4 — Benchmark | `demo --scenario benchmark --fast` | 10k/50k/100k insert+index+query tables |

**Honesty checks:** no LLM answer without key; hash embedder labeled test-only;
torch threads printed; model comparison step not cut when file missing.

---

## Acceptance Test (Run All)

```powershell
# Fresh venv, full stack
python -m venv venv-test
venv-test\Scripts\python.exe -m pip install -r requirements.txt
venv-test\Scripts\python.exe -m pytest -m "not rules_core" -q    # 324 passed
venv-test\Scripts\python.exe -m pytest -m rules_core -q           # 14 passed
venv-test\Scripts\python.exe -m ruff check src tests scripts      # clean

# Quick demos
venv-test\Scripts\python.exe -m drone_agent demo --scenario pipeline --fast
venv-test\Scripts\python.exe -m drone_agent demo --scenario video --fast
venv-test\Scripts\python.exe -m drone_agent demo --scenario search-agent --fast
venv-test\Scripts\python.exe -m drone_agent demo --scenario benchmark --fast
```