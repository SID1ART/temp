# PROJECT BRIEF: Drone Security Analyst Agent

## 1. What this is
A take-home assignment for an AI Engineer role. I am building a prototype
"Drone Security Analyst Agent" for a docked drone that patrols a fixed
property daily. It ingests telemetry plus video frames, logs what it sees,
raises rule-based alerts, indexes every frame for later search, and exposes
an LLM agent that answers analyst questions.

## 2. End goal
A runnable, well-tested, well-documented Python repo that a reviewer can
clone and run in minutes with NO cloud setup (only an optional LLM API key).
It must demonstrate:
1. Processing simulated telemetry + frames (text descriptions), and a real
   short video clip as an upgrade.
2. Logging objects/events with context, e.g.
   "Blue Ford F150 spotted at garage, 00:12."
3. Real-time rule-based alerts, e.g.
   "Person loitering at main gate, 00:01."
4. A frame-by-frame index queryable by time and by object
   ("show all truck events"), plus semantic search over captions.
5. Tests (pytest) covering normal and edge cases.
6. Bonus: one-sentence video summary + follow-up Q&A agent.
7. A scalability benchmark on 10k-100k synthetic frames.

Grading: Correctness 25%, Reasoning/scalability (using context across the
video) 25%, Innovation 30%, Documentation/code quality 20%.

## 3. Ground rules (important)
- Work PHASE BY PHASE. After each phase: run the tests, show results,
  update docs/AI_USAGE_LOG.md, and STOP for my approval.
- Plan first (file-by-file), wait for approval, then implement.

- I will personally write the core logic of `rules.py` (loitering dwell,
  re-entry matching). Create the interface, dataclasses, docstrings, TODOs
  and tests for it, but do not fill in the core logic unless I say
  "you may implement rules.py".
- Never hardcode thresholds. Everything tunable lives in config.yaml.
- All timestamps are timezone-aware UTC ISO-8601 internally.
- No API keys in the repo. Read from environment / .env (gitignored).
  Provide .env.example.
- Do not copy code from other people's repos for this assignment.
- Verify current library APIs in official docs before using them
  (LangChain, sqlite-vec, transformers, ultralytics, supervision). Do not
  rely on memory for APIs that change.
- Python 3.11+, type hints, small modules, docstrings, logging (not print)
  inside library code. CLI output may use `rich`.
- Keep the README runnable from a clean clone.

## 4. Tech stack
Core (Phase 1-2, must work offline):
- Python 3.11+, SQLite (stdlib sqlite3) with FTS5
- sqlite-vec for vector search (fallback: numpy brute-force cosine if the
  extension cannot load; detect and log which path is used)
- sentence-transformers `all-MiniLM-L6-v2` (384-dim) for caption embeddings
- pydantic (models), PyYAML (config), typer (CLI), rich (output), pytest
- LangChain 1.x `create_agent` (runs on LangGraph) with FIXED tools.
  LLM provider is configurable via env (LLM_PROVIDER, LLM_MODEL, API key):
  support OpenRouter/OpenAI-compatible endpoint first. The agent must
  degrade gracefully (clear message) when no key is set.
Vision upgrade (Phase 3, optional extras in requirements-vision.txt):
- OpenCV (frame extraction, frame-difference gating)
- ultralytics YOLO + ByteTrack, roboflow `supervision` (PolygonZone,
  time-in-zone)
- VLM captioning: SmolVLM2-500M-Video-Instruct (primary, local)

  and a comparison model (Qwen2.5-VL-3B-Instruct or Florence-2-base)
Docs: Mermaid diagrams in docs/, README, report notes.

## 5. Repo structure
    src/drone_agent/
      config.py        load/validate config.yaml
      models.py        pydantic: TelemetryPoint, Detection, Frame, Alert...
      simulator.py     scripted patrol generator (JSON)
      db.py            schema, connections, batch insert, migrations
      ingest.py        sort by time, normalize UTC, insert, call rules
      embeddings.py    caption embedder (lazy-loaded)
      rules.py         RuleEngine (USER WRITES CORE LOGIC)
      eventlog.py      human-readable log lines
      search.py        by time, by object, by zone, FTS, vector, hybrid
      summarizer.py    interval + rolling summaries, one-sentence summary
      agent/tools.py   fixed read-only tools
      agent/agent.py   create_agent wiring + system prompt
      vision/          sampler.py detector.py captioner.py pipeline.py
      benchmark.py     synthetic load + latency report
      cli.py           typer entrypoint
    tests/             test_db, test_ingest, test_rules, test_search,
                       test_agent_tools, test_simulator, test_benchmark_smoke
    data/              generated JSON, sample clip (gitignored if large)
    docs/              PROJECT_BRIEF.md, architecture.md (Mermaid),
                       AI_USAGE_LOG.md, TESTING.md, RESEARCH_NOTES.md
    config.yaml  .env.example  requirements.txt  requirements-vision.txt
    README.md

## 6. Data model (SQLite)
- telemetry(frame_id PK, timestamp TEXT, zone TEXT, lat REAL, lon REAL,
  altitude_m REAL, battery_pct REAL)
- frames(frame_id PK -> telemetry, image_path TEXT, caption TEXT NOT NULL,

  source TEXT ['sim'|'video'], vlm_model TEXT)
- objects(id PK AUTOINCREMENT, frame_id FK, track_id TEXT, label TEXT,
  attributes_json TEXT, confidence REAL, zone TEXT)
- alerts(alert_id PK AUTOINCREMENT, timestamp TEXT, rule_id TEXT,
  severity TEXT CHECK IN ('INFO','WARNING','CRITICAL'), zone TEXT,
  track_id TEXT, message TEXT, frame_id FK)
- summaries(id PK, start_ts, end_ts, level ['interval'|'rolling'|'final'],
  text)
- frames_fts: FTS5 external-content table on frames.caption WITH sync
  triggers (insert/update/delete).
- frame_vectors: sqlite-vec `vec0` virtual table, `embedding float[384]`,
  keyed by frame_id.
- Indexes: telemetry(timestamp), objects(label, zone), alerts(timestamp).
- Use parameterized queries only.

## 7. Simulated patrol (deterministic, seeded)
Generate ~15 minutes, one frame every 5 seconds (~180 frames), starting
2026-12-01T23:50:00Z so it crosses midnight. Zones: main_gate, garage,
driveway, perimeter_fence, dock. Each frame has telemetry (zone, lat, lon,
altitude 30-40 m, battery declining), a text description, and a detections
list [{track_id, label, attributes{color, make, type}, confidence, zone}].
Scripted events:
- 23:56: blue Ford F150 (track T1) enters main_gate, goes to garage,
  exits ~00:03.
- 00:09: the same blue Ford F150 re-enters with a NEW track id (T7)
  -> must trigger the re-entry alert.
- 00:00:20-00:02:30: person (P1) stays at main_gate -> loitering alert
  around 00:01 (dwell > threshold).
- A person with confidence 0.40 (below gate) -> must NOT alert.
- White delivery van that passes once -> no alert.
- Several empty frames; one out-of-order timestamp; one duplicate frame.
Frame descriptions look like: "Frame 12: Blue Ford F150 at main gate."


## 8. Rule engine (interface + behavior)
Inputs: stream of frames with detections. Outputs: Alert objects.
Rules (all thresholds in config.yaml):
- confidence_gate: ignore detections below min_confidence (default 0.60).
- night_person: person detected during night window (22:00-06:00)
  -> WARNING.
- loitering: same track_id of class person inside a zone beyond
  dwell_seconds (default 45 s) -> CRITICAL at night, WARNING by day.
  Format: "Person loitering at main gate, 00:01."
- vehicle_reentry: a vehicle whose attributes (label, color, make)
  match a vehicle that exited within reentry_window_minutes
  (default 15) under a different track_id -> WARNING.
  Format: "Blue Ford F150 re-entered via main gate, 00:09 (first seen 23:56)."
- cooldown: alerts are keyed by (rule_id, episode_id), never by frame.
  Inside cooldown_seconds (default 300) at most one row is written per
  pair; after the window a repeat row is allowed and carries
  evidence.repeat_index >= 2. There is deliberately NO
  UNIQUE(episode_id, rule_id) constraint in the database: the brief asks
  both for "one alert per episode" and for an alert that "fires again
  after cooldown", and the cooldown is the only place those two
  sentences agree.
Must handle out-of-order frames, empty frames, midnight rollover.
Defaults are ASSUMPTIONS and must be listed in the README/report.

## 9. Event log format
One line per notable observation: "Blue Ford F150 spotted at garage, 00:12."
Write to both the DB (frames/objects) and a human-readable log output.

## 10. Search layer
- by_time(start, end), by_object(label, zone=None, attributes=None),
  by_zone, fts(query), vector(query, k), hybrid(query, filters).
- Return plain dicts/pydantic models sorted by time. Limit results by
  default (e.g. 20).

## 11. Agent
Fixed, read-only, parameter-validated tools (NO raw LLM-written SQL):

search_by_object, search_by_time, list_alerts(severity, since),
semantic_search, get_frame_context(frame_id, window_seconds),
summarize_video.
- System prompt: security analyst, answer only from tool results, cite
  frame ids/timestamps, say "not found" if absent.
- Context management: store interval summaries (every 60 s) and rolling
  summaries (every 5 min) in `summaries`; follow-up questions pull targeted
  frames via get_frame_context instead of stuffing everything in the prompt.
- One-sentence video summary = LLM over rolling summaries highlighting
  anomalies; provide a deterministic template fallback when no LLM key.
- Verify the current `create_agent` usage in LangChain docs first.

## 12. Real-video upgrade (Phase 3)
Pipeline: video -> sample 1-2 fps -> frame-difference gate -> YOLO +
ByteTrack + PolygonZone dwell -> VLM caption ONLY on events (new track,
zone entry, dwell threshold, plus a baseline frame every N seconds) ->
same DB/rules/search as simulation. Telemetry for clips is synthesized
from a deterministic generator. Include a comparison script that captions
~20 frames with two VLMs and records latency, peak memory and notes on
mistakes (table in docs/). Keep GPU optional: must run on CPU slowly or on
Colab; document both.

## 13. Benchmark (Phase 4)
Generate 10k, 50k, 100k synthetic frames (with 384-d vectors). Measure:
bulk insert rows/sec (batches of 1000 in a transaction), p50/p95 latency
for time-range query, object query, FTS query, vector KNN (k=5), and
hybrid query. Output a markdown table to docs/BENCHMARK.md. Report
measured numbers only; do not invent targets.

## 14. Tests (pytest)
- Truck logged correctly with color/make/zone/time.
- Loitering alert fires at the expected time; not before the threshold.

- Night escalation across midnight (23:59:50 -> 00:00:10).
- Low-confidence detection does not alert.
- Cooldown suppresses duplicates; alert fires again after cooldown.
- Cooldown resolution is explicit: exactly one row per (rule_id,
  episode_id) inside the window, then a repeat row with
  repeat_index = 2 afterwards, and no uniqueness error from the database
  on (episode_id, rule_id).
- Re-entry alert fires for same vehicle under new track id; not for a
  different vehicle.
- Empty frames produce no alerts; out-of-order frames are sorted;
  duplicate frames are not double-inserted.
- Queries by time and by object return exactly the expected frames.
- FTS/vector search returns relevant frames; agent tools return valid JSON
  and reject bad arguments; LLM calls are mocked in tests.
- Write docs/TESTING.md describing scenarios and how to run them.

## 15. CLI (typer)
    python -m drone_agent simulate   --out data/patrol.json
    python -m drone_agent ingest     --input data/patrol.json --db data/drone.db
    python -m drone_agent alerts     --db data/drone.db
    python -m drone_agent query      --object truck
    python -m drone_agent query      --from 00:00 --to 00:05
    python -m drone_agent search     "person near the gate"
    python -m drone_agent agent      (interactive Q&A)
    python -m drone_agent summary
    python -m drone_agent process-video --video data/clip.mp4
    python -m drone_agent benchmark  --frames 100000

## 16. Phases
Phase 1: skeleton, config, models, simulator, db, ingest, rules interface
         + stub, eventlog, search (time/object/FTS), tests, README stub.
Phase 2: embeddings + vector/hybrid search, summarizer, agent tools,
         agent, CLI polish, tests.
Phase 3: real-video pipeline + VLM comparison.
Phase 4: benchmark, docs/architecture.md (Mermaid), TESTING.md,
         README (setup, design decisions, AI tools used), report notes.


## 17. Definition of done
- `pip install -r requirements.txt && pytest` passes on a clean clone.
- Simulate -> ingest -> alerts -> query works end-to-end via CLI.
- Every phase documented in docs/AI_USAGE_LOG.md (what AI generated, what
  I changed). Honest, no embellishment.



## 18. DEMO VIDEO SUPPORT (added)
The final submission needs screen-recorded demo videos with my voiceover.
The software must make recording easy, clean and repeatable. Build demo
support as part of each phase, not at the end.

### 18.1 Demo command
Add `python -m drone_agent demo --scenario <name> [--pause SECONDS] [--fast]`
- Scenarios: `pipeline` (video 1), `video` (video 2), `search-agent`
  (video 3), `benchmark` (video 4).
- Prints a clear banner before each step, e.g.
  "STEP 2/5: Ingesting frames into the index", runs the real command,
  then waits --pause seconds (default 3) so I can talk. --fast skips pauses.
- Must be deterministic (fixed seed) so every recording looks the same.
- Must work OFFLINE with no API key (use the deterministic fallback for
  summaries and a clearly labeled "LLM not configured" message for the
  agent). Never print secrets or env vars.

### 18.2 Output that is good to record
- Use `rich`: color-coded severity (INFO / WARNING / CRITICAL), tables,
  panels, progress bars. Keep lines short enough to read in a screen
  recording.
- Alert lines: timestamp | severity | rule | zone | message.
- End of the pipeline demo: a summary table (frames ingested, objects
  logged, alerts by severity, alerts suppressed by cooldown, detections
  ignored by the confidence gate).
- `--explain` flag on `alerts`: for each alert show which rule fired, the
  measured value (e.g. dwell 62 s) and the config threshold (e.g. 45 s).
- Agent: `--show-tools` prints every tool call, its arguments and the
  result summary, so the video shows that it uses fixed tools and no raw SQL.

### 18.3 Video-mode visuals (Phase 3)
- Save an annotated output video to data/output/: zone polygon, bounding

  boxes, track IDs, dwell timer, and the caption text when the VLM runs.
- Print the model-comparison table (latency, peak memory, notes) in the
  terminal and save it to docs/MODEL_COMPARISON.md.
- Print gating stats: frames read, frames skipped by frame-difference,
  frames sent to the VLM.

### 18.4 Benchmark visuals (Phase 4)
- Progress bar while generating and inserting; final table with
  insert rows/sec and p50/p95 for time, object, FTS, vector and hybrid
  queries at 10k, 50k, 100k. Save to docs/BENCHMARK.md. Measured numbers
  only.

### 18.5 Docs for recording
- docs/DEMO_SCRIPT.md: for each video, the exact commands to run, what
  appears on screen, and short talking points for my voiceover (what it
  shows, why it matters, design choice, honest limitation). Generate it
  from the actual implemented behavior at the end of each phase, and
  keep it in sync.
- docs/VIDEO_CHECKLIST.md: pre-recording checklist (clean terminal,
  hide .env and keys, fixed font size, DB reset command), and
  post-recording checklist (view access "anyone with the link", test the
  links in incognito, reference videos in the report).
- Provide a `demo reset` helper that deletes the demo DB and generated
  data so every recording starts clean.

### 18.6 Phase mapping for demo support
- Phase 1: `demo --scenario pipeline`, summary table, `alerts --explain`
  (works once rules.py is written by me), DEMO_SCRIPT.md video 1 section.
- Phase 2: `demo --scenario search-agent`, `--show-tools`, summaries
  output, DEMO_SCRIPT.md video 3 section.
- Phase 3: `demo --scenario video`, annotated output video, comparison
  table, DEMO_SCRIPT.md video 2 section.

- Phase 4: `demo --scenario benchmark`, VIDEO_CHECKLIST.md, final pass
  on DEMO_SCRIPT.md.

### 18.7 Additions to the Definition of Done
- Each of the four demo scenarios runs end-to-end from a clean clone
  and produces clean, readable output.
- DEMO_SCRIPT.md and VIDEO_CHECKLIST.md exist and match the real commands.
- No secret or API key appears in any demo output.


## 19. Drone duties and rule ownership

### 19.1 Duty table

Loitering is only one of several duties. Every row below is a rule; all
thresholds and windows live in config.yaml, never in code.

| Duty | rule_id | Trigger | Example output |
|---|---|---|---|
| Ignore noise | confidence_gate | detection below min_confidence | (no alert; counted in stats) |
| Night intrusion | night_person | person detected during the night window | "Person detected on property at night, main gate, 00:00." |
| Loitering | loitering | person in one zone longer than dwell_seconds | "Person loitering at main gate, 00:01." |
| Restricted areas | restricted_zone_entry | person enters a restricted zone (dock, perimeter fence) | "Person entered perimeter fence zone, 00:12." |
| Repeat visitors | vehicle_reentry | same vehicle signature returns after an absence | "Blue Ford F150 re-entered via main gate, 00:09." |
| Drone health | low_battery | battery below 20% WARNING, below 10% CRITICAL | "Battery 18%, return to dock." |
| Safe flight | altitude_out_of_range | altitude outside the 25-45 m band | "Altitude 62 m outside 25-45 m band." |
| Data loss | telemetry_gap | no telemetry for more than 40 s | "No telemetry for 45 s." |

### 19.2 Ownership

The core logic of the first group is written by me: confidence_gate,
night_person, loitering, restricted_zone_entry, vehicle_reentry. AI creates
the interface, dataclasses, docstrings, shared helpers and tests, but leaves
the decision logic as TODO(user).

The three drone-health rules (low_battery, altitude_out_of_range,
telemetry_gap) are simple threshold checks and may be implemented by AI.

### 19.3 Episode model

night_person and loitering for the same person share one episode_id but are
stored as two rows: the WARNING (night_person) first, then the CRITICAL
(loitering) once the dwell threshold is crossed. The assignment example,
"Person loitering at main gate, 00:01.", therefore appears as the CRITICAL
row of the escalation.

### 19.4 Logged records, not alerts

Every sighting is logged. Visit counts such as "blue F150 entered twice
today" are answered through a visit_count query, not through an alert.

### 19.5 Vehicle exit is inferred

Re-entry uses absence_seconds, not frame counts, so the same rule works on
simulated frames and on real video at a different frame rate. The simulator
emits detections only; there are no synthetic "exit" events, because a real
video has none.

### 19.6 Optional rules (if time allows)

- vehicle_blocking_gate: a vehicle stationary in the gate for minutes.
- group_of_people_night: a group of people at night.

### 19.7 Deliberately excluded

- unknown_vehicle_at_night: it would conflict with the white-van-passes-once
  negative test, so it is not implemented.

### 19.8 Query and normalisation conventions

- --from / --to accept full ISO-8601 timestamps or time-only values. A
  time-only value earlier than the patrol's start clock time rolls forward
  one day, so "00:00" on a patrol that begins at 23:50 means the next day.
- Object attributes are lowercased and trimmed at ingest ("blue",
  "ford f150"). Attribute filters are exact matches; fuzzy intent goes
  through FTS and vector search.
- The semantic search demo and the agent use the MiniLM embedder. The hashing
  embedder exists only so tests run without a network download, and is never
  presented as semantic search.

### 19.9 Simulator events

One patrol run must script all of the following:

- a person briefly entering the dock around 00:12 (triggers
  restricted_zone_entry);
- battery dropping below 20% near the end of the patrol (low_battery
  WARNING), crossing the threshold at about 00:13:48;
- one frame with an altitude spike outside the flight band
  (altitude_out_of_range);
- a telemetry gap of 40 s (telemetry_gap). Because frames are 5 s apart, the
  rule observes it as a 45 s interval, so the alert reads
  "No telemetry for 45 s."; the rule fires only when the interval is
  strictly greater than max_gap_seconds.

The two optional rules (vehicle_blocking_gate, group_of_people_night) stay
disabled.

Together with the events in §7 this requires a patrol window of 23:50-00:15,
about 300 frames at one frame every 5 s. The "~15 minutes" and "~180 frames"
figures in §7 are superseded by this list.