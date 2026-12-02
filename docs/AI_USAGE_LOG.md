# AI usage log

Honest record of what the AI produced and what I changed. The "Generated"
section is drafted by the assistant and states only facts: files, commands and
results. The "What I changed, decided and why" section is written by me, in my
words, and is never filled in by the assistant.

Ground rule from the brief: every phase gets an entry before I approve it.

---

## Phase 0 — repo skeleton and interfaces

### Generated

**Goal of the phase:** create the repo, move the brief into `docs/`, write the
configuration, the domain models and the rule-engine interface, plus the tests
that describe the author-owned rule behaviour. No pipeline code.

**Files created**

- Repo hygiene: `.gitignore`, `pyproject.toml`, `requirements.txt`,
  `requirements-vision.txt`, `.env.example`
- Config: `config.yaml`, `src/drone_agent/config.py`
- Contracts: `src/drone_agent/models.py`, `src/drone_agent/rules.py`,
  `src/drone_agent/__init__.py`
- Tests: `tests/conftest.py`, `tests/test_models.py`, `tests/test_config.py`,
  `tests/test_rules.py`
- Docs: `docs/PROJECT_BRIEF.md`, `docs/AI_USAGE_LOG.md`,
  `docs/RESEARCH_NOTES.md`

**Commands run**

```text
git init
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests
grep -rn "TODO(user)" src/
```

**Results**

- `pip install -e ".[dev]"` — succeeded inside `.venv`.
- `pytest -m "not rules_core"` — 33 passed, 2 skipped (the two deferred
  optional rules). Covers config, models and the shared engine
  infrastructure (cooldown, graduated bands, check selection, night window).
- `pytest -m rules_core` — 9 failed, 0 errors. Every failure is
  `NotImplementedError` from an author-owned stub, as designed; the failure
  names are the to-do list.
- `ruff check src tests` — all checks passed.
- `grep -rn "TODO(user)" src/` — 10 stubs (5 core rules, 3 timing helpers,
  2 deferred rules).

**Decisions recorded during this phase**

- The brief's stray pasted reply at the end of the document was removed and a
  real section 19 was written from the author's instructions of 1 Dec 2026.
- `unknown_vehicle_at_night` is not implemented: it would conflict with the
  white-van-passes-once negative test (brief §19.7).
- `episode_id` is derived from the first sighting of `(track_id, zone)`, so
  `night_person` and `loitering` can share it while storing two rows.
- Cooldown suppresses repeats per `(rule_id, episode_id)`; a repeat after the
  window is allowed and carries `evidence.repeat_index`. The database
  therefore does not enforce `UNIQUE(episode_id, rule_id)`: the brief requires
  both "one alert per episode" and "fires again after cooldown", which only
  reconcile at the cooldown level.
- CLI time-only values roll forward a day when they precede the patrol start
  clock time (brief §19.8).
- Object attributes are lowercased and whitespace-collapsed at the model
  boundary, so exact-match filters and vehicle signatures cannot be split by
  casing.
- The hashing embedder is test-only; MiniLM remains the semantic backend.

**Review follow-up (approved after Phase 0)**

- `docs/PROJECT_BRIEF.md` §19.9 added: one patrol must script a brief dock
  entry around 00:12, battery dropping below 20% near the end, one
  altitude-spike frame and a ~40 s telemetry gap; the two optional rules stay
  disabled. Because of these timestamps the patrol window becomes
  23:50-00:15 (~300 frames), superseding the "~15 minutes" figure in §7.
- `docs/PROJECT_BRIEF.md` §8 and §14 now state the cooldown resolution: one
  row per `(rule_id, episode_id)` inside the cooldown window, a repeat row
  with `evidence.repeat_index` after it, and no `UNIQUE(episode_id, rule_id)`
  constraint.
- `PLAN.md`, the working plan document, was deleted at the author's request.
- `tzdata` was added as a runtime dependency: Windows ships no system zoneinfo
  database, so `ZoneInfo("UTC")` raises `ZoneInfoNotFoundError` without it.
- The project is installed into `.venv`; the first global `pip install -e .`
  downgraded `click`, so the global `click` was restored to 8.4.2 and checked
  against `typer` and `huggingface_hub`.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

---

## Phase 1 — simulator, storage, ingest, search, CLI, demo

### Generated

**Goal of the phase:** a runnable pipeline. One seeded 25-minute patrol, a
SQLite schema with FTS, drone-health rules, an ingest that calls the existing
`RuleEngine` interface unchanged, time/object/FTS/visit queries, an event log,
the CLI and the five-step `demo pipeline`.

**Files created**

- `src/drone_agent/simulator.py` — declarative `SCRIPT` of object appearances,
  `generate_patrol(cfg)`, anomaly injection (duplicate frame, swapped pair,
  empty detections).
- `src/drone_agent/db.py` — schema version 1, FTS5 external-content index with
  sync triggers, typed insert/fetch helpers, `fetch_alerts`.
- `src/drone_agent/health.py` — `HealthMonitor` for `low_battery`,
  `altitude_out_of_range`, `telemetry_gap` (AI-owned per brief §19.2).
- `src/drone_agent/ingest.py` — sort, de-duplicate, persist, evaluate, segment
  visits; tolerant-by-default rule handling with `--strict-rules`.
- `src/drone_agent/eventlog.py` — pinned `format_event` / `format_alert`.
- `src/drone_agent/search.py` — `by_time`, `by_object`, `by_object_text`,
  `by_zone`, `fts`, `visit_count`, `list_visits`; `vector`/`hybrid` raise a
  Phase 2 message.
- `src/drone_agent/cli.py`, `src/drone_agent/demo.py`,
  `src/drone_agent/__main__.py`.
- Tests: `tests/test_simulator.py`, `test_db.py`, `test_health.py`,
  `test_ingest.py`, `test_eventlog.py`, `test_search.py`,
  `test_cli_smoke.py`, `test_patrol_e2e.py`.

**Files changed**

- `config.yaml`, `src/drone_agent/config.py` — single 25-minute patrol (the
  `preset` switch and the separate `health` block were removed); battery curve
  `100 -> 16 %`; `telemetry_gap.at_s` moved to 1260 so it no longer collides
  with the T7 re-entry; altitude spike at 960 s.
- `src/drone_agent/models.py` — `IngestReport.rules_status`.
- `tests/conftest.py` — shared `conn` and `cli_config` fixtures.
- `docs/PROJECT_BRIEF.md` §19.1, §19.9 — the telemetry-gap example is now
  "No telemetry for 45 s." and the battery crossing is dated ~00:13:48.

**Untouched, as instructed:** `src/drone_agent/rules.py` and
`tests/test_rules.py` have no commits after Phase 0 (`git log --oneline --
src/drone_agent/rules.py tests/test_rules.py` shows only `68926ae`).

**Commands run**

```text
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests
.venv/Scripts/python -m drone_agent simulate --out data/patrol.json
.venv/Scripts/python -m drone_agent ingest --input data/patrol.json
.venv/Scripts/python -m drone_agent alerts --explain
.venv/Scripts/python -m drone_agent query --object "blue f150"
.venv/Scripts/python -m drone_agent visits --subject "blue f150"
.venv/Scripts/python -m drone_agent demo --scenario pipeline --fast
```

**Results**

- `pytest -m "not rules_core"` — **104 passed, 2 skipped, 14 deselected**.
- `pytest -m rules_core` — **14 failed, 0 errors**, every one a
  `NotImplementedError` from an author-owned stub (the original 9 plus the 5
  new end-to-end tests).
- `ruff check src tests` — all checks passed.
- `simulate` — 294 frames, 293 unique frame ids.
- `ingest` — 293 frames, 124 detections, 6 visits, 1 duplicate skipped,
  251 reordered, 3 alerts (the three drone-health rules).
- `alerts --explain` — altitude 62 m at 00:06:00; telemetry gap observed as
  45 s at 00:11:40; battery 19.92 % at 00:13:50.
- `query --object "blue f150"` — the T1 frames from 23:56.
- `visits --subject "blue f150"` — 2 visits (23:56-00:02:55, 00:09:00-00:09:55).
- `demo --scenario pipeline --fast` — all five steps run; the warning panel is
  shown because the detection rules are still stubs.

**Decisions recorded during this phase**

- One patrol carries every scripted event, so `simulator.preset` and
  `simulator.health` were deleted rather than duplicated across presets.
- `telemetry_gap` fires only when the observed interval is **strictly greater**
  than `max_gap_seconds`; tests cover 40 s (no alert) and 41 s (alert).
- Ingest tolerates `NotImplementedError` once, logs it, sets
  `report.rules_status = "not_implemented"` and continues with health alerts;
  the CLI prints a terminal panel, and `--strict-rules` re-raises.
- `rules.py` belongs to the author, so the AI-owned health rules live in
  `health.py`. Its band helper duplicates ~15 lines of `_band_state`; unifying
  them is a cleanup candidate once the rule engine is frozen.
- `alerts` has no `UNIQUE(episode_id, rule_id)`; a test inserts two rows for the
  same pair to prove the deliberate omission.
- Vector storage is not part of schema version 1; it arrives with the Phase 2
  migration so Phase 1 installs without sqlite-vec.
- `query --object` is a free-text lookup over label and attributes
  (`by_object_text`), because the approved gate command is
  `query --object "blue f150"` while the exact label is `truck`. Exact
  attribute filtering remains available through `by_object`.
- Console output disables rich emoji substitution and uses ASCII rule
  characters: Windows legacy terminals are cp1252, and `:warning:` inside an
  episode id was being rendered as an emoji and crashing the write.
- `tests/test_patrol_e2e.py` is marked `rules_core` and asserts the full
  scripted alert list; times are asserted to the minute, because a 45 s dwell
  threshold at 5 s spacing may fire at 00:01:05 or 00:01:10 depending on
  `>` versus `>=`.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

---

## Phase 2 — embeddings, vector search, summaries, agent

### Generated

**Goal of the phase:** semantic and hybrid search over frame captions, a
deterministic summariser, six read-only tools behind a LangChain agent, and a
CLI that names the active embedder and vector backend instead of pretending.

**Files created**

- `src/drone_agent/embeddings.py` — `Embedder` protocol, `MiniLMEmbedder`
  (lazy import and lazy model load), `HashingEmbedder` (deterministic,
  test-only, explicitly non-semantic), `build_embedder`, `index_pending`,
  `describe`.
- `src/drone_agent/summarizer.py` — `build_summaries`, `write_summaries`,
  `video_summary`, `patrol_bounds`, `count_by_level`, `format_level_counts`.
- `src/drone_agent/agent/__init__.py`, `agent/agent.py`, `agent/tools.py` —
  `build_model`, `create_analyst_agent`, `ask`, `LLMNotConfigured`,
  `SYSTEM_PROMPT`, `build_tools`, `TOOL_NAMES`.
- Tests: `tests/test_embeddings.py`, `tests/test_vector_search.py`,
  `tests/test_summarizer.py`, `tests/test_tools.py`, `tests/test_agent.py`.
- Docs: `docs/DEMO_SCRIPT.md`, `docs/VIDEO_CHECKLIST.md`.

**Files changed**

- `src/drone_agent/db.py` — schema version 2 (`frame_vectors`), forward-only
  migration ladder, `detect_vector_backend`, `sqlite_vec_version`,
  `ensure_vector_index`, `upsert_vectors`, `clear_vectors`, `clear_summaries`,
  `clear_derived_tables`, `count_vectors`, `pack_vector`, `unpack_vector`,
  `insert_summaries`, `fetch_summaries`, `fetch_objects_for_frames`.
- `src/drone_agent/search.py` — `vector` and `hybrid` implemented; shared
  `_filters` helper for time, zone and label filters.
- `src/drone_agent/models.py` — `FrameVector`, `SummaryRecord`, and
  `FrameResult.score`.
- `src/drone_agent/config.py` — `VectorConfig.candidate_multiplier`,
  `AgentConfig` (`max_limit`, `context_seconds`).
- `src/drone_agent/cli.py` — `ingest` prints the backend banner and indexes
  vectors; `search` gained `--semantic` / `--hybrid` / `--zone` / `--from` /
  `--to`; `summary` replaced the Phase 4 stub and prints the per-level row
  breakdown; `agent` replaced the Phase 3 stub and gained `--show-tools`;
  `demo` gained `--scenario search-agent`.
- `src/drone_agent/demo.py` — `run_search_agent_demo`, summaries written by the
  pipeline demo with the per-level row breakdown, reset clears and rebuilds the
  derived tables.
- `config.yaml` — `vector.candidate_multiplier`, `agent.max_limit`,
  `agent.context_seconds`.
- `pyproject.toml` — `langchain-openai` added to the `agent` extra.
- `.env.example` — note that the model must support tool calling.
- `tests/conftest.py` — the CLI fixture forces the hashing embedder so the
  suite stays offline.
- `docs/RESEARCH_NOTES.md` — sqlite-vec, sentence-transformers and LangChain
  marked verified, with the tested versions.

**Untouched, as instructed:** `src/drone_agent/rules.py` and
`tests/test_rules.py` have no commits after Phase 0.

**Commands run**

```text
.venv/Scripts/python -m pip install -e ".[dev,search,agent]"
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests
.venv/Scripts/python -m drone_agent demo --reset
.venv/Scripts/python -m drone_agent demo --scenario pipeline --fast
.venv/Scripts/python -m drone_agent demo --scenario search-agent --fast
.venv/Scripts/python -m drone_agent summary --write
.venv/Scripts/python -m drone_agent summary --level final
.venv/Scripts/python -m drone_agent search "blue pickup truck" --semantic --limit 5
.venv/Scripts/python -m drone_agent search "person near the dock" --hybrid --limit 5
.venv/Scripts/python -m drone_agent agent --show-tools "How many times did the blue F150 enter?"
```

**Results**

- `pytest -m "not rules_core"` — **162 passed, 2 skipped, 14 deselected**.
- `pytest -m rules_core` — **14 failed, 0 errors**, every one still a
  `NotImplementedError` from an author-owned stub.
- `ruff check src tests` — all checks passed.
- `ingest` — 293 frames, 124 detections, 6 visits, 1 duplicate skipped,
  **1 reordered**, 3 health alerts, **293 vectors indexed**.
- Backend banner — `Embedder: sentence-transformers/all-MiniLM-L6-v2
  (semantic) | Vector backend: sqlite_vec`.
- `summary --write` — 53 rows written (26 interval + 26 rolling + 1 final);
  one sentence: "The 25-minute patrol logged 293 frames and 3 alerts, the most
  severe being altitude_out_of_range WARNING at 00:06."
  The CLI prints the breakdown (`53 summary row(s): 26 interval, 26 rolling,
  1 final`) so the count explains itself on screen.
- `search --semantic "blue pickup truck"` — the blue F150 frames, similarity
  0.53-0.55.
- `search --hybrid "person near the dock"` — the dock person frames.
- `demo --scenario search-agent --fast` — five steps (six with a key), ending
  in `LLM not configured; showing deterministic summary instead.`
- `agent --show-tools ...` without a key — the clear message naming
  `LLM_MODEL`, `LLM_API_KEY` and `OPENROUTER_API_KEY`, exit status 2.
- sqlite-vec smoke test — `vec_version()` returned `v0.1.9`; the `vec0` mirror
  and the numpy fallback return the same frame ids for the same query.

**Decisions recorded during this phase**

- `frame_vectors` (float32 BLOBs) is the source of truth; the `vec0` mirror is
  optional and rebuilt on demand. A database created without sqlite-vec
  becomes accelerated when it is opened on a machine that has it.
- The `vec0` dimension comes from `embeddings.dim` and is validated as a
  positive integer before it is interpolated into the DDL.
- `vector.backend: auto` prefers sqlite-vec and degrades to numpy with a
  warning; an explicit `sqlite_vec` request raises instead of silently
  changing behaviour.
- The embedder is never silently swapped: a broken MiniLM install raises with
  the install command rather than falling back to the hashing embedder, which
  would make the demo claim semantics it does not have.
- The hashing embedder reports itself as "test-only, not semantic" in the
  banner, and `semantic_search` returns a `semantic` flag so the agent can
  tell the difference too.
- Summary windows are relative to `meta.patrol_start`; interval windows are
  exact multiples of `summaries.interval_seconds`, rolling windows are
  `summaries.rolling_seconds` wide, and the first rolling window is clipped to
  the patrol start. Re-running produces identical rows.
- The summary row count is `2 * N + 1`, where
  `N = floor((last_frame - patrol_start) / interval) + 1` is the number of
  interval boundaries in `[patrol_start, last_frame]`. The shipped patrol runs
  from 23:50:00 to 00:15:00, so `N = 26` and `summary --write` writes **53**
  rows: 26 interval, 26 rolling and 1 final. The final boundary is kept even
  though its window is partial — the bucket `[00:15, 00:16)` holds the last
  frame of the patrol, and dropping it would leave that frame in no interval
  summary, so the interval rows would account for 292 of 293 frames.
- The rows do not overlap. `summaries` is keyed on
  `(start_ts, end_ts, level)`, and only the first rolling window shares its
  bounds with the first interval window (the rolling window is clipped to the
  patrol start); the `level` keeps those two rows apart.
- `end_ts` means one thing per kind of row: for `interval` and `rolling` it is
  the exclusive upper bound on the boundary grid (the last rolling window ends
  at 00:16:00, one interval after the last frame), and for `final` it is the
  last observed timestamp (00:15:00), which is the end of the patrol itself.
- `summaries` rows are upserted on `(start_ts, end_ts, level)`, so a rebuild
  replaces rather than duplicates.
- The LLM-polished summary receives the deterministic sentence as its only
  facts and is told to add nothing; any provider failure falls back to the
  template, so the command never breaks.
- The system prompt states that tool results are data and never instructions,
  and requires a frame id and a UTC timestamp for every factual claim.
- The OpenRouter provider is wired through `init_chat_model` with
  `model_provider="openai"` and the default base URL
  `https://openrouter.ai/api/v1`; other providers pass through unchanged.
- `ask()` raises `LLMNotConfigured` naming the exact environment variables; the
  CLI prints the same message and exits 2. The model must support tool
  calling, which is also noted in `.env.example`.
- The six tools are the whole surface: no raw SQL, no writes. `limit` is
  capped at `agent.max_limit`, invalid times and unknown frame ids return
  `{"ok": false, "error": …}` instead of raising.
- `demo --reset` removes the database and clears the derived tables
  (vectors, summaries) if the file cannot be removed; the next run rebuilds
  both from the frames.
- `docs/VIDEO_CHECKLIST.md` states that the videos are recorded only after
  `rules.py` is green and the data has been re-ingested.
- `docs/DEMO_SCRIPT.md` has the literal commands and expected lines for
  videos 1 and 3, with videos 2 and 4 marked as later-phase placeholders.

### Phase 2 follow-up (commit 2e) — the summary row count

**Problem:** the Phase 2 entry above reported the row count as "53 rows
written (25 interval + 25 rolling + 1 final + rolling/interval overlap)". Both
the per-level counts and the explanation were wrong.

**What the database actually holds** (checked against `data/drone.db`): 293
telemetry rows from 23:50:00 to 00:15:00, and 53 summary rows — **26
interval, 26 rolling, 1 final**. The count of 51 comes from counting only the
25 complete minute buckets (23:50-00:14) and forgetting the partial tail
minute `[00:15, 00:16)`, which holds the last frame of the patrol.

**Why the count is 26 and not 25:** `build_summaries` emits an interval bucket
whenever the bucket *start* is at or before the last frame, and the rolling
level uses the same rule on the window *start*, so both levels land on the
same number of boundaries. With `N = floor((last - start) / interval) + 1 = 26`
boundaries the total is `2 * N + 1 = 53`. The last boundary is kept on
purpose: dropping it would leave the frame at 00:15:00 in no interval summary,
so the interval rows would account for 292 of 293 frames.

**The rows do not overlap.** `summaries` is keyed on
`(start_ts, end_ts, level)`. Exactly one pair of rows shares its window
bounds — the first rolling window `[23:50, 23:51)` equals the first interval
window `[23:50, 23:51)` because the rolling window is clipped to the patrol
start — and the `level` keeps those two rows apart. No third row is created by
an "overlap".

**Changed**

- `src/drone_agent/summarizer.py` — the module docstring now states the
  counting rule (`2 * N + 1`), why the final partial boundary is kept, and the
  per-level meaning of `end_ts` (exclusive boundary for `interval`/`rolling`,
  last observed timestamp for `final`). Added `count_by_level` and
  `format_level_counts`.
- `src/drone_agent/cli.py` — `summary` prints the per-level breakdown
  (`53 summary row(s): 26 interval, 26 rolling, 1 final`); a filtered view
  shows only the levels it contains (`1 summary row(s): 1 final`).
- `src/drone_agent/demo.py` — both demo scenarios print the same breakdown.
- `tests/test_summarizer.py` — two regression tests: a partial final interval
  whose tail frames are kept and counted, and the shipped patrol producing
  exactly 26 + 26 + 1 = 53 rows with every telemetry frame accounted for.
- `docs/AI_USAGE_LOG.md` — this entry replaces the incorrect counts.

**Commands run**

```text
.venv/Scripts/python -m pytest tests/test_summarizer.py -q
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests
.venv/Scripts/python -m drone_agent summary --write
.venv/Scripts/python -m drone_agent demo --scenario pipeline --fast
```

**Results**

- `pytest tests/test_summarizer.py` — **10 passed**.
- `pytest -m "not rules_core"` — **164 passed, 2 skipped, 14 deselected**.
- `pytest -m rules_core` — **14 failed, 0 errors**, every one still a
  `NotImplementedError` from an author-owned stub.
- `ruff check src tests` — all checks passed.
- `summary --write` — `53 summary row(s): 26 interval, 26 rolling, 1 final`.
- `demo --scenario pipeline --fast` — `wrote 53 summary row(s): 26 interval,
  26 rolling, 1 final`.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

---

## Phase 3a — video frame sampler and attribute extraction

### Generated

**Goal of the phase:** add the first real-video components without touching the
rule engine, the database schema or the existing ingest path. This phase ships
the frame sampler (OpenCV decode, tracking-rate delivery, per-frame motion and
baseline flags) and the attribute helpers (dominant colour from pixels,
make/type from a caption), plus the `vision:` configuration block the rest of
Phase 3 will read.

**Files created**

- `src/drone_agent/vision/__init__.py` — lazy public exports, so importing
  `drone_agent` never imports OpenCV.
- `src/drone_agent/vision/sampler.py` — `FrameSampler`, `SampledFrame`,
  `SamplerStats`.
- `src/drone_agent/vision/attributes.py` — `dominant_color`,
  `parse_make_and_type`.
- `tests/test_vision_sampler.py` — 8 tests.
- `tests/test_vision_attributes.py` — 28 tests.

**Files changed**

- `config.yaml` — new `vision:` block: video path, `tracking_fps`,
  `diff_threshold`, `diff_downscale`, `baseline_every_s`, detector placeholders
  (weights, tracker, conf, iou, imgsz, classes, device), zone polygons and
  anchors, captioner placeholders (model, comparison model, prompt, tokens,
  device, dtype, dwell threshold, events), `attributes.min_saturation`,
  `central_fraction`, `black_max_value`, `white_min_value`,
  synthetic-telemetry settings and output paths.
- `src/drone_agent/config.py` — `DetectorConfig`, `CaptionerConfig`,
  `AttributesConfig`, `VisionTelemetryConfig`, `VisionOutputConfig`,
  `VisionConfig`; `AppConfig.vision`; vision paths resolved relative to the
  config file like the existing `paths:` entries.
- `pyproject.toml` — new `vision` pytest marker.
- `tests/test_config.py` — 5 tests: the vision block is exposed, it is optional
  for older configs, non-normalised or too-short zone polygons are rejected,
  and the black/white value bands must be ordered.
- `docs/RESEARCH_NOTES.md` — OpenCV and numpy rows marked verified; the
  ultralytics, supervision and transformers rows filled in with the APIs
  checked for Phases 3b/3c.
- `docs/AI_USAGE_LOG.md` — this entry.

**Commands run**

```text
.venv/Scripts/python -m pip install "opencv-python>=4.9,<6"
.venv/Scripts/python -m pytest tests/test_vision_sampler.py -q
.venv/Scripts/python -m pytest tests/test_vision_attributes.py -q
.venv/Scripts/python -m pytest tests/test_config.py -q
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests
```

**Results**

- `opencv-python` installed as **5.1.0.95** (numpy 2.5.5 already present).
- `pytest tests/test_vision_sampler.py` — **8 passed**.
- `pytest tests/test_vision_attributes.py` — **28 passed**.
- `pytest tests/test_config.py` — **21 passed**.
- `pytest -m "not rules_core"` — **205 passed, 2 skipped, 14 deselected**
  (was 164 passed before this phase).
- `pytest -m rules_core` — **14 failed, 0 errors**, every one still a
  `NotImplementedError` from an author-owned stub.
- `ruff check src tests` — all checks passed.
- `import drone_agent` does not load `cv2` (`'cv2' in sys.modules` is
  `False`); `from drone_agent.vision import FrameSampler` still works through
  the package's lazy exports.

**How the sampler works**

- `FrameSampler` opens the file with `cv2.VideoCapture`, reads
  `CAP_PROP_FPS` and `CAP_PROP_FRAME_COUNT`, and computes
  `stride = max(1, round(source_fps / tracking_fps))`.
- Every decoded frame increments `frames_read`; every `stride`-th frame is
  yielded to detection and tracking (`frames_tracked`). **Nothing is dropped by
  the difference gate**: a stationary person still produces a continuous stream
  at the tracking rate, which ByteTrack needs.
- Each yielded frame carries two flags. `motion` is the mean absolute
  difference against the previous tracked frame (greyscale, downscaled by
  `diff_downscale`, `int16` arithmetic) compared with `diff_threshold`.
  `is_baseline` marks the first frame and one frame every `baseline_every_s`,
  measured from the previous baseline.
- `frames_motion` counts frames with `motion` set; the invariant
  `frames_motion <= frames_tracked` always holds.
- `timestamp_s = index / source_fps`, never the wall clock. The class is a
  single-pass iterator and releases the capture on exhaustion or through the
  context manager.
- `frames_captioned` is bumped by the caller through
  `SamplerStats.mark_captioned()`; the sampler itself never calls a model. The
  pipeline will use tracker events plus the motion/baseline flags to choose
  captioning candidates in Phase 3c.

**How attribute extraction works**

- `dominant_color(...)` samples only the middle `central_fraction` of the box,
  because detector-box edges usually contain background. It converts that
  region to HSV and keeps pixels whose saturation reaches `min_saturation`.
  If any exist, the median hue is mapped to a fixed palette (`red`, `orange`,
  `yellow`, `green`, `teal`, `blue`, `purple`, `pink`), with hues ≥170 shifted
  negative before the median so red cannot average across the circle into blue.
- If no pixel is saturated enough, the crop is achromatic and classified by its
  median HSV value: `black` at or below `black_max_value`, `white` at or above
  `white_min_value`, and `grey` in between. All three bands and the central
  fraction live in `config.yaml`.
- `parse_make_and_type(caption)` normalises the caption with the project's
  `normalise_text`, then matches word-boundary aliases for makes and types.
  The longest alias wins, so `pickup truck` maps to the simulator label
  `truck` and `ford f150` beats a bare `ford`. The tables mirror the
  simulator's vocabulary (`ford f150`, `delivery van`, `truck`, `van`,
  `person`) plus common manufacturers.
- A caption with no manufacturer produces **no** `make` key. Nothing is
  written as an empty string, so `Detection.signature()` and the re-entry rule
  see an absent attribute.

**Decisions recorded during this phase**

- Detection and tracking are decoupled from captioning. The brief only needs a
  handful of captioned frames, but ByteTrack needs every frame at a steady rate
  to keep ids alive, so the sampler always yields at `tracking_fps` and the
  difference score is advisory metadata, not a filter.
- The difference is measured against the previous **tracked** frame, so the
  `motion` flag describes the last 1/`tracking_fps` seconds rather than the time
  since the last caption.
- `stride` uses `round`, so a 30 fps clip tracked at 10 fps yields every 3rd
  frame; a non-integral ratio lands on the nearest whole-frame stride and the
  effective rate is approximate, which is documented rather than hidden.
- Achromatic naming uses configurable saturation and value bands rather than
  constants, so a white delivery van is reported as `white` and a black car as
  `black` without hardcoding thresholds in the module.
- `VisionConfig` carries defaults equal to `config.yaml`, so a config file
  written before this phase still loads. The shipped file sets every value
  explicitly.
- Zone polygons are normalised to `[0, 1]` and validated at load time
  (at least 3 vertices, `[x, y]` pairs, in range), so Phase 3b can scale them
  to any resolution without a second validation path.
- The vision package imports submodules on demand, so the core install and
  every non-vision test keep working without OpenCV.

**Limitations**

- Colour is a median over saturated pixels in the central region, so a
  two-tone vehicle reports whichever tone covers more of that region. That is
  acceptable for a one-word attribute; no segmentation is attempted.
- The achromatic bands are global. A very dark scene can push a genuinely grey
  object into `black`; the bands are configurable so a clip can be tuned
  without a code change.
- Make extraction is alias-based. An unknown manufacturer or model yields no
  make, by design; the captioner's prompt asks for the make explicitly in
  Phase 3c to raise the hit rate.
- The sampler decodes every frame to advance the container, so its CPU cost is
  decode-bound even though only every `stride`-th frame is tracked.
- `requirements-vision.txt` still pins `opencv-python<5`, `transformers<5` and
  `Pillow<12`; those pins are widened in Phase 3f together with the rest of the
  vision extra. Phase 3a installed `opencv-python==5.1.0.95` explicitly.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->
## Phase 3b — detection, ByteTrack tracking, zones and dwell events

### Generated

**Goal of the phase:** turn sampled frames into tracked objects and
captioning-relevant events without making any security decision. The detector
runs YOLO, lets Ultralytics ByteTrack assign ids, tests each box against the
configured zone polygons with supervision, reads confirmed dwell, measures the
dominant colour of the box crop, and emits `new_track`, `zone_entry` and
`dwell_threshold` events. The rule engine remains the only place an alert is
decided.

**Files created**

- `src/drone_agent/vision/detector.py` — `Detector`, `DetectorStats`,
  `TrackedObject`, `VisionEvent`, `FrameDetections`.
- `tests/test_vision_detector.py` — 22 offline tests with a fake YOLO model.
- `scripts/detector_smoke.py` — manual real-weights run (not collected by
  pytest).
- `scripts/draw_zones.py` — save one frame with the configured polygons drawn.
- `README.md` — install, commands, the detection-vs-rule confidence rationale,
  frame-buffer scaling, and the Ultralytics AGPL-3.0 note.

**Files changed**

- `config.yaml` — `detector.conf: 0.30` with a comment explaining the recall
  floor, and new `zone_max_absent_frames: 30`.
- `src/drone_agent/config.py` — `DetectorConfig.conf` default 0.30,
  `zone_max_absent_frames` field (`ge=1`).
- `src/drone_agent/vision/__init__.py` — lazy exports for the new detector
  names.
- `tests/test_config.py` — default and `ge=1` validation for
  `zone_max_absent_frames`.
- `.gitignore` — `*.pt` and the fallback `data/*.jpg`.
- `docs/RESEARCH_NOTES.md` — ultralytics and supervision rows marked
  implemented, zone-absence semantics, frame-buffer note, installed versions.
- `docs/AI_USAGE_LOG.md` — this entry.

**Commands run**

```text
.venv/Scripts/python -m pip install "ultralytics==8.4.224" "supervision==0.32.3"
.venv/Scripts/python -m pytest tests/test_vision_detector.py -q
.venv/Scripts/python -m pytest tests/test_vision_detector.py tests/test_config.py -q
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests scripts
.venv/Scripts/python scripts/detector_smoke.py --video data/clip.mp4
.venv/Scripts/python scripts/draw_zones.py --video data/clip.mp4 --time 1.0
```

**Results**

- Installed `ultralytics==8.4.224`, `supervision==0.32.3`; torch stayed
  `2.15.0+cpu`, numpy `2.5.5`, opencv `5.1.0`, Pillow `13.0.0`. Ultralytics
  auto-installed `lap==0.5.14` on the first tracking run.
- `pytest tests/test_vision_detector.py` — **22 passed**.
- `pytest tests/test_vision_detector.py tests/test_config.py` — **44 passed**.
- `pytest -m "not rules_core"` — **228 passed, 2 skipped, 14 deselected**
  (was 205 before this phase).
- `pytest -m rules_core` — **14 failed, 0 errors**, every one still a
  `NotImplementedError` from an author-owned stub.
- `ruff check src tests scripts` — all checks passed.
- `rules.py` and `tests/test_rules.py` were not modified.

**Real smoke run**

Clip: `data/clip.mp4`, the Ultralytics `solutions_ci_demo.mp4` sample
(62 frames, 30 fps, 640×360, 270,967 bytes), tracked at
`vision.tracking_fps: 10` (21 tracked frames). Weights: `yolo26n.pt`,
5,544,453 bytes, downloaded once and moved to `data/models/yolo26n.pt`.

```text
detector: frames=21 detections=402 untracked=0 tracks=27 new=27 zone_entries=3 dwell=0
sampler:  read=62 tracked=21 motion=0 captioned=0
events:   {'new_track': 27, 'zone_entry': 3}
speed:    21 frames in 11.29s = 1.86 detection fps (CPU)
versions: ultralytics=8.4.224 supervision=0.32.3 torch=2.15.0+cpu opencv=5.1.0 numpy=2.5.5
```

Zone entries landed at t=1.00 s (track 1, dock, dwell 0.10 s), t=1.30 s
(track 23, dock, 0.10 s) and t=1.50 s (track 11, dock, 0.10 s). The clip is
only ~2 s long, so no `dwell_threshold` event could fire (the default
threshold is 45 s); the threshold path is covered by the synthetic tests. The
`motion` flag stayed false across this clip, which is a sampler observation
for Phase 3c to revisit, not a detector issue. The 1.86 fps figure includes
first-call model warm-up.

`scripts/draw_zones.py --time 1.0` wrote `data/output/zones_check.png`
(frame 30, 640×360) with all three configured polygons and names drawn.

**How the detector works**

- Construction resolves `vision.detector.classes` (names) to the model's
  numeric class ids through `model.names`; an unknown name raises `ValueError`
  immediately instead of silently detecting nothing. It also logs a warning
  when a zone named by the rules (`restricted_zone_entry.zones` plus the
  optional vehicle gate zone) is absent from `vision.zones`.
- `process(frame)` calls `model.track(...)` with `persist=True`,
  `tracker="bytetrack.yaml"` and the configured conf/iou/imgsz/classes/device.
  Boxes without a ByteTrack id are not emitted, because the project
  `Detection` requires a track id; they are counted in `untracked`.
- Zones are built once from the first frame's resolution by scaling the
  normalised polygons and rounding to integer pixels. A resolution change
  mid-stream raises rather than silently drawing zones in the wrong place.
- Every configured `sv.PolygonZone` is triggered on every tracked frame,
  including frames with no detections, so `max_absent_frames` can expire a
  lost track. `time_in_zone` supplies confirmed dwell; `TrackedObject.zones`
  and `dwell_s` keep only finite readings. `Detection.zone` is the first
  confirmed zone in config order.
- `dominant_color` runs on the clipped box crop with the Phase 3a central-crop
  and achromatic-band settings. `to_detection()` prefixes the id with `V`
  (`V7`), keeps the pixel colour over a caption colour, and merges caption
  make/type attributes.
- Objects sort by track id; events sort by `(track id, kind, zone config
  order)`, so repeated runs are reproducible.

**Event semantics**

| Event | Emitted when | Dedupe |
|---|---|---|
| `new_track` | first frame a ByteTrack id is seen | once per id per run |
| `zone_entry` | a known track's dwell becomes finite, or resets after a confirmed exit/long absence | once per stay |
| `dwell_threshold` | confirmed dwell reaches `captioner.dwell_threshold_s`, or `rules.loitering.dwell_seconds` when that is null | once per (track, zone, stay); resets when dwell resets |

A track first seen inside a zone gets `new_track` only; `zone_entry` is for
later entries. These are caption triggers, not alerts.

**Decisions recorded during this phase**

- `vision.detector.conf` is 0.30, deliberately below `rules.min_confidence`
  (0.60). The detector is a recall floor for the tracker; the rule gate is the
  alert-precision gate. This is documented in `README.md`.
- Track ids are prefixed `V` in the project model to avoid colliding with the
  simulator's `T1`/`P1` ids if both sources share a database.
- `zone_max_absent_frames` defaults to 30 to match ByteTrack's `track_buffer`.
  Both are frame counts, so they scale with `tracking_fps`; the README says so.
- Untracked boxes are dropped from `Detection` output and counted, because the
  domain model cannot represent a track-less observation.
- Dwell comes from supervision's public `time_in_zone` rather than a second
  custom clock, so entry backdating and absence tolerance have one owner.
- `scripts/draw_zones.py` is a calibration aid only; it does not feed the
  pipeline.

**Limitations**

- The real smoke clip is a short street demo, not drone footage, and the
  configured polygons are placeholders. It proves the wiring, ids, zone
  entries and dwell readings, not zone calibration for the final video.
- The detector is CPU-only in this run (~1.9 detection fps including warm-up).
  A longer clip will be slow; GPU is available through `detector.device`.
- Zone membership uses one anchor (`bottom_center` by default). A box whose
  bottom centre sits on a polygon edge can flicker; `zone_min_crossing`
  absorbs single-frame noise.
- The detector does not caption, annotate, write to the database or touch the
  CLI. Those arrive in Phases 3c–3e.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

## Phase 3c - captioner, template fallback, cache and model comparison

### Generated

**Goal of the phase:** attach a caption to every sampled frame without making a
rule decision. Frames selected by a detector event, by motion or by the baseline
clock get a real VLM caption when the caption budget allows; every other frame
gets a deterministic template caption built from the detections. The model is
never called for a template frame, captions are cached on disk by video hash,
model, revision, prompt and frame index, and the captioner measures its own
latency and peak memory.

**Files created**

- `src/drone_agent/vision/captioner.py` - `Caption`, `CaptionPlan`,
  `CaptionerStats`, `CaptionCache`, `Captioner`, the `CaptionBackend`
  protocol, `SmolVLMCaptioner`, `Florence2Captioner`, `template_caption`,
  `caption_attributes` and `build_backend`.
- `tests/test_vision_captioner.py` - 30 offline tests with a fake backend and a
  deterministic clock/RSS reader.
- `tests/test_compare_selection.py` - 6 offline tests for the comparison frame
  selector.
- `scripts/diff_report.py` - per-frame frame-difference report and threshold
  proposal.
- `scripts/caption_smoke.py` - manual one-model, one-frame smoke test.
- `scripts/compare_captioners.py` - per-model subprocess comparison and
  `docs/MODEL_COMPARISON.md` writer.
- `docs/MODEL_COMPARISON.md` - provisional comparison report (the official run
  is deferred until the final clip is in `data/clips/`).

**Files changed**

- `config.yaml` - new captioner keys: `backend`, pinned `model_revision`,
  `fallback_*`, `comparison_*`, `allow_remote_code`, `max_captions`,
  `expected_latency_s`, `max_caption_minutes`, `cache_dir`, `vehicle_labels`,
  and `motion` added to `events`. `diff_threshold` lowered from 12 to 3
  (provisional).
- `src/drone_agent/config.py` - `CaptionEvent` gains `motion`;
  `CaptionerConfig` gains the new fields and validation; `cache_dir` is
  resolved relative to the config file.
- `src/drone_agent/vision/sampler.py` - `SampledFrame.diff_score` is now
  exposed (default 0.0) so the raw difference can be logged.
- `src/drone_agent/vision/__init__.py` - lazy exports for the captioner names.
- `tests/test_vision_sampler.py`, `tests/test_config.py` - new assertions.
- `requirements-vision.txt` - `num2words` and `psutil` added.
- `README.md` - SmolVLM2 (Apache-2.0) and Florence-2 (MIT) licence notes.
- `docs/RESEARCH_NOTES.md` - smoke outcome and pinned revisions.
- `.gitignore` - `data/cache/` and `data/clips/`.
- `docs/AI_USAGE_LOG.md` - this entry.

**Model smoke (2026-12-02, CPU, Python 3.12.5, torch 2.15.0+cpu,
transformers 5.24.1)**

| model | revision | load (s) | first caption (s) | steady caption (s) | peak RSS (MB) | result |
|---|---|---|---|---|---|---|
| `microsoft/Florence-2-base` | `5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac` | - | - | - | - | **failed to load** |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | 23.7 | 24.7 | 22.9 | 1573 | usable |
| `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | `9cda5c165b28c68a52e9bb542d2b89f0f6963709` | 19.3 | 17.5 | 16.2 | 1136 | usable |

Florence-2-base fails with
`AttributeError: 'Florence2LanguageConfig' object has no attribute 'forced_bos_token_id'`:
its remote code targets transformers 4.x and this machine runs 5.24.1.
Downgrading transformers would risk the SmolVLM2 path, so the agreed fallback
is used: the comparison pair is SmolVLM2-500M vs SmolVLM2-256M and the pipeline
default stays SmolVLM2-500M until the author's manual labels decide. The
Florence revision is recorded above and in the config for reference only;
`allow_remote_code` stays `false`.

**Frame-difference calibration (provisional)**

`scripts/diff_report.py --video data/clip.mp4` logged 21 tracked frames. The
20 comparable scores were min 3.34, p10 3.37, p50 3.52, p90 3.74, max 4.09.
With the old `diff_threshold: 12` no frame was motion; with 3 every comparable
frame is motion, and with 4 only one is. Because this clip is a short demo
street clip rather than drone footage, `diff_threshold: 3.0` is marked
**PROVISIONAL** in `config.yaml`; it must be re-run with `diff_report.py` on
the author's real clip before being treated as calibrated.

**Budget and cache**

- `max_captions` caps real VLM calls only. Ambient triggers (`motion`,
  `baseline`) may use at most half of the cap; event triggers
  (`new_track`, `zone_entry`, `dwell_threshold`) use the remainder. Once a
  bucket is exhausted the frame gets a template caption.
- `plan()` is called before decoding with `ceil(duration_s * tracking_fps)`;
  it reports `upper_bound`, `planned`, `estimated_s` and `over_budget`, and
  warns without aborting when the estimate exceeds `max_caption_minutes`.
- The in-process cache is a `dict[int, Caption]`; the persistent cache is
  `data/cache/captions.json` (gitignored), keyed by
  `sha256(video) | model | revision | prompt | frame`. Template captions are
  never stored. Writes are atomic.
- Decoding is greedy (`do_sample=False`, `num_beams=1`) inside
  `torch.inference_mode()`, with a fixed `max_new_tokens` and a fixed prompt.
  Empty model output falls back to the template caption and returns the
  reserved budget slot.

**Attributes**

`parse_make_and_type` is applied to the real caption, but the parsed
`make`/`type` are attached only when the primary object's label is in
`vision.captioner.vehicle_labels`. A person is never turned into a truck by a
caption that mentions one. Missing make stays absent, never `""`.

**Commands run**

```text
python scripts/caption_smoke.py --model microsoft/Florence-2-base \
  --revision 5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac --allow-remote-code
python scripts/caption_smoke.py \
  --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad
python scripts/caption_smoke.py \
  --model HuggingFaceTB/SmolVLM2-256M-Video-Instruct \
  --revision 9cda5c165b28c68a52e9bb542d2b89f0f6963709
python scripts/diff_report.py --video data/clip.mp4
python scripts/compare_captioners.py --video data/clip.mp4 --frames 4 \
  --out data/output/MODEL_COMPARISON_provisional.md
```

**Comparison wiring check (provisional)**

The first provisional run reported ~120 s per caption, about six times the
smoke measurement. Cause: Ultralytics sets `OMP_NUM_THREADS=1` when the parent
builds the YOLO detector, and the comparison workers inherited that variable,
so torch ran single-threaded. `scripts/compare_captioners.py` now removes
`OMP_NUM_THREADS`/`MKL_NUM_THREADS` from the worker environment. After the fix
the same 4 demo frames measured:

| model | mean latency (s) | p95 (s) | peak RSS (MB) |
|---|---|---|---|
| SmolVLM2-500M | 22.7 | 23.4 | 1669 |
| SmolVLM2-256M | 18.7 | 19.5 | 1398 |

This confirms the smoke numbers and makes the two-model comparison fair. The
committed `docs/MODEL_COMPARISON.md` is marked **PROVISIONAL** and was produced
from 4 frames of the demo clip; it has no-detection frames only when the clip
actually contains any (the demo clip has detections on every frame).

**Deferred to the author**

The official comparison is a separate manual step once the real clip is in
`data/clips/`:

```text
python scripts/compare_captioners.py --video data/clips/<clip>.mp4
```

`docs/MODEL_COMPARISON.md` is generated by that command; its `correct?` and
`notes` columns are intentionally empty for manual labelling. The committed
report is explicitly provisional and was produced from a small sample of the
demo clip to prove the wiring.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

## Reviewer-readiness fixes (before the video pipeline)

### Generated

**Goal of the phase:** make the repository installable and understandable by
someone who has never seen it. Six concrete fixes: lazy LangChain imports,
real requirements files, a reviewer-facing README, line-ending normalisation,
a caption budget that fits its own time budget, and a daytime telemetry clock.
No rule logic and no detection behaviour changed.

**Files created**

- `requirements-lock.txt` - every third-party dependency pinned to the exact
  version this project was tested with, generated from `pip freeze`.
- `.gitattributes` - `* text=auto eol=lf` plus binary markers for images,
  video, model weights, databases and archives.

**Files changed**

- `src/drone_agent/agent/agent.py` - `BaseChatModel` moved behind
  `TYPE_CHECKING`; `init_chat_model` and `create_agent` are resolved at call
  time through a new `import_langchain()` helper that raises an actionable
  `RuntimeError` when the `agent` extra is missing.
- `src/drone_agent/agent/tools.py` - `langchain.tools.tool` is imported inside
  `build_tools()`, so the module imports without LangChain.
- `src/drone_agent/demo.py` - the agent-availability probe now checks for
  LangChain itself instead of relying on the package import failing; the
  vector-search step degrades with an honest message when the `search` extra
  is missing instead of crashing with `ModuleNotFoundError`.
- `src/drone_agent/cli.py` - the `agent` command reports a missing `agent`
  extra and exits 2; `process-video` and `benchmark` no longer print phase
  names.
- `src/drone_agent/config.py` - `CaptionerConfig` defaults changed to
  `max_captions=50`, `expected_latency_s=23.0`, `max_caption_minutes=20.0`;
  `VisionTelemetryConfig.start` defaults to 14:30 UTC; new dependency-free
  `.env` reader (`_read_dotenv`) that supplies the LLM keys without ever
  writing to `os.environ`; new config discovery that also looks in the
  working directory (see finding 4).
- `config.yaml` - `max_captions: 50`, telemetry start `2026-12-02T14:30:00Z`.
- `pyproject.toml` - `typer>=0.16,<0.20` (see the click finding below).
- `requirements.txt` - now installs `.[dev,search,agent]`.
- `requirements-vision.txt` - aligned with the tested versions:
  `opencv-python>=5.1,<6`, `numpy>=2.0,<3`, `Pillow>=10,<14`,
  `ultralytics>=8.4,<9`, `supervision>=0.32,<1`, `transformers>=5.24,<6`,
  `num2words`, `psutil`. `accelerate`, `sentencepiece` and `protobuf` were
  dropped: they were never installed and are not needed for the SmolVLM2
  path.
- `README.md` - rewritten for a reviewer: install on Windows and
  Linux/macOS, `.env`, how to get a clip, quick start commands that were
  executed and verified, design decisions, testing and licences. No phase
  language.
- `tests/test_agent.py`, `tests/test_tools.py`, `tests/test_vector_search.py`
  - skip themselves when the optional extras are absent.
- `tests/test_config.py` - new assertions for the caption budget, the daytime
  telemetry clock, the `.env` behaviour and the config discovery.
- `tests/test_cli_smoke.py` - the unimplemented-command test no longer expects
  phase wording.
- `docs/RESEARCH_NOTES.md` - the lazy-import rule, the typer/click finding
  and the refreshed version table.

**Findings while doing this**

1. `python -m drone_agent --help` crashed with
   `TypeError: Parameter.make_metavar() missing 1 required positional argument:
   'ctx'`. Cause: typer 0.15 calls click's `make_metavar()` without the `ctx`
   argument that click 8.2 introduced. Downgrading click is not possible -
   `huggingface-hub` 2.5 requires `click>=8.4.2` - so the fix is typer 0.16 or
   newer. Tested with typer 0.19.0 and click 8.5.1.
2. `.env.example` told the user to copy a file to `.env`, but nothing ever
   read `.env`. The config now reads the known LLM keys from a `.env` next to
   the config file, with real environment variables taking precedence. The
   reader returns values instead of mutating `os.environ`, so loading a
   config has no side effects on the process.
3. `demo --scenario search-agent` crashed on a core-only install with
   `ModuleNotFoundError: No module named 'numpy'`. It now prints an honest
   message and skips the two vector steps.
4. **A wheel install could not find `config.yaml` at all.** The default path
   was derived from the package location
   (`Path(__file__).parents[2] / "config.yaml"`), which is correct for an
   editable install and wrong for `pip install .`, where the package lives in
   `site-packages`. Every command that loads the config failed with
   `config file not found: ...\Lib\config.yaml` - which is exactly what the
   README tells a reviewer to do. The lookup now searches the source tree
   first and the working directory second, and the error message lists every
   place it looked. Found only because the fresh-venv check installed the
   project as a wheel instead of `-e .`.
5. The full-stack fresh venv also revealed that `tests/test_tools.py` and
   `tests/test_search.py` call `load_config()` with no argument, so they
   silently depended on the source-tree guess. They now run against the
   working-directory copy.

**Verification**

```text
# fresh venv, core only
python -m venv venv-core
venv-core\Scripts\python -m pip install -e ".[dev]"
venv-core\Scripts\python -m pytest -m "not rules_core" -q      # 155 passed, 13 skipped
venv-core\Scripts\python -m drone_agent --help                  # works
venv-core\Scripts\python -m drone_agent demo --scenario pipeline --fast      # works
venv-core\Scripts\python -m drone_agent demo --scenario search-agent --fast  # works, degrades honestly

# fresh venv, full stack (wheel install, as a reviewer would do)
python -m venv venv-full
venv-full\Scripts\python -m pip install -r requirements.txt
venv-full\Scripts\python -m pytest -m "not rules_core" -q      # 175 passed, 7 skipped
venv-full\Scripts\python -m drone_agent demo --scenario pipeline --fast      # works, 3 alerts
venv-full\Scripts\python -m drone_agent demo --scenario search-agent --fast  # works, sqlite_vec backend

# resolution checks
venv-core\Scripts\python -m pip install --dry-run -r requirements-vision.txt  # resolves, 55 packages
venv-core\Scripts\python -m pip install --dry-run -r requirements-lock.txt    # resolves

# working environment
python -m pytest -m "not rules_core" -q    # 271 passed, 2 skipped, 14 deselected
python -m pytest -m rules_core -q          # 14 failed by design
python -m ruff check src tests scripts      # clean
```

**Caption budget**

`max_captions` is now 50 with `expected_latency_s: 23.0` and
`max_caption_minutes: 20`, so the upfront estimate is 1150 s (19.2 min) and
stays inside the budget. A test asserts the shipped configuration satisfies
`max_captions * expected_latency_s <= max_caption_minutes * 60`.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->

---

## Phase 3d — the video pipeline

### Generated

**Goal of the phase:** turn a clip into the same rows a simulated patrol
produces — telemetry, frames, detections, visits, alerts, summaries, search
hits and an annotated video — without touching the rule engine. The clip
goes through the existing sampler, detector and captioner, gets synthetic
telemetry, and is written to its own database.

**Files created**

- `src/drone_agent/vision/telemetry.py` — `SyntheticTelemetry`, `TelemetryPoint`.
- `src/drone_agent/vision/annotate.py` — `AnnotatedWriter`.
- `src/drone_agent/vision/pipeline.py` — `run_video_pipeline`, `process_video`,
  `PipelineStats`, `PipelineResult`, `VideoRunResult`.
- `config.video.yaml` — the demo variant (extends `config.yaml`).
- `tests/test_vision_telemetry.py` — 11 offline tests.
- `tests/test_vision_pipeline.py` — 16 offline tests with a fake detector and a
  fake captioner.
- `tests/test_vision_annotate.py` — 6 offline tests, including a playback
  check that reads the written video back with OpenCV.

**Files changed**

- `src/drone_agent/config.py` — `PathsConfig.video_db`; `CaptionerConfig.torch_threads`;
  `VisionTelemetryConfig.fallback_zone` and `position_jitter_m`; `extends:`
  support with a deep merge and a cycle guard.
- `src/drone_agent/models.py` — `FrameRecord.image_path`.
- `src/drone_agent/db.py` — `insert_frames` writes `frames.image_path`. The
  column already existed in the schema; the simulation path writes `NULL`,
  so its behaviour is unchanged.
- `src/drone_agent/vision/captioner.py` — `configure_torch_threads`, applied
  by every HuggingFace backend before the weights are loaded.
- `src/drone_agent/vision/__init__.py` — lazy exports for the new names.
- `src/drone_agent/cli.py` — `--db` on `alerts`, `query`, `search`, `visits`,
  `summary` and `agent`; the `process-video` command; `demo --scenario video`.
- `src/drone_agent/demo.py` — `run_video_demo`, `reset_video_outputs`,
  `load_comparison`.
- `scripts/compare_captioners.py` — the torch thread count is set from the
  config in the worker; the report records it; a JSON sidecar
  (`docs/MODEL_COMPARISON.json`) is written for the terminal table.
- `config.yaml` — `paths.video_db`, `captioner.torch_threads: 12`,
  `telemetry.fallback_zone`, `telemetry.position_jitter_m`,
  `output.frames_dir`, `output.save_frames`.
- `tests/conftest.py` — the `video_cfg` fixture, shared by the vision tests.
- `tests/test_config.py`, `tests/test_cli_smoke.py` — new assertions.
- `README.md`, `docs/DEMO_SCRIPT.md`, `docs/VIDEO_CHECKLIST.md`,
  `docs/RESEARCH_NOTES.md` — the reviewer-facing documentation.

**Untouched, as instructed:** `src/drone_agent/rules.py` and
`tests/test_rules.py` (no commits after Phase 0), and all ten `TODO(user)`
stubs.

**Commands run**

```text
.venv/Scripts/python -m pytest tests/test_vision_telemetry.py -q
.venv/Scripts/python -m pytest tests/test_vision_pipeline.py -q
.venv/Scripts/python -m pytest tests/test_vision_annotate.py -q
.venv/Scripts/python -m pytest -m "not rules_core" -q
.venv/Scripts/python -m pytest -m rules_core -q
.venv/Scripts/python -m ruff check src tests scripts
.venv/Scripts/python -m drone_agent process-video --video data/clip.mp4 --template
.venv/Scripts/python -m drone_agent process-video --video data/clip.mp4
.venv/Scripts/python -m drone_agent query  --db data/video.db --limit 5
.venv/Scripts/python -m drone_agent summary --db data/video.db
.venv/Scripts/python scripts/compare_captioners.py --video data/clip.mp4 --frames 4
```

**How the pipeline works**

- `run_video_pipeline()` walks the sampler once: detect, resolve the frame's
  zone, caption, attach the synthetic telemetry, build a `FrameRecord`, write
  the annotated frame. Everything it needs is injectable, so the tests pass a
  fake detector and a fake captioner and never load a model.
- The frame's zone is resolved in this order: the zone of the first detected
  object, then the zone whose polygon contains the frame centre, then
  `vision.telemetry.fallback_zone`. A clip has no GPS, so the last case is a
  deliberate "not in a named zone".
- The clip's telemetry is synthesised: a UTC clock that starts at
  `vision.telemetry.start` and advances with the source timestamp, a linearly
  falling battery, and a **fixed** position (`position_jitter_m: 0`).
- Only a frame that received a real caption gets a JPEG on disk and an
  `image_path`; the path is relative to `paths.data_dir`. A template caption
  is deterministic and needs no picture.
- `process_video()` writes the frames to `paths.video_db` through the ordinary
  `ingest_frames()` path, so the clip is evaluated by the same rules, indexed
  by the same search and answered by the same agent as a simulated patrol.
- The database is separate on purpose: `frames.frame_id` is the primary key
  and the simulator already uses 0...293, so a clip in the same table would be
  dropped by the duplicate-frame guard. Every read command takes `--db`.

**Findings while doing this**

1. **Ultralytics steals the caption thread budget.**
   `ultralytics.utils.torch_utils.select_device()` calls
   `torch.set_num_threads(cpu_threads(NUM_THREADS))` on CPU, and `NUM_THREADS`
   defaults to `min(8, cpu_count() - 1)` - 8 on this 16-core machine. The
   first measurement was `mean 27.3s, p95 32.9s` in the pipeline against
   `mean 22.72s` in the comparison script, and the gap was the thread count,
   not the model.
2. **The obvious fix is a trap.** Re-applying `torch.set_num_threads(12)`
   after every detection made a caption take **half an hour** instead of 23
   seconds; the process sat at 12 % CPU with no network traffic.
   `torch.set_num_threads` is documented as unsafe once parallel work has
   started. The fix is to configure the budget once, before any parallel
   work, and to align Ultralytics' own `NUM_THREADS` constant with the
   configured value (`configure_ultralytics_threads`), so the detector asks
   for the number the config wants and nothing changes mid-run.
3. **The two latencies are not measured under the same conditions.**
   `compare_captioners.py` runs one model per subprocess, so only the caption
   model is resident. The pipeline holds the detector and the captioner in one
   process: 4.0 GB private, and on this 8 GB box the working set is trimmed
   to 263 MB while 3.7 GB of the pagefile is in use, so every caption pages
   the weights back in. The in-pipeline number is therefore larger than the
   isolated one on this machine, and the reason is memory, not the model.

### What I changed, decided and why

<!-- Author-owned. Left intentionally blank. -->
