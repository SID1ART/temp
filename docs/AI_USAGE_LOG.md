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