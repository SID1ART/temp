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