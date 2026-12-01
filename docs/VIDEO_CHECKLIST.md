# Video checklist

Ground rule: **record the demo videos only after `rules.py` is green and the
data has been re-ingested.** Recording against the Phase 1 database would show
a warning panel and three alerts instead of the full rule output, and the video
would misrepresent the finished system.

## Before recording any video

- [ ] `pytest -m rules_core -q` is green (all author-owned rules implemented).
- [ ] `pytest -m "not rules_core" -q` is green.
- [ ] `ruff check src tests` is clean.
- [ ] The demo database is freshly rebuilt: `python -m drone_agent demo --reset`
      removes the derived tables and the old DB.
- [ ] `python -m drone_agent simulate --out data/patrol.json` and
      `python -m drone_agent ingest --input data/patrol.json` were re-run after
      `rules.py` went green, so alerts, visits, vectors and summaries all match
      the current rules.
- [ ] `python -m drone_agent summary --write` has been run.
- [ ] The active vector backend and embedder are printed and match what the
      recording should show (`sqlite_vec` + MiniLM once `.[search]` is
      installed).
- [ ] No `.env` key, token or path is visible on screen.

## Per video

- [ ] **Video 1 — pipeline:** `demo --scenario pipeline`, full alert table,
      health rules, warning panel absent.
- [ ] **Video 2 — video ingest:** real clip processed, annotated output saved.
- [ ] **Video 3 — search + agent:** semantic and hybrid search, the six tools
      (`agent --show-tools`), a question answered only from tool results, and
      the deterministic summary fallback if no key is configured.
- [ ] **Video 4 — benchmark:** scale run with the configured frame counts.

## Honesty checks

- [ ] Every alert shown comes from the current rule engine, not a stale DB.
- [ ] If the LLM is not configured, the recording shows the deterministic
      summary and says so; it does not imply an LLM answered.
- [ ] If the hashing embedder is active, the output says it is test-only and not
      semantic.
