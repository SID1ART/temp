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

## Video 2 — the clip itself

- [ ] **The clip is your own footage.** The public sample (`solutions_ci_demo.mp4`)
      is street footage with an **unverified licence** and must not appear in
      a published recording.
- [ ] `vision.video` points at your clip and the path is visible on screen.
- [ ] The zone polygons were re-drawn for your camera angle
      (`scripts/draw_zones.py --video <clip> --time 1.0`).
- [ ] `vision.diff_threshold` was re-calibrated with
      `scripts/diff_report.py --video <clip>` and the `PROVISIONAL` comment
      was removed only if it is really final.
- [ ] The caption cache was cleared before the run, so the gating stats show
      real VLM calls rather than cache hits:
      `Remove-Item -Recurse -Force data\cache`.
- [ ] `docs/MODEL_COMPARISON.md` was regenerated on **your** clip and the
      `correct?` / `notes` columns were filled in by hand.
- [ ] The annotated video plays back. If the player refuses it, convert it:
      `ffmpeg -i data/output/clip_annotated.mp4 -c:v libx264 -pix_fmt yuv420p
      -movflags +faststart data/output/clip_annotated_h264.mp4`.
- [ ] The video database is `data/video.db` and the patrol database is
      `data/drone.db`; the recording shows the `--db` flag on the query
      close-ups.
- [ ] The machine had enough free memory for the run. SmolVLM2-500M in fp32
      is ~2 GB of weights and the pipeline holds the detector and the
      captioner together; on a memory-starved machine the captions page in
      and the on-screen latency becomes minutes instead of seconds.

## Honesty checks

- [ ] Every alert shown comes from the current rule engine, not a stale DB.
- [ ] If the LLM is not configured, the recording shows the deterministic
      summary and says so; it does not imply an LLM answered.
- [ ] If the hashing embedder is active, the output says it is test-only and not
      semantic.
- [ ] The torch thread count is on screen, so the caption latency in the
      recording can be reproduced on another machine.
- [ ] The model-comparison step is not cut out when the comparison file is
      missing; the line saying which script to run stays in.
