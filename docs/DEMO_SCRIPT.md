# Demo script

Four screen recordings, one per phase. Every command is literal: copy it from
this file. The pipeline is seeded and offline, so every run produces the same
lines.

Before recording, work through `docs/VIDEO_CHECKLIST.md`: the videos must be
recorded **after `rules.py` is green and the data has been re-ingested**.

All commands run from the repository root with the project virtualenv:

```powershell
.\.venv\Scripts\python.exe -m drone_agent ...
```

> **The public sample clip is not for the recordings.** `data/clip.mp4` is the
> Ultralytics street-footage sample used during development. Its licence is
> unverified and it is not drone footage. Use your own clip for anything you
> publish.

---

## Video 1 — pipeline (Phase 1)

**What it shows:** the simulator produces a patrol, the ingest stores it and
evaluates the rules, the alerts are listed with their evidence, and the demo
prints the summary table.

```powershell
.\.venv\Scripts\python.exe -m drone_agent demo --reset
.\.venv\Scripts\python.exe -m drone_agent demo --scenario pipeline --fast
```

Expected on screen:

- `STEP 1/5 - Simulate patrol` — `Wrote 294 frames (293 unique)`.
- `STEP 2/5 - Ingest frames and evaluate rules` — `Inserted 293 frames, 124
  detections, 6 visits (1 duplicate(s) skipped, 1 reordered).`
- `STEP 3/5 - Alerts` — one line per alert: `time | severity | rule | zone |
  message`.
- `STEP 4/5 - Explain` — the episode id and the evidence JSON per alert.
- `STEP 5/5 - Summary` — the `Patrol summary` table: frames, objects, visits,
  alerts by severity, confidence-gate rejections, cooldown suppressions.

Close-ups worth showing:

```powershell
.\.venv\Scripts\python.exe -m drone_agent alerts --explain
.\.venv\Scripts\python.exe -m drone_agent query --object "blue f150"
.\.venv\Scripts\python.exe -m drone_agent visits --subject "blue f150"
```

The last command prints `2 visit(s)`: the truck entered twice.

**Voiceover points:** telemetry is the source of truth; every alert carries an
episode id and machine-readable evidence; duplicate and out-of-order frames are
handled at ingest.

---

## Video 2 — real video

**What it shows:** a clip is sampled, detected and tracked, the zones and
dwell timers are measured, the VLM captions only the frames worth captioning,
synthetic telemetry is attached, the frames land in the video database, and an
annotated video is written.

```powershell
.\.venv\Scripts\python.exe -m drone_agent demo --reset
.\.venv\Scripts\python.exe -m drone_agent demo --scenario video --fast
```

Expected on screen:

- `STEP 1/6 - Reset the video database` — `reset: removed 1 video database
  file(s)`. The clip database is `data/video.db`; the simulated patrol keeps
  its own `data/drone.db`.
- `STEP 2/6 - Caption plan` — the backend, the model, the budget
  (`50 call(s), ~1150s, limit 20 min`) and the torch thread count.
- `STEP 3/6 - Process the clip` — the `Gating stats` table: frames read,
  frames tracked, motion frames, skipped by difference gate, sent to the VLM,
  template captions, caption cache hits, frames saved, detections, torch
  threads, elapsed. Then the measured caption latency and the path of the
  annotated video.
- `STEP 4/6 - Search the clip` — the frames the captioner described.
- `STEP 5/6 - Alerts and summary` — the alerts and the one-sentence summary.
- `STEP 6/6 - Model comparison` — the latency / peak-memory table read from
  `docs/MODEL_COMPARISON.json`. If that file is missing the step says which
  script to run; **do not cut that line out of the recording**.

Close-ups worth showing:

```powershell
.\.venv\Scripts\python.exe -m drone_agent process-video --video data/clip.mp4
.\.venv\Scripts\python.exe -m drone_agent query  --db data/video.db --object "person"
.\.venv\Scripts\python.exe -m drone_agent alerts --db data/video.db --explain
.\.venv\Scripts\python.exe -m drone_agent summary --db data/video.db
```

And the annotated video itself: `data/output/clip_annotated.mp4`.

### Before you record this section

- **Put your own clip in `data/clips/` and point `vision.video` at it.** The
  public sample is a wiring check: it is street footage, **its licence is
  unverified**, and it must not appear in the final recording.
- **Re-draw the zones.** The polygons are normalised image coordinates for
  the old camera angle. `python scripts/draw_zones.py --video <clip> --time
  1.0` writes a frame with the current polygons so you can check them.
- **Re-calibrate the difference threshold.** `python scripts/diff_report.py
  --video <clip>` prints the per-frame scores and proposes a
  `vision.diff_threshold`. The shipped value is marked `PROVISIONAL`.
- **Re-run the model comparison** on your clip, then fill in the `correct?`
  and `notes` columns of `docs/MODEL_COMPARISON.md` by hand.
- **Check the free memory before the run.** The caption model is ~2 GB of
  weights and the pipeline holds the detector and the captioner together.
  On a memory-starved machine the captions page in and the on-screen
  latency becomes minutes instead of seconds.

```powershell
.\.venv\Scripts\python.exe -m drone_agent process-video --config config.video.yaml
```

`config.video.yaml` is a **demo setting**: it lowers the loitering dwell so a
short clip can show the rule firing once `rules.py` is implemented. Use it
for the recording, not for real footage.

**Voiceover points:** the frame-difference gate decides which frames are
worth a caption, not which frames are tracked — ByteTrack needs a continuous
stream to keep a track id alive for a stationary person; the caption budget
is split between event frames and ambient frames and every frame that does
not get a call still gets a deterministic template caption; the clip's
telemetry is synthesised because a video file carries no GPS; and the clip
lives in its own database so it can never contaminate the patrol data.

---

## Video 3 — search and agent (Phase 2)

**What it shows:** semantic search over frame captions, hybrid search with
rank fusion, an object query with its visit count, the alert list, the
summaries, and the analyst agent answering from tool results only.

```powershell
.\.venv\Scripts\python.exe -m drone_agent demo --scenario search-agent --fast
```

Expected on screen:

- `STEP 1/5 - Semantic search` — the banner
  `Embedder: sentence-transformers/all-MiniLM-L6-v2 (semantic) | Vector backend:
  sqlite_vec`, then the dock frames for "person near the dock" with similarity
  scores.
- `STEP 2/5 - Hybrid search (FTS + vector, rank fusion)` — the F150 frames
  with fused scores.
- `STEP 3/5 - Object search with visit count` — `5 frame(s), visit_count=2`.
- `STEP 4/5 - Alerts` — the stored alerts.
- `STEP 5/5 - Summary` — the interval summaries and the one-sentence summary.
- Without an LLM key: `LLM not configured; showing deterministic summary
  instead.` — this line stays in the recording; it proves the demo runs
  offline.

Individual commands, if you want close-ups:

```powershell
.\.venv\Scripts\python.exe -m drone_agent search "person near the dock" --semantic --limit 5
.\.venv\Scripts\python.exe -m drone_agent search "blue f150 at the gate" --hybrid --limit 5
.\.venv\Scripts\python.exe -m drone_agent summary --write
.\.venv\Scripts\python.exe -m drone_agent summary --level final
```

With an LLM key in `.env`:

```powershell
.\.venv\Scripts\python.exe -m drone_agent agent --show-tools "How many times did the blue F150 enter?"
```

Expected on screen: the embedder/backend line, the six tool names with their
descriptions, and the answer. The answer must cite a frame id and a UTC
timestamp; the model has no other way to know what happened.

**Voiceover points:** MiniLM embeddings are stored as float32 BLOBs and
accelerated by a sqlite-vec `vec0` mirror; hybrid search fuses the lexical and
semantic rankings; the agent has six read-only tools and no SQL access, and
its answers are grounded in tool output only.

---

## Video 4 — benchmark (Phase 4)

**Status: placeholder.** The scalability benchmark arrives in Phase 4.

```powershell
.\.venv\Scripts\python.exe -m drone_agent benchmark --frames 100000
```

---

## Recording rules

- Never show a `.env` file, an API key or a terminal with secrets visible.
- Never edit a value in `config.yaml` during a recording; every threshold is
  configurable and the video must show the shipped configuration.
- If the hashing embedder is active (a test-only install), the output says
  `test-only, not semantic` — do not cut that line out of the recording.
