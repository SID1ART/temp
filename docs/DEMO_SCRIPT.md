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

## Video 2 — real video (Phase 3)

**Status: placeholder.** The real-video pipeline (sampling, detection,
captioning, annotated output) arrives in Phase 3.

```powershell
.\.venv\Scripts\python.exe -m drone_agent process-video --video data/clip.mp4
```

Until Phase 3 lands, this command exits with status 2 and says the feature
arrives in a later phase. Do not record this section before then.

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
