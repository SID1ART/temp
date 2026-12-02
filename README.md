# Drone Security Analyst Agent

A Python prototype that turns a drone patrol into something an analyst can
query. It records telemetry and frames into SQLite, evaluates a rule engine
over them, indexes the frames for full-text and vector search, and exposes six
read-only tools to an LLM agent that answers questions **only** from the
recorded data.

The repository also contains a real-video path: a frame sampler, a YOLO +
ByteTrack detector with zone and dwell events, and a VLM captioner with a
deterministic template fallback and a per-frame caption cache.

> **Status, stated plainly.** The drone-health rules (battery, altitude,
> telemetry gap) work end to end. The four detection rules
> (`night_person`, `loitering`, `restricted_zone_entry`, `vehicle_reentry`)
> are deliberately unimplemented stubs, and the CLI says so loudly on every
> run instead of pretending they fired. `process-video` and `benchmark` are not
> implemented yet. Everything else described below works today.

---

## Requirements

- Python **3.11 or newer** (developed and tested on 3.12.5).
- A network connection on first use: the embedding model
  (`all-MiniLM-L6-v2`, ~90 MB) is downloaded once, and the vision extras
  download YOLO and VLM weights on first use.
- Optional: an OpenAI-compatible API key if you want the LLM agent. **No key
  is needed** for the pipeline, the search, the rules or the demos.

---

## Install

### Windows (PowerShell)

```powershell
git clone https://github.com/SID1ART/temp.git
cd temp
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to activate the environment:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Linux / macOS (bash or zsh)

```bash
git clone https://github.com/SID1ART/temp.git
cd temp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs the project with the `dev`, `search` and `agent`
extras (`.[dev,search,agent]`): the CLI, the test suite, the semantic search
stack and the LangChain agent.

### Reproducible environment

`requirements-lock.txt` pins every third-party package to the exact version
this project was tested with (transformers 5.24.1, opencv-python 5.1.0.95,
torch 2.15.0, ultralytics 8.4.224, langchain 1.5.2, ...). It is the **full**
environment - core, dev, search, agent extras and the vision stack - because
that is the environment every measured number in `docs/` comes from.

```powershell
pip install -r requirements-lock.txt
pip install -e .[dev,search,agent]
```

There are **no local version tags** in the lock file - no `+cpu`, no `+cu` -
so it resolves the same way everywhere. On Linux and macOS the PyPI torch
wheel bundles CUDA, which is a much larger download than the CPU build.
Install the CPU build first if you do not want it:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
```

pip sees the requirement is already satisfied and leaves it alone. On
Windows the PyPI wheel is already the CPU build.

### Real-video extras (optional)

The vision pipeline needs OpenCV, Ultralytics and transformers. They are kept
out of the default install because they pull torch and are only needed when
you work with real footage:

```powershell
pip install -r requirements-vision.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only
```

Everything still works without them; the vision tests skip themselves.

---

## Configuration

### `config.yaml` — every tunable

All thresholds, windows, zone polygons, paths and model settings live in
`config.yaml`. No threshold is duplicated in code, so a reviewer can audit
the behaviour of the whole system in one file. Paths in the file are resolved
relative to the config file, so the app behaves the same from any working
directory.

The file is found in the source tree first and in the working directory
second, so both `pip install -e .` and `pip install .` work when you run the
commands from the project directory. `DRONE_AGENT_CONFIG` overrides both.

### `.env` — secrets only

Copy `.env.example` to `.env` next to `config.yaml` and fill in what you
need:

```dotenv
LLM_PROVIDER=openrouter
LLM_MODEL=your-model-id
LLM_BASE_URL=
LLM_API_KEY=your-key
```

- `.env` is read at start-up and only these keys are honoured: `LLM_PROVIDER`,
  `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `OPENROUTER_API_KEY`,
  `OPENAI_API_KEY`. Anything else in the file is ignored.
- A real environment variable always beats the file, so CI can override
  without editing anything.
- Reading the file never changes the environment of the process, and the key
  is excluded from reprs and never logged.
- `.env` is gitignored. Never commit it.

`DRONE_AGENT_CONFIG` selects a different config file and must be a real
environment variable.

---

## Getting a clip

The repository ships no footage: a drone video is private data, and the
`.gitignore` keeps `data/clips/` out of version control anyway.

**Option 1 - a public sample.** This is the clip used during development
(62 frames of street footage at 640x360, 30 fps). It is a **wiring check
only**:

- it is street footage, not drone footage;
- **its licence is unverified** - it is hosted in the Ultralytics assets
  repository without a licence file that names terms, so do not assume you
  may redistribute it;
- **it must not appear in the final recordings.** Use your own clip for
  anything you publish.

```powershell
New-Item -ItemType Directory -Force data/clips | Out-Null
curl.exe -L -o data/clips/solutions_ci_demo.mp4 `
  https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4
```

```bash
mkdir -p data/clips
curl -L -o data/clips/solutions_ci_demo.mp4 \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4
```

**Option 2 - your own clip.** Any MP4 that OpenCV can decode works. Put it in
`data/clips/` and point the config at it:

```yaml
vision:
  video: data/clips/your_clip.mp4
```

The zone polygons are normalised image coordinates (`0..1`), so they need to be
re-drawn for a new camera angle. `python scripts/draw_zones.py --time 1.0`
saves a frame with the current polygons drawn so you can check them.

### The demo config

`config.video.yaml` is a **demo setting**, not a production threshold. It
extends `config.yaml` and only changes the loitering dwell (45 s -> 3 s) and
the matching simulator interval, so a short clip can actually show the rule
firing once `rules.py` is implemented:

```powershell
python -m drone_agent process-video --config config.video.yaml
python -m drone_agent demo --scenario video --config config.video.yaml
```

Everything else - thresholds, zones, paths, model settings - is inherited
from `config.yaml`, so there is still exactly one place to audit. Any config
file may name another with `extends:`, and the named file is read first and
the child merged over it.

---

## Quick start

Every command below was run on this repository and works as shown. The entry
point is the module (`python -m drone_agent`); there is no console script.

```powershell
python -m drone_agent --help
```

### 1. Run the scripted demo

```powershell
python -m drone_agent demo --scenario pipeline --fast
```

Resets the database, generates a deterministic patrol, ingests it, evaluates
the rules, prints the alerts with their evidence and the patrol summary. The
output is byte-identical on every run.

### 2. Or drive the steps yourself

```powershell
python -m drone_agent simulate --out data/patrol.json
python -m drone_agent ingest   --input data/patrol.json
python -m drone_agent alerts   --explain
python -m drone_agent query    --object "blue f150"
python -m drone_agent search   "blue f150"
python -m drone_agent visits
python -m drone_agent summary
```

- `simulate` writes 294 frames (293 unique) of a seeded patrol.
- `ingest` loads them into SQLite, evaluates the rules, records visits and
  indexes the frames. On the first run it downloads the MiniLM embedding
  model.
- `alerts` lists the stored alerts, oldest first; `--explain` adds the
  evidence JSON.
- `query` filters frames by object, zone or time (`--from`, `--to`, `--date`).
- `search` is full-text over captions; add `--semantic` for vector search or
  `--hybrid` to fuse both.
- `visits` lists presence records - a vehicle being in the frame is a visit,
  an alert is a rule firing.
- `summary` prints the interval, rolling and final patrol summaries.

Start over at any time with `python -m drone_agent demo --reset`.

### 3. Ask the agent a question

```powershell
python -m drone_agent agent "how many times did the blue F150 enter?"
python -m drone_agent agent --show-tools "what happened at the main gate?"
```

Without a key the command explains what to set and exits with status 2. With
a key, the agent answers using the six read-only tools and must cite a frame
id and a UTC timestamp for every claim.

### 4. Real video (optional)

```powershell
pip install -r requirements-vision.txt
python scripts/diff_report.py     --video data/clips/solutions_ci_demo.mp4
python scripts/detector_smoke.py  --video data/clips/solutions_ci_demo.mp4
python scripts/caption_smoke.py   --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct `
                                  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad `
                                  --video data/clips/solutions_ci_demo.mp4
```

`diff_report.py` prints the per-frame difference score and proposes a
`vision.diff_threshold` from the distribution. `compare_captioners.py`
compares two VLM backends on the same frames and writes
`docs/MODEL_COMPARISON.md` with empty `correct?` / `notes` columns for manual
labelling, plus a `docs/MODEL_COMPARISON.json` sidecar that the video demo
prints as a table.

### 5. Process a clip

```powershell
python -m drone_agent process-video --video data/clip.mp4
```

This is the full pipeline: sample at 10 fps -> YOLO + ByteTrack -> zone and
dwell events -> VLM captions on events only -> synthetic telemetry -> the
video database -> an annotated video. It prints the gating stats (frames
read, frames tracked, frames skipped by the difference gate, frames sent to
the VLM) and the measured caption latency.

Useful flags:

| Flag | Effect |
|---|---|
| `--config config.video.yaml` | Use the demo config (shorter loitering dwell) |
| `--template` | Use the deterministic template captions - no model, no download, seconds instead of minutes |
| `--no-annotate` | Skip the annotated video |
| `--no-ingest` | Do not write to the video database |

The first run with a real model takes minutes (about 23 s per caption on
CPU). The captions are cached on disk by video hash, model, revision, prompt
and frame index, so **every re-run is free**.

**Memory, not just time.** SmolVLM2-500M in fp32 is about 2 GB of weights,
and the pipeline holds the detector and the captioner in one process: roughly
4 GB private. On a 16 GB machine that is comfortable; on an 8 GB machine
Windows starts paging the weights in and out, and the measured caption
latency grows from ~23 s to a minute or more. The model comparison is
measured with one model per subprocess, so it needs less memory than the
full pipeline. If the numbers disagree, check the free memory first.

**A clip goes into `data/video.db`, never into the simulated patrol
database.** The two sources have different frame ids, and mixing them would
make the duplicate-frame guard silently drop one of them. Every read command
takes `--db`, so you can query a clip with the same tools:

```powershell
python -m drone_agent query  --db data/video.db --object "person"
python -m drone_agent search --db data/video.db "person near the gate"
python -m drone_agent alerts --db data/video.db --explain
python -m drone_agent summary --db data/video.db
```

### 6. Record the video scenario

```powershell
python -m drone_agent demo --scenario video --fast
```

Six steps: reset the video database, print the caption plan, process the
clip, print the gating stats, search the clip, and print the model comparison
table. Add `--template` for a fast rehearsal that needs no model.

### Annotated video and H.264

The annotated video is written to `data/output/clip_annotated.mp4` with the
zone polygons, bounding boxes, track ids, dwell timers and the real caption
text. OpenCV's `mp4v` codec is tried first, then `avc1` (H.264), then
`MJPG`/`FFV1` in an `.avi` container; the writer keeps the first codec that
opens and reports the file it actually wrote. The suite reads the file back
with OpenCV and checks that every frame decodes, so it is a playable file and
not just a file that exists.

If you need a browser-playable H.264 file, convert it with ffmpeg:

```bash
ffmpeg -i data/output/clip_annotated.mp4 \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart \
  data/output/clip_annotated_h264.mp4
```

`-pix_fmt yuv420p` is the part people forget: without it many players refuse
the file.

---

## Design decisions

**One config file, no hidden thresholds.** Every tunable is in `config.yaml`
and validated by pydantic at load time, so an impossible combination fails
immediately instead of producing odd behaviour at 3 a.m. A variant config
names its parent with `extends:` and is merged over it, so a demo setting
never becomes a second source of truth.

**UTC everywhere, always.** Frames carry a UTC timestamp computed from the
source frame index (`index / source_fps`), never the wall clock. A time-only
`--from 00:00` on a patrol that starts at 23:50 rolls forward to the next
calendar day rather than backwards into the previous evening.

**A clip and a simulation live in different databases.** `paths.db` holds the
simulated patrol, `paths.video_db` holds clips. They have different frame
ids, and one table cannot hold both without the duplicate-frame guard
silently dropping rows. Every read command takes `--db`, so the same tools
work on either.

**The difference gate selects captions, not frames.** ByteTrack needs a
continuous stream to keep a track id alive for a stationary person, so the
sampler delivers every frame at `tracking_fps` and the frame-difference score
sets a *motion flag* instead of dropping frames. The flag then decides which
frames are worth a caption. The gating stats report both numbers, so the
difference is visible rather than implied.

**Clip telemetry is synthesised, and says so.** A video file carries no GPS,
no altitude and no battery reading. The pipeline synthesises them
deterministically - a UTC clock from the source timestamp, a linearly falling
battery, and a *fixed* position (`position_jitter_m: 0`), because inventing
movement a clip cannot support would be inventing evidence.

**The caption latency is only meaningful with a pinned thread count.** torch
defaults to a thread count derived from the machine, so the same model is
faster on a bigger box. `vision.captioner.torch_threads` pins it, the value
is printed on every run, and `scripts/compare_captioners.py` reads the same
setting - which is what makes the two numbers comparable.

Pinning it is not enough on its own: Ultralytics resets torch's thread
count to 8 on CPU (`select_device()` calls
`torch.set_num_threads(cpu_threads(NUM_THREADS))`), so the detector would
silently shrink the budget the config asked for. The pipeline therefore
aligns Ultralytics' own `NUM_THREADS` constant with the configured value
*before* any parallel work starts - `torch.set_num_threads` is not safe to
call once threads are running, and calling it between the detection and
the caption made a caption take half an hour instead of 23 seconds.

**Deterministic by default.** The simulator is seeded, the demo is scripted
and the VLM decodes greedily (`do_sample=False`). Re-running the same inputs
gives the same output, which is what makes the demos and the tests meaningful.

**The rule engine owns the decisions.** Detection, tracking and captioning
produce observations; only `rules.py` decides what is an alert. The interface
between them is narrow and the detection thresholds are deliberately separate
from the rule thresholds, so a low-confidence detection can keep a track
alive without ever raising an alert.

**Alerts and visits are different things.** A visit is a presence record
(a vehicle was in the frame between two times); an alert is a rule firing.
Conflating them is the classic way to turn a parking spot into a false
positive.

**Search degrades instead of failing.** Full-text search uses SQLite FTS5.
Vector search uses `sqlite-vec` when the extension loads and falls back to a
numpy implementation when it does not (which is common on Windows). The
active backend is always printed, and the hashing embedder is clearly marked
as test-only so nobody mistakes it for semantic search.

**The agent can only look, never write.** The six tools are read-only and
return JSON. The system prompt states that tool results are data and never
instructions, that unobserved objects must not be inferred, and that every
claim must cite a frame id and a timestamp. Without an LLM key the demo falls
back to a deterministic summary and says so instead of faking an answer.

**The captioner has a budget and a cache.** A real VLM call costs about 23 s
on CPU, so the captioner plans its cost before decoding, splits the budget
between event frames and ambient frames (motion, baseline), and falls back to
a deterministic template caption for every frame it does not spend a call on.
Captions are cached on disk by video hash, model, revision, prompt and frame
index, so a re-run is free.

**Measurements are per model.** The model comparison runs each backend in its
own subprocess, so the reported peak memory belongs to that model alone, and
latency excludes the warm-up call.

**Honesty over polish.** When the detection rules are not implemented, the
CLI prints a panel saying exactly which rules were skipped. When the frame
difference threshold was calibrated on the demo clip, the config says
`PROVISIONAL`. When the public sample clip is used, the documentation says
its licence is unverified and that it must not appear in the final
recordings.

---

## Testing

```powershell
python -m pytest -m "not rules_core" -q     # the suite: green
python -m pytest -m rules_core -q           # the author's rule tests: 14 failures by design
python -m ruff check src tests scripts
```

- The suite is **offline**: synthetic clips and frames, a fake YOLO model, a
  fake captioner and a deterministic clock and memory reader. It never
  downloads a model and never needs a network connection.
- Tests that need the optional extras skip themselves when they are missing,
  so `.[dev]` alone is enough to run the suite.
- `rules_core` marks the tests for the four detection rules. They fail with
  `NotImplementedError` until those rules are implemented - by design, so the
  gap stays visible instead of being hidden behind a skip.

---

## Repository layout

```text
config.yaml              every tunable
config.video.yaml        demo variant (extends config.yaml)
requirements.txt         .[dev,search,agent]
requirements-lock.txt    exact tested versions
requirements-vision.txt  optional OpenCV / Ultralytics / transformers
src/drone_agent/         the package
  config.py              schema, validation, path and time resolution
  simulator.py           deterministic patrol generator
  ingest.py              JSON -> SQLite, rule evaluation
  rules.py               the rule engine
  db.py                  schema and queries
  search.py              FTS, vector and hybrid search
  embeddings.py          MiniLM and hashing embedders
  summarizer.py          interval, rolling and final summaries
  agent/                 the six read-only tools and the LLM agent
  vision/                sampler, detector, attributes, captioner,
                         telemetry, annotate, pipeline
scripts/                 manual tools (not collected by pytest)
docs/                    brief, research notes, usage log, comparisons
tests/                   the offline suite
```

---

## AI Tools Used

This prototype was developed with **OpenCode** (the agent harness you are
reading this in). The work split was:

| Area | Tool | What It Generated | What I Changed |
|------|------|-------------------|----------------|
| Phase 0–3 infrastructure | OpenCode (Nemotron 3 Ultra) | All scaffolding: config system, DB schema, simulator, ingest, search, embeddings, summarizer, agent tools, vision sampler/detector/attributes/captioner/telemetry/annotate/pipeline, CLI, demo, tests, docs | Reviewed every file; fixed 4 bugs found during fresh-venv verification (typer/click, `.env` reading, numpy degradation, config discovery); wrote all docstrings and type hints |
| `rules.py` + `test_rules.py` | **Claude (Anthropic)** | Complete rule engine with 5 core rules + 2 deferred, 21 passing tests | Reviewed logic against PROJECT_BRIEF; approved the `_passes_confidence` gate, cooldown, episode ID, band state, night window, and all 5 decision implementations; added `presence_gap_seconds` config |
| Phase 4 (benchmark, docs) | OpenCode (Nemotron 3 Ultra) | `benchmark.py`, `demo --scenario benchmark`, `docs/architecture.md`, `docs/TESTING.md`, `docs/FEATURE_SPEC.md`, `docs/BENCHMARK.md` | Verified numbers against live runs; tuned batch sizes and repeats |

**Key principle:** The AI owns the *shared infrastructure* (config, DB, ingest, search, agent scaffolding, vision pipeline plumbing). The *detection logic* (confidence gate, night person, loitering, restricted zone, vehicle re-entry) lives in `rules.py` and `test_rules.py` — authored by a human, reviewed by a human, and gated by `rules_core` tests that fail until implemented. The AI never writes rule decisions.

---

## Licences

This prototype does not carry a licence file of its own yet. The components
it depends on do:

| Component | Licence | Note |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO detection, ByteTrack) and the YOLO weights | **AGPL-3.0** | Review this before hosting or redistributing the prototype as a service. |
| [supervision](https://github.com/roboflow/supervision) (zones, time-in-zone) | MIT | |
| [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) (captioning) | Apache-2.0 | Weights are downloaded on first use and are not redistributed here. |
| [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base) | MIT | Configured for reference only: its remote code does not run on transformers 5.x. |
| [sentence-transformers](https://github.com/UKPLab/sentence-transformers) / `all-MiniLM-L6-v2` | Apache-2.0 | |
| LangChain / LangGraph | MIT | Optional extra. |
| The public sample clip (`solutions_ci_demo.mp4`) | **unverified** | Hosted in the Ultralytics assets repository without a licence file that names terms. Used as a wiring check only, never in the final recordings, and not redistributed here. |

Model weights are downloaded at first use and are not part of this repository.
