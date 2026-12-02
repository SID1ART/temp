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

On Linux and macOS the PyPI torch wheel bundles CUDA. If you want the small
CPU build instead:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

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
(62 frames of street footage at 640x360, 30 fps). It is a wiring check, not
drone footage:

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
labelling.

---

## Design decisions

**One config file, no hidden thresholds.** Every tunable is in `config.yaml`
and validated by pydantic at load time, so an impossible combination fails
immediately instead of producing odd behaviour at 3 a.m.

**UTC everywhere, always.** Frames carry a UTC timestamp computed from the
source frame index (`index / source_fps`), never the wall clock. A time-only
`--from 00:00` on a patrol that starts at 23:50 rolls forward to the next
calendar day rather than backwards into the previous evening.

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
`PROVISIONAL`.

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
  vision/                sampler, detector, attributes, captioner
scripts/                 manual tools (not collected by pytest)
docs/                    brief, research notes, usage log, comparisons
tests/                   the offline suite
```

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

Model weights are downloaded at first use and are not part of this repository.
