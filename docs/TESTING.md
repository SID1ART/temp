# Testing Guide

## Test Structure

```
tests/
├── conftest.py              # shared fixtures (config, db, cli)
├── test_config.py           # config loading, validation, extends
├── test_rules.py            # rule engine (core + deferred)
├── test_cli_smoke.py        # every CLI command runs
├── test_patrol_e2e.py       # full simulate→ingest→alerts→summary
├── test_vision_sampler.py   # frame sampler (real clip, fake frames)
├── test_vision_attributes.py# colour, make/type parsing
├── test_vision_detector.py  # YOLO + ByteTrack + zones (fake model)
├── test_vision_captioner.py # captioner logic (fake backend)
├── test_vision_telemetry.py # synthetic clip telemetry
├── test_vision_pipeline.py  # video pipeline (fake detector/captioner)
├── test_vision_annotate.py  # annotated video + playback check
├── test_compare_selection.py# comparison frame selector
├── test_embeddings.py       # MiniLM + Hashing embedders
├── test_vector_search.py    # FTS / vector / hybrid
├── test_summarizer.py       # interval/rolling/final summaries
├── test_tools.py            # agent tools (skips if no search extra)
├── test_agent.py            # LangGraph agent (skips if no agent extra)
├── test_benchmark.py        # benchmark smoke test
```

## Running Tests

### Quick smoke (core only, no vision extras)

```powershell
.venv\Scripts\python.exe -m pytest -m "not rules_core" -q
# 324 passed, 2 skipped
```

### With vision extras (full suite)

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
.venv\Scripts\python.exe -m pytest -m "not rules_core" -q
# 324 passed, 2 skipped
```

### Author's rule tests (fail until implemented)

```powershell
.venv\Scripts\python.exe -m pytest -m rules_core -q
# 14 passed (now that rules.py is implemented)
```

### Lint

```powershell
.venv\Scripts\python.exe -m ruff check src tests scripts
```

### Fresh-venv verification (as a reviewer would)

```powershell
# Core only (editable install)
python -m venv venv-core
venv-core\Scripts\python.exe -m pip install -e ".[dev]"
venv-core\Scripts\python.exe -m pytest -m "not rules_core" -q
# 155 passed, 13 skipped

# Full stack (wheel install, like a reviewer)
python -m venv venv-full
venv-full\Scripts\python.exe -m pip install -r requirements.txt
venv-full\Scripts\python.exe -m pytest -m "not rules_core" -q
# 175 passed, 7 skipped
```

## Test Categories

| Marker | Purpose | Runs In Core Suite |
|--------|---------|-------------------|
| (none) | Shared infrastructure, must pass | ✅ |
| `rules_core` | Author-owned detection rules | ❌ (opt-in) |
| `vision` | Vision modules (sampler, detector, etc.) | ✅ |

- Core tests use **only** the hashing embedder (`embeddings.backend: hashing`) — no model download, no network.
- Vision tests write tiny real clips with OpenCV and use fake models — no weights downloaded.
- `rules_core` tests are **deliberately failing** until the author implements the corresponding stub in `rules.py`. They serve as a to-do list.

## Key Fixtures (conftest.py)

| Fixture | Scope | Description |
|---------|-------|-------------|
| `config_path` | session | Path to `config.yaml` in repo root |
| `cfg` | session | Loaded `AppConfig` |
| `conn` | function | Fresh SQLite DB with Phase 1 schema |
| `cli_config` | function | `config.yaml` copied to `tmp_path`, paths redirected, hashing embedder forced |
| `video_cfg` | function | `cfg` with `vision.tracking_fps=10`, `baseline_every_s=1`, output to `tmp_path` |

## Writing New Tests

### Offline vision test pattern

```python
cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.vision.detector import Detector, FrameDetections

class FakeDetector:
    def __init__(self): self.stats = DetectorStats()
    def process(self, frame) -> FrameDetections:
        # return synthetic detections
    def close(self): pass

def test_something(video_cfg, tmp_path):
    clip = _write_moving_clip(tmp_path)
    result = run_video_pipeline(video_cfg, clip, detector=FakeDetector(), ...)
    assert ...
```

### Rules test pattern

```python
@pytest.mark.rules_core
def test_my_rule(cfg, make_frame, make_detection):
    engine = RuleEngine(cfg.rules)
    frame = make_frame(ts=_at(60), detections=[...])
    alerts = engine.process(frame)
    assert alerts[0].rule_id == "my_rule"
```

## Demo Scenarios as Integration Tests

The `demo` command scenarios double as end-to-end integration tests:

| Scenario | What It Exercises |
|----------|-------------------|
| `pipeline` | simulate → ingest → alerts → explain → summary |
| `search-agent` | semantic/hybrid/object search, alerts, summary, agent |
| `video` | reset video DB → caption plan → process clip → gating stats → search → alerts/summary → model comparison |
| `benchmark` | generate 10k/50k/100k frames → insert/index/query latency |

Run with `--fast` to skip pauses:

```powershell
.venv\Scripts\python.exe -m drone_agent demo --scenario pipeline --fast
.venv\Scripts\python.exe -m drone_agent demo --scenario search-agent --fast
.venv\Scripts\python.exe -m drone_agent demo --scenario video --fast
.venv\Scripts\python.exe -m drone_agent demo --scenario benchmark --fast
```

## What "Pass" Means

- **Core suite (`not rules_core`)**: 100% green. Any failure is a regression.
- **Rules suite (`rules_core`)**: 14 passed now that `rules.py` is implemented.
- **Ruff**: Zero errors, zero warnings.
- **Fresh venv**: Both core-only and full-stack installs pass the same test counts.