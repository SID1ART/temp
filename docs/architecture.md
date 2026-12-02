# Architecture

> This document describes the data flow and module boundaries of the
> Drone Security Analyst Agent. The diagram is written in Mermaid and
> renders in GitHub, GitLab and most Markdown viewers.

```mermaid
flowchart TB
    %% ==================== SIMULATION PATH ====================
    subgraph SIM["Simulation Path (offline, seeded)"]
        direction TB
        SIM_CFG["config.yaml\n(simulator, rules, paths)"]
        SIMULATOR["simulator.py\ngenerate_patrol()"]
        PATROL_JSON["patrol.json\n294 frames\ntelemetry + detections"]
        READ_FRAMES["ingest.py\nread_frames()"]
    end

    SIM_CFG --> SIMULATOR
    SIMULATOR --> PATROL_JSON
    PATROL_JSON --> READ_FRAMES

    %% ==================== VIDEO PATH ====================
    subgraph VID["Video Path (real clip)"]
        direction TB
        VID_CFG["config.yaml\n(vision, paths.video_db)"]
        CLIP["data/clip.mp4"]
        PIPELINE["vision/pipeline.py\nrun_video_pipeline()"]
        SAMPLER["vision/sampler.py\nFrameSampler"]
        DETECTOR["vision/detector.py\nDetector (YOLO + ByteTrack)"]
        CAPTIONER["vision/captioner.py\nCaptioner (SmolVLM2)"]
        TELEMETRY["vision/telemetry.py\nSyntheticTelemetry"]
        ANNOTATE["vision/annotate.py\nAnnotatedWriter"]
        VID_DB["data/video.db"]
    end

    VID_CFG --> PIPELINE
    CLIP --> PIPELINE
    PIPELINE --> SAMPLER
    PIPELINE --> DETECTOR
    PIPELINE --> CAPTIONER
    PIPELINE --> TELEMETRY
    PIPELINE --> ANNOTATE
    PIPELINE --> VID_DB

    %% ==================== SHARED INGEST ====================
    subgraph ING["Shared Ingest & Rules"]
        direction TB
        INGEST["ingest.py\ningest_frames()"]
        RULES["rules.py\nRuleEngine"]
        DB_MAIN["data/drone.db\n(simulation frames)"]
        DB_VID["data/video.db\n(clip frames)"]
        ALERTS_TBL["alerts table"]
        VISITS_TBL["visits table"]
    end

    READ_FRAMES --> INGEST
    VID_DB --> INGEST
    INGEST --> RULES
    INGEST --> DB_MAIN
    INGEST --> DB_VID
    RULES --> ALERTS_TBL
    RULES --> VISITS_TBL

    %% ==================== SEARCH & AGENT ====================
    subgraph SEARCH["Search Layer"]
        direction TB
        FTS["search.py\nFTS (fts5)"]
        VEC["search.py\nvector / hybrid"]
        EMBED["embeddings.py\nMiniLM / Hashing"]
        SQLITE_VEC["sqlite-vec\n(optional)"]
        NUMPY_VEC["numpy fallback"]
    end

    DB_MAIN --> FTS
    DB_MAIN --> VEC
    DB_VID --> FTS
    DB_VID --> VEC
    EMBED --> VEC
    SQLITE_VEC -.-> VEC
    NUMPY_VEC -.-> VEC

    %% ==================== AGENT ====================
    subgraph AGENT["Analyst Agent"]
        direction TB
        TOOLS["agent/tools.py\n6 read-only tools"]
        LLM["LLM (OpenRouter / OpenAI)"]
        SYS_PROMPT["system prompt:\ntool results = data\ncite frame_id + UTC"]
    end

    FTS --> TOOLS
    VEC --> TOOLS
    DB_MAIN --> TOOLS
    DB_VID --> TOOLS
    TOOLS --> LLM
    SYS_PROMPT --> LLM

    %% ==================== CLI & DEMO ====================
    subgraph CLI["CLI & Demo"]
        direction TB
        CLI_APP["cli.py\ntyper app"]
        DEMO["demo.py\n4 scenarios"]
        SUMMARY["summarizer.py\ninterval/rolling/final"]
    end

    DB_MAIN --> CLI_APP
    DB_VID --> CLI_APP
    SEARCH --> CLI_APP
    AGENT --> CLI_APP
    SUMMARY --> CLI_APP
    CLI_APP --> DEMO

    %% ==================== STYLING ====================
    classDef sim fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef vid fill:#e3f2fd,stroke:#1565c0,stroke-width:2px;
    classDef ing fill:#fff3e0,stroke:#ef6c00,stroke-width:2px;
    classDef srch fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef agnt fill:#fce4ec,stroke:#c2185b,stroke-width:2px;
    classDef cli fill:#f5f5f5,stroke:#616161,stroke-width:2px;

    class SIM,SIMULATOR,PATROL_JSON,READ_FRAMES sim;
    class VID,CLIP,PIPELINE,SAMPLER,DETECTOR,CAPTIONER,TELEMETRY,ANNOTATE,VID_DB vid;
    class ING,INGEST,RULES,DB_MAIN,DB_VID,ALERTS_TBL,VISITS_TBL ing;
    class SEARCH,FTS,VEC,EMBED,SQLITE_VEC,NUMPY_VEC srch;
    class AGENT,TOOLS,LLM,SYS_PROMPT agnt;
    class CLI,CLI_APP,DEMO,SUMMARY cli;
```

## Module Responsibilities

| Module | Purpose | Key Types |
|--------|---------|-----------|
| `simulator.py` | Deterministic patrol generator | `FrameRecord`, `Detection` |
| `vision/sampler.py` | Frame sampling, motion/baseline flags | `FrameSampler`, `SampledFrame` |
| `vision/detector.py` | YOLO + ByteTrack + zones | `Detector`, `TrackedObject` |
| `vision/captioner.py` | VLM captions + template fallback | `Captioner`, `CaptionCache` |
| `vision/telemetry.py` | Synthetic clip telemetry | `SyntheticTelemetry` |
| `vision/annotate.py` | Annotated video output | `AnnotatedWriter` |
| `vision/pipeline.py` | Video pipeline orchestrator | `run_video_pipeline` |
| `ingest.py` | Frame insert + rule eval | `ingest_frames`, `IngestReport` |
| `rules.py` | Rule engine (5 core + 2 deferred) | `RuleEngine`, `Alert` |
| `db.py` | SQLite schema + queries | `connect`, `init_db` |
| `search.py` | FTS / vector / hybrid | `fts`, `vector`, `hybrid` |
| `embeddings.py` | MiniLM / Hashing embedders | `build_embedder` |
| `summarizer.py` | Interval/rolling/final summaries | `build_summaries` |
| `agent/tools.py` | 6 read-only tools | `build_tools` |
| `agent/agent.py` | LangGraph agent | `create_analyst_agent` |

## Database Separation

- **`data/drone.db`** — simulation frames only. Frame IDs 0…293.
- **`data/video.db`** — clip frames only. Frame IDs 0…N.
- Both use the same schema (`frames`, `telemetry`, `objects`, `alerts`, `visits`, `frame_vectors`, `summaries`).
- Every read command accepts `--db` to select which database to query.

## Configuration Hierarchy

```
config.yaml                 # base (all tunables)
config.video.yaml           # demo variant (extends config.yaml, lowers loitering dwell)
.env                        # LLM_MODEL, LLM_API_KEY (never in repo)
```

A child config names its parent with `extends:`; the parent is loaded first and the child is deep-merged over it. Cycles are detected and rejected.

## Key Design Decisions

1. **No hardcoded thresholds** — every tunable lives in `config.yaml`, validated by pydantic.
2. **UTC everywhere** — timestamps are `datetime` with `tzinfo=UTC`; wall clock is never used for patrol time.
3. **Two databases, not one** — simulation and video frames have different ID spaces; mixing them would silently drop frames via the duplicate guard.
4. **Caption budget is split** — event triggers get half, ambient (motion/baseline) get half; template captions fill the rest.
5. **Deterministic by default** — simulator seeded, VLM greedy decode, hash embedder for tests.
6. **Honesty over polish** — unimplemented rules raise `NotImplementedError`; CLI shows a warning panel; hash embedder labeled "test-only".
7. **Thread budget pinned once** — `torch.set_num_threads` called before any parallel work; Ultralytics' `NUM_THREADS` patched so the detector doesn't steal the budget.