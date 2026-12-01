# Research notes — API verification log

Ground rule from the brief: verify current library APIs against official
documentation before using them, and do not rely on memory for APIs that
change. Each entry records what was checked, where, and when.

Nothing below is marked verified until it has actually been read in the docs.
Phase 0 deliberately touches no third-party API beyond pydantic and PyYAML,
which are covered by the project's own tests.

| Library | What must be confirmed | Phase | Status |
|---|---|---|---|
| pydantic v2 | `BaseModel`, `ConfigDict`, `field_validator`, `model_validator`, `AfterValidator` semantics used in `models.py` and `config.py` | 0 | Verified by executable tests (`tests/test_models.py`, `tests/test_config.py`) |
| PyYAML | `safe_load` behaviour and error type | 0 | Verified by executable tests |
| sqlite-vec | `vec0` DDL syntax for a 384-dim table, `MATCH ... AND k = ?` KNN form, `enable_load_extension` on Windows | 1 | **Pending** — check before writing `db.py` |
| sqlite3 / FTS5 | external-content table + sync trigger syntax, `json_extract` availability in the bundled SQLite build | 1 | **Pending** |
| typer | current sub-command registration and option declarations | 1 | **Pending** |
| rich | table/panel/progress idioms used by the demo runner | 1 | **Pending** |
| sentence-transformers | model id, `encode` arguments, output shape for `all-MiniLM-L6-v2` | 2 | **Pending** |
| LangChain 1.x | `create_agent` signature, tool binding, message/tool-call shapes | 2 | **Pending** |
| ultralytics | YOLO model loading and tracking configuration for ByteTrack | 3 | **Pending** |
| supervision | `PolygonZone`, `PolygonZoneAnnotator`, time-in-zone helpers | 3 | **Pending** |
| transformers | SmolVLM2 video-instruct chat template and processor arguments | 3 | **Pending** |

## Notes

- The sqlite-vec entry is the highest-risk one: the extension may not load on
  Windows, which is why `vector.backend: auto` exists and why the numpy
  fallback is a first-class code path rather than an error handler.
- The LangChain entry is isolated to `agent/agent.py`, so a version change is a
  one-file fix.
