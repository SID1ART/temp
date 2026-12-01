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
| sqlite3 / FTS5 | external-content table (`content=`, `content_rowid=`) plus `AFTER INSERT/UPDATE/DELETE` sync triggers | 1 | Verified against the SQLite test suite (`ext/fts5/test/fts5content.test`) and by `tests/test_db.py::test_fts_tracks_insert_update_and_delete` |
| sqlite3 / JSON1 | `json_extract` over stored attribute JSON | 1 | Verified by `tests/test_search.py::test_attribute_filter_is_exact_and_normalised` on the bundled SQLite build |
| typer | `Annotated[...]` option declarations, sub-command registration, `CliRunner` | 1 | Verified against the Typer docs (`reference/parameters.md`, `tutorial/testing.md`) and `tests/test_cli_smoke.py` |
| rich | `Table`, `Panel`, `Console.rule(characters=...)`, `emoji=False` | 1 | Verified against the Rich `Table` API reference and exercised by the demo |
| sqlite-vec | `vec0` DDL syntax for a 384-dim table, `MATCH ... AND k = ?` KNN form, `enable_load_extension` on Windows | 2 | **Pending** — vector storage is not in schema version 1 |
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
