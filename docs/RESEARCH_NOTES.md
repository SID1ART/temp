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
| sqlite-vec | `vec0` DDL syntax for a 384-dim table, `MATCH ... AND k = ?` KNN form, `enable_load_extension` on Windows | 2 | Verified against `asg017/sqlite-vec` docs (`site/using/python.md`, `site/features/knn.md`) and by a real smoke test on this machine: `sqlite_vec==0.1.9`, SQLite 3.45.3, `vec_version()` → `v0.1.9`, `float[384] distance_metric=cosine` + `MATCH ? AND k = ?` returned the expected row. Covered by `tests/test_migration.py` and `tests/test_vector_search.py` |
| sentence-transformers | model id, `encode` arguments, output shape for `all-MiniLM-L6-v2` | 2 | Verified against the `SentenceTransformer.encode` docstring/source (`huggingface/sentence-transformers`, `model.py`): `batch_size`, `convert_to_numpy`, `normalize_embeddings`. `get_sentence_embedding_dimension()` is deliberately **not** used — the dimension is checked by encoding one probe text and comparing `len(...)` with `embeddings.dim`. Exercised by `tests/test_embeddings.py` |
| LangChain 1.x | `create_agent` signature, tool binding, message/tool-call shapes | 2 | Verified against the LangChain OSS docs (`/oss/python/langchain/agents`, `/oss/python/langchain/models`): `from langchain.agents import create_agent`, `create_agent(model, tools=..., system_prompt=...)`, `invoke({"messages": [...]})`, final text at `result["messages"][-1].text`; tools via `from langchain.tools import tool`. `init_chat_model(..., model_provider="openai", base_url=..., api_key=...)` is the documented OpenAI-compatible path used for OpenRouter. Exercised with a mocked model in `tests/test_agent.py` |
| ultralytics | YOLO model loading and tracking configuration for ByteTrack | 3 | **Pending** |
| supervision | `PolygonZone`, `PolygonZoneAnnotator`, time-in-zone helpers | 3 | **Pending** |
| transformers | SmolVLM2 video-instruct chat template and processor arguments | 3 | **Pending** |

## Notes

- The sqlite-vec entry was the highest-risk one: the extension may not load on
  Windows, which is why `vector.backend: auto` exists and why the numpy
  fallback is a first-class code path rather than an error handler. It did load
  on this machine (0.1.9), and the fallback remains for portability.
- The LangChain entry is isolated to `agent/agent.py`, so a version change is a
  one-file fix.
- LangChain, LangGraph and sentence-transformers are imported lazily: the core
  pipeline, rules, search and tests run without `.[agent]` or `.[search]`.

## Tested versions (recorded after install)

| Package | Version |
|---|---|
| sqlite-vec | 0.1.9 |
| sentence-transformers | 5.7.0 |
| torch | 2.15.0 |
| transformers | 5.24.1 |
| numpy | 2.5.5 |
| langchain | 1.5.2 |
| langchain-core | 1.8.5 |
| langchain-openai | 1.8.5 |
| langgraph | 1.2.24 |
| openai (transitive, used by langchain-openai) | 3.61.0 |
