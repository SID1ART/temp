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
| opencv-python | `VideoCapture` / `CAP_PROP_FPS` / `CAP_PROP_FRAME_COUNT` / `read`, `VideoWriter_fourcc`, `cvtColor` BGR↔GRAY↔HSV, `resize(INTER_AREA)` | 3a | Verified on this machine (`opencv-python==5.1.0.95`, Python 3.12.5): a synthetic 10-frame clip round-trips with the exact fps and frame count, solid frames decode with a zero difference, and BGR↔HSV round-trips match the palette in `vision/attributes.py`. Exercised by `tests/test_vision_sampler.py` and `tests/test_vision_attributes.py` |
| numpy | `int16` frame differencing (no `uint8` wrap), boolean masks, `np.median` over masked hues and over the value channel for achromatic crops | 3a | Verified by executable tests (`tests/test_vision_sampler.py`, `tests/test_vision_attributes.py`) |
| ultralytics | YOLO model loading and tracking configuration for ByteTrack | 3b | **Implemented and exercised in Phase 3b.** Verified against `docs.ultralytics.com/modes/track/`, `/reference/engine/model` and `/datasets/track`, and PyPI: installed release `8.4.224`, licence **AGPL-3.0** (package and weights). `YOLO("yolo26n.pt")`; `model.track(source=frame, persist=True, tracker="bytetrack.yaml", conf=..., iou=..., classes=..., imgsz=..., device=..., verbose=False)`; results at `results.boxes.id/.cls/.conf/.xyxy`. The default tracker is now TrackTrack, so ByteTrack is named explicitly. A real run downloaded `yolo26n.pt` (5,544,453 bytes) and produced 21 tracked frames over a 62-frame, 30 fps clip; Ultralytics auto-installed `lap==0.5.14` for the tracker |
| supervision | `PolygonZone`, `PolygonZoneAnnotator`, time-in-zone helpers | 3b | **Implemented and exercised in Phase 3b.** Verified by downloading the `supervision==0.32.3` wheel and reading `supervision/detection/tools/polygon_zone.py`, plus the repo's `docs/llms.txt`: `sv.PolygonZone(polygon, triggering_anchors=(Position.BOTTOM_CENTER,), require_all_anchors=True, minimum_crossing_threshold=1, max_absent_frames=None)`; `zone.trigger(detections, coord_transform=None, timestamp=None)`; `zone.time_in_zone(detections)`; `zone.in_count/out_count/current_count`. `time_in_zone` keys state by `tracker_id`, backdates dwell to the first observation of the run that confirmed entry, tolerates absences up to `max_absent_frames`, and resets on a confirmed exit. **`sv.ByteTrack` and `update_with_detections()` were removed in 0.31.0**, so track ids come from Ultralytics ByteTrack and supervision is used only for zones, dwell and annotation |
| transformers | SmolVLM2 video-instruct chat template and processor arguments | 3c | Verified against `huggingface.co/docs/transformers/main/en/model_doc/smolvlm` and the HF model API: `AutoProcessor.from_pretrained`, `AutoModelForImageTextToText.from_pretrained`, `processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")`, `model.generate(max_new_tokens=..., do_sample=False)`, `processor.batch_decode(ids, skip_special_tokens=True)`. `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` exists (Apache-2.0, 507,482,304 params); `microsoft/Florence-2-base` exists (MIT, 231,567,705 params) and needs `trust_remote_code=True`. **Phase 3c smoke result (2026-12-02, transformers 5.24.1):** SmolVLM2-500M and -256M both load and caption on CPU; Florence-2-base **fails** at load with `AttributeError: 'Florence2LanguageConfig' object has no attribute 'forced_bos_token_id'` because its remote code targets transformers 4.x. The comparison pair is therefore SmolVLM2-500M vs -256M. Pinned revisions: 500M `4cde9d208e19519c36917aa170fffc7e381aa0ad`, 256M `9cda5c165b28c68a52e9bb542d2b89f0f6963709`, Florence `5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac` (kept for reference) |

## Notes

- The sqlite-vec entry was the highest-risk one: the extension may not load on
  Windows, which is why `vector.backend: auto` exists and why the numpy
  fallback is a first-class code path rather than an error handler. It did load
  on this machine (0.1.9), and the fallback remains for portability.
- The LangChain entry is isolated to `agent/agent.py`, so a version change is a
  one-file fix.
- LangChain, LangGraph and sentence-transformers are imported lazily: the core
  pipeline, rules, search and tests run without `.[agent]` or `.[search]`.
- OpenCV is imported only inside `drone_agent.vision`, and the package's
  `__init__` imports submodules on demand, so a core-only install still imports
  `drone_agent` and runs every non-vision test.
- LangChain is imported lazily too: `agent/agent.py` resolves
  `langchain.chat_models` / `langchain.agents` at call time and
  `agent/tools.py` resolves `langchain.tools` inside `build_tools`. A
  core-only install can import the CLI and run the suite; only the commands
  that actually call an LLM fail, and they fail with an actionable message.
  Verified in a fresh venv with `pip install -e ".[dev]"`: 155 passed,
  13 skipped.
- `config.yaml` must be findable from an installed wheel, not just from a
  checkout. Deriving the path from `Path(__file__).parents[2]` works for an
  editable install and breaks for `pip install .`, where the package sits in
  `site-packages`. The lookup therefore searches the source tree and then the
  working directory, and `DRONE_AGENT_CONFIG` overrides both. A wheel install
  was the only way to catch this: the editable install hides it.
- `typer` 0.15 and older call click's `Parameter.make_metavar()` without the
  `ctx` argument that click 8.2 introduced, so `--help` crashed with
  `TypeError: Parameter.make_metavar() missing 1 required positional argument`.
  The fix is typer 0.16 or newer, not an older click: `huggingface-hub` 2.5
  requires `click>=8.4.2`, so downgrading click is not an option. The pin is
  now `typer>=0.16,<0.20` and the tested version is 0.19.0.
- `opencv-python==5.1.0.95` is what is installed. `requirements-vision.txt`
  now matches the tested versions: `opencv-python>=5.1,<6`,
  `transformers>=5.24,<6`, `Pillow>=10,<14`, `ultralytics>=8.4,<9`,
  `supervision>=0.32,<1`.
- The exact tested versions of every dependency are pinned in
  `requirements-lock.txt`, generated from `pip freeze` in the working
  environment (minus the editable project itself).
- The sampler tests write a real clip with whichever of `mp4v` / `MJPG` /
  `FFV1` the local OpenCV build can encode and skip if none works, so the suite
  stays offline and codec-independent.
- The sampler delivers every frame at `vision.tracking_fps`, ungated. The
  frame-difference score is a `motion` flag on the frame, not a filter, because
  ByteTrack needs a continuous stream to keep ids alive for a stationary
  person. Baseline frames are flagged on a clock and are also never dropped.
- Phase 3b uses one `supervision.PolygonZone` per configured zone and calls
  `trigger(..., timestamp=frame.timestamp_s)` on **every** tracked frame, even
  when the frame has no detections. The absence counter that backs
  `max_absent_frames` only advances on `trigger` calls, so skipping empty
  frames would let a lost track keep its zone stay forever.
- `zone_max_absent_frames` and ByteTrack's `track_buffer` are frame counts, not
  seconds. At the default `tracking_fps: 10`, 30 frames is about 3 s; changing
  the tracking rate changes the wall-clock tolerance of both buffers.
- The detector's `conf` is a recall floor for the tracker (0.30), not the alert
  gate. `rules.min_confidence` (0.60) remains the only threshold that decides
  whether an observation is trustworthy enough to alert on.
- A clip and a simulated patrol cannot share one database. `frames.frame_id`
  is the primary key and the simulator already uses 0...293, so video frames
  would be dropped by the duplicate-frame guard. The fix is a second database
  (`paths.video_db`), not a frame-id offset: an offset would leave the two
  sources sharing one table, one set of visits and one summary timeline, and
  the analyst could not tell a clip frame from a patrol frame.
- Every read command takes `--db`, because a clip is only useful if the same
  search, alert and summary tools can be pointed at it.
- The frame-level zone of a clip frame is resolved in this order: the zone of
  the first detected object, then the zone whose polygon contains the frame
  centre (the camera is on the drone, so the view centre is the best proxy
  for where the drone is), then `vision.telemetry.fallback_zone`. A clip has
  no GPS, so the last case is a deliberate "not in a named zone".
- Clip telemetry is synthesised and the position jitter defaults to `0`. A
  video file carries no GPS, no altitude and no battery reading; the clock
  and the battery are interpolated from the source timestamp, but inventing
  a position would be inventing evidence. The jitter is derived from the seed
  *and the timestamp*, so it does not depend on the order the frames arrive
  in.
- `vision.captioner.torch_threads` pins the torch intra-op thread count.
  Without it the caption latency depends on the machine: torch defaults to
  12 threads on this 16-core box, and the same model is slower on a smaller
  one. The pipeline and `scripts/compare_captioners.py` read the same
  setting, which is what makes their latency numbers comparable.
- **The detector silently steals the thread budget.**
  `ultralytics.utils.torch_utils.select_device()` calls
  `torch.set_num_threads(cpu_threads(NUM_THREADS))` - 8 threads on this
  16-core machine - whenever the device is CPU, and `NUM_THREADS` defaults
  to `min(8, cpu_count() - 1)`. Measured: the thread count was 12 after the
  config was applied and **8** after the first detection. The first
  in-pipeline measurement was therefore a misleading `mean 27.3s,
  p95 32.9s` against the comparison script's `mean 22.72s`, and the gap
  was the thread count, not the model.
- **The obvious fix is a trap.** Re-applying
  `torch.set_num_threads(12)` after every detection - so the caption runs
  with the configured budget - made a caption take **half an hour**
  instead of 23 seconds. The process sat at 12 % CPU with no network
  traffic: `torch.set_num_threads` is documented as unsafe once parallel
  work has started, and resizing the pool between the detection and the
  caption wrecked the OpenMP runtime.
- The fix that works is to configure the budget **once, before any
  parallel work**, and to stop the detector from changing it:
  `configure_ultralytics_threads()` patches `NUM_THREADS` in
  `ultralytics.utils` *and* in `ultralytics.utils.torch_utils` (which
  imported the constant by value), then sets torch's thread count once.
  The detector now asks for the same number the config wants, so nothing
  changes mid-run. `configure_torch_threads()` also skips the call when
  the value is already in force, so repeating it is free.
- Ultralytics also sets `OMP_NUM_THREADS=1` in the environment when it is
  imported. `scripts/compare_captioners.py` clears `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS` for the worker subprocess, because a worker that
  inherits them runs every caption about six times slower and the latency
  comparison stops being representative. The pipeline clears the same two
  variables, so both measurements run under the same conditions.
- The caption cache is keyed by the video hash, the model, the revision,
  the prompt and the frame index. Clearing `data/cache/` makes a re-run
  cost real model calls again, which is what the VIDEO_CHECKLIST asks for
  before a recording.
- **The machine's memory decides the caption latency.** SmolVLM2-500M in
  fp32 is ~2 GB of weights; the pipeline process reaches 4.0 GB private
  (caption model + detector + torch runtime) and the comparison worker
  4.3 GB. On this 8 GB box the working set is trimmed to 263 MB while
  3.7 GB of the pagefile is in use, so every caption pages the weights
  back in. Measured in the same window: the comparison worker reported
  `mean 63.65s, p95 98.20s` for the 500M model and `mean 21.36s,
  p95 23.47s` for the 256M one; an earlier run on the same box, with
  more free memory, reported `22.72s` and `18.71s`. The model, not the
  code, is the same in both cases. The README says so, and the two
  numbers are always reported together.
- Re-running a clip into a **video database that already holds it** inserts
  nothing: `frames.frame_id` is the primary key and the duplicate-frame
  guard skips the rows. That is the ordinary ingest behaviour and it was
  left alone on purpose. Delete `data/video.db` (or run
  `demo --scenario video`, which resets it first) before a run whose
  captions should replace the stored ones.
- The annotated video tries `mp4v`, then `avc1` (H.264), then `MJPG` / `FFV1`
  in an `.avi` container, and keeps the first codec that opens. The suite
  reads the written file back with OpenCV and checks that every frame
  decodes, because "the file exists" is not the same as "the file plays".
- A config may name another with `extends:`, and the named file is read first
  and the child merged over it. `config.video.yaml` is a demo variant that
  only lowers the loitering dwell. A full duplicate of `config.yaml` was
  rejected: two files with the same content drift apart, and the drift is
  invisible until a threshold differs.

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
| opencv-python | 5.1.0.95 |
| ultralytics | 8.4.224 |
| supervision | 0.32.3 |
| lap (tracker dependency, auto-installed) | 0.5.14 |
| typer | 0.19.0 |
| click (transitive, used by typer) | 8.5.1 |
| Pillow | 13.0.0 |
| psutil | 7.2.2 |
