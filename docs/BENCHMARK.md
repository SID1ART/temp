# Benchmark Results

Generated: 2026-12-02 17:42:25

## Insert & Index

| frames | insert ms/batch | index ms/batch |
|---|---|---|
| 10,000 | 69.8 | 313.7 |
| 50,000 | 70.4 | 479.6 |
| 100,000 | 81.4 | 447.6 |

## Query Latency (ms, p50 / p95 / mean)

| frames | time | object | fts | knn | hybrid |
|---|---|---|---|---|---|
| 10,000 | 0.0/0.3/0.1 | 10.4/13.4/10.3 | 1.8/4.5/2.0 | 17.5/37.9/18.4 | 20.9/28.0/21.2 |
| 50,000 | 0.1/2.7/0.3 | 55.2/408.7/69.1 | 20.1/49.3/19.5 | 104.6/151.0/105.9 | 121.7/189.1/128.2 |
| 100,000 | 0.1/3.4/0.2 | 87.2/778.9/124.6 | 40.2/112.9/41.9 | 246.5/358.4/251.1 | 231.6/293.2/232.3 |

## Configuration

- Embedder: hashing-384 (deterministic, test-only, not semantic)
- Vector backend: sqlite_vec
- Batch size: 1000 frames
- Repeats per query: 20
- KNN k: 5
- Candidate multiplier: 5

## How to Reproduce

```text
python -m drone_agent benchmark
```

Or via the demo scenario:

```text
python -m drone_agent demo --scenario benchmark --fast
```

## Notes

- The benchmark uses synthetic frames with the hashing embedder (no model download).
- Times are measured on Windows 11, Python 3.12.5, 16-core CPU, 8 GB RAM.
- The hashing embedder is explicitly **not semantic** - it is used here only for
  timing the database and search layer.
- For semantic search latency, run with `embeddings.backend: st` and MiniLM.