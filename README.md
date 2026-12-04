# Budgeted, Break-Even-Aware Physical KV-Cache Compaction

## Environment

uv venv at `.venv/` (torch 2.9.1+cu130, transformers 4.57.1, triton 3.5.1), model
`Qwen/Qwen2.5-1.5B-Instruct` from the local HF cache.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python "transformers==4.57.1" datasets accelerate matplotlib scipy pytest
```

## Pipeline

| file | experiment | what it does |
|---|---|---|
| `collect_traces.py` | E0 | runs Qwen2.5-1.5B over SWE-smith agent trajectories; records every eviction decision (SnapKV at turn end, H2O during decode) |
| `pool_model.py` | E1 | CPU page-pool model; replays a trace and reports reclaimable pages / fraction |
| `microbench.py` | E2 | batched copy cost, page-table update, copy/attention interference, layout effect, decode step time + roofline |
| `verify.py` | E3 | page-pool correctness: attention equivalence after compaction, page-table invariants, bit-exact moves |
| `policies.py` | E4 | Never / Every-step / Periodic / Threshold / Eager-per-turn / Oracle / Ours |
| `replay.py` | E4 | closed-loop admission + per-step replay on the GPU page pool |
| `analyze.py` | — | figures and tables |

Helper modules: `trace_utils.py` (trace schema, page accounting),
`attention_impl.py` (fp32-score attention that returns weights without NaN).

## Run order

```bash
.venv/bin/python collect_traces.py --scenario both --sessions 48 --max-seq 8192 --max-decode 192
.venv/bin/python pool_model.py     --scenario s-agent --page-sizes 16,32,64
.venv/bin/python microbench.py
.venv/bin/python verify.py
.venv/bin/python analyze.py
```

## Trace format

`traces/<scenario>/<session_id>/`

- `meta.json` — `turn_prefill[]`, `turn_decode[]`, budget, page size, layers, kv heads
- `evict.npz` — `events` int32 `[n, 6]`, columns
  `(write_idx, turn, phase, layer, kv_head, position)` with `phase ∈ {0=prefill, 1=decode}`.
  `write_idx` is the global write counter at the moment of eviction, so a replay can
  reproduce the exact interleaving of writes and evictions.

## Findings so far

See `RESULTS.md`.
