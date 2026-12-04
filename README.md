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

Only the code behind `latex/final.tex` is kept.

| file | report section | what it does |
|---|---|---|
| `collect_traces.py` | Setting | runs Qwen2.5-1.5B over SWE-smith agent trajectories; records every eviction (SnapKV at turn end, H2O during decode) |
| `pool_model.py` | Waste (Table 1, Fig. 2) | CPU page-pool model; reclaimable pages per page size / allocator |
| `microbench.py` | Cost (Fig. 3) | copy cost and its fit, slot move, layout effect, decode step time + roofline |
| `tune.py` | Protocol | tunes Periodic T and Threshold θ on the dev split |
| `run_e4.py` | Comparison | baselines over pool size (multi-turn, single-turn) |
| `run_e5.py` | Comparison | baselines in the load sweep |
| `run_v2.py` | Comparison, Ablation | our policy (`Ours-v2`) on all settings, and each module removed |
| `test_online.py` | Methodology | checks that our policy reads no future |
| `analyze_v2.py` | Table 2 | summary tables (`tables/table_v2_4mod.md`) |
| `make_report_figs.py` | Figs. 2-5 | `figures/rep_*.pdf` |

Shared modules: `policies.py` (baselines, Oracle, ours), `replay.py` (closed-loop
replay on the GPU page pool), `page_pool.py` (page pool and correctness checks),
`trace_utils.py` (trace schema), `attention_impl.py` (fp32-score attention).

## Run order

```bash
./run_all.sh          # E0 E1 E2 TUNE E4 E4S E5 OURS TEST FIG
./run_all.sh FIG      # only rebuild tables and figures from results/
```

## Trace format

`traces/<scenario>/<session_id>/`

- `meta.json` — `turn_prefill[]`, `turn_decode[]`, budget, page size, layers, kv heads
- `evict.npz` — `events` int32 `[n, 6]`, columns
  `(write_idx, turn, phase, layer, kv_head, position)` with `phase ∈ {0=prefill, 1=decode}`.
  `write_idx` is the global write counter at the moment of eviction, so a replay can
  reproduce the exact interleaving of writes and evictions.
