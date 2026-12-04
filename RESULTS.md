# Results

Environment: RTX 5090 (32 GB, SM_120), PyTorch 2.9.1+cu130, transformers 4.57.1,
model **Qwen2.5-1.5B-Instruct** FP16 (28 layers, 2 KV heads, head_dim 128), loaded from
`/root/shang/hf-modles/Qwen2.5-1.5B-Instruct`.
Workload: SWE-smith agent trajectories, 48 sessions per scenario, budget 1024 tokens,
SnapKV at the end of each prefill (observation window 64, avg-pool kernel 5) and H2O
eviction during decode, recent window 128.

Everything below was regenerated on 2026-10-28/29 by `./run_all.sh` after the bug fixes in
§0. The previous version of this file reported numbers produced by those bugs; its E4/E6
conclusions do not hold (see §8).

---

## 0. What was fixed before this run

| # | bug | effect on the old results | fix |
|---|---|---|---|
| 1 | `collect_traces.py` appended to `turn_decode` only on prefill turns, so `turn_prefill` and `turn_decode` had different lengths in every S-agent trace | `zip` in the replay dropped **110,383 of 263,069** S-agent tokens (42%) and misaligned prefill/decode; E1's turn labels were wrong too | one entry per turn in both lists; replay asserts the plan covers every token |
| 2 | replay always passed `phase=PHASE_DECODE` to the policy | `Eager-per-turn` never fired and was identical to `Never` | the driver tells the policy which sessions just prefilled |
| 3 | `skip_near_finish` read each session's true remaining length | the "online" policy used the future | conservative estimate `max(prior − elapsed, elapsed)`, prior = mean dev-session length; oracle and ±25/50% noise tested in E6 |
| 4 | no GPU page pool: occupancy lived in numpy and `_time_copy` copied an unrelated contiguous buffer | the copy cost charged had nothing to do with the moves | `page_pool.py`: real fp16 pool on the GPU, free list, per-(request, layer, kv_head) page tables; compaction moves the live slots of victim pages into holes with one batched `index_select`/`index_copy_` and frees the victims; the measured copy is what is charged |
| 5 | E3 e2e permuted the cache and immediately undid it | the test could not fail | e2e decodes Qwen with the KV cache in the page pool, compacts every 4 steps, reads K/V through the page table in physical order, compares against a no-compaction run |
| 6 | break-even gate only halved the batch | it could never block a move | it now skips the call when cost > gain |
| 7 | byte cap counted pages but `compact_stream` repacked whole streams; hysteresis keyed on positions that change | neither component did what its name says | victims are individual pages, the cap counts live slots moved, hysteresis uses a per-physical-page "data last moved in" step |
| 8 | Oracle was a formula, not a policy | no upper reference | `Oracle` policy: knows the next step's exact page deficit, when each page would empty by itself, and when each session ends |
| 9 | `max_resident` / `reserve_frac` unused, so `tune_ours.py` tuned nothing; cost model hard-coded | — | all hyperparameters (Periodic T, Threshold θ, Ours' watermarks, byte cap, length prior) tuned on a 10-session dev split and frozen in `results/tune/tuned.json`; E4–E6 use the 38-session test split; cost read from `e2_fit.json` |
| 10 | SnapKV had no pooling | — | avg-pool kernel 5 (official default) over the window votes |

Remaining simplification: SnapKV/H2O scores accumulate across turns (a token's score keeps
the votes it received in earlier turns). Teacher forcing, no tool latency, per-head page
tables and the analytic part of step time are unchanged from the plan (§9 of the plan).

---

## 1. E1 — Reclaimable pages (C1)

Mean reclaimable fraction over the last 50% of turns, 48 sessions per scenario:

| scenario | page | allocator | reclaimable % | pages in use |
|---|---|---|---|---|
| **S-agent** | 16 | append-only | **27.4** | 9,928 |
| S-agent | 16 | append-only, decode evictions only | 7.9 | 15,520 |
| S-agent | 16 | slot-reuse | 17.5 | 8,693 |
| S-agent | 32 | append-only | 32.1 | 5,318 |
| S-agent | 32 | slot-reuse | 19.0 | 4,442 |
| S-agent | 64 | append-only | 36.1 | 2,855 |
| S-agent | 64 | slot-reuse | 20.1 | 2,271 |
| **S-single** | 16 | append-only | **45.3** | 6,676 |
| S-single | 16 | append-only, decode evictions only | 1.1 | 19,627 |
| S-single | 16 | slot-reuse | 44.3 | 6,566 |
| S-single | 32 | append-only | 55.1 | 4,137 |
| S-single | 64 | append-only | 62.9 | 2,570 |

Eviction events: 12.17M from prefill compression in both scenarios; 1.77M (S-agent) and
0.26M (S-single) from decode.

### Findings

1. **Go/no-go is passed.** S-agent, page 16, append-only: 27.4%, above the pre-registered 10%.
2. **S-single is not the "no waste" control the old version claimed.** The old 1.2% came
   from bug #1: the single prefill and the single decode were merged into one turn, so
   "the last 50% of turns" was the whole session, dominated by ~5,000 pre-eviction prefill
   writes at exactly 0%. With correct turn labels, the late half is the decode that follows
   SnapKV, where 45% of pages are reclaimable. Fig. E1a shows the S-single curve at zero
   until the compression and then jumping to ~45%.
3. **Holes come from prefill compression.** Replaying only decode-phase evictions leaves
   7.9% (S-agent) and 1.1% (S-single). The bulk is bulk eviction at prefill.
4. **Slot reuse removes about 36% of S-agent's waste (27.4 → 17.5) and almost none of
   S-single's (45.3 → 44.3).** One-token-per-step writes cannot refill holes made in bulk;
   S-single decodes only 192 tokens after its compression.
5. **Larger pages fragment more** (27.4 → 32.1 → 36.1%), while the absolute reclaimable
   count falls.

Files: `results/e1/`, `tables/table_e1_reclaimable.{md,csv}`,
`figures/e1a_reclaimable_curve.*`, `figures/e1_reclaimable_bar.*`.

---

## 2. E2 — Copy cost (C2)

| page | a (µs) | b (µs/page) | R² | b fitted on |
|---|---|---|---|---|
| 16 | 3.56 | 0.0109 | 0.998 | n ≥ 16384 |
| 32 | 3.50 | 0.0222 | 0.993 | n ≥ 4096 |
| 64 | 3.53 | 0.0431 | 1.000 | n ≥ 4096 |

`b` matches the bandwidth bound `2·page_bytes / 1518 GB/s`; `a` is one kernel launch.
New in this run, the slot-granular move the replay actually issues (gather from scattered
victim slots, scatter into holes): 1,024 slots 7.1 µs, 16,384 slots 17.3 µs, 65,536 slots
61.8 µs (1.09 TB/s).

| batch | HF decode step | roofline (weights + KV) |
|---|---|---|
| 1 | 6.46 ms | 2.07 ms |
| 8 | 6.66 ms | 2.34 ms |
| 32 | 7.03 ms | 3.26 ms |

Interference (B=32, L=2048 attention, 256-page copy): attention 372 µs, copy 8.6 µs,
copy on a second stream 391 µs (+5%). Layout: scattered vs contiguous paged attention
0.999–1.002×, so compaction buys memory, not attention speed (proposal risk 2).

**Compaction is a small share of step time in E4:** at most 0.50% for any S-agent policy
(Every-step) and at most 0.90% for the online policies in S-single (Eager-per-turn). The
one outlier is the Oracle in S-single, 4.1% at the tightest pool, because it defers work
and then moves a whole deficit at once. Copy cost does not separate the policies; bytes
moved and admission behaviour do.

Files: `results/e2/`, `tables/table_e2_cost_fit.md`, `figures/e2_copy_cost.*`,
`figures/e2_breakeven.*`.

---

## 3. E3 — Correctness

```
unit : 3 seeds x ~50 rounds of random bulk/trickle eviction + compaction on the GPU pool;
       invariants, bit-exact payloads, paged vs dense attention: max err 2.4e-7
e2e  : Qwen2.5-1.5B, 96 greedy tokens, KV cache in the page pool, compaction every 4 steps
       (392 pages freed), K/V read through the page table in physical order:
       tokens identical, max logit diff 0.047 (fp16 rounding)
```

The replay also checks a sample of compacted streams after every compaction: **539,812
checks across E4 (518,635 S-agent, 21,177 S-single), all passing**, max attention error
2.4e-7 (`checks` column in the CSVs).

File: `results/e3/e3_verify.json`, `verify.py`.

---

## 4. E4 — Policy comparison (C3)

Setup: test split (38 sessions), page 16, all sessions arrive at step 0, 3 arrival-order
seeds. Pool size is a multiple of the test split's minimum footprint (every session at its
budget, perfectly compacted: 136,192 pages = 1.04 GB). Tuned on dev: Periodic T=8,
Threshold θ=0.9, Ours low/high watermark 0.95/0.60, byte cap 0.02, length prior 274 units.

### S-agent

Sessions completed (of 38) · MB moved per 1k tokens, mean of 3 seeds. ✗3 = all 3 seeds
deadlocked.

| policy | 1.1× | 1.2× | 1.3× | 1.4× | 1.5× | 1.7× | 2.0× |
|---|---|---|---|---|---|---|---|
| Never | 0 ✗3 | 0 ✗3 | 0 ✗3 | 38 · 0 | 38 · 0 | 38 · 0 | 38 · 0 |
| Eager-per-turn | 38 · 2.30 | 38 · 2.30 | 38 · 2.30 | 38 · 2.30 | 38 · 2.30 | 38 · 2.30 | 38 · 2.30 |
| Every-step | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 |
| Periodic (T=8) | 38 · 3.16 | 38 · 3.16 | 38 · 3.16 | 38 · 3.16 | 38 · 3.16 | 38 · 3.16 | 38 · 3.16 |
| Threshold (θ=0.9) | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 | 38 · 3.24 |
| **Ours** | 38 · **2.11** | 38 · **2.07** | 38 · **1.99** | 38 · **1.92** | 38 · **0.95** | 38 · **0** | 38 · **0** |
| Oracle | 38 · 1.27 | 38 · 0.84 | 38 · 0.46 | 38 · 0.20 | 38 · 0.07 | 38 · 0 | 38 · 0 |

Session goodput is 1.915–1.922 sess/s for **every run that completes**, std ≤ 0.003.
TPOT P99 7.0–7.1 ms for all compacting policies.

### S-single

Sessions completed · session goodput (sess/s, mean ± std) · MB moved per 1k tokens.

| policy | 1.1× | 1.2× | 1.3× | 1.5× | 1.7× | 2.0× |
|---|---|---|---|---|---|---|
| Never | 38 · 26.4 ± 0.4 · 0 | 38 · 26.7 · 0 | 38 · 27.0 · 0 | 38 · 27.5 · 0 | 38 · 28.6 · 0 | 38 · 47.4 · 0 |
| Eager-per-turn | 38 · 28.6 ± 0.5 · 0.98 | 38 · **46.2** · 0.98 | 38 · **46.7** · 0.98 | 38 · **47.2** · 0.98 | 38 · **47.5** · 0.98 | 38 · 47.7 · 0.98 |
| Every-step | 38 · **30.4** ± 0.9 · 1.35 | 38 · 45.9 · 1.35 | 38 · 46.4 · 1.35 | 38 · 46.9 · 1.35 | 38 · 47.1 · 1.35 | 38 · 47.4 · 1.35 |
| **Ours** | 38 · 27.4 ± 1.7 · 0.43 | 38 · 26.7 · **0** | 38 · 27.0 · **0** | 38 · 27.5 · **0** | 38 · 28.6 · **0** | 38 · 47.4 · 0 |
| Oracle | 38 · 30.1 ± 1.1 · 1.21 | 38 · 42.5 · 0.92 | 38 · 43.6 · 0.71 | 38 · 45.0 · 0.39 | 38 · 46.3 · 0.15 | 38 · 47.4 · 0 |

(1.4× omitted for width; it follows the same pattern: Never and Ours 27.3, Eager-per-turn
46.9, Every-step 46.6, Oracle 44.4 sess/s. Full tables:
`tables/table_e4_main_{s-agent,s-single}.md`.)

### Findings

1. **Compaction is necessary only in a narrow S-agent band.** Below 1.4× the footprint,
   `Never` deadlocks in every seed; from 1.4× it completes everything without moving a
   byte. Every compacting policy completes 38/38 at every pool size.
2. **Inside that band the policies do not differ in goodput.** All completing S-agent runs
   sit at 1.913–1.922 sess/s. Copies cost ≤ 0.5% of a step (E2), so the only axis that
   separates them is **bytes moved**.
3. **On bytes moved, Ours is the cheapest online policy, by a smaller margin than before.**
   At 1.1–1.3×: 2.0–2.1 MB/1k, i.e. **8–13% less than Eager-per-turn** and 35–39% less
   than Every-step / Threshold / Periodic. It is **1.7–4.3× above the Oracle** (1.27 →
   0.46). The old "25× less than Every-step" was a product of bugs #1, #2 and #7.
4. **Ours keeps moving data where none is needed.** At 1.4–1.5×, `Never` already finishes,
   yet Ours moves 1.92 / 0.95 MB/1k (Oracle 0.20 / 0.07). The 0.95 start watermark is
   crossed in this range even though the pool has enough slack.
5. **Eager-per-turn (DiffKV-style) is a strong baseline**, not a copy of Never as the old
   table said. It completes everything at every pool size with 2.30 MB/1k, regardless of
   pressure.
6. **S-single is a failure case for Ours.** From 1.2× to 1.7×, Ours never fires and runs at
   Never's ~27 sess/s, while Eager-per-turn reaches ~46–47 sess/s (**−42%**). Verified at
   1.2×: peak pool usage is 0.917 < 0.95 watermark, while admission of the next session is
   blocked on 87 of 211 steps. S-single prefills are large, so pages are short for
   *admission* long before *occupancy* reaches the watermark. The watermark was tuned on
   S-agent dev sessions only, and the pressure signal ignores the admission queue.
7. **The Oracle here is a bytes-moved reference, not a goodput upper bound.** It compacts
   only the next step's exact deficit, so in S-single it trails Eager-per-turn at 1.2–1.7×
   (42.5 vs 46.2 sess/s at 1.2×). "% of Oracle" is therefore not reported as a goodput
   ceiling.

Files: `results/e4/e4_main_{s-agent,s-single}.csv` (raw, one row per run),
`results/e4/e4_summary_*.csv`, `tables/table_e4_main_*.md`, `tables/table_e4_cost_*.md`,
`figures/e4_main_{s-agent,s-single}.*`.

---

## 5. E5 — Load sweep

S-agent test split, fixed pool of 0.6× the all-sessions footprint, sessions arrive every
`gap` steps, 3 seeds.

| policy | gap 0 | gap 10 | gap 20 | gap 40 | gap 80 | gap 160 |
|---|---|---|---|---|---|---|
| Never | 0 ✗3 | 1.3 ✗3 | 8.0 ✗3 | 15.3 ✗3 | 17.7 ✗3 | 38 · 0.81 |
| Eager-per-turn | 0 ✗3 | 8.0 ✗3 | 23.3 ✗2 | 38 · 1.62 | 38 · 1.22 | 38 · 0.81 |
| Every-step | 38 · 0.98 | 38 · 1.07 | 38 · 1.75 | 38 · 1.62 | 38 · 1.22 | 38 · 0.81 |
| Ours | 38 · 0.98 | 38 · 1.07 | 38 · 1.68 | 38 · 1.62 | 38 · 1.22 | 38 · 0.81 |
| Oracle | 38 · 0.98 | 38 · 1.07 | 38 · 1.75 | 38 · 1.62 | 38 · 1.22 | 38 · 0.81 |

(cells: sessions completed · sess/s)

### Findings

1. **Under heavy load, compaction during decode matters; per-turn compaction is not
   enough.** At gaps 0–20, Eager-per-turn deadlocks in 8 of 9 runs and Never in all; the
   three decode-time policies complete everything.
2. **Ours tracks Every-step and Oracle within noise except at gap 20** (1.68 vs 1.75
   sess/s, −4%), where its watermark delays compaction.
3. **Under light load (gap ≥ 40) all policies converge**, and at gap 160 even Never
   finishes: the crossover the plan predicted exists, between gap 80 and 160 for Never and
   between 20 and 40 for Eager-per-turn.
4. P99 inter-token time stays within 6.7–6.9 ms for every policy; it reflects batch size,
   not compaction.

Files: `results/e5/e5_load.csv`, `results/e5/e5_summary.csv`, `tables/table_e5_load.md`,
`figures/e5_load.*`.

---

## 6. E6 — Ablation and sensitivity of Ours

S-agent test split, 3 seeds. Sessions completed / MB moved per 1k tokens.

| variant | pool 1.1× | pool 1.3× |
|---|---|---|
| **Ours (full)** | 38 · 2.11 | 38 · 1.99 |
| − victim selection (fewest moves first) | 38 · 2.96 | 38 · 2.78 |
| − break-even gate | 38 · 2.11 | 38 · 1.99 |
| − pressure / watermark gate | 38 · 3.78 | 38 · 3.79 |
| − byte cap | 38 · 2.12 | 38 · 2.00 |
| − hysteresis | 38 · **1.77** | 38 · **1.67** |
| − skip near-finish | 38 · 2.11 | 38 · 1.99 |
| − all six | 38 · 5.69 | 38 · 5.69 |

Goodput is 1.915–1.921 sess/s in every row.

| remaining-length estimate | pool 1.1× | pool 1.3× |
|---|---|---|
| conservative prior (default) | 2.11 | 1.99 |
| true remaining length | 2.07 | 1.95 |
| true × (1 ± 25%) | 2.07 | 1.95 |
| true × (1 ± 50%) | 2.06 | 1.97 |

| page size (pool 1.3×) | 16 | 32 | 64 |
|---|---|---|---|
| Never | 0 ✗3 | 0 ✗3 | 0 ✗3 |
| Eager-per-turn | 38 · 2.30 | 38 · 2.55 | 38 · 2.73 |
| Ours | 38 · 1.99 | 38 · 2.22 | 38 · 2.05 |

### Findings

1. **No component is needed to stay alive.** Disabling any one, or all six, still completes
   38/38. The old claim that victim selection and hysteresis prevent deadlock does not hold.
2. **Two components carry the bytes-moved saving:** the pressure gate (removing it +79%,
   2.11 → 3.78) and fewest-moves-first victim selection (+40%). Together with the rest they
   account for the 2.7× gap to "all six disabled" (5.69).
3. **Three components are inert:** break-even gate, byte cap and skip-near-finish change
   bytes moved by ≤ 0.01 MB/1k. Copies are so cheap (E2) that the break-even gate never
   rejects a call, the tuned byte cap (2% of live slots per step) never binds, and sessions
   near their end hold few reclaimable pages.
4. **Hysteresis is counter-productive:** removing it *lowers* bytes moved by 16%. Pages that
   just received moved data are often the best next victims; blocking them forces costlier
   ones.
5. **The policy is insensitive to the remaining-length estimate** (2.06–2.11 across prior,
   oracle and ±50% noise), consistent with finding 3.
6. **Ours beats Eager-per-turn on bytes moved at every page size** (−13% / −13% / −25%), and
   Never deadlocks at 1.3× for all three.

Files: `results/e6/e6_ablation.csv`, `results/e6/e6_summary.csv`,
`tables/table_e6_ablation.md`, `figures/e6_ablation.*`.

---

## 7. Tuning (dev split)

10 dev sessions, pools 1.15× and 1.4× of the dev footprint, 48 runs
(`results/tune/tune_grid.csv`). Selection key: sessions completed, then goodput, then
fewer bytes moved. Every Ours configuration completed the same 13 sessions, so the choice
fell to the secondary keys. Note the selected byte cap (0.02) is the *loosest* in the grid,
consistent with E6 finding 3 that the cap does not bind.

---

## 8. What changed relative to the previous RESULTS.md

| old claim | now |
|---|---|
| S-agent 33.4% vs S-single 1.2%, a 28× contrast | 27.4% vs 45.3%; the contrast was bug #1 |
| Ours moves 25× less than Every-step | 1.5× less than Every-step, 8–13% less than Eager-per-turn |
| Eager-per-turn ≡ Never | Eager-per-turn completes everything; it was bug #2 |
| Every-step / Threshold deadlock at the tightest pool | every compacting policy completes 38/38 at every pool |
| victim selection and hysteresis are load-bearing (deadlock without them) | nothing deadlocks; hysteresis increases bytes moved |
| — | Ours fails in S-single: never fires, −42% goodput vs Eager-per-turn |

---

## 9. Limitations and open issues

1. **Step time is partly analytic.** The page pool, admission, eviction and every
   compaction copy run for real on the GPU, and the copy time is measured; the
   model-forward part of a step is the E2 HF step time interpolated by batch size.
2. **Deadlock stands in for preemption.** A real server would swap or recompute a stalled
   session; absolute numbers below 1.4× would change.
3. **Per-(layer, kv_head) page tables**, unlike vLLM's per-block-of-all-heads layout.
4. **One model, one budget (1024), 38 test sessions, 3 seeds.** Std across seeds is small
   for S-agent (≤ 0.003 sess/s) and 0.3–1.7 sess/s for S-single.
5. **The pressure signal is the open design issue.** Finding E4-6 and E5-2 both trace back
   to a used-page watermark that ignores admission demand; a gate that compares the free
   list against the next admission's need is the obvious next step and has not been run.

---

## 10. Reproduce

```bash
./run_all.sh          # E0 -> E1 -> E2 -> E3 -> TUNE -> E4 -> E4S -> E5 -> E6 -> FIG
./run_all.sh E4       # resume from a stage; each stage deletes only its own outputs
```

Logs: `logs_run_all.txt` (stage times), `logs_<stage>.txt`.
