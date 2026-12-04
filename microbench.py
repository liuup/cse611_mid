"""E2 - Copy-cost microbenchmark (C2).

Measures what compaction actually costs on this GPU and fits cost(n) = a + b*n.

  1. batched page copy vs n, for each page size
  2. page-table update (building the index / scatter)
  3. interference: attention with a competing copy stream
  4. paged attention (gather + SDPA) under contiguous vs scattered layouts
  5. step-time denominator: HF decode step and the roofline lower bound

All timings use CUDA events with warmup and report median / P95.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from trace_utils import FIGURES, RESULTS

DEV = "cuda"


def timed(fn, n_iter=50, warmup=10, pre=None):
    """Median / P95 latency in microseconds.

    `pre` runs before each timed iteration but outside the event pair. It is used to
    flush L2 so that every measurement starts from HBM: without it, a batch that fits
    in the 96 MB L2 on this card reports an artificially low cost.
    """
    for _ in range(warmup):
        if pre is not None:
            pre()
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(n_iter)]
    for s, e in evs:
        if pre is not None:
            pre()
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1e3 for s, e in evs)  # us
    return {"median_us": statistics.median(ts), "p95_us": ts[int(0.95 * (len(ts) - 1))],
            "min_us": ts[0]}



def make_flush(size_mb=256):
    """A buffer larger than L2; writing it evicts cached pages before a timed run."""
    buf = torch.empty(size_mb * 2**20 // 2, dtype=torch.float16, device=DEV)

    def flush():
        buf.fill_(0.5)
    return flush


def timed_reps(fn_list, n_iter=15, warmup=3):
    """Time a *sequence* of operations and divide by its length.

    A single CUDA event pair on this card reports 1.9-2.2 us even when empty, so
    per-op timing at small batch sizes is quantised in ~2 us steps and carries a
    ~2 us constant. Amortising over many ops removes both.
    """
    for _ in range(warmup):
        for f in fn_list:
            f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_iter):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for f in fn_list:
            f()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3 / len(fn_list))
    ts.sort()
    return {"median_us": statistics.median(ts),
            "p95_us": ts[int(0.95 * (len(ts) - 1))], "min_us": ts[0]}


def _reps_for(est_us, target_us=30000.0):
    return int(min(400, max(5, round(target_us / max(est_us, 1.0)))))


# ------------------------------------------------------------------ 1. batched copy
def bench_copy(page_sizes, n_pages_list, head_dim=128, n_kv=1, bw_gbs=1518.0, pool_gb=2.0):
    rows = []
    flush = make_flush()
    for P in page_sizes:
        slot_elems = 2 * head_dim * n_kv  # K and V for all kv heads of one layer
        page_bytes = P * slot_elems * 2
        # The pool must be much larger than L2 (96 MB here), otherwise repeated random
        # draws stay cache-resident and report >HBM bandwidth.
        max_pages = max(max(n_pages_list), int(pool_gb * 2**30 / page_bytes))
        pool = torch.empty(max_pages, P * slot_elems, dtype=torch.float16, device=DEV)
        buf = torch.empty(max_pages, P * slot_elems, dtype=torch.float16, device=DEV)

        for n in n_pages_list:
            moved = n * page_bytes
            est_us = 4.0 + 2 * moved / (bw_gbs * 1e3)   # launch + stream
            reps = _reps_for(est_us)
            fns = []
            for _ in range(reps):
                idx = torch.randperm(max_pages, device=DEV)[:n]
                fns.append(lambda idx=idx, n=n: torch.index_select(pool, 0, idx, out=buf[:n]))
            r = timed_reps(fns, n_iter=15, warmup=2)
            gbps = 2 * moved / (r["median_us"] * 1e3)
            rows.append(dict(
                bench="batched_copy", page_size=P, n_pages=n,
                page_bytes=page_bytes, moved_bytes=moved, reps=reps,
                working_set_mb=2 * moved / 2**20,
                l2_contaminated=gbps > 1.05 * bw_gbs,
                **r, gbps=gbps,
            ))

        # per-page launches for comparison (shows why we must batch)
        for n in [8, 64]:
            def per_page(n=n):
                idx = torch.randperm(max_pages, device=DEV)[:n]
                for i in range(n):
                    buf[i].copy_(pool[idx[i]])
            r = timed(per_page, n_iter=20, pre=flush)
            rows.append(dict(bench="per_page_launch", page_size=P, n_pages=n,
                             page_bytes=page_bytes, moved_bytes=n * page_bytes,
                             **r, gbps=2 * n * page_bytes / (r["median_us"] * 1e3)))
        del pool, buf
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------ 1b. slot-granular move
def bench_slot_move(slot_counts=(64, 256, 1024, 4096, 16384, 65536, 262144), head_dim=128,
                    pool_gb=2.0):
    """The copy the replay actually issues: live slots scattered over victim pages are
    gathered and scattered into holes of other pages (index_select + index_copy_)."""
    rows = []
    n_slots = int(pool_gb * 2**30 / (2 * head_dim * 2))
    pool = torch.empty(n_slots, 2, head_dim, dtype=torch.float16, device=DEV)
    for n in slot_counts:
        perm = torch.randperm(n_slots, device=DEV)
        src, dst = perm[:n], perm[n:2 * n]
        def mv(src=src, dst=dst):
            pool.index_copy_(0, dst, pool.index_select(0, src))
        reps = _reps_for(5.0 + 2 * n * 512 / 1.5e3)
        r = timed_reps([mv] * reps, n_iter=15, warmup=2)
        rows.append(dict(bench="slot_move", n_slots=n, moved_bytes=n * 512, reps=reps, **r,
                         gbps=2 * n * 512 / (r["median_us"] * 1e3)))
    del pool
    torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------ 2. page table update
def bench_page_table(n_pages_list, n_layers=28, n_kv=2):
    rows = []
    for n in n_pages_list:
        # realistic: for each moved page, rewrite one page-table entry per (layer, kv_head)
        # and one position entry per slot. Model it as a scatter over an int32 table.
        table = torch.zeros(n_layers * n_kv, 4096, dtype=torch.int32, device=DEV)
        rows_idx = torch.randint(0, n_layers * n_kv, (n,), device=DEV)
        cols = torch.randint(0, 4096 - 64, (n,), device=DEV)
        src = torch.randint(0, 4096, (n,), device=DEV, dtype=torch.int32)
        def update():
            table.index_put_((rows_idx, cols), src)
        r = timed(update, n_iter=100)
        rows.append(dict(bench="page_table_scatter", n_pages=n, **r))
    return rows


# ------------------------------------------------------------------ 3. interference
def bench_interference(page_sizes, n_pages_list=(256,), seq_len=2048, batch=32,
                       n_heads=12, head_dim=128):
    """How much slower does a decode attention step get when a page copy runs with it?"""
    import torch.nn.functional as F
    rows = []
    q = torch.randn(batch, n_heads, 1, head_dim, dtype=torch.float16, device=DEV)
    L = seq_len
    k = torch.randn(batch, n_heads, L, head_dim, dtype=torch.float16, device=DEV)
    v = torch.randn(batch, n_heads, L, head_dim, dtype=torch.float16, device=DEV)

    def attn():
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    base = timed(attn, n_iter=50)

    slot_elems = 2 * head_dim
    for P in page_sizes:
        pool = torch.empty(1024, P * slot_elems, dtype=torch.float16, device=DEV)
        buf = torch.empty(1024, P * slot_elems, dtype=torch.float16, device=DEV)
        for n_pages in n_pages_list:
            idx = torch.randperm(1024, device=DEV)[:n_pages]

            def copy_only():
                torch.index_select(pool, 0, idx, out=buf[:n_pages])

            copy_r = timed(copy_only, n_iter=30)

            def serial():
                attn()
                copy_only()

            serial_r = timed(serial, n_iter=30)

            # concurrent: copy on a second stream, attention on the main stream
            other = torch.cuda.Stream()
            evs = []
            for _ in range(30):
                torch.cuda.synchronize()
                cur = torch.cuda.current_stream()
                other.wait_stream(cur)
                s = torch.cuda.Event(True); e = torch.cuda.Event(True)
                s.record()
                with torch.cuda.stream(other):
                    copy_only()
                attn()
                e.record()
                cur.wait_stream(other)
                torch.cuda.synchronize()
                evs.append(s.elapsed_time(e) * 1e3)
            evs.sort()

            attn_r = timed(attn, n_iter=30)
            rows.append(dict(
                bench="interference", page_size=P, n_pages=n_pages,
                attn_only_us=attn_r["median_us"],
                copy_only_us=copy_r["median_us"],
                serial_us=serial_r["median_us"],
                parallel_us=statistics.median(evs),
                serial_over_attn=serial_r["median_us"] / attn_r["median_us"],
                parallel_over_attn=statistics.median(evs) / attn_r["median_us"],
                interference=statistics.median(evs) / max(1e-9, attn_r["median_us"] + copy_r["median_us"]),
            ))
        del pool, buf
        torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------ 4. layout effect on paged attention
def bench_layout(page_sizes, seq_len=2048, batch=8, n_heads=12, head_dim=128):
    """Cost of paged attention (gather + SDPA) when live tokens sit in scattered pages.

    Both arms hold the same number of live tokens; only the physical page indices
    differ. A scattered layout must walk the same page count, so any difference is
    the cost of not being contiguous.
    """
    import torch.nn.functional as F
    rows = []
    q = torch.randn(batch, n_heads, 1, head_dim, dtype=torch.float16, device=DEV)
    L = seq_len
    for P in page_sizes:
        n_pages = (L + P - 1) // P
        n_used = n_pages * 2  # scattered arm draws from a pool twice as large
        pool = torch.randn(n_used, P, 2, n_heads, head_dim, dtype=torch.float16, device=DEV)
        buf = torch.empty(n_pages, P, 2, n_heads, head_dim, dtype=torch.float16, device=DEV)

        def gather_pages(idx):
            torch.index_select(pool, 0, idx, out=buf)
            k = buf[:, :, 0].reshape(1, -1, n_heads, head_dim).transpose(1, 2)
            v = buf[:, :, 1].reshape(1, -1, n_heads, head_dim).transpose(1, 2)
            return F.scaled_dot_product_attention(q, k, v)

        contiguous = torch.arange(n_pages, device=DEV)
        scattered = torch.sort(torch.randperm(n_used, device=DEV)[:n_pages])[0]
        r_c = timed(lambda: gather_pages(contiguous), n_iter=30)
        r_s = timed(lambda: gather_pages(scattered), n_iter=30)
        rows.append(dict(bench="layout", page_size=P, seq_len=L, n_pages=n_pages,
                         contiguous_us=r_c["median_us"], scattered_us=r_s["median_us"],
                         ratio=r_s["median_us"] / r_c["median_us"]))
        del pool, buf
        torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------ 5. step-time denominator
def bench_step_time(model_name, batch_sizes=(1, 8, 32), seq_len=2048):
    from transformers import AutoModelForCausalLM
    import attention_impl
    attention_impl.install()
    rows = []
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_bytes_per_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    @torch.no_grad()
    def step(B, L):
        ids = torch.randint(0, 1000, (B, L), device=DEV)
        past = model(ids, use_cache=True, logits_to_keep=1).past_key_values
        nxt = torch.randint(0, 1000, (B, 1), device=DEV)
        def run():
            return model(nxt, past_key_values=past, use_cache=True, logits_to_keep=1)
        for _ in range(5):
            past = run().past_key_values
        r = timed(run, n_iter=20)
        kv_bytes = B * L * kv_bytes_per_tok
        rows.append(dict(bench="step_time", batch=B, seq_len=L, **r,
                         kv_mb=kv_bytes / 2**20,
                         hf_step_ms=r["median_us"] / 1e3))
        del past, ids
        torch.cuda.empty_cache()
        return rows[-1], kv_bytes

    # roofline: a decode step must stream the weights (+KV) once from HBM
    bw = measured_bandwidth()
    for B in batch_sizes:
        rec, kv_bytes = step(B, seq_len)
        rec["roofline_ms"] = (weight_bytes + kv_bytes) / bw * 1e3  # seconds -> ms
        rec["weight_gb"] = weight_bytes / 1e9
        rec["bw_gbs"] = bw / 1e9  # GB/s
    del model
    torch.cuda.empty_cache()
    return rows


def measured_bandwidth(size_mb=512, iters=30):
    """Bytes/s for a 512 MB device-to-device copy (read + write counted)."""
    n = size_mb * 2**20 // 2
    a = torch.empty(n, dtype=torch.float16, device=DEV)
    b = torch.empty_like(a)
    r = timed(lambda: b.copy_(a), n_iter=iters)
    nbytes = 2 * n * 2                       # read + write
    seconds = r["median_us"] * 1e-6          # timed() reports microseconds
    return nbytes / seconds                  # bytes / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/shang/hf-modles/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--page-sizes", default="16,32,64")
    ap.add_argument("--n-pages", default="1,4,16,64,256,1024,4096,16384,32768")
    ap.add_argument("--out", default=str(RESULTS / "e2"))
    args = ap.parse_args()
    page_sizes = [int(x) for x in args.page_sizes.split(",")]
    n_pages = [int(x) for x in args.n_pages.split(",")]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    all_rows = []
    print("[1/5] batched copy ..."); all_rows += bench_copy(page_sizes, n_pages)
    print("[1b]  slot-granular move ..."); all_rows += bench_slot_move()
    print("[2/5] page table update ..."); all_rows += bench_page_table(n_pages)
    print("[3/5] interference ..."); all_rows += bench_interference(page_sizes, n_pages_list=(256,))
    print("[4/5] layout effect ..."); all_rows += bench_layout(page_sizes)
    print("[5/5] step time ..."); all_rows += bench_step_time(args.model)
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "e2_raw.csv", index=False)

    # Fit cost(n) = a + b*n.
    #
    # Least squares over the whole range is wrong here: the curve is flat until the
    # launch latency dominates and only then turns linear, so a single linear fit
    # pulls `a` below the cheapest observed kernel launch (we previously got
    # a=0.88 us for page=64, i.e. faster than a launch can be).
    #
    # Instead anchor `a` at the measured launch floor - the median latency over the
    # smallest batch sizes, where there is nothing to stream - and fit only the
    # marginal per-page slope b, using points that are genuinely HBM-bound.
    import numpy as np

    # Achievable HBM bandwidth, measured directly (512 MB footprint, well past L2).
    # This is also the ground truth for the roofline and for the b fallback below.
    bw_measured = measured_bandwidth()

    fits = {}
    for P in page_sizes:
        sub = df[(df.bench == "batched_copy") & (df.page_size == P)].sort_values("n_pages")
        if len(sub) < 3:
            continue
        x = sub.n_pages.to_numpy(float)
        y = sub.median_us.to_numpy(float)

        # pure launch cost: batches of 8 pages or fewer move <256 KB
        floor = sub[sub.n_pages <= 8]
        a = float(np.median(floor.median_us.to_numpy())) if len(floor) else float(y.min())

        # slope from points with a working set well past L2, where the measured
        # bandwidth stops exceeding HBM and the curve is truly linear
        big = sub[(sub.working_set_mb >= 128) & (~sub.l2_contaminated)]
        if len(big) >= 2:
            bx = big.n_pages.to_numpy(float)
            by = big.median_us.to_numpy(float)
            b = float(np.sum((bx - bx.mean()) * (by - by.mean())) / np.sum((bx - bx.mean()) ** 2))
            b = max(b, 0.0)
            fit_basis = f"measured, n>={int(big.n_pages.min())}"
        else:
            # Not enough uncontaminated points: fall back to the bandwidth bound.
            # A compaction reads n pages and writes n pages, so the marginal cost of
            # one more page is exactly 2 * page_bytes / BW.
            pb = float(sub.page_bytes.iloc[0])
            b = 2 * pb / (bw_measured * 1e6)   # bytes / (bytes/s) -> us
            fit_basis = f"bandwidth bound @ {bw_measured/1e9:.0f} GB/s"

        # R^2 reported on the HBM-bound points only: the small-n region contains a
        # reproducible bump at n~12-16 (see RESULTS.md) that no linear model covers
        check = big if len(big) >= 2 else sub
        cx, cy = check.n_pages.to_numpy(float), check.median_us.to_numpy(float)
        pred = a + b * cx
        ss_res = float(((cy - pred) ** 2).sum())
        ss_tot = float(((cy - cy.mean()) ** 2).sum())
        fits[P] = {"a_us": a, "b_us_per_page": b,
                   "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0.0,
                   "fit_basis": fit_basis, "fit": "anchored"}
    (out / "e2_fit.json").write_text(json.dumps(fits, indent=2))
    print("\ncost(n) = a + b*n  [us; a = launch floor, b fit on HBM-bound points]")
    for P, f in fits.items():
        print(f"  page={P:3d}: a={f['a_us']:6.2f} us  b={f['b_us_per_page']:7.4f} us/page  "
              f"R2={f['r2']:.3f}  (b from {f['fit_basis']})")

    step = df[df.bench == "step_time"]
    if len(step):
        print("\nstep time:")
        print(step[["batch", "seq_len", "hf_step_ms", "roofline_ms", "kv_mb"]].to_string(index=False))
    print(f"\nwrote {out/'e2_raw.csv'}")


if __name__ == "__main__":
    main()
