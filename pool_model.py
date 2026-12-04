"""E1 - CPU page-pool model.

Replays an E0 eviction trace through a simple page pool and reports, per step,
how many pages are in use and how many of them compaction could return.

Two allocators:
  append_only : a new token always goes to the next free slot at the end
  slot_reuse  : a new token first fills a dead slot left by an eviction

Everything is per (request, layer, kv_head), matching how SnapKV/H2O choose
tokens. Pages are counted as a sum over those independent streams.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from trace_utils import RESULTS, TRACES, iter_sessions, load_session

PHASE_NAMES = {0: "prefill", 1: "decode"}


class StreamPool:
    """One (request, layer, kv_head) page stream."""

    __slots__ = ("page_size", "reuse", "page_live", "next_slot", "free", "pos_to_slot",
                 "pages_used", "live")

    def __init__(self, page_size: int, max_tokens: int, reuse: bool):
        self.page_size = page_size
        self.reuse = reuse
        n_pages = max_tokens // page_size + 2
        self.page_live = np.zeros(n_pages, dtype=np.int32)
        self.next_slot = 0
        self.free: list[int] = []
        self.pos_to_slot = np.full(max_tokens, -1, dtype=np.int64)
        self.pages_used = 0
        self.live = 0

    def write(self, pos: int) -> None:
        slot = self.free.pop() if (self.reuse and self.free) else -1
        if slot < 0:
            slot = self.next_slot
            self.next_slot += 1
        page = slot // self.page_size
        if self.page_live[page] == 0:
            self.pages_used += 1
        self.page_live[page] += 1
        self.live += 1
        self.pos_to_slot[pos] = slot

    def evict(self, pos: int) -> None:
        slot = int(self.pos_to_slot[pos])
        if slot < 0:
            return
        self.pos_to_slot[pos] = -1
        page = slot // self.page_size
        self.page_live[page] -= 1
        self.live -= 1
        if self.page_live[page] == 0:
            self.pages_used -= 1  # page returns to the pool whole, its slots are gone
        elif self.reuse:
            self.free.append(slot)


def replay(meta, events: np.ndarray, page_size: int, reuse: bool):
    """Return per-step records and aggregate statistics for one session."""
    n_layers, n_kv = meta.n_layers, meta.n_kv_heads
    n_tokens = meta.total_tokens
    P = page_size

    pools = [[StreamPool(P, n_tokens, reuse) for _ in range(n_kv)] for _ in range(n_layers)]

    # evictions grouped by write index
    ev_by_w: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    if len(events):
        for w, _turn, phase, l, h, p in events:
            ev_by_w[int(w)].append((int(l), int(h), int(p), int(phase)))

    # turn id per write index, from the meta schedule
    turn_of = np.zeros(n_tokens, dtype=np.int32)
    phase_of = np.zeros(n_tokens, dtype=np.int8)
    off = 0
    for t, (np_, nd) in enumerate(zip(meta.turn_prefill, meta.turn_decode)):
        for _ in range(np_):
            turn_of[off] = t; phase_of[off] = 0; off += 1
        for _ in range(nd):
            turn_of[off] = t; phase_of[off] = 1; off += 1

    pages_used = np.zeros(n_tokens, dtype=np.int32)
    kept = np.zeros(n_tokens, dtype=np.int32)
    ev_count = np.zeros((n_tokens, 2), dtype=np.int32)  # per phase

    # running totals; recomputing them per step is O(n_tokens * n_streams) and
    # dominates the whole E1 pass for long sessions
    tot_pages = 0
    tot_live = 0
    all_streams = [pl for row in pools for pl in row]
    for w in range(n_tokens):
        for pl in all_streams:
            before = pl.pages_used
            pl.write(w)
            tot_pages += pl.pages_used - before
            tot_live += 1
        for l, h, p, phase in ev_by_w.get(w, ()):
            if p < n_tokens and pools[l][h].pos_to_slot[p] >= 0:
                pl = pools[l][h]
                before = pl.pages_used
                pl.evict(p)
                tot_pages += pl.pages_used - before
                tot_live -= 1
                ev_count[w, phase] += 1
        pages_used[w] = tot_pages
        kept[w] = tot_live

    # Ideal page count after a perfect compaction. Pages are per (layer, kv_head),
    # so the ceiling has to be taken per stream: summing live tokens across streams
    # and dividing once undercounts the ideal by up to a factor of n_streams while
    # the cache is still filling, which reported ~31% "reclaimable" before the first
    # eviction had even happened. Every write touches all streams, so live tokens
    # are identical across streams and a single division recovers the per-stream
    # count; the assertion fails loudly if that ever stops holding.
    n_streams = n_layers * n_kv
    per_stream = kept / n_streams
    assert np.allclose(per_stream, np.round(per_stream)), "streams diverged in live tokens"
    ideal = n_streams * np.ceil(np.round(per_stream) / P).astype(np.int32)
    reclaimable = np.maximum(0, pages_used - ideal)
    frac = np.divide(reclaimable, np.maximum(pages_used, 1), dtype=np.float64)

    return {
        "pages_used": pages_used,
        "kept": kept,
        "reclaimable": reclaimable,
        "frac": frac,
        "turn": turn_of,
        "phase": phase_of,
        "ev_count": ev_count,
        "n_streams": n_layers * n_kv,
    }


def hole_stats(meta, events, page_size, reuse, n_tokens):
    """Final-state hole size distribution over streams (contiguous dead runs in live pages)."""
    n_layers, n_kv = meta.n_layers, meta.n_kv_heads
    pools = [[StreamPool(page_size, n_tokens, reuse) for _ in range(n_kv)] for _ in range(n_layers)]
    ev_by_w = defaultdict(list)
    for w, _t, _ph, l, h, p in events:
        ev_by_w[int(w)].append((int(l), int(h), int(p)))
    streams = [pl for row in pools for pl in row]
    for w in range(n_tokens):
        for pl in streams:
            pl.write(w)
        for l, h, p in ev_by_w.get(w, ()):
            if p < n_tokens and pools[l][h].pos_to_slot[p] >= 0:
                pools[l][h].evict(p)
    runs = []
    full_pages_hist = defaultdict(int)
    for l in range(n_layers):
        for h in range(n_kv):
            pl = pools[l][h]
            n_full = 0
            # walk live pages in slot order
            max_pg = pl.next_slot // page_size
            for pg in range(max_pg + 1):
                occ = int(pl.page_live[pg])
                if occ == 0:
                    continue
                if occ == page_size:
                    n_full += 1
                    continue
                full_pages_hist[occ] += 1
            runs.append(n_full)
    return {"partial_page_occupancy": dict(full_pages_hist), "full_pages": runs}


def summarize_series(rec):
    """Mid/late-session statistics: last 50% of turns, steady-state window."""
    frac, pages = rec["frac"], rec["pages_used"]
    turn = rec["turn"]
    n_turns = int(turn.max()) + 1
    late = turn >= (n_turns // 2)
    # The fraction is exactly 0 until the first eviction, so no warm-up trim is
    # needed: excluding early steps would only drop genuine zeros for S-single,
    # whose sole eviction happens at the very end.
    sel = late
    if not sel.any():
        sel = np.ones_like(late, dtype=bool)
    return {
        "mean_frac_late": float(frac[sel].mean()),
        "mean_pages_late": float(pages[sel].mean()),
        "mean_reclaimable_late": float(rec["reclaimable"][sel].mean()),
        "max_frac": float(frac[sel].max()) if sel.any() else 0.0,
        "peak_pages": int(pages.max()),
        "ev_prefill": int(rec["ev_count"][:, 0].sum()),
        "ev_decode": int(rec["ev_count"][:, 1].sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="s-agent")
    ap.add_argument("--page-sizes", default="16,32,64")
    ap.add_argument("--page-size-mult", default="16,32,64")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS / "e1"))
    args = ap.parse_args()

    page_sizes = [int(x) for x in args.page_sizes.split(",")]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    curves = defaultdict(list)  # (page_size, allocator) -> list of normalized frac arrays
    sessions = list(iter_sessions(args.scenario))
    if args.limit:
        sessions = sessions[: args.limit]
    print(f"{len(sessions)} sessions in {args.scenario}")

    for i, (meta, ev) in enumerate(sessions):
        events = ev["events"]
        assert len(meta.turn_prefill) == len(meta.turn_decode), "malformed trace meta"
        # Hole source: replay only the decode-phase evictions (prefill compression
        # skipped), append-only, page 16. What remains is the waste decode eviction
        # alone creates.
        dec_only = events[events[:, 2] == 1] if len(events) else events
        rec_d = replay(meta, dec_only, 16, False)
        s_d = summarize_series(rec_d)
        rows.append(dict(
            session_id=meta.session_id, scenario=meta.scenario, page_size=16,
            allocator="append_only_decode_evictions_only", total_tokens=meta.total_tokens,
            n_turns=len(meta.turn_prefill), budget=meta.budget,
            n_kv=meta.n_kv_heads, n_layers=meta.n_layers, **s_d,
            partial_pages=0, full_pages=0,
        ))
        for P in page_sizes:
            for reuse in (False, True):
                alloc = "slot_reuse" if reuse else "append_only"
                rec = replay(meta, events, P, reuse)
                s = summarize_series(rec)
                hs = hole_stats(meta, events, P, reuse, meta.total_tokens)
                rows.append(dict(
                    session_id=meta.session_id, scenario=meta.scenario, page_size=P,
                    allocator=alloc, total_tokens=meta.total_tokens,
                    n_turns=len(meta.turn_prefill), budget=meta.budget,
                    n_kv=meta.n_kv_heads, n_layers=meta.n_layers, **s,
                    partial_pages=sum(hs["partial_page_occupancy"].values()),
                    full_pages=sum(hs["full_pages"]),
                ))
                # Normalised curve over the whole session. The opening is not a
                # warm-up artefact to be trimmed: before the first eviction the
                # cache is append-only, so the fraction is exactly zero, and that
                # flat zero is the evidence that holes are caused by eviction.
                x = np.linspace(0, 1, 200)
                body = rec["frac"]
                idx = (x * (len(body) - 1)).astype(int)
                curves[(P, alloc)].append(body[idx])
        print(f"  [{i+1}/{len(sessions)}] {meta.session_id[:44]:44s} tok={meta.total_tokens:6d}")

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(outdir / f"e1_sessions_{args.scenario}.csv", index=False)

    agg = (df.groupby(["page_size", "allocator"])
             .agg(n_sessions=("session_id", "count"),
                  mean_frac_late=("mean_frac_late", "mean"),
                  median_frac_late=("mean_frac_late", "median"),
                  mean_pages_late=("mean_pages_late", "mean"),
                  mean_reclaimable_late=("mean_reclaimable_late", "mean"),
                  ev_prefill=("ev_prefill", "sum"),
                  ev_decode=("ev_decode", "sum"))
             .reset_index())
    agg.to_csv(outdir / f"e1_table_{args.scenario}.csv", index=False)
    print("\n" + agg.to_string(index=False))

    # Per-scenario files only: an unsuffixed `e1_table.csv` / `e1_curves.npz` used
    # to be written too, so whichever scenario ran last silently overwrote the
    # other. Consumers (analyze.py) read the per-scenario files.
    np.savez(outdir / f"e1_curves_{args.scenario}.npz",
             **{f"p{P}_{a}": np.stack(v) for (P, a), v in curves.items()})
    (outdir / f"e1_meta_{args.scenario}.json").write_text(json.dumps({
        "scenario": args.scenario, "page_sizes": page_sizes,
        "n_sessions": len(sessions),
    }, indent=2))


if __name__ == "__main__":
    main()
