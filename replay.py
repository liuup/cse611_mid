"""E4/E5 - Closed-loop replay of eviction traces over the GPU page pool.

Model
-----
* Eviction is **exogenous**: the E0 trace fixes which token dies and when, identically
  for every policy. Only the compaction policy varies.
* Every session owns 28 x 2 (layer, kv_head) streams in one shared `page_pool.PagePool`
  on the GPU. Writes allocate pages from the real free list, evictions return pages that
  empty, and compaction moves live K/V slots with one batched GPU copy per decision and
  frees the victim pages.
* **Admission and progress are closed-loop**: a session is admitted only if the free
  list covers its first prefill plus its budget reserve, and a write proceeds only if the
  pages it needs are free. A session that cannot write stalls. Reclaimed pages are the
  only way stalled work resumes.
* After every compaction, the page tables and token placement of a sample of the
  touched streams are checked (`StreamSet.check`): invariants, bit-exact payloads and
  paged attention against a dense reference.
* Step time = the HF decode step measured in E2 (interpolated by batch size) + the
  measured time of the compaction copy issued in that step.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from page_pool import PagePool, StreamSet
from policies import CostModel, OursConfig, OursV2Config, Policy, StepState
from policies import build as build_policy
from trace_utils import RESULTS, iter_sessions

PHASE_PREFILL, PHASE_DECODE = 0, 1
HEAD_DIM = 128


# ---------------------------------------------------------------------- inputs
def load_cost(page_size: int) -> CostModel:
    fit = json.loads((RESULTS / "e2" / "e2_fit.json").read_text())[str(page_size)]
    return CostModel(fit["a_us"], fit["b_us_per_page"])


def load_step_model():
    """(batch -> decode step us) from the E2 HF step-time measurement."""
    df = pd.read_csv(RESULTS / "e2" / "e2_raw.csv")
    st = df[df.bench == "step_time"].sort_values("batch")
    b = st.batch.to_numpy(float)
    t = st.median_us.to_numpy(float)
    return lambda batch: float(np.interp(max(1, batch), b, t))


def split_sessions(raw, dev_frac: float = 0.2):
    """Deterministic dev/test split by session id (plan section 8)."""
    import hashlib
    key = lambda m: hashlib.md5(m.session_id.encode()).hexdigest()
    order = sorted(raw, key=lambda r: key(r[0]))
    n_dev = max(1, round(dev_frac * len(order)))
    return order[:n_dev], order[n_dev:]


def footprint_pages(raw, page_size: int) -> int:
    """Minimum resident pages: every session at its eviction budget, compacted."""
    return sum(math.ceil(m.budget / page_size) * m.n_layers * m.n_kv_heads for m, _ in raw)


# ---------------------------------------------------------------------- session
def build_plan(meta) -> list:
    assert len(meta.turn_prefill) == len(meta.turn_decode), "malformed trace meta"
    plan = []
    for pre, dec in zip(meta.turn_prefill, meta.turn_decode):
        if pre:
            plan.append((PHASE_PREFILL, int(pre)))
        for _ in range(int(dec)):
            plan.append((PHASE_DECODE, 1))
    assert sum(n for _, n in plan) == meta.total_tokens
    return plan


@dataclass
class Session:
    idx: int
    meta: object
    events: np.ndarray
    plan: list
    S: int
    streams: StreamSet | None = None
    cursor: int = 0
    write_pos: int = 0
    ev_cursor: int = 0
    arrival: int = 0
    admitted_step: int = -1
    after_prefill: bool = False
    decoded_now: bool = False
    stalled_now: bool = False
    last_tok_end: float = -1.0           # wall time (us) the previous output token finished
    death: np.ndarray | None = None      # [S, max_pos] write_idx of eviction (Oracle only)

    @property
    def done(self) -> bool:
        return self.cursor >= len(self.plan)

    @property
    def left(self) -> int:
        return len(self.plan) - self.cursor

    def admission_need(self, P: int) -> int:
        first = self.plan[0][1] if self.plan else 0
        return (math.ceil(first / P) + math.ceil(self.meta.budget / P)) * self.S


def make_sessions(raw, order_seed: int, arrival_gap: int, with_death: bool):
    raw = list(raw)
    if order_seed:
        rng = np.random.default_rng(order_seed)
        raw = [raw[i] for i in rng.permutation(len(raw))]
    out = []
    for i, (m, ev) in enumerate(raw):
        S = m.n_layers * m.n_kv_heads
        s = Session(idx=i, meta=m, events=ev, plan=build_plan(m), S=S,
                    arrival=i * arrival_gap)
        if with_death:
            d = np.full((S, m.total_tokens + 2), 1 << 40, dtype=np.int64)
            st = ev[:, 3].astype(np.int64) * m.n_kv_heads + ev[:, 4]
            d[st, ev[:, 5]] = ev[:, 0]
            s.death = d
        out.append(s)
    return out


# ---------------------------------------------------------------------- metrics
@dataclass
class Metrics:
    steps: int = 0
    tokens: int = 0
    decode_tokens: int = 0
    compact_calls: int = 0
    pages_reclaimed: int = 0
    pages_selffreed: int = 0
    slots_moved: int = 0
    bytes_moved: int = 0
    t_compact_us: float = 0.0
    t_step_us: float = 0.0
    tpot_us: list = field(default_factory=list)
    concurrency: list = field(default_factory=list)
    frag: list = field(default_factory=list)
    admitted: int = 0
    completed: int = 0
    stalled: int = 0
    checks: int = 0
    check_max_err: float = 0.0
    deadlocked: bool = False

    def summary(self) -> dict:
        tpot = np.asarray(self.tpot_us) / 1e3 if self.tpot_us else np.array([np.nan])
        conc = np.asarray(self.concurrency, float) if self.concurrency else np.array([0.0])
        mk_s = self.t_step_us / 1e6
        return {
            "steps": self.steps,
            "tokens": self.tokens,
            "decode_tokens": self.decode_tokens,
            "compact_calls": self.compact_calls,
            "reclaimed_pages": self.pages_reclaimed,
            "selffreed_pages": self.pages_selffreed,
            "slots_moved": self.slots_moved,
            "mb_moved": self.bytes_moved / 2**20,
            "mb_moved_per_1k_tokens": (self.bytes_moved / 2**20) / max(1e-9, self.tokens / 1000),
            "compaction_pct_of_step": 100.0 * self.t_compact_us / max(1e-9, self.t_step_us),
            "tpot_mean_ms": float(np.nanmean(tpot)),
            "tpot_p95_ms": float(np.nanpercentile(tpot, 95)),
            "tpot_p99_ms": float(np.nanpercentile(tpot, 99)),
            "avg_concurrency": float(conc.mean()),
            "max_concurrency": int(conc.max()),
            "mean_frag": float(np.mean(self.frag)) if self.frag else 0.0,
            "makespan_s": mk_s,
            "throughput_tok_s": self.decode_tokens / max(1e-9, mk_s),
            "sessions_per_s": self.completed / max(1e-9, mk_s),
            "admitted": self.admitted,
            "completed": self.completed,
            "stalled_steps": self.stalled,
            "checks": self.checks,
            "check_max_err": self.check_max_err,
            "deadlocked": self.deadlocked,
        }


# ---------------------------------------------------------------------- driver
class Replay:
    def __init__(self, sessions, policy: Policy, pool_pages: int, page_size: int,
                 cost: CostModel, step_us, check_streams: int = 8,
                 max_idle_steps: int = 400, seed: int = 0):
        self.sessions = sessions
        self.policy = policy
        self.P = page_size
        self.pool = PagePool(pool_pages, page_size, HEAD_DIM)
        self.pool_pages = pool_pages
        self.cost = cost
        self.step_us = step_us
        self.check_streams = check_streams
        self.max_idle_steps = max_idle_steps
        self.m = Metrics()
        self.rng = np.random.default_rng(seed)
        self.policy.reset()

    # -- one step of every active session
    def _advance(self, active):
        free = self.pool.free_pages
        writes = []
        for s in active:
            if s.done:
                continue
            phase, n = s.plan[s.cursor]
            need = s.streams.growth(n)
            if need > free:
                self.m.stalled += 1
                s.stalled_now = True
                continue
            writes.append(s.streams.write(s.write_pos, n, defer=True))
            free = self.pool.free_pages
            s.write_pos += n
            s.cursor += 1
            self.m.tokens += n
            if phase == PHASE_DECODE:
                self.m.decode_tokens += 1
                s.decoded_now = True
            else:
                s.after_prefill = True
                s.last_tok_end = -1.0    # TPOT does not span a new turn's prefill
            self.m.pages_selffreed += self._apply_evictions(s)
            free = self.pool.free_pages
        if writes:
            # A prefill can write a page, have it emptied by its own SnapKV compression
            # and handed to the next session within this step, so the batch may hit a
            # slot twice. GPU index_put has no order for duplicates: keep the last write.
            flat = np.concatenate([w[0] for w in writes])
            tags = np.concatenate([w[1] for w in writes])
            _, last = np.unique(flat[::-1], return_index=True)
            keep = len(flat) - 1 - last
            self.pool.write(flat[keep], tags[keep])
        return len(writes)

    def _apply_evictions(self, s: Session) -> int:
        ev = s.events
        lo = s.ev_cursor
        if lo >= len(ev) or ev[lo, 0] >= s.write_pos:
            return 0
        hi = int(np.searchsorted(ev[:, 0], s.write_pos, side="left"))
        block = ev[lo:hi]
        s.ev_cursor = hi
        streams = block[:, 3].astype(np.int64) * s.meta.n_kv_heads + block[:, 4]
        return s.streams.evict(streams, block[:, 5].astype(np.int64))

    def _deficit(self, active, pending, step) -> int:
        need = sum(s.streams.growth(s.plan[s.cursor][1]) for s in active if not s.done)
        if pending and pending[0].arrival <= step + 1:
            need += pending[0].admission_need(self.P)
        return max(0, need - self.pool.free_pages)

    def _online_demand(self, active, pending, step):
        """Pages that work already present needs next. Reads no future: a running session
        counts as one more decode token, a stalled write has a known size, and only
        sessions that have arrived are in the queue."""
        run = [s for s in active if not s.done]
        growth = [sum(s.streams.growth(1) for s in run if not s.stalled_now)]
        growth += [s.streams.growth(s.plan[s.cursor][1]) for s in run if s.stalled_now]
        admit = []
        for s in pending[: self.policy.cfg.queue_k]:
            if s.arrival > step:
                break
            admit.append(s.admission_need(self.P))
        free_next = self.pool.free_pages + sum(s.streams.n_pages for s in active if s.done)
        return tuple(growth), tuple(admit), free_next

    def _candidates(self, active, step):
        parts = {k: [] for k in ("sess", "stream", "lp", "occ", "phys", "kmax", "touched",
                                 "after_prefill", "elapsed", "true_left", "selffree_in")}
        for si, s in enumerate(active):
            if self.policy.needs_demand and s.done:
                continue                         # its pages are released this step anyway
            st, lp, oc, ph, km = s.streams.candidates()
            if not len(st):
                continue
            n = len(st)
            parts["sess"].append(np.full(n, si)); parts["stream"].append(st)
            parts["lp"].append(lp); parts["occ"].append(oc); parts["phys"].append(ph)
            parts["kmax"].append(km); parts["touched"].append(self.pool.touched[ph])
            parts["after_prefill"].append(np.full(n, s.after_prefill))
            parts["elapsed"].append(np.full(n, s.cursor))
            parts["true_left"].append(np.full(n, s.left))
            if self.policy.needs_death:
                grid = ph[:, None] * self.P + np.arange(self.P)[None, :]
                pos = self.pool.slot_pos[grid]
                d = np.where(pos >= 0, s.death[st[:, None], np.maximum(pos, 0)], -1)
                parts["selffree_in"].append(d.max(1) - s.write_pos)
            else:
                parts["selffree_in"].append(np.full(n, 1 << 40))
        if not parts["occ"]:
            return None
        return {k: np.concatenate(v) for k, v in parts.items()}

    def _compact(self, active, pending, step) -> float:
        pol = self.policy
        if pol.never:
            return 0.0
        if pol.period and step % pol.period:
            return 0.0
        growth, admit, free_next = (), (), 0
        if pol.needs_demand:
            growth, admit, free_next = self._online_demand(active, pending, step)
            if sum(growth) + sum(admit) <= free_next:
                return 0.0
        cand = self._candidates(active, step)
        if cand is None:
            return 0.0
        live = int(sum(int(s.streams.live.sum()) for s in active))
        st = StepState(step=step, free_pages=self.pool.free_pages, total_pages=self.pool_pages,
                       page_size=self.P, cand=cand, live_slots=live,
                       bytes_per_slot=self.pool.bytes_per_slot,
                       step_time_us=self.step_us(len(active)),
                       deficit=self._deficit(active, pending, step) if pol.name == "Oracle" else 0,
                       growth_items=growth, admit_items=admit, free_next=free_next)
        pol.limit = None
        picks = np.asarray(pol.choose(st, self.cost), dtype=np.int64)
        if not len(picks):
            return 0.0

        # a stream's dead slots can absorb at most kmax whole pages
        key = cand["sess"][picks] * 4096 + cand["stream"][picks]
        rank = np.zeros(len(picks), dtype=np.int64)
        seen: dict = {}
        for i, k in enumerate(key.tolist()):
            rank[i] = seen.get(k, 0)
            seen[k] = rank[i] + 1
        picks = picks[rank < cand["kmax"][picks]]
        if pol.name == "Oracle":
            picks = picks[: st.deficit]
        if pol.limit is not None:
            picks = picks[: pol.limit]
        if not len(picks):
            return 0.0

        groups: dict = {}
        for i in picks.tolist():
            groups.setdefault((int(cand["sess"][i]), int(cand["stream"][i])), []).append(
                int(cand["lp"][i]))
        plans, srcs, dsts = [], [], []
        for (si, k), lps in groups.items():
            lps = np.asarray(lps, dtype=np.int64)
            src, dst, vphys = active[si].streams.plan_moves(k, lps)
            plans.append((si, k, lps, src, dst, vphys))
            srcs.append(src); dsts.append(dst)
        src = np.concatenate(srcs); dst = np.concatenate(dsts)
        t_us = self.pool.move(src, dst)
        freed = 0
        for si, k, lps, s_, d_, vp in plans:
            active[si].streams.apply_moves(k, lps, s_, d_, vp, step)
            freed += len(vp)

        self.m.compact_calls += 1
        self.m.pages_reclaimed += freed
        self.m.slots_moved += len(src)
        self.m.bytes_moved += len(src) * self.pool.bytes_per_slot

        # correctness: check a sample of the streams that were just compacted
        if self.check_streams:
            sample = list(groups)[:]
            self.rng.shuffle(sample)
            for si, k in sample[: self.check_streams]:
                r = active[si].streams.check([k], attention=True, seed=step)
                self.m.checks += 1
                self.m.check_max_err = max(self.m.check_max_err, r["max_abs_err"])
        return t_us

    def run(self, max_steps: int = 200_000) -> dict:
        pending = list(self.sessions)
        active: list[Session] = []
        step, idle, gid = 0, 0, 0
        while (pending or active) and step < max_steps:
            # --- admission (FIFO, closed loop on the real free list)
            free = self.pool.free_pages
            while pending and pending[0].arrival <= step:
                s = pending[0]
                need = s.admission_need(self.P)
                if need > free:
                    break
                pending.pop(0)
                free -= need
                s.streams = StreamSet(self.pool, gid, s.S, s.meta.total_tokens + 2)
                gid += s.S
                s.admitted_step = step
                active.append(s)
                self.m.admitted += 1
            if not active:
                step += 1
                continue

            for s in active:
                s.after_prefill = False
                s.decoded_now = False
                s.stalled_now = False
            tok_before = self.m.tokens
            self._advance(active)
            t_copy = self._compact(active, pending, step)
            t_step = self.step_us(len(active)) + t_copy
            t_end = self.m.t_step_us + t_step

            # TPOT: wall time between consecutive output tokens of a session within a
            # turn, so stalls and compaction both count against latency
            for s in active:
                if s.decoded_now:
                    if s.last_tok_end >= 0:
                        self.m.tpot_us.append(t_end - s.last_tok_end)
                    s.last_tok_end = t_end

            used = sum(s.streams.n_pages for s in active)
            ideal = sum(s.streams.ideal_pages() for s in active)
            self.m.frag.append(1.0 - ideal / used if used else 0.0)
            self.m.concurrency.append(len(active))
            self.m.steps += 1
            self.m.t_step_us += t_step
            self.m.t_compact_us += t_copy

            if self.m.tokens == tok_before:
                idle += 1
                if idle >= self.max_idle_steps:
                    self.m.deadlocked = True
                    break
            else:
                idle = 0

            still = []
            for s in active:
                if s.done:
                    s.streams.release_all()
                    s.streams = None
                    s.death = None
                    self.m.completed += 1
                else:
                    still.append(s)
            active = still
            step += 1

        assert self.pool.free_pages + sum(s.streams.n_pages for s in active) == self.pool_pages, \
            "page leak"
        return self.m.summary()


# ---------------------------------------------------------------------- runner helpers
def load_all(scenario: str):
    return [(m, ev["events"]) for m, ev in iter_sessions(scenario)]


def run_cell(raw, policy: Policy, pool_pages: int, page_size: int, order_seed: int = 0,
             arrival_gap: int = 0, max_steps: int = 200_000, check_streams: int = 8) -> dict:
    sess = make_sessions(raw, order_seed, arrival_gap, with_death=policy.needs_death)
    r = Replay(sess, policy, pool_pages, page_size, load_cost(page_size), load_step_model(),
               check_streams=check_streams, seed=order_seed)
    t0 = time.time()
    out = r.run(max_steps)
    out["wall_s"] = round(time.time() - t0, 1)
    del r
    torch.cuda.empty_cache()
    return out


def prior_units(raw) -> float:
    """Mean session length in plan units, measured on the dev split only."""
    return float(np.mean([len(build_plan(m)) for m, _ in raw]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="s-agent")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--pool-x", type=float, default=1.3, help="pool size / minimum footprint")
    ap.add_argument("--policy", default="Ours")
    ap.add_argument("--arrival-gap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raw = load_all(a.scenario)
    dev, test = split_sessions(raw)
    pages = int(a.pool_x * footprint_pages(test, a.page_size))
    pol = build_policy(a.policy, cfg=OursConfig(prior_units=prior_units(dev)))
    print(run_cell(test, pol, pages, a.page_size, a.seed, a.arrival_gap))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------- shared by runners
TUNED = RESULTS / "tune" / "tuned.json"


def tuned() -> dict:
    return json.loads(TUNED.read_text())


def make_policy(spec: str, tune: dict | None = None, **ours_over) -> Policy:
    """Policy from a spec string. 'Periodic (best)', 'Threshold (best)' and 'Ours' use the
    dev-split tuning result; 'Ours' also takes OursConfig overrides."""
    tune = tune or {}
    if spec == "Periodic (best)":
        return build_policy("Periodic", T=tune["periodic_T"])
    if spec == "Threshold (best)":
        return build_policy("Threshold", theta=tune["threshold_theta"])
    if spec.startswith("Periodic (T="):
        return build_policy("Periodic", T=int(spec.split("=")[1].rstrip(")")))
    if spec.startswith("Threshold (θ="):
        return build_policy("Threshold", theta=float(spec.split("=")[1].rstrip(")")))
    if spec == "Ours":
        kw = dict(tune.get("ours", {}))
        kw.update(ours_over)
        enabled = kw.pop("enabled", None)
        cfg = OursConfig(**kw)
        if enabled:
            cfg.enabled.update(enabled)
        return build_policy("Ours", cfg=cfg)
    if spec == "Ours-v2":
        kw = dict(tune.get("ours_v2", {}))
        kw.update(ours_over)
        enabled = kw.pop("enabled", None)
        cfg = OursV2Config(**kw)
        if enabled:
            cfg.enabled.update(enabled)
        return build_policy("Ours-v2", cfg=cfg)
    return build_policy(spec)


def append_row(path, row: dict) -> None:
    """Append one result row; if the row brings new columns, rewrite with the union header."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = pd.DataFrame([row])
    if os.path.exists(path):
        cols = list(pd.read_csv(path, nrows=0).columns)
        if set(new.columns) - set(cols):
            pd.concat([pd.read_csv(path), new], ignore_index=True).to_csv(path, index=False)
            return
        new = new.reindex(columns=cols)
    new.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done_keys(path, cols) -> set:
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    return {tuple(str(v) for v in r) for r in df[cols].itertuples(index=False)}
