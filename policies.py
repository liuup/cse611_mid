"""Compaction policies: the baselines and ours (`OursV2`).

A policy sees the pool state at a decision point and returns which victim pages to
empty. Eviction is exogenous and shared by all policies, so any difference in the
results comes from the policy alone. Only `Oracle` may look at the future.

Contract
--------
`StepState.cand` describes every page compaction could empty right now (see
`page_pool.StreamSet.candidates`): arrays `sess, stream, lp, occ, phys, kmax,
after_prefill, true_left, selffree_in`. A policy returns indices into those
arrays, in priority order. The driver then keeps, per stream, only the first `kmax`
picks (a stream's dead slots can absorb at most `kmax` whole pages), moves the live
tokens of the kept victims into holes of the same stream in one batched GPU copy, and
returns the victims to the free list.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StepState:
    step: int
    free_pages: int
    total_pages: int
    page_size: int
    cand: dict                      # name -> np.ndarray, all of equal length
    deficit: int = 0                # pages the next step needs beyond the free list
    # Online demand (Ours-v2). Page counts in service order, known without any lookahead.
    growth_items: tuple = ()        # running decodes (one token each), then each stalled write
    admit_items: tuple = ()         # arrived, queued sessions in FIFO order
    free_next: int = 0              # free pages once sessions that just finished are released

    @property
    def n(self) -> int:
        return len(self.cand["occ"])


def fewest_moves(st: StepState, idx: np.ndarray | None = None) -> np.ndarray:
    """Candidate indices ordered by live tokens to move (ties: stable)."""
    idx = np.arange(st.n) if idx is None else idx
    return idx[np.argsort(st.cand["occ"][idx], kind="stable")]


class Policy:
    name = "base"
    never = False      # True: this policy never compacts (lets the driver skip work)
    period = 0         # >0: this policy only acts every `period` steps
    needs_death = False    # True: candidates carry the true self-free time
    needs_demand = False   # True: the driver fills the online demand fields
    limit = None           # max pages to free this call (None: all picks)

    def reset(self):
        pass

    def choose(self, st: StepState) -> np.ndarray:
        return np.zeros(0, dtype=np.int64)


# ------------------------------------------------------------------ baselines
class Never(Policy):
    name = "Never"
    never = True


class EveryStep(Policy):
    """Compact whenever anything could be freed."""
    name = "Every-step"

    def choose(self, st):
        return fewest_moves(st)


class Periodic(Policy):
    def __init__(self, T: int):
        self.T = T
        self.period = T
        self.name = f"Periodic (T={T})"

    def choose(self, st):
        if st.step % self.T:
            return np.zeros(0, dtype=np.int64)
        return fewest_moves(st)


class Threshold(Policy):
    """Empty pages whose occupancy has dropped below theta."""

    def __init__(self, theta: float):
        self.theta = theta
        self.name = f"Threshold (θ={theta})"

    def choose(self, st):
        idx = np.flatnonzero(st.cand["occ"] < self.theta * st.page_size)
        return fewest_moves(st, idx)


class EagerPerTurn(Policy):
    """DiffKV-style: fully compact a session right after its prefill compression."""
    name = "Eager-per-turn"

    def choose(self, st):
        return fewest_moves(st, np.flatnonzero(st.cand["after_prefill"]))


class Oracle(Policy):
    """Future-aware reference: compact lazily, exactly as much as the next step needs.

    It knows (i) the exact page deficit of the next step, (ii) when every page would
    empty on its own because all its live tokens are about to be evicted, and (iii) when
    every session ends. It never moves a page that frees itself, or belongs to a session
    that finishes, within `lookahead` units, and stops once the deficit is covered.
    """
    name = "Oracle"
    needs_death = True

    def __init__(self, lookahead: int = 32):
        self.lookahead = lookahead

    def choose(self, st):
        if st.deficit <= 0:
            return np.zeros(0, dtype=np.int64)
        c = st.cand
        ok = (c["selffree_in"] > self.lookahead) & (c["true_left"] > self.lookahead)
        idx = fewest_moves(st, np.flatnonzero(ok))
        if not len(idx):
            idx = fewest_moves(st)
        # The driver drops picks beyond kmax per stream; over-select so the kept set
        # still covers the deficit, then let the driver stop at the deficit.
        return idx


# ------------------------------------------------------------------ ours
@dataclass
class OursV2Config:
    queue_k: int = 16           # queued sessions whose admission we plan for
    reserve_frac: float = 0.02  # extra free pages (fraction of the pool) when we do compact
    enabled: dict = field(default_factory=lambda: {
        "admit_demand": True, "growth_demand": True, "sizing": True,
        "victim_selection": True,
    })


class OursV2(Policy):
    """Demand-driven compaction. Online: uses the pool state and arrived work only.

    1 admit_demand     when: queued sessions need pages to be admitted
    2 growth_demand    when: running or stalled sessions need pages to write
    3 sizing           how much: stop once the shortfall (+ reserve) is covered
    4 victim_selection which: fewest live tokens first

    Demands are served in order (decodes, stalled writes, queue). Only the longest prefix
    that free + reclaimable pages can satisfy counts, so nothing is moved for a request
    that could not proceed anyway.
    """
    name = "Ours-v2"
    needs_demand = True

    def __init__(self, cfg: OursV2Config | None = None):
        self.cfg = cfg or OursV2Config()

    def reset(self):
        self.limit = None

    def shortfall(self, st: StepState, reclaimable: int) -> int:
        on, items = self.cfg.enabled, []
        if on["growth_demand"]:
            items += list(st.growth_items)
        if on["admit_demand"]:
            items += list(st.admit_items[: self.cfg.queue_k])
        target, cum = 0, 0
        for need in items:
            cum += need
            if cum > st.free_next + reclaimable:
                break
            target = cum
        return max(0, target - st.free_next)

    def choose(self, st):
        cfg, on, c = self.cfg, self.cfg.enabled, st.cand
        none = np.zeros(0, dtype=np.int64)
        if st.n == 0:
            return none
        # at most kmax pages of each stream can be emptied
        _, first, cnt = np.unique(c["sess"] * 4096 + c["stream"], return_index=True,
                                  return_counts=True)
        need = self.shortfall(st, int(np.minimum(c["kmax"][first], cnt).sum()))
        if need <= 0:
            return none
        self.limit = (need + int(cfg.reserve_frac * st.total_pages)) if on["sizing"] else None
        return fewest_moves(st) if on["victim_selection"] else np.arange(st.n)


def build(name: str, **kw) -> Policy:
    """Factory used by the replay driver and the runners."""
    if name == "Never":
        return Never()
    if name == "Every-step":
        return EveryStep()
    if name.startswith("Periodic"):
        return Periodic(kw.get("T", 32))
    if name.startswith("Threshold"):
        return Threshold(kw.get("theta", 0.5))
    if name == "Eager-per-turn":
        return EagerPerTurn()
    if name == "Oracle":
        return Oracle()
    if name == "Ours-v2":
        return OursV2(kw.get("cfg"))
    raise ValueError(name)
