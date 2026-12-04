"""GPU page pool with per-(request, layer, kv_head) page tables.

Shared by the E4-E6 replay (`replay.py`) and the E3 correctness tests (`verify.py`).

Layout
------
* `PagePool.data` is one fp16 tensor `[num_pages * page_size, 2, head_dim]` on the GPU:
  every slot holds the K and V vector of one token of one (layer, kv_head) stream.
  `PagePool.tag` holds, per slot, the id of the token stored there, so a check can
  verify that every live token sits exactly where the page table says it does.
* The free list is a real stack of physical page ids. A page is allocated when a stream
  needs room and returned only when it holds no live token.
* `StreamSet` is one request: S streams, each with its own page table
  (`ptab[stream, logical_page] -> physical page`) and a position -> slot map.
  Allocation is append-only: a new token always goes to the tail page of its stream.

Compaction moves the live tokens of chosen victim pages into dead slots of *other*
pages of the same stream and frees the victims. Attention does not depend on the
physical order of keys (RoPE has already been applied to K), so tokens need not stay in
logical order. Victims never include the tail page, which is the append target, and the
tail page's unwritten region is never used as a destination. A stream can lose k pages
this way exactly when its dead slots number at least k*P (`kmax` in `candidates`).
"""
from __future__ import annotations

import numpy as np
import torch

DEV = "cuda"
MAXPOS = 1 << 15          # tag = global_stream_id * MAXPOS + position
NEG = -(1 << 40)


def token_values(tags: torch.Tensor, head_dim: int, dtype=torch.float16) -> torch.Tensor:
    """Deterministic synthetic K/V content of a token, [n, 2, head_dim].

    The replay only needs every token to carry a recognisable, reproducible payload;
    real model K/V are used in the end-to-end test in verify.py.
    """
    t = (tags % 1_000_003).to(torch.float32)[:, None, None]
    j = torch.arange(2 * head_dim, device=tags.device, dtype=torch.float32).view(1, 2, head_dim)
    return torch.sin(t * 1e-3 + j * 0.37 + (t % 977) * 0.013).to(dtype)


class PagePool:
    def __init__(self, num_pages: int, page_size: int, head_dim: int,
                 device: str = DEV, dtype=torch.float16):
        self.N, self.P, self.D = int(num_pages), int(page_size), int(head_dim)
        self.device = device
        self.data = torch.zeros(self.N * self.P, 2, self.D, dtype=dtype, device=device)
        self.tag = torch.full((self.N * self.P,), -1, dtype=torch.int64, device=device)
        self.bytes_per_slot = 2 * self.D * self.data.element_size()
        self._free = np.arange(self.N - 1, -1, -1, dtype=np.int64)   # stack, top at the end
        self._nfree = self.N
        # CPU mirror of slot contents and page ownership
        self.slot_pos = np.full(self.N * self.P, -1, dtype=np.int64)   # position, -1 = dead/empty
        self.page_owner = np.full(self.N, -1, dtype=np.int64)          # global stream id
        self.page_lp = np.full(self.N, -1, dtype=np.int64)             # logical page in its stream
        self.touched = np.full(self.N, NEG, dtype=np.int64)            # step data was last moved in

    @property
    def free_pages(self) -> int:
        return self._nfree

    def alloc(self, k: int) -> np.ndarray:
        if k > self._nfree:
            raise MemoryError(f"pool exhausted: want {k}, have {self._nfree}")
        ids = self._free[self._nfree - k:self._nfree].copy()
        self._nfree -= k
        return ids

    def release(self, ids) -> None:
        ids = np.asarray(ids, dtype=np.int64)
        k = len(ids)
        if k == 0:
            return
        assert (self.page_owner[ids] >= 0).all(), "double free"
        self._free[self._nfree:self._nfree + k] = ids
        self._nfree += k
        self.page_owner[ids] = -1
        self.page_lp[ids] = -1
        self.touched[ids] = NEG

    def write(self, flat: np.ndarray, tags: np.ndarray, values: torch.Tensor | None = None):
        if len(flat) == 0:
            return
        f = torch.from_numpy(flat).to(self.device)
        t = torch.from_numpy(tags).to(self.device)
        self.data[f] = token_values(t, self.D, self.data.dtype) if values is None else values
        self.tag[f] = t

    def move(self, src: np.ndarray, dst: np.ndarray) -> float:
        """One batched copy of slots src -> dst on the GPU. Returns measured microseconds.

        src and dst must be disjoint (they are: victims are never destinations)."""
        if len(src) == 0:
            return 0.0
        s = torch.from_numpy(src).to(self.device)
        d = torch.from_numpy(dst).to(self.device)
        t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
        t0.record()
        self.data.index_copy_(0, d, self.data.index_select(0, s))
        self.tag.index_copy_(0, d, self.tag.index_select(0, s))
        t1.record()
        torch.cuda.synchronize()
        return t0.elapsed_time(t1) * 1e3


class StreamSet:
    """All (layer, kv_head) streams of one request, mapped onto a shared PagePool."""

    def __init__(self, pool: PagePool, gid0: int, n_streams: int, max_pos: int):
        assert max_pos <= MAXPOS
        self.pool, self.gid0, self.S, self.P = pool, int(gid0), int(n_streams), pool.P
        cap = max_pos // self.P + 4
        self.ptab = np.full((self.S, cap), -1, dtype=np.int64)
        self.occ = np.zeros((self.S, cap), dtype=np.int64)
        self.npg = np.zeros(self.S, dtype=np.int64)       # logical pages ever opened
        self.tail_off = np.zeros(self.S, dtype=np.int64)  # next append offset in page npg-1
        self.pos_flat = np.full((self.S, max_pos), -1, dtype=np.int64)
        self.live = np.zeros(self.S, dtype=np.int64)
        self.n_pages = 0
        self._sidx = np.arange(self.S)

    # ------------------------------------------------------------ helpers
    def tags_of(self, streams: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return (self.gid0 + streams.astype(np.int64)) * MAXPOS + positions.astype(np.int64)

    def _tail_exists(self) -> np.ndarray:
        last = np.maximum(self.npg - 1, 0)
        return (self.npg > 0) & (self.ptab[self._sidx, last] >= 0)

    def _tail_room(self) -> np.ndarray:
        return np.where(self._tail_exists() & (self.tail_off < self.P), self.P - self.tail_off, 0)

    # ------------------------------------------------------------ accounting
    def growth(self, n: int) -> int:
        """Pages a write of n tokens to every stream would newly allocate."""
        if n <= 0:
            return 0
        rest = np.maximum(0, n - self._tail_room())
        return int(((rest + self.P - 1) // self.P).sum())

    def ideal_pages(self) -> int:
        return int(((self.live + self.P - 1) // self.P).sum())

    # ------------------------------------------------------------ mutation
    def write(self, start: int, n: int, values=None, defer: bool = False):
        """Write positions [start, start+n) to every stream. values: [S, n, 2, D] or None.

        With defer=True the GPU write is not issued; (flat_slots, tags) are returned so
        the caller can batch the writes of many requests into one launch."""
        P = self.P
        room = self._tail_room()
        rest = np.maximum(0, n - room)
        k_new = (rest + P - 1) // P
        k_tot = int(k_new.sum())
        ids = self.pool.alloc(k_tot) if k_tot else np.zeros(0, dtype=np.int64)
        need_cap = int((self.npg + k_new).max())
        if need_cap > self.ptab.shape[1]:
            pad = need_cap - self.ptab.shape[1]
            self.ptab = np.pad(self.ptab, ((0, 0), (0, pad)), constant_values=-1)
            self.occ = np.pad(self.occ, ((0, 0), (0, pad)))
        flats = np.empty((self.S, n), dtype=np.int64)
        cur = 0
        for s in range(self.S):
            take = int(min(room[s], n))
            if take:
                lp = int(self.npg[s] - 1)
                off = int(self.tail_off[s])
                flats[s, :take] = self.ptab[s, lp] * P + np.arange(off, off + take)
                self.occ[s, lp] += take
                self.tail_off[s] = off + take
            k = int(k_new[s])
            if k:
                my = ids[cur:cur + k]
                cur += k
                lp0 = int(self.npg[s])
                lps = np.arange(lp0, lp0 + k)
                self.ptab[s, lps] = my
                self.pool.page_owner[my] = self.gid0 + s
                self.pool.page_lp[my] = lps
                left = n - take
                flats[s, take:] = (my[:, None] * P + np.arange(P)[None, :]).ravel()[:left]
                last_fill = left - (k - 1) * P
                self.occ[s, lps] = P
                self.occ[s, lps[-1]] = last_fill
                self.npg[s] = lp0 + k
                self.tail_off[s] = last_fill
        self.n_pages += k_tot
        pos = np.arange(start, start + n, dtype=np.int64)
        self.pos_flat[:, start:start + n] = flats
        flat = flats.ravel()
        posr = np.tile(pos, self.S)
        self.pool.slot_pos[flat] = posr
        self.live += n
        tags = self.tags_of(np.repeat(self._sidx, n), posr)
        if defer:
            return flat, tags
        vals = None if values is None else values.reshape(-1, *values.shape[2:])
        self.pool.write(flat, tags, vals)
        return None

    def evict(self, streams: np.ndarray, positions: np.ndarray) -> int:
        """Evict tokens; returns the number of pages that emptied and went back."""
        if positions.size == 0:
            return 0
        flat = self.pos_flat[streams, positions]
        ok = flat >= 0
        if not ok.any():
            return 0
        streams, positions, flat = streams[ok], positions[ok], flat[ok]
        self.pos_flat[streams, positions] = -1
        self.pool.slot_pos[flat] = -1
        page = flat // self.P
        lp = self.pool.page_lp[page]
        np.subtract.at(self.occ, (streams, lp), 1)
        np.subtract.at(self.live, streams, 1)
        up = np.unique(page)
        us = self.pool.page_owner[up] - self.gid0
        ul = self.pool.page_lp[up]
        empty = self.occ[us, ul] == 0
        if empty.any():
            self.ptab[us[empty], ul[empty]] = -1
            self.pool.release(up[empty])
            self.n_pages -= int(empty.sum())
        return int(empty.sum())

    def release_all(self) -> None:
        live = self.pos_flat >= 0
        self.pool.slot_pos[self.pos_flat[live]] = -1
        self.pos_flat[live] = -1
        self.pool.release(self.ptab[self.ptab >= 0])
        self.ptab[:] = -1
        self.occ[:] = 0
        self.live[:] = 0
        self.n_pages = 0

    # ------------------------------------------------------------ compaction
    def candidates(self):
        """Pages compaction could empty: existing non-tail pages with a dead slot, in
        streams whose dead slots can absorb at least one whole page.

        Returns (stream, lp, occ, phys, kmax_of_stream) arrays."""
        P = self.P
        w = int(self.npg.max()) if self.S else 0
        if w == 0:
            e = np.zeros(0, dtype=np.int64)
            return e, e, e, e, e
        pt, oc = self.ptab[:, :w], self.occ[:, :w]
        exists = pt >= 0
        tail = np.arange(w)[None, :] == (self.npg - 1)[:, None]
        holes = np.where(exists & ~tail, P - oc, 0).sum(1)
        last = np.maximum(self.npg - 1, 0)
        holes += np.where(self._tail_exists(), self.tail_off - self.occ[self._sidx, last], 0)
        kmax = holes // P
        mask = exists & ~tail & (oc < P) & (kmax[:, None] > 0)
        s_idx, lp_idx = np.nonzero(mask)
        return s_idx, lp_idx, oc[s_idx, lp_idx], pt[s_idx, lp_idx], kmax[s_idx]

    def plan_moves(self, s: int, victim_lps: np.ndarray):
        """Source and destination slots that empty `victim_lps` of stream s."""
        P = self.P
        ar = np.arange(P)
        vphys = self.ptab[s, victim_lps]
        assert (vphys >= 0).all() and int(self.npg[s] - 1) not in set(victim_lps.tolist())
        vgrid = (vphys[:, None] * P + ar[None, :]).ravel()
        src = vgrid[self.pool.slot_pos[vgrid] >= 0]
        n_lp = int(self.npg[s])
        lps = np.flatnonzero(self.ptab[s, :n_lp] >= 0)
        lps = lps[~np.isin(lps, victim_lps)]
        lps = lps[np.argsort(-self.occ[s, lps], kind="stable")]   # fill the fullest pages first
        grid = self.ptab[s, lps][:, None] * P + ar[None, :]
        dead = self.pool.slot_pos[grid] < 0
        is_tail = lps == n_lp - 1
        if is_tail.any():
            dead[is_tail] &= ar[None, :] < self.tail_off[s]
        dst = grid[dead][: len(src)]
        if len(dst) < len(src):
            raise RuntimeError(f"stream {s}: {len(src)} live slots but only {len(dst)} holes")
        return src, dst, vphys

    def apply_moves(self, s: int, victim_lps, src, dst, vphys, step: int) -> None:
        pos = self.pool.slot_pos[src]
        self.pool.slot_pos[dst] = pos
        self.pool.slot_pos[src] = -1
        self.pos_flat[s, pos] = dst
        dpage = dst // self.P
        np.add.at(self.occ[s], self.pool.page_lp[dpage], 1)
        self.occ[s, victim_lps] = 0
        self.ptab[s, victim_lps] = -1
        self.pool.release(vphys)
        self.n_pages -= len(vphys)
        self.pool.touched[np.unique(dpage)] = step

    # ------------------------------------------------------------ checks
    def gather(self, s: int, order: str = "physical") -> tuple[torch.Tensor, np.ndarray]:
        """Live K/V of stream s read through the page table. Returns ([n, 2, D], positions)."""
        pos = np.flatnonzero(self.pos_flat[s] >= 0)
        flat = self.pos_flat[s, pos]
        if order == "physical":
            o = np.argsort(flat, kind="stable")
            pos, flat = pos[o], flat[o]
        return self.pool.data[torch.from_numpy(flat).to(self.pool.device)], pos

    def check(self, streams=None, attention: bool = True, seed: int = 0) -> dict:
        """Page-table invariants, bit-exact payloads, and paged-attention equivalence."""
        pool, P = self.pool, self.P
        streams = range(self.S) if streams is None else streams
        g = torch.Generator(device=pool.device).manual_seed(seed)
        max_err, n_checked = 0.0, 0
        for s in streams:
            gid = self.gid0 + s
            lps = np.flatnonzero(self.ptab[s] >= 0)
            phys = self.ptab[s, lps]
            assert len(np.unique(phys)) == len(phys), "duplicate page mapping"
            assert (pool.page_owner[phys] == gid).all(), "page table points at a foreign/free page"
            assert (pool.page_lp[phys] == lps).all(), "page/logical-page mismatch"
            live_cnt = (pool.slot_pos[(phys[:, None] * P + np.arange(P)).ravel()]
                        .reshape(-1, P) >= 0).sum(1)
            assert (live_cnt == self.occ[s, lps]).all(), "occupancy out of sync"
            assert (live_cnt > 0).all(), "empty page still mapped"
            pos = np.flatnonzero(self.pos_flat[s] >= 0)
            assert len(pos) == self.live[s], "live count out of sync"
            flat = self.pos_flat[s, pos]
            assert (pool.slot_pos[flat] == pos).all(), "slot map out of sync"
            assert np.isin(flat // P, phys).all(), "live token outside the page table"
            n_checked += 1
            if not len(pos):
                continue
            tags = self.tags_of(np.full(len(pos), s), pos)
            got_tag = pool.tag[torch.from_numpy(flat).to(pool.device)].cpu().numpy()
            assert (got_tag == tags).all(), "token is not where the page table says"
            if attention:
                # paged attention (physical order, through the page table) against a
                # dense reference built from the same kept tokens in logical order
                kv, _ = self.gather(s, "physical")
                ref = token_values(torch.from_numpy(tags).to(pool.device), pool.D, pool.data.dtype)
                q = torch.randn(1, pool.D, device=pool.device, generator=g)

                def attn(x):
                    w = torch.softmax(q @ x[:, 0].float().T * pool.D ** -0.5, -1)
                    return w @ x[:, 1].float()
                max_err = max(max_err, (attn(kv) - attn(ref)).abs().max().item())
        return {"max_abs_err": max_err, "streams_checked": n_checked}
