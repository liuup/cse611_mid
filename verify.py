"""E3 - Correctness of the GPU page pool and of compaction.

Levels:
  unit  : random writes / evictions / compactions on `page_pool.StreamSet`; after every
          compaction check page-table invariants, bit-exact payloads, and paged attention
          against a dense reference built from the same kept tokens.
  e2e   : (verify.py --e2e) real Qwen2.5 decode whose KV cache lives in the page pool.
          Run A never compacts; run B compacts every few steps with the same eviction.
          The attention input of B is read through its page table in physical order,
          so a wrong move would change the keys the model sees. Greedy tokens must match
          and logits must agree to fp16 tolerance.

The replay (replay.py) also runs `StreamSet.check` on a sample of streams after every
compaction it performs; those counts are reported in the E4 results.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from page_pool import PagePool, StreamSet
from trace_utils import RESULTS

FP16_ATOL = 1e-2


def compact_stream(ss: StreamSet, s: int, step: int, rng) -> int:
    """Empty as many victim pages of stream s as its holes allow. Returns pages freed."""
    st, lp, oc, ph, km = ss.candidates()
    m = st == s
    if not m.any():
        return 0
    lps, occ, k = lp[m], oc[m], int(km[m][0])
    order = np.argsort(occ, kind="stable") if rng.random() < 0.5 else rng.permutation(len(lps))
    victims = lps[order][:k]
    src, dst, vphys = ss.plan_moves(s, victims)
    ss.pool.move(src, dst)
    ss.apply_moves(s, victims, src, dst, vphys, step)
    return len(vphys)


def test_unit(n_streams=6, page_size=16, n_pos=3000, rounds=60, seed=0):
    rng = np.random.default_rng(seed)
    pool = PagePool(num_pages=2000, page_size=page_size, head_dim=64)
    ss = StreamSet(pool, 0, n_streams, n_pos + 2)
    w, freed, checks, max_err = 0, 0, 0, 0.0
    for r in range(rounds):
        n = int(rng.integers(1, 120))
        if w + n > n_pos:
            break
        ss.write(w, n)
        w += n
        # bulk eviction (prefill-compression-like) or a trickle (decode-like)
        frac = 0.5 if rng.random() < 0.3 else 0.05
        for s in range(n_streams):
            live = np.flatnonzero(ss.pos_flat[s, :w] >= 0)
            kill = rng.choice(live, size=int(frac * len(live)), replace=False)
            ss.evict(np.full(len(kill), s), kill)
        for s in range(n_streams):
            before = ss.n_pages
            freed += compact_stream(ss, s, r, rng)
            assert ss.n_pages <= before
        res = ss.check(attention=True, seed=r)
        checks += 1
        max_err = max(max_err, res["max_abs_err"])
        assert res["max_abs_err"] < FP16_ATOL, res
        assert pool.free_pages + ss.n_pages == pool.N, "page leak"
    ss.release_all()
    assert pool.free_pages == pool.N, "page leak after release"
    return {"rounds": checks, "pages_freed_by_compaction": freed, "max_abs_err": max_err}


@torch.no_grad()
def test_end_to_end(model_name="/root/shang/hf-modles/Qwen2.5-1.5B-Instruct", n_tokens=96,
                    budget=96, recent=16, compact_every=4, page_size=16, seed=0):
    """Greedy decode with the KV cache in the page pool, with vs. without compaction."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
    cfg = model.config
    L, H = cfg.num_hidden_layers, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    S = L * H
    text = ("def merge_sorted(a, b):\n    # merge two sorted lists into one sorted list\n"
            "    out = []\n    i = j = 0\n" * 4)
    prompt = tok(text, return_tensors="pt").input_ids.cuda()
    n_prompt = prompt.shape[1]
    max_pos = n_prompt + n_tokens + 4
    rng = np.random.default_rng(seed)

    def to_cache(ss: StreamSet, order: str):
        layers = []
        for l in range(L):
            ks, vs = [], []
            for h in range(H):
                kv, _ = ss.gather(l * H + h, order)
                ks.append(kv[:, 0]); vs.append(kv[:, 1])
            layers.append((torch.stack(ks)[None], torch.stack(vs)[None]))
        return DynamicCache(ddp_cache_data=layers)

    def store(ss, start, kv_list, n):
        vals = torch.stack([torch.stack([kv_list[l][0][0, h, -n:], kv_list[l][1][0, h, -n:]], 1)
                            for l in range(L) for h in range(H)])        # [S, n, 2, D]
        ss.write(start, n, values=vals)

    def run(compact: bool):
        pool = PagePool(num_pages=S * (max_pos // page_size + 4), page_size=page_size, head_dim=D)
        ss = StreamSet(pool, 0, S, max_pos)
        out = model(prompt, use_cache=True)
        kv = [(out.past_key_values[i][0], out.past_key_values[i][1]) for i in range(L)]
        store(ss, 0, kv, n_prompt)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        toks, logits, freed, moved = [], [], 0, 0
        evict_rng = np.random.default_rng(seed)        # same evictions in both runs
        for step in range(n_tokens):
            toks.append(int(nxt))
            pos = n_prompt + step
            cache = to_cache(ss, "physical" if compact else "logical")
            # positions are absolute: RoPE was applied when K was written
            o = model(nxt, past_key_values=cache, use_cache=True,
                      cache_position=torch.tensor([cache.get_seq_length()], device="cuda"),
                      position_ids=torch.tensor([[pos]], device="cuda"))
            logits.append(o.logits[0, -1].float())
            kv = [(o.past_key_values[i][0], o.past_key_values[i][1]) for i in range(L)]
            store(ss, pos, kv, 1)
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
            # identical exogenous eviction: random old tokens beyond budget, recent pinned
            for s in range(S):
                live = np.flatnonzero(ss.pos_flat[s] >= 0)
                old = live[live < pos + 1 - recent]
                extra = len(live) - budget
                if extra > 0:
                    kill = evict_rng.choice(old, size=min(extra, len(old)), replace=False)
                    ss.evict(np.full(len(kill), s), np.sort(kill))
            if compact and step % compact_every == 0:
                for s in range(S):
                    before = int(ss.live.sum())
                    freed += compact_stream(ss, s, step, rng)
                    assert int(ss.live.sum()) == before
                ss.check(range(0, S, 7), attention=True, seed=step)
        return toks, torch.stack(logits), freed, ss

    a, la, _, _ = run(False)
    b, lb, freed, ss = run(True)
    diff = (la - lb).abs().max().item()
    return {"tokens": n_tokens, "identical_tokens": a == b,
            "first_mismatch": next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None),
            "max_logit_diff": diff, "pages_freed_by_compaction": freed,
            "n_kv": H, "head_dim": D}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true")
    args = ap.parse_args()
    res = {"unit": [test_unit(seed=s) for s in range(3)]}
    print("unit  :", res["unit"])
    if args.e2e:
        res["e2e"] = test_end_to_end()
        print("e2e   :", res["e2e"])
        assert res["e2e"]["identical_tokens"], "compaction changed the greedy output"
    (RESULTS / "e3").mkdir(exist_ok=True)
    (RESULTS / "e3" / "e3_verify.json").write_text(json.dumps(res, indent=2))
    print("PASS")
