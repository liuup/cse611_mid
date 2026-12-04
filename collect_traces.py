"""E0 - Trace collection.

Runs Qwen2.5-1.5B once over agent sessions and records every eviction decision.
All compaction policies later replay these traces, so the model runs exactly once
and eviction is held fixed (the lossless-compaction premise of the study).

Scenarios
  S-agent : multi-turn session; each turn prefills new content (tool observation or
            user message), runs SnapKV compression at the end of the turn, then
            decodes the assistant reply one token at a time under H2O eviction.
  S-single: the whole trajectory collapsed into one long prompt (prefill + SnapKV),
            then a single decode phase under H2O.

Output per session: traces/<scenario>/<session_id>/{meta.json, evict.npz}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import attention_impl
from trace_utils import TRACES, SessionMeta, save_session

PHASE_PREFILL = 0
PHASE_DECODE = 1


# ------------------------------------------------------------------ data loading
def load_agent_sessions(n: int, model_name: str, max_seq: int, seed: int):
    """Return a list of (session_id, [(kind, tokens)]) where kind in {'prefill','decode'}."""
    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=200)

    sessions = []
    for ex in ds:
        if len(sessions) >= n:
            break
        try:
            msgs = json.loads(ex["messages"])
        except Exception:
            continue
        # Tokenise each message once and rebuild the ChatML framing around it.
        # Rendering the whole prefix per message is O(n^2) in messages and dominates
        # dataset loading for long trajectories.
        chunks = []
        for m in msgs:
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") if isinstance(p, dict) else str(p)
                                  for p in content)
            content = content or ""
            body = tok(content, add_special_tokens=False)["input_ids"]
            chunks.append(body)
        if sum(len(c) for c in chunks) < 512:
            continue

        # S-agent: non-assistant messages are prefilled, assistant messages are decoded
        turns = []
        for m, chunk in zip(msgs, chunks):
            if not chunk:
                continue
            turns.append(("decode" if m.get("role") == "assistant" else "prefill", chunk))
        if not any(k == "decode" for k, _ in turns):
            continue
        # truncate at a message boundary so a turn is never split
        kept, total = [], 0
        for kind, chunk in turns:
            if total + len(chunk) > max_seq:
                break
            kept.append((kind, chunk))
            total += len(chunk)
        if total < 512 or not any(k == "decode" for k, _ in kept):
            continue
        # S-agent must end after a decode so the last turn is complete
        while kept and kept[-1][0] != "decode":
            kept.pop()
        if not kept:
            continue
        sessions.append((str(ex.get("instance_id", f"s{len(sessions)}")), kept))
    return sessions


def session_to_single(kept: list[tuple[str, list[int]]]) -> list[tuple[str, list[int]]]:
    """Collapse a multi-turn session into one long prompt + one decode phase."""
    prompt = [t for kind, chunk in kept if kind == "prefill" for t in chunk]
    decode = next((chunk for kind, chunk in kept if kind == "decode"), [])
    return [("prefill", prompt), ("decode", decode)]


# ------------------------------------------------------------------ cache helpers
def gather_cache(kv_list, keep_idx):
    """Per-(layer, kv_head) gather. keep_idx[l] is LongTensor [n_kv_heads, B]."""
    out = []
    for l, ((k, v), idx) in enumerate(zip(kv_list, keep_idx)):
        # k: [1, H, L, D] -> [H, B, D]
        e = idx.shape[-1]
        gi = idx[..., None].expand(-1, -1, k.shape[-1])
        nk = k[0].gather(1, gi).unsqueeze(0).contiguous()
        nv = v[0].gather(1, gi).unsqueeze(0).contiguous()
        out.append((nk, nv))
    return out


def head_scores(attn, n_kv_heads: int):
    """Sum query-head attention probabilities into their KV head. attn [1,Q,1|W,L]."""
    q = attn.shape[1]
    g = q // n_kv_heads
    return attn[0].reshape(n_kv_heads, g, -1, attn.shape[-1]).sum(1)  # [H, W, L]


def select_keep(scores, pos, budget, recent):
    """H2O/SnapKV selection, vectorised over all (layer, kv-head) pairs.

    Keep the `budget` slots with the highest accumulated attention score, but pin the
    `recent` most recently written slots so the model always sees the recent window.
    Returns [n_layers, n_kv, budget] sorted logical indices.
    """
    out = []
    for l, sc in enumerate(scores):
        sc = sc.clone()
        order = torch.argsort(pos[l])                    # recency order per head, [H, L]
        if recent < sc.shape[1]:
            sc.scatter_(1, order[:, -recent:], float("inf"))
        out.append(torch.sort(torch.topk(sc, budget, dim=1).indices, dim=1)[0])
    return torch.stack(out)


def _cache(kv_list):
    """Build a DynamicCache, or return None when the cache is still empty.

    Passing a zero-length cache makes every attention score -inf/NaN.
    """
    if kv_list is None or kv_list[0][0].shape[2] == 0:
        return None
    return DynamicCache(ddp_cache_data=[(k, v) for k, v in kv_list])


def _assert_finite(t, what):
    if not torch.isfinite(t).all():
        raise FloatingPointError(f"{what} contains NaN/Inf - attention overflowed")


class EvictionRecorder:
    """Collects evictions as GPU tensors and syncs once at the end.

    Per-eviction .tolist() in the inner loop costs tens of device syncs per decode
    step, which dominates collection time. We keep one int32 chunk per eviction event
    instead and concatenate once at the end.
    """

    # columns: write_idx (global write counter at eviction time), turn, phase, layer, head, pos
    COLS = ("write_idx", "turn", "phase", "layer", "head", "pos")

    def __init__(self, device):
        self.device = device
        self.chunks: list[torch.Tensor] = []

    def add_tensor(self, write_idx, turn, phase, layer, head, positions: torch.Tensor):
        n = positions.numel()
        if n == 0:
            return
        col = torch.empty(6, n, dtype=torch.int32, device=self.device)
        col[0] = write_idx
        col[1] = turn
        col[2] = phase
        col[3] = layer
        col[4] = head
        col[5] = positions.to(torch.int32)
        self.chunks.append(col)

    def as_array(self) -> np.ndarray:
        if not self.chunks:
            return np.zeros((0, len(self.COLS)), dtype=np.int32)
        return torch.cat(self.chunks, 1).T.cpu().numpy()


# ------------------------------------------------------------------ main collection
@torch.no_grad()
def collect_one(model, tok, session_id, turns, budget, page_size, obs_window, recent, scenario,
                snap_kernel=5):
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    dev = next(model.parameters()).device

    kv_list = None  # list of (k,v) per layer, [1,H,L,D]
    pos = None  # list per layer of LongTensor [H, L] logical positions
    scores = None  # list per layer of FloatTensor [H, L]
    rec = EvictionRecorder(dev)
    next_abs = 0
    turn_prefill, turn_decode = [], []

    def trim(keep_index_tensor, turn, phase, write_idx):
        """keep_index_tensor: [n_layers, n_kv, keep] sorted logical indices."""
        nonlocal kv_list, pos, scores
        keep_idx = [keep_index_tensor[l] for l in range(n_layers)]
        with torch.no_grad():
            for l in range(n_layers):
                removed = torch.ones(pos[l].shape[1], dtype=torch.bool, device=dev)
                for h in range(n_kv):
                    removed.zero_()
                    removed[keep_idx[l][h]] = True
                    rec.add_tensor(write_idx, turn, phase, l, h, pos[l][h][~removed])
        kv_list = gather_cache(kv_list, keep_idx)
        pos = [p.gather(1, idx) for p, idx in zip(pos, keep_idx)]
        scores = [s.gather(1, idx) for s, idx in zip(scores, keep_idx)]

    for turn, (kind, chunk) in enumerate(turns):
        ids = torch.tensor([chunk], device=dev)
        n = ids.shape[1]
        if n == 0:
            turn_prefill.append(0)
            turn_decode.append(0)
            continue

        if kv_list is None:
            kv_list = [
                (torch.zeros(1, n_kv, 0, head_dim, device=dev, dtype=torch.float16),
                 torch.zeros(1, n_kv, 0, head_dim, device=dev, dtype=torch.float16))
                for _ in range(n_layers)
            ]
            pos = [torch.zeros(n_kv, 0, dtype=torch.long, device=dev) for _ in range(n_layers)]
            scores = [torch.zeros(n_kv, 0, dtype=torch.float32, device=dev) for _ in range(n_layers)]

        if kind == "prefill":
            # Split so that only the last obs_window queries materialise attention.
            W = min(obs_window, n)
            body, tail = ids[:, : n - W], ids[:, n - W:]

            if body.shape[1] > 0:
                cpos_body = torch.arange(next_abs, next_abs + body.shape[1], device=dev)
                attention_impl.set_impl(model, "sdpa")
                out = model(body, past_key_values=_cache(kv_list), use_cache=True,
                            cache_position=cpos_body, position_ids=cpos_body[None],
                            logits_to_keep=1)
                kv_list = [(out.past_key_values[i][0], out.past_key_values[i][1]) for i in range(n_layers)]
                pos = [torch.cat([p, torch.arange(next_abs, next_abs + body.shape[1], device=dev)[None].expand(n_kv, -1)], 1) for p in pos]
                scores = [torch.cat([s, torch.zeros(n_kv, body.shape[1], device=dev)], 1) for s in scores]
                next_abs += body.shape[1]

            cpos_tail = torch.arange(next_abs, next_abs + tail.shape[1], device=dev)
            attention_impl.set_impl(model, "eager_fp32_scores")
            out = model(tail, past_key_values=_cache(kv_list), use_cache=True,
                        cache_position=cpos_tail, position_ids=cpos_tail[None],
                        logits_to_keep=1, output_attentions=True)
            _assert_finite(out.logits, "prefill logits")
            kv_list = [(out.past_key_values[i][0], out.past_key_values[i][1]) for i in range(n_layers)]
            pos = [torch.cat([p, torch.arange(next_abs, next_abs + tail.shape[1], device=dev)[None].expand(n_kv, -1)], 1) for p in pos]
            # SnapKV style score: attention received from the whole observation window, summed.
            # attn is [1, Q, W, L] with L = body + tail + old cache; align to the new positions first.
            scores = [torch.cat([s, torch.zeros(n_kv, tail.shape[1], device=dev)], 1) for s in scores]
            sc = [head_scores(out.attentions[l], n_kv).sum(1) for l in range(n_layers)]  # [H, L]
            # SnapKV clusters the window votes with a 1-D average pool before top-k
            # (official defaults: kernel_size=5, avgpool), so a selected token brings
            # its neighbours along. Pooling is over cache order, which is position
            # order within a stream because gather keeps indices sorted.
            if snap_kernel > 1:
                sc = [F.avg_pool1d(a[:, None], snap_kernel, stride=1,
                                   padding=snap_kernel // 2, count_include_pad=False)[:, 0]
                      for a in sc]
            scores = [s + a for s, a in zip(scores, sc)]
            next_abs += tail.shape[1]
            turn_prefill.append(n)

            # ---- prefill compression: keep budget per head, always keep recent window
            L = pos[0].shape[1]
            if L > budget:
                trim(select_keep(scores, pos, budget, recent), turn, PHASE_PREFILL, next_abs - 1)
            turn_decode.append(0)
        else:
            # A decode turn gets its own entry in both lists: turn_prefill and
            # turn_decode must stay parallel, one entry per turn, or a replay that
            # zips them drops turns and misaligns prefill and decode.
            turn_prefill.append(0)
            turn_decode.append(0)
            for step in range(n):
                tok_id = ids[:, step: step + 1]
                cpos = torch.tensor([next_abs], device=dev)
                attention_impl.set_impl(model, "eager_fp32_scores")
                out = model(tok_id, past_key_values=_cache(kv_list), use_cache=True,
                            cache_position=cpos, position_ids=cpos[None],
                            logits_to_keep=1, output_attentions=True)
                _assert_finite(out.logits, "decode logits")
                kv_list = [(out.past_key_values[i][0], out.past_key_values[i][1]) for i in range(n_layers)]
                pos = [torch.cat([p, torch.full((n_kv, 1), next_abs, dtype=torch.long, device=dev)], 1) for p in pos]
                # attn covers old cache + the new token, so pad the running scores by one
                # before accumulating; scores must always end up with len(pos).
                sc = [head_scores(out.attentions[l], n_kv)[:, -1, :] for l in range(n_layers)]
                scores = [torch.cat([s, torch.zeros(n_kv, 1, device=dev)], 1) + sc[l]
                          for l, s in enumerate(scores)]
                assert scores[0].shape[1] == pos[0].shape[1], (scores[0].shape, pos[0].shape)
                next_abs += 1

                L = pos[0].shape[1]
                if L > budget:
                    trim(select_keep(scores, pos, budget, recent), turn, PHASE_DECODE, next_abs - 1)
                turn_decode[-1] += 1

    meta = SessionMeta(
        session_id=session_id, scenario=scenario,
        turn_prefill=turn_prefill, turn_decode=turn_decode,
        budget=budget, page_size=page_size,
        n_layers=n_layers, n_kv_heads=n_kv,
    )
    return meta, rec.as_array()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/shang/hf-modles/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--scenario", default="s-agent", choices=["s-agent", "s-single", "both"])
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-decode", type=int, default=192)
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--obs-window", type=int, default=64)
    ap.add_argument("--recent", type=int, default=128)
    ap.add_argument("--snap-kernel", type=int, default=5,
                    help="SnapKV avg-pool kernel over window votes (official default 5; 1 = off)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    attention_impl.install()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="cuda", attn_implementation="eager"
    ).eval()

    sessions = load_agent_sessions(args.sessions, args.model, args.max_seq, args.seed)
    print(f"got {len(sessions)} sessions")

    scenarios = ["s-agent", "s-single"] if args.scenario == "both" else [args.scenario]
    for scenario in scenarios:
        for i, (sid, kept) in enumerate(sessions):
            turns = kept if scenario == "s-agent" else session_to_single(kept)
            if scenario == "s-single":
                # cap decode so a single-turn session stays comparable in cost
                t = []
                for kind, chunk in turns:
                    t.append((kind, chunk[: args.max_decode] if kind == "decode" else chunk))
                turns = t
            try:
                meta, ev = collect_one(model, tok, sid, turns, args.budget, args.page_size,
                                       args.obs_window, args.recent, scenario,
                                       snap_kernel=args.snap_kernel)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [{i}] OOM, skipping {sid}")
                continue
            if meta.total_tokens < 512:
                continue
            out = TRACES / scenario / sid.replace("/", "_")
            save_session(out, meta, {"events": ev})
            print(f"  [{i}] {scenario} {sid[:40]:40s} turns={len(meta.turn_prefill):3d} "
                  f"tok={meta.total_tokens:6d} evictions={len(ev):7d}")
            del meta, ev
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
