"""Attention implementations used by the trace collector.

`eager` in fp16 overflows on Qwen2.5 (Q.K^T reaches fp16 range and softmax turns
into NaN), while SDPA does not, because SDPA keeps the score matmul in fp32.
We therefore register a custom attention that mirrors SDPA's numerics but also
returns the attention probabilities, which H2O / SnapKV need.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from transformers.models.qwen2.modeling_qwen2 import repeat_kv
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def eager_fp32_scores(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Eager attention with an fp32 score matmul. Returns (output, attn_weights).

    transformers passes attention_mask=None when the implementation is expected to
    use `is_causal` (the SDPA path). We were switched in after mask construction, so
    build the causal mask here: every past key is visible to every query.
    """
    scaling = scaling if scaling is not None else module.scaling
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    lq, lk = query.shape[-2], key_states.shape[-2]
    weights = torch.matmul(query.float(), key_states.float().transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask[:, :, :, :lk]
    else:
        q_pos = torch.arange(lk - lq, lk, device=query.device)
        k_pos = torch.arange(lk, device=query.device)
        causal = k_pos[None, :] <= q_pos[:, None]
        weights = weights.masked_fill(~causal, torch.finfo(weights.dtype).min)
    weights = F.softmax(weights, dim=-1, dtype=torch.float32)
    if dropout > 0.0:
        weights = F.dropout(weights, p=dropout, training=module.training)
    out = torch.matmul(weights.to(query.dtype), value_states).transpose(1, 2).contiguous()
    return out, weights.to(query.dtype)


def install():
    ALL_ATTENTION_FUNCTIONS.register("eager_fp32_scores", eager_fp32_scores)


def set_impl(model, impl: str):
    """Switch the attention implementation for the next forward pass only."""
    model.config._attn_implementation = impl
    for layer in model.model.layers:
        layer.self_attn.config._attn_implementation = impl
