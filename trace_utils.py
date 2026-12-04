"""Shared utilities for the KV-compaction trace pipeline (E0 -> E1 -> E4)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRACES = ROOT / "traces"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

for _d in (TRACES, RESULTS, FIGURES, TABLES):
    _d.mkdir(exist_ok=True)


@dataclass
class SessionMeta:
    """Per-session description produced by E0 and consumed by E1/E4."""

    session_id: str
    scenario: str
    # number of tokens written to the cache at each turn (prefill + teacher-forced decode)
    turn_prefill: list[int]
    turn_decode: list[int]
    budget: int
    page_size: int
    n_layers: int
    n_kv_heads: int

    @property
    def total_tokens(self) -> int:
        return sum(self.turn_prefill) + sum(self.turn_decode)

    def to_json(self) -> dict:
        return {
            "session_id": self.session_id,
            "scenario": self.scenario,
            "turn_prefill": self.turn_prefill,
            "turn_decode": self.turn_decode,
            "budget": self.budget,
            "page_size": self.page_size,
            "n_layers": self.n_layers,
            "n_kv_heads": self.n_kv_heads,
        }

    @classmethod
    def from_json(cls, d: dict) -> "SessionMeta":
        return cls(**d)


def save_session(out_dir: Path, meta: SessionMeta, evict: dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta.to_json(), indent=2))
    np.savez_compressed(out_dir / "evict.npz", **evict)


def load_session(d: Path) -> tuple[SessionMeta, dict[str, np.ndarray]]:
    meta = SessionMeta.from_json(json.loads((d / "meta.json").read_text()))
    ev = dict(np.load(d / "evict.npz"))
    return meta, ev


def iter_sessions(scenario: str):
    base = TRACES / scenario
    if not base.exists():
        return
    for d in sorted(base.iterdir()):
        if (d / "meta.json").exists():
            yield load_session(d)


# ---------------------------------------------------------------- page accounting
def page_bytes(page_size: int, head_dim: int) -> int:
    """Bytes of one page for ONE (layer, kv_head): page_size slots x (K+V) x head_dim x fp16."""
    return page_size * 2 * head_dim * 2


def reclaimable(pages_in_use: int, kept_tokens: int, page_size: int, n_streams: int = 1) -> int:
    """pages_in_use - n_streams * ceil(kept_per_stream / page_size).

    Pages are per (request, layer, kv_head), so the ceiling must be taken per
    stream. The default of 1 stream matches the single-stream case; pass the real
    stream count when accounting for a whole request.
    """
    per_stream = -(-kept_tokens // n_streams)  # ceil division
    ideal = n_streams * (-(-per_stream // page_size))
    return max(0, pages_in_use - ideal)


def reclaimable_fraction(pages_in_use: int, kept_tokens: int, page_size: int,
                         n_streams: int = 1) -> float:
    if pages_in_use == 0:
        return 0.0
    return reclaimable(pages_in_use, kept_tokens, page_size, n_streams) / pages_in_use
