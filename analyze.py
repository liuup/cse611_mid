"""Figures for the midterm: E1a (reclaimable fraction over a session), E1 table,
E2 copy cost and break-even."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trace_utils import FIGURES, RESULTS, TABLES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "figure.autolayout": True,
})
# matplotlib's default colour cycle is used everywhere; these indices just name
# positions in it so each figure stays internally consistent.
CYCLE = plt.rcParams["axes.prop_cycle"].by_key()["color"]
C = {"append_only": CYCLE[0], "slot_reuse": CYCLE[1], "prefill": CYCLE[2],
     "decode": CYCLE[3], "hf": CYCLE[0], "roofline": CYCLE[1]}
COLORS = {16: CYCLE[0], 32: CYCLE[1], 64: CYCLE[2]}


def fig_e1a(out: Path):
    # Sized for the report column so fonts print at their nominal size.
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True, layout="constrained")
    for ax, scen, title in zip(axes, ["s-agent", "s-single"],
                               ["(a) multi-turn", "(b) single-turn"]):
        path = RESULTS / "e1" / f"e1_curves_{scen}.npz"
        curves = np.load(path) if path.exists() else None
        plotted = False
        if curves is not None:
            for alloc, ls in [("append_only", "-"), ("slot_reuse", "--")]:
                key = f"p16_{alloc}"
                if key not in curves.files:
                    continue
                arr = curves[key] * 100                    # [n_sessions, 200]
                x = np.linspace(0, 1, arr.shape[1])
                ax.plot(x, arr.mean(axis=0), ls, color=C[alloc], lw=1.6,
                        label=alloc.replace("_", "-"))
                plotted = True
        if not plotted:
            ax.text(0.5, 0.5, f"no {scen} traces", ha="center", va="center",
                    transform=ax.transAxes, color="0.5")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("normalised session progress")
        ax.set_ylim(-2, 75)
    axes[0].set_xlim(0, 1)
    # S-single is all prefill until the one compression near the end; show that end.
    axes[1].set_xlim(0.9, 1)
    # The flat zero is a result, not a warm-up artefact: with no eviction the cache
    # is append-only and the fraction is exactly 0 by construction.
    axes[0].annotate("before the first\ncompression", xy=(0.06, 0.5), xytext=(0.03, 50),
                     fontsize=7, color="0.35",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    axes[1].annotate("prefill of the whole prompt", xy=(0.92, 0.5), xytext=(0.905, 14),
                     fontsize=7, color="0.35",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    axes[1].annotate("SnapKV compression,\nthen 192 decode steps", xy=(0.984, 30),
                     xytext=(0.905, 55), fontsize=7, color="0.35",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    axes[0].set_ylabel("reclaimable pages (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(out / "e1a_reclaimable_curve.pdf")
    fig.savefig(out / "e1a_reclaimable_curve.png")
    plt.close(fig)


def fig_e1_table(out: Path):
    parts = []
    for sc in ("s-agent", "s-single"):
        f = RESULTS / "e1" / f"e1_table_{sc}.csv"
        if f.exists():
            d = pd.read_csv(f); d["scenario"] = sc; parts.append(d)
    if not parts:
        return
    t = pd.concat(parts)
    t = t[t.allocator.isin(["append_only", "slot_reuse"])]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    pages = sorted(t.page_size.unique())
    scen = ["s-agent", "s-single"]
    w = 0.19
    for k, alloc in enumerate(["append_only", "slot_reuse"]):
        for j, sc in enumerate(scen):
            sub = t[(t.allocator == alloc) & (t.scenario == sc)].set_index("page_size").reindex(pages)
            off = (k - 1) * 0.4 + (j - 0.5) * 0.19
            ax.bar(np.arange(len(pages)) + off, sub.mean_frac_late * 100, w,
                   color=C[alloc], alpha=1.0 if j == 0 else 0.45,
                   edgecolor="white", lw=0.6,
                   label=f"{alloc.replace('_', '-')} · {sc}")
            for x, v in zip(np.arange(len(pages)) + off, sub.mean_frac_late * 100):
                ax.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=6)
    ax.axhline(10, color="k", ls=":", lw=1)
    ax.set_xticks(np.arange(len(pages)))
    ax.set_xticklabels([f"page={p}" for p in pages])
    ax.set_ylabel("reclaimable fraction (%)")
    ax.set_ylim(0, max(52, float(t.mean_frac_late.max()) * 100 * 1.45))
    ax.set_title("E1 · mid/late-session reclaimable fraction", fontsize=10)
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper center")
    fig.savefig(out / "e1_reclaimable_bar.pdf")
    fig.savefig(out / "e1_reclaimable_bar.png")
    plt.close(fig)


def fig_e2(out: Path):
    df = pd.read_csv(RESULTS / "e2" / "e2_raw.csv")
    fit = json.loads((RESULTS / "e2" / "e2_fit.json").read_text())
    copy = df[df.bench == "batched_copy"].copy()
    # CSV round-trip can hand back object/string for the boolean column
    copy["l2_contaminated"] = copy["l2_contaminated"].astype(str).str.lower().isin(["true", "1"])
    per = df[df.bench == "per_page_launch"]
    step = df[df.bench == "step_time"]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    copy = copy.copy()
    copy["l2_contaminated"] = copy["l2_contaminated"].astype(str).str.lower().isin(["true", "1"])
    for P in sorted(copy.page_size.unique()):
        Pi = int(P)
        s = copy[copy.page_size == P].sort_values("n_pages")
        clean, dirty = s[~s.l2_contaminated], s[s.l2_contaminated]
        ax.plot(clean.n_pages, clean.median_us, "o", ms=4, color=COLORS[Pi],
                label=f"page={P}" if len(clean) else None, zorder=3)
        ax.plot(dirty.n_pages, dirty.median_us, "o", ms=4, mfc="none", mec=COLORS[Pi],
                mew=1.2, zorder=3)
        if str(P) in fit:
            xs = np.logspace(0, np.log10(32768), 60)
            ax.plot(xs, fit[str(P)]["a_us"] + fit[str(P)]["b_us_per_page"] * xs,
                    "-", color=COLORS[Pi], lw=1.4, alpha=0.75, label=f"page={P}")
    for P in sorted(per.page_size.unique()):
        s = per[per.page_size == P].sort_values("n_pages")
        ax.plot(s.n_pages, s.median_us, "s--", ms=4, lw=1, alpha=0.55,
                color="0.35", label=f"per-page launch ({P})" if P == sorted(per.page_size.unique())[0] else None)

    if len(step):
        hf = step[step.batch == step.batch.min()].hf_step_ms.iloc[0] * 1e3
        roof = step[step.batch == step.batch.min()].roofline_ms.iloc[0] * 1e3
        ax.axhline(hf, color=C["hf"], lw=1.2, ls="-.")
        ax.text(1.2, hf * 1.06, f"HF decode step (B=1) {hf/1e3:.1f} ms", fontsize=7, color=C["hf"])
        ax.axhline(roof, color=C["roofline"], lw=1.2, ls="-.")
        ax.text(1.2, roof * 1.06, f"roofline {roof/1e3:.2f} ms", fontsize=7, color=C["roofline"])

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("pages moved per compaction"); ax.set_ylabel("latency (µs)")
    ax.set_title("E2 · batched page copy vs. decode step", fontsize=10)
    ax.set_ylim(top=ax.get_ylim()[1] * 6)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l and l not in seen:
            seen[l] = h
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=7, ncol=2,
              loc="upper left")
    fig.savefig(out / "e2_copy_cost.pdf")
    fig.savefig(out / "e2_copy_cost.png")
    plt.close(fig)


def fig_e2_break_even(out: Path):
    """Break-even: pages reclaimed per compaction vs. the copy budget in step time."""
    fit = json.loads((RESULTS / "e2" / "e2_fit.json").read_text())
    df = pd.read_csv(RESULTS / "e2" / "e2_raw.csv")
    step = df[df.bench == "step_time"]
    if not len(step):
        return
    hf_ms = step[step.batch == step.batch.min()].hf_step_ms.iloc[0]
    roof_ms = step[step.batch == step.batch.min()].roofline_ms.iloc[0]
    ns = np.logspace(0, np.log10(32768), 300)
    copy = df[df.bench == "batched_copy"].copy()
    # CSV round-trip can hand back object/string for the boolean column
    copy["l2_contaminated"] = copy["l2_contaminated"].astype(str).str.lower().isin(["true", "1"])
    fig, ax = plt.subplots(figsize=(5.6, 3.2))

    # measured points: filled = HBM-bound (used for the fit), hollow = L2-contaminated
    for P in sorted(copy.page_size.unique()):
        Pi = int(P)
        s = copy[copy.page_size == P].sort_values("n_pages")
        clean = s[~s.l2_contaminated]
        dirty = s[s.l2_contaminated]
        ax.plot(clean.n_pages, clean.median_us / 1e3 / hf_ms * 100, "o", ms=4.5,
                color=COLORS[Pi], zorder=3)
        ax.plot(dirty.n_pages, dirty.median_us / 1e3 / hf_ms * 100, "o", ms=4.5,
                mfc="none", mec=COLORS[Pi], mew=1.2, zorder=3)

    for P, f in fit.items():
        cost_ms = (f["a_us"] + f["b_us_per_page"] * ns) / 1e3
        ax.plot(ns, cost_ms / hf_ms * 100, lw=1.8, color=COLORS[int(P)],
                label=f"page={P}")

    # the floor: a compaction can never cost less than one kernel launch
    a_min = min(f["a_us"] for f in fit.values()) / 1e3
    ax.axhline(a_min / hf_ms * 100, color="0.5", lw=1, ls="--")
    ax.text(1.15, a_min / hf_ms * 100 * 1.10,
            f"launch floor {a_min*1e3:.1f} µs", fontsize=7, color="0.35")

    for pct, dy in [(1, 1.12), (5, 1.12), (10, 1.12)]:
        ax.axhline(pct, color="0.75", ls=":", lw=1)
        ax.text(32768 * 0.9, pct * dy, f"{pct}%", fontsize=7, color="0.45", ha="right")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 32768)
    ax.set_xlabel("pages moved per compaction")
    ax.set_ylabel("compaction cost (% of decode step)")
    ax.set_title("E2 · compaction cost vs. batch size", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(out / "e2_breakeven.pdf")
    fig.savefig(out / "e2_breakeven.png")
    plt.close(fig)


def write_tables(out: Path):
    # `e1_table.csv` is per-scenario and the last run wins, so build the combined
    # table from the per-scenario files instead.
    parts = []
    for sc in ("s-agent", "s-single"):
        f = RESULTS / "e1" / f"e1_table_{sc}.csv"
        if f.exists():
            d = pd.read_csv(f); d.insert(0, "scenario", sc); parts.append(d)
    if parts:
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(TABLES / "table_e1_reclaimable.csv", index=False)
        md = ["| scenario | page_size | allocator | reclaimable % | pages in use | evictions (prefill) | evictions (decode) |",
              "|---|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            md.append(f"| {r.scenario} | {r.page_size} | {r.allocator} | {r.mean_frac_late*100:.1f} | "
                      f"{r.mean_pages_late:.0f} | {r.ev_prefill} | {r.ev_decode} |")
        (TABLES / "table_e1_reclaimable.md").write_text("\n".join(md))
    fit = RESULTS / "e2" / "e2_fit.json"
    if fit.exists():
        f = json.loads(fit.read_text())
        md = ["| page_size | a (µs) | b (µs/page) | R² | b fitted on |",
              "|---|---|---|---|---|"]
        for P, v in f.items():
            md.append(f"| {P} | {v['a_us']:.2f} | {v['b_us_per_page']:.4f} | "
                      f"{v['r2']:.3f} | {v.get('fit_basis','')} |")
        (TABLES / "table_e2_cost_fit.md").write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(FIGURES))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "e1" / "e1_curves_s-agent.npz").exists():
        fig_e1a(out); fig_e1_table(out)
        print("wrote E1 figures")
    if (RESULTS / "e2" / "e2_raw.csv").exists():
        fig_e2(out); fig_e2_break_even(out)
        print("wrote E2 figures")
    write_tables(out)
    print("wrote tables")


if __name__ == "__main__":
    main()
