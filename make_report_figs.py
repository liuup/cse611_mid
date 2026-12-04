"""Figures for latex/final.tex. Reads results/ only; writes figures/rep_*.pdf."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_v2 import load
from trace_utils import FIGURES, RESULTS

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})
COL, TEXT = 3.45, 7.1
# label in csv -> (name in the paper, colour, marker, linestyle, width)
STY = {
    "Never": ("Never", "k", "x", ":", 1.0),
    "Eager-per-turn": ("Eager-per-turn", "C0", "D", "-", 1.0),
    "Every-step": ("Every-step", "C1", "s", "-", 1.0),
    "Oracle": ("Oracle", "0.5", "*", "--", 1.0),
    "Ours-v2": ("Ours", "C3", "o", "-", 1.7),
}


def save(fig, name):
    fig.savefig(FIGURES / f"rep_{name}.pdf")
    plt.close(fig)


def line(ax, m, group, col, labels=STY, drop_dead=False):
    q = m[m.group == group]
    if drop_dead:     # a deadlocked run moved little because it stopped
        bad = q.groupby(["label", "cell"]).dead.transform("sum") > 0
        q = q[~bad]
    for lab in labels:
        name, c, mk, ls, lw = STY[lab]
        g = q[q.label == lab].groupby("cell")[col].agg(["mean", "min", "max"])
        x = g.index.to_numpy(float)
        ax.plot(x, g["mean"], ls=ls, color=c, marker=mk, ms=3.6, lw=lw, label=name,
                mfc="white" if mk not in "x*" else c, zorder=5 if lab == "Ours-v2" else 3)
        ax.fill_between(x, g["min"], g["max"], color=c, alpha=0.12, lw=0)


def fig_main(m):
    fig, ax = plt.subplots(1, 4, figsize=(TEXT, 2.0), layout="constrained")
    line(ax[0], m, "s-agent", "mb_moved_per_1k_tokens", drop_dead=True)
    line(ax[1], m, "s-single", "sessions_per_s")
    line(ax[2], m, "s-single", "mb_moved_per_1k_tokens")
    g = m[m.group == "load"].copy()
    g["cell"] = g.cell.map({0: 0, 10: 1, 20: 2, 40: 3, 80: 4, 160: 5}); g["group"] = "loadx"
    line(ax[3], g, "loadx", "sessions_per_s")
    ax[3].set_xticks(range(6), ["0", "10", "20", "40", "80", "160"])
    for a, t, yl in zip(ax, ["(a) Multi-turn: data moved", "(b) Single-turn: throughput",
                             "(c) Single-turn: data moved", "(d) Multi-turn: load sweep"],
                        ["MB / 1k tokens", "sessions / s", "MB / 1k tokens", "sessions / s"]):
        a.set_title(t); a.set_ylabel(yl, labelpad=2); a.set_ylim(bottom=-0.03 * a.get_ylim()[1])
    for a in ax[:3]:
        a.set_xlabel("pool size (relative to minimum)");a.set_xticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax[3].set_xlabel("arrival gap (steps)")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, "main")


def fig_e1():
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.65), sharey=True, layout="constrained")
    for a, sc, t in zip(ax, ["s-agent", "s-single"], ["(a) Multi-turn", "(b) Single-turn"]):
        c = np.load(RESULTS / "e1" / f"e1_curves_{sc}.npz")
        for k, n, col, ls in [("append_only", "append-only", "C0", "-"),
                              ("slot_reuse", "slot reuse", "C1", "--")]:
            y = c[f"p16_{k}"].mean(0) * 100
            a.plot(np.linspace(0, 1, len(y)), y, ls, color=col, lw=1.3, label=n)
        a.set_title(t); a.set_xlabel("session progress"); a.set_ylim(-1, 52)
    ax[0].set_xlim(0, 1); ax[1].set_xlim(0.9, 1.0); ax[1].set_xticks([0.9, 0.95, 1.0])
    ax[0].set_ylabel("reclaimable pages (%)"); ax[0].legend(loc="upper left")
    save(fig, "e1")


def fig_cost():
    d = pd.read_csv(RESULTS / "e2" / "e2_raw.csv")
    s = d[d.bench == "slot_move"]
    st = d[d.bench == "step_time"].sort_values("batch")
    fig, ax = plt.subplots(figsize=(COL, 1.75), layout="constrained")
    ax.plot(s.n_slots, s.median_us, "-o", color="C3", ms=3.6, mfc="white", lw=1.4,
            label="compaction copy")
    ax.axhspan(st.median_us.min(), st.median_us.max(), color="C0", alpha=0.35, lw=0,
               label="decode step (batch 1-32)")
    ax.axhspan(st.roofline_ms.min() * 1e3, st.roofline_ms.max() * 1e3, color="C1", alpha=0.35,
               lw=0, label="decode step (roofline)")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(3, 2.2e4)
    ax.set_xlabel("token slots moved in one copy"); ax.set_ylabel(r"time ($\mu$s)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.56))
    save(fig, "cost")


def fig_ablation(abl):
    names = {"Ours-v2": "Full", "−admit_demand": "w/o admission demand",
             "−growth_demand": "w/o growth demand", "−sizing": "w/o sizing",
             "−victim_selection": "w/o victim selection"}
    cols = ["C3", "C0", "C4", "C1", "0.55"]
    hat = ["", "///", "...", "\\\\\\", "xxx"]
    cells = [("s-single", 1.2, 0, "single-turn\nsize 1.2"), ("s-single", 1.5, 0, "single-turn\nsize 1.5"),
             ("s-agent", 1.1, 0, "multi-turn\nsize 1.1"), ("s-agent", 1.3, 0, "multi-turn\nsize 1.3"),
             ("s-agent", 0.6, 20, "load sweep\ngap 20")]
    fig, ax = plt.subplots(2, 1, figsize=(COL, 2.7), layout="constrained", sharex=True)
    w = 0.16
    for i, (lab, n) in enumerate(names.items()):
        for j, (sc, x, g, _) in enumerate(cells):
            q = abl[(abl.scenario == sc) & (abl.pool_x == x) & (abl.gap == g)]
            full, r = q[q.label == "Ours-v2"], q[q.label == lab]
            t = r.sessions_per_s.mean() / full.sessions_per_s.mean()
            b = r.mb_moved_per_1k_tokens.mean() / full.mb_moved_per_1k_tokens.mean()
            dead = r.deadlocked.astype(str).eq("True").any()
            p = j + (i - 2) * w
            kw = dict(width=w * 0.9, color=cols[i], edgecolor="white", linewidth=0.4, hatch=hat[i])
            ax[0].bar(p, t, label=n if j == 0 else None, **kw)
            if dead:
                ax[0].text(p, t + 0.03, "D", ha="center", va="bottom", fontsize=7, weight="bold")
            else:
                ax[1].bar(p, b, **kw)
                if b == 0:
                    ax[1].text(p, 0.05, "0", ha="center", va="bottom", fontsize=6.5)
            if dead:
                ax[1].text(p, 0.05, "D", ha="center", va="bottom", fontsize=7, weight="bold")
    for a, yl in zip(ax, ["throughput", "data moved"]):
        a.axhline(1, color="k", lw=0.6, ls="--", zorder=1); a.set_ylabel(f"{yl}\n(relative to full)")
        a.grid(axis="x", visible=False)
    ax[0].set_ylim(0, 1.25); ax[1].set_ylim(0, 3.4)
    ax[1].set_xticks(range(len(cells)), [c[3] for c in cells])
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               columnspacing=0.8, handlelength=1.4, fontsize=6.8)
    save(fig, "ablation")


if __name__ == "__main__":
    m, abl = load()
    fig_main(m); fig_e1(); fig_cost(); fig_ablation(abl)
