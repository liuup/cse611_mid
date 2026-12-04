"""E4 main table and figures: policies x pool size, mean ± std over arrival-order seeds."""
from pathlib import Path

import numpy as np
import pandas as pd

from trace_utils import FIGURES, TABLES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25,
})

_CYCLE = plt.rcParams["axes.prop_cycle"].by_key()["color"]
POLICY_ORDER = ["Never", "Eager-per-turn", "Every-step", "Periodic (best)", "Threshold (best)",
                "Ours", "Oracle"]
STYLES = {p: (_CYCLE[i], m) for i, (p, m) in enumerate(zip(POLICY_ORDER, "xDs^vo*"))}


def load(path):
    df = pd.read_csv(path)
    df["deadlocked"] = df["deadlocked"].astype(str).str.lower().isin(["true", "1"])
    df["completed_frac"] = df.completed / df.n_sessions
    return df


def agg(df):
    g = df.groupby(["policy", "pool_x"], sort=False)
    out = g.agg(pool_gb=("pool_gb", "first"), n_sessions=("n_sessions", "first"),
                completed=("completed", "mean"), completed_min=("completed", "min"),
                dead=("deadlocked", "sum"), seeds=("seed", "count"),
                sess_s=("sessions_per_s", "mean"), sess_s_sd=("sessions_per_s", "std"),
                tok_s=("throughput_tok_s", "mean"),
                mb=("mb_moved_per_1k_tokens", "mean"), mb_sd=("mb_moved_per_1k_tokens", "std"),
                copy_pct=("compaction_pct_of_step", "mean"),
                tpot=("tpot_mean_ms", "mean"), p99=("tpot_p99_ms", "mean"),
                conc=("avg_concurrency", "mean"), reclaimed=("reclaimed_pages", "mean"),
                frag=("mean_frag", "mean"), checks=("checks", "sum"),
                chk_err=("check_max_err", "max")).reset_index()
    out["policy"] = pd.Categorical(out.policy, [p for p in POLICY_ORDER if p in set(out.policy)],
                                   ordered=True)
    return out.sort_values(["policy", "pool_x"])


def write_md(a, scen, tune):
    pools = sorted(a.pool_x.unique())
    gb = {x: a[a.pool_x == x].pool_gb.iloc[0] for x in pools}
    n = int(a.n_sessions.iloc[0])
    lines = [f"<sub>{scen}, test split ({n} sessions), page 16. Pool = multiple of the minimum "
             f"footprint (all sessions at budget, compacted). Each cell: sessions completed "
             f"(mean of {int(a.seeds.max())} seeds; ✗k = k seeds deadlocked) · session goodput "
             f"(sess/s, mean ± std) · MB moved per 1k tokens. Periodic T={tune['periodic_T']}, "
             f"Threshold θ={tune['threshold_theta']} (tuned on dev).</sub>", "",
             "| policy | " + " | ".join(f"{x:g}× ({gb[x]:.2f} GB)" for x in pools) + " |",
             "|---" * (len(pools) + 1) + "|"]
    for pol in a.policy.cat.categories:
        cells = []
        for x in pools:
            r = a[(a.policy == pol) & (a.pool_x == x)]
            if not len(r):
                cells.append("–"); continue
            r = r.iloc[0]
            dead = f" ✗{int(r.dead)}" if r.dead else ""
            sd = 0.0 if np.isnan(r.sess_s_sd) else r.sess_s_sd
            cells.append(f"{r.completed:.1f}/{n}{dead}<br>{r.sess_s:.3f} ± {sd:.3f}<br>"
                         f"{r.mb:.2f} MB/1k")
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    (TABLES / f"table_e4_main_{scen}.md").write_text("\n".join(lines))

    l2 = ["| policy | pool × | reclaimed pages | MB moved / 1k tok | compaction % of step | "
          "TPOT mean / P99 (ms) | avg concurrency | late frag | checks (max err) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in a.sort_values(["pool_x", "policy"]).iterrows():
        l2.append(f"| {r.policy} | {r.pool_x:g} | {r.reclaimed:,.0f} | {r.mb:.2f} | "
                  f"{r.copy_pct:.3f} | {r.tpot:.2f} / {r.p99:.1f} | {r.conc:.1f} | "
                  f"{100*r.frag:.1f}% | {int(r.checks)} ({r.chk_err:.1e}) |")
    (TABLES / f"table_e4_cost_{scen}.md").write_text("\n".join(l2))


def figures(a, raw, scen, out: Path):
    """Three panels vs. pool size.

    * Left: sessions completed, or average concurrency when every policy completes
      every session at every pool (S-single), since a flat line carries no information.
    * Middle: session throughput, mean with a min-max bar over seeds.
    * Right: MB moved, mean line plus one dot per seed. A +-std bar on a symlog axis
      draws below zero when seeds disagree (e.g. one seed compacts, two do not).
    Points are dodged horizontally so policies with identical values stay visible.
    """
    pols = list(a.policy.cat.categories)
    dodge = {p: (k - (len(pols) - 1) / 2) * 0.014 for k, p in enumerate(pols)}
    n = int(a.n_sessions.iloc[0])
    all_done = bool((a.completed == n).all())
    rng = raw.groupby(["policy", "pool_x"]).sessions_per_s.agg(["min", "max"])

    # Sized for the report text width so fonts print at their nominal size.
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), layout="constrained")
    if all_done:
        left_col, left_lab, left_title = "conc", "concurrent sessions", "(a) average concurrency"
    else:
        left_col, left_lab, left_title = ("completed", f"sessions completed (of {n})",
                                          "(a) sessions completed")
    for pol in pols:
        s = a[a.policy == pol].sort_values("pool_x")
        c, m = STYLES[pol]
        x = s.pool_x + dodge[pol]
        kw = dict(color=c, marker=m, ms=3.5, mfc="white", lw=1.1, label=pol.replace(" (best)", ""))
        axes[0].plot(x, s[left_col], **kw)
        r = rng.loc[pol].reindex(s.pool_x)
        # clip: mean and min/max are computed separately and can differ by ~1e-16
        yerr = np.clip([s.sess_s.to_numpy() - r["min"].to_numpy(),
                        r["max"].to_numpy() - s.sess_s.to_numpy()], 0, None)
        axes[1].errorbar(x, s.sess_s, yerr=yerr, capsize=2, **kw)
        # A deadlocked run moved nothing because it stalled; leave it out of the traffic panel.
        axes[2].plot(x, s.mb.where(s.dead == 0), **kw)
        d = raw[(raw.policy == pol) & ~raw.deadlocked]
        axes[2].plot(d.pool_x + dodge[pol], d.mb_moved_per_1k_tokens, ls="none", marker=m,
                     ms=2, color=c, alpha=0.35, zorder=1)
    for ax, ylab, title in [(axes[0], left_lab, left_title),
                            (axes[1], "sessions / s", "(b) session throughput"),
                            (axes[2], "MB per 1k tokens", "(c) bytes moved")]:
        ax.set_xlabel("pool size (× min. footprint)", fontsize=7.5)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
    # Zero (no compaction) sits in the linear part of the symlog axis; leave room below
    # it so markers at y=0 are not cut by the bottom spine.
    axes[2].set_yscale("symlog", linthresh=0.1)
    # Headroom above the largest value so the top lines are not drawn on the spine.
    axes[2].set_ylim(-0.035, 2.5 * float(raw.mb_moved_per_1k_tokens.max()))
    axes[2].axhline(0, color="0.6", lw=0.8, zorder=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(pols), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.0)
    fig.savefig(out / f"e4_main_{scen}.pdf"); fig.savefig(out / f"e4_main_{scen}.png")
    plt.close(fig)

if __name__ == "__main__":
    import json
    tune = json.loads(Path("results/tune/tuned.json").read_text())
    for scen in ("s-agent", "s-single"):
        p = Path(f"results/e4/e4_main_{scen}.csv")
        if not p.exists():
            continue
        raw = load(p)
        a = agg(raw)
        a.to_csv(f"results/e4/e4_summary_{scen}.csv", index=False)
        write_md(a, scen, tune)
        figures(a, raw, scen, FIGURES)
        print(f"{scen}: {len(a)} cells")
