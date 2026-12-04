"""E5 load sweep figure: throughput and P99 TPOT vs. arrival gap."""
import pandas as pd

from analyze_e4 import STYLES
from trace_utils import FIGURES, TABLES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/e5/e5_load.csv")
df["deadlocked"] = df["deadlocked"].astype(str).str.lower().isin(["true", "1"])
a = (df.groupby(["policy", "gap"]).agg(sess_s=("sessions_per_s", "mean"),
                                        sd=("sessions_per_s", "std"),
                                        tok_s=("throughput_tok_s", "mean"),
                                        p99=("tpot_p99_ms", "mean"),
                                        completed=("completed", "mean"),
                                        dead=("deadlocked", "sum"),
                                        mb=("mb_moved_per_1k_tokens", "mean")).reset_index())
a.to_csv("results/e5/e5_summary.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for pol in [p for p in STYLES if p in set(a.policy)]:
    s = a[a.policy == pol].sort_values("gap")
    c, m = STYLES[pol]
    axes[0].errorbar(s.gap, s.sess_s, yerr=s.sd.fillna(0), color=c, marker=m, mfc="white",
                     capsize=2, label=pol)
    axes[1].plot(s.gap, s.completed, color=c, marker=m, mfc="white")
    axes[2].plot(s.gap, s.p99, color=c, marker=m, mfc="white")
for ax, yl in zip(axes, ["session goodput (sess/s)", "sessions completed (mean)",
                         "P99 inter-token time (ms)"]):
    ax.set_xlabel("arrival gap (steps between sessions)")
    ax.set_ylabel(yl)
    ax.set_xscale("symlog", linthresh=10)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5,
           frameon=False, fontsize=8)
fig.suptitle("E5 · load sweep (S-agent, test split, fixed pool, 3 seeds; smaller gap = heavier load)",
             fontsize=10)
fig.savefig(FIGURES / "e5_load.pdf"); fig.savefig(FIGURES / "e5_load.png")
lines = ["| policy | " + " | ".join(f"gap {g}" for g in sorted(a.gap.unique())) + " |",
         "|---" * (a.gap.nunique() + 1) + "|"]
for pol in [p for p in STYLES if p in set(a.policy)]:
    cells = []
    for g in sorted(a.gap.unique()):
        r = a[(a.policy == pol) & (a.gap == g)].iloc[0]
        cells.append(f"{r.completed:.1f} done{' ✗' + str(int(r.dead)) if r.dead else ''} · "
                     f"{r.sess_s:.3f} sess/s · P99 {r.p99:.1f} ms")
    lines.append(f"| {pol} | " + " | ".join(cells) + " |")
(TABLES / "table_e5_load.md").write_text("\n".join(lines))
print("wrote E5")
