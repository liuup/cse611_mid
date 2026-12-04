"""E6 ablation / sensitivity tables and figure (mean over seeds)."""
import numpy as np
import pandas as pd

from trace_utils import FIGURES, TABLES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

df = pd.read_csv("results/e6/e6_ablation.csv")
df["deadlocked"] = df["deadlocked"].astype(str).str.lower().isin(["true", "1"])
a = (df.groupby(["study", "label", "pool_x", "page_size"], sort=False)
       .agg(completed=("completed", "mean"), dead=("deadlocked", "sum"), seeds=("seed", "count"),
            sess_s=("sessions_per_s", "mean"), sd=("sessions_per_s", "std"),
            mb=("mb_moved_per_1k_tokens", "mean"), mb_sd=("mb_moved_per_1k_tokens", "std"),
            p99=("tpot_p99_ms", "mean"), reclaimed=("reclaimed_pages", "mean"))
       .reset_index())
a.to_csv("results/e6/e6_summary.csv", index=False)


def cell(r):
    dead = f" ✗{int(r.dead)}" if r.dead else ""
    return (f"{r.completed:.1f} done{dead} · {r.sess_s:.3f} ± {0 if np.isnan(r.sd) else r.sd:.3f}"
            f" sess/s · {r.mb:.2f} MB/1k")


lines = []
for study, title in [("ablation", "Ablation (one component disabled)"),
                     ("estimator", "Remaining-length estimator")]:
    s = a[a.study == study]
    pools = sorted(s.pool_x.unique())
    lines += [f"### {title}", "", "| variant | " + " | ".join(f"pool {x:g}×" for x in pools) + " |",
              "|---" * (len(pools) + 1) + "|"]
    for lab in dict.fromkeys(s.label):
        lines.append(f"| {lab} | " + " | ".join(cell(s[(s.label == lab) & (s.pool_x == x)].iloc[0])
                                                  for x in pools) + " |")
    lines.append("")
s = a[a.study == "page"]
lines += ["### Page size (pool 1.3×)", "", "| policy | page 16 | page 32 | page 64 |", "|---|---|---|---|"]
for pol in ["Never", "Eager-per-turn", "Ours"]:
    lines.append(f"| {pol} | " + " | ".join(cell(s[s.label == f"{pol} page={P}"].iloc[0])
                                             for P in (16, 32, 64)) + " |")
(TABLES / "table_e6_ablation.md").write_text("\n".join(lines))

ab = a[a.study == "ablation"]
labs = list(dict.fromkeys(ab.label))
pools = sorted(ab.pool_x.unique())
cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for ax, col, sd, xl in [(axes[0], "sess_s", "sd", "session goodput (sess/s)"),
                        (axes[1], "mb", "mb_sd", "MB moved per 1k tokens")]:
    y = np.arange(len(labs)); w = 0.38
    for i, x in enumerate(pools):
        s = ab[ab.pool_x == x].set_index("label").reindex(labs)
        ax.barh(y + (i - 0.5) * w, s[col], w, xerr=s[sd].fillna(0), color=cyc[i],
                edgecolor="white", capsize=2)
        if col == "sess_s":
            for j, (lab, r) in enumerate(s.iterrows()):
                if r.dead:
                    ax.text(r[col] + 0.002, j + (i - 0.5) * w, f"✗{int(r.dead)}",
                            va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel(xl)
fig.legend(handles=[Patch(color=cyc[i], label=f"pool {x:g}×") for i, x in enumerate(pools)],
           loc="outside lower center", ncol=2, frameon=False, fontsize=8)
fig.suptitle("E6 · ablation of Ours (S-agent, test split, 3 seeds; ✗k = k seeds deadlocked)",
             fontsize=10)
fig.savefig(FIGURES / "e6_ablation.pdf"); fig.savefig(FIGURES / "e6_ablation.png")
print("wrote E6")
