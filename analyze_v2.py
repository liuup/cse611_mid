"""Tables for the report: Ours-v2 (results/v2) against the baselines (results/e4, results/e5)."""
import pandas as pd

from trace_utils import TABLES


def load():
    v = pd.read_csv("results/v2/v2_4mod.csv")
    parts = [v[v.study == "main"].copy()]
    for f, sc in (("e4/e4_main_s-agent", "s-agent"), ("e4/e4_main_s-single", "s-single"),
                  ("e5/e5_load", "s-agent")):
        d = pd.read_csv(f"results/{f}.csv")
        d["label"], d["scenario"] = d.policy, sc
        if "gap" not in d:
            d["gap"] = 0
        parts.append(d)
    m = pd.concat(parts, ignore_index=True)
    m = m[m.label != "Ours"]          # earlier policy version, not in the report
    m["group"] = m.scenario.where(m.pool_x != 0.6, "load")
    m["cell"] = m.pool_x.where(m.group != "load", m.gap)
    m["dead"] = m.deadlocked.astype(str).str.lower().eq("true")
    m["ng"] = m.sessions_per_s / m.groupby(["group", "cell", "seed"]).sessions_per_s.transform("max")
    m["us_1k"] = m.compaction_pct_of_step / 100 * m.makespan_s * 1e6 / (m.tokens / 1000)
    m["kb_page"] = m.mb_moved * 1024 / m.reclaimed_pages.where(m.reclaimed_pages > 0)
    return m, v[v.study == "abl"].copy()


def md(t):
    return "\n".join(["| " + " | ".join(map(str, t.reset_index().columns)) + " |",
                      "|---" * (t.shape[1] + 1) + "|"] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in t.reset_index().values])


def main():
    m, abl = load()
    out = []
    s = m.groupby(["group", "label"]).agg(ng=("ng", "mean"), ng_min=("ng", "min"),
        done=("completed", "mean"), dead=("dead", "sum"), runs=("seed", "size"),
        mb=("mb_moved_per_1k_tokens", "mean"), us_1k=("us_1k", "mean"),
        kb_page=("kb_page", "mean"), p99=("tpot_p99_ms", "mean")).round(3)
    for g in ("s-agent", "load", "s-single"):
        out += [f"### {g}: mean over settings and seeds", md(s.loc[g])]
    for g in ("s-agent", "load", "s-single"):
        for col in ("sessions_per_s", "mb_moved_per_1k_tokens"):
            t = m[m.group == g].pivot_table(index="label", columns="cell", values=col).round(3)
            out += [f"### {g}: {col}", md(t)]
    abl["cell"] = abl.scenario + " " + abl.pool_x.astype(str) + "x g" + abl.gap.astype(str)
    for col in ("completed", "sessions_per_s", "mb_moved_per_1k_tokens"):
        out += [f"### ablation: {col}", md(abl.pivot_table(index="label", columns="cell",
                values=col, sort=False).round(3))]
    (TABLES / "table_v2_4mod.md").write_text("\n\n".join(out))
    print("\n\n".join(out))
    print("checks", int(m[m.label.str.contains("v2")].checks.sum() + abl.checks.sum()),
          "max err", max(m[m.label.str.contains("v2")].check_max_err.max(), abl.check_max_err.max()))


if __name__ == "__main__":
    main()
