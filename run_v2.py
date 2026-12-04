"""Ours-v2 on the test split, with hyperparameters frozen on dev (K=16, reserve 2%).

  main : E4 pool sweep for both scenarios + E5 load sweep, four modules.
         S-single also gets Periodic/Threshold, which the original E4 left out.
  abl  : each module off in turn.
Baselines and the old Ours come from results/e4 and results/e5 (same traces and seeds).
"""
import argparse

from replay import (append_row, done_keys, footprint_pages, load_all, make_policy, run_cell,
                    split_sessions, tuned)

V2 = ("Ours-v2", "Ours-v2", {})
MODS = ["admit_demand", "growth_demand", "sizing", "victim_selection"]
ABL = [V2] + [(f"−{m}", "Ours-v2", {"enabled": {m: False}}) for m in MODS]
POOLS = [1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="main,abl")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/v2/v2_4mod.csv")
    a = ap.parse_args()
    cells = {"main": [], "abl": []}
    for sc in ("s-single", "s-agent"):
        pol = [V2]
        if sc == "s-single":
            pol = pol + [(p, p, {}) for p in ("Periodic (best)", "Threshold (best)")]
        cells["main"] += [(sc, x, 0, p) for x in POOLS for p in pol]
    cells["main"] += [("s-agent", 0.6, g, V2) for g in (0, 10, 20, 40, 80, 160)]
    for sc, x, g in [("s-single", 1.2, 0), ("s-single", 1.5, 0), ("s-agent", 1.1, 0),
                     ("s-agent", 1.3, 0), ("s-agent", 1.5, 0), ("s-agent", 0.6, 0), ("s-agent", 0.6, 10),
                     ("s-agent", 0.6, 20)]:
        cells["abl"] += [(sc, x, g, p) for p in ABL]
    data = {sc: split_sessions(load_all(sc))[1] for sc in ("s-agent", "s-single")}
    tune = tuned()
    done = done_keys(a.out, ["study", "scenario", "pool_x", "gap", "label", "seed"])
    for study in a.study.split(","):
        for sc, x, gap, (lab, spec, over) in cells[study]:
            pages = int(x * footprint_pages(data[sc], 16))
            for seed in [int(v) for v in a.seeds.split(",")]:
                if (study, sc, str(x), str(gap), lab, str(seed)) in done:
                    continue
                o = run_cell(data[sc], make_policy(spec, tune, **over), pages, 16,
                             order_seed=seed, arrival_gap=gap)
                o.update(study=study, scenario=sc, pool_x=x, gap=gap, label=lab, seed=seed,
                         pool_pages=pages, n_sessions=len(data[sc]))
                append_row(a.out, o)
                print(f"{study} {sc} x={x} g={gap} {lab:20s} s={seed} done={o['completed']} "
                      f"sess/s={o['sessions_per_s']:.3f} MB/1k={o['mb_moved_per_1k_tokens']:.3f} "
                      f"[{o['wall_s']}s]", flush=True)


if __name__ == "__main__":
    main()
