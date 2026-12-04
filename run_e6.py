"""E6 ablation and sensitivity of Ours, test split, S-agent, 3 seeds.

  ablation : each of the six components disabled in turn, plus all six disabled
  estimator: remaining-length estimate = conservative prior / oracle / oracle x (1 +- 25%, 50%)
  page     : page size 16 / 32 / 64 for Never, Eager-per-turn and Ours
"""
import argparse

from replay import (append_row, done_keys, footprint_pages, load_all, make_policy, run_cell,
                    split_sessions, tuned)

COMPONENTS = ["victim_selection", "break_even", "pressure", "byte_cap", "hysteresis",
              "skip_near_finish"]


def variants():
    out = [("ablation", "Ours (full)", "Ours", {})]
    for c in COMPONENTS:
        out.append(("ablation", f"Ours −{c}", "Ours", {"enabled": {c: False}}))
    out.append(("ablation", "Ours −all", "Ours", {"enabled": {c: False for c in COMPONENTS}}))
    for est in ["prior", "oracle", "noise:0.25", "noise:0.5"]:
        out.append(("estimator", f"estimator={est}", "Ours", {"estimator": est}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="1.1,1.3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/e6/e6_ablation.csv")
    a = ap.parse_args()
    raw = load_all("s-agent")
    _, test = split_sessions(raw)
    tune = tuned()
    done = done_keys(a.out, ["study", "label", "pool_x", "page_size", "seed"])
    jobs = [(st, lab, spec, over, x, 16) for st, lab, spec, over in variants()
            for x in [float(v) for v in a.pools.split(",")]]
    jobs += [("page", f"{pol} page={P}", pol, {}, 1.3, P)
             for P in (16, 32, 64) for pol in ("Never", "Eager-per-turn", "Ours")]
    for st, lab, spec, over, x, P in jobs:
        for seed in [int(v) for v in a.seeds.split(",")]:
            if (st, lab, str(x), str(P), str(seed)) in done:
                continue
            pages = int(x * footprint_pages(test, P))
            o = run_cell(test, make_policy(spec, tune, **over), pages, P, order_seed=seed)
            o.update(study=st, label=lab, pool_x=x, page_size=P, seed=seed, pool_pages=pages)
            append_row(a.out, o)
            print(f"{st:9s} {lab:28s} x={x} P={P} s={seed} done={o['completed']:>2}/{o['admitted']:<2} "
                  f"dead={int(o['deadlocked'])} sess/s={o['sessions_per_s']:.3f} "
                  f"MB/1k={o['mb_moved_per_1k_tokens']:7.2f} [{o['wall_s']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
