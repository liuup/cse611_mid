"""Baselines in the load sweep: session arrival gap (steps between arrivals) at a fixed pool.
Ours is run by run_v2.py.

Smaller gap = more sessions contending at once. Test split, S-agent, 3 seeds.
"""
import argparse

from replay import (append_row, done_keys, footprint_pages, load_all, make_policy, run_cell,
                    split_sessions, tuned)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--pool-x", type=float, default=0.6,
                    help="pool as a multiple of the all-sessions footprint")
    ap.add_argument("--gaps", default="0,10,20,40,80,160")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--policies", default="Never,Eager-per-turn,Every-step,Oracle")
    ap.add_argument("--out", default="results/e5/e5_load.csv")
    a = ap.parse_args()
    raw = load_all("s-agent")
    _, test = split_sessions(raw)
    pages = int(a.pool_x * footprint_pages(test, a.page_size))
    tune = tuned()
    done = done_keys(a.out, ["gap", "policy", "seed"])
    for gap in [int(v) for v in a.gaps.split(",")]:
        for pol in a.policies.split(","):
            for seed in [int(v) for v in a.seeds.split(",")]:
                if (str(gap), pol, str(seed)) in done:
                    continue
                o = run_cell(test, make_policy(pol, tune), pages, a.page_size,
                             order_seed=seed, arrival_gap=gap)
                o.update(policy=pol, gap=gap, seed=seed, pool_x=a.pool_x, pool_pages=pages)
                append_row(a.out, o)
                print(f"gap={gap:<4} {pol:15s} s={seed} done={o['completed']:>2} "
                      f"dead={int(o['deadlocked'])} sess/s={o['sessions_per_s']:.3f} "
                      f"tok/s={o['throughput_tok_s']:7.0f} p99={o['tpot_p99_ms']:7.1f}ms "
                      f"[{o['wall_s']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
