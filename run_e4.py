"""Baselines over pool size: policies x pool size x arrival-order seed, test split.
Ours is run by run_v2.py.

Pool sizes are multiples of the test split's minimum footprint (every session at its
eviction budget, perfectly compacted). One row per run; the sweep resumes.
"""
import argparse

from replay import (append_row, done_keys, footprint_pages, load_all, make_policy, run_cell,
                    split_sessions, tuned)

POLICIES = ["Never", "Eager-per-turn", "Every-step", "Periodic (best)", "Threshold (best)",
            "Oracle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="s-agent")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--pools", default="1.1,1.2,1.3,1.4,1.5,1.7,2.0")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"results/e4/e4_main_{a.scenario}.csv"

    raw = load_all(a.scenario)
    _, test = split_sessions(raw)
    fp = footprint_pages(test, a.page_size)
    tune = tuned()
    done = done_keys(out, ["pool_x", "policy", "seed"])
    print(f"{a.scenario}: test={len(test)} footprint={fp} pages "
          f"({fp * a.page_size * 512 / 2**30:.2f} GB) | {len(done)} cells done", flush=True)
    for x in [float(v) for v in a.pools.split(",")]:
        for pol in a.policies.split(","):
            for seed in [int(v) for v in a.seeds.split(",")]:
                if (str(x), pol, str(seed)) in done:
                    continue
                pages = int(x * fp)
                o = run_cell(test, make_policy(pol, tune), pages, a.page_size, order_seed=seed)
                o.update(policy=pol, pool_x=x, pool_pages=pages,
                         pool_gb=pages * a.page_size * 512 / 2**30, seed=seed,
                         page_size=a.page_size, scenario=a.scenario, n_sessions=len(test))
                append_row(out, o)
                print(f"x={x:<4} {pol:17s} s={seed} done={o['completed']:>2}/{o['admitted']:<2} "
                      f"dead={int(o['deadlocked'])} sess/s={o['sessions_per_s']:.3f} "
                      f"MB/1k={o['mb_moved_per_1k_tokens']:7.2f} p99={o['tpot_p99_ms']:7.1f}ms "
                      f"chk={o['checks']} [{o['wall_s']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
