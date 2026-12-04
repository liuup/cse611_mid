"""Tune every hyperparameter on the dev split, then freeze it (plan section 8).

Tuned here, on dev sessions only: Periodic T, Threshold theta, and Ours' watermarks,
byte cap and prior session length. E4-E6 report on the held-out test split.
Selection key, in order: sessions completed, then session goodput, then fewer bytes moved.
"""
import argparse, itertools, json, os

import numpy as np

from replay import (TUNED, append_row, footprint_pages, load_all, make_policy, prior_units,
                    run_cell, split_sessions)


def key(o):
    return (o["completed"], round(o["sessions_per_s"], 3), -o["mb_moved_per_1k_tokens"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="s-agent")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--pool-x", default="1.15,1.4", help="dev pools, x minimum footprint")
    ap.add_argument("--out", default="results/tune/tune_grid.csv")
    a = ap.parse_args()

    raw = load_all(a.scenario)
    dev, test = split_sessions(raw)
    prior = prior_units(dev)
    fp = footprint_pages(dev, a.page_size)
    pools = [float(x) for x in a.pool_x.split(",")]
    print(f"dev={len(dev)} test={len(test)} prior={prior:.0f} units footprint={fp} pages")
    if os.path.exists(a.out):
        os.remove(a.out)

    def score(spec, **over):
        rows = []
        for x in pools:
            o = run_cell(dev, make_policy(spec, {}, prior_units=prior, **over) if spec == "Ours"
                         else make_policy(spec), int(x * fp), a.page_size, check_streams=2)
            o.update(spec=spec, pool_x=x, **{k: str(v) for k, v in over.items()})
            append_row(a.out, o)
            rows.append(o)
        tot = (sum(r["completed"] for r in rows), round(sum(r["sessions_per_s"] for r in rows), 3),
               -sum(r["mb_moved_per_1k_tokens"] for r in rows))
        print(f"  {spec:18s} {over} -> {tot}", flush=True)
        return tot

    best_T = max([8, 32, 128], key=lambda T: score(f"Periodic (T={T})"))
    best_th = max([0.5, 0.7, 0.9], key=lambda th: score(f"Threshold (θ={th})"))
    grid = [dict(low_watermark=lo, high_watermark=hi, byte_cap_frac=cap)
            for lo, hi, cap in itertools.product([0.8, 0.9, 0.95], [0.6, 0.75], [0.002, 0.005, 0.02])
            if hi < lo]
    best = max(grid, key=lambda g: score("Ours", **g))
    out = {"periodic_T": best_T, "threshold_theta": best_th,
           "ours": dict(best, prior_units=prior), "dev_sessions": [m.session_id for m, _ in dev],
           "dev_pool_x": pools}
    os.makedirs(os.path.dirname(TUNED), exist_ok=True)
    TUNED.write_text(json.dumps(out, indent=2))
    print("tuned:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
