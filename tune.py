"""Tune the baselines on the dev split, then freeze them (results/tune/tuned.json).

Tuned here, on dev sessions only: Periodic T and Threshold theta. The test split is
used for every reported result. Selection key, in order: sessions completed, then
session goodput, then fewer bytes moved.
"""
import argparse
import json
import os

from replay import TUNED, append_row, footprint_pages, load_all, make_policy, run_cell, split_sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="s-agent")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--pool-x", default="1.15,1.4", help="dev pools, x minimum footprint")
    ap.add_argument("--out", default="results/tune/tune_grid.csv")
    a = ap.parse_args()

    dev, test = split_sessions(load_all(a.scenario))
    fp = footprint_pages(dev, a.page_size)
    pools = [float(x) for x in a.pool_x.split(",")]
    print(f"dev={len(dev)} test={len(test)} footprint={fp} pages")
    if os.path.exists(a.out):
        os.remove(a.out)

    def score(spec):
        rows = []
        for x in pools:
            o = run_cell(dev, make_policy(spec), int(x * fp), a.page_size, check_streams=2)
            o.update(spec=spec, pool_x=x)
            append_row(a.out, o)
            rows.append(o)
        tot = (sum(r["completed"] for r in rows), round(sum(r["sessions_per_s"] for r in rows), 3),
               -sum(r["mb_moved_per_1k_tokens"] for r in rows))
        print(f"  {spec:18s} -> {tot}", flush=True)
        return tot

    best_T = max([8, 32, 128], key=lambda T: score(f"Periodic (T={T})"))
    best_th = max([0.5, 0.7, 0.9], key=lambda th: score(f"Threshold (θ={th})"))
    out = {"periodic_T": best_T, "threshold_theta": best_th,
           "dev_sessions": [m.session_id for m, _ in dev], "dev_pool_x": pools}
    os.makedirs(os.path.dirname(TUNED), exist_ok=True)
    TUNED.write_text(json.dumps(out, indent=2))
    print("tuned:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
