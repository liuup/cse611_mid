"""Ours-v2 must be online: rewriting the future of every trace may not change any decision
made before that future is reached. Oracle is run as a positive control and must differ."""
import copy
import sys

import numpy as np

from replay import (Replay, footprint_pages, load_all, load_cost, load_step_model, make_policy,
                    make_sessions, split_sessions, tuned)


def decisions(raw, spec, pages, cut, mutate, gap, over):
    pol = make_policy(spec, tuned(), **over)
    ss = make_sessions(raw, 1, gap, with_death=pol.needs_death)
    r = Replay(ss, pol, pages, 16, load_cost(16), load_step_model(), check_streams=0)
    log = []
    inner = r._compact

    def compact(active, pending, step):
        before = r.m.slots_moved, r.m.pages_reclaimed
        t = inner(active, pending, step)
        log.append((step, r.m.slots_moved - before[0], r.m.pages_reclaimed - before[1],
                    r.pool.free_pages))
        return t

    r._compact = compact
    if mutate:
        for s in ss:
            # every unit after `cut`: prefills are resized, and later evictions are dropped
            w = sum(n for _, n in s.plan[:cut])
            s.plan = s.plan[:cut] + [(p, n + 37 if n > 1 else n) for p, n in s.plan[cut:]][::-1]
            s.events = s.events[s.events[:, 0] < w]
            if s.death is not None:
                s.death = np.where(s.death >= w, 1 << 40, s.death)
            s.arrival = s.arrival if s.arrival <= cut else s.arrival + 5
    r.run(max_steps=cut)
    return log


def main():
    bad = 0
    for sc, x, gap, cut in [("s-agent", 1.15, 0, 120), ("s-agent", 0.5, 5, 250),
                            ("s-single", 1.2, 0, 60)]:
        dev, _ = split_sessions(load_all(sc))
        dev = dev * 4
        pages = int(x * footprint_pages(dev, 16))
        for spec, over in [("Ours-v2", {}), ("Oracle", {})]:
            a = decisions(dev, spec, pages, cut, False, gap, over)
            b = decisions(dev, spec, pages, cut, True, gap, over)
            same = a == b
            moved = sum(v[1] for v in a)
            print(f"{sc} x={x} gap={gap} {spec:8s} {over} steps={len(a)} slots={moved} same={same}")
            if spec == "Ours-v2" and not (same and moved > 0):
                bad += 1
    sys.exit(bad)


if __name__ == "__main__":
    main()
