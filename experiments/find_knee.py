#!/usr/bin/env python3
"""Find the saturation knee from a vanilla/top-k probe result dir and emit an
adjusted arrival-rate ladder bracketing it.

Saturation = the achieved request_throughput plateau (server capacity). The
offered request_rate can exceed it (requests queue). We take the max achieved
throughput as the knee and place 5 points at 0.6/0.85/1.0/1.2/1.5x of it so the
measured sweep straddles the knee where load-balancing gains appear.
"""

import glob
import json
import os
import re
import sys

d = sys.argv[1]
pts = []
for f in glob.glob(os.path.join(d, "bench_*.json")):
    if re.search(r"\.contaminated\d*\.json$", f):
        continue  # health-gate quarantined window; clean rerun sits beside it
    try:
        with open(f, encoding="utf-8") as source:
            j = json.load(source)
    except Exception:
        continue
    ar, rt = j.get("request_rate"), j.get("request_throughput")
    if ar is None or rt is None:
        continue
    pts.append((float(ar), float(rt)))
pts.sort()
if not pts:
    print("4 8 12 16 20")
    sys.exit(0)
sat = max(rt for _, rt in pts)  # achieved capacity (knee)


def rnd(x):
    return max(1, int(round(x)))


ladder = sorted(set(rnd(sat * f) for f in (0.6, 0.85, 1.0, 1.2, 1.5)))
print(" ".join(str(x) for x in ladder))
offered_to_achieved = [(a, round(r, 1)) for a, r in pts]
print(
    f"[knee] sat_throughput={sat:.1f} req/s  offered->achieved={offered_to_achieved}",
    file=sys.stderr,
)
