#!/usr/bin/env python3
"""Score LASER-Pick against a serving ladder (S1/S3 of selection_experiment_plan.md).

A serving ladder measures TPOT at fixed ARRIVAL RATE, but the heuristic
predicts step time at fixed BATCH -- and the two differ by queue feedback,
which is the whole content of claim C5.  At ar 88 pb reads +39.6% TPOT while
holding the batch at 166 seqs/rank against vanilla's 267, so most of that is
the queue draining, not a per-step gain.  So this script does not compare arms
rung by rung.  It reconstructs each arm's own step-time-vs-batch curve

    batch      = output_throughput * ITL     (Little's law over the in-flight
                                              generating population)
    step time  = median_itl_ms               (whole duration; the steady_*
                                              fields are unreliable here --
                                              steady_state_valid is False on
                                              every cell above ar 40)

and reads every arm off its own curve at a COMMON batch.  Those matched-batch
deltas are the quantity `laser_advisor.py` predicts, and the scoring calls the
advisor itself so there is exactly one implementation of the heuristic.

Two things a root will not tell you and that therefore have flags: `--nodes`
(the 4-GPU box is 2 NVLink islands, so its comm node count is 2 even though
`dpep4` reads single-node) and `--regime` (the conversion class is a property
of the box, not of the node count).  A root may also mix models and sweep
several `m` values per arm; the model is taken from the cell directory and the
largest `m` wins.

Usage:
  python backtest_variant_selection.py \\
      --root paper-serving/serving-fasrc-qwen --model qwen --ep-size 8
  python backtest_variant_selection.py \\
      --root paper-serving/serving-4gpu --model mixtral --ep-size 4 --nodes 2
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import re
from pathlib import Path

import laser_advisor as LA

DEFAULT_REGIME = "h200-deepep-ll"     # --regime overrides
TIE_FRAC = 0.005


def advisor_predict(c: dict, regime: str = DEFAULT_REGIME) -> dict[str, float | None]:
    """Predictions from the real heuristic, so there is one implementation."""
    probe = LA.Probe(model=c["model"], dataset=c["dataset"], regime=regime,
                     ep_size=c["ranks"], nodes=c["nodes"], load=c["b"],
                     wall_ms=c["wall"])
    return {p.arm: p.gain_ms for p in LA.predict(probe) if p.eligible}


def comm_share(b: float) -> float:
    """Regime prior, NOT a measurement of these runs: qwen comm-active is
    14-21 ms of a ~75 ms step at 64 seqs/rank (~0.23) and 40-45% at 512
    (writeup/load_vs_comm section 2).  Log-interpolated between them.  These
    ladders carry no sidecar, so B cannot be measured from them -- which is
    itself one of the findings."""
    return min(0.45, max(0.15, 0.23 + 0.101 * (math.log(b) - math.log(64))))


def arm_curve(pattern: str, ranks: int) -> list[tuple[float, float]]:
    """(seqs per rank, ms/step) from every bench JSON under a result dir."""
    pts = []
    for path in glob.glob(f"{pattern}/repeat-*/*.json") + glob.glob(f"{pattern}/*.json"):
        d = json.load(open(path))
        # Whole-duration stats only.  The steady_* fields are not reliable
        # here -- steady_state_valid is False on every cell above ar 40 in the
        # 2026-09-09 ladders, so the "steady window" is a saturating queue
        # rather than a steady state.
        itl = d.get("median_itl_ms")
        thr = d.get("output_throughput")
        if itl and thr:
            pts.append((thr * itl / 1000.0 / ranks, itl))
    return sorted(pts)


def read_at(pts, b):
    if not pts:
        return None
    xs = [p[0] for p in pts]
    if not xs[0] <= b <= xs[-1]:
        return None
    i = min(max(bisect.bisect_left(xs, b), 1), len(xs) - 1)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 if x1 == x0 else y0 + (y1 - y0) * (b - x0) / (x1 - x0)


def _m_choices(name: str) -> int:
    """The m in a result-dir name like ...-comm-only-32-22-dpep4-...  Roots that
    swept m carry one dir per value; we take the LARGEST, which is the served
    setting for every wired model (m22 deepseek/qwen, m5 mixtral)."""
    hits = re.findall(r"-(\d+)-(\d+)-", name)
    return max((int(m) for _c, m in hits), default=-1)


def _nodes(name: str) -> int:
    if "n4x2" in name:
        return 4
    if "n2x4" in name:
        return 2
    return 1                      # single-node (dpep2 / dpep4 / ...)


KNOWN_MODELS = ("deepseek-v2-lite", "qwen235b", "deepseek", "qwen", "mixtral",
                "llama4")


def _model_of(name: str, default: str) -> str:
    """A root can mix models (paper-serving/serving-4gpu-* holds deepseek and
    mixtral side by side), so take it from the cell dir when it says."""
    for m in KNOWN_MODELS:
        if name.startswith(m):
            return m
    return default


def collect(root: Path, ranks: int, batches, model: str = "qwen",
            nodes: int | None = None, regime: str = DEFAULT_REGIME) -> list[dict]:
    cells = []
    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        best: dict[str, tuple[int, Path]] = {}
        for sub in cell_dir.iterdir():
            if not sub.is_dir() or not sub.name.endswith("-results"):
                continue
            if "-baseline-" in sub.name:
                # A published-baseline arm (run_m_sweep --baseline-arm:
                # Ada-K / SERE / Capacity-Aware). It is neither a LASER arm
                # nor the top-k baseline, and it carries no d value, so
                # without this it would fall through to "vanilla" below and
                # compete with the real baseline for that slot.
                continue
            key = ("comm-only" if "comm-only" in sub.name else
                   "pb-only" if "pb-only" in sub.name else
                   "vanilla" if "laser" not in sub.name else None)
            if key is None:
                continue
            m = _m_choices(sub.name)
            if key not in best or m > best[key][0]:
                best[key] = (m, sub)
        arms = {k: arm_curve(str(v[1]), ranks) for k, v in best.items()}
        if not arms.get("vanilla"):
            continue
        ds = "gsm8k" if "gsm8k" in cell_dir.name else "humaneval"
        for b in batches:
            v = read_at(arms["vanilla"], b)
            if v is None:
                continue
            cells.append(dict(
                cell=cell_dir.name, regime=regime,
                model=_model_of(cell_dir.name, model), ranks=ranks,
                dataset=ds,
                nodes=nodes if nodes is not None else _nodes(cell_dir.name),
                b=b, wall=v,
                m={k: v2[0] for k, v2 in best.items()},
                measured={a: (None if not arms.get(a)
                              or read_at(arms[a], b) is None
                              else v - read_at(arms[a], b))
                          for a in ("comm-only", "pb-only")}))
    return cells


def oracle_set(c):
    scored = dict(c["measured"], vanilla=0.0)
    live = {a: g for a, g in scored.items() if g is not None}
    top = max(live.values())
    return {a for a, g in live.items() if g >= top - max(1.0, TIE_FRAC * c["wall"])}


def score(name, cells, predictor):
    hits = reg = harm = 0
    errs, realized, best_sum = [], 0.0, 0.0
    print(f"\n===== {name} =====")
    print(f"{'cell':22s}{'b':>5s}{'pick':>11s}{'oracle':>17s}{'got':>7s}{'best':>7s}"
          f"{'P.comm':>8s}{'M.comm':>8s}{'P.pb':>8s}{'M.pb':>8s}")
    for c in cells:
        pred = predictor(c)
        live = {a: g for a, g in pred.items()
                if c["measured"].get(a) is not None and g is not None}
        pick = max(live, key=live.get, default=None)
        if pick is None or live[pick] < max(1.0, 0.01 * c["wall"]):
            pick = "vanilla"
        got = 0.0 if pick == "vanilla" else c["measured"][pick]
        best = max([0.0] + [g for g in c["measured"].values() if g is not None])
        ors = oracle_set(c)
        hits += pick in ors
        reg += best - got
        harm += got < -1.0
        realized += got
        best_sum += best
        for a in ("comm-only", "pb-only"):
            if pred.get(a) is not None and c["measured"].get(a) is not None:
                errs.append((pred[a], c["measured"][a]))
        f = lambda x: f"{x:+8.1f}" if x is not None else f"{'--':>8s}"
        print(f"{c['cell']:22s}{c['b']:5d}{pick:>11s}{'/'.join(sorted(ors)):>17s}"
              f"{got:7.1f}{best:7.1f}{f(pred.get('comm-only'))}"
              f"{f(c['measured']['comm-only'])}{f(pred.get('pb-only'))}"
              f"{f(c['measured']['pb-only'])}")
    n = len(cells)
    mae = sum(abs(p - m) for p, m in errs) / len(errs) if errs else float("nan")
    sign = sum(1 for p, m in errs if (p > 0) == (m > 0))
    print(f"  pick {hits}/{n} ({100*hits/n:.0f}%)   mean regret {reg/n:.2f} ms   "
          f"harm {harm}/{n}   MAE {mae:.2f} ms   sign {sign}/{len(errs)}")
    print(f"  realized/cell {realized/n:+.2f}  |  oracle {best_sum/n:+.2f}")
    return dict(pick=hits, n=n, regret=reg / n, harm=harm, mae=mae)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--ep-size", type=int, default=8)
    ap.add_argument("--regime", default=DEFAULT_REGIME,
                    help="hardware x backend conversion class (a property of "
                         "the box, not of the node count). Shipped regimes are "
                         "listed by `laser_advisor.py --help`; a box that is "
                         "not one of them is named here and calibrated with "
                         "--regimes, not by editing the advisor.")
    ap.add_argument("--regimes", type=Path, action="append", default=[],
                    metavar="FILE",
                    help="regime calibration JSON to load before scoring "
                         f"(also read from ${LA.REGIMES_ENV})")
    ap.add_argument("--nodes", type=int, default=None,
                    help="comm node count. NOT inferable from a dir name: the "
                         "4-GPU box is 2 NVLink islands, so its comm node "
                         "count is 2 even though 'dpep4' reads single-node.")
    ap.add_argument("--batches", type=int, nargs="+", default=[64, 100, 150, 200, 250])
    ap.add_argument("--dump-cells", type=Path,
                    help="write the matched-batch cells as JSON for the refit")
    args = ap.parse_args()
    try:
        LA.load_regimes(args.regimes)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"regime file: {exc}") from exc
    if args.regime not in LA.known_regimes():
        print(f"NOTE   regime {args.regime!r} is not calibrated; every arm "
              f"will be unrankable. Known: {', '.join(LA.known_regimes())}")

    cells = collect(args.root, args.ep_size, args.batches, args.model,
                    args.nodes, args.regime)
    print(f"{len(cells)} matched-batch cells from {args.root}")
    if args.dump_cells:
        args.dump_cells.write_text(json.dumps(cells, indent=1))
        print(f"wrote {args.dump_cells}")
    score("LASER-Pick (laser_advisor.py, fitted kappa)", cells,
          lambda c: advisor_predict(c, args.regime))
    both = [c for c in cells if all(v is not None for v in c["measured"].values())]
    print("\nStatic policies over the both-arms subset "
          f"(n={len(both)}), mean ms/step:")
    for a in ("comm-only", "pb-only"):
        print(f"  always {a:11s} {sum(c['measured'][a] for c in both)/len(both):+6.2f}")
    print(f"  oracle              "
          f"{sum(max(0.0, *c['measured'].values()) for c in both)/len(both):+6.2f}")


if __name__ == "__main__":
    main()
