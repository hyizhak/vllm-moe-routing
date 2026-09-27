#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble the LASER-Load bottleneck breakdown's data into this directory.

Like the other writeup dirs, the report keeps its own copies of the summaries
behind its figures so it can be re-plotted without the profiling/serving trees
it came from (those live on netscratch and are gitignored).

  step_ledger.csv    Fig 1  exact per-step accounting, pb and comm, both directions
  comm_split.csv     Fig 2  volume/skew and dispatch/combine splits of the comm delta
  step_dists.csv     Fig 3  per-step delta distributions (tax vs win vs net)
  serving_ladder.csv Fig 4  the 4-cell eager serving ladder, vanilla + pb + comm
  batch_curve.csv    Fig 4  replay step-time anchors vs decode tokens per rank

Sources (all eager, Qwen3-30B-A3B, C=32/m=22):
  profiling/prof-pb-eager-qwen-{gsm8k,humaneval}              bpr256 pb   (48316076/84)
  profiling/prof-pbcomm-eager-qwen-{gsm8k,humaneval}-bpr512   bpr512 pb+comm (48680944/48)
  profiling/prof-comm-eager-qwen-{gsm8k,humaneval}           bpr256 comm (48736702/04)
  profiling/deepep-ll-final-eager-{45247212,45247216,45644186,46318414}  serving ladder

Usage:
  .venv/bin/python experiments/writeup/laser_load_bottleneck/collect_bottleneck_data.py
"""

from __future__ import annotations

import csv
import glob
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRATCH = Path("/n/netscratch/yu_lab/Lab/hyizhan/profiling")

# (cell key, root, per-rank prompt batch, dataset)
PROF_CELLS = [
    ("bpr256/gsm8k", "prof-pb-eager-qwen-gsm8k", 256, "gsm8k"),
    ("bpr256/humaneval", "prof-pb-eager-qwen-humaneval", 256, "humaneval"),
    ("bpr512/gsm8k", "prof-pbcomm-eager-qwen-gsm8k-bpr512", 512, "gsm8k"),
    ("bpr512/humaneval", "prof-pbcomm-eager-qwen-humaneval-bpr512", 512, "humaneval"),
    # comm at bpr256 is its own pair of roots: the bpr256 capture (48316076/84)
    # ran PROF_VARIANTS=post-balance-only, so the comm arm at that batch was
    # captured separately (48736702/04, analysed by 48736703/05).  Same cell
    # key as the pb roots above -- each root holds only one arm, so the globs
    # below do not collide and the two arms land as separate rows.
    ("bpr256/gsm8k", "prof-comm-eager-qwen-gsm8k", 256, "gsm8k"),
    ("bpr256/humaneval", "prof-comm-eager-qwen-humaneval", 256, "humaneval"),
]
ARMS = ("laser-load", "laser-comm")
DIRECTIONS = (("analysis", "forward"), ("analysis_reversed", "reversed"))

# The A arm of every pairing is the shared replay_base, so every delta below is
# laser - base.  Verified per cell in collect(): a run whose A is not the base
# would invert every sign in the ledger.
LEDGER_KEYS = ("d_comm_only", "d_other_moe_excl", "d_compute_active",
               "d_non_moe_excl", "d_gpu_idle", "d_step_wall")
DIST_METRICS = ("other_moe_active", "comm_active", "comm_combine_active",
                "comm_dispatch_active", "wall")
DIST_STATS = ("mean", "p50", "p90", "p95", "p99", "frac_negative", "frac_positive", "n")

SERVING_JOBS = ("deepep-ll-final-eager-45247212", "deepep-ll-final-eager-45247216",
                "deepep-ll-final-eager-45644186", "deepep-ll-final-eager-45644189",
                "deepep-ll-final-eager-46318414")
SERVING_FIELDS = ("mean_e2el_ms", "mean_ttft_ms", "median_ttft_ms", "mean_tpot_ms",
                  "p99_itl_ms", "mean_itl_ms", "output_throughput",
                  "steady_concurrency_plateau", "steady_concurrency_drift",
                  "steady_state_valid", "probe_post_tpot_ms", "sent_requests",
                  "completed", "request_rate", "max_concurrency")
DP_RANKS = 8


def write(name: str, rows: list[dict]) -> None:
    if not rows:
        raise SystemExit(f"no rows for {name} -- check the source trees on netscratch")
    path = HERE / name
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}  ({len(rows)} rows)")


def base_steps(cell_dir: Path) -> dict[str, float]:
    """Baseline decode-step means, averaged over the per-node A.steps.csv.

    A.steps.csv is the replay_base side of the pairing, so these are vanilla's
    absolute numbers -- the anchor every relative claim in the report hangs on.
    """
    cols = ("step_wall_ms", "moe_wall_ms", "comm_active_ms", "combine_sum_ms",
            "dispatch_sum_ms", "compute_sum_ms", "tokens")
    acc: dict[str, list[float]] = {c: [] for c in cols}
    for path in sorted(cell_dir.glob("node*/A.steps.csv")):
        rows = [r for r in csv.DictReader(path.open()) if r.get("phase") == "decode"]
        for c in cols:
            acc[c].extend(float(r[c]) for r in rows if r.get(c) not in (None, "", "None"))
    return {f"base_{c}": (st.mean(v) if v else "") for c, v in acc.items()}


def collect_profiling() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    ledger, split, dists, curve = [], [], [], []
    for cell, root, bpr, ds in PROF_CELLS:
        for arm in ARMS:
            for subdir, direction in DIRECTIONS:
                hits = sorted(glob.glob(
                    str(SCRATCH / root / "controlled-profiling" / arm / "*" / subdir / "paired.json")))
                if not hits:
                    continue
                paired = json.loads(Path(hits[0]).read_text())
                pairs = {k: v for k, v in paired.get("rank_pairs", {}).items()
                         if isinstance(v, dict) and "accounting_exact_decode_mean_ms" in v}
                if not pairs:
                    continue
                nodes = paired.get("nodes", {})
                a_report = next(iter(nodes.values()))["a"]["report"]
                if "replay_base" not in a_report:
                    raise SystemExit(f"{hits[0]}: A side is not replay_base; signs would invert")
                valid = [bool(n.get("valid")) for n in nodes.values()]
                base = base_steps(Path(hits[0]).parent)

                def mean_of(path: tuple[str, ...]) -> float:
                    vals = []
                    for v in pairs.values():
                        node = v
                        for key in path:
                            node = node.get(key, {}) if isinstance(node, dict) else {}
                        if isinstance(node, (int, float)):
                            vals.append(float(node))
                    return st.mean(vals) if vals else float("nan")

                arm_short = "pb" if arm == "laser-load" else "comm"
                common = dict(cell=cell, bpr=bpr, dataset=ds, arm=arm_short,
                              direction=direction, n_rankpairs=len(pairs),
                              nodes_valid=sum(valid), nodes_total=len(valid))

                row = dict(common)
                row.update({k: round(mean_of(("accounting_exact_decode_mean_ms", k)), 4)
                            for k in LEDGER_KEYS})
                row.update({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in base.items()})
                ledger.append(row)

                split.append(dict(
                    common,
                    d_comm_active=round(mean_of(("byte_attribution_decode", "mean_d_comm_active_ms")), 4),
                    vol_pred_ms=round(mean_of(("byte_attribution_decode", "volume_predicted_d_comm_ms")), 4),
                    skew_resid_ms=round(mean_of(("byte_attribution_decode", "skew_latency_residual_ms")), 4),
                    d_wire_MB=round(mean_of(("byte_attribution_decode", "mean_d_wire_bytes")) / 1e6, 4),
                    base_bw_GBps=round(mean_of(("byte_attribution_decode", "baseline_effective_bandwidth_GBps")), 4),
                    d_dispatch_ms=round(mean_of(("delta_stats_decode", "comm_dispatch_active", "mean")), 4),
                    d_combine_ms=round(mean_of(("delta_stats_decode", "comm_combine_active", "mean")), 4),
                ))

                for metric in DIST_METRICS:
                    d = dict(common, metric=metric)
                    for stat in DIST_STATS:
                        d[stat] = round(mean_of(("delta_stats_decode", metric, stat)), 4)
                    dists.append(d)

                # Fig 4 anchors: only the pb forward/reversed runs carry a base
                # curve we then extrapolate to the serving batch.
                if arm_short == "pb" and base.get("base_tokens"):
                    curve.append(dict(
                        dataset=ds, bpr=bpr, direction=direction,
                        tokens_per_rank=round(base["base_tokens"], 2),
                        vanilla_step_ms=round(base["base_step_wall_ms"], 4),
                        pb_step_ms=round(base["base_step_wall_ms"]
                                         + mean_of(("accounting_exact_decode_mean_ms", "d_step_wall")), 4),
                    ))
    return ledger, split, dists, curve


def collect_serving() -> list[dict]:
    rows = []
    for job in SERVING_JOBS:
        for f in glob.glob(str(SCRATCH / job / "serving-grid" / "*" / "*" / "*" / "*" / "bench_*.json")):
            parts = f.split("/")
            i = parts.index("serving-grid")
            ds, arm_dir, cfg = parts[i + 1], parts[i + 2], parts[-2]
            # Every arm directory also holds a copy of that job's shared vanilla
            # run.  Keying the arm off the config dir -- not the parent -- is what
            # stops the plotter reading vanilla as a replicate of each arm.
            arm = arm_dir if "laser" in cfg else "vanilla"
            topo = "n4x2" if "n4x2" in cfg else ("n2x4" if "n2x4" in cfg else "?")
            d = json.loads(Path(f).read_text())
            if d.get("health_contaminated"):
                continue
            plateau = d.get("steady_concurrency_plateau")
            rows.append(dict(
                job=job, topo=topo, dataset=ds, arm=arm,
                ar=d.get("request_rate"),
                tokens_per_rank=(round(plateau / DP_RANKS, 2) if plateau else ""),
                **{k: d.get(k) for k in SERVING_FIELDS},
            ))
    # Dedupe the shared vanilla: one row per (topo, dataset, ar), first job wins.
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r["topo"], r["dataset"], r["arm"], r["ar"] or 0, r["job"])):
        key = (r["topo"], r["dataset"], r["arm"], r["ar"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def main() -> None:
    ledger, split, dists, curve = collect_profiling()
    write("step_ledger.csv", ledger)
    write("comm_split.csv", split)
    write("step_dists.csv", dists)
    write("batch_curve.csv", curve)
    write("serving_ladder.csv", collect_serving())


if __name__ == "__main__":
    main()
