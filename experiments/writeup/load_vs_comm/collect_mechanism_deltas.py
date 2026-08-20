#!/usr/bin/env python3
"""Aggregate the n2x4-dp8 controlled-profiling campaign (job 39501108) into
one CSV row per (arm, model, dataset, prompts_per_rank) cell.

Reads each cell's reanalyzed analysis/summary.json (and analysis_reversed/),
averages the paired per-decode-step deltas over the 8 rank pairs, and keeps
the byte-attribution split (volume-predicted vs skew residual) that separates
the comm-only and post-balance mechanisms.

Usage:
    python collect_mechanism_deltas.py \
        [--campaign-dir /n/netscratch/yu_lab/Lab/hyizhan/profiling/deepep-ll-n2x4-dp8-39501108/controlled-profiling] \
        [--out mechanism_deltas.csv]
"""

import argparse
import csv
import glob
import json
import os
import statistics as st

DEFAULT_CAMPAIGN = (
    "/n/netscratch/yu_lab/Lab/hyizhan/profiling/"
    "deepep-ll-n2x4-dp8-39501108/controlled-profiling"
)


def cell_metrics(summary_path):
    """Rank-pair means of the paired decode-step deltas for one analysis."""
    if not os.path.exists(summary_path):
        return None
    s = json.load(open(summary_path))
    p = s["paired"]
    if not p.get("valid"):
        return None
    rps = p["rank_pairs"]

    def mean(fn):
        vals = [fn(rp) for rp in rps.values() if fn(rp) is not None]
        return st.mean(vals) if vals else None

    acc = "accounting_exact_decode_mean_ms"
    out = {
        "d_wall_ms": mean(lambda rp: rp[acc]["d_step_wall"]),
        "d_comm_ms": mean(lambda rp: rp[acc]["d_comm_only"]),
        "d_idle_ms": mean(lambda rp: rp[acc]["d_gpu_idle"]),
        "d_non_moe_ms": mean(lambda rp: rp[acc]["d_non_moe_excl"]),
        "d_other_moe_ms": mean(lambda rp: rp[acc]["d_other_moe_excl"]),
        "d_dispatch_ms": mean(
            lambda rp: rp["delta_stats_decode"]["comm_dispatch_active"]["mean"]
        ),
        "d_combine_ms": mean(
            lambda rp: rp["delta_stats_decode"]["comm_combine_active"]["mean"]
        ),
        "d_wire_MB": mean(
            lambda rp: rp["byte_attribution_decode"]["mean_d_wire_bytes"]
        )
        / 1e6,
        "d_tokens_remote": mean(
            lambda rp: rp["byte_attribution_decode"]["mean_d_tokens_remote"]
        ),
        "vol_pred_ms": mean(
            lambda rp: rp["byte_attribution_decode"]["volume_predicted_d_comm_ms"]
        ),
        "skew_resid_ms": mean(
            lambda rp: rp["byte_attribution_decode"]["skew_latency_residual_ms"]
        ),
        "base_bw_GBps": mean(
            lambda rp: rp["byte_attribution_decode"][
                "baseline_effective_bandwidth_GBps"
            ]
        ),
    }
    base_wall, base_comm = [], []
    for name, r in s["ranks"].items():
        if name.startswith("A/"):
            d = r["decode"]
            base_wall.append(d["step_wall_ms"] / d["steps"])
            base_comm.append(d["comm_only_ms_stats"]["mean"])
    out["base_wall_ms"] = st.mean(base_wall)
    out["base_comm_ms"] = st.mean(base_comm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", default=DEFAULT_CAMPAIGN)
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__) or ".", "mechanism_deltas.csv"),
    )
    args = ap.parse_args()

    rows = []
    for arm_dir, arm in (("laser-load", "load"), ("laser-comm", "comm")):
        for cell in sorted(glob.glob(f"{args.campaign_dir}/{arm_dir}/*")):
            name = os.path.basename(cell)
            parts = name.split("-")
            model, dataset = parts[0], parts[1]
            bpr = int(next(p for p in parts if p.startswith("bpr"))[3:])
            fwd = cell_metrics(f"{cell}/analysis/summary.json")
            rev = cell_metrics(f"{cell}/analysis_reversed/summary.json")
            if fwd is None:
                print(f"skipping invalid cell {arm_dir}/{name}")
                continue
            row = {
                "arm": arm,
                "model": model,
                "dataset": dataset,
                "prompts_per_rank": bpr,
                "d_wall_rev_ms": round(rev["d_wall_ms"], 3) if rev else "",
            }
            for k, v in fwd.items():
                row[k] = round(v, 3)
            row["d_wall_pct"] = round(100 * fwd["d_wall_ms"] / fwd["base_wall_ms"], 2)
            row["d_comm_pct"] = round(100 * fwd["d_comm_ms"] / fwd["base_comm_ms"], 2)
            rows.append(row)

    cols = [
        "arm", "model", "dataset", "prompts_per_rank",
        "base_wall_ms", "base_comm_ms",
        "d_wall_ms", "d_wall_rev_ms", "d_wall_pct",
        "d_comm_ms", "d_comm_pct", "d_dispatch_ms", "d_combine_ms",
        "d_wire_MB", "d_tokens_remote", "vol_pred_ms", "skew_resid_ms",
        "base_bw_GBps", "d_other_moe_ms", "d_non_moe_ms", "d_idle_ms",
    ]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
