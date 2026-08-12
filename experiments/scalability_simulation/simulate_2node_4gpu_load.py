#!/usr/bin/env python3
"""LOAD variant (post-balance-only) — rank load-imbalance projection.

For the load/post-balance variant the relevant quantity is EP-rank load
imbalance (max-rank-load / mean-rank-load = the straggler that sets MoE step
time), NOT communication. This replays existing traces and reports, per rank
count, the baseline Top-k rank imbalance vs the post-balance-only imbalance
(Top-k assignment, then the hard EP-rank rebalance confined to each token's
accuracy pool of width m) and the reduction.

Rank imbalance is independent of node grouping, so the 8-rank column IS the
2-node x 4-GPU deployment. 2- and 4-rank columns show the scaling: per-expert
skew averages out with few ranks and re-emerges as rank skew as ranks grow —
which is why the load variant needs high expert parallelism to pay off.
Reuses the validated simulate_scalability primitives.
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from simulate_scalability import (  # noqa: E402
    ModelSpec,
    apply_post_balance,
    baseline_conditional_flows,
    clean_trace_records,
    flow_metrics,
    maximum_entropy_expert_distribution,
    read_jsonl,
    stratified_sample,
)

LOG_DIRS = [REPO / "experiments" / "balancing_log", HERE / "expanded_traces"]
RANK_COUNTS = [2, 4, 8]  # 8 = 2 nodes x 4 GPUs/node
CAP_FACTOR = 1.1
MAX_RECORDS = 256
MODELS = {
    "mixtral": dict(num_experts=8, top_k=2, max_candidates=6, m=5, moe_layers=32),
    "deepseek": dict(num_experts=64, top_k=6, max_candidates=12, m=9, moe_layers=27),
    "qwen": dict(num_experts=128, top_k=8, max_candidates=16, m=12, moe_layers=48),
}
DATASETS = ["gsm8k", "humaneval", "mmlu", "arc_easy", "arc_challenge"]


def find(name):
    for d in LOG_DIRS:
        if (d / name).is_file():
            return d / name
    return None


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    rows = []
    for model, c in MODELS.items():
        for ds in DATASETS:
            bp = find(f"{model}-{ds}-topk_moe_chunked_log.jsonl")
            if not bp:
                print(f"  skip {model}/{ds}")
                continue
            spec = ModelSpec(
                name=model,
                num_experts=c["num_experts"],
                top_k=c["top_k"],
                max_candidates=c["max_candidates"],
                m_choices=c["m"],
                moe_layers=c["moe_layers"],
                baseline_log=bp.name,
                comm_log="",
            )
            records = stratified_sample(
                clean_trace_records(read_jsonl(bp), warmup_steps=5, trace_fraction=0.6),
                MAX_RECORDS,
            )
            # per rank-count median imbalance (topk baseline vs post-balance-only)
            acc = {G: {"tk": [], "pb": []} for G in RANK_COUNTS}
            for rec in records:
                probs, _ = maximum_entropy_expert_distribution(rec, spec)
                for G in RANK_COUNTS:
                    gpn = (
                        4 if G == 8 else G
                    )  # node grouping (no effect on rank imbalance)
                    base = baseline_conditional_flows(probs, G, gpus_per_node=gpn)
                    tk = flow_metrics(base, spec.top_k, gpus_per_node=gpn)[
                        "rank_imbalance"
                    ]
                    pbflow, _ = apply_post_balance(
                        base, CAP_FACTOR, candidate_width=spec.m_choices
                    )
                    pb = flow_metrics(pbflow, spec.top_k, gpus_per_node=gpn)[
                        "rank_imbalance"
                    ]
                    acc[G]["tk"].append(tk)
                    acc[G]["pb"].append(pb)
            row = {"model": model, "dataset": ds}
            for G in RANK_COUNTS:
                tk, pb = med(acc[G]["tk"]), med(acc[G]["pb"])
                excess = (tk - pb) / (tk - 1.0) * 100 if tk > 1.0 + 1e-9 else 0.0
                row[f"topk_imb_{G}"] = tk
                row[f"pbonly_imb_{G}"] = pb
                row[f"excess_removed_pct_{G}"] = excess
            rows.append(row)

    print(
        "\n=== LOAD variant (post-balance-only): EP-rank load imbalance (max/mean) ==="
    )
    print(
        "    8 ranks = 2 nodes x 4 GPUs/node.  'exc%' = fraction of "
        "excess-above-1.0 removed by post-balance.\n"
    )
    hdr = (
        f"{'model':9}{'dataset':13}| {'2 ranks (topk->pb)':22}| "
        f"{'4 ranks (topk->pb)':22}| {'8=2x4 (topk->pb, exc%)':26}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        c2 = f"{r['topk_imb_2']:.2f}->{r['pbonly_imb_2']:.2f}"
        c4 = f"{r['topk_imb_4']:.2f}->{r['pbonly_imb_4']:.2f}"
        c8 = (
            f"{r['topk_imb_8']:.2f}->{r['pbonly_imb_8']:.2f} "
            f"({r['excess_removed_pct_8']:.0f}%)"
        )
        print(f"{r['model']:9}{r['dataset']:13}| {c2:22}| {c4:22}| {c8:26}")

    print("\n=== per-model mean at 8 ranks (2 nodes x 4 GPUs) ===")
    for model in MODELS:
        mr = [r for r in rows if r["model"] == model]
        if not mr:
            continue
        print(
            f"{model:9} topk imbalance={med([r['topk_imb_8'] for r in mr]):.2f}  "
            f"-> post-balance={med([r['pbonly_imb_8'] for r in mr]):.2f}  "
            f"(excess removed {med([r['excess_removed_pct_8'] for r in mr]):.0f}%)"
        )

    out = HERE / "results" / "load_imbalance_2node4gpu.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
