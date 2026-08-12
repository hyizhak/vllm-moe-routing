#!/usr/bin/env python3
"""Combined variant at 2 nodes x 4 GPUs/node: comm/locality + post-balance.

Reports BOTH metrics — cross-node communication fraction (inter_node) and
EP-rank load imbalance (max/mean) — for four methods, to see whether combining
locality with post-balancing captures both wins or hits the comm-vs-load
tension:

  topk              : plain top-k (baseline)
  comm-only         : LASER hierarchical locality (the comm variant)
  post-balance-only : top-k then hard EP-rank rebalance (the load variant)
  combined          : comm/locality assignment THEN post-balance (post_balance mode)

8 ranks = 2 nodes x 4 GPUs/node (node = rank//4). Reuses validated primitives;
topk/comm/combined come from simulate_model, post-balance-only is top-k->balance.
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
    simulate_model,
    stratified_sample,
)

LOG_DIRS = [REPO / "experiments" / "balancing_log", HERE / "expanded_traces"]
GPN, GPUS = 4, 8  # 2 nodes x 4 GPUs/node
CAP, MAXREC = 1.1, 256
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
            cp = find(
                f"{model}-{ds}-laser-comm-only-{c['max_candidates']}-{c['m']}_moe_chunked_log.jsonl"
            )
            if not bp or not cp:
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
                comm_log=cp.name,
            )
            base_rec = clean_trace_records(
                read_jsonl(bp), warmup_steps=5, trace_fraction=0.6
            )
            comm_rec = clean_trace_records(
                read_jsonl(cp), warmup_steps=5, trace_fraction=0.6
            )
            srows, _ = simulate_model(
                spec, base_rec, comm_rec, [GPUS], CAP, MAXREC, gpus_per_node=GPN
            )
            agg = {}  # method -> {imb:[], xn:[]}
            for r in srows:
                d = agg.setdefault(r["method"], {"imb": [], "xn": []})
                d["imb"].append(float(r["rank_imbalance"]))
                d["xn"].append(float(r["inter_node_fraction"]))
            # post-balance-only: top-k -> balance (manual)
            pbo_imb, pbo_xn = [], []
            for rec in stratified_sample(base_rec, MAXREC):
                probs, _ = maximum_entropy_expert_distribution(rec, spec)
                b = baseline_conditional_flows(probs, GPUS, gpus_per_node=GPN)
                pb, _ = apply_post_balance(b, CAP, candidate_width=spec.m_choices)
                m = flow_metrics(pb, spec.top_k, gpus_per_node=GPN)
                pbo_imb.append(m["rank_imbalance"])
                pbo_xn.append(m["inter_node_fraction"])
            rows.append(
                dict(
                    model=model,
                    dataset=ds,
                    topk_imb=med(agg["topk"]["imb"]),
                    topk_xn=med(agg["topk"]["xn"]),
                    comm_imb=med(agg["comm_cost"]["imb"]),
                    comm_xn=med(agg["comm_cost"]["xn"]),
                    pbonly_imb=med(pbo_imb),
                    pbonly_xn=med(pbo_xn),
                    comb_imb=med(agg["comm_cost_post_balance"]["imb"]),
                    comb_xn=med(agg["comm_cost_post_balance"]["xn"]),
                )
            )

    def block(title, keyset):
        print(
            f"\n=== {title} — qwen per dataset + per-model means (2 nodes x 4 GPUs) ==="
        )
        print(
            f"{'model':9}{'dataset':13}{'topk':10}{'comm-only':11}{'pb-only':10}{'combined':10}"
        )
        for r in [x for x in rows if x["model"] == "qwen"] + [None]:
            if r is None:
                print("-" * 63)
                continue
            print(
                f"{r['model']:9}{r['dataset']:13}"
                f"{r[keyset[0]]:<10.3f}{r[keyset[1]]:<11.3f}{r[keyset[2]]:<10.3f}{r[keyset[3]]:<10.3f}"
            )
        for model in MODELS:
            mr = [x for x in rows if x["model"] == model]
            if not mr:
                continue
            means = [med([x[key] for x in mr]) for key in keyset]
            print(
                f"{model:9}{'(mean)':13}"
                f"{means[0]:<10.3f}{means[1]:<11.3f}"
                f"{means[2]:<10.3f}{means[3]:<10.3f}"
            )

    block(
        "RANK LOAD IMBALANCE (max/mean; lower=better)",
        ("topk_imb", "comm_imb", "pbonly_imb", "comb_imb"),
    )
    block(
        "CROSS-NODE COMM FRACTION (lower=better)",
        ("topk_xn", "comm_xn", "pbonly_xn", "comb_xn"),
    )

    out = HERE / "results" / "combined_2node4gpu.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
