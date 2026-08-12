#!/usr/bin/env python3
"""Flat vs HIERARCHICAL comm cost at 2 nodes x 4 GPUs/node — cross-node fraction.

The committed simulator's comm redirect (apply_comm_cost) is FLAT: it pulls
remote traffic only to the token's OWN RANK (1/G of the experts). As G grows the
own-rank slice shrinks, so cross-node barely drops.

A HIERARCHICAL comm cost treats the whole NODE as cheap: it redirects inter-node
traffic to any same-node rank when the accuracy pool (m candidates) contains a
node-local expert. At 2x4 the node owns gpus_per_node/G = 1/2 of the experts —
the same locality the flat model had at 2 GPUs — so it recovers the 2-GPU-level
cross-node reduction instead of the degraded flat number.

Both models are calibrated identically to the measured 2-GPU redirect efficiency
(redirect_at_two); only the locality *scope* differs (own rank vs own node).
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
    apply_comm_cost,
    baseline_conditional_flows,
    clean_trace_records,
    flow_metrics,
    local_candidate_probability,
    maximum_entropy_expert_distribution,
    read_jsonl,
    stratified_sample,
    weighted_remote_fraction,
)

LOG_DIRS = [REPO / "experiments" / "balancing_log", HERE / "expanded_traces"]
GPN, GPUS = 4, 8
MAXREC = 256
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


def node_local_candidate_probability(spec, num_gpus, gpn):
    """Accuracy-pool prob that a same-NODE expert exists to redirect to."""
    if num_gpus <= spec.num_experts:
        frac = gpn / num_gpus  # node owns gpn/G of the experts
    else:
        frac = min(1.0, gpn / spec.num_experts)
    return 1.0 - (1.0 - frac) ** spec.m_choices


def apply_comm_cost_hierarchical(conditional, gpus_per_node, node_redirect):
    """Redirect `node_redirect` of INTER-node traffic onto same-node ranks."""
    G = len(conditional)
    out = [[0.0] * G for _ in range(G)]
    for s, row in enumerate(conditional):
        snode = s // gpus_per_node
        node_ranks = [r for r in range(G) if r // gpus_per_node == snode]
        for d, v in enumerate(row):
            if d // gpus_per_node == snode:  # already on-node (incl. own rank)
                out[s][d] += v
            else:  # inter-node -> keep some on-node
                moved = v * node_redirect
                out[s][d] += v - moved
                for r in node_ranks:  # spread onto the source's node
                    out[s][r] += moved / len(node_ranks)
    return out


def main():
    rows = []
    for model, c in MODELS.items():
        spec = ModelSpec(
            name=model,
            num_experts=c["num_experts"],
            top_k=c["top_k"],
            max_candidates=c["max_candidates"],
            m_choices=c["m"],
            moe_layers=c["moe_layers"],
            baseline_log="",
            comm_log="",
        )
        rank_local_2 = local_candidate_probability(spec, 2)
        rank_local_G = local_candidate_probability(spec, GPUS)
        node_local_G = node_local_candidate_probability(spec, GPUS, GPN)
        for ds in DATASETS:
            bp = find(f"{model}-{ds}-topk_moe_chunked_log.jsonl")
            cp = find(
                f"{model}-{ds}-laser-comm-only-{c['max_candidates']}-{c['m']}_moe_chunked_log.jsonl"
            )
            if not bp or not cp:
                print(f"  skip {model}/{ds}")
                continue
            base_rec = clean_trace_records(
                read_jsonl(bp), warmup_steps=5, trace_fraction=0.6
            )
            comm_rec = clean_trace_records(
                read_jsonl(cp), warmup_steps=5, trace_fraction=0.6
            )
            # measured 2-GPU redirect efficiency (how aggressively LASER redirects)
            topk_remote = weighted_remote_fraction(base_rec)
            comm_remote = weighted_remote_fraction(comm_rec)
            redirect_at_two = max(
                0.0, min(1.0, 1.0 - comm_remote / max(topk_remote, 1e-12))
            )
            # flat and hierarchical redirect fractions, same calibration
            redirect_flat = min(
                1.0, redirect_at_two * rank_local_G / max(rank_local_2, 1e-12)
            )
            redirect_node = min(
                1.0, redirect_at_two * node_local_G / max(rank_local_2, 1e-12)
            )
            tk_xn, flat_xn, hier_xn = [], [], []
            for rec in stratified_sample(base_rec, MAXREC):
                probs, _ = maximum_entropy_expert_distribution(rec, spec)
                base = baseline_conditional_flows(probs, GPUS, gpus_per_node=GPN)
                tk_xn.append(
                    flow_metrics(base, spec.top_k, gpus_per_node=GPN)[
                        "inter_node_fraction"
                    ]
                )
                flat = apply_comm_cost(base, redirect_flat)
                flat_xn.append(
                    flow_metrics(flat, spec.top_k, gpus_per_node=GPN)[
                        "inter_node_fraction"
                    ]
                )
                hier = apply_comm_cost_hierarchical(base, GPN, redirect_node)
                hier_xn.append(
                    flow_metrics(hier, spec.top_k, gpus_per_node=GPN)[
                        "inter_node_fraction"
                    ]
                )
            tk, fl, hi = med(tk_xn), med(flat_xn), med(hier_xn)
            rows.append(
                dict(
                    model=model,
                    dataset=ds,
                    topk_xn=tk,
                    flat_xn=fl,
                    hier_xn=hi,
                    flat_cut=(tk - fl) / tk * 100,
                    hier_cut=(tk - hi) / tk * 100,
                    redirect_at_two=redirect_at_two,
                )
            )

    print(
        "\n=== Cross-node comm fraction at 2 nodes x 4 GPUs: "
        "FLAT vs HIERARCHICAL redirect ===\n"
    )
    hdr = (
        f"{'model':9}{'dataset':13}{'topk':8}{'flat':8}"
        f"{'flat cut':10}{'hier':8}{'hier cut':10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model']:9}{r['dataset']:13}{r['topk_xn']:<8.3f}{r['flat_xn']:<8.3f}"
            f"{r['flat_cut']:<10.1f}{r['hier_xn']:<8.3f}{r['hier_cut']:<10.1f}"
        )
    print("\n=== per-model mean ===")
    for model in MODELS:
        mr = [r for r in rows if r["model"] == model]
        if not mr:
            continue
        flat_cut = med([r["flat_cut"] for r in mr])
        hier_cut = med([r["hier_cut"] for r in mr])
        topk_xn = med([r["topk_xn"] for r in mr])
        flat_xn = med([r["flat_xn"] for r in mr])
        hier_xn = med([r["hier_xn"] for r in mr])
        print(
            f"{model:9} flat cut={flat_cut:.1f}%   "
            f"hier cut={hier_cut:.1f}%   "
            f"(topk x-node {topk_xn:.2f} -> "
            f"flat {flat_xn:.2f} / hier {hier_xn:.2f})"
        )

    out = HERE / "results" / "hier_vs_flat_2node4gpu.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
