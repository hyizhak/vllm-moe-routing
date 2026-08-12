#!/usr/bin/env python3
"""Replay existing routing traces on a 2-node x 4-GPU/node (8-rank) topology and
report cross-node communication percentage for Top-k vs LASER comm-only vs
comm-only + post-balance.

This is the multi-node hierarchical-locality projection: node = rank // 4, so
ranks 0-3 = node 0 and ranks 4-7 = node 1. `inter_node_fraction` is the share of
(token, expert) assignments whose expert lives on the *other* node — the
expensive inter-node all-to-all traffic. LASER's comm/locality stage reduces it
by preferring a same-node expert inside the accuracy-bounded candidate pool.

Reuses the validated simulate_scalability primitives; only the topology
(gpus_per_node=4, num_gpus=8) is new.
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
    clean_trace_records,
    read_jsonl,
    simulate_model,
)

LOG_DIRS = [REPO / "experiments" / "balancing_log", HERE / "expanded_traces"]
GPUS_PER_NODE = 4
GPU_COUNTS = [8]  # 2 nodes x 4 GPUs/node
CAP_FACTOR = 1.1
MAX_RECORDS = 256

# representative candidate width per model (matches the served configs)
MODELS = {
    "mixtral": dict(num_experts=8, top_k=2, max_candidates=6, m=5, moe_layers=32),
    "deepseek": dict(num_experts=64, top_k=6, max_candidates=12, m=9, moe_layers=27),
    "qwen": dict(num_experts=128, top_k=8, max_candidates=16, m=12, moe_layers=48),
}
DATASETS = ["gsm8k", "humaneval", "mmlu", "arc_easy", "arc_challenge"]


def find(name: str) -> Path | None:
    for d in LOG_DIRS:
        p = d / name
        if p.is_file():
            return p
    return None


def load(p: Path) -> list[dict]:
    return clean_trace_records(read_jsonl(p), warmup_steps=5, trace_fraction=0.6)


def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def main() -> None:
    rows = []
    for model, c in MODELS.items():
        for ds in DATASETS:
            bp = find(f"{model}-{ds}-topk_moe_chunked_log.jsonl")
            cp = find(
                f"{model}-{ds}-laser-comm-only-{c['max_candidates']}-{c['m']}_moe_chunked_log.jsonl"
            )
            if not bp or not cp:
                print(f"  skip {model}/{ds} (missing trace)")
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
            srows, _ = simulate_model(
                spec,
                load(bp),
                load(cp),
                GPU_COUNTS,
                CAP_FACTOR,
                MAX_RECORDS,
                gpus_per_node=GPUS_PER_NODE,
            )
            by: dict[str, list[float]] = {}
            for r in srows:
                by.setdefault(r["method"], []).append(float(r["inter_node_fraction"]))
            tk, cm, pb = (
                med(by["topk"]),
                med(by["comm_cost"]),
                med(by["comm_cost_post_balance"]),
            )
            comm_cut = (tk - cm) / tk * 100 if tk > 0 else 0.0
            pb_cut = (tk - pb) / tk * 100 if tk > 0 else 0.0
            rows.append(
                dict(
                    model=model,
                    dataset=ds,
                    topk_xnode=tk,
                    comm_xnode=cm,
                    comm_cut_pct=comm_cut,
                    pb_xnode=pb,
                    combined_cut_pct=pb_cut,
                )
            )

    hdr = (
        f"{'model':9}{'dataset':14}{'topk x-node':12}"
        f"{'comm x-node':12}{'comm cut%':11}"
        f"{'+PB x-node':12}{'+PB cut%':9}"
    )
    print(
        "\n=== 2 nodes x 4 GPUs/node (8 ranks; node = rank//4) "
        "— cross-node comm fraction ==="
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model']:9}{r['dataset']:14}{r['topk_xnode']:<12.3f}{r['comm_xnode']:<12.3f}"
            f"{r['comm_cut_pct']:<11.1f}{r['pb_xnode']:<12.3f}{r['combined_cut_pct']:<9.1f}"
        )

    print("\n=== per-model mean over datasets ===")
    for model in MODELS:
        mr = [r for r in rows if r["model"] == model]
        if not mr:
            continue
        print(
            f"{model:9} topk x-node={med([r['topk_xnode'] for r in mr]):.3f}  "
            f"comm x-node={med([r['comm_xnode'] for r in mr]):.3f}  "
            f"comm cut={med([r['comm_cut_pct'] for r in mr]):.1f}%  "
            f"+PB cut={med([r['combined_cut_pct'] for r in mr]):.1f}%"
        )

    out = HERE / "results" / "cross_node_2node4gpu.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
