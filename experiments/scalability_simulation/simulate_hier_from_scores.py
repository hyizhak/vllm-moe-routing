#!/usr/bin/env python3
"""EXACT per-token hierarchical comm-cost replay at 2 nodes x 4 GPUs.

Unlike the aggregate projection, this replays the real LASER candidate selection
on the captured router logits and routes with a NODE-TIERED comm cost
(local=0 / intra_node=1 / inter_node=2, mirroring LaserConfig.comm_cost_tiers),
vs the committed FLAT cost (same-rank=0 / remote=1). Metric: inter-node
(cross-node) assignment fraction. node(rank) = rank // gpus_per_node.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from simulate_from_scores import (  # noqa: E402
    MODEL_M_VALUES,
    MODEL_SPECS,
    ScoreTrace,
    laser_candidate_subset,
    laser_comm_ids,
    linear_expert_ranks,
    native_topk_ids,
    probabilities,
    virtual_source_ranks,
)

GPN, GPUS = 4, 8
SEED = 1234
MAXLAUNCH = 150
DATASETS = ["humaneval", "gsm8k"]
TRACE_ROOT = HERE / "score_traces"


def laser_comm_ids_hier(
    probs,
    subset,
    sources,
    expert_ranks,
    top_k,
    gpus_per_node,
    native_ids=None,
    epsilon_high=1.0,
):
    """Hierarchical comm cost: prefer same-rank, then same-node, then cross-node.

    The incremental fan-out term marks destination *ranks*, not nodes, matching
    ``laser_fanout_opens_remote_peer`` in the CUDA kernel: a second remote rank
    inside the same node still opens a new all-to-all peer. Marking nodes here
    instead disagreed with the kernel on 16% (DeepSeek) to 31% (Qwen) of slots.
    """
    node = expert_ranks // gpus_per_node
    out = np.empty((probs.shape[0], top_k), dtype=np.int32)
    for row in range(probs.shape[0]):
        cands = subset[row][subset[row] >= 0].tolist()
        src = int(sources[row])
        src_node = src // gpus_per_node
        opened_ranks: set[int] = set()
        for slot in range(top_k):

            def key(
                e,
                *,
                src=src,
                src_node=src_node,
                slot=slot,
                opened_ranks=opened_ranks,
                row=row,
            ):
                er = int(expert_ranks[e])
                en = int(node[e])
                tier = 0 if er == src else (1 if en == src_node else 2)
                fan = 1 if (slot > 0 and er != src and er not in opened_ranks) else 0
                return (tier + fan, -float(probs[row, e]), e)

            best = min(cands, key=key)
            out[row, slot] = best
            opened_ranks.add(int(expert_ranks[best]))
            cands.remove(best)
    if native_ids is not None:
        native_mass = np.take_along_axis(probs, native_ids, axis=1).sum(axis=1)
        use = native_mass < epsilon_high
        out = np.where(use[:, None], out, native_ids)
    return out


def inter_node_counts(ids, sources, expert_ranks, gpus_per_node):
    """Return (cross-node assignment count, total assignment count)."""
    dest_node = expert_ranks[ids] // gpus_per_node
    src_node = (sources // gpus_per_node)[:, None]
    return int((dest_node != src_node).sum()), int(ids.size)


def main():
    rows = []
    for model, base_spec in MODEL_SPECS.items():
        for m_choices in MODEL_M_VALUES[model]:
            for ds in DATASETS:
                d = TRACE_ROOT / ds / model
                if not d.is_dir():
                    print(f"  skip {model}/{ds} (no score trace)")
                    continue
                trace = ScoreTrace(d)
                # Token-weighted counts.
                xn_nat = xn_flat = xn_hier = total = 0
                for i, (rec, logits) in enumerate(trace.launches(MAXLAUNCH)):
                    top_k = int(rec["top_k"])
                    spec = SimpleNamespace(
                        max_candidates=base_spec.max_candidates,
                        top_k=top_k,
                        m_choices=m_choices,
                        experts=int(rec["experts"]),
                    )
                    probs = probabilities(logits, rec.get("scoring_func", "softmax"))
                    # Bound pure-Python cost while retaining token weighting.
                    if probs.shape[0] > 512:
                        idx = np.linspace(0, probs.shape[0] - 1, 512).astype(int)
                        probs = probs[idx]
                    num_experts = probs.shape[1]
                    rows_n = probs.shape[0]
                    eranks = linear_expert_ranks(num_experts, GPUS)
                    srcs = virtual_source_ranks(rows_n, GPUS, SEED + i)
                    nat_ids = native_topk_ids(probs, rec, top_k)
                    subset = laser_candidate_subset(
                        probs,
                        spec,
                        t_fix=0.3,
                        seed=SEED,
                        # The communication router consumes the first
                        # generated-counter range in the production op.
                        sequence=2 * i,
                    )
                    flat_ids = laser_comm_ids(
                        probs,
                        subset,
                        srcs,
                        eranks,
                        top_k,
                        nat_ids,
                        1.0,
                    )
                    hier_ids = laser_comm_ids_hier(
                        probs,
                        subset,
                        srcs,
                        eranks,
                        top_k,
                        GPN,
                        nat_ids,
                        1.0,
                    )
                    count, assignments = inter_node_counts(nat_ids, srcs, eranks, GPN)
                    xn_nat += count
                    total += assignments
                    count, _ = inter_node_counts(flat_ids, srcs, eranks, GPN)
                    xn_flat += count
                    count, _ = inter_node_counts(hier_ids, srcs, eranks, GPN)
                    xn_hier += count
                rows.append(
                    (
                        model,
                        ds,
                        base_spec.max_candidates,
                        m_choices,
                        xn_nat / total,
                        xn_flat / total,
                        xn_hier / total,
                    )
                )

    print("\n=== EXACT per-token hierarchical comm-cost replay @ 2 nodes x 4 GPUs ===")
    print("   cross-node (inter-node) assignment fraction; ε_high=1, t_fix=0.3\n")
    h = (
        f"{'model':9}{'dataset':11}{'C':4}{'M':4}{'topk':9}"
        f"{'flat comm':11}{'flat cut':10}{'hier comm':11}{'hier cut':10}"
    )
    print(h)
    print("-" * len(h))
    for model, ds, max_candidates, m_choices, nat, flat, hier in rows:
        fc = (nat - flat) / nat * 100 if nat else 0
        hc = (nat - hier) / nat * 100 if nat else 0
        print(
            f"{model:9}{ds:11}{max_candidates:<4}{m_choices:<4}"
            f"{nat:<9.3f}{flat:<11.3f}{fc:<10.1f}"
            f"{hier:<11.3f}{hc:<10.1f}"
        )


if __name__ == "__main__":
    main()
