#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the new pool rules in the CUDA op against the offline design numbers.

`freeze_top_slots` and `locality_stratified_pool` were designed offline; this
runs the production op with those flags on the same captured logits and the
same 8-node/32-rank partition, so the kernel's inter-node fraction, score mass
and top-k retention can be compared with what the design predicted. A mismatch
means the kernel does not implement the rule that was evaluated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from kernel_driver import run_laser_routing  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace, native_topk_ids  # noqa: E402

# One entry per lm-eval arm, named after its results directory so the cut here
# and the accuracy there refer to the same configuration. This is the source for
# SIM_CUT in lm-eval/pool_rule_verdict.py and the Cut column of report Table 5.
# (arm, t_fix, freeze_top_slots, stratified, m_choices override)
ARMS = {
    "deepseek": [
        ("topk", None, 0, False, None),
        ("control-tfix0p3", 0.30, 0, False, None),
        ("control-tfix0p3-m32", 0.30, 0, False, 32),
        ("uniform-tfix0p05", 0.05, 0, False, None),
        ("frz3-tfix0p05-strat", 0.05, 3, True, None),
        ("frz3-tfix0p1-strat", 0.10, 3, True, None),
        ("frz3-tfix0p15-strat", 0.15, 3, True, None),
        ("frz4-tfix0p02-strat", 0.02, 4, True, None),
        ("frz4-tfix0p05-strat", 0.05, 4, True, None),
        ("frz4-tfix0p1-strat", 0.10, 4, True, None),
        ("frz4-tfix0p05-m32", 0.05, 4, True, 32),
    ],
    "qwen": [
        ("topk", None, 0, False, None),
        ("control-tfix0p3", 0.30, 0, False, None),
        ("control-tfix0p3-m32", 0.30, 0, False, 32),
        ("uniform-tfix0p05", 0.05, 0, False, None),
        ("frz4-tfix0p05-strat", 0.05, 4, True, None),
        ("frz4-tfix0p15-strat", 0.15, 4, True, None),
        ("frz5-tfix0p05-strat", 0.05, 5, True, None),
        ("frz5-tfix0p1-strat", 0.10, 5, True, None),
        ("frz6-tfix0p02-strat", 0.02, 6, True, None),
        ("frz6-tfix0p05-strat", 0.05, 6, True, None),
        ("frz6-tfix0p1-strat", 0.10, 6, True, None),
        ("frz6-tfix0p05-m32", 0.05, 6, True, 32),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir", type=Path, default=HERE / "score_traces" / "humaneval"
    )
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260710)
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    ranks, gpn = args.ranks, args.gpus_per_node

    print(
        f"\n=== production op, {ranks // gpn} nodes x {gpn} GPUs "
        f"= {ranks} ranks, M={args.m_choices} ===\n"
    )
    header = (f"{'model':9}{'arm':22}{'M':5}{'xnode':9}{'cut%':8}{'mass%':9}"
              f"{'retain%':9}")
    print(header)
    print("-" * len(header))

    for model in args.models:
        base = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }
        launches = []
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            values = np.ascontiguousarray(logits, dtype=np.float32)
            if values.shape[0] > args.max_rows:
                pick = np.linspace(0, values.shape[0] - 1, args.max_rows).astype(int)
                values = np.ascontiguousarray(values[pick])
            launches.append((index, record, values))

        baseline_inter = None
        for label, t_fix, freeze, stratified, m_override in ARMS[model]:
            totals = np.zeros(4)
            for index, record, values in launches:
                top_k = int(record["top_k"])
                experts = int(record["experts"])
                probs = core.probabilities(values, str(record["scoring_func"]))
                native = native_topk_ids(probs, record, top_k).astype(np.int32)
                rows = values.shape[0]
                rng = np.random.default_rng(args.seed + index)
                noise = rng.random((rows, experts), dtype=np.float32)
                expert_ranks = core.linear_expert_ranks(experts, ranks)
                sources = core.virtual_source_ranks(rows, ranks, args.seed + index)
                rank_nodes = core.rank_node_ids(ranks, gpn)

                if t_fix is None:
                    ids = native
                else:
                    c_param = max(top_k, min(base.max_candidates, experts))
                    m_param = max(
                        top_k, min(m_override or args.m_choices, c_param)
                    )
                    ids = run_laser_routing(
                        torch.from_numpy(values).to(device),
                        torch.from_numpy(noise).to(device),
                        top_k=top_k,
                        max_candidates=c_param,
                        m_choices=m_param,
                        t_fix=t_fix,
                        expert_ranks=torch.from_numpy(expert_ranks).to(device),
                        token_owner_ranks=torch.from_numpy(sources).to(device),
                        num_ranks=ranks,
                        rank_nodes=torch.from_numpy(rank_nodes).to(device),
                        tiers=core.HIER_TIERS,
                        minimize_fanout=True,
                        freeze_top_slots=freeze,
                        locality_stratified_pool=stratified,
                    )
                source_node = rank_nodes[sources][:, None]
                totals[0] += float(
                    np.mean(rank_nodes[expert_ranks[ids]] != source_node)
                ) * rows
                totals[1] += float(
                    np.mean(
                        np.take_along_axis(probs, ids, 1).sum(1)
                        / np.take_along_axis(probs, native, 1).sum(1)
                    )
                ) * rows
                totals[2] += float(
                    np.mean(
                        (ids[:, :, None] == native[:, None, :]).any(2).sum(1) / top_k
                    )
                ) * rows
                totals[3] += rows
                if freeze:
                    # The contract the flag promises, checked per token.
                    assert np.array_equal(ids[:, :freeze], native[:, :freeze]), (
                        f"{model}/{label}: frozen slots diverged from native top-k"
                    )
                # Freezing retires an expert from the pool by hand, so the
                # no-duplicate-slot invariant is worth re-checking here.
                assert all(
                    len(set(map(int, row))) == top_k for row in ids
                ), f"{model}/{label}: duplicate expert in a token's slots"

            avg = totals / totals[3]
            if baseline_inter is None:
                baseline_inter = avg[0]
            cut = (baseline_inter - avg[0]) / baseline_inter * 100
            print(
                f"{model:9}{label:22}{m_override or args.m_choices:<5}"
                f"{avg[0]:<9.3f}{cut:<8.1f}"
                f"{avg[1] * 100:<9.2f}{avg[2] * 100:<9.2f}"
            )
        baseline_inter = None
    print()


if __name__ == "__main__":
    main()
