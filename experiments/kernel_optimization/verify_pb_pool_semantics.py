#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Did the post-balance pool eviction rewrite change pb-only's semantics?

The rewrite keeps M of C by dropping the weakest C-M instead of picking the top
M, and writes survivors with a ballot prefix count instead of one serial lane.
Three things must still hold, and this checks all three against the op's own
pool workspace rather than by argument:

1. MEMBERSHIP -- the surviving set equals the top-M by subsample noise, with
   the same tie-break (noise desc, candidate index asc). Eviction is only the
   exact complement if its tie-break is mirrored (noise asc, index desc).
2. DENSE PREFIX -- laserPostBalancePlace breaks at the first -1, so the pool
   must be a dense valid prefix followed by the sentinel. A hole would silently
   truncate every token's move pool.
3. ORDER-INDEPENDENCE -- placement ranks pool entries by
   (rank load asc, prob desc, expert id asc), a total order that never consults
   the array position, so the survivors' order cannot matter. Verified by
   reading the kernel, and pinned here by checking the set rather than the
   sequence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# The kernel-faithful replay primitives, the op driver and the captured router
# logits live with the simulation study; only the timing lives here.
SIM_DIR = REPO / "experiments" / "scalability_simulation"
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--trace-dir", type=Path, default=SIM_DIR / "score_traces" / "humaneval"
    )
    return parser.parse_args()


def reference_pool(
    probs: np.ndarray,
    noise: np.ndarray,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    t_fix: float,
) -> list[set[int]]:
    """Top-M by noise out of the t_fix-qualified top-C, ties to lower index."""
    rows = probs.shape[0]
    ordered = core.stable_topk(probs, max_candidates)
    threshold = probs.max(axis=1, keepdims=True) * np.float32(t_fix)
    cand_prob = np.take_along_axis(probs, ordered, axis=1)
    positions = np.arange(max_candidates)[None, :]
    valid = (positions < top_k) | (cand_prob >= threshold)
    out = []
    for row in range(rows):
        # The kernel scans a contiguous prefix: extraction is score-descending
        # and the threshold monotonic, so the qualified set is a prefix.
        count = int(valid[row].sum())
        ids = ordered[row, :count]
        if count <= m_choices:
            out.append(set(map(int, ids)))
            continue
        row_noise = noise[row, ids]
        order = np.lexsort((np.arange(count), -row_noise))[:m_choices]
        out.append(set(map(int, ids[order])))
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    failures = 0

    for model in args.models:
        spec = MODEL_SPECS[model]
        experts, top_k = spec.experts, spec.top_k
        c_param = max(top_k, min(spec.max_candidates, experts))
        m_param = max(top_k, min(args.m_choices, c_param))
        ranks = args.ranks
        expert_ranks_np = core.linear_expert_ranks(experts, ranks)
        expert_ranks = torch.from_numpy(expert_ranks_np).to(device)

        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }

        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            values = np.ascontiguousarray(logits, dtype=np.float32)
            values = np.ascontiguousarray(
                values[np.arange(args.rows) % values.shape[0]]
            )
            rows = values.shape[0]
            probs = core.probabilities(values, str(record["scoring_func"]))
            rng = np.random.default_rng(args.seed + index)
            noise = rng.random((rows, experts), dtype=np.float32)

            weights = torch.empty((rows, top_k), device=device, dtype=torch.float32)
            ids = torch.empty((rows, top_k), device=device, dtype=torch.int32)
            counts = torch.zeros((experts,), device=device, dtype=torch.float32)
            unused = torch.zeros((experts,), device=device, dtype=torch.float32)
            pool_ids = torch.full(
                (rows * m_param,), -7, device=device, dtype=torch.int32
            )
            pool_prob = torch.zeros(
                (rows * m_param,), device=device, dtype=torch.float32
            )
            rank_load = torch.zeros((ranks + 1,), device=device, dtype=torch.int32)

            ops.laser_routing(
                topk_weights=weights,
                topk_ids=ids,
                counts=counts,
                gating_output=torch.from_numpy(values).to(device),
                loads=unused,
                locality_costs=unused,
                select_noise=torch.from_numpy(values).to(device),
                subsample_noise=torch.from_numpy(noise).to(device),
                top_k=top_k,
                # pb-only: plain top-k assignment, LASER pool for the moves.
                max_candidates=top_k,
                m_choices=top_k,
                epsilon_high=1.0,
                t_fix=args.t_fix,
                load_scale_factor=0.0,
                locality_penalty_scale=8.0,
                is_random_mode=False,
                expert_locality_ranks=expert_ranks,
                token_owner_ranks=expert_ranks,
                use_token_locality=False,
                scoring_func=0,
                minimize_fanout=False,
                fanout_source_rank=0,
                fanout_num_ranks=ranks,
                post_balance=True,
                post_balance_capacity_factor=args.capacity_factor,
                post_balance_num_ranks=ranks,
                post_balance_expert_ranks=expert_ranks,
                post_balance_max_candidates=c_param,
                post_balance_m_choices=m_param,
                post_balance_rank_load_workspace=rank_load,
                post_balance_pool_ids_workspace=pool_ids,
                post_balance_pool_prob_workspace=pool_prob,
            )
            torch.cuda.synchronize()
            pools = pool_ids.cpu().numpy().reshape(rows, m_param)
            pool_probs = pool_prob.cpu().numpy().reshape(rows, m_param)
            if (pools == -7).all():
                print(f"  {model} launch {index}: pool untouched (no rank over "
                      "cap) -- nothing to check")
                continue

            expected = reference_pool(
                probs, noise, top_k, c_param, m_param, args.t_fix
            )
            # Derive skips tokens with no slot on an over-cap rank (their
            # pool can never be read by place), writing a single -1 sentinel.
            # Recompute movability from the pre-place plain top-k assignment
            # and require the skip to match it exactly.
            native = core.stable_topk(probs, top_k)
            slot_ranks = expert_ranks_np[native]
            init_load = np.bincount(
                slot_ranks.reshape(-1), minlength=ranks
            )
            cap = core.post_balance_capacity(
                rows * top_k, ranks, float(args.capacity_factor)
            )
            movable = (init_load[slot_ranks] > cap).any(axis=1)
            bad_member = bad_prefix = bad_pair = bad_skip = 0
            for row in range(rows):
                entry = pools[row]
                if (entry == -7).all():
                    continue  # this row's warp exited before deriving
                if entry[0] < 0 and (entry[1:] == -7).all():
                    # Immovable-token skip sentinel.
                    if movable[row]:
                        bad_skip += 1
                    continue
                if not movable[row]:
                    bad_skip += 1
                negatives = np.flatnonzero(entry < 0)
                cut = int(negatives[0]) if negatives.size else m_param
                prefix = entry[:cut]
                # 2. dense prefix: nothing valid may follow the sentinel
                if np.any(entry[cut:] >= 0):
                    bad_prefix += 1
                # 1. membership
                if set(map(int, prefix)) != expected[row]:
                    bad_member += 1
                # 4. id/prob pairing -- placement ranks by pool_prob, so a
                # shifted prob array would silently rank by the wrong expert.
                if prefix.size and not np.allclose(
                    pool_probs[row, :cut],
                    probs[row, prefix.astype(np.int64)],
                    atol=3e-3,
                ):
                    bad_pair += 1
            status = (
                "OK"
                if not (bad_member or bad_prefix or bad_pair or bad_skip)
                else "MISMATCH"
            )
            failures += bad_member + bad_prefix + bad_pair + bad_skip
            print(
                f"  {model} launch {index}: {status} "
                f"(membership mismatches {bad_member}, "
                f"prefix violations {bad_prefix}, "
                f"id/prob desync {bad_pair}, "
                f"skip-gate mismatches {bad_skip}, rows {rows})"
            )

    print(
        "\nverdict: pb pool semantics PRESERVED"
        if not failures
        else f"\nverdict: pb pool semantics CHANGED ({failures} rows)"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
