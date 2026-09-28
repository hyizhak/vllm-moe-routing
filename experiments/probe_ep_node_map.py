#!/usr/bin/env python3
"""Preflight: does the EP group's node topology come out right on this
allocation, and do LASER's comm-cost tiers land where they should?

LASER's hierarchical comm cost is only node-aware if
``FusedMoE._laser_lookup_rank_node_ids`` recovers the real rank->node map.
That map comes from ``in_the_same_node_as``, a /dev/shm probe, so it is a
property of the allocation, not of the config -- and both ways it can be
wrong are silent:

  * every rank reported as one node  -> every remote expert costs
    ``intra_node`` and the 3-tier cost degenerates to binary local/remote;
  * no co-location detected at all   -> every remote expert costs
    ``inter_node``, which is the same degeneration the other way.

Either way routing still runs, nothing warns, and the arm quietly measures
the flat cost. This reproduces the lookup under the real allocation shape
and prints the cost vector the layer would build, so a grid can gate on it
before spending hours.

Run one task per EP rank, e.g. for 4 nodes x 2 GPUs:

  srun --nodes=4 --ntasks-per-node=2 python experiments/probe_ep_node_map.py \
      --expect-nodes 4 --experts 128

Exit codes: 0 = as expected, 3 = topology not as expected, 1 = probe failed.
"""

from __future__ import annotations

import argparse
import os
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expect-nodes", type=int, default=None,
                   help="Fail unless exactly this many distinct nodes are seen.")
    p.add_argument("--experts", type=int, default=128,
                   help="global_num_experts, for the reported cost vector.")
    p.add_argument("--tiers", default="0.0,1.0,2.0",
                   help="local,intra_node,inter_node cost tiers.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    world = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    master = os.environ.get("MASTER_ADDR")
    port = os.environ.get("MASTER_PORT", "29555")
    if not master:
        print("MASTER_ADDR is unset", file=sys.stderr)
        return 1

    import torch.distributed as dist
    from vllm.distributed.parallel_state import in_the_same_node_as

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{master}:{port}",
        rank=rank,
        world_size=world,
    )
    group = dist.group.WORLD

    # Byte-for-byte the loop in FusedMoE._laser_lookup_rank_node_ids: every
    # rank walks the same source ranks in the same order, so the assignment
    # is identical everywhere without a further collective.
    assignment = [-1] * world
    next_node = 0
    for current_rank in range(world):
        if assignment[current_rank] != -1:
            continue
        flags = in_the_same_node_as(group, source_rank=current_rank)
        for r, is_same in enumerate(flags):
            if is_same and assignment[r] == -1:
                assignment[r] = next_node
        next_node += 1

    host = os.environ.get("SLURMD_NODENAME", os.uname().nodename)
    gathered = [None] * world
    dist.all_gather_object(gathered, (rank, host, assignment))
    rc = 0
    if rank == 0:
        local, intra, inter = (float(x) for x in args.tiers.split(","))
        per_rank = max(args.experts // world, 1)
        by_node: dict[int, list[str]] = {}
        for r, h, _ in sorted(gathered):
            by_node.setdefault(assignment[r], []).append(f"{r}:{h}")
        nodes = len(by_node)
        # Every rank builds the same map, so a disagreement is itself a bug.
        consistent = all(a == assignment for _, _, a in gathered)
        same_node_ranks = sum(1 for r in range(world)
                              if assignment[r] == assignment[0]) - 1
        cost_sum = (
            per_rank * local
            + same_node_ranks * per_rank * intra
            + (world - 1 - same_node_ranks) * per_rank * inter
        )
        print("========== EP NODE-MAP PROBE ==========")
        print(f"world={world} experts={args.experts} experts_per_rank={per_rank}")
        print(f"rank_node_ids={assignment}")
        for node in sorted(by_node):
            print(f"  node {node}: {' '.join(by_node[node])}")
        print(f"nodes_detected={nodes} ranks_per_node="
              f"{sorted(len(v) for v in by_node.values())} "
              f"all_ranks_agree={consistent}")
        print(f"tiers local={local} intra_node={intra} inter_node={inter}")
        print(f"rank0 view: {per_rank} local / {same_node_ranks * per_rank} "
              f"intra-node / {(world - 1 - same_node_ranks) * per_rank} "
              f"inter-node experts -> laser_locality_costs.sum()={cost_sum:.1f}")
        if not consistent:
            print("VERDICT: FAIL - ranks disagree on the node map")
            rc = 3
        elif args.expect_nodes is not None and nodes != args.expect_nodes:
            print(f"VERDICT: FAIL - expected {args.expect_nodes} nodes, "
                  f"detected {nodes}; the 3-tier comm cost degenerates to "
                  "binary local/remote")
            rc = 3
        else:
            print("VERDICT: PASS - hierarchical comm cost is node-aware here")
        print("========== END EP NODE-MAP PROBE ==========")
    rc_t = [rc]
    dist.broadcast_object_list(rc_t, src=0)
    dist.barrier()
    dist.destroy_process_group()
    return int(rc_t[0])


if __name__ == "__main__":
    sys.exit(main())
