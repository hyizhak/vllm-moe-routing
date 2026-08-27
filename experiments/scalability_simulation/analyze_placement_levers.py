#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attack load AND comm without widening any pool (t_fix = 0.3, s(1) anchor).

Measured 2026-08-27 on the HumanEval captures, 12 layers, 4 ranks / 1 node
(imbal = union max/mean rank load, remote = remote-assignment fraction,
mass = kept score fraction vs native; identical expert selection => 1.000):

  deepseek: topk 1.19/0.752 | comm[accepted] 1.19/0.642 | +LPT 1.03/0.641
            | +LPT+rep8 1.04/0.455   (top-8 experts = 24% of assignments)
  qwen:     topk 1.43/0.750 | comm[accepted] 1.43/0.683 | +LPT 1.02/0.683
            | +LPT+rep8 1.05/0.416   (top-8 experts = 35% of assignments)

At 32 ranks / 8 nodes (inter-node fraction): comm[accepted] 0.810/0.838 ->
LPT+rep-per-node-8 0.575/0.513 with imbalance 1.89->1.31 / 4.43->1.28.
LPT placement alone beats post-balancing on the straggler at zero accuracy
exposure; replication stacks a 2-6x larger comm cut than anything available
inside the pool rule. vLLM ships the delivery mechanism (enable_eplb +
eplb_config.num_redundant_experts, vllm/distributed/eplb/) -- LASER is
currently blind to it (single-owner expert map), which is the integration
this study motivates. Home-exempt PB remains the routing-side fallback where
EPLB is off: on the accepted comm arm it caps deepseek 1.19->1.10 while
preserving remote 0.642 (the naive per-batch cap destroys it: 0.737).


Levers, in increasing implementation cost -- all leave per-token expert
selection inside the ACCEPTED accuracy machinery, or untouched entirely:

  LPT   popularity-aware placement (per layer, longest-processing-time bin
        packing on native assignment counts): changes where experts LIVE,
        not which are picked -> zero accuracy exposure. Balances baseline
        load AND disperses popular experts so more tokens find a local pool
        member.
  REP   replicate the top-r popular experts per layer on every rank: a
        selected replica is local to everyone and its load lands on the
        owner rank. Same experts selected -> zero accuracy exposure.
        Costs (R-1) * r * expert_size memory.
  HE-PB home-exempt post-balance on the accepted comm-t0.3 arm: moves stay
        inside the accepted pool; only the capacity semantics change (own
        rank exempt, remote spread capped, owner-first destinations).

Topology: 4 ranks / 1 node (the LL campaign shape); 12 sampled layers,
1024-row subsample of each layer's widest HumanEval prefill launch.
Popularity is measured on the same sample (stable in practice; EPLB relies
on exactly this stability -- treat REP/LPT numbers as the stationary bound).
"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/home/yizhan/vllm-moe-routing")
sys.path.insert(0, str(REPO / "experiments" / "scalability_simulation"))

import kernel_replay_core as core  # noqa: E402
from kernel_driver import run_laser_routing  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace  # noqa: E402

SEED = 20260710
ROWS = 1024
DEV = "cuda"
T_FIX = 0.3
CF = 1.05


def widest_per_layer(trace):
    by_layer = {}
    for i, rec in enumerate(trace.records):
        name = str(rec["layer_name"])
        if name not in by_layer or int(rec["rows"]) > int(
            trace.records[by_layer[name]]["rows"]
        ):
            by_layer[name] = i
    return sorted(by_layer.values())


def load_model(model, max_layers=12):
    trace = ScoreTrace(
        REPO / "experiments" / "scalability_simulation" / "score_traces"
        / "humaneval" / model
    )
    wanted = set(widest_per_layer(trace))
    launches = []
    for i, (rec, logits) in enumerate(trace.launches()):
        if i not in wanted:
            continue
        v = np.ascontiguousarray(logits, dtype=np.float32)
        if v.shape[0] > ROWS:
            pick = np.linspace(0, v.shape[0] - 1, ROWS).astype(np.int64)
            v = np.ascontiguousarray(v[pick])
        rng = np.random.default_rng(SEED + i)
        launches.append((v, rng.random(v.shape, dtype=np.float32)))
    step = max(1, len(launches) // max_layers)
    return MODEL_SPECS[model], launches[::step][:max_layers]


def s1_pool_mask(probs, top_k):
    """Accepted pool: prob >= t_fix * s(1), baseline always in."""
    thr = (T_FIX * probs.max(axis=1))[:, None]
    mask = probs >= thr
    native = core.stable_topk(probs, top_k)
    np.put_along_axis(mask, native, True, axis=1)
    return mask, native


def lpt_placement(popularity, num_experts, num_ranks):
    """Longest-processing-time bin packing on per-expert popularity."""
    ranks = np.zeros(num_experts, dtype=np.int32)
    loads = np.zeros(num_ranks, dtype=np.int64)
    counts = np.zeros(num_ranks, dtype=np.int64)
    per_rank = num_experts // num_ranks
    for e in np.argsort(-popularity, kind="stable"):
        order = np.argsort(loads, kind="stable")
        for r in order:  # keep expert counts per rank equal (memory)
            if counts[r] < per_rank:
                ranks[e] = r
                loads[r] += popularity[e]
                counts[r] += 1
                break
    return ranks


def select_lexicographic(probs, pool_mask, cost, top_k):
    """Within-pool selection by (cost asc, prob desc): the kernel's
    lexicographic tier key at the served pool (achieved == oracle there,
    and fanout was bit-identical at this pool width)."""
    key = cost * 8.0 - probs
    key = np.where(pool_mask, key, np.inf)
    order = np.argsort(key, axis=1, kind="stable")[:, :top_k]
    return order


def rank_of(ids, expert_ranks, replicated, owners):
    """Compute rank actually serving each assignment (replicas serve
    locally)."""
    dest = expert_ranks[ids]
    if replicated is not None:
        rep = replicated[ids]
        dest = np.where(rep, owners[:, None], dest)
    return dest


def metrics(ids, probs, native, expert_ranks, replicated, owners, num_ranks):
    dest = rank_of(ids, expert_ranks, replicated, owners)
    loads = np.bincount(dest.reshape(-1), minlength=num_ranks)
    imbal = float(loads.max() / (ids.size / num_ranks))
    remote = float(np.mean(dest != owners[:, None]))
    nm = np.take_along_axis(probs, native, axis=1).sum(axis=1)
    mass = float(
        (np.take_along_axis(probs, ids, axis=1).sum(axis=1) / nm).mean()
    )
    return imbal, remote, mass, loads


def home_exempt_pb(ids, probs, pool_mask, expert_ranks, owner, num_ranks,
                   cf, replicated=None):
    """Home-exempt PB, pool = accepted s(1) pool. Replicated experts are
    local everywhere and never need to move (their load is the owner's)."""
    out = ids.copy()
    top_k = out.shape[1]
    dest0 = rank_of(out, expert_ranks,
                    replicated, np.full(out.shape[0], owner))
    loads = np.bincount(dest0.reshape(-1), minlength=num_ranks).astype(
        np.int64
    )
    remote_total = int(out.size - loads[owner])
    if num_ranks <= 1 or remote_total == 0:
        return out
    cap = core.post_balance_capacity(remote_total, num_ranks - 1, cf)
    for row in range(out.shape[0]):
        order = sorted(
            range(top_k),
            key=lambda s: (float(probs[row, out[row, s]]), -s),
        )
        for slot in order:
            cur = int(out[row, slot])
            if replicated is not None and replicated[cur]:
                continue
            src = int(expert_ranks[cur])
            if src == owner or loads[src] <= cap:
                continue
            selected = set(map(int, out[row]))
            elig = [
                e
                for e in np.nonzero(pool_mask[row])[0]
                if int(e) not in selected
                and int(expert_ranks[e]) != src
                and (
                    int(expert_ranks[e]) == owner
                    or (replicated is not None and replicated[e])
                    or loads[expert_ranks[e]] < cap
                )
            ]
            if not elig:
                continue

            def dkey(e):
                local = (
                    int(expert_ranks[e]) == owner
                    or (replicated is not None and replicated[e])
                )
                r = owner if local else int(expert_ranks[e])
                return (0 if local else 1, int(loads[r]),
                        -float(probs[row, e]), int(e))

            repl = min(elig, key=dkey)
            local = (
                int(expert_ranks[repl]) == owner
                or (replicated is not None and replicated[repl])
            )
            dst = owner if local else int(expert_ranks[repl])
            loads[src] -= 1
            loads[dst] += 1
            out[row, slot] = repl
    return out


def run(model, num_ranks=4):
    spec, launches = load_model(model)
    E, K = spec.experts, spec.top_k
    linear = core.linear_expert_ranks(E, num_ranks)
    er_t = torch.from_numpy(linear).to(DEV)

    ARMS = [
        ("topk, linear placement", "topk", "linear", 0, None),
        ("comm t0.30 [accepted]", "comm", "linear", 0, None),
        ("comm + pb naive cf1.05 [kernel]", "kcombo", "linear", 0, None),
        ("comm + pb HOME-EXEMPT cf1.05", "comm", "linear", 0, "he"),
        ("topk, LPT placement", "topk", "lpt", 0, None),
        ("comm t0.30, LPT placement", "comm", "lpt", 0, None),
        ("comm + HE-pb, LPT placement", "comm", "lpt", 0, "he"),
        ("comm, LPT + replicate top-2", "comm", "lpt", 2, None),
        ("comm, LPT + replicate top-4", "comm", "lpt", 4, None),
        ("comm, LPT + replicate top-8", "comm", "lpt", 8, None),
        ("comm+HE-pb, LPT + rep top-4", "comm", "lpt", 4, "he"),
    ]
    print(f"\n== {model}  ranks={num_ranks}, 1 node  layers={len(launches)}")
    print(f"{'arm':36s} {'imbal':>6s} {'remote':>7s} {'mass':>6s}")
    top8_share = []
    for name, sel, place, rep_r, pb in ARMS:
        agg = []
        for v, n in launches:
            rows_n = v.shape[0]
            owners = core.virtual_source_ranks(rows_n, num_ranks, SEED)
            probs = core.probabilities(v, "softmax")
            pool_mask, native = s1_pool_mask(probs, K)
            pop = np.bincount(native.reshape(-1), minlength=E)
            if name == ARMS[0][0]:
                top8_share.append(
                    float(np.sort(pop)[-8:].sum() / pop.sum())
                )
            expert_ranks = (
                lpt_placement(pop, E, num_ranks) if place == "lpt" else linear
            )
            replicated = None
            if rep_r:
                replicated = np.zeros(E, dtype=bool)
                replicated[np.argsort(-pop, kind="stable")[:rep_r]] = True
            if sel == "topk":
                ids = native.copy()
            elif sel == "kcombo":
                ids = np.empty((rows_n, K), dtype=np.int64)
                for r in range(num_ranks):
                    mask = owners == r
                    ids[mask] = np.asarray(run_laser_routing(
                        torch.from_numpy(np.ascontiguousarray(v[mask])).to(DEV),
                        torch.from_numpy(np.ascontiguousarray(n[mask])).to(DEV),
                        top_k=K, max_candidates=32, m_choices=22,
                        t_fix=T_FIX, expert_ranks=er_t,
                        token_owner_ranks=torch.full(
                            (int(mask.sum()),), r, dtype=torch.int32,
                            device=DEV,
                        ),
                        num_ranks=num_ranks, tiers=(0.0, 1.0, 1.0),
                        post_balance=True, pb_max_candidates=32,
                        pb_m_choices=22, capacity_factor=CF,
                    )).astype(np.int64)
            else:
                # cost: 0 local-or-replicated, 1 remote (single node)
                base_remote = (expert_ranks[None, :] != owners[:, None])
                if replicated is not None:
                    base_remote = base_remote & ~replicated[None, :]
                ids = select_lexicographic(
                    probs, pool_mask, base_remote.astype(np.float32), K
                )
            if pb == "he":
                out = np.empty_like(ids)
                for r in range(num_ranks):
                    mask = owners == r
                    out[mask] = home_exempt_pb(
                        ids[mask], probs[mask], pool_mask[mask],
                        expert_ranks, r, num_ranks, CF,
                        replicated=replicated,
                    )
                ids = out
            agg.append(
                metrics(ids, probs, native, expert_ranks, replicated,
                        owners, num_ranks)[:3]
            )
        imb, rem, mass = (np.mean([a[i] for a in agg]) for i in range(3))
        print(f"{name:36s} {imb:6.2f} {rem:7.3f} {mass:6.3f}")
    print(f"top-8 expert share of assignments: {np.mean(top8_share):.2f}")


for m in ("deepseek", "qwen"):
    run(m)
