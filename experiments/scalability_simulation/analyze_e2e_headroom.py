#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Where does e2e serving gain still live under the t_fix >= 0.3 accuracy floor?

Replay study (production op + the NumPy mirror for policy prototypes) behind
three findings, 2026-08-27, HumanEval captures:

1. ANCHOR: comm-tail with t_fix_reference="topk" (threshold = t_fix * s(k))
   at t_fix = 0.3 recovers essentially the whole locality gain of the old
   t_fix = 0.05 s(1) arms (deepseek remote 0.505 vs 0.510 at 4 ranks,
   inter-node 0.653 vs 0.650 at 8 nodes) at kept-score mass equal to or
   better than the accepted comm t0.3 control (0.955 / 0.971). Every swapped
   slot keeps >= t_fix of the weakest NATIVE slot's score, and the frozen
   0.75*top_k slots stay native. Config-only arm; needs the 5-task bar.

2. PB POOL: pb-only with the s(k)-anchored pool (same t_fix_reference knob;
   stage-1 stays plain top-k) removes the shed shortfall - qwen 4-rank
   union imbalance 1.43 -> 1.05 (was pool-limited at 1.25/1.26 with the s(1)
   pool), mass 0.977. Config-only arm.

3. HOME-EXEMPT PB (mirror prototype, kernel change if adopted): a rank-local
   batch under a locality arm concentrates ~half its slots on its own rank
   BY DESIGN, so the per-batch capacity contract re-spreads exactly what
   locality earned (the naive tail+pb combo jumps 0.505 -> 0.737 remote).
   Exempting the batch's own rank and capping only the REMOTE spread (cap =
   cf * remote/(R-1); destinations owner-first) delivers both objectives at
   4 ranks: deepseek imbalance 1.18 -> 1.09 with remote 0.505 -> 0.483,
   qwen 1.38 -> 1.19 with remote 0.564 -> 0.513. At multi-node the
   destination order additionally needs an owner-node tier.

Run: CUDA_VISIBLE_DEVICES=<free> python analyze_e2e_headroom.py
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


def widest_per_layer(trace):
    by_layer = {}
    for i, rec in enumerate(trace.records):
        name = str(rec["layer_name"])
        if name not in by_layer or int(rec["rows"]) > int(
            trace.records[by_layer[name]]["rows"]
        ):
            by_layer[name] = i
    return sorted(by_layer.values())


def load_model_all(model):
    spec = MODEL_SPECS[model]
    trace = ScoreTrace(
        REPO / "experiments" / "scalability_simulation" / "score_traces"
        / "humaneval" / model
    )
    launches = []
    wanted = set(widest_per_layer(trace))
    for i, (rec, logits) in enumerate(trace.launches()):
        if i not in wanted:
            continue
        v = np.ascontiguousarray(logits, dtype=np.float32)
        if v.shape[0] > ROWS:
            pick = np.linspace(0, v.shape[0] - 1, ROWS).astype(np.int64)
            v = np.ascontiguousarray(v[pick])
        rng = np.random.default_rng(SEED + i)
        noise = rng.random((v.shape[0], v.shape[1]), dtype=np.float32)
        launches.append((v, noise))
    return spec, launches


def load_model(model, max_layers=12):
    """Evenly sampled layer subset for the per-rank policy studies."""
    spec, launches = load_model_all(model)
    step = max(1, len(launches) // max_layers)
    return spec, launches[::step][:max_layers]


def topo(num_ranks, gpn, num_experts, rows_total):
    expert_ranks = core.linear_expert_ranks(num_experts, num_ranks)
    sources = core.virtual_source_ranks(rows_total, num_ranks, SEED)
    rank_nodes = (
        np.arange(num_ranks, dtype=np.int32) // gpn if gpn else None
    )
    return expert_ranks, sources, rank_nodes


ARMS = [
    # name, t_fix, topk_ref, freeze_frac, strat, is_topk_baseline
    ("topk", None, False, 0.0, False),
    ("comm t0.30 s(1)", 0.30, False, 0.0, False),
    ("tail t0.30 s(1) frz+strat", 0.30, False, 0.75, True),
    ("tail t0.30 s(k) frz+strat", 0.30, True, 0.75, True),
    ("tail t0.40 s(k) frz+strat", 0.40, True, 0.75, True),
    ("tail t0.50 s(k) frz+strat", 0.50, True, 0.75, True),
    ("tail t0.05 s(1) frz+strat [old ref]", 0.05, False, 0.75, True),
]


def resolve_freeze(frac, top_k):
    if frac <= 0:
        return 0
    return min(max(int(round(frac * top_k)), 1), top_k - 1)


def qualified_width(probs, t_fix, topk_ref, top_k):
    if t_fix is None:
        return float(top_k)
    if topk_ref:
        anchor = np.sort(probs, axis=1)[:, -top_k]
    else:
        anchor = probs.max(axis=1)
    thr = (t_fix * anchor)[:, None]
    return float(np.mean(np.maximum((probs >= thr).sum(axis=1), top_k)))


def assignment_arm(model, spec, launches, num_ranks, gpn):
    E, K = spec.experts, spec.top_k
    C, M = 32, 22
    values = np.concatenate([v for v, _ in launches], axis=0)
    noise = np.concatenate([n for _, n in launches], axis=0)
    probs = core.probabilities(values, "softmax")
    native = core.stable_topk(probs, K)
    native_mass = np.take_along_axis(probs, native, axis=1).sum(axis=1)
    expert_ranks, sources, rank_nodes = topo(num_ranks, gpn, E, values.shape[0])
    v_t = torch.from_numpy(values).to(DEV)
    n_t = torch.from_numpy(noise).to(DEV)
    er_t = torch.from_numpy(expert_ranks).to(DEV)
    src_t = torch.from_numpy(sources).to(DEV)
    rn_t = (
        torch.from_numpy(rank_nodes).to(DEV) if rank_nodes is not None else None
    )
    tiers = (0.0, 1.0, 2.0) if rank_nodes is not None else (0.0, 1.0, 1.0)
    print(f"\n== {model}  ranks={num_ranks} gpn={gpn}  layers={len(launches)}")
    hdr = (
        f"{'arm':38s} {'qual':>5s} {'remote':>7s} {'inter':>7s} "
        f"{'imbal':>6s} {'mass':>6s} {'reten':>6s}"
    )
    print(hdr)
    rows = {}
    for name, t_fix, topk_ref, frz, strat in ARMS:
        if t_fix is None:
            ids = native
        else:
            ids = run_laser_routing(
                v_t, n_t, top_k=K, max_candidates=C, m_choices=M,
                t_fix=t_fix, expert_ranks=er_t, token_owner_ranks=src_t,
                num_ranks=num_ranks, rank_nodes=rn_t, tiers=tiers,
                t_fix_use_topk_ref=topk_ref,
                freeze_top_slots=resolve_freeze(frz, K),
                locality_stratified_pool=strat,
            )
            ids = np.asarray(ids).astype(np.int64)
        met = core.routing_metrics(
            ids, sources, expert_ranks, num_ranks, rank_nodes
        )
        mass = float(
            (np.take_along_axis(probs, ids, axis=1).sum(axis=1) / native_mass)
            .mean()
        )
        reten = float(
            np.mean(
                [
                    len(set(a) & set(b)) / K
                    for a, b in zip(ids.tolist(), native.tolist())
                ]
            )
        )
        qual = qualified_width(probs, t_fix, topk_ref, K)
        inter = met.get("inter_node_fraction", float("nan"))
        print(
            f"{name:38s} {qual:5.1f} {met['remote_fraction']:7.3f} "
            f"{inter:7.3f} {met['rank_imbalance']:6.2f} {mass:6.3f} "
            f"{reten:6.2f}"
        )
        rows[name] = (met, mass, reten)
    return rows


PB_ARMS = [
    # name, assignment (t_fix, topk_ref, frz_frac, strat), cf (None = pb off)
    ("pb off, topk", (None, False, 0.0, False), None),
    ("pb cf1.10 on topk   [pb-only]", (None, False, 0.0, False), 1.10),
    ("pb cf1.05 on topk", (None, False, 0.0, False), 1.05),
    ("pb cf1.25 on topk", (None, False, 0.0, False), 1.25),
    ("pb off, tail s(k) t0.30", (0.30, True, 0.75, True), None),
    ("pb cf1.10 on tail s(k) t0.30 [combo]", (0.30, True, 0.75, True), 1.10),
]


def pb_arm(model, spec, launches, num_ranks, gpn, max_layers=12):
    E, K = spec.experts, spec.top_k
    C, M = 32, 22
    expert_ranks = core.linear_expert_ranks(E, num_ranks)
    rank_nodes = (
        np.arange(num_ranks, dtype=np.int32) // gpn if gpn else None
    )
    tiers = (0.0, 1.0, 2.0) if rank_nodes is not None else (0.0, 1.0, 1.0)
    er_t = torch.from_numpy(expert_ranks).to(DEV)
    rn_t = (
        torch.from_numpy(rank_nodes).to(DEV) if rank_nodes is not None else None
    )
    step = max(1, len(launches) // max_layers)
    sel = launches[::step][:max_layers]
    print(
        f"\n== PB {model}  ranks={num_ranks} gpn={gpn}  layers={len(sel)} "
        f"(per-rank batches of ~{ROWS // num_ranks} rows)"
    )
    print(
        f"{'arm':38s} {'imbal':>6s} {'remote':>7s} {'inter':>7s} "
        f"{'mass':>6s} {'moved':>6s}"
    )
    for name, (t_fix, topk_ref, frz, strat), cf in PB_ARMS:
        agg = {"imb": [], "rem": [], "inter": [], "mass": [], "moved": []}
        for v, n in sel:
            rows_n = v.shape[0]
            sources = core.virtual_source_ranks(rows_n, num_ranks, SEED)
            probs = core.probabilities(v, "softmax")
            native = core.stable_topk(probs, K)
            native_mass = np.take_along_axis(probs, native, axis=1).sum(axis=1)
            ids_all = np.empty((rows_n, K), dtype=np.int64)
            outs = []
            for r in range(num_ranks):
                mask = sources == r
                if not mask.any():
                    continue
                v_t = torch.from_numpy(np.ascontiguousarray(v[mask])).to(DEV)
                n_t = torch.from_numpy(np.ascontiguousarray(n[mask])).to(DEV)
                src_t = torch.full(
                    (int(mask.sum()),), r, dtype=torch.int32, device=DEV
                )
                out = run_laser_routing(
                    v_t, n_t, top_k=K,
                    max_candidates=(C if t_fix is not None else K),
                    m_choices=(M if t_fix is not None else K),
                    t_fix=(t_fix if t_fix is not None else 0.3),
                    expert_ranks=er_t, token_owner_ranks=src_t,
                    num_ranks=num_ranks, rank_nodes=rn_t, tiers=tiers,
                    t_fix_use_topk_ref=topk_ref,
                    freeze_top_slots=resolve_freeze(frz, K),
                    locality_stratified_pool=strat,
                    post_balance=cf is not None,
                    pb_max_candidates=C, pb_m_choices=M,
                    capacity_factor=(cf if cf is not None else 1.0),
                    sync=False,
                )
                outs.append((mask, out))
            torch.cuda.synchronize()
            for mask, out in outs:
                ids_all[mask] = np.asarray(out.cpu() if hasattr(out, "cpu") else out).astype(np.int64)
            met = core.routing_metrics(
                ids_all, sources, expert_ranks, num_ranks, rank_nodes
            )
            mass = float(
                (
                    np.take_along_axis(probs, ids_all, axis=1).sum(axis=1)
                    / native_mass
                ).mean()
            )
            moved = float(np.mean(ids_all != native))
            agg["imb"].append(met["rank_imbalance"])
            agg["rem"].append(met["remote_fraction"])
            agg["inter"].append(met.get("inter_node_fraction", float("nan")))
            agg["mass"].append(mass)
            agg["moved"].append(moved)
        print(
            f"{name:38s} {np.mean(agg['imb']):6.2f} "
            f"{np.mean(agg['rem']):7.3f} {np.mean(agg['inter']):7.3f} "
            f"{np.mean(agg['mass']):6.3f} {np.mean(agg['moved']):6.3f}"
        )




def sk_pool(probs, noise, top_k, c, m, t_fix):
    """pb pool: t_fix-qualified top-C by prob (s(k) anchor), noise-cut to M."""
    rows, _ = probs.shape
    order = core.stable_topk(probs, c)
    vals = np.take_along_axis(probs, order, axis=1)
    anchor = vals[:, top_k - 1][:, None]
    ok = (np.arange(c)[None, :] < top_k) | (vals >= t_fix * anchor)
    pool = np.where(ok, order, -1)
    counts = ok.sum(axis=1)
    out = np.full((rows, m), -1, dtype=np.int64)
    for r in range(rows):
        ids = pool[r][pool[r] >= 0]
        if len(ids) <= m:
            out[r, : len(ids)] = ids
        else:
            nz = noise[r, ids]
            keep = np.argsort(-nz, kind="stable")[:m]
            out[r, : m] = ids[np.sort(keep)]
    return out


def comm_aware_pb(ids, probs, subset, expert_ranks, rank_nodes, owner,
                  num_ranks, cf, remote_movers_only=False, loads=None,
                  cap=None):
    """Mirror PB with comm-aware mover + destination policy.

    Movers: slots on over-cap ranks, ALREADY-REMOTE (vs owner) first, weakest
    prob within each class. Destinations: under-cap pool candidates tiered
    owner rank -> owner node -> anywhere, then least-loaded, then prob.
    """
    out = ids.copy()
    top_k = out.shape[1]
    if loads is None:
        loads = np.bincount(
            expert_ranks[out].reshape(-1), minlength=num_ranks
        ).astype(np.int64)
    if cap is None:
        cap = core.post_balance_capacity(out.size, num_ranks, cf)
    owner_node = rank_nodes[owner] if rank_nodes is not None else None
    for row in range(out.shape[0]):
        def slot_key(slot):
            e = int(out[row, slot])
            is_local = int(expert_ranks[e]) == owner
            return (1 if is_local else 0, float(probs[row, e]), -slot)

        for slot in sorted(range(top_k), key=slot_key):
            current = int(out[row, slot])
            src = int(expert_ranks[current])
            if loads[src] <= cap:
                continue
            if remote_movers_only and src == owner:
                # Phase 1 sheds only already-remote slots: a remote->remote
                # move is comm-neutral, remote->owner is a comm win, and the
                # owner's own local slots stay pinned.
                continue
            selected = set(map(int, out[row]))
            eligible = [
                int(c)
                for c in subset[row]
                if c >= 0
                and int(c) not in selected
                and int(expert_ranks[c]) != src
                and loads[expert_ranks[c]] < cap
            ]
            if not eligible:
                continue

            def dest_key(e):
                r = int(expert_ranks[e])
                if r == owner:
                    tier = 0
                elif rank_nodes is not None and rank_nodes[r] == owner_node:
                    tier = 1
                else:
                    tier = 2
                return (tier, int(loads[r]), -float(probs[row, e]), e)

            repl = min(eligible, key=dest_key)
            loads[src] -= 1
            loads[int(expert_ranks[repl])] += 1
            out[row, slot] = repl
    return out, loads, cap


def home_exempt_pb(ids, probs, subset, expert_ranks, rank_nodes, owner,
                   num_ranks, cf):
    """Home-exempt PB for locality arms: the batch's own rank is exempt from
    the cap (its local slots are exactly what locality earned, and in the
    union every rank keeps its own), and only the REMOTE spread is capped at
    cf x its per-remote-rank mean. Destinations prefer the owner rank (a
    comm win), then least-loaded remote."""
    out = ids.copy()
    top_k = out.shape[1]
    loads = np.bincount(
        expert_ranks[out].reshape(-1), minlength=num_ranks
    ).astype(np.int64)
    remote_total = int(out.size - loads[owner])
    if num_ranks <= 1 or remote_total == 0:
        return out
    cap = core.post_balance_capacity(
        remote_total, num_ranks - 1, cf
    )
    for row in range(out.shape[0]):
        def slot_key(slot):
            return (float(probs[row, out[row, slot]]), -slot)

        for slot in sorted(range(top_k), key=slot_key):
            current = int(out[row, slot])
            src = int(expert_ranks[current])
            if src == owner or loads[src] <= cap:
                continue
            selected = set(map(int, out[row]))
            eligible = [
                int(c)
                for c in subset[row]
                if c >= 0
                and int(c) not in selected
                and int(expert_ranks[c]) != src
                and (
                    int(expert_ranks[c]) == owner
                    or loads[expert_ranks[c]] < cap
                )
            ]
            if not eligible:
                continue

            def dest_key(e):
                r = int(expert_ranks[e])
                return (
                    0 if r == owner else 1,
                    int(loads[r]),
                    -float(probs[row, e]),
                    e,
                )

            repl = min(eligible, key=dest_key)
            loads[src] -= 1
            loads[int(expert_ranks[repl])] += 1
            out[row, slot] = repl
    return out


def two_phase_pb(ids, probs, subset, expert_ranks, rank_nodes, owner,
                 num_ranks, cf):
    out, loads, cap = comm_aware_pb(
        ids, probs, subset, expert_ranks, rank_nodes, owner, num_ranks, cf,
        remote_movers_only=True,
    )
    out, _, _ = comm_aware_pb(
        out, probs, subset, expert_ranks, rank_nodes, owner, num_ranks, cf,
        loads=loads, cap=cap,
    )
    return out


def run_policies(model, num_ranks, gpn):
    spec, launches = load_model(model)
    E, K = spec.experts, spec.top_k
    C, M = 32, 22
    expert_ranks = core.linear_expert_ranks(E, num_ranks)
    rank_nodes = (
        np.arange(num_ranks, dtype=np.int32) // gpn if gpn else None
    )
    tiers = (0.0, 1.0, 2.0) if rank_nodes is not None else (0.0, 1.0, 1.0)
    er_t = torch.from_numpy(expert_ranks).to(DEV)
    rn_t = (
        torch.from_numpy(rank_nodes).to(DEV) if rank_nodes is not None else None
    )
    frz = min(max(int(round(0.75 * K)), 1), K - 1)

    ARMS = [
        # (label, base: "topk"|"tail", pb: None|"kernel-s1"|"kernel-sk"|"mirror"|"mirror-comm")
        ("topk baseline", "topk", None),
        ("pb kernel cf1.05, s(1) pool [today]", "topk", "kernel-s1"),
        ("pb kernel cf1.05, s(k) pool", "topk", "kernel-sk"),
        ("pb mirror  cf1.05, s(k) pool", "topk", "mirror"),
        ("pb COMM-AWARE cf1.05, s(k) pool", "topk", "mirror-comm"),
        ("pb 2-PHASE remote-first cf1.05", "topk", "mirror-2p"),
        ("tail s(k) t0.30 (no pb)", "tail", None),
        ("tail + pb kernel cf1.05 [naive combo]", "tail", "kernel-sk"),
        ("tail + pb COMM-AWARE cf1.05", "tail", "mirror-comm"),
        ("tail + pb 2-PHASE remote-first cf1.05", "tail", "mirror-2p"),
        ("tail + pb HOME-EXEMPT cf1.05", "tail", "mirror-he"),
        ("tail + pb HOME-EXEMPT cf1.25", "tail", "mirror-he25"),
        ("pb HOME-EXEMPT cf1.05 on topk", "topk", "mirror-he"),
    ]
    print(f"\n== {model}  ranks={num_ranks} gpn={gpn}  layers={len(launches)}")
    print(f"{'arm':40s} {'imbal':>6s} {'remote':>7s} {'inter':>7s} {'mass':>6s}")
    for label, base, pb in ARMS:
        agg = {"imb": [], "rem": [], "inter": [], "mass": []}
        for v, n in launches:
            rows_n = v.shape[0]
            sources = core.virtual_source_ranks(rows_n, num_ranks, SEED)
            probs = core.probabilities(v, "softmax")
            native = core.stable_topk(probs, K)
            native_mass = np.take_along_axis(probs, native, axis=1).sum(axis=1)
            ids_all = np.empty((rows_n, K), dtype=np.int64)
            for r in range(num_ranks):
                mask = sources == r
                vr, nr = v[mask], n[mask]
                if base == "topk" and pb in (None, "mirror", "mirror-comm", "mirror-2p", "mirror-he", "mirror-he25"):
                    ids = core.stable_topk(
                        core.probabilities(vr, "softmax"), K
                    )
                elif pb in ("kernel-s1", "kernel-sk"):
                    ids = np.asarray(run_laser_routing(
                        torch.from_numpy(np.ascontiguousarray(vr)).to(DEV),
                        torch.from_numpy(np.ascontiguousarray(nr)).to(DEV),
                        top_k=K,
                        max_candidates=(C if base == "tail" else K),
                        m_choices=(M if base == "tail" else K),
                        t_fix=0.3, expert_ranks=er_t,
                        token_owner_ranks=torch.full(
                            (int(mask.sum()),), r, dtype=torch.int32,
                            device=DEV,
                        ),
                        num_ranks=num_ranks, rank_nodes=rn_t, tiers=tiers,
                        t_fix_use_topk_ref=(pb == "kernel-sk"),
                        freeze_top_slots=(frz if base == "tail" else 0),
                        locality_stratified_pool=(base == "tail"),
                        post_balance=True, pb_max_candidates=C,
                        pb_m_choices=M, capacity_factor=1.05,
                    )).astype(np.int64)
                else:  # tail assignment without pb, or as mirror input
                    ids = np.asarray(run_laser_routing(
                        torch.from_numpy(np.ascontiguousarray(vr)).to(DEV),
                        torch.from_numpy(np.ascontiguousarray(nr)).to(DEV),
                        top_k=K, max_candidates=C, m_choices=M, t_fix=0.3,
                        expert_ranks=er_t,
                        token_owner_ranks=torch.full(
                            (int(mask.sum()),), r, dtype=torch.int32,
                            device=DEV,
                        ),
                        num_ranks=num_ranks, rank_nodes=rn_t, tiers=tiers,
                        t_fix_use_topk_ref=True, freeze_top_slots=frz,
                        locality_stratified_pool=True,
                    )).astype(np.int64) if base == "tail" else ids
                if pb in ("mirror", "mirror-comm", "mirror-2p", "mirror-he", "mirror-he25"):
                    pr = core.probabilities(vr, "softmax")
                    pool = sk_pool(pr, nr, K, C, M, 0.3)
                    if pb == "mirror":
                        ids, _ = core.post_balance(
                            ids, pr, pool, expert_ranks, num_ranks, 1.05
                        )
                    elif pb in ("mirror-he", "mirror-he25"):
                        ids = home_exempt_pb(
                            ids, pr, pool, expert_ranks, rank_nodes, r,
                            num_ranks, 1.25 if pb == "mirror-he25" else 1.05,
                        )
                    elif pb == "mirror-comm":
                        ids, _, _ = comm_aware_pb(
                            ids, pr, pool, expert_ranks, rank_nodes, r,
                            num_ranks, 1.05,
                        )
                    else:
                        ids = two_phase_pb(
                            ids, pr, pool, expert_ranks, rank_nodes, r,
                            num_ranks, 1.05,
                        )
                ids_all[mask] = ids
            met = core.routing_metrics(
                ids_all, sources, expert_ranks, num_ranks, rank_nodes
            )
            mass = float(
                (np.take_along_axis(probs, ids_all, axis=1).sum(axis=1)
                 / native_mass).mean()
            )
            agg["imb"].append(met["rank_imbalance"])
            agg["rem"].append(met["remote_fraction"])
            agg["inter"].append(met.get("inter_node_fraction", float("nan")))
            agg["mass"].append(mass)
        print(
            f"{label:40s} {np.mean(agg['imb']):6.2f} "
            f"{np.mean(agg['rem']):7.3f} {np.mean(agg['inter']):7.3f} "
            f"{np.mean(agg['mass']):6.3f}"
        )


if __name__ == "__main__":
    for model in ("deepseek", "qwen"):
        spec, launches = load_model_all(model)
        assignment_arm(model, spec, launches, 4, 0)   # single node, 4 GPUs
        assignment_arm(model, spec, launches, 32, 4)  # 8 nodes x 4 GPUs
    for model in ("deepseek", "qwen"):
        run_policies(model, 4, 0)
        run_policies(model, 32, 4)
