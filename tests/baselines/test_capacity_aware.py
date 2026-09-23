"""CPU tests for Capacity-Aware Token Drop / Expanded Drop, including a port of
the official released token-drop selection as an oracle."""

import math

import pytest
import torch

from baselines.capacity_aware import (
    Segment,
    capacity_aware_route,
    expert_capacity,
    expert_loads,
    local_expert_table,
)


def _probs(t=64, e=8, seed=0, sharp=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(t, e, generator=g) * sharp, dim=-1)


# ---- oracle: the released code's _token_drop_by_score (strategy 'score') ----
def official_token_drop(scores, gamma, top_k):
    t, e = scores.shape
    cap = max(1, int(math.ceil(gamma * top_k * (t / e))))
    _, topk_idx = torch.topk(scores, k=top_k, dim=-1, sorted=False)
    mask = torch.zeros((t, e), dtype=torch.bool).scatter_(-1, topk_idx, True)
    usage = mask.sum(dim=0)
    cols = (usage > cap).nonzero(as_tuple=True)[0]
    if cols.numel() > 0:
        masked = scores[:, cols].masked_fill(~mask[:, cols], float("-inf"))
        _, keep_idx = torch.topk(masked, k=min(cap, t), dim=0, sorted=False)
        mask[:, cols] = torch.zeros_like(mask[:, cols]).scatter(0, keep_idx, True)
    return mask, cap


def test_capacity_formula_matches_official_rounding():
    assert expert_capacity(1.5, 2, 64, 8) == math.ceil(1.5 * 2 * 64 / 8)
    assert expert_capacity(0.1, 2, 3, 64) == 1  # never below 1
    assert expert_capacity(1.0, 8, 100, 128) == math.ceil(8 * 100 / 128)


def test_no_capacity_is_plain_topk():
    probs = _probs()
    w, ids = capacity_aware_route(probs, 2, None, renormalize=True)
    ref_w, ref_i = torch.topk(probs, 2, dim=-1)
    assert torch.equal(ids.long(), ref_i)
    torch.testing.assert_close(w, ref_w / ref_w.sum(-1, keepdim=True))


@pytest.mark.parametrize("gamma", [0.5, 1.0, 1.5])
def test_token_drop_matches_official_selection_and_capacity(gamma):
    probs = _probs(t=96, e=8, sharp=4.0)
    k = 2
    w, ids = capacity_aware_route(
        probs, k, gamma, keep_empty_fallback=False, renormalize=False
    )
    mine = torch.zeros(96, 8, dtype=torch.bool)
    for row in range(96):
        for slot in range(k):
            if ids[row, slot] >= 0:
                mine[row, ids[row, slot]] = True
    oracle, cap = official_token_drop(probs, gamma, k)
    assert torch.equal(mine, oracle)
    loads = expert_loads(ids, 8)
    assert loads.max().item() <= cap
    # kept weights are the raw softmax probabilities when not renormalising
    kept = ids >= 0
    top_p, top_i = torch.topk(probs, k, dim=-1)
    torch.testing.assert_close(w[kept], top_p[kept])
    assert torch.all(w[~kept] == 0)


def test_dropped_tokens_are_the_lowest_scoring_and_weights_renormalise():
    probs = _probs(t=40, e=4, sharp=5.0)
    k = 2
    w, ids = capacity_aware_route(
        probs, k, 1.0, renormalize=True, keep_empty_fallback=False
    )
    cap = expert_capacity(1.0, k, 40, 4)
    top_p, top_i = torch.topk(probs, k, dim=-1)
    for e in range(4):
        proposals = [
            (top_p[t, s].item(), t)
            for t in range(40)
            for s in range(k)
            if top_i[t, s] == e
        ]
        kept = {t for t in range(40) for s in range(k) if ids[t, s] == e}
        if len(proposals) > cap:
            assert len(kept) == cap
            worst_kept = min(p for p, t in proposals if t in kept)
            best_dropped = max(p for p, t in proposals if t not in kept)
            assert worst_kept >= best_dropped
    kept_rows = (ids >= 0).any(dim=1)
    torch.testing.assert_close(w[kept_rows].sum(-1), torch.ones(int(kept_rows.sum())))


def test_empty_fallback_keeps_argmax_expert():
    # every token loves expert 0: capacity forces drops; fallback keeps argmax
    probs = torch.full((10, 4), 0.01)
    probs[:, 0] = 0.97
    probs[:, 1] = 0.01
    w, ids = capacity_aware_route(probs, 1, 0.5, keep_empty_fallback=False)
    assert (ids >= 0).sum() == expert_capacity(0.5, 1, 10, 4)
    w2, ids2 = capacity_aware_route(probs, 1, 0.5, keep_empty_fallback=True)
    assert torch.all(ids2[:, 0] == 0) and torch.all(w2[:, 0] == 1.0)


def test_capacity_is_enforced_per_device_segment():
    probs = _probs(t=64, e=8, sharp=4.0)
    segs = [Segment(0, 32, 0), Segment(32, 64, 1)]
    w, ids = capacity_aware_route(
        probs, 2, 1.0, segments=segs, keep_empty_fallback=False
    )
    cap = expert_capacity(1.0, 2, 32, 8)
    for seg in segs:
        assert expert_loads(ids[seg.start : seg.end], 8).max().item() <= cap
    # equals running each segment alone
    for seg in segs:
        w_s, ids_s = capacity_aware_route(
            probs[seg.start : seg.end], 2, 1.0, keep_empty_fallback=False
        )
        assert torch.equal(ids_s, ids[seg.start : seg.end])


def test_expanded_drop_adds_only_local_experts_and_respects_capacity():
    probs = _probs(t=48, e=8, sharp=4.0)
    expert_rank = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    segs = [Segment(0, 24, 0), Segment(24, 48, 1)]
    w, ids = capacity_aware_route(
        probs,
        2,
        1.0,
        segments=segs,
        expert_rank=expert_rank,
        mode="expanded_drop",
        keep_empty_fallback=False,
    )
    assert ids.shape == (48, 2 + 4)
    top_i = torch.topk(probs, 2, dim=-1).indices
    for t in range(48):
        rank = 0 if t < 24 else 1
        extra = ids[t, 2:]
        extra = extra[extra >= 0]
        # expanded slots are local experts of the token's device, not in its top-k
        assert all(expert_rank[e] == rank for e in extra.tolist())
        assert not set(extra.tolist()) & set(top_i[t].tolist())
    cap = expert_capacity(1.0, 2, 24, 8)
    for seg in segs:
        assert expert_loads(ids[seg.start : seg.end], 8).max().item() <= cap
    # more experts per token than k are allowed (paper) ...
    assert ((ids >= 0).sum(dim=1) > 2).any()
    # ... unless the official-code trim is requested
    w_k, ids_k = capacity_aware_route(
        probs,
        2,
        1.0,
        segments=segs,
        expert_rank=expert_rank,
        mode="expanded_drop",
        keep_empty_fallback=False,
        max_experts_per_token=2,
    )
    assert ((ids_k >= 0).sum(dim=1) <= 2).all()
    torch.testing.assert_close(
        w.sum(-1)[(ids >= 0).any(1)], torch.ones(int((ids >= 0).any(1).sum()))
    )


def test_expanded_drop_bounds_every_expert_and_reuses_topk_survivors():
    """Alg. 2 enforces the same per-expert bound on the enlarged candidate set;
    an expanded proposal may outrank a weaker top-k proposal, so the kept sets
    can differ from Token Drop (the paper's Alg. 2 scores all candidates alike)."""
    probs = _probs(t=64, e=8, sharp=4.0)
    expert_rank = torch.zeros(8, dtype=torch.long)  # single device: all experts local
    w_td, ids_td = capacity_aware_route(probs, 2, 0.75, keep_empty_fallback=False)
    w_ed, ids_ed = capacity_aware_route(
        probs,
        2,
        0.75,
        expert_rank=expert_rank,
        mode="expanded_drop",
        keep_empty_fallback=False,
    )
    cap = expert_capacity(0.75, 2, 64, 8)
    assert expert_loads(ids_td, 8).max().item() <= cap
    loads_ed = expert_loads(ids_ed, 8)
    assert loads_ed.max().item() <= cap
    # every expert is now filled to capacity (all tokens propose all experts)
    assert torch.all(loads_ed == cap)
    # kept pairs are the highest-probability proposals per expert
    for e in range(8):
        kept = {t for t in range(64) for s in range(10) if ids_ed[t, s] == e}
        order = torch.argsort(probs[:, e], descending=True).tolist()
        assert kept == set(order[:cap])


def test_device_scope_bounds_summed_device_load():
    probs = _probs(t=64, e=8, sharp=4.0)
    expert_rank = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    w, ids = capacity_aware_route(
        probs,
        2,
        1.0,
        expert_rank=expert_rank,
        scope="device",
        keep_empty_fallback=False,
    )
    cap_dev = expert_capacity(1.0, 2, 64, 2)
    loads = expert_loads(ids, 8)
    assert loads[:4].sum().item() <= cap_dev and loads[4:].sum().item() <= cap_dev
    # expert-level scope would have been stricter for a hot expert
    w_e, ids_e = capacity_aware_route(
        probs,
        2,
        1.0,
        expert_rank=expert_rank,
        scope="expert",
        keep_empty_fallback=False,
    )
    assert (ids_e >= 0).sum() <= (ids >= 0).sum()


def test_order_and_random_strategies_and_table():
    probs = _probs(t=32, e=4, sharp=6.0)
    w_o, ids_o = capacity_aware_route(
        probs, 1, 0.5, strategy="order", keep_empty_fallback=False
    )
    w_r, ids_r = capacity_aware_route(
        probs, 1, 0.5, strategy="reverse_order", keep_empty_fallback=False
    )
    cap = expert_capacity(0.5, 1, 32, 4)
    top1 = torch.topk(probs, 1, dim=-1).indices[:, 0]
    for e in range(4):
        rows = (top1 == e).nonzero(as_tuple=True)[0].tolist()
        if len(rows) > cap:
            assert [t for t in rows if ids_o[t, 0] >= 0] == rows[:cap]  # earliest kept
            assert [t for t in rows if ids_r[t, 0] >= 0] == rows[-cap:]  # latest kept
    g = torch.Generator().manual_seed(0)
    w_rand, ids_rand = capacity_aware_route(
        probs, 1, 0.5, strategy="random", generator=g, keep_empty_fallback=False
    )
    assert expert_loads(ids_rand, 4).max().item() <= cap
    table = local_expert_table(torch.tensor([0, 1, 0, 1, 1]), 2)
    assert table.tolist() == [[0, 2, -1], [1, 3, 4]]
