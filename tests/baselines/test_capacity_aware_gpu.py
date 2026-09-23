"""GPU checks for the Capacity-Aware vLLM router."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _router(**overrides):
    from baselines.capacity_aware.vllm_integration import (
        CapacityAwareConfig,
        CapacityAwareRouter,
    )

    cfg_kwargs = dict(capacity_factor=1.0, mode="token_drop")
    cfg_kwargs.update(overrides.pop("config", {}))
    kwargs = dict(
        layer_idx=0,
        num_experts=16,
        default_top_k=4,
        renormalize=True,
        ep_size=2,
        ep_rank=0,
        dp_size=1,
        dp_rank=0,
    )
    kwargs.update(overrides)
    return CapacityAwareRouter(CapacityAwareConfig(**cfg_kwargs), **kwargs)


def test_no_capacity_is_bit_exact_vanilla():
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

    torch.manual_seed(0)
    router = _router(config={"capacity_factor": None})
    x = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(64, 16, device="cuda", dtype=torch.bfloat16)
    w, ids = router(x, logits, topk=4, renormalize=True)
    ref_w, ref_ids, _ = fused_topk(x, logits, 4, renormalize=True)
    assert torch.equal(ids, ref_ids) and torch.equal(w, ref_w)


def test_token_drop_caps_loads_and_runs_through_fused_experts():
    from baselines.capacity_aware import expert_capacity, expert_loads
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        set_invalid_topk_slot_handling,
    )

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, inter, k = 128, 16, 64, 96, 4
    router = _router(config={"capacity_factor": 1.0, "mode": "token_drop"})
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = (torch.randn(num_tokens, num_experts, device="cuda") * 3).to(
        torch.bfloat16
    )
    w, ids = router(x, logits, topk=k, renormalize=True)
    cap = expert_capacity(1.0, k, num_tokens, num_experts)
    assert expert_loads(ids, num_experts).max().item() <= cap
    assert (ids < 0).any(), "expect drops with sharp logits"
    kept_rows = (ids >= 0).any(1)
    torch.testing.assert_close(
        w.sum(-1)[kept_rows], torch.ones_like(w.sum(-1)[kept_rows])
    )
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)
        / 8
    )
    w2 = (
        torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16) / 8
    )
    set_invalid_topk_slot_handling(True)
    try:
        out = fused_experts(x, w1, w2, w, ids, inplace=False)
    finally:
        set_invalid_topk_slot_handling(False)
    # dense reference with the same (kept) assignments
    ref = torch.zeros(num_tokens, hidden, device="cuda")
    for t in range(num_tokens):
        for s in range(k):
            e = int(ids[t, s])
            if e < 0:
                continue
            h = x[t].float() @ w1[e].float().t()
            g, u = h.chunk(2)
            ref[t] += float(w[t, s]) * (
                (torch.nn.functional.silu(g) * u) @ w2[e].float().t()
            )
    torch.testing.assert_close(out.float(), ref, atol=6e-2, rtol=6e-2)


def test_expanded_drop_slots_and_local_experts():
    from baselines.capacity_aware import expert_capacity, expert_loads

    torch.manual_seed(0)
    num_tokens, num_experts, k = 96, 16, 4
    router = _router(
        config={"capacity_factor": 1.0, "mode": "expanded_drop"}, ep_size=2, ep_rank=1
    )
    assert router.slots == k + 8
    x = torch.randn(num_tokens, 32, device="cuda", dtype=torch.bfloat16)
    logits = (torch.randn(num_tokens, num_experts, device="cuda") * 3).to(
        torch.bfloat16
    )
    w, ids = router(x, logits, topk=k + 8, renormalize=True)
    assert ids.shape == (num_tokens, k + 8)
    extra = ids[:, k:]
    # expanded proposals come from this rank's experts (ids 8..15 on rank 1 of 2)
    assert torch.all((extra < 0) | (extra >= 8))
    cap = expert_capacity(1.0, k, num_tokens, num_experts)
    assert expert_loads(ids, num_experts).max().item() <= cap
    assert (extra >= 0).any()


def test_capacity_router_is_cuda_graph_capturable():
    from tests.baselines.test_sere_gpu import _capture_router

    torch.manual_seed(0)
    x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    for mode, slots in (("token_drop", 4), ("expanded_drop", 4 + 8)):
        router = _router(config={"capacity_factor": 1.0, "mode": mode})
        w, ids = _capture_router(router, x, logits, slots, True)
        assert ids.shape == (32, slots) and torch.isfinite(w).all()
