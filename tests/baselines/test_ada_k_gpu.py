"""GPU checks for the vLLM side of Ada-K: masked slots through the Triton
fused-MoE path and the router against vLLM's own fused top-k."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference_moe(x, w1, w2, weights, ids):
    """Dense reference: sum_j w_j * W2 silu_and_mul(W1 x)."""
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            h = x[t].float() @ w1[e].float().t()
            gate, up = h.chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate) * up
            out[t] += float(weights[t, j]) * (act @ w2[e].float().t())
    return out


@pytest.mark.parametrize("num_tokens,num_experts,k_max", [(37, 8, 4), (64, 16, 16)])
def test_fused_experts_honours_masked_slots(num_tokens, num_experts, k_max):
    from baselines.ada_k.routing import variable_topk
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        set_invalid_topk_slot_handling,
    )

    torch.manual_seed(0)
    hidden, inter = 64, 96
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)
        / 8
    )
    w2 = (
        torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16) / 8
    )
    probs = torch.softmax(torch.randn(num_tokens, num_experts, device="cuda") * 2, -1)
    k_star = torch.randint(1, k_max + 1, (num_tokens,), device="cuda")
    weights, ids = variable_topk(probs, k_star, k_max, renormalize=True)
    assert (ids < 0).any(), "test needs masked slots"

    set_invalid_topk_slot_handling(True)
    try:
        out = fused_experts(x, w1, w2, weights, ids, inplace=False)
    finally:
        set_invalid_topk_slot_handling(False)
    ref = _reference_moe(x, w1, w2, weights, ids)
    torch.testing.assert_close(out.float(), ref, atol=6e-2, rtol=6e-2)


def test_router_fixed_k_matches_fused_topk(tmp_path):
    from baselines.ada_k.checkpoint import save_allocators
    from baselines.ada_k.vllm_integration import AdaKConfig, AdaKRouter
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, k = 50, 16, 32, 4
    weights = {3: torch.randn(num_experts, hidden)}
    save_allocators(tmp_path, weights, {"default_top_k": k, "renormalize": True})
    cfg = AdaKConfig(allocator_path=str(tmp_path), decision="fixed", fixed_k=k, max_k=k)
    router = AdaKRouter.for_layer(
        cfg,
        prefix="model.layers.3.block_sparse_moe",
        num_experts=num_experts,
        hidden_size=hidden,
        default_top_k=k,
        renormalize=True,
    )
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)
    w, ids = router(x, logits, topk=k, renormalize=True)
    ref_w, ref_ids, _ = fused_topk(x, logits, k, renormalize=True)
    # fixed_k == max_k goes through vLLM's own kernel: bit-exact parity.
    assert torch.equal(ids.long(), ref_ids.long())
    assert torch.equal(w, ref_w)

    # Variable k* with renormalisation: the kept prefix is renormalised by
    # hand, so compare against a torch reference instead of bit-equality.
    cfg = AdaKConfig(allocator_path=str(tmp_path), decision="argmax", max_k=8)
    router = AdaKRouter.for_layer(
        cfg,
        prefix="model.layers.3.block_sparse_moe",
        num_experts=num_experts,
        hidden_size=hidden,
        default_top_k=k,
        renormalize=True,
    )
    w, ids = router(x, logits, topk=8, renormalize=True)
    k_star = router.decide(x)
    assert torch.equal((ids >= 0).sum(-1), k_star.to(ids.device).to(torch.int64))
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w[:, 0]))
    probs = torch.softmax(logits.float(), -1)
    top8 = torch.topk(probs, 8, -1)
    kept = torch.where(ids >= 0, top8.values, torch.zeros_like(top8.values))
    torch.testing.assert_close(
        w, kept / kept.sum(-1, keepdim=True), atol=1e-5, rtol=1e-5
    )


def test_router_argmax_masks_and_reports_stats(tmp_path):
    from baselines.ada_k.checkpoint import save_allocators
    from baselines.ada_k.vllm_integration import (
        AdaKConfig,
        AdaKRouter,
        get_ada_k_stats,
    )

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, k = 40, 8, 16, 2
    save_allocators(
        tmp_path, {0: torch.randn(num_experts, hidden)}, {"default_top_k": k}
    )
    cfg = AdaKConfig(
        allocator_path=str(tmp_path),
        decision="argmax",
        max_k=6,
        min_k=1,
        log_interval=1,
    )
    router = AdaKRouter.for_layer(
        cfg,
        prefix="model.layers.0.mlp",
        num_experts=num_experts,
        hidden_size=hidden,
        default_top_k=k,
        renormalize=False,
    )
    get_ada_k_stats().reset()
    x = torch.randn(num_tokens, hidden, device="cuda")
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    w, ids = router(x, logits, topk=6, renormalize=False)
    k_star = router.decide(x)
    assert torch.equal((ids >= 0).sum(-1), k_star.to(torch.int32).to(ids.device).long())
    assert torch.all(w[ids < 0] == 0)
    probs = torch.softmax(logits, -1)
    top = torch.topk(probs, 6, -1).values
    torch.testing.assert_close(torch.where(ids >= 0, top, torch.zeros_like(top)), w)
    snap = get_ada_k_stats().snapshot()
    assert snap["act"] == pytest.approx(k_star.float().mean().item())
    with pytest.raises(ValueError):
        router(x, logits, topk=5, renormalize=False)


def test_masked_slots_are_bit_exact_with_fewer_slots():
    """Padding a fixed top-8 routing to 16 slots (8 masked) must not change
    the fused-MoE output at all; this is the serving-side parity guarantee."""
    from baselines.ada_k.routing import mask_sorted_topk
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        set_invalid_topk_slot_handling,
    )

    torch.manual_seed(0)
    # k > 4 on purpose: vLLM's moe_sum uses a bf16-accumulating kernel for
    # top_k in {2, 3, 4} and fp32 at::sum_out above, so padding a k <= 4
    # model to more than 4 slots changes accumulation at the bf16-ulp level.
    num_tokens, num_experts, hidden, inter, k = 96, 32, 128, 96, 8
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)
        / 8
    )
    w2 = (
        torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16) / 8
    )
    ref_w, ref_ids, _ = fused_topk(x, logits, k, renormalize=False)
    top_p, top_i, _ = fused_topk(x, logits, 2 * k, renormalize=False)
    k_star = torch.full((num_tokens,), k, device="cuda")
    weights, ids = mask_sorted_topk(top_p, top_i, k_star, renormalize=False)
    assert torch.equal(weights[:, :k], ref_w) and torch.equal(ids[:, :k], ref_ids)
    reference = fused_experts(x, w1, w2, ref_w, ref_ids, inplace=False)
    set_invalid_topk_slot_handling(True)
    try:
        padded = fused_experts(x, w1, w2, weights, ids, inplace=False)
    finally:
        set_invalid_topk_slot_handling(False)
    assert torch.equal(padded, reference)


def test_fused_experts_many_slots_large_batch_no_int32_overflow():
    """Regression: with top_k = num_experts slots the intermediate cache has
    M * top_k * N elements, which crossed 2**31 for Mixtral shapes at ~9.4k
    tokens and made the Triton kernel's int32 row offsets wrap (illegal memory
    access). Token offsets are now int64."""
    from vllm.model_executor.layers.fused_moe.config import (
        fp8_w8a8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, inter = 9600, 8, 4096, 14336
    assert num_tokens * num_experts * 2 * inter > 2**31
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)
        / 60
    ).to(torch.float8_e4m3fn)
    w2 = (
        torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16)
        / 60
    ).to(torch.float8_e4m3fn)
    scales = torch.ones(num_experts, device="cuda")
    qc = fp8_w8a8_moe_quant_config(
        w1_scale=scales,
        w2_scale=scales,
        a1_scale=torch.tensor(1.0, device="cuda"),
        a2_scale=torch.tensor(1.0, device="cuda"),
    )
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)
    weights, ids, _ = fused_topk(x, logits, num_experts, renormalize=True)
    out = fused_experts(x, w1, w2, weights, ids, inplace=False, quant_config=qc)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
