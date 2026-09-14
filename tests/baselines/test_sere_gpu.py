"""GPU checks for the SERE vLLM router."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _save_sim(tmp_path, num_experts, layers, seed=0):
    from baselines.sere.similarity import save_similarity

    g = torch.Generator().manual_seed(seed)
    mats = {}
    for idx in layers:
        m = torch.rand(num_experts, num_experts, generator=g)
        m = 0.5 * (m + m.T)
        m.fill_diagonal_(1.0)
        mats[idx] = m
    save_similarity(tmp_path, mats, {"method": "test"})
    return mats


@pytest.mark.parametrize("renormalize", [True, False])
def test_select_all_is_bit_exact_vanilla(tmp_path, renormalize):
    from baselines.sere.vllm_integration import SEREConfig, SERERouter
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, k = 64, 16, 32, 4
    _save_sim(tmp_path, num_experts, [2])
    cfg = SEREConfig(similarity_path=str(tmp_path), select_top_k=k, threshold=0.0)
    router = SERERouter.for_layer(
        cfg, prefix="model.layers.2.mlp", num_experts=num_experts, default_top_k=k
    )
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)
    w, ids = router(x, logits, topk=k, renormalize=renormalize)
    ref_w, ref_ids, _ = fused_topk(x, logits, k, renormalize=renormalize)
    assert torch.equal(ids, ref_ids) and torch.equal(w, ref_w)


def test_rerouting_reduces_active_experts_and_matches_reference(tmp_path):
    from baselines.sere.rerouting import count_active_experts, reroute_experts
    from baselines.sere.vllm_integration import SEREConfig, SERERouter
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        set_invalid_topk_slot_handling,
    )

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, inter, k = 48, 16, 64, 96, 4
    mats = _save_sim(tmp_path, num_experts, [0])
    cfg = SEREConfig(similarity_path=str(tmp_path), select_top_k=1, threshold=0.0)
    router = SERERouter.for_layer(
        cfg, prefix="model.layers.0.mlp", num_experts=num_experts, default_top_k=k
    )
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)
        / 8
    )
    w2 = (
        torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16) / 8
    )

    ref_w, ref_ids, _ = fused_topk(x, logits, k, renormalize=True)
    w, ids = router(x, logits, topk=k, renormalize=True)
    # active set shrinks to the primary (top-1) experts only when rho = 0
    before = count_active_experts(ref_ids, num_experts).item()
    after = count_active_experts(ids, num_experts).item()
    primary = count_active_experts(ref_ids[:, :1], num_experts).item()
    assert after == primary <= before
    # weights are preserved per (token, expert) after merging duplicates
    unmerged = reroute_experts(ref_ids, mats[0].cuda(), 1, 0.0)
    for t in range(num_tokens):
        for e in unmerged[t].unique().tolist():
            torch.testing.assert_close(
                w[t][ids[t] == e].sum(), ref_w[t][unmerged[t] == e].sum()
            )
    # fused_experts on the merged routing == fused_experts on Algorithm 2's raw
    # (duplicate-slot) routing, up to summation order
    set_invalid_topk_slot_handling(True)
    try:
        out_merged = fused_experts(x, w1, w2, w, ids, inplace=False)
    finally:
        set_invalid_topk_slot_handling(False)
    out_raw = fused_experts(x, w1, w2, ref_w, unmerged, inplace=False)
    torch.testing.assert_close(
        out_merged.float(), out_raw.float(), atol=3e-2, rtol=3e-2
    )
    assert not torch.allclose(
        out_raw.float(), fused_experts(x, w1, w2, ref_w, ref_ids, inplace=False).float()
    )


def test_threshold_keeps_critical_experts(tmp_path):
    from baselines.sere.rerouting import count_active_experts
    from baselines.sere.similarity import save_similarity
    from baselines.sere.vllm_integration import SEREConfig, SERERouter, get_sere_stats
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, k = 32, 8, 16, 2
    sim = torch.full((num_experts, num_experts), 0.2)
    sim.fill_diagonal_(1.0)
    save_similarity(tmp_path, {3: sim}, {})
    cfg = SEREConfig(
        log_interval=1,
        similarity_path=str(tmp_path),
        select_top_k=1,
        threshold=0.5,
        merge_duplicates=False,
    )
    router = SERERouter.for_layer(
        cfg,
        prefix="model.layers.3.block_sparse_moe",
        num_experts=num_experts,
        default_top_k=k,
    )
    get_sere_stats().reset()
    x = torch.randn(num_tokens, hidden, device="cuda")
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    w, ids = router(x, logits, topk=k, renormalize=True)
    ref_w, ref_ids, _ = fused_topk(x, logits, k, renormalize=True)
    # every pairwise similarity (0.2) is below rho: nothing may move
    assert torch.equal(ids, ref_ids) and torch.equal(w, ref_w)
    snap = get_sere_stats().snapshot()
    assert snap["rerouted_slot_fraction"] == 0.0
    assert (
        snap["avg_active_experts_after"]
        == count_active_experts(ref_ids, num_experts).item()
    )


def _capture_router(router, x, logits, topk, renormalize):
    """Run the router once under torch.cuda.graph capture (after a warm-up on
    a side stream, as vLLM does); any host<->device sync or copy raises."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            router(x, logits, topk, renormalize)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = router(x, logits, topk, renormalize)
    graph.replay()
    torch.cuda.synchronize()
    return out


def test_routers_are_cuda_graph_capturable(tmp_path):
    from baselines.ada_k.checkpoint import save_allocators
    from baselines.ada_k.vllm_integration import AdaKConfig, AdaKRouter
    from baselines.sere.vllm_integration import SEREConfig, SERERouter

    torch.manual_seed(0)
    num_tokens, num_experts, hidden, k = 32, 8, 16, 2
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.bfloat16)

    sere_dir = tmp_path / "sere"
    _save_sim(sere_dir, num_experts, [0])
    sere = SERERouter.for_layer(
        SEREConfig(similarity_path=str(sere_dir), select_top_k=1, threshold=0.3),
        prefix="model.layers.0.mlp",
        num_experts=num_experts,
        default_top_k=k,
    )
    w, ids = _capture_router(sere, x, logits, k, True)
    assert ids.shape == (num_tokens, k) and torch.isfinite(w).all()

    ada_dir = tmp_path / "ada"
    save_allocators(
        ada_dir, {0: torch.randn(num_experts, hidden)}, {"default_top_k": k}
    )
    ada = AdaKRouter.for_layer(
        AdaKConfig(allocator_path=str(ada_dir), decision="argmax", max_k=4),
        prefix="model.layers.0.mlp",
        num_experts=num_experts,
        hidden_size=hidden,
        default_top_k=k,
        renormalize=True,
    )
    w, ids = _capture_router(ada, x, logits, 4, True)
    assert ids.shape == (num_tokens, 4) and torch.isfinite(w).all()
