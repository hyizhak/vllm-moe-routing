"""The compile and triton backends must reproduce the eager routers exactly
(ids) / to fp32 rounding (weights), capture under CUDA graphs, and launch far
fewer kernels."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


_PROFILER_WARM = False


def _count_kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    global _PROFILER_WARM
    if not _PROFILER_WARM:  # the first CUPTI session in a process drops events
        with profile(activities=[ProfilerActivity.CUDA]):
            torch.ones(1, device="cuda") + 1
            torch.cuda.synchronize()
        _PROFILER_WARM = True
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for ev in prof.events() if ev.device_type.name == "CUDA")


def _routers(tmp_path, backend, log_interval=0):
    from baselines.ada_k.checkpoint import save_allocators
    from baselines.ada_k.vllm_integration import AdaKConfig, AdaKRouter
    from baselines.capacity_aware.vllm_integration import (
        CapacityAwareConfig,
        CapacityAwareRouter,
    )
    from baselines.sere.similarity import save_similarity
    from baselines.sere.vllm_integration import SEREConfig, SERERouter

    E, k, hidden = 16, 4, 32
    ada_dir, sere_dir = tmp_path / f"ada_{backend}", tmp_path / f"sere_{backend}"
    g = torch.Generator().manual_seed(0)
    save_allocators(
        ada_dir, {3: torch.randn(E, hidden, generator=g)}, {"default_top_k": k}
    )
    sim = torch.rand(E, E, generator=g)
    sim = 0.5 * (sim + sim.T)
    sim.fill_diagonal_(1.0)
    save_similarity(sere_dir, {3: sim}, {})
    ada = AdaKRouter.for_layer(
        AdaKConfig(
            log_interval=log_interval,
            allocator_path=str(ada_dir),
            decision="argmax",
            max_k=8,
            backend=backend,
        ),
        prefix="model.layers.3.mlp",
        num_experts=E,
        hidden_size=hidden,
        default_top_k=k,
        renormalize=True,
    )
    sere = SERERouter.for_layer(
        SEREConfig(
            log_interval=log_interval,
            similarity_path=str(sere_dir),
            select_top_k=1,
            threshold=0.3,
            backend=backend,
        ),
        prefix="model.layers.3.mlp",
        num_experts=E,
        default_top_k=k,
    )
    caps = {}
    for mode in ("token_drop", "expanded_drop"):
        caps[mode] = CapacityAwareRouter(
            CapacityAwareConfig(
                capacity_factor=1.0,
                mode=mode,
                backend=backend,
                log_interval=log_interval,
            ),
            layer_idx=3,
            num_experts=E,
            default_top_k=k,
            renormalize=True,
            ep_size=2,
            ep_rank=0,
            dp_size=1,
            dp_rank=0,
        )
    return {
        "ada_k": (ada, ada.max_k),
        "sere": (sere, k),
        "capacity_td": (caps["token_drop"], k),
        "capacity_ed": (caps["expanded_drop"], caps["expanded_drop"].slots),
    }


@pytest.mark.parametrize("backend", ["compile", "triton"])
def test_backends_match_eager_and_capture(tmp_path, backend):
    from tests.baselines.test_sere_gpu import _capture_router

    torch.manual_seed(0)
    x = torch.randn(40, 32, device="cuda", dtype=torch.bfloat16)
    logits = (torch.randn(40, 16, device="cuda") * 2).to(torch.bfloat16)
    eager = _routers(tmp_path, "eager")
    fast = _routers(tmp_path, backend)
    for name, (router, slots) in fast.items():
        ref_w, ref_ids = eager[name][0](x, logits, slots, True)
        w, ids = router(x, logits, slots, True)
        assert torch.equal(ids, ref_ids), name
        assert torch.equal(w, ref_w), f"{name}: weights not bit-identical to eager"
        gw, gids = _capture_router(router, x, logits, slots, True)
        assert torch.equal(gids, ref_ids), f"{name} under CUDA graph"
        n_eager = _count_kernels(
            lambda r=eager[name][0], s=slots: r(x, logits, s, True)
        )
        n_fast = _count_kernels(lambda r=router, s=slots: r(x, logits, s, True))
        assert n_fast < n_eager, (
            f"{name}: {backend} launches {n_fast} >= eager {n_eager}"
        )
        if backend == "triton":
            # capacity keeps one torch.topk per DP segment; the others are pure Triton
            budget = 16 if name.startswith("capacity") else 10
            assert n_fast <= budget, f"{name}: triton path launches {n_fast} kernels"


@pytest.mark.parametrize("backend", ["eager", "compile", "triton"])
def test_logging_is_capture_safe(tmp_path, backend):
    """``log_interval`` snapshots sync to the host; a snapshot falling inside a
    CUDA-graph capture used to abort the capture (vLLM full-graph mode)."""
    from tests.baselines.test_sere_gpu import _capture_router

    torch.manual_seed(0)
    x = torch.randn(24, 32, device="cuda", dtype=torch.bfloat16)
    logits = (torch.randn(24, 16, device="cuda") * 2).to(torch.bfloat16)
    for name, (router, slots) in _routers(tmp_path, backend, log_interval=1).items():
        ref_w, ref_ids = router(x, logits, slots, True)  # logs on this call
        gw, gids = _capture_router(router, x, logits, slots, True)
        assert torch.equal(gids, ref_ids), f"{name}: capture with logging enabled"
