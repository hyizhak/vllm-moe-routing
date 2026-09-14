"""Micro-benchmark of the baseline routers' per-layer overhead.

    python -m baselines.common.bench_routing [--backends eager,compile,triton]
        [--tokens 64,4096] [--models mixtral,qwen3] [--json out.json]

For every (model shape, token count, router, backend) the script reports

* ``eager us``  -- wall time of one router call issued from Python (launch-bound;
  this is what a step pays when it is *not* replayed from a CUDA graph, e.g.
  prefills above the capture size),
* ``graph us``  -- replay time of the same call captured in a CUDA graph (the
  serving decode regime), and
* ``#kern``     -- CUDA kernels launched per call,

next to vLLM's ``fused_topk`` (vanilla routing) and, for scale, the time of the
Triton ``fused_experts`` MoE compute at vanilla routing (``experts us``).

Trained artefacts are used when present (``baselines/ada_k/runs/mixtral_8x7b/ppo``,
``baselines/sere/runs/<model>/fineweb_frobenius``); otherwise random allocators
or similarity matrices are synthesised in a temporary directory and the router
name is tagged ``(synthetic)`` -- routing cost does not depend on the values.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable

import torch

from baselines.ada_k.checkpoint import save_allocators
from baselines.ada_k.vllm_integration import AdaKConfig, AdaKRouter
from baselines.capacity_aware.vllm_integration import (
    CapacityAwareConfig,
    CapacityAwareRouter,
)
from baselines.common.compile import BACKENDS
from baselines.sere.similarity import save_similarity
from baselines.sere.vllm_integration import SEREConfig, SERERouter

MODELS: dict[str, dict] = {
    "mixtral": dict(
        E=8,
        k=2,
        h=4096,
        I=14336,
        sim="baselines/sere/runs/mixtral_8x7b/fineweb_frobenius",
        ada="baselines/ada_k/runs/mixtral_8x7b/ppo",
        ada_max_k=8,
        sere=(1, 0.3),
    ),
    "qwen3": dict(
        E=128,
        k=8,
        h=2048,
        I=768,
        sim="baselines/sere/runs/qwen3_30b_a3b/fineweb_frobenius",
        ada=None,
        ada_max_k=32,
        sere=(2, 0.5),
    ),
}
LAYER = 5
PREFIX = f"model.layers.{LAYER}.mlp"


def time_eager(fn: Callable[[], object], iters: int) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0


def time_graph(fn: Callable[[], object], iters: int) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0


_PROFILER_WARM = False


def count_kernels(fn: Callable[[], object]) -> int:
    """CUDA kernels launched by one call (the first CUPTI session of a process
    drops events, hence the warm-up)."""
    global _PROFILER_WARM
    from torch.profiler import ProfilerActivity, profile

    if not _PROFILER_WARM:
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


def _artefacts(m: dict, tmp: str) -> tuple[str, str, str, str]:
    """Return (ada_dir, sim_dir, ada_tag, sim_tag), trained files when present."""
    e, h = m["E"], m["h"]
    ada_tag = sim_tag = ""
    ada_dir = m["ada"]
    if ada_dir is None or not os.path.isdir(ada_dir):
        ada_dir = os.path.join(tmp, "ada")
        save_allocators(ada_dir, {LAYER: torch.randn(e, h)}, {"default_top_k": m["k"]})
        ada_tag = " (synthetic)"
    sim_dir = m["sim"]
    if not os.path.isdir(sim_dir):
        sim_dir = os.path.join(tmp, "sim")
        s = torch.rand(e, e)
        s = (s + s.T) / 2
        s.fill_diagonal_(1.0)
        save_similarity(sim_dir, {LAYER: s}, {"metric": "synthetic"})
        sim_tag = " (synthetic)"
    return ada_dir, sim_dir, ada_tag, sim_tag


def build_routers(
    m: dict,
    backend: str,
    ada_dir: str,
    sim_dir: str,
    x,
    logits,
    ada_tag: str = "",
    sim_tag: str = "",
) -> dict[str, tuple[Callable[[], object], int]]:
    e, k, h = m["E"], m["k"], m["h"]
    routers: dict[str, tuple[Callable[[], object], int]] = {}
    ada = AdaKRouter.for_layer(
        AdaKConfig(
            allocator_path=ada_dir,
            decision="argmax",
            max_k=m["ada_max_k"],
            backend=backend,
        ),
        prefix=PREFIX,
        num_experts=e,
        hidden_size=h,
        default_top_k=k,
        renormalize=True,
    )
    routers[f"ada_k argmax{ada_tag}"] = (
        lambda: ada(x, logits, ada.max_k, True),
        ada.max_k,
    )
    s_k, rho = m["sere"]
    sere = SERERouter.for_layer(
        SEREConfig(
            similarity_path=sim_dir, select_top_k=s_k, threshold=rho, backend=backend
        ),
        prefix=PREFIX,
        num_experts=e,
        default_top_k=k,
    )
    routers[f"sere top{s_k} rho{rho}{sim_tag}"] = (lambda: sere(x, logits, k, True), k)
    for mode in ("token_drop", "expanded_drop"):
        cap = CapacityAwareRouter(
            CapacityAwareConfig(capacity_factor=1.5, mode=mode, backend=backend),
            layer_idx=LAYER,
            num_experts=e,
            default_top_k=k,
            renormalize=True,
            ep_size=2,
            ep_rank=0,
            dp_size=1,
            dp_rank=0,
        )
        routers[f"capacity {mode} g1.5"] = (
            lambda r=cap: r(x, logits, r.slots, True),
            cap.slots,
        )
    return routers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--tokens", default="64,4096")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json", default=None, help="also dump the rows as JSON")
    parser.add_argument(
        "--skip-experts", action="store_true", help="skip the fused_experts reference"
    )
    args = parser.parse_args()

    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        set_invalid_topk_slot_handling,
    )

    torch.manual_seed(0)
    dev = "cuda"
    backends = [b for b in args.backends.split(",") if b]
    tokens = [int(t) for t in args.tokens.split(",") if t]
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for model in args.models.split(","):
            m = MODELS[model]
            e, k, h, inter = m["E"], m["k"], m["h"], m["I"]
            ada_dir, sim_dir, ada_tag, sim_tag = _artefacts(m, tmp)
            w1 = w2 = None
            if not args.skip_experts:
                w1 = torch.randn(e, 2 * inter, h, device=dev, dtype=torch.bfloat16) / 40
                w2 = torch.randn(e, h, inter, device=dev, dtype=torch.bfloat16) / 40
            for t in tokens:
                x = torch.randn(t, h, device=dev, dtype=torch.bfloat16)
                logits = torch.randn(t, e, device=dev, dtype=torch.bfloat16)
                experts_us = float("nan")
                set_invalid_topk_slot_handling(True)
                if w1 is not None:
                    vw, vi, _ = fused_topk(x, logits, k, True)
                    experts_us = time_eager(
                        lambda x=x, w1=w1, w2=w2, vw=vw, vi=vi: fused_experts(
                            x, w1, w2, vw, vi, inplace=False
                        ),
                        iters=20,
                    )
                routers = {
                    "vanilla fused_topk": (
                        lambda x=x, g=logits, k=k: fused_topk(x, g, k, True),
                        k,
                    )
                }
                for backend in backends:
                    for name, entry in build_routers(
                        m, backend, ada_dir, sim_dir, x, logits, ada_tag, sim_tag
                    ).items():
                        routers[f"{name} [{backend}]"] = entry
                for name, (fn, slots) in routers.items():
                    rows.append(
                        dict(
                            model=model,
                            shape=f"E={e},k={k},h={h}",
                            T=t,
                            router=name,
                            slots=slots,
                            eager_us=time_eager(fn, args.iters),
                            graph_us=time_graph(fn, args.iters),
                            kernels=count_kernels(fn),
                            experts_us=experts_us,
                        )
                    )
                set_invalid_topk_slot_handling(False)
    header = (
        f"{'model':8} {'shape':20} {'T':>5} {'router':44} {'slots':>5} "
        f"{'eager us':>9} {'graph us':>9} {'#kern':>5} {'experts us':>10}"
    )
    print(header)
    for r in rows:
        print(
            f"{r['model']:8} {r['shape']:20} {r['T']:>5} {r['router']:44} "
            f"{r['slots']:>5} {r['eager_us']:>9.0f} {r['graph_us']:>9.0f} "
            f"{r['kernels']:>5} "
            f"{r['experts_us']:>10.0f}"
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
