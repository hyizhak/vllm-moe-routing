# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune Triton configs for the BATCHED fused-MoE kernel.

``benchmark_moe.py`` tunes ``fused_experts`` -- the contiguous kernel used
when tokens from all experts are packed into one ragged matrix. The DeepEP
low-latency decode path does not use it: ``BatchedTritonExperts`` runs
``batched_triton_kernel`` over a padded ``[E, max_num_tokens, K]`` layout with
a fixed per-expert capacity. On this box that kernel is ~73% of decode GPU
time, and its optimum differs from the contiguous kernel's at the same
(E, N) -- so it needs its own tuning run.

Two things differ from benchmark_moe.py:

* **Sweep axis.** ``BatchedTritonExperts`` looks its config up with
  ``M = max_num_tokens`` (the per-expert capacity), not the global token
  count. This script sweeps that axis, so the keys in the emitted file mean
  what the runtime lookup asks for.
* **Objective.** One config dict is used for BOTH GEMMs of the layer (MM1
  ``[E,M,K] x [E,2I,K]`` and MM2 ``[E,M,I] x [E,K,I]``), so each candidate is
  scored on the sum of the two, exactly as the layer pays it.

Output filenames carry a ``batched=true`` selector so they never collide with
the contiguous configs; ``get_moe_configs(..., batched=True)`` prefers them
and falls back to the contiguous file when absent.

Usage mirrors benchmark_moe.py (``-tp`` is the EP degree under
``--enable-expert-parallel``):

    python benchmark_batched_moe.py --model deepseek-ai/deepseek-moe-16b-chat \
        --trust-remote-code -tp 2 --enable-expert-parallel --tune \
        --save-dir vllm/model_executor/layers/fused_moe/configs
"""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from itertools import product
from typing import Any

import ray
import torch
import triton
import triton.language as tl
from ray.experimental.tqdm_ray import tqdm
from transformers import AutoConfig

from vllm.model_executor.layers.fused_moe.fused_batched_moe import (
    invoke_moe_batched_triton_kernel,
)
from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

FP8_DTYPE = current_platform.fp8_dtype()

# Per-expert capacities the runtime may ask for. Lookup is nearest-key, so a
# spread matters more than density.
DEFAULT_CAPACITIES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512]


def get_search_space() -> list[dict[str, int]]:
    """Same space benchmark_moe.py searches, minus SPLIT_K (unused here)."""
    param_ranges = {
        "BLOCK_SIZE_M": [16, 32, 64, 128, 256],
        "BLOCK_SIZE_N": [32, 64, 128, 256],
        "BLOCK_SIZE_K": [64, 128, 256],
        "GROUP_SIZE_M": [1, 16, 32, 64],
        "num_warps": [4, 8],
        "num_stages": [2, 3, 4, 5],
    }
    keys, values = zip(*param_ranges.items())
    return [dict(zip(keys, v)) for v in product(*values)]


@ray.remote(num_gpus=1)
class BatchedBenchmarkWorker:
    def __init__(self, seed: int) -> None:
        torch.set_default_device("cuda")
        current_platform.seed_everything(seed)
        self.seed = seed
        # Keep torch from picking a config for us.
        os.environ["VLLM_NO_DEPRECATION_WARNING"] = "1"

    def _make_tensors(
        self,
        E: int,
        capacity: int,
        K: int,
        I: int,
        dtype: torch.dtype,
        use_fp8_w8a8: bool,
    ):
        init_dtype = torch.bfloat16 if use_fp8_w8a8 else dtype
        a = torch.randn((E, capacity, K), dtype=init_dtype) / 10
        w1 = torch.randn((E, 2 * I, K), dtype=init_dtype) / 10
        w2 = torch.randn((E, K, I), dtype=init_dtype) / 10
        c1 = torch.zeros((E, capacity, 2 * I), dtype=dtype)
        a2 = torch.randn((E, capacity, I), dtype=init_dtype) / 10
        c2 = torch.zeros((E, capacity, K), dtype=dtype)

        a_scale = w1_scale = a2_scale = w2_scale = None
        if use_fp8_w8a8:
            # Per-tensor scales (what compressed-tensors FP8 checkpoints use).
            a_scale = torch.ones(1, dtype=torch.float32)
            a2_scale = torch.ones(1, dtype=torch.float32)
            w1_scale = torch.ones(E, dtype=torch.float32)
            w2_scale = torch.ones(E, dtype=torch.float32)
            a = a.to(FP8_DTYPE)
            a2 = a2.to(FP8_DTYPE)
            w1 = w1.to(FP8_DTYPE)
            w2 = w2.to(FP8_DTYPE)

        # Fully loaded experts: capacity is what the layer provisions for.
        expert_num_tokens = torch.full((E,), capacity, dtype=torch.int32)
        return (a, w1, c1, a2, w2, c2, expert_num_tokens,
                a_scale, w1_scale, a2_scale, w2_scale)

    def benchmark(
        self,
        E: int,
        capacity: int,
        K: int,
        I: int,
        dtype: torch.dtype,
        use_fp8_w8a8: bool,
        config: dict[str, int],
        num_iters: int = 10,
    ) -> float:
        current_platform.seed_everything(self.seed)
        (a, w1, c1, a2, w2, c2, ent,
         a_scale, w1_scale, a2_scale, w2_scale) = self._make_tensors(
            E, capacity, K, I, dtype, use_fp8_w8a8
        )
        compute_type = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16

        def run() -> None:
            # MM1 and MM2 share one config, so score them together.
            invoke_moe_batched_triton_kernel(
                A=a, B=w1, C=c1, expert_num_tokens=ent,
                compute_type=compute_type,
                A_scale=a_scale, B_scale=w1_scale, B_zp=None,
                use_fp8_w8a8=use_fp8_w8a8, use_int8_w8a16=False,
                use_int4_w4a16=False, config=config,
                per_act_token_quant=False, block_shape=None,
            )
            invoke_moe_batched_triton_kernel(
                A=a2, B=w2, C=c2, expert_num_tokens=ent,
                compute_type=compute_type,
                A_scale=a2_scale, B_scale=w2_scale, B_zp=None,
                use_fp8_w8a8=use_fp8_w8a8, use_int8_w8a16=False,
                use_int4_w4a16=False, config=config,
                per_act_token_quant=False, block_shape=None,
            )

        run()  # warmup / autotune-free compile
        torch.cuda.synchronize()

        latencies: list[float] = []
        for _ in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            run()
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)
        return sum(latencies) / num_iters * 1000.0  # ms

    def tune(
        self,
        E: int,
        capacity: int,
        K: int,
        I: int,
        dtype: torch.dtype,
        use_fp8_w8a8: bool,
        search_space: list[dict[str, int]],
    ) -> tuple[int, dict[str, int] | None, float]:
        best, best_cfg = float("inf"), None
        for config in tqdm(search_space):
            try:
                cost = self.benchmark(
                    E, capacity, K, I, dtype, use_fp8_w8a8, config, num_iters=5
                )
            except Exception:
                # Illegal tilings for this shape (shared-memory overflow etc.)
                continue
            if cost < best:
                best, best_cfg = cost, config
        assert best_cfg is not None, (
            f"no valid config for E={E}, capacity={capacity}, K={K}, I={I}"
        )
        return capacity, best_cfg, best


def sort_config(config: dict[str, int]) -> dict[str, int]:
    return {
        "BLOCK_SIZE_M": config["BLOCK_SIZE_M"],
        "BLOCK_SIZE_N": config["BLOCK_SIZE_N"],
        "BLOCK_SIZE_K": config["BLOCK_SIZE_K"],
        "GROUP_SIZE_M": config["GROUP_SIZE_M"],
        "num_warps": config["num_warps"],
        "num_stages": config["num_stages"],
    }


def save_configs(
    configs: dict[int, dict[str, int]],
    E: int,
    N: int,
    dtype_str: str | None,
    save_dir: str,
) -> None:
    filename = get_config_file_name(E, N, dtype_str, None, batched=True)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    print(f"Writing best batched config to {path}...")
    with open(path, "w") as f:
        json.dump({"triton_version": triton.__version__, **configs}, f, indent=4)
        f.write("\n")


def model_shape(model: str, trust_remote_code: bool):
    cfg = AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
    arch = cfg.architectures[0]
    if arch in (
        "DeepseekForCausalLM", "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM",
    ):
        E, I = cfg.n_routed_experts, cfg.moe_intermediate_size
    elif arch in ("Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM"):
        E, I = cfg.num_experts, cfg.moe_intermediate_size
    else:  # Mixtral and friends
        cfg = cfg.get_text_config()
        E, I = cfg.num_local_experts, cfg.intermediate_size
    return E, I, cfg.hidden_size, cfg.dtype


def main(args) -> None:
    E, I, K, dtype = model_shape(args.model, args.trust_remote_code)
    if args.enable_expert_parallel:
        assert E % args.tp_size == 0, f"E={E} not divisible by {args.tp_size}"
        E = E // args.tp_size
    else:
        assert I % args.tp_size == 0
        I = I // args.tp_size

    use_fp8_w8a8 = args.dtype == "fp8_w8a8"
    dtype_str = "fp8_w8a8" if use_fp8_w8a8 else None
    capacities = args.capacity or DEFAULT_CAPACITIES
    print(
        f"batched MoE tuning: E={E} (per rank), I(N)={I}, K={K}, "
        f"dtype={'fp8_w8a8' if use_fp8_w8a8 else dtype}, "
        f"capacities={capacities}"
    )

    ray.init()
    num_gpus = int(ray.available_resources()["GPU"])
    workers = [BatchedBenchmarkWorker.remote(args.seed) for _ in range(num_gpus)]
    print(f"using {num_gpus} GPU worker(s)")

    def distribute(method: str, items: list[tuple]) -> list[Any]:
        outputs, worker_idx = [], 0
        for item in items:
            outputs.append(getattr(workers[worker_idx], method).remote(*item))
            worker_idx = (worker_idx + 1) % num_gpus
        return ray.get(outputs)

    if args.tune:
        space = get_search_space()
        print(f"search space: {len(space)} configs x {len(capacities)} capacities")
        results = distribute(
            "tune",
            [(E, c, K, I, dtype, use_fp8_w8a8, space) for c in capacities],
        )
        best = {cap: sort_config(cfg) for cap, cfg, _ in results}
        save_configs(best, E, I, dtype_str, args.save_dir)
        for cap, cfg, cost in results:
            print(f"  capacity {cap:5d}: {cost * 1000:9.1f} us  {cfg}")
    else:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            try_get_optimal_moe_config,
        )

        for cap in capacities:
            cfg = try_get_optimal_moe_config(
                (E, 2 * I, K), (E, K, I), 0, dtype_str, cap, batched=True
            )
            with nullcontext():
                cost = ray.get(
                    workers[0].benchmark.remote(
                        E, cap, K, I, dtype, use_fp8_w8a8, cfg
                    )
                )
            print(f"capacity {cap:5d}: {cost * 1000:9.1f} us  config={cfg}")


if __name__ == "__main__":
    parser = FlexibleArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tp-size", "-tp", type=int, default=2)
    parser.add_argument("--enable-expert-parallel", "-enable-ep", action="store_true")
    parser.add_argument(
        "--dtype", type=str, choices=["auto", "fp8_w8a8"], default="auto"
    )
    parser.add_argument("--save-dir", type=str, default="./")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capacity", type=int, nargs="+", required=False)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    main(parser.parse_args())
