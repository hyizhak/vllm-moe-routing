#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""H200 comm-only LASER microbenchmark harness.

Reproduces the methodology used by the "H200 Round" entries in
`experiments/kernel_optimization/notes/perf_log.md`:

- DeepSeek-style comm-only target: 4096 tokens, 64 experts, top_k=6,
  max_candidates=12, m_choices=7, epsilon_high=1.0, t_fix=0.3, bf16 gating,
  static locality costs, locality_penalty_scale = 5.0 * 1e6 / 384, and
  generated device-counter subsample noise (int64[1] counter tensor).
- Timing: generated-counter direct op (eager loop) and CUDA graph replay,
  five 500-iteration samples each, CUDA-event timed.
- Correctness: generated-counter validity (ids in range, finite weights),
  graph replay stochasticity (ids change across replays, counter advances),
  and optional dense-noise old-vs-new comparison against a reference kernel
  source via --ref-src.

The kernel is JIT-built from `csrc/moe/laser_routing_kernels.cu` (or
--kernel-src) with the same flags run.py uses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
VENV_BIN = REPO_ROOT / ".venv" / "bin"
if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

DEFAULT_KERNEL = REPO_ROOT / "csrc" / "moe" / "laser_routing_kernels.cu"
MOE_OPS_HEADER = REPO_ROOT / "csrc" / "moe" / "moe_ops.h"
REGISTRATION_HEADER = REPO_ROOT / "csrc" / "core" / "registration.h"
CUDA_COMPAT_HEADER = REPO_ROOT / "csrc" / "cuda_compat.h"
CUB_HELPERS_HEADER = REPO_ROOT / "csrc" / "cub_helpers.h"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--kernel-src", default=str(DEFAULT_KERNEL))
    p.add_argument("--ref-src", default=None,
                   help="Optional reference kernel source for old-vs-new "
                        "dense-noise comparison.")
    p.add_argument("--num-tokens", type=int, default=4096)
    p.add_argument("--num-experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--max-candidates", type=int, default=12)
    p.add_argument("--m-choices", type=int, default=7)
    p.add_argument("--epsilon-high", type=float, default=1.0)
    p.add_argument("--t-fix", type=float, default=0.3)
    p.add_argument("--locality-penalty-scale", type=float,
                   default=5.0 * 1e6 / 384.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters-per-sample", type=int, default=500)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--skip-checks", action="store_true")
    p.add_argument("--ab", action="store_true",
                   help="Interleaved same-process graph-replay A/B against "
                        "--ref-src (pattern ref,new,ref,new).")
    p.add_argument("--out", default=None)
    p.add_argument("--verbose-build", action="store_true")
    return p.parse_args()


def make_binding_source() -> str:
    return f"""
#include "{REGISTRATION_HEADER.as_posix()}"
#include "{MOE_OPS_HEADER.as_posix()}"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {{
  m.def(
      "laser_routing(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "counts, Tensor gating_output, Tensor loads, Tensor locality_costs, "
      "Tensor expert_locality_ranks, Tensor token_owner_ranks, Tensor "
      "select_noise, Tensor subsample_noise, int top_k, int max_candidates, "
      "int m_choices, float epsilon_high, float t_fix, float "
      "load_scale_factor, float locality_penalty_scale, bool is_random_mode, "
      "bool use_token_locality, int scoring_func) -> ()");
  m.impl("laser_routing", torch::kCUDA, &laser_routing);
}}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
"""


def build_module(kernel_src: Path, verbose: bool):
    binding_source = make_binding_source()
    digest = hashlib.sha256()
    digest.update(kernel_src.read_bytes())
    for path in (MOE_OPS_HEADER, REGISTRATION_HEADER, CUDA_COMPAT_HEADER,
                 CUB_HELPERS_HEADER):
        digest.update(path.read_bytes())
    digest.update(binding_source.encode())
    digest.update(torch.__version__.encode())
    digest.update((torch.version.cuda or "cpu").encode())
    module_name = f"laser_routing_eval_{digest.hexdigest()[:12]}"

    cache_root = EXPERIMENT_ROOT / ".cache"
    generated_root = cache_root / "generated"
    build_root = cache_root / "torch_extensions" / module_name
    generated_root.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)
    binding_path = generated_root / f"{module_name}_bindings.cpp"
    if (not binding_path.exists()
            or binding_path.read_text() != binding_source):
        binding_path.write_text(binding_source)

    start = time.perf_counter()
    load(
        name=module_name,
        sources=[str(binding_path), str(kernel_src)],
        extra_include_paths=[str(REPO_ROOT / "csrc"),
                             str(REPO_ROOT / "csrc" / "moe")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math",
                           "--expt-relaxed-constexpr", "-lineinfo"],
        with_cuda=True,
        verbose=verbose,
        build_directory=str(build_root),
        is_python_module=True,
    )
    build_s = time.perf_counter() - start
    op = getattr(torch.ops, module_name).laser_routing
    return module_name, op, build_s


class Inputs:
    def __init__(self, args: argparse.Namespace):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        n, e = args.num_tokens, args.num_experts
        self.gating = torch.randn((n, e), device="cuda", dtype=torch.bfloat16)
        self.loads = torch.rand((e,), device="cuda", dtype=torch.float32)
        self.locality_costs = torch.zeros((e,), device="cuda",
                                          dtype=torch.float32)
        self.locality_costs[e // 2:] = 1.0
        self.expert_locality_ranks = (
            torch.arange(e, device="cuda", dtype=torch.int32) % 2).contiguous()
        self.token_owner_ranks = torch.randint(
            0, 2, (n,), device="cuda", dtype=torch.int32)
        self.empty_select = torch.empty((n, e), device="cuda",
                                        dtype=torch.bfloat16)
        self.counter = torch.zeros((1,), device="cuda", dtype=torch.int64)
        self.dense_sub = torch.rand((n, e), device="cuda",
                                    dtype=torch.float32).to(torch.bfloat16)
        self.weights = torch.empty((n, args.top_k), device="cuda",
                                   dtype=torch.float32)
        self.indices = torch.empty((n, args.top_k), device="cuda",
                                   dtype=torch.int32)
        self.counts = torch.empty((e,), device="cuda", dtype=torch.float32)


def call_op(op, inp: Inputs, args: argparse.Namespace, *,
            subsample: torch.Tensor,
            weights: torch.Tensor | None = None,
            indices: torch.Tensor | None = None,
            use_token_locality: bool = False) -> None:
    op(
        weights if weights is not None else inp.weights,
        indices if indices is not None else inp.indices,
        inp.counts,
        inp.gating,
        inp.loads,
        inp.locality_costs,
        inp.expert_locality_ranks,
        inp.token_owner_ranks,
        inp.empty_select,
        subsample,
        args.top_k,
        args.max_candidates,
        args.m_choices,
        args.epsilon_high,
        args.t_fix,
        0.0,  # load_scale_factor -> COMM_ONLY specialization
        args.locality_penalty_scale,
        False,  # is_random_mode
        use_token_locality,
        0,  # scoring_func softmax
    )


def check_generated(op, inp: Inputs, args: argparse.Namespace) -> dict:
    result: dict[str, object] = {}
    inp.counter.zero_()
    call_op(op, inp, args, subsample=inp.counter)
    torch.cuda.synchronize()
    ids = inp.indices.to(torch.int64)
    result["ids_in_range"] = bool(
        ((ids >= 0) & (ids < args.num_experts)).all().item())
    result["weights_finite"] = bool(
        torch.isfinite(inp.weights).all().item())
    result["ids_unique_per_row"] = bool(
        (torch.sort(ids, dim=1).values.diff(dim=1) > 0).all().item())
    result["counter_after_one_call"] = int(inp.counter.item())

    # Graph replay stochasticity.
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            call_op(op, inp, args, subsample=inp.counter)
    torch.cuda.synchronize()
    counter_before = int(inp.counter.item())
    with torch.cuda.graph(g):
        call_op(op, inp, args, subsample=inp.counter)
    snapshots = []
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        snapshots.append(inp.indices.clone())
    result["replay_ids_change_0_1"] = not torch.equal(snapshots[0],
                                                      snapshots[1])
    result["replay_ids_change_1_2"] = not torch.equal(snapshots[1],
                                                      snapshots[2])
    result["counter_delta_after_replays"] = (int(inp.counter.item())
                                             - counter_before)
    return result


def dense_outputs(op, inp: Inputs, args: argparse.Namespace,
                  use_token_locality: bool):
    w = torch.empty_like(inp.weights)
    i = torch.empty_like(inp.indices)
    call_op(op, inp, args, subsample=inp.dense_sub, weights=w, indices=i,
            use_token_locality=use_token_locality)
    torch.cuda.synchronize()
    return w, i


def bench_direct(op, inp: Inputs, args: argparse.Namespace) -> list[float]:
    for _ in range(args.warmup):
        call_op(op, inp, args, subsample=inp.counter)
    torch.cuda.synchronize()
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(args.samples):
        start.record()
        for _ in range(args.iters_per_sample):
            call_op(op, inp, args, subsample=inp.counter)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iters_per_sample)
    return samples


def bench_graph(op, inp: Inputs, args: argparse.Namespace) -> list[float]:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            call_op(op, inp, args, subsample=inp.counter)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    capture_iters = 100
    with torch.cuda.graph(g):
        for _ in range(capture_iters):
            call_op(op, inp, args, subsample=inp.counter)
    replays_per_sample = max(1, args.iters_per_sample // capture_iters)
    for _ in range(max(1, args.warmup // capture_iters)):
        g.replay()
    torch.cuda.synchronize()
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(args.samples):
        start.record()
        for _ in range(replays_per_sample):
            g.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)
                       / (replays_per_sample * capture_iters))
    return samples


def stats(samples: list[float]) -> dict:
    s = sorted(samples)
    return {
        "samples_ms": samples,
        "avg_ms": sum(s) / len(s),
        "min_ms": s[0],
        "max_ms": s[-1],
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")

    module_name, op, build_s = build_module(Path(args.kernel_src),
                                            args.verbose_build)
    inp = Inputs(args)

    output: dict[str, object] = {
        "config": {k: getattr(args, k.replace("-", "_"))
                   for k in ("num_tokens", "num_experts", "top_k",
                             "max_candidates", "m_choices", "epsilon_high",
                             "t_fix", "locality_penalty_scale", "seed",
                             "warmup", "iters_per_sample", "samples")},
        "device": torch.cuda.get_device_name(0),
        "module_name": module_name,
        "build_s": build_s,
    }

    if not args.skip_checks:
        output["generated_checks"] = check_generated(op, inp, args)
        if args.ref_src:
            ref_name, ref_op, _ = build_module(Path(args.ref_src),
                                               args.verbose_build)
            output["ref_module_name"] = ref_name
            cmp: dict[str, object] = {}
            for label, tok_loc in (("static_locality", False),
                                   ("token_locality", True)):
                w_new, i_new = dense_outputs(op, inp, args, tok_loc)
                w_ref, i_ref = dense_outputs(ref_op, inp, args, tok_loc)
                cmp[label] = {
                    "ids_equal": bool(torch.equal(i_new, i_ref)),
                    "max_weight_abs_diff": float(
                        (w_new - w_ref).abs().max().item()),
                    "new_weights_finite": bool(
                        torch.isfinite(w_new).all().item()),
                }
            output["dense_old_vs_new"] = cmp

    if not args.check_only:
        output["direct_op"] = stats(bench_direct(op, inp, args))
        output["graph_replay"] = stats(bench_graph(op, inp, args))
        if args.ab and args.ref_src:
            ref_name, ref_op, _ = build_module(Path(args.ref_src),
                                               args.verbose_build)
            rounds = {"ref": [], "new": []}
            for _ in range(2):
                rounds["ref"].extend(bench_graph(ref_op, inp, args))
                rounds["new"].extend(bench_graph(op, inp, args))
            output["ab_graph_replay"] = {
                "ref": stats(rounds["ref"]),
                "new": stats(rounds["new"]),
                "new_over_ref": (stats(rounds["new"])["avg_ms"]
                                 / stats(rounds["ref"])["avg_ms"]),
            }

    text = json.dumps(output, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
