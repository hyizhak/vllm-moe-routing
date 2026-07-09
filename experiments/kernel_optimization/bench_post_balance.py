#!/usr/bin/env python
"""Correctness + microbenchmark harness for the LASER post-balancing kernels.

The three post-balance kernels (laserPostBalanceCountAndMark,
laserPostBalanceDerivePools, laserPostBalancePlace) live in
``csrc/moe/laser_routing_kernels.cu`` but are not exposed as standalone ops.
This harness JIT-builds a module that ``#include``s that .cu directly and
registers thin wrapper ops around each of the three kernels, so each can be
driven with fully controlled inputs for:

  * bit-exact / tolerance correctness vs a Python golden (the intended output
    semantics of the committed kernel), and
  * isolated per-kernel latency measurement to classify the bottleneck.

It also exposes the full ``laser_routing`` op (30-arg schema, matching the
installed binary) so the whole post-balance stage can be exercised end to end.

Because the kernel source is #included, an ``--ref-kernel`` alternate source can
be built into a *second* module in the same process for interleaved A/B timing
(the only trustworthy comparison at these latencies).

Usage:
  ./.venv/bin/python experiments/kernel_optimization/bench_post_balance.py --check
  ./.venv/bin/python experiments/kernel_optimization/bench_post_balance.py --bench
  ./.venv/bin/python experiments/kernel_optimization/bench_post_balance.py \
      --ab /path/to/baseline_laser_routing_kernels.cu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import ModuleType

import torch
from torch.utils.cpp_extension import load

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
VENV_BIN = REPO_ROOT / ".venv" / "bin"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

KERNEL_PATH = REPO_ROOT / "csrc" / "moe" / "laser_routing_kernels.cu"
REGISTRATION_HEADER = REPO_ROOT / "csrc" / "core" / "registration.h"

SCORING = {"softmax": 0, "sigmoid": 1}


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def make_binding_source(kernel_path: Path) -> str:
    # The wrapper TU #includes the full kernel .cu (which DEFINES laser_routing
    # and the three vllm::moe::laserPostBalance* kernels but registers no
    # TORCH_LIBRARY of its own) and adds standalone wrappers + registration.
    return f"""
#include "{REGISTRATION_HEADER.as_posix()}"
#include "{kernel_path.as_posix()}"

namespace {{

// Dispatch helper over the index dtype used by topk_indices.
#define PB_DISPATCH_IND(TENSOR, NAME, ...)                                   \\
  do {{                                                                       \\
    if ((TENSOR).scalar_type() == at::ScalarType::Int) {{                     \\
      using NAME = int; __VA_ARGS__;                                          \\
    }} else if ((TENSOR).scalar_type() == at::ScalarType::UInt32) {{           \\
      using NAME = uint32_t; __VA_ARGS__;                                     \\
    }} else {{                                                                 \\
      TORCH_CHECK((TENSOR).scalar_type() == at::ScalarType::Long);            \\
      using NAME = int64_t; __VA_ARGS__;                                      \\
    }}                                                                        \\
  }} while (0)

void pb_count_and_mark(torch::Tensor& topk_ids, torch::Tensor& rank_of_expert,
                       torch::Tensor& rank_load, torch::Tensor& mover_mask,
                       int64_t num_ranks, double capacity_factor) {{
  const int num_rows = topk_ids.size(0);
  const int top_k = topk_ids.size(1);
  const int num_experts = rank_of_expert.size(0);
  const long n = static_cast<long>(num_rows) * top_k;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int TPB = 256;
  const int nblk = static_cast<int>((n + TPB - 1) / TPB);
  PB_DISPATCH_IND(topk_ids, IndT, {{
    vllm::moe::laserPostBalanceCountAndMark<IndT><<<nblk, TPB, 0, stream>>>(
        topk_ids.data_ptr<IndT>(), rank_of_expert.data_ptr<int>(),
        rank_load.data_ptr<int>(), mover_mask.data_ptr<int>(), num_rows, top_k,
        num_experts, static_cast<int>(num_ranks),
        static_cast<float>(capacity_factor), nullptr);
  }});
}}

template <typename InputType>
void pb_derive_pools_typed(const torch::Tensor& gating,
                           const torch::Tensor& subsample_noise,
                           torch::Tensor& pool_ids, torch::Tensor& pool_prob,
                           int64_t top_k, int64_t max_candidates,
                           int64_t m_choices, double t_fix,
                           bool t_fix_use_topk_ref, int64_t scoring_func) {{
  const int num_experts = gating.size(1);
  const int num_rows = gating.size(0);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int TPB = 256;
  // derivePools runs one warp per token; give it 32x the blocks. (A stale
  // one-thread-per-token launch would only process every 32nd row.)
  const int dblk = (num_rows + (TPB / 32) - 1) / (TPB / 32);
  // Drive with explicit full-width (per-expert) subsample noise so the golden
  // is bit-exact (no generated-hash / device-counter path).
  vllm::moe::laserPostBalanceDerivePools<InputType><<<dblk, TPB, 0, stream>>>(
      reinterpret_cast<const InputType*>(gating.data_ptr()),
      reinterpret_cast<const InputType*>(subsample_noise.data_ptr()),
      pool_ids.data_ptr<int>(), pool_prob.data_ptr<float>(), num_rows,
      num_experts, static_cast<int>(top_k), static_cast<int>(max_candidates),
      static_cast<int>(m_choices), static_cast<float>(t_fix),
      t_fix_use_topk_ref, /*is_compact=*/false, /*is_generated=*/false,
      /*is_device_counter=*/false, /*subsample_seed=*/0ull,
      static_cast<int>(scoring_func));
}}

void pb_derive_pools(torch::Tensor& gating, torch::Tensor& subsample_noise,
                     torch::Tensor& pool_ids, torch::Tensor& pool_prob,
                     int64_t top_k, int64_t max_candidates, int64_t m_choices,
                     double t_fix, bool t_fix_use_topk_ref,
                     int64_t scoring_func) {{
  if (gating.scalar_type() == at::ScalarType::Float) {{
    pb_derive_pools_typed<float>(gating, subsample_noise, pool_ids, pool_prob,
                                 top_k, max_candidates, m_choices, t_fix,
                                 t_fix_use_topk_ref, scoring_func);
  }} else if (gating.scalar_type() == at::ScalarType::Half) {{
    pb_derive_pools_typed<__half>(gating, subsample_noise, pool_ids, pool_prob,
                                  top_k, max_candidates, m_choices, t_fix,
                                  t_fix_use_topk_ref, scoring_func);
  }} else {{
    TORCH_CHECK(gating.scalar_type() == at::ScalarType::BFloat16);
    pb_derive_pools_typed<__nv_bfloat16>(gating, subsample_noise, pool_ids,
                                         pool_prob, top_k, max_candidates,
                                         m_choices, t_fix, t_fix_use_topk_ref,
                                         scoring_func);
  }}
}}

void pb_place(torch::Tensor& topk_ids, torch::Tensor& topk_weights,
              torch::Tensor& rank_load, torch::Tensor& mover_mask,
              torch::Tensor& rank_of_expert, torch::Tensor& pool_ids,
              torch::Tensor& pool_prob, int64_t pool_width) {{
  const int num_rows = topk_ids.size(0);
  const int top_k = topk_ids.size(1);
  const int num_experts = rank_of_expert.size(0);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int TPB = 256;
  const int rblk = (num_rows + TPB - 1) / TPB;
  PB_DISPATCH_IND(topk_ids, IndT, {{
    vllm::moe::laserPostBalancePlace<IndT><<<rblk, TPB, 0, stream>>>(
        topk_ids.data_ptr<IndT>(), topk_weights.data_ptr<float>(),
        rank_load.data_ptr<int>(), mover_mask.data_ptr<int>(),
        rank_of_expert.data_ptr<int>(), pool_ids.data_ptr<int>(),
        pool_prob.data_ptr<float>(), num_rows, top_k, num_experts,
        static_cast<int>(pool_width));
  }});
}}

}}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {{
  m.def(
      "laser_routing(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "counts, Tensor gating_output, Tensor loads, Tensor locality_costs, "
      "Tensor expert_locality_ranks, Tensor token_owner_ranks, Tensor "
      "select_noise, Tensor subsample_noise, int top_k, int max_candidates, "
      "int m_choices, float epsilon_high, float t_fix, float "
      "load_scale_factor, float locality_penalty_scale, bool is_random_mode, "
      "bool use_token_locality, int scoring_func, Tensor? rank_node_ids=None, "
      "float token_tier_local=0., float token_tier_intra=1., float "
      "token_tier_inter=1., bool t_fix_use_topk_ref=False, bool "
      "post_balance=False, float post_balance_capacity_factor=1.25, int "
      "post_balance_num_ranks=0, Tensor? post_balance_expert_ranks=None, "
      "Tensor? post_balance_capacity=None, int post_balance_max_candidates=0, "
      "int post_balance_m_choices=0) -> ()");
  m.impl("laser_routing", torch::kCUDA, &laser_routing);

  m.def("pb_count_and_mark(Tensor! topk_ids, Tensor rank_of_expert, Tensor! "
        "rank_load, Tensor! mover_mask, int num_ranks, float capacity_factor) "
        "-> ()");
  m.impl("pb_count_and_mark", torch::kCUDA, &pb_count_and_mark);

  m.def("pb_derive_pools(Tensor gating, Tensor subsample_noise, Tensor! "
        "pool_ids, Tensor! pool_prob, int top_k, int max_candidates, int "
        "m_choices, float t_fix, bool t_fix_use_topk_ref, int scoring_func) "
        "-> ()");
  m.impl("pb_derive_pools", torch::kCUDA, &pb_derive_pools);

  m.def("pb_place(Tensor! topk_ids, Tensor! topk_weights, Tensor rank_load, "
        "Tensor mover_mask, Tensor rank_of_expert, Tensor pool_ids, Tensor "
        "pool_prob, int pool_width) -> ()");
  m.impl("pb_place", torch::kCUDA, &pb_place);
}}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
"""


def module_name_for(kernel_path: Path, binding_source: str) -> str:
    digest = hashlib.sha256()
    digest.update(kernel_path.read_bytes())
    digest.update(binding_source.encode("utf-8"))
    digest.update(torch.__version__.encode("utf-8"))
    digest.update((torch.version.cuda or "cpu").encode("utf-8"))
    return f"laser_pb_eval_{digest.hexdigest()[:12]}"


def build_module(kernel_path: Path, verbose: bool = False) -> ModuleType:
    binding_source = make_binding_source(kernel_path)
    module_name = module_name_for(kernel_path, binding_source)
    cache_root = EXPERIMENT_ROOT / ".cache"
    generated_root = cache_root / "generated"
    build_root = cache_root / "torch_extensions" / module_name
    generated_root.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)
    binding_path = generated_root / f"{module_name}_bindings.cu"
    if not binding_path.exists() or binding_path.read_text() != binding_source:
        binding_path.write_text(binding_source)
    t0 = time.perf_counter()
    module = load(
        name=module_name,
        sources=[str(binding_path)],
        extra_include_paths=[
            str(REPO_ROOT / "csrc"),
            str(REPO_ROOT / "csrc" / "moe"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=verbose,
        build_directory=str(build_root),
        is_python_module=True,
    )
    dt = time.perf_counter() - t0
    print(f"[build] {module_name} ({dt:.1f}s) from {kernel_path.name}")
    # Ops are registered under torch.ops.<module_name>; return that namespace so
    # callers can invoke mod.pb_* / mod.laser_routing directly.
    return getattr(torch.ops, module_name)


# --------------------------------------------------------------------------- #
# Python goldens (faithful reimplementation of the committed kernel semantics)
# --------------------------------------------------------------------------- #
def golden_count_and_mark(topk_ids, rank_of_expert, num_ranks, capacity_factor):
    """Returns (rank_load [num_ranks] int, cap int). rank_load is deterministic;
    the *which*-slots-move choice is nondeterministic so only per-rank mover
    COUNT (= max(0, load-cap)) is a testable invariant."""
    num_rows, top_k = topk_ids.shape
    num_experts = rank_of_expert.shape[0]
    n = num_rows * top_k
    e = topk_ids.reshape(-1).long()
    valid = (e >= 0) & (e < num_experts)
    r = torch.where(valid, rank_of_expert[e.clamp(0, num_experts - 1)].long(),
                    torch.zeros_like(e))
    r = r.clamp(0, num_ranks - 1)
    rank_load = torch.bincount(r, minlength=num_ranks).to(torch.int64)
    # cap = clamp(ceil(factor * n / R)) with the kernel's floors/ceilings.
    mean_ceil = math.ceil(n / num_ranks)
    cap_d = math.ceil(capacity_factor * n / num_ranks)
    cap_d = max(cap_d, mean_ceil)
    cap_d = min(cap_d, n)
    cap_d = max(cap_d, 1)
    cap = int(cap_d)
    return rank_load, cap


def golden_derive_pools(gating, subsample_noise, top_k, max_candidates,
                        m_choices, t_fix, t_fix_use_topk_ref, scoring_func):
    """Golden for the C->M LASER pool reconstruction (post 'Enable LASER pool').

    Stage 1 (C): extract top max_candidates experts by value (desc, index-asc),
    apply the t_fix threshold past top_k -> surviving candidate list.
    Stage 2 (M): if <= m_choices survive, output them in candidate order; else
    pick m_choices by max explicit subsample-noise (strict >, lowest c on ties).
    pool_ids bit-exact; pool_prob within tolerance. subsample_noise is the
    full [R, num_experts] tensor (non-compact, non-generated) the harness feeds.
    """
    device = gating.device
    num_rows, num_experts = gating.shape
    g = gating.float()
    noise = subsample_noise.float()
    row_max = g.max(dim=1, keepdim=True).values
    if scoring_func == SCORING["softmax"]:
        row_sum = torch.exp(g - row_max).sum(dim=1, keepdim=True)

    # Stage 1: descending selection by value; stable sort keeps ascending index
    # among value ties, matching the kernel's (value desc, index asc) order.
    sort_vals, sort_idx = torch.sort(g, dim=1, descending=True, stable=True)
    cols = min(max_candidates, num_experts)
    cand_ids = torch.full((num_rows, max_candidates), -1, dtype=torch.int64,
                          device=device)
    cand_prob = torch.zeros((num_rows, max_candidates), dtype=torch.float32,
                            device=device)
    cand_ids[:, :cols] = sort_idx[:, :cols]
    if scoring_func == SCORING["sigmoid"]:
        pv = torch.sigmoid(sort_vals[:, :cols])
    else:
        pv = torch.exp(sort_vals[:, :cols] - row_max) / row_sum
    cand_prob[:, :cols] = pv.float()

    ref = (top_k - 1) if t_fix_use_topk_ref else 0
    found = cols
    ref_prob = cand_prob[:, ref] if ref < found else torch.zeros(num_rows,
                                                                 device=device)
    threshold = (t_fix * ref_prob)  # [R]
    for c in range(top_k, max_candidates):
        drop = (cand_ids[:, c] >= 0) & (cand_prob[:, c] < threshold)
        cand_ids[drop, c] = -1

    # Stage 2: C -> M, per row (sequential selection with a taken mask).
    ci = cand_ids.cpu().tolist()
    cp = cand_prob.cpu().tolist()
    nz = noise.cpu()
    pool_ids = torch.full((num_rows, m_choices), -1, dtype=torch.int64)
    pool_prob = torch.zeros((num_rows, m_choices), dtype=torch.float32)
    NEG = float("-inf")
    for m in range(num_rows):
        surviving = [c for c in range(max_candidates) if ci[m][c] >= 0]
        if len(surviving) <= m_choices:
            for out, c in enumerate(surviving):
                pool_ids[m, out] = ci[m][c]
                pool_prob[m, out] = cp[m][c]
        else:
            taken = set()
            for s in range(m_choices):
                best_noise, best_c = NEG, -1
                for c in range(max_candidates):
                    if ci[m][c] < 0 or c in taken:
                        continue
                    nv = float(nz[m, ci[m][c]].item())
                    if nv > best_noise:  # strict -> lowest c wins ties
                        best_noise, best_c = nv, c
                if best_c >= 0 and best_noise > NEG * 0.5:
                    taken.add(best_c)
                    pool_ids[m, s] = ci[m][best_c]
                    pool_prob[m, s] = cp[m][best_c]
    return pool_ids.to(device), pool_prob.to(device)


def golden_place(topk_ids, topk_weights, rank_load, mover_mask, rank_of_expert,
                 pool_ids, pool_prob, pool_width):
    """Deterministic. Mutates copies sequentially per row exactly as the kernel
    (dup check reads the in-progress row). Loops in Python for fidelity. The
    kernel picks the least-loaded eligible rank, breaking load ties by HIGHER
    pool prob (strict >), keeping the first (lowest-c) on prob ties."""
    num_rows, top_k = topk_ids.shape
    num_experts = rank_of_expert.shape[0]
    ids = topk_ids.clone().cpu().to(torch.int64)
    w = topk_weights.clone().cpu()
    roe = rank_of_expert.cpu().to(torch.int64)
    rl = rank_load.cpu().to(torch.int64)
    mm = mover_mask.cpu().to(torch.int64).reshape(num_rows, top_k)
    pid = pool_ids.cpu().to(torch.int64).reshape(num_rows, pool_width)
    ppr = pool_prob.cpu().reshape(num_rows, pool_width)
    for m in range(num_rows):
        for k in range(top_k):
            if mm[m, k].item() == 0:
                continue
            cur = int(ids[m, k].item())
            src = int(roe[cur].item()) if 0 <= cur < num_experts else -1
            best_c, best_load, best_e, best_prob = -1, 0, -1, 0.0
            for c in range(pool_width):
                e = int(pid[m, c].item())
                if e < 0:
                    continue
                rr = int(roe[e].item())
                if rr == src:
                    continue
                dup = any(int(ids[m, kk].item()) == e for kk in range(top_k))
                if dup:
                    continue
                load = int(rl[rr].item())
                prob = float(ppr[m, c].item())
                if (best_c < 0 or load < best_load
                        or (load == best_load and prob > best_prob)):
                    best_c, best_load, best_e, best_prob = c, load, e, prob
            if best_e >= 0:
                ids[m, k] = best_e
                w[m, k] = ppr[m, best_c]
    return ids, w


# --------------------------------------------------------------------------- #
# Input generation
# --------------------------------------------------------------------------- #
def make_inputs(shape, device="cuda", seed=0, skew_rank0=False):
    torch.manual_seed(seed)
    num_rows = shape["num_tokens"]
    num_experts = shape["num_experts"]
    top_k = shape["top_k"]
    num_ranks = shape["num_ranks"]
    dtype = shape["dtype"]
    experts_per_rank = max(1, num_experts // num_ranks)
    rank_of_expert = (torch.arange(num_experts, device=device, dtype=torch.int32)
                      // experts_per_rank).clamp(0, num_ranks - 1).to(torch.int32)
    gating = torch.randn(num_rows, num_experts, device=device, dtype=dtype)
    if skew_rank0:
        # Bias the lowest top_k experts (all on rank 0) so plain top-k piles
        # onto rank 0, forcing count_and_mark to shed a large mover set.
        bias = torch.zeros(num_experts, device=device, dtype=torch.float32)
        bias[:top_k] = 20.0
        gating = (gating.float() + bias).to(dtype)
    gating = gating.contiguous()
    # Explicit full-width per-expert subsample noise (matches the kernel's
    # non-generated, non-compact path). Distinct from gating so the C->M
    # selection is well defined.
    subsample_noise = torch.randn(num_rows, num_experts, device=device,
                                  dtype=dtype).contiguous()
    # Plain top-k assignment from the gating (int32 ids), to exercise place.
    probs = torch.softmax(gating.float(), dim=-1)
    tw, ti = torch.topk(probs, top_k, dim=-1)
    topk_ids = ti.to(torch.int32).contiguous()
    topk_weights = tw.float().contiguous()
    return {
        "gating": gating,
        "subsample_noise": subsample_noise,
        "rank_of_expert": rank_of_expert,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "num_rows": num_rows,
        "num_experts": num_experts,
        "top_k": top_k,
        "num_ranks": num_ranks,
    }


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #
def check_kernels(mod, shape, capacity_factor=1.25, t_fix=0.3,
                  t_fix_use_topk_ref=False, scoring="softmax", seed=0):
    inp = make_inputs(shape, seed=seed)
    device = "cuda"
    num_rows = inp["num_rows"]
    num_experts = inp["num_experts"]
    top_k = inp["top_k"]
    num_ranks = inp["num_ranks"]
    max_candidates = min(shape["max_candidates"], 16)
    m_choices = min(shape["m_choices"], max_candidates)
    sf = SCORING[scoring]
    results = {}

    # ---- derive_pools (C -> M) ----
    pool_ids = torch.empty(num_rows * m_choices, device=device,
                           dtype=torch.int32)
    pool_prob = torch.empty(num_rows * m_choices, device=device,
                            dtype=torch.float32)
    mod.pb_derive_pools(inp["gating"], inp["subsample_noise"], pool_ids,
                        pool_prob, top_k, max_candidates, m_choices,
                        float(t_fix), t_fix_use_topk_ref, sf)
    torch.cuda.synchronize()
    g_ids, g_prob = golden_derive_pools(inp["gating"], inp["subsample_noise"],
                                        top_k, max_candidates, m_choices,
                                        float(t_fix), t_fix_use_topk_ref, sf)
    k_ids = pool_ids.reshape(num_rows, m_choices).to(torch.int64)
    k_prob = pool_prob.reshape(num_rows, m_choices)
    ids_match = torch.equal(k_ids, g_ids)
    # Compare prob only where the id survived (dropped slots keep stale prob in
    # the kernel but golden zeros dropped ids' prob only on drop; align on ids).
    mask = (g_ids >= 0) & (k_ids >= 0)
    prob_diff = (k_prob[mask] - g_prob[mask]).abs().max().item() if mask.any() else 0.0
    results["derive_pools"] = {
        "pool_ids_match": bool(ids_match),
        "pool_prob_max_diff": prob_diff,
        "pool_prob_ok": prob_diff < 3e-3,
    }

    # ---- count_and_mark ----
    rank_load = torch.zeros(num_ranks, device=device, dtype=torch.int32)
    mover_mask = torch.empty(num_rows * top_k, device=device, dtype=torch.int32)
    mod.pb_count_and_mark(inp["topk_ids"], inp["rank_of_expert"], rank_load,
                          mover_mask, num_ranks, float(capacity_factor))
    torch.cuda.synchronize()
    g_load, cap = golden_count_and_mark(inp["topk_ids"].cpu(),
                                        inp["rank_of_expert"].cpu(), num_ranks,
                                        float(capacity_factor))
    load_match = torch.equal(rank_load.cpu().to(torch.int64), g_load)
    # per-rank mover count == max(0, load - cap)
    e = inp["topk_ids"].reshape(-1).long()
    r = inp["rank_of_expert"][e.clamp(0, num_experts - 1)].long().clamp(
        0, num_ranks - 1).cpu()
    mm = mover_mask.cpu().to(torch.int64)
    mover_per_rank = torch.bincount(r[mm == 1], minlength=num_ranks)
    expect_movers = (g_load - cap).clamp(min=0)
    movers_match = torch.equal(mover_per_rank, expect_movers)
    results["count_and_mark"] = {
        "rank_load_match": bool(load_match),
        "cap": cap,
        "mover_count_match": bool(movers_match),
        "total_movers": int((mm == 1).sum().item()),
    }

    # ---- count_and_mark under a skewed (heavily imbalanced) assignment, so the
    # mover-shedding count is genuinely exercised (>0 movers). ----
    inp_s = make_inputs(shape, seed=seed, skew_rank0=True)
    rank_load_s = torch.zeros(num_ranks, device=device, dtype=torch.int32)
    mover_mask_s = torch.empty(num_rows * top_k, device=device, dtype=torch.int32)
    mod.pb_count_and_mark(inp_s["topk_ids"], inp_s["rank_of_expert"],
                          rank_load_s, mover_mask_s, num_ranks,
                          float(capacity_factor))
    torch.cuda.synchronize()
    g_load_s, cap_s = golden_count_and_mark(inp_s["topk_ids"].cpu(),
                                            inp_s["rank_of_expert"].cpu(),
                                            num_ranks, float(capacity_factor))
    load_match_s = torch.equal(rank_load_s.cpu().to(torch.int64), g_load_s)
    e_s = inp_s["topk_ids"].reshape(-1).long()
    r_s = inp_s["rank_of_expert"][e_s.clamp(0, num_experts - 1)].long().clamp(
        0, num_ranks - 1).cpu()
    mm_s = mover_mask_s.cpu().to(torch.int64)
    mover_per_rank_s = torch.bincount(r_s[mm_s == 1], minlength=num_ranks)
    expect_movers_s = (g_load_s - cap_s).clamp(min=0)
    results["count_and_mark_skewed"] = {
        "rank_load_match": bool(load_match_s),
        "cap": cap_s,
        "mover_count_match": bool(torch.equal(mover_per_rank_s, expect_movers_s)),
        "total_movers": int((mm_s == 1).sum().item()),
    }

    # ---- place (deterministic: feed kernel-derived pools + a fixed mover_mask
    # that we construct ourselves, independent of the nondeterministic atomic) --
    torch.manual_seed(seed + 1)
    fixed_mover = (torch.rand(num_rows * top_k, device=device) < 0.5).to(
        torch.int32)
    # Use the just-computed (deterministic) rank_load and kernel pools.
    ids_in = inp["topk_ids"].clone()
    w_in = inp["topk_weights"].clone()
    mod.pb_place(ids_in, w_in, rank_load, fixed_mover, inp["rank_of_expert"],
                 pool_ids, pool_prob, m_choices)
    torch.cuda.synchronize()
    g_place_ids, g_place_w = golden_place(
        inp["topk_ids"], inp["topk_weights"], rank_load, fixed_mover,
        inp["rank_of_expert"], pool_ids, pool_prob, m_choices)
    place_ids_match = torch.equal(ids_in.cpu().to(torch.int64), g_place_ids)
    place_w_diff = (w_in.cpu() - g_place_w).abs().max().item()
    results["place"] = {
        "ids_match": bool(place_ids_match),
        "weights_max_diff": place_w_diff,
        "weights_ok": place_w_diff < 3e-3,
    }
    return results


def all_ok(results) -> bool:
    d = results["derive_pools"]
    c = results["count_and_mark"]
    cs = results["count_and_mark_skewed"]
    p = results["place"]
    return (d["pool_ids_match"] and d["pool_prob_ok"] and c["rank_load_match"]
            and c["mover_count_match"] and cs["rank_load_match"]
            and cs["mover_count_match"] and p["ids_match"] and p["weights_ok"])


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def time_kernel(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    lat = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        lat.append(start.elapsed_time(end))
    lat.sort()
    return {
        "avg_ms": sum(lat) / len(lat),
        "p50_ms": lat[len(lat) // 2],
        "p90_ms": lat[min(len(lat) - 1, int(len(lat) * 0.9))],
    }


def bench_kernels(mod, shape, capacity_factor=1.25, t_fix=0.3,
                  t_fix_use_topk_ref=False, scoring="softmax", warmup=50,
                  iters=300, seed=0):
    inp = make_inputs(shape, seed=seed)
    device = "cuda"
    num_rows = inp["num_rows"]
    top_k = inp["top_k"]
    num_ranks = inp["num_ranks"]
    max_candidates = min(shape["max_candidates"], 16)
    m_choices = min(shape["m_choices"], max_candidates)
    sf = SCORING[scoring]

    pool_ids = torch.empty(num_rows * m_choices, device=device,
                           dtype=torch.int32)
    pool_prob = torch.empty(num_rows * m_choices, device=device,
                            dtype=torch.float32)
    rank_load = torch.zeros(num_ranks, device=device, dtype=torch.int32)
    mover_mask = torch.empty(num_rows * top_k, device=device, dtype=torch.int32)

    def run_derive():
        mod.pb_derive_pools(inp["gating"], inp["subsample_noise"], pool_ids,
                            pool_prob, top_k, max_candidates, m_choices,
                            float(t_fix), t_fix_use_topk_ref, sf)

    def run_count():
        rank_load.zero_()
        mod.pb_count_and_mark(inp["topk_ids"], inp["rank_of_expert"], rank_load,
                              mover_mask, num_ranks, float(capacity_factor))

    # Prepare valid pools/mover for place timing.
    run_derive()
    run_count()
    torch.cuda.synchronize()
    ids_in = inp["topk_ids"].clone()
    w_in = inp["topk_weights"].clone()

    def run_place():
        mod.pb_place(ids_in, w_in, rank_load, mover_mask, inp["rank_of_expert"],
                     pool_ids, pool_prob, m_choices)

    return {
        "derive_pools": time_kernel(run_derive, warmup, iters),
        "count_and_mark": time_kernel(run_count, warmup, iters),
        "place": time_kernel(run_place, warmup, iters),
    }


# --------------------------------------------------------------------------- #
# Shapes
# --------------------------------------------------------------------------- #
def shapes_for(name, num_tokens, dtype):
    presets = {
        "deepseek": dict(num_experts=64, top_k=6, max_candidates=12,
                         m_choices=9, num_ranks=2),
        "mixtral": dict(num_experts=8, top_k=2, max_candidates=6, m_choices=4,
                        num_ranks=2),
        "qwen": dict(num_experts=128, top_k=8, max_candidates=16, m_choices=12,
                     num_ranks=2),
    }
    s = dict(presets[name])
    s["num_tokens"] = num_tokens
    s["dtype"] = dtype
    s["name"] = name
    return s


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16,
          "float16": torch.float16}


def e2e_full_op(mod, num_experts=16, num_ranks=4, top_k=2, num_tokens=64,
                dtype=torch.bfloat16, capacity_factor=1.25, seed=0):
    """Exercise the PRODUCTION launch_laser_post_balance path via the full
    laser_routing op (comm-only fast path + post_balance), replicating the
    invariants of tests/kernels/moe/test_laser_post_balance_caps_heavy_ranks.
    This validates the production derivePools launch config (dblk), which the
    per-kernel harness wrappers do not touch."""
    device = "cuda"
    current = torch.cuda.current_device()
    torch.manual_seed(seed)
    experts_per_rank = num_experts // num_ranks
    rank_of_expert = (torch.arange(num_experts, device=device, dtype=torch.int32)
                      // experts_per_rank)
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=dtype)
    gating[:, 0] += 20.0
    gating[:, 1] += 18.0
    gating = gating.contiguous()
    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)
    max_candidates = num_experts

    def route(post_balance):
        tw = torch.empty((num_tokens, top_k), device=device, dtype=torch.float32)
        ti = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
        counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
        empty_i = torch.empty(0, device=device, dtype=torch.int32)
        mod.laser_routing(
            tw, ti, counts, gating, zeros_e, zeros_e, empty_i, empty_i,
            gating, gating, top_k, max_candidates, max_candidates,
            1.0, 0.0, 0.0, 0.0, False, False, 0, None, 0.0, 1.0, 1.0, False,
            post_balance, capacity_factor, num_ranks, rank_of_expert, None,
            max_candidates, max_candidates)
        torch.cuda.synchronize()
        return tw, ti

    _, base_ids = route(False)
    bw, bal_ids = route(True)

    def rank_loads(ids):
        r = rank_of_expert[ids.reshape(-1).long()]
        return torch.bincount(r.long(), minlength=num_ranks)

    base_loads = rank_loads(base_ids)
    bal_loads = rank_loads(bal_ids)
    total = num_tokens * top_k
    cap = math.ceil(capacity_factor * total / num_ranks)
    experts_per_rank = num_experts // num_ranks
    # Config-independent kernel-correctness invariants (must always hold):
    checks = {
        "hot_rank_reduced": int(bal_loads[0].item()) < int(base_loads[0].item()),
        "max_load_reduced": int(bal_loads.max().item()) < int(base_loads.max().item()),
        "nothing_lost": int(bal_loads.sum().item()) == total,
        "ids_in_range": bool(bal_ids.min().item() >= 0
                             and bal_ids.max().item() < num_experts),
        "distinct_topk": all(len(set(row)) == top_k for row in bal_ids.tolist()),
        "weights_finite": bool(torch.isfinite(bw).all() and (bw >= 0).all()),
    }
    # The strict "all load on rank 0, then shed exactly to cap" guarantee only
    # holds when EVERY top_k pick is forced onto rank 0. Only 2 experts (0,1)
    # are biased high, and both sit on rank 0 when experts_per_rank >= 2, so
    # this regime is exactly top_k <= 2. For larger top_k the other picks are
    # random (spread across ranks) and some movers may lack a cross-rank pool
    # candidate, so only the general invariants above are guaranteed.
    if top_k <= 2 and experts_per_rank >= 2:
        checks["baseline_rank0_overloaded"] = int(base_loads[0].item()) == total
        checks["hot_rank_shed_to_cap"] = int(bal_loads[0].item()) <= cap
    return checks, {"base_loads": base_loads.tolist(),
                    "bal_loads": bal_loads.tolist(), "cap": cap}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ab", default=None, help="Path to reference kernel .cu")
    ap.add_argument("--model", default="deepseek",
                    choices=["deepseek", "mixtral", "qwen"])
    ap.add_argument("--num-tokens", type=int, default=4096)
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--capacity-factor", type=float, default=1.25)
    ap.add_argument("--t-fix", type=float, default=0.3)
    ap.add_argument("--scoring", default="softmax", choices=["softmax", "sigmoid"])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    shape = shapes_for(args.model, args.num_tokens, DTYPES[args.dtype])
    mod = build_module(KERNEL_PATH, verbose=args.verbose_build)
    out = {"shape": {k: (str(v) if k == "dtype" else v)
                     for k, v in shape.items()},
           "capacity_factor": args.capacity_factor, "t_fix": args.t_fix,
           "scoring": args.scoring}

    if args.e2e:
        all_pass = True
        for cfg in [dict(num_experts=16, num_ranks=4, top_k=2, num_tokens=64),
                    dict(num_experts=64, num_ranks=2, top_k=6, num_tokens=512),
                    dict(num_experts=8, num_ranks=2, top_k=2, num_tokens=256)]:
            checks, info = e2e_full_op(mod, dtype=DTYPES[args.dtype],
                                       capacity_factor=args.capacity_factor,
                                       seed=args.seed, **cfg)
            ok = all(checks.values())
            all_pass = all_pass and ok
            print(f"E2E {cfg} -> {'PASS' if ok else 'FAIL'}")
            for k, v in checks.items():
                if not v:
                    print(f"    FAILED: {k}")
            print(f"    loads base={info['base_loads']} bal={info['bal_loads']} "
                  f"cap={info['cap']}")
        out["e2e_pass"] = all_pass
        print("E2E OVERALL:", "PASS" if all_pass else "FAIL")

    if args.check or not (args.bench or args.ab or args.e2e):
        res = check_kernels(mod, shape, args.capacity_factor, args.t_fix,
                            scoring=args.scoring, seed=args.seed)
        out["check"] = res
        ok = all_ok(res)
        print("CORRECTNESS:", "PASS" if ok else "FAIL")
        print(json.dumps(res, indent=2))
        out["check_ok"] = ok

    if args.bench:
        b = bench_kernels(mod, shape, args.capacity_factor, args.t_fix,
                          scoring=args.scoring, warmup=args.warmup,
                          iters=args.iters, seed=args.seed)
        out["bench"] = b
        total = sum(v["avg_ms"] for v in b.values())
        print(f"\nPER-KERNEL TIMING ({args.model}, {args.num_tokens} tok, "
              f"{args.dtype}):")
        for k, v in b.items():
            print(f"  {k:18s} avg={v['avg_ms']*1000:8.3f} us  "
                  f"p50={v['p50_ms']*1000:8.3f} us  "
                  f"({100*v['avg_ms']/total:5.1f}% of stage)")
        print(f"  {'TOTAL':18s} avg={total*1000:8.3f} us")

    if args.ab:
        ref_mod = build_module(Path(args.ab).resolve(), verbose=args.verbose_build)
        # Correctness of both vs golden.
        res_new = check_kernels(mod, shape, args.capacity_factor, args.t_fix,
                                scoring=args.scoring, seed=args.seed)
        res_ref = check_kernels(ref_mod, shape, args.capacity_factor, args.t_fix,
                                scoring=args.scoring, seed=args.seed)
        print("NEW correctness:", "PASS" if all_ok(res_new) else "FAIL")
        print("REF correctness:", "PASS" if all_ok(res_ref) else "FAIL")
        # Interleaved A/B timing per kernel.
        n_reps = 8
        ab = {}
        for kname in ["derive_pools", "count_and_mark", "place"]:
            ref_samples, new_samples = [], []
            for _ in range(n_reps):
                r = bench_kernels(ref_mod, shape, args.capacity_factor,
                                  args.t_fix, scoring=args.scoring,
                                  warmup=args.warmup, iters=args.iters,
                                  seed=args.seed)[kname]["avg_ms"]
                n = bench_kernels(mod, shape, args.capacity_factor, args.t_fix,
                                  scoring=args.scoring, warmup=args.warmup,
                                  iters=args.iters, seed=args.seed)[kname]["avg_ms"]
                ref_samples.append(r)
                new_samples.append(n)
            ref_samples.sort()
            new_samples.sort()
            ref_med = ref_samples[len(ref_samples) // 2]
            new_med = new_samples[len(new_samples) // 2]
            ab[kname] = {"ref_ms": ref_med, "new_ms": new_med,
                         "new_over_ref": new_med / ref_med if ref_med else 0}
            print(f"  {kname:18s} ref={ref_med*1000:8.3f} us  "
                  f"new={new_med*1000:8.3f} us  "
                  f"new/ref={new_med/ref_med:.4f}")
        out["ab"] = ab
        out["new_ok"] = all_ok(res_new)
        out["ref_ok"] = all_ok(res_ref)

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"[wrote] {args.json}")


if __name__ == "__main__":
    main()
