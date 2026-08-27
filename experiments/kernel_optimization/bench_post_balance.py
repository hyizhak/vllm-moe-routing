#!/usr/bin/env python
"""Correctness + microbenchmark harness for the LASER post-balancing kernels.

The three post-balance kernels (laserPostBalanceCount,
laserPostBalanceDerivePools, laserPostBalancePlace) live in
``csrc/moe/laser_routing_kernels.cu`` but are not exposed as standalone ops.
This harness JIT-builds a module that ``#include``s that .cu directly and
registers thin wrapper ops around each of the three kernels, so each can be
driven with fully controlled inputs for:

  * bit-exact / tolerance correctness vs Python goldens for counting and pool
    derivation, plus conservation/range/load invariants for placement, and
  * isolated per-kernel latency measurement to classify the bottleneck.

It also exposes the current full ``laser_routing`` op so the whole post-balance
stage can be exercised end to end.

Because the kernel source is #included, an ``--ab`` alternate source can be
built into a *second* module in the same process for interleaved A/B timing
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
    kernel_source = kernel_path.read_text()
    # Three kernel generations are supported for A/B:
    # - "new": derive takes (topk_ids, rank_of_expert) for the immovable-token
    #   skip and a deterministic_pool_cut flag; place takes accuracy_first.
    # - "wrapped": the pre-skip launchLaserPostBalanceDerivePools wrapper.
    # - "raw": pre-C64 kernels without the wrapper.
    new_signature = "slot_on_over_cap_rank" in kernel_source
    if new_signature:
        derive_launch = """
  PB_DISPATCH_IND(topk_ids, IndT, {
    vllm::moe::launchLaserPostBalanceDerivePools<InputType, IndT>(
        reinterpret_cast<const InputType*>(gating.data_ptr()),
        reinterpret_cast<const InputType*>(subsample_noise.data_ptr()),
        topk_ids.data_ptr<IndT>(), rank_of_expert.data_ptr<int>(),
        pool_ids.data_ptr<int>(), pool_prob.data_ptr<float>(), num_rows,
        num_experts, static_cast<int>(top_k), static_cast<int>(max_candidates),
        static_cast<int>(m_choices), static_cast<float>(t_fix),
        t_fix_use_topk_ref, /*is_compact=*/false, /*is_generated=*/false,
        /*is_device_counter=*/false, /*subsample_seed=*/0ull,
        rank_load.data_ptr<int>(), static_cast<int>(num_ranks),
        static_cast<float>(capacity_factor), nullptr,
        static_cast<int>(scoring_func), /*deterministic_pool_cut=*/false,
        stream);
  });
"""
    elif "launchLaserPostBalanceDerivePools" in kernel_source:
        derive_launch = """
  vllm::moe::launchLaserPostBalanceDerivePools<InputType>(
      reinterpret_cast<const InputType*>(gating.data_ptr()),
      reinterpret_cast<const InputType*>(subsample_noise.data_ptr()),
      pool_ids.data_ptr<int>(), pool_prob.data_ptr<float>(), num_rows,
      num_experts, static_cast<int>(top_k), static_cast<int>(max_candidates),
      static_cast<int>(m_choices), static_cast<float>(t_fix),
      t_fix_use_topk_ref, /*is_compact=*/false, /*is_generated=*/false,
      /*is_device_counter=*/false, /*subsample_seed=*/0ull,
      rank_load.data_ptr<int>(), static_cast<int>(num_ranks),
      static_cast<float>(capacity_factor), nullptr,
      static_cast<int>(scoring_func), stream);
"""
    else:
        # Preserve A/B compatibility with pre-C64 reference kernels.
        derive_launch = """
  constexpr int TPB = 256;
  const int dblk = (num_rows + (TPB / 32) - 1) / (TPB / 32);
  vllm::moe::laserPostBalanceDerivePools<InputType><<<dblk, TPB, 0, stream>>>(
      reinterpret_cast<const InputType*>(gating.data_ptr()),
      reinterpret_cast<const InputType*>(subsample_noise.data_ptr()),
      pool_ids.data_ptr<int>(), pool_prob.data_ptr<float>(), num_rows,
      num_experts, static_cast<int>(top_k), static_cast<int>(max_candidates),
      static_cast<int>(m_choices), static_cast<float>(t_fix),
      t_fix_use_topk_ref, /*is_compact=*/false, /*is_generated=*/false,
      /*is_device_counter=*/false, /*subsample_seed=*/0ull,
      rank_load.data_ptr<int>(), static_cast<int>(num_ranks),
      static_cast<float>(capacity_factor), nullptr,
      static_cast<int>(scoring_func));
"""
    # Place gained accuracy_first (before update_counts) and production moved
    # its launch to 64-thread blocks alongside the derive skip; mirror both so
    # timings reflect the production launch. The laser_routing schema tail
    # likewise tracks the op's appended defaulted args for the new kernel.
    place_tpb = 64 if new_signature else 256
    place_accuracy_arg = "/*accuracy_first=*/false, " if new_signature else ""
    if new_signature:
        laser_schema_tail = (
            ", int freeze_top_slots=0, bool locality_stratified_pool=False, "
            "bool renormalize=False, bool deterministic_pool_cut=False, "
            "bool post_balance_accuracy_first=False"
        )
    elif "locality_stratified_pool" in kernel_source:
        # The pool-rule generation: freeze/strat exist, the newer flags do
        # not. The registered schema must match the C++ arity exactly.
        laser_schema_tail = (
            ", int freeze_top_slots=0, bool locality_stratified_pool=False"
        )
    else:
        laser_schema_tail = ""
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

void pb_count(torch::Tensor& topk_ids, torch::Tensor& rank_of_expert,
              torch::Tensor& rank_load, int64_t num_ranks) {{
  const int num_rows = topk_ids.size(0);
  const int top_k = topk_ids.size(1);
  const int num_experts = rank_of_expert.size(0);
  const long n = static_cast<long>(num_rows) * top_k;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int TPB = 256;
  const int nblk = static_cast<int>((n + TPB - 1) / TPB);
  PB_DISPATCH_IND(topk_ids, IndT, {{
    vllm::moe::laserPostBalanceCount<IndT><<<nblk, TPB, 0, stream>>>(
        topk_ids.data_ptr<IndT>(), rank_of_expert.data_ptr<int>(),
        rank_load.data_ptr<int>(), num_rows, top_k, num_experts,
        static_cast<int>(num_ranks));
  }});
}}

template <typename InputType>
void pb_derive_pools_typed(const torch::Tensor& gating,
                           const torch::Tensor& subsample_noise,
                           const torch::Tensor& topk_ids,
                           const torch::Tensor& rank_of_expert,
                           torch::Tensor& pool_ids, torch::Tensor& pool_prob,
                           torch::Tensor& rank_load, int64_t num_ranks,
                           double capacity_factor,
                           int64_t top_k, int64_t max_candidates,
                           int64_t m_choices, double t_fix,
                           bool t_fix_use_topk_ref, int64_t scoring_func) {{
  const int num_experts = gating.size(1);
  const int num_rows = gating.size(0);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  (void)topk_ids;
  (void)rank_of_expert;
  // Drive with explicit full-width (per-expert) subsample noise so the golden
  // is bit-exact (no generated-hash / device-counter path).
{derive_launch}
}}

void pb_derive_pools(torch::Tensor& gating, torch::Tensor& subsample_noise,
                     torch::Tensor& topk_ids, torch::Tensor& rank_of_expert,
                     torch::Tensor& pool_ids, torch::Tensor& pool_prob,
                     torch::Tensor& rank_load, int64_t num_ranks,
                     double capacity_factor,
                     int64_t top_k, int64_t max_candidates, int64_t m_choices,
                     double t_fix, bool t_fix_use_topk_ref,
                     int64_t scoring_func) {{
  if (gating.scalar_type() == at::ScalarType::Float) {{
    pb_derive_pools_typed<float>(gating, subsample_noise, topk_ids,
                                 rank_of_expert, pool_ids, pool_prob,
                                 rank_load, num_ranks, capacity_factor,
                                 top_k, max_candidates, m_choices, t_fix,
                                 t_fix_use_topk_ref, scoring_func);
  }} else if (gating.scalar_type() == at::ScalarType::Half) {{
    pb_derive_pools_typed<__half>(gating, subsample_noise, topk_ids,
                                 rank_of_expert, pool_ids, pool_prob,
                                  rank_load, num_ranks, capacity_factor,
                                  top_k, max_candidates, m_choices, t_fix,
                                  t_fix_use_topk_ref, scoring_func);
  }} else {{
    TORCH_CHECK(gating.scalar_type() == at::ScalarType::BFloat16);
    pb_derive_pools_typed<__nv_bfloat16>(gating, subsample_noise, topk_ids,
                                         rank_of_expert, pool_ids,
                                         pool_prob, rank_load, num_ranks,
                                         capacity_factor, top_k, max_candidates,
                                         m_choices, t_fix, t_fix_use_topk_ref,
                                         scoring_func);
  }}
}}

void pb_place(torch::Tensor& topk_ids, torch::Tensor& topk_weights,
              torch::Tensor& counts, torch::Tensor& rank_load,
              torch::Tensor& rank_of_expert, torch::Tensor& pool_ids,
              torch::Tensor& pool_prob, int64_t pool_width,
              int64_t num_ranks, double capacity_factor) {{
  const int num_rows = topk_ids.size(0);
  const int top_k = topk_ids.size(1);
  const int num_experts = rank_of_expert.size(0);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int TPB = {place_tpb};
  const int rblk = (num_rows + TPB - 1) / TPB;
  PB_DISPATCH_IND(topk_ids, IndT, {{
    vllm::moe::laserPostBalancePlace<IndT><<<rblk, TPB, 0, stream>>>(
        topk_ids.data_ptr<IndT>(), topk_weights.data_ptr<float>(),
        counts.data_ptr<float>(), rank_load.data_ptr<int>(),
        rank_of_expert.data_ptr<int>(), pool_ids.data_ptr<int>(),
        pool_prob.data_ptr<float>(), num_rows, top_k, num_experts,
        static_cast<int>(pool_width), static_cast<int>(num_ranks),
        static_cast<float>(capacity_factor), nullptr,
        {place_accuracy_arg}false);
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
      "int post_balance_m_choices=0, bool minimize_fanout=False, int "
      "fanout_source_rank=0, int fanout_num_ranks=0, Tensor? "
      "post_balance_rank_load_workspace=None, Tensor? "
      "post_balance_pool_ids_workspace=None, Tensor? "
      "post_balance_pool_prob_workspace=None{laser_schema_tail}) -> ()");
  m.impl("laser_routing", torch::kCUDA, &laser_routing);

  m.def("pb_count(Tensor! topk_ids, Tensor rank_of_expert, Tensor! rank_load, "
        "int num_ranks) -> ()");
  m.impl("pb_count", torch::kCUDA, &pb_count);

  m.def("pb_derive_pools(Tensor gating, Tensor subsample_noise, Tensor "
        "topk_ids, Tensor rank_of_expert, Tensor! "
        "pool_ids, Tensor! pool_prob, Tensor! rank_load, int num_ranks, float "
        "capacity_factor, int top_k, int max_candidates, int m_choices, float "
        "t_fix, bool t_fix_use_topk_ref, int scoring_func) "
        "-> ()");
  m.impl("pb_derive_pools", torch::kCUDA, &pb_derive_pools);

  m.def("pb_place(Tensor! topk_ids, Tensor! topk_weights, Tensor! counts, "
        "Tensor! rank_load, Tensor rank_of_expert, Tensor pool_ids, Tensor "
        "pool_prob, int pool_width, int num_ranks, float capacity_factor) -> ()");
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
    """Return the exact initial rank histogram and production capacity cap."""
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
    # Emission ORDER is path-dependent in the kernel and matters here only
    # because the comparison is exact: the narrow (C<=16) kernel emits the
    # M-subset in noise-descending selection order; the wide kernel's
    # eviction path (0 < count - M < M, the served pb regime) emits the
    # SURVIVORS in candidate (probability-descending) order — see the
    # "evict_is_cheaper" comment in laser_routing_kernels.cu. Placement
    # ranks by (load, prob), so order only breaks exact ties there.
    wide = max_candidates > 16
    for m in range(num_rows):
        surviving = [c for c in range(max_candidates) if ci[m][c] >= 0]
        if len(surviving) <= m_choices:
            for out, c in enumerate(surviving):
                pool_ids[m, out] = ci[m][c]
                pool_prob[m, out] = cp[m][c]
        else:
            taken = set()
            order = []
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
                    order.append(best_c)
            evict_count = len(surviving) - m_choices
            if wide and 0 < evict_count < m_choices:
                order = sorted(order)
            for s, c in enumerate(order):
                pool_ids[m, s] = ci[m][c]
                pool_prob[m, s] = cp[m][c]
    return pool_ids.to(device), pool_prob.to(device)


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
    if skew_rank0:
        # Put every baseline top-k expert on rank 0 and stripe all alternatives
        # over the destinations. Slowly descending logits keep the full C pool
        # above t_fix=0.3, exercising the conservative wide-C/mover workload.
        rank_of_expert[:top_k] = 0
        rank_of_expert[top_k:] = (
            torch.arange(
                num_experts - top_k, device=device, dtype=torch.int32
            )
            % (num_ranks - 1)
        ) + 1
        row = -0.005 * torch.arange(
            num_experts, device=device, dtype=torch.float32
        )
        gating = row.expand(num_rows, -1).to(dtype)
    else:
        gating = torch.randn(
            num_rows, num_experts, device=device, dtype=dtype
        )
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
    max_candidates = min(shape["max_candidates"], num_experts)
    m_choices = min(shape["m_choices"], max_candidates)
    sf = SCORING[scoring]
    results = {}

    # ---- derive_pools (C -> M), forced onto the active/excess path ----
    # Wide derive writes a dense valid prefix plus one sentinel. Preinitialize
    # the unused tail only for exact comparison with the fully padded golden.
    pool_ids = torch.full((num_rows * m_choices,), -1, device=device,
                          dtype=torch.int32)
    pool_prob = torch.zeros(num_rows * m_choices, device=device,
                            dtype=torch.float32)
    active_rank_load = torch.zeros(num_ranks + 1, device=device,
                                   dtype=torch.int32)
    # Record every rank above cap so the immovable-token skip never fires and
    # the golden covers every row; the skip itself is checked separately below.
    active_rank_load[:num_ranks] = num_rows * top_k
    mod.pb_derive_pools(inp["gating"], inp["subsample_noise"],
                        inp["topk_ids"], inp["rank_of_expert"], pool_ids,
                        pool_prob, active_rank_load, num_ranks,
                        float(capacity_factor), top_k, max_candidates, m_choices,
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

    # ---- immovable-token skip (rank 0 alone above cap) ----
    # Tokens with no slot on rank 0 can never shed, so derive must leave their
    # pool untouched apart from the position-0 sentinel; movable tokens must
    # still match the golden exactly.
    skip_pool_ids = torch.full_like(pool_ids, -7)
    skip_pool_prob = torch.zeros_like(pool_prob)
    skip_rank_load = torch.zeros(num_ranks + 1, device=device,
                                 dtype=torch.int32)
    skip_rank_load[0] = num_rows * top_k
    mod.pb_derive_pools(inp["gating"], inp["subsample_noise"],
                        inp["topk_ids"], inp["rank_of_expert"],
                        skip_pool_ids, skip_pool_prob, skip_rank_load,
                        num_ranks, float(capacity_factor), top_k,
                        max_candidates, m_choices, float(t_fix),
                        t_fix_use_topk_ref, sf)
    torch.cuda.synchronize()
    movable = (
        inp["rank_of_expert"][inp["topk_ids"].long()] == 0
    ).any(dim=1)
    sk_ids = skip_pool_ids.reshape(num_rows, m_choices).to(torch.int64)
    skipped = (sk_ids[:, 0] < 0) & (sk_ids[:, 1:] == -7).all(dim=1)
    valid = g_ids >= 0
    ok_elem = torch.where(valid, sk_ids == g_ids, sk_ids < 0)
    results["derive_skip"] = {
        "immovable_rows_skipped": bool(torch.equal(skipped, ~movable)),
        "movable_rows_match_golden": bool(ok_elem[movable].all()),
        "movable_fraction": float(movable.float().mean().item()),
    }

    # ---- count ----
    rank_load = torch.zeros(num_ranks + 1, device=device, dtype=torch.int32)
    mod.pb_count(inp["topk_ids"], inp["rank_of_expert"], rank_load, num_ranks)
    torch.cuda.synchronize()
    g_load, cap = golden_count_and_mark(inp["topk_ids"].cpu(),
                                        inp["rank_of_expert"].cpu(), num_ranks,
                                        float(capacity_factor))
    load_match = torch.equal(rank_load[:num_ranks].cpu().to(torch.int64), g_load)
    results["count"] = {
        "rank_load_match": bool(load_match),
        "cap": cap,
    }

    # ---- Full standalone stage under a skewed assignment. Placement is
    # intentionally parallel/nondeterministic, so validate invariants rather
    # than a particular mover identity. ----
    inp_s = make_inputs(shape, seed=seed, skew_rank0=True)
    rank_load_s = torch.zeros(num_ranks + 1, device=device, dtype=torch.int32)
    mod.pb_count(inp_s["topk_ids"], inp_s["rank_of_expert"], rank_load_s,
                 num_ranks)
    g_load_s, cap_s = golden_count_and_mark(inp_s["topk_ids"].cpu(),
                                            inp_s["rank_of_expert"].cpu(),
                                            num_ranks, float(capacity_factor))
    skew_pool_ids = torch.empty_like(pool_ids)
    skew_pool_prob = torch.empty_like(pool_prob)
    mod.pb_derive_pools(
        inp_s["gating"], inp_s["subsample_noise"], inp_s["topk_ids"],
        inp_s["rank_of_expert"], skew_pool_ids,
        skew_pool_prob, rank_load_s, num_ranks, float(capacity_factor), top_k,
        max_candidates, m_choices, float(t_fix), t_fix_use_topk_ref, sf)
    ids_in = inp_s["topk_ids"].clone()
    w_in = inp_s["topk_weights"].clone()
    counts = torch.bincount(
        ids_in.reshape(-1).long(), minlength=num_experts
    ).to(device=device, dtype=torch.float32)
    mod.pb_place(
        ids_in, w_in, counts, rank_load_s, inp_s["rank_of_expert"],
        skew_pool_ids, skew_pool_prob, m_choices, num_ranks,
        float(capacity_factor))
    torch.cuda.synchronize()
    final_ranks = inp_s["rank_of_expert"][ids_in.reshape(-1).long()].long()
    final_load = torch.bincount(final_ranks, minlength=num_ranks)
    rank_load_matches = torch.equal(
        rank_load_s[:num_ranks].cpu().to(torch.int64), final_load.cpu()
    )
    distinct = all(len(set(row)) == top_k for row in ids_in.tolist())
    results["place"] = {
        "initial_rank_load_match": bool(
            torch.equal(g_load_s, torch.bincount(
                inp_s["rank_of_expert"][inp_s["topk_ids"].reshape(-1).long()]
                .long().cpu(), minlength=num_ranks))
        ),
        "rank_load_matches_ids": bool(rank_load_matches),
        "max_load_not_increased": bool(final_load.max().item() <= g_load_s.max()),
        "total_preserved": int(final_load.sum()) == num_rows * top_k,
        "ids_in_range": bool(ids_in.min() >= 0 and ids_in.max() < num_experts),
        "distinct_topk": distinct,
        "weights_finite": bool(torch.isfinite(w_in).all() and (w_in >= 0).all()),
        "cap": cap_s,
    }
    return results


def all_ok(results) -> bool:
    d = results["derive_pools"]
    ds = results["derive_skip"]
    c = results["count"]
    p = results["place"]
    return (d["pool_ids_match"] and d["pool_prob_ok"]
            and ds["immovable_rows_skipped"]
            and ds["movable_rows_match_golden"]
            and c["rank_load_match"]
            and all(value for key, value in p.items() if key != "cap"))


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


def load_trace_gating(
    trace_dir: Path,
    num_rows: int,
    num_experts: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Evenly sample router-logit rows from one score-trace directory."""
    indexes = sorted(trace_dir.glob("rank*-pid*.jsonl"))
    if len(indexes) != 1:
        raise ValueError(
            f"expected one score-trace index in {trace_dir}, found {indexes}"
        )
    index_path = indexes[0]
    records = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not records or any(
        int(record["experts"]) != num_experts for record in records
    ):
        raise ValueError(
            f"score trace {index_path} does not contain E={num_experts} rows"
        )
    binary_path = index_path.with_suffix(".f32")
    indexed_bytes = sum(int(record["byte_length"]) for record in records)
    if binary_path.stat().st_size != indexed_bytes:
        raise ValueError(
            f"score trace index/binary size mismatch under {trace_dir}"
        )
    num_values = indexed_bytes // torch.float32.itemsize
    if num_values % num_experts:
        raise ValueError(f"unaligned score trace: {binary_path}")
    total_rows = num_values // num_experts
    mapped = torch.from_file(
        str(binary_path),
        shared=False,
        size=num_values,
        dtype=torch.float32,
    ).view(total_rows, num_experts)
    sample_rows = (
        torch.arange(num_rows, dtype=torch.int64) * total_rows // num_rows
    ).clamp_max(total_rows - 1)
    return mapped.index_select(0, sample_rows).to(
        device="cuda", dtype=dtype
    ).contiguous()


def bench_trace_derive(
    mod,
    shape,
    trace_dir,
    capacity_factor=1.25,
    t_fix=0.3,
    t_fix_use_topk_ref=False,
    scoring="softmax",
    warmup=50,
    iters=300,
):
    """Measure derive on sampled production logits with a forced excess rank."""
    if scoring != "softmax":
        raise ValueError("router score traces currently support softmax only")
    num_rows = shape["num_tokens"]
    num_experts = shape["num_experts"]
    top_k = shape["top_k"]
    num_ranks = shape["num_ranks"]
    max_candidates = min(shape["max_candidates"], num_experts)
    m_choices = min(shape["m_choices"], max_candidates)
    gating = load_trace_gating(
        trace_dir, num_rows, num_experts, shape["dtype"]
    )
    pool_ids = torch.empty(
        num_rows * m_choices, device="cuda", dtype=torch.int32
    )
    pool_prob = torch.empty(
        num_rows * m_choices, device="cuda", dtype=torch.float32
    )
    rank_load = torch.zeros(
        num_ranks + 1, device="cuda", dtype=torch.int32
    )
    # Record every rank above cap: the immovable-token skip then never fires,
    # so this keeps timing the full reconstruction cost as before.
    rank_load[:num_ranks] = num_rows * top_k
    trace_topk_ids = torch.topk(
        gating.float(), top_k, dim=-1
    ).indices.to(torch.int32).contiguous()
    experts_per_rank = max(1, num_experts // num_ranks)
    trace_rank_of_expert = (
        torch.arange(num_experts, device="cuda", dtype=torch.int32)
        // experts_per_rank
    ).clamp(0, num_ranks - 1).to(torch.int32)

    def run_derive():
        mod.pb_derive_pools(
            gating,
            gating,
            trace_topk_ids,
            trace_rank_of_expert,
            pool_ids,
            pool_prob,
            rank_load,
            num_ranks,
            float(capacity_factor),
            top_k,
            max_candidates,
            m_choices,
            float(t_fix),
            t_fix_use_topk_ref,
            SCORING[scoring],
        )

    logits = gating.float()
    if t_fix <= 0.0:
        qualified = torch.full(
            (num_rows,), num_experts, device="cuda", dtype=torch.int64
        )
    else:
        reference = (
            torch.topk(logits, top_k, dim=1).values[:, -1:]
            if t_fix_use_topk_ref
            else logits.max(dim=1, keepdim=True).values
        )
        qualified = (
            logits >= reference + math.log(float(t_fix))
        ).sum(dim=1).clamp_min(top_k)
    retained = qualified.clamp_max(max_candidates)
    extraction_rounds = torch.minimum(
        qualified + (qualified < max_candidates),
        torch.full_like(qualified, max_candidates),
    )
    stats = {
        "sampled_rows": num_rows,
        "qualified_mean": float(qualified.float().mean().item()),
        "qualified_p50": int(qualified.float().quantile(0.50).item()),
        "qualified_p95": int(qualified.float().quantile(0.95).item()),
        "qualified_gt_m_fraction": float(
            (retained > m_choices).float().mean().item()
        ),
        "extraction_rounds_mean": float(
            extraction_rounds.float().mean().item()
        ),
    }
    return {"timing": time_kernel(run_derive, warmup, iters), "stats": stats}


def bench_kernels(mod, shape, capacity_factor=1.25, t_fix=0.3,
                  t_fix_use_topk_ref=False, scoring="softmax", warmup=50,
                  iters=300, seed=0):
    # Force the active post-balance path. This is the conservative overhead;
    # balanced launches take the derive/place early exits.
    inp = make_inputs(shape, seed=seed, skew_rank0=True)
    device = "cuda"
    num_rows = inp["num_rows"]
    top_k = inp["top_k"]
    num_ranks = inp["num_ranks"]
    max_candidates = min(shape["max_candidates"], inp["num_experts"])
    m_choices = min(shape["m_choices"], max_candidates)
    sf = SCORING[scoring]

    pool_ids = torch.empty(num_rows * m_choices, device=device,
                           dtype=torch.int32)
    pool_prob = torch.empty(num_rows * m_choices, device=device,
                            dtype=torch.float32)
    rank_load = torch.zeros(num_ranks + 1, device=device, dtype=torch.int32)

    def run_derive():
        mod.pb_derive_pools(inp["gating"], inp["subsample_noise"],
                            inp["topk_ids"], inp["rank_of_expert"], pool_ids,
                            pool_prob, rank_load, num_ranks,
                            float(capacity_factor), top_k, max_candidates,
                            m_choices,
                            float(t_fix), t_fix_use_topk_ref, sf)

    def run_count():
        rank_load.zero_()
        mod.pb_count(inp["topk_ids"], inp["rank_of_expert"], rank_load,
                     num_ranks)

    # Prepare a valid active rank histogram before derive timing. Keeping the
    # histogram live across iterations measures the full reconstruction path;
    # an all-zero histogram would benchmark only its balanced-batch early exit.
    run_count()
    torch.cuda.synchronize()
    derive_result = time_kernel(run_derive, warmup, iters)
    count_result = time_kernel(run_count, warmup, iters)

    # Prepare pools for place timing.
    run_count()
    run_derive()
    torch.cuda.synchronize()
    ids_in = inp["topk_ids"].clone()
    w_in = inp["topk_weights"].clone()
    counts = torch.bincount(
        ids_in.reshape(-1).long(), minlength=inp["num_experts"]
    ).to(device=device, dtype=torch.float32)

    def run_place():
        mod.pb_place(
            ids_in, w_in, counts, rank_load, inp["rank_of_expert"], pool_ids,
            pool_prob, m_choices, num_ranks, float(capacity_factor))

    # Count clears the cross-kernel excess flag. Re-establish the active state
    # before place timing so it does not benchmark only the immediate return.
    run_count()
    run_derive()
    torch.cuda.synchronize()
    place_result = time_kernel(run_place, warmup, iters)

    # Production-equivalent active stage. Each iteration restores the first
    # stage's skewed assignment, then runs reset + count + derive + place. Time
    # the restore by itself and subtract it so mover atomics are represented
    # without charging post-balance for harness-only input copies.
    stage_ids = inp["topk_ids"].clone()
    stage_weights = inp["topk_weights"].clone()
    base_ids = inp["topk_ids"].clone()
    base_weights = inp["topk_weights"].clone()
    stage_counts = counts.clone()
    stage_rank_load = torch.zeros_like(rank_load)
    stage_pool_ids = torch.empty_like(pool_ids)
    stage_pool_prob = torch.empty_like(pool_prob)

    def run_restore():
        stage_ids.copy_(base_ids)
        stage_weights.copy_(base_weights)

    def run_active_stage():
        run_restore()
        stage_rank_load.zero_()
        mod.pb_count(stage_ids, inp["rank_of_expert"], stage_rank_load,
                     num_ranks)
        mod.pb_derive_pools(
            inp["gating"], inp["subsample_noise"], stage_ids,
            inp["rank_of_expert"], stage_pool_ids,
            stage_pool_prob, stage_rank_load, num_ranks,
            float(capacity_factor), top_k, max_candidates, m_choices,
            float(t_fix), t_fix_use_topk_ref, sf)
        mod.pb_place(
            stage_ids, stage_weights, stage_counts, stage_rank_load,
            inp["rank_of_expert"], stage_pool_ids, stage_pool_prob, m_choices,
            num_ranks, float(capacity_factor))

    restore_result = time_kernel(run_restore, warmup, iters)
    full_result = time_kernel(run_active_stage, warmup, iters)
    active_stage_net = {
        key: max(full_result[key] - restore_result[key], 0.0)
        for key in ("avg_ms", "p50_ms", "p90_ms")
    }
    active_stage_net["full_with_restore_ms"] = full_result["p50_ms"]
    active_stage_net["restore_only_ms"] = restore_result["p50_ms"]
    return {
        "derive_pools": derive_result,
        "count_and_mark": count_result,
        "place": place_result,
        "active_stage_net": active_stage_net,
    }


# --------------------------------------------------------------------------- #
# Shapes
# --------------------------------------------------------------------------- #
def shapes_for(name, num_tokens, dtype):
    presets = {
        "deepseek": dict(num_experts=64, top_k=6, max_candidates=32,
                         m_choices=30, num_ranks=2),
        "mixtral": dict(num_experts=8, top_k=2, max_candidates=6, m_choices=5,
                        num_ranks=2),
        "qwen": dict(num_experts=128, top_k=8, max_candidates=32, m_choices=30,
                     num_ranks=2),
    }
    s = dict(presets[name])
    s["num_tokens"] = num_tokens
    s["dtype"] = dtype
    s["name"] = name
    return s


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16,
          "float16": torch.float16}


def e2e_full_op(
    mod,
    num_experts=16,
    num_ranks=4,
    top_k=2,
    num_tokens=64,
    max_candidates=None,
    m_choices=None,
    t_fix=0.3,
    dtype=torch.bfloat16,
    capacity_factor=1.25,
    seed=0,
):
    """Exercise the PRODUCTION launch_laser_post_balance path via the full
    laser_routing op (comm-only fast path + post_balance), replicating the
    invariants of tests/kernels/moe/test_laser_post_balance_caps_heavy_ranks.
    This validates the production derivePools launch config (dblk), which the
    per-kernel harness wrappers do not touch."""
    device = "cuda"
    torch.manual_seed(seed)
    rank_of_expert = torch.empty(
        num_experts, device=device, dtype=torch.int32
    )
    rank_of_expert[:top_k] = 0
    rank_of_expert[top_k:] = (
        torch.arange(num_experts - top_k, device=device, dtype=torch.int32)
        % (num_ranks - 1)
    ) + 1
    # Keep the whole configured C pool above t_fix while forcing the first
    # top_k experts onto rank 0. The remaining candidates are striped over all
    # destination ranks, making the capacity target feasible.
    row = -0.005 * torch.arange(
        num_experts, device=device, dtype=torch.float32
    )
    gating = row.expand(num_tokens, -1).to(dtype).contiguous()
    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)
    pb_max_candidates = min(
        num_experts, max_candidates if max_candidates is not None else 16
    )
    pb_m_choices = min(
        pb_max_candidates,
        m_choices if m_choices is not None else pb_max_candidates,
    )

    def route(post_balance):
        tw = torch.empty((num_tokens, top_k), device=device, dtype=torch.float32)
        ti = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
        counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
        empty_i = torch.empty(0, device=device, dtype=torch.int32)
        mod.laser_routing(
            tw, ti, counts, gating, zeros_e, zeros_e, empty_i, empty_i,
            gating, gating, top_k, top_k, top_k,
            0.0, t_fix, 0.0, 0.0, False, False, 0, None, 0.0, 1.0, 1.0, False,
            post_balance, capacity_factor, num_ranks, rank_of_expert, None,
            pb_max_candidates, pb_m_choices, False, 0, num_ranks, None, None,
            None)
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
    ap.add_argument("--max-candidates", type=int, default=None)
    ap.add_argument("--m-choices", type=int, default=None)
    ap.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="Optional score-trace directory for representative derive timing.",
    )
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

    if args.trace_dir is not None and not args.bench:
        ap.error("--trace-dir requires --bench")
    if args.num_tokens < 1:
        ap.error("--num-tokens must be >= 1")
    shape = shapes_for(args.model, args.num_tokens, DTYPES[args.dtype])
    if args.max_candidates is not None:
        shape["max_candidates"] = args.max_candidates
    if args.m_choices is not None:
        shape["m_choices"] = args.m_choices
    if not 1 <= shape["m_choices"] <= shape["max_candidates"] <= min(
        shape["num_experts"], 64
    ):
        ap.error(
            "expected 1 <= m_choices <= max_candidates <= min(num_experts, 64)"
        )
    ref_path = Path(args.ab).resolve() if args.ab else None
    if (
        ref_path is not None
        and shape["max_candidates"] > 16
        and "launchLaserPostBalanceDerivePools" not in ref_path.read_text()
    ):
        ap.error(
            "the requested A/B reference only supports C<=16; pass "
            "--max-candidates and --m-choices overrides for a C<=16 regression"
        )
    mod = build_module(KERNEL_PATH, verbose=args.verbose_build)
    out = {"shape": {k: (str(v) if k == "dtype" else v)
                     for k, v in shape.items()},
           "capacity_factor": args.capacity_factor, "t_fix": args.t_fix,
           "scoring": args.scoring}

    if args.e2e:
        all_pass = True
        for cfg in [
            dict(
                num_experts=16,
                num_ranks=4,
                top_k=2,
                num_tokens=64,
                max_candidates=16,
                m_choices=16,
            ),
            dict(
                num_experts=64,
                num_ranks=4,
                top_k=6,
                num_tokens=512,
                max_candidates=32,
                m_choices=30,
            ),
            dict(
                num_experts=128,
                num_ranks=8,
                top_k=8,
                num_tokens=512,
                max_candidates=64,
                m_choices=60,
            ),
            dict(
                num_experts=8,
                num_ranks=2,
                top_k=2,
                num_tokens=256,
                max_candidates=6,
                m_choices=5,
            ),
        ]:
            checks, info = e2e_full_op(mod, dtype=DTYPES[args.dtype],
                                       capacity_factor=args.capacity_factor,
                                       t_fix=args.t_fix, seed=args.seed, **cfg)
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
        isolated_names = ("derive_pools", "count_and_mark", "place")
        isolated_total = sum(b[name]["avg_ms"] for name in isolated_names)
        print(f"\nPER-KERNEL TIMING ({args.model}, {args.num_tokens} tok, "
              f"{args.dtype}):")
        for k in isolated_names:
            v = b[k]
            print(f"  {k:18s} avg={v['avg_ms']*1000:8.3f} us  "
                  f"p50={v['p50_ms']*1000:8.3f} us  "
                  f"({100*v['avg_ms']/isolated_total:5.1f}% of isolated sum)")
        print(
            f"  {'ISOLATED SUM':18s} avg={isolated_total*1000:8.3f} us"
        )
        active = b["active_stage_net"]
        print(
            f"  {'ACTIVE STAGE NET':18s} avg={active['avg_ms']*1000:8.3f} us  "
            f"p50={active['p50_ms']*1000:8.3f} us"
        )
        if args.trace_dir is not None:
            trace_bench = bench_trace_derive(
                mod,
                shape,
                args.trace_dir.resolve(),
                args.capacity_factor,
                args.t_fix,
                scoring=args.scoring,
                warmup=args.warmup,
                iters=args.iters,
            )
            out["trace_derive"] = trace_bench
            timing = trace_bench["timing"]
            stats = trace_bench["stats"]
            print(
                f"  {'TRACE DERIVE':18s} avg={timing['avg_ms']*1000:8.3f} us  "
                f"p50={timing['p50_ms']*1000:8.3f} us"
            )
            print(
                "    sampled pool: "
                f"mean={stats['qualified_mean']:.3f}, "
                f"p50={stats['qualified_p50']}, "
                f"p95={stats['qualified_p95']}, "
                f"P(pool>M)={100*stats['qualified_gt_m_fraction']:.3f}%, "
                f"mean extraction rounds={stats['extraction_rounds_mean']:.3f}"
            )

    if args.ab:
        assert ref_path is not None
        ref_mod = build_module(ref_path, verbose=args.verbose_build)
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
