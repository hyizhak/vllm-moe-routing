/*
 * Adapted from vLLM topk softmax kernels.
 * Copyright (c) 2024, The vLLM team.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <type_traits>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "../cuda_compat.h"
#include "../cub_helpers.h"

#ifndef USE_ROCM
    #include <cuda_bf16.h>
    #include <cuda_fp16.h>
#else
    #include <hip/hip_bf16.h>
    #include <hip/hip_fp16.h>
    typedef __hip_bfloat16 __nv_bfloat16;
    typedef __hip_bfloat162 __nv_bfloat162;
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

namespace vllm {
namespace moe {

/// Aligned array type
template <
    typename T,
    int N,
    int Alignment = sizeof(T) * N
>
struct alignas(Alignment) AlignedArray {
    T data[N];
};

template <typename T>
__device__ __forceinline__ float toFloat(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(value);
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    }
}

constexpr float kNegInf = -1.0e20f;
constexpr float kPosInf = 1.0e20f;
constexpr int kMaxTopKSupported = 16;
constexpr int kMaxCandidatesSupported = 16;
constexpr int kMaxMChoicesSupported = 16;
// The existing warp kernel stays specialized at C/M<=16 so its compile-time
// arrays do not grow. A separate serving-hot
// COMM_ONLY+epsilon=1 specialization covers 16<C<=32 and M<=32.
constexpr int kMaxWideWarpCandidatesSupported = 32;
constexpr int kMaxWideWarpMChoicesSupported = 32;
// Keep the register-backed assignment kernel's proven C/M limits above
// unchanged. Post-balancing has its own width-specialized derive kernel and
// can reconstruct a wider legal-move pool without bloating that hot path.
constexpr int kMaxPostBalanceCandidatesSupported = 64;
constexpr int kMaxPostBalanceMChoicesSupported = 64;
constexpr int kLaserScoringSoftmax = 0;
constexpr int kLaserScoringSigmoid = 1;
static_assert(kMaxMChoicesSupported <= kMaxCandidatesSupported,
              "m_choices must be <= max_candidates");
static_assert(kMaxWideWarpMChoicesSupported <=
                  kMaxWideWarpCandidatesSupported,
              "wide-warp m_choices must be <= max_candidates");
static_assert(kMaxPostBalanceMChoicesSupported <=
                  kMaxPostBalanceCandidatesSupported,
              "post-balance m_choices must be <= max_candidates");

// Hierarchical comm-cost tiers for token-locality mode. rank_node_ids maps
// a (DP-collapsed) rank id to its node id; nullptr preserves the legacy
// binary same-rank(0)/remote(1) cost (callers then pass tiers 0/1/1). Tier
// values are small ordinals; combined with the fixed lexicographic
// separation scale on the Python side, a lower tier always beats a higher
// tier and the gating score only breaks ties within a tier.
struct LaserTokenTierParams {
    const int* rank_node_ids;
    float tier_local;
    float tier_intra;
    float tier_inter;
};

__device__ __forceinline__ float laser_token_locality_cost(
    const int expert_rank,
    const int token_owner_rank,
    const int token_node,
    const LaserTokenTierParams& tiers) {
    if (expert_rank == token_owner_rank) {
        return tiers.tier_local;
    }
    if (tiers.rank_node_ids != nullptr &&
        tiers.rank_node_ids[expert_rank] == token_node) {
        return tiers.tier_intra;
    }
    return tiers.tier_inter;
}

// Per-row node id of the token's owner rank (-1 when unavailable, which
// can never equal a real node id so remote experts fall to tier_inter).
__device__ __forceinline__ int laser_token_node(
    const int token_owner_rank, const LaserTokenTierParams& tiers) {
    return (tiers.rank_node_ids != nullptr && token_owner_rank >= 0)
               ? tiers.rank_node_ids[token_owner_rank]
               : -1;
}

// Priority class for the locality-stratified C-to-M cut, added onto the
// subsample noise. Every candidate reaching this point already cleared the
// t_fix threshold, so preferring the token's own node spends no accuracy
// budget; the default uniform cut just discards the locality information.
// Noise is in [0, 1), so integer class offsets order the classes strictly and
// the noise only breaks ties inside a class. The baseline top-k sits highest
// so the cut can never evict the accuracy anchor.
// Locality class for the pool cut, on the two paths that reach it.
//
// With per-token locality each token carries its own owner rank, so the class
// is owner-relative. Without it -- DeepEP and any backend that is not
// allgather_reducescatter -- every token on this rank is owned BY this rank,
// so the class is the same for all of them and is already tabulated in
// locality_costs: this rank's view of every expert, 0 local / 1 intra-node /
// 2 inter-node under node tiers (0/1 under the binary cost). That is the very
// vector the assignment cost uses on that path, so the pool then prefers
// exactly what the selector is about to prefer. Returning 0 here instead --
// as this did before -- left the cut uniformly random while freezing still
// pinned the strongest slots, which is strictly worse than not freezing at
// all: fewer slots free to move and no locality in what they could move to.
__device__ __forceinline__ float laser_locality_class_bonus(
    const int expert,
    const int* __restrict__ expert_locality_ranks,
    const float* __restrict__ locality_costs,
    const int token_owner_rank,
    const int token_node,
    const LaserTokenTierParams& tiers,
    const bool use_token_locality) {
    if (!use_token_locality) {
        // Ordinal tiers; LaserConfig warns when they are not small ordinals.
        const float cost = locality_costs[expert];
        if (cost <= 0.0f) {
            return 2.0f;
        }
        return cost <= 1.0f ? 1.0f : 0.0f;
    }
    const int rank = expert_locality_ranks[expert];
    if (rank == token_owner_rank) {
        return 2.0f;
    }
    if (tiers.rank_node_ids != nullptr && token_node >= 0 &&
        tiers.rank_node_ids[rank] == token_node) {
        return 1.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ float laser_stratify_bonus(
    const int expert,
    const int* __restrict__ baseline_idx,
    const int top_k,
    const int* __restrict__ expert_locality_ranks,
    const float* __restrict__ locality_costs,
    const int token_owner_rank,
    const int token_node,
    const LaserTokenTierParams& tiers,
    const bool use_token_locality) {
    for (int i = 0; i < top_k; ++i) {
        if (baseline_idx[i] == expert) {
            return 3.0f;
        }
    }
    return laser_locality_class_bonus(
        expert, expert_locality_ranks, locality_costs, token_owner_rank,
        token_node, tiers, use_token_locality);
}

// Warp-path pool bonus, added onto the C-to-M subsample noise. The
// wide warp path extracts candidates in probability-descending order, so
// candidate position c_idx < top_k IS the baseline top-k membership test and
// c_idx < freeze_top_slots is a frozen slot. Noise lies in [0, 1), so integer
// class offsets order the classes strictly. Frozen candidates get an offset
// above every other class: a frozen slot that the M-cut had evicted could not
// be honoured later.
__device__ __forceinline__ float laser_warp_pool_bonus(
    const int c_idx,
    const int expert,
    const int top_k,
    const int freeze_top_slots,
    const bool stratified_pool,
    const int* __restrict__ expert_locality_ranks,
    const float* __restrict__ locality_costs,
    const int token_owner_rank,
    const int token_node,
    const LaserTokenTierParams& tiers,
    const bool use_token_locality) {
    if (c_idx < freeze_top_slots) {
        return 8.0f;
    }
    if (!stratified_pool) {
        return 0.0f;
    }
    if (c_idx < top_k) {
        return 3.0f;
    }
    return laser_locality_class_bonus(
        expert, expert_locality_ranks, locality_costs, token_owner_rank,
        token_node, tiers, use_token_locality);
}

// Two register-resident words cover the practical EP/DP locality domain while
// keeping the per-row state small enough for the warp-specialized hot path.
// The public op rejects fan-out mode above 128 ranks.
struct LaserFanoutState {
    uint64_t ranks_lo;
    uint64_t ranks_hi;
};

__device__ __forceinline__ bool laser_fanout_rank_selected(
    const LaserFanoutState& state, const int rank) {
    if (rank < 0 || rank >= 128) {
        return false;
    }
    const uint64_t bit = 1ULL << (rank & 63);
    return rank < 64 ? (state.ranks_lo & bit) != 0
                     : (state.ranks_hi & bit) != 0;
}

__device__ __forceinline__ void laser_fanout_mark_rank(
    LaserFanoutState& state, const int rank) {
    if (rank < 0 || rank >= 128) {
        return;
    }
    const uint64_t bit = 1ULL << (rank & 63);
    if (rank < 64) {
        state.ranks_lo |= bit;
    } else {
        state.ranks_hi |= bit;
    }
}

__device__ __forceinline__ bool laser_fanout_opens_remote_peer(
    const int expert_rank,
    const int source_rank,
    const LaserFanoutState& state) {
    return expert_rank != source_rank &&
           !laser_fanout_rank_selected(state, expert_rank);
}

__device__ __forceinline__ uint32_t laser_mix32(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<uint32_t>(x);
}

__device__ __forceinline__ float laser_generated_subsample_noise(
    uint64_t seed,
    int row,
    int candidate_pos) {
    uint64_t x = seed;
    // The row term must be diffused multiplicatively before mixing: the
    // device-counter seed is itself row-affine (seed = counter + row_slot
    // + golden), so a plain additive-shift XOR cancels against it (row 0 of
    // a fresh counter hashed to x == 0 for EVERY row, making the m-subset
    // eviction pattern identical across a whole launch instead of iid).
    x ^= (static_cast<uint64_t>(row) + 0x9e3779b97f4a7c15ULL)
         * 0xff51afd7ed558ccdULL;
    x ^= (static_cast<uint64_t>(candidate_pos) + 0xbf58476d1ce4e5b9ULL)
         * 0x94d049bb133111ebULL;
    const uint32_t bits = laser_mix32(x) >> 8;
    return static_cast<float>(bits) * 0x1.0p-24f;
}

// Select noise for random-mode candidate-pool construction, drawn from the
// same per-row seed as the subsample noise but through a different diffusion
// constant, so the two streams are independent. Generating it in-kernel
// removes the dense [num_rows, num_experts] select-noise tensor -- and with
// it the per-layer uniform_() fill and the TP/DP broadcast the host would
// otherwise need to keep ranks agreeing on the same pool. It also carries 24
// mantissa bits instead of the bf16 gating dtype's 8, which removes the
// frequent exact ties bf16 noise produces at 128 experts.
__device__ __forceinline__ float laser_generated_select_noise(
    uint64_t seed,
    int row,
    int expert) {
    uint64_t x = seed ^ 0xd6e8feb86659fd93ULL;
    x ^= (static_cast<uint64_t>(row) + 0x9e3779b97f4a7c15ULL)
         * 0xff51afd7ed558ccdULL;
    x ^= (static_cast<uint64_t>(expert) + 0xc2b2ae3d27d4eb4fULL)
         * 0x165667b19e3779f9ULL;
    const uint32_t bits = laser_mix32(x) >> 8;
    return static_cast<float>(bits) * 0x1.0p-24f;
}

template <typename InputType>
__device__ __forceinline__ unsigned long long* laser_seed_counter_ptr(
    const InputType* ptr) {
    return reinterpret_cast<unsigned long long*>(
        const_cast<InputType*>(ptr));
}

__device__ __forceinline__ float laser_sigmoid_accurate(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Adjacent-pair argmax reduction tree over N register-resident values.
// Pairing (2i, 2i+1) and keeping the left element on ties matches a serial
// ascending scan with a strict > compare (lowest index wins ties) while
// shortening the dependency chain from N to ceil(log2 N) compares.
template <int N>
__device__ __forceinline__ void laser_argmax_tree(
    const float* vals, float& best_val, int& best_pos) {
    float v[N];
    int p[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = vals[i];
        p[i] = i;
    }
#pragma unroll
    for (int width = N; width > 1; width = (width + 1) / 2) {
#pragma unroll
        for (int i = 0; i < width / 2; ++i) {
            const bool take_hi = v[2 * i + 1] > v[2 * i];
            v[i] = take_hi ? v[2 * i + 1] : v[2 * i];
            p[i] = take_hi ? p[2 * i + 1] : p[2 * i];
        }
        if (width % 2) {
            v[width / 2] = v[width - 1];
            p[width / 2] = p[width - 1];
        }
    }
    best_val = v[0];
    best_pos = p[0];
}

// Same reduction carrying one payload value per element.
template <int N>
__device__ __forceinline__ void laser_argmax_tree_payload(
    const float* vals, const float* payload,
    float& best_val, float& best_payload, int& best_pos) {
    float v[N];
    float q[N];
    int p[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = vals[i];
        q[i] = payload[i];
        p[i] = i;
    }
#pragma unroll
    for (int width = N; width > 1; width = (width + 1) / 2) {
#pragma unroll
        for (int i = 0; i < width / 2; ++i) {
            const bool take_hi = v[2 * i + 1] > v[2 * i];
            v[i] = take_hi ? v[2 * i + 1] : v[2 * i];
            q[i] = take_hi ? q[2 * i + 1] : q[2 * i];
            p[i] = take_hi ? p[2 * i + 1] : p[2 * i];
        }
        if (width % 2) {
            v[width / 2] = v[width - 1];
            q[width / 2] = q[width - 1];
            p[width / 2] = p[width - 1];
        }
    }
    best_val = v[0];
    best_payload = q[0];
    best_pos = p[0];
}

// Vectorized row load into float row_chunk.
template <int VPT, int ELTS_PER_LDG, int LDG_PER_THREAD, int THREADS_PER_ROW, typename InputType>
__device__ __forceinline__ void load_row_chunk(const InputType* thread_read_ptr, float* row_chunk) {
    if constexpr (std::is_same_v<InputType, float>) {
        using VecType = AlignedArray<float, ELTS_PER_LDG>;
        VecType* row_chunk_vec_ptr = reinterpret_cast<VecType*>(row_chunk);
        const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
        for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
            row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];
        }
    } else if constexpr (std::is_same_v<InputType, __nv_bfloat16>) {
        if constexpr (ELTS_PER_LDG >= 2) {
            using VecType = AlignedArray<__nv_bfloat16, ELTS_PER_LDG>;
            float2* row_chunk_f2 = reinterpret_cast<float2*>(row_chunk);
            const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                VecType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
                int base_idx_f2 = ii * ELTS_PER_LDG / 2;
#pragma unroll
                for (int jj = 0; jj < ELTS_PER_LDG / 2; ++jj) {
                    row_chunk_f2[base_idx_f2 + jj] = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(vec.data + jj * 2)
                    );
                }
            }
        } else { // ELTS_PER_LDG == 1
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                const __nv_bfloat16* scalar_ptr = thread_read_ptr + ii * THREADS_PER_ROW;
                row_chunk[ii] = __bfloat162float(*scalar_ptr);
            }
        }
    } else if constexpr (std::is_same_v<InputType, __half>) {
        if constexpr (ELTS_PER_LDG >= 2) {
            using VecType = AlignedArray<__half, ELTS_PER_LDG>;
            float2* row_chunk_f2 = reinterpret_cast<float2*>(row_chunk);
            const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                VecType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
                int base_idx_f2 = ii * ELTS_PER_LDG / 2;
#pragma unroll
                for (int jj = 0; jj < ELTS_PER_LDG / 2; ++jj) {
                    row_chunk_f2[base_idx_f2 + jj] = __half22float2(
                        *reinterpret_cast<const __half2*>(vec.data + jj * 2)
                    );
                }
            }
        } else { // ELTS_PER_LDG == 1
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                const __half* scalar_ptr = thread_read_ptr + ii * THREADS_PER_ROW;
                row_chunk[ii] = __half2float(*scalar_ptr);
            }
        }
    }
}

// Warp-level optimized LASER routing kernel. WARP_MAX_* keep the established
// C/M<=16 instantiations resource-identical while allowing a separately
// dispatched C/M<=32 serving specialization. The latter is only instantiated
// for the compile-time comm-only epsilon=1 fast branch, so the larger arrays do
// not inflate the general routing path.
template <
    bool COMM_ONLY,
    bool EPSILON_HIGH_IS_ONE,
    int VPT,
    int NUM_EXPERTS,
    int WARPS_PER_CTA,
    int BYTES_PER_LDG,
    int WARP_SIZE_PARAM,
    int WARP_MAX_CANDIDATES,
    int WARP_MAX_M_CHOICES,
    bool FAST_COMM_ONLY_EPS_ONE_ONLY,
    typename IndType,
    typename InputType = float>
__launch_bounds__(
    WARPS_PER_CTA * WARP_SIZE_PARAM,
    WARP_MAX_CANDIDATES <= kMaxCandidatesSupported ? 12 : 6) __global__
    void laserRoutingSoftmax(
        const InputType* __restrict__ input,
        const InputType* __restrict__ select_noise,
        const InputType* __restrict__ subsample_noise,
        const float* __restrict__ loads,
        const float* __restrict__ locality_costs,
        const int* __restrict__ expert_locality_ranks,
        const int* __restrict__ token_owner_ranks,
        float* __restrict__ output,
        IndType* __restrict__ indices,
        float* __restrict__ counts,
        const int num_rows,
        const int top_k,
        const int max_candidates,
        const int m_choices,
        const float epsilon_high,
        const float t_fix,
        const float load_scale_factor,
        const float locality_penalty_scale,
        const bool is_random_mode,
        const bool use_token_locality,
        const bool minimize_fanout,
        const int fanout_source_rank,
        const LaserTokenTierParams token_tiers,
        const bool t_fix_use_topk_ref,
        const bool subsample_noise_is_compact,
        const bool subsample_noise_is_generated,
        const bool subsample_noise_is_device_counter,
        const uint64_t subsample_seed,
        const int scoring_func,
        const int freeze_top_slots,
        const bool stratified_pool,
        const bool deterministic_pool_cut)
{
    static_assert(std::is_same_v<InputType, float> || std::is_same_v<InputType, __nv_bfloat16> ||
                      std::is_same_v<InputType, __half>,
                  "InputType must be float, __nv_bfloat16, or __half");

    static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG), "BYTES_PER_LDG must be power of 2");
    static_assert(BYTES_PER_LDG <= 16, "BYTES_PER_LDG must be leq 16");
    static_assert(WARP_MAX_CANDIDATES <= 32,
                  "the warp candidate-selection mask supports at most 32");
    static_assert(WARP_MAX_M_CHOICES <= WARP_MAX_CANDIDATES,
                  "warp m_choices must be <= max_candidates");
    static_assert(VPT <= 32,
                  "the per-lane expert subset mask supports at most 32");
    static_assert(
        !FAST_COMM_ONLY_EPS_ONE_ONLY ||
            (COMM_ONLY && EPSILON_HIGH_IS_ONE),
        "fast-only specialization requires comm-only epsilon=1");

    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputType);
    static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

    if constexpr (std::is_same_v<InputType, __nv_bfloat16> || std::is_same_v<InputType, __half>) {
        static_assert(ELTS_PER_LDG == 1 || ELTS_PER_LDG % 2 == 0,
            "ELTS_PER_LDG must be 1 or even for 16-bit conversion");
    }

    static_assert(VPT % ELTS_PER_LDG == 0, "VPT must be multiple of ELTS_PER_LDG");
    static_assert(WARP_SIZE_PARAM % THREADS_PER_ROW == 0, "THREADS_PER_ROW must divide warp size");
    static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW), "THREADS_PER_ROW must be power of 2");
    static_assert(THREADS_PER_ROW <= WARP_SIZE_PARAM, "THREADS_PER_ROW can be at most warp size");

    static constexpr int ELTS_PER_WARP = WARP_SIZE_PARAM * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;
    using LocalIndexType =
        std::conditional_t<(NUM_EXPERTS <= 128), int8_t, int16_t>;

    static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0, "ELTS_PER_WARP must be divisible by ELTS_PER_ROW");

    const int cta_base_row = blockIdx.x * ROWS_PER_CTA;
    const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;
    const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
    const int thread_row = warp_base_row + thread_row_in_warp;
    const bool row_valid = thread_row < num_rows;
    const int safe_thread_row = row_valid ? thread_row : 0;

    const int thread_group_idx = threadIdx.x % THREADS_PER_ROW;
    const InputType* thread_row_ptr = input + safe_thread_row * ELTS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const InputType* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;
    unsigned long long generated_row_seed =
        static_cast<unsigned long long>(subsample_seed);
    __shared__ unsigned long long generated_cta_seed_base;
    if (subsample_noise_is_generated && subsample_noise_is_device_counter) {
        const int row_slot =
            threadIdx.y * ROWS_PER_WARP + thread_row_in_warp;
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            const int rows_left = num_rows - cta_base_row;
            const int rows_to_reserve =
                rows_left >= ROWS_PER_CTA ? ROWS_PER_CTA
                                          : max(rows_left, 0);
            generated_cta_seed_base =
                atomicAdd(
                    laser_seed_counter_ptr(subsample_noise),
                    static_cast<unsigned long long>(rows_to_reserve)) +
                0x9e3779b97f4a7c15ULL;
        }
        __syncthreads();
        generated_row_seed =
            row_valid
                ? generated_cta_seed_base +
                      static_cast<unsigned long long>(row_slot)
                : 0ULL;
    }

    float row_probs[VPT];
    load_row_chunk<VPT, ELTS_PER_LDG, LDG_PER_THREAD, THREADS_PER_ROW, InputType>(thread_read_ptr, row_probs);

    if (scoring_func == kLaserScoringSigmoid) {
#pragma unroll
        for (int ii = 0; ii < VPT; ++ii) {
            row_probs[ii] = laser_sigmoid_accurate(row_probs[ii]);
        }
    } else {
        float thread_max = row_probs[0];
#pragma unroll
        for (int ii = 1; ii < VPT; ++ii) {
            thread_max = max(thread_max, row_probs[ii]);
        }
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            thread_max = max(thread_max, VLLM_SHFL_XOR_SYNC_WIDTH(thread_max, mask, THREADS_PER_ROW));
        }

        float row_sum = 0.0f;
#pragma unroll
        for (int ii = 0; ii < VPT; ++ii) {
            row_probs[ii] = expf(row_probs[ii] - thread_max);
            row_sum += row_probs[ii];
        }
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            row_sum += VLLM_SHFL_XOR_SYNC_WIDTH(row_sum, mask, THREADS_PER_ROW);
        }

        const float reciprocal_row_sum = 1.f / row_sum;
#pragma unroll
        for (int ii = 0; ii < VPT; ++ii) {
            row_probs[ii] = row_probs[ii] * reciprocal_row_sum;
        }
    }

    if constexpr (COMM_ONLY && EPSILON_HIGH_IS_ONE) {
        // The wide host dispatch guarantees non-random mode and top_k <
        // NUM_EXPERTS. Making that guarantee a template property lets the
        // compiler discard the large general-routing branch from C/M<=32
        // instantiations before assigning registers.
        if (FAST_COMM_ONLY_EPS_ONE_ONLY ||
            (!is_random_mode && top_k < NUM_EXPERTS)) {
            float row_work[VPT];
#pragma unroll
            for (int ii = 0; ii < VPT; ++ii) {
                row_work[ii] = row_probs[ii];
            }

            LocalIndexType candidate_idx[WARP_MAX_CANDIDATES];
            const int fast_start_col = first_elt_read_by_thread;
            static constexpr int FAST_COLS_PER_GROUP_LDG =
                ELTS_PER_LDG * THREADS_PER_ROW;

            // A thread's expert columns are fixed by its lane, so the owner
            // ranks for them are loop-invariant. The scoring pass and the
            // per-slot fan-out pass both used to re-gather them from global
            // memory for every slot: top_k * VPT scattered loads per row.
            int thread_expert_ranks[VPT];
            if (use_token_locality || minimize_fanout) {
#pragma unroll
                for (int ldg = 0, col = fast_start_col; ldg < LDG_PER_THREAD;
                     ++ldg, col += FAST_COLS_PER_GROUP_LDG) {
#pragma unroll
                    for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                        thread_expert_ranks[ldg * ELTS_PER_LDG + ii] =
                            expert_locality_ranks[col + ii];
                    }
                }
            }
            // t_fix anchor: extraction is score-descending, so index
            // top_k-1 is s(k); index 0 is s(1). The first top_k
            // extractions bypass the threshold, so it is always set
            // before its first use.
            const int threshold_ref = t_fix_use_topk_ref ? top_k - 1 : 0;
            float threshold = kNegInf;
            int candidate_count = 0;
            // Built during extraction: bits of the first m_choices kept
            // candidates on their owner lanes. This IS the use-all subset
            // mask; the subsample branch rebuilds its own mask instead.
            uint32_t subset_local_mask = 0u;

#pragma unroll 1
            for (int c_idx = 0; c_idx < max_candidates; ++c_idx) {
                float max_val;
                int local_win;
                laser_argmax_tree<VPT>(row_work, max_val, local_win);
                int expert = fast_start_col +
                             (local_win / ELTS_PER_LDG) *
                                 FAST_COLS_PER_GROUP_LDG +
                             (local_win % ELTS_PER_LDG);
#pragma unroll
                for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
                    float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(
                        max_val, mask, THREADS_PER_ROW);
                    int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(
                        expert, mask, THREADS_PER_ROW);
                    if (other_max > max_val ||
                        (other_max == max_val && other_expert < expert)) {
                        max_val = other_max;
                        expert = other_expert;
                    }
                }

                const bool has_candidate = max_val > kNegInf * 0.5f;
                if (c_idx == threshold_ref) {
                    threshold = max_val * t_fix;
                }
                const bool keep_candidate =
                    has_candidate && (c_idx < top_k || max_val >= threshold);
                candidate_idx[c_idx] = keep_candidate ? expert : -1;
                if (keep_candidate) {
                    candidate_count += 1;
                }
                // The fast branch is only entered in non-random mode, so
                // extraction is probability-descending on every
                // instantiation. Once a post-top-k candidate misses t_fix,
                // every remaining candidate misses too. The serving traces
                // typically hit this well before C=32.
                if (c_idx >= top_k && !keep_candidate) {
                    break;
                }
                if (has_candidate) {
                    const int ldg_group_for_expert =
                        expert / FAST_COLS_PER_GROUP_LDG;
                    const int thread_owner =
                        (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
                    if (thread_group_idx == thread_owner) {
                        const int local_idx =
                            ldg_group_for_expert * ELTS_PER_LDG +
                            expert % ELTS_PER_LDG;
                        if (keep_candidate && c_idx < m_choices) {
                            subset_local_mask |= (1u << local_idx);
                        }
                        if (c_idx + 1 < max_candidates) {
                            row_work[local_idx] = kNegInf;
                        }
                    }
                }
                // Threshold-known shortcut. threshold_ref < top_k, so after
                // the top_k baseline rounds the t_fix threshold is final and
                // eligibility is a register predicate on the untouched
                // row_work entries (still holding raw probabilities; the
                // baseline winners were just cleared above). One butterfly
                // count decides use-all: when baseline + eligible fit in
                // m_choices, the remaining extraction rounds and the C-to-M
                // cut would keep exactly the eligibility set, so build the
                // subset mask directly and skip them. Bit-identical to the
                // full loop for this case. Narrow instantiations only: on
                // the wide (C<=32) specialization the measured effect was a
                // consistent ~3% regression (register pressure) while the
                // early break above already bounds its extraction at the
                // served t_fix >= 0.3 pool widths.
                if constexpr (WARP_MAX_CANDIDATES <= kMaxCandidatesSupported) {
                if (c_idx == top_k - 1 && top_k < max_candidates) {
                    int eligible_extra = 0;
#pragma unroll
                    for (int ii = 0; ii < VPT; ++ii) {
                        if (row_work[ii] > kNegInf * 0.5f &&
                            row_work[ii] >= threshold) {
                            eligible_extra += 1;
                        }
                    }
#pragma unroll
                    for (int off = THREADS_PER_ROW / 2; off > 0; off >>= 1) {
                        eligible_extra += VLLM_SHFL_XOR_SYNC_WIDTH(
                            eligible_extra, off, THREADS_PER_ROW);
                    }
                    if (top_k + eligible_extra <= m_choices) {
                        candidate_count = top_k + eligible_extra;
#pragma unroll
                        for (int ii = 0; ii < VPT; ++ii) {
                            if (row_work[ii] > kNegInf * 0.5f &&
                                row_work[ii] >= threshold) {
                                subset_local_mask |= (1u << ii);
                            }
                        }
                        break;
                    }
                }
                }
            }

            const int token_owner_rank =
                (row_valid && use_token_locality)
                    ? token_owner_ranks[safe_thread_row]
                    : -1;
            const int token_node =
                use_token_locality
                    ? laser_token_node(token_owner_rank, token_tiers)
                    : -1;
            const bool use_all_candidates =
                m_choices >= max_candidates || candidate_count <= m_choices;
            if (!use_all_candidates) {
                subset_local_mask = 0u;
                // Extraction in the fast branch is probability-descending
                // and the keep rule is monotone (baseline prefix, then a
                // fixed threshold), so kept candidates always form a dense
                // prefix of length candidate_count on every instantiation.
                const int candidate_scan_count = candidate_count;
                // Warp-parallel C-to-M selection, mirroring the shape the
                // post-balance pool kernel already uses. The old form kept a
                // WARP_MAX_CANDIDATES-wide score array in every lane and had
                // each lane redundantly scan all of it once per round, so the
                // work was O(rounds * C) per lane. Here lane L owns candidates
                // L, L + THREADS_PER_ROW, ... so a round costs
                // O(C / THREADS_PER_ROW) compares plus one butterfly, and the
                // C-wide array is gone.
                static constexpr int CANDS_PER_LANE =
                    (WARP_MAX_CANDIDATES + THREADS_PER_ROW - 1) /
                    THREADS_PER_ROW;
                float my_score[CANDS_PER_LANE];
                int my_pos[CANDS_PER_LANE];
                const int sub_row_stride =
                    subsample_noise_is_compact ? max_candidates : ELTS_PER_ROW;
                const InputType* sub_row_ptr =
                    subsample_noise + safe_thread_row * sub_row_stride;
#pragma unroll
                for (int j = 0; j < CANDS_PER_LANE; ++j) {
                    const int c_idx = thread_group_idx + j * THREADS_PER_ROW;
                    my_pos[j] = c_idx;
                    float value = kNegInf;
                    if (c_idx < candidate_scan_count) {
                        const int idx = candidate_idx[c_idx];
                        if (idx >= 0) {
                            // Deterministic mode replaces the subsample noise
                            // with a positional key in (0, 1): candidates are
                            // extracted probability-descending, so inside a
                            // pool class the cut keeps the strongest experts
                            // instead of a random subset, and the routing
                            // becomes bit-reproducible given the logits.
                            value = deterministic_pool_cut
                                        ? static_cast<float>(
                                              max_candidates - c_idx) /
                                              static_cast<float>(
                                                  max_candidates + 1)
                                    : subsample_noise_is_generated
                                        ? laser_generated_subsample_noise(
                                              generated_row_seed,
                                              safe_thread_row, c_idx)
                                        : toFloat(sub_row_ptr[
                                              subsample_noise_is_compact
                                                  ? c_idx
                                                  : idx]);
                            value += laser_warp_pool_bonus(
                                c_idx, idx, top_k, freeze_top_slots,
                                stratified_pool, expert_locality_ranks,
                                locality_costs, token_owner_rank, token_node,
                                token_tiers, use_token_locality);
                        }
                    }
                    my_score[j] = value;
                }

                // Keeping M of C by repeated argmax costs M rounds. When M is
                // more than half of C -- which a loosened t_fix makes the norm,
                // e.g. 22 of 32 -- dropping the weakest C - M is the same
                // subset in a third of the rounds. The fast pool is a
                // contiguous valid prefix (extraction is score-descending and
                // the threshold monotonic), so a survivor scan is exact there.
                const int evict_count = candidate_scan_count - m_choices;
                const bool evict_is_cheaper =
                    evict_count > 0 && evict_count < m_choices;
                const int rounds = evict_is_cheaper ? evict_count : m_choices;
                uint32_t taken_mask = 0u;
#pragma unroll 1
                for (int r = 0; r < rounds; ++r) {
                    float best = evict_is_cheaper ? kPosInf : kNegInf;
                    int best_pos = -1;
#pragma unroll
                    for (int j = 0; j < CANDS_PER_LANE; ++j) {
                        const int c_idx = my_pos[j];
                        if (c_idx >= candidate_scan_count ||
                            ((taken_mask >> c_idx) & 1u) != 0u) {
                            continue;
                        }
                        const float value = my_score[j];
                        if (evict_is_cheaper) {
                            // Selecting top-M keeps the lowest index on a tie,
                            // so eviction drops the highest index on a tie.
                            if (best_pos < 0 || value < best ||
                                (value == best && c_idx > best_pos)) {
                                best = value;
                                best_pos = c_idx;
                            }
                        } else if (value > kNegInf * 0.5f &&
                                   (best_pos < 0 || value > best ||
                                    (value == best && c_idx < best_pos))) {
                            best = value;
                            best_pos = c_idx;
                        }
                    }
#pragma unroll
                    for (int off = THREADS_PER_ROW / 2; off > 0; off >>= 1) {
                        const float other = VLLM_SHFL_XOR_SYNC_WIDTH(
                            best, off, THREADS_PER_ROW);
                        const int other_pos = VLLM_SHFL_XOR_SYNC_WIDTH(
                            best_pos, off, THREADS_PER_ROW);
                        if (other_pos < 0) {
                            continue;
                        }
                        const bool other_wins =
                            best_pos < 0 ||
                            (evict_is_cheaper
                                 ? (other < best ||
                                    (other == best && other_pos > best_pos))
                                 : (other > best ||
                                    (other == best && other_pos < best_pos)));
                        if (other_wins) {
                            best = other;
                            best_pos = other_pos;
                        }
                    }
                    if (best_pos < 0) {
                        break;
                    }
                    taken_mask |= (1u << best_pos);
                    if (!evict_is_cheaper) {
                        const int idx = candidate_idx[best_pos];
                        const int owner_thread =
                            (idx / ELTS_PER_LDG) % THREADS_PER_ROW;
                        if (thread_group_idx == owner_thread) {
                            subset_local_mask |=
                                (1u << ((idx / FAST_COLS_PER_GROUP_LDG) *
                                            ELTS_PER_LDG +
                                        (idx % ELTS_PER_LDG)));
                        }
                    }
                }
                if (evict_is_cheaper) {
                    // Survivors are everything the eviction rounds left.
#pragma unroll
                    for (int c_idx = 0; c_idx < WARP_MAX_CANDIDATES; ++c_idx) {
                        if (c_idx >= candidate_scan_count) {
                            break;
                        }
                        if (((taken_mask >> c_idx) & 1u) != 0u) {
                            continue;
                        }
                        const int idx = candidate_idx[c_idx];
                        if (idx < 0) {
                            continue;
                        }
                        const int owner_thread =
                            (idx / ELTS_PER_LDG) % THREADS_PER_ROW;
                        if (thread_group_idx == owner_thread) {
                            subset_local_mask |=
                                (1u << ((idx / FAST_COLS_PER_GROUP_LDG) *
                                            ELTS_PER_LDG +
                                        (idx % ELTS_PER_LDG)));
                        }
                    }
                }
            }

            // Sort key for the surviving subset: score minus locality cost.
            // Restored after the C-to-M rewrite above; deleting it silently
            // left row_work holding raw probabilities.
            if (use_token_locality) {
#pragma unroll
                for (int ldg = 0, col = fast_start_col; ldg < LDG_PER_THREAD;
                     ++ldg, col += FAST_COLS_PER_GROUP_LDG) {
#pragma unroll
                    for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                        const int local_idx = ldg * ELTS_PER_LDG + ii;
                        const bool in_subset =
                            ((subset_local_mask >> local_idx) & 1u) != 0u;
                        float val = kNegInf;
                        if (in_subset) {
                            const float locality_cost =
                                laser_token_locality_cost(
                                    thread_expert_ranks[local_idx],
                                    token_owner_rank, token_node,
                                    token_tiers);
                            val = row_probs[local_idx] -
                                  locality_cost * locality_penalty_scale;
                        }
                        row_work[local_idx] = val;
                    }
                }
            } else {
#pragma unroll
                for (int ldg = 0, col = fast_start_col; ldg < LDG_PER_THREAD;
                     ++ldg, col += FAST_COLS_PER_GROUP_LDG) {
#pragma unroll
                    for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                        const int local_idx = ldg * ELTS_PER_LDG + ii;
                        const bool in_subset =
                            ((subset_local_mask >> local_idx) & 1u) != 0u;
                        float val = kNegInf;
                        if (in_subset) {
                            val = row_probs[local_idx] -
                                  locality_costs[col + ii] *
                                      locality_penalty_scale;
                        }
                        row_work[local_idx] = val;
                    }
                }
            }

            if (freeze_top_slots > 0) {
                // Bias the frozen baseline experts so they win the first
                // argmax rounds in baseline order. Walking the frozen slots
                // (at most top_k) beats testing every local expert against
                // every frozen slot, and the payload weight still comes from
                // row_probs, which is never biased.
                constexpr float kFreezeStep = 64.0f;
#pragma unroll
                for (int f = 0; f < kMaxTopKSupported; ++f) {
                    if (f >= freeze_top_slots) {
                        break;
                    }
                    const int frozen = candidate_idx[f];
                    if (frozen < 0) {
                        continue;
                    }
                    const int owner_thread =
                        (frozen / ELTS_PER_LDG) % THREADS_PER_ROW;
                    if (thread_group_idx != owner_thread) {
                        continue;
                    }
                    const int local_idx =
                        (frozen / FAST_COLS_PER_GROUP_LDG) * ELTS_PER_LDG +
                        (frozen % ELTS_PER_LDG);
                    row_work[local_idx] +=
                        kFreezeStep * static_cast<float>(freeze_top_slots - f);
                }
            }

            float* out_w_row = output + safe_thread_row * top_k;
            IndType* out_i_row = indices + safe_thread_row * top_k;
            const int fanout_token_source_rank =
                use_token_locality ? token_owner_rank : fanout_source_rank;
            LaserFanoutState fanout_state{0ULL, 0ULL};
#pragma unroll 1
            for (int k_idx = 0; k_idx < top_k; ++k_idx) {
                float max_val;
                float picked_prob;
                int local_win;
                laser_argmax_tree_payload<VPT>(
                    row_work, row_probs, max_val, picked_prob, local_win);
                int expert = fast_start_col +
                             (local_win / ELTS_PER_LDG) *
                                 FAST_COLS_PER_GROUP_LDG +
                             (local_win % ELTS_PER_LDG);
#pragma unroll
                for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
                    float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(
                        max_val, mask, THREADS_PER_ROW);
                    int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(
                        expert, mask, THREADS_PER_ROW);
                    float other_prob = VLLM_SHFL_XOR_SYNC_WIDTH(
                        picked_prob, mask, THREADS_PER_ROW);
                    if (other_max > max_val ||
                        (other_max == max_val && other_expert < expert)) {
                        max_val = other_max;
                        expert = other_expert;
                        picked_prob = other_prob;
                    }
                }

                const int picked_rank =
                    minimize_fanout ? expert_locality_ranks[expert] : -1;
                const bool opened_remote_peer =
                    minimize_fanout && k_idx > 0 &&
                    laser_fanout_opens_remote_peer(
                        picked_rank, fanout_token_source_rank, fanout_state);
                if (minimize_fanout) {
                    laser_fanout_mark_rank(fanout_state, picked_rank);
                }

                // The argmax tree always returns a non-negative index and
                // the subset holds at least top_k valid experts here, so no
                // fallback is needed for finite inputs.
                if (row_valid && thread_group_idx == 0) {
                    out_w_row[k_idx] = picked_prob;
                    out_i_row[k_idx] = static_cast<IndType>(expert);
                }

                if (k_idx + 1 < top_k) {
                    const int ldg_group_for_expert =
                        expert / FAST_COLS_PER_GROUP_LDG;
                    const int thread_to_clear_in_group =
                        (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
                    if (thread_group_idx == thread_to_clear_in_group) {
                        const int offset_for_expert = expert % ELTS_PER_LDG;
                        row_work[ldg_group_for_expert * ELTS_PER_LDG +
                                 offset_for_expert] = kNegInf;
                    }

                    if (minimize_fanout) {
                        // After slot 0, charge every remaining candidate that
                        // would open a new remote peer. If a later slot pays
                        // that charge anyway, restore its rank-mates so the
                        // following slots can reuse the now-open peer.
#pragma unroll
                        for (int ldg = 0, col = fast_start_col;
                             ldg < LDG_PER_THREAD;
                             ++ldg, col += FAST_COLS_PER_GROUP_LDG) {
#pragma unroll
                            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                                const int local_idx =
                                    ldg * ELTS_PER_LDG + ii;
                                if (row_work[local_idx] <=
                                    kNegInf * 0.5f) {
                                    continue;
                                }
                                const int candidate_rank =
                                    thread_expert_ranks[local_idx];
                                if (k_idx == 0) {
                                    if (laser_fanout_opens_remote_peer(
                                            candidate_rank,
                                            fanout_token_source_rank,
                                            fanout_state)) {
                                        row_work[local_idx] -=
                                            locality_penalty_scale;
                                    }
                                } else if (opened_remote_peer &&
                                           candidate_rank == picked_rank) {
                                    row_work[local_idx] +=
                                        locality_penalty_scale;
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Baseline top-k on probabilities.
    float row_work[VPT];
#pragma unroll
    for (int ii = 0; ii < VPT; ++ii) {
        row_work[ii] = row_probs[ii];
    }

    LocalIndexType baseline_idx[kMaxTopKSupported];
    LocalIndexType baseline_safe_idx[kMaxTopKSupported];
    float baseline_val[kMaxTopKSupported];
    float topk_mass = 0.f;
    float baseline_max = kNegInf;

    const int start_col = first_elt_read_by_thread;
    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

#pragma unroll 1
    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
        float max_val = kNegInf;
        int expert = -1;
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                float val = row_work[ldg * ELTS_PER_LDG + ii];
                int idx = col + ii;
                if (val > max_val || (val == max_val && idx < expert)) {
                    max_val = val;
                    expert = idx;
                }
            }
        }
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(max_val, mask, THREADS_PER_ROW);
            int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(expert, mask, THREADS_PER_ROW);
            if (other_max > max_val || (other_max == max_val && other_expert < expert)) {
                max_val = other_max;
                expert = other_expert;
            }
        }

        baseline_idx[k_idx] = expert;
        baseline_safe_idx[k_idx] = expert;
        baseline_val[k_idx] = max_val;
        if (k_idx == 0) {
            baseline_max = max_val;
        }
        if constexpr (!EPSILON_HIGH_IS_ONE) {
            topk_mass += max_val;
        }

        if (k_idx + 1 < top_k) {
            if (expert >= 0) {
                const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
                const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
                if (thread_group_idx == thread_to_clear_in_group) {
                    const int offset_for_expert = expert % ELTS_PER_LDG;
                    row_work[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = kNegInf;
                }
            }
        }
    }

    bool needs_laser;
    if constexpr (EPSILON_HIGH_IS_ONE) {
        // With epsilon_high == 1, normalized top-k mass is below 1 unless
        // top-k covers every expert, so avoid accumulating it in this variant.
        needs_laser = top_k < NUM_EXPERTS;
    } else {
        needs_laser = topk_mass < epsilon_high;
    }

    float* out_w_row = output + safe_thread_row * top_k;
    IndType* out_i_row = indices + safe_thread_row * top_k;

    const bool row_needs_laser = needs_laser;
    if (!row_needs_laser && row_valid && thread_group_idx == 0) {
        for (int k_idx = 0; k_idx < top_k; ++k_idx) {
            const int raw_idx = baseline_idx[k_idx];
            const int idx = raw_idx >= 0 ? raw_idx : 0;
            const float val = raw_idx >= 0 ? baseline_val[k_idx] : 0.0f;
            out_w_row[k_idx] = val;
            out_i_row[k_idx] = static_cast<IndType>(idx);
            if constexpr (!COMM_ONLY) {
                if (idx >= 0) {
                    atomicAdd(counts + idx, 1.0f);
                }
            }
        }
    }

    // Other row groups in this warp may still need LASER and use full-mask
    // shuffles below. Keep every lane participating and suppress the LASER
    // write for non-LASER rows at the end.

    float row_loads[VPT];
    float row_locality_costs[VPT];
    // A thread's expert columns are fixed by its lane, so their owner ranks
    // are loop-invariant. The fan-out charge in the final selection used to
    // re-gather them from global memory for every element in every slot
    // round; cache them in registers like the fast branch does.
    int thread_expert_ranks[VPT];
    const int token_owner_rank =
        (row_valid && use_token_locality) ? token_owner_ranks[safe_thread_row] : -1;
    if (use_token_locality) {
        const int token_node = laser_token_node(token_owner_rank, token_tiers);
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
             ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                const int local_idx = ldg * ELTS_PER_LDG + ii;
                if constexpr (!COMM_ONLY) {
                    row_loads[local_idx] = loads[col + ii];
                }
                const int expert_rank = expert_locality_ranks[col + ii];
                thread_expert_ranks[local_idx] = expert_rank;
                row_locality_costs[local_idx] = laser_token_locality_cost(
                    expert_rank, token_owner_rank,
                    token_node, token_tiers);
            }
        }
    } else {
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
             ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                const int local_idx = ldg * ELTS_PER_LDG + ii;
                if constexpr (!COMM_ONLY) {
                    row_loads[local_idx] = loads[col + ii];
                }
                if (minimize_fanout) {
                    thread_expert_ranks[local_idx] =
                        expert_locality_ranks[col + ii];
                }
                row_locality_costs[local_idx] = locality_costs[col + ii];
            }
        }
    }

    uint32_t baseline_local_mask = 0u;
#pragma unroll 1
    for (int j = 0; j < top_k; ++j) {
        const int idx = baseline_idx[j];
        if (idx < 0) {
            continue;
        }
        const int owner_thread = (idx / ELTS_PER_LDG) % THREADS_PER_ROW;
        if (thread_group_idx == owner_thread) {
            const int ldg = idx / COLS_PER_GROUP_LDG;
            const int offset = idx % ELTS_PER_LDG;
            const int local_idx = ldg * ELTS_PER_LDG + offset;
            baseline_local_mask |= (1u << local_idx);
        }
    }

    const float threshold =
        (t_fix_use_topk_ref ? baseline_val[top_k - 1] : baseline_max) * t_fix;

    // Optional selection noise load (for random mode). A null select_noise
    // means "generate it": same per-row seed as the subsample stream, no
    // dense tensor to read.
    float row_sel[VPT];
    if (is_random_mode && select_noise == nullptr) {
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
             ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                row_sel[ldg * ELTS_PER_LDG + ii] =
                    laser_generated_select_noise(
                        generated_row_seed, safe_thread_row, col + ii);
            }
        }
    } else if (is_random_mode) {
        const InputType* sel_row_ptr = select_noise + safe_thread_row * ELTS_PER_ROW;
        const InputType* sel_thread_ptr = sel_row_ptr + first_elt_read_by_thread;
        load_row_chunk<VPT, ELTS_PER_LDG, LDG_PER_THREAD, THREADS_PER_ROW, InputType>(sel_thread_ptr, row_sel);
    } else {
#pragma unroll
        for (int ii = 0; ii < VPT; ++ii) {
            row_sel[ii] = row_probs[ii];
        }
    }

#pragma unroll
    for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
            const int local_idx = ldg * ELTS_PER_LDG + ii;
            float prob = row_probs[local_idx];
            const bool in_baseline =
                ((baseline_local_mask >> local_idx) & 1u) != 0u;
            const bool mask_T = (prob >= threshold) || in_baseline;
            const float sel_val = row_sel[local_idx];
            row_work[local_idx] = mask_T ? sel_val : kNegInf;
        }
    }

    LocalIndexType candidate_idx[WARP_MAX_CANDIDATES];
    LocalIndexType subset_idx[WARP_MAX_M_CHOICES];
#pragma unroll 1
    for (int c_idx = 0; c_idx < max_candidates; ++c_idx) {
        float max_val = kNegInf;
        int expert = -1;
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                float val = row_work[ldg * ELTS_PER_LDG + ii];
                int idx = col + ii;
                if (val > max_val || (val == max_val && idx < expert)) {
                    max_val = val;
                    expert = idx;
                }
            }
        }
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(max_val, mask, THREADS_PER_ROW);
            int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(expert, mask, THREADS_PER_ROW);
            if (other_max > max_val || (other_max == max_val && other_expert < expert)) {
                max_val = other_max;
                expert = other_expert;
            }
        }
        const bool valid = max_val > kNegInf * 0.5f;
        candidate_idx[c_idx] = valid ? expert : -1;
        if (c_idx + 1 < max_candidates && valid) {
            const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
            const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
            if (thread_group_idx == thread_to_clear_in_group) {
                const int offset_for_expert = expert % ELTS_PER_LDG;
                row_work[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = kNegInf;
            }
        }
    }

    bool use_all_candidates = false;
    if constexpr (COMM_ONLY) {
        use_all_candidates = m_choices >= max_candidates;
        int candidate_count = 0;
#pragma unroll
        for (int c_idx = 0; c_idx < WARP_MAX_CANDIDATES; ++c_idx) {
            if (use_all_candidates) break;
            if (c_idx >= max_candidates) break;
            candidate_count += candidate_idx[c_idx] >= 0 ? 1 : 0;
        }
        use_all_candidates = use_all_candidates || candidate_count <= m_choices;
    }

    uint32_t subset_local_mask = 0u;
    if (use_all_candidates) {
#pragma unroll
        for (int s_idx = 0; s_idx < WARP_MAX_M_CHOICES; ++s_idx) {
            if (s_idx >= m_choices) break;
            const int idx = candidate_idx[s_idx];
            subset_idx[s_idx] = idx;
            if (idx < 0) {
                continue;
            }
            const int owner_thread = (idx / ELTS_PER_LDG) % THREADS_PER_ROW;
            if (thread_group_idx == owner_thread) {
                const int ldg = idx / COLS_PER_GROUP_LDG;
                const int offset = idx % ELTS_PER_LDG;
                const int local_idx = ldg * ELTS_PER_LDG + offset;
                subset_local_mask |= (1u << local_idx);
            }
        }
    } else {
        // Subsample m_choices using subsample_noise on candidate set.
        float cand_scores[WARP_MAX_CANDIDATES];
        const int sub_row_stride =
            subsample_noise_is_compact ? max_candidates : ELTS_PER_ROW;
        const InputType* sub_row_ptr =
            subsample_noise_is_generated
                ? nullptr
                : subsample_noise + safe_thread_row * sub_row_stride;
#pragma unroll
        for (int c_idx = 0; c_idx < WARP_MAX_CANDIDATES; ++c_idx) {
            if (c_idx < max_candidates) {
                const int idx = candidate_idx[c_idx];
                const int sub_idx =
                    subsample_noise_is_compact ? c_idx : idx;
                // Deterministic mode: positional key in (0, 1). Extraction
                // is score-descending (the op rejects the combination with
                // random mode), so this keeps the strongest candidates.
                cand_scores[c_idx] =
                    (idx >= 0)
                        ? (deterministic_pool_cut
                               ? static_cast<float>(max_candidates - c_idx) /
                                     static_cast<float>(max_candidates + 1)
                           : subsample_noise_is_generated
                               ? laser_generated_subsample_noise(
                                     generated_row_seed,
                                     safe_thread_row,
                                     c_idx)
                               : toFloat(sub_row_ptr[sub_idx]))
                        : kNegInf;
            } else {
                cand_scores[c_idx] = kNegInf;
            }
        }

#pragma unroll 1
        for (int s_idx = 0; s_idx < m_choices; ++s_idx) {
            float best_val = kNegInf;
            int best_pos = -1;
#pragma unroll
            for (int c_idx = 0; c_idx < WARP_MAX_CANDIDATES; ++c_idx) {
                if (c_idx >= max_candidates) break;
                float val = cand_scores[c_idx];
                if (val > best_val || (val == best_val && c_idx < best_pos)) {
                    best_val = val;
                    best_pos = c_idx;
                }
            }
            if (best_pos >= 0 && best_val > kNegInf * 0.5f) {
                subset_idx[s_idx] = candidate_idx[best_pos];
                cand_scores[best_pos] = kNegInf;
            } else {
                subset_idx[s_idx] = -1;
            }
        }

#pragma unroll 1
        for (int s_idx = 0; s_idx < m_choices; ++s_idx) {
            const int idx = subset_idx[s_idx];
            if (idx < 0) {
                continue;
            }
            const int owner_thread = (idx / ELTS_PER_LDG) % THREADS_PER_ROW;
            if (thread_group_idx == owner_thread) {
                const int ldg = idx / COLS_PER_GROUP_LDG;
                const int offset = idx % ELTS_PER_LDG;
                const int local_idx = ldg * ELTS_PER_LDG + offset;
                subset_local_mask |= (1u << local_idx);
            }
        }
    }

    // Build final scores for subset.
#pragma unroll
    for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
            const int local_idx = ldg * ELTS_PER_LDG + ii;
            const bool in_subset =
                ((subset_local_mask >> local_idx) & 1u) != 0u;
            float val = kNegInf;
            if (in_subset) {
                val = row_probs[local_idx]
                    - row_locality_costs[local_idx] * locality_penalty_scale;
                if constexpr (!COMM_ONLY) {
                    val -= row_loads[local_idx] * load_scale_factor;
                }
            }
            row_work[ldg * ELTS_PER_LDG + ii] = val;
        }
    }

    const int fanout_token_source_rank =
        use_token_locality ? token_owner_rank : fanout_source_rank;
    LaserFanoutState fanout_state{0ULL, 0ULL};
#pragma unroll 1
    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
        float max_val = kNegInf;
        int expert = -1;
        float picked_prob = 0.0f;
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
                float val = row_work[ldg * ELTS_PER_LDG + ii];
                int idx = col + ii;
                if (minimize_fanout && k_idx > 0 &&
                    laser_fanout_opens_remote_peer(
                        thread_expert_ranks[ldg * ELTS_PER_LDG + ii],
                        fanout_token_source_rank, fanout_state)) {
                    val -= locality_penalty_scale;
                }
                if (val > max_val || (val == max_val && idx < expert)) {
                    max_val = val;
                    expert = idx;
                    picked_prob = row_probs[ldg * ELTS_PER_LDG + ii];
                }
            }
        }
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(max_val, mask, THREADS_PER_ROW);
            int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(expert, mask, THREADS_PER_ROW);
            float other_prob = VLLM_SHFL_XOR_SYNC_WIDTH(picked_prob, mask, THREADS_PER_ROW);
            if (other_max > max_val || (other_max == max_val && other_expert < expert)) {
                max_val = other_max;
                expert = other_expert;
                picked_prob = other_prob;
            }
        }

        if (expert < 0) {
            const int safe_idx = baseline_safe_idx[k_idx];
            expert = safe_idx >= 0 ? safe_idx : 0;
            picked_prob = safe_idx >= 0 ? baseline_val[k_idx] : 0.0f;
        }

        if (minimize_fanout && expert >= 0) {
            laser_fanout_mark_rank(
                fanout_state, expert_locality_ranks[expert]);
        }

        if (row_valid && row_needs_laser && thread_group_idx == 0) {
            out_w_row[k_idx] = picked_prob;
            out_i_row[k_idx] = static_cast<IndType>(expert);
            if constexpr (!COMM_ONLY) {
                if (expert >= 0) {
                    atomicAdd(counts + expert, 1.0f);
                }
            }
        }

        if (k_idx + 1 < top_k) {
            if (expert >= 0) {
                const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
                const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
                if (thread_group_idx == thread_to_clear_in_group) {
                    const int offset_for_expert = expert % ELTS_PER_LDG;
                    row_work[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = kNegInf;
                }
            }
        }
    }
}

// Generic block-level LASER routing kernel for arbitrary num_experts.
template <bool COMM_ONLY, bool EPSILON_HIGH_IS_ONE, int TPB, typename IndType, typename InputType>
__launch_bounds__(TPB) __global__
void laserRoutingGeneric(
    const InputType* __restrict__ input,
    const InputType* __restrict__ select_noise,
    const InputType* __restrict__ subsample_noise,
    const float* __restrict__ loads,
    const float* __restrict__ locality_costs,
    const int* __restrict__ expert_locality_ranks,
    const int* __restrict__ token_owner_ranks,
    float* __restrict__ output,
    IndType* __restrict__ indices,
    float* __restrict__ counts,
    const int num_rows,
    const int num_experts,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float epsilon_high,
    const float t_fix,
    const float load_scale_factor,
    const float locality_penalty_scale,
    const bool is_random_mode,
    const bool use_token_locality,
    const bool minimize_fanout,
    const int fanout_source_rank,
    const LaserTokenTierParams token_tiers,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    const int scoring_func,
    const int freeze_top_slots,
    const bool stratified_pool,
    const bool deterministic_pool_cut)
{
    const int row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }

    using cub_kvp = cub::KeyValuePair<int, float>;
    using BlockReduceKVP = cub::BlockReduce<cub_kvp, TPB>;
    using BlockReduceF = cub::BlockReduce<float, TPB>;
    __shared__ typename BlockReduceKVP::TempStorage kvpStorage;
    __shared__ typename BlockReduceF::TempStorage floatStorage;
    __shared__ float row_max;
    __shared__ float row_sum;
    __shared__ float baseline_max;
    __shared__ float baseline_kth;
    __shared__ unsigned long long generated_row_seed_shared;
    __shared__ int needs_laser;

    extern __shared__ unsigned char smem[];
    float* probs = reinterpret_cast<float*>(smem);
    float* sel = probs + num_experts;
    int offset = num_experts;
    if (is_random_mode) {
        offset += num_experts;
    } else {
        sel = probs;
    }
    int* baseline_idx = reinterpret_cast<int*>(probs + offset);
    int* cand_idx = baseline_idx + top_k;
    int* subset_idx = cand_idx + max_candidates;

    const InputType* row_ptr = input + row * num_experts;
    // Null select_noise => generated (see laser_generated_select_noise).
    const InputType* sel_row_ptr =
        select_noise == nullptr ? nullptr : select_noise + row * num_experts;
    const int sub_row_stride =
        subsample_noise_is_compact ? max_candidates : num_experts;
    const InputType* sub_row_ptr =
        subsample_noise_is_generated
            ? nullptr
            : subsample_noise + row * sub_row_stride;
    unsigned long long generated_row_seed =
        static_cast<unsigned long long>(subsample_seed);
    if (subsample_noise_is_generated && subsample_noise_is_device_counter) {
        if (threadIdx.x == 0) {
            generated_row_seed_shared =
                atomicAdd(
                    laser_seed_counter_ptr(subsample_noise),
                    1ULL) + 0x9e3779b97f4a7c15ULL;
        }
        __syncthreads();
        generated_row_seed = generated_row_seed_shared;
    }
    const int token_owner_rank = use_token_locality ? token_owner_ranks[row] : -1;
    const int fanout_token_source_rank =
        use_token_locality ? token_owner_rank : fanout_source_rank;
    const int token_node =
        use_token_locality ? laser_token_node(token_owner_rank, token_tiers) : -1;

    if (scoring_func == kLaserScoringSigmoid) {
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            probs[idx] = laser_sigmoid_accurate(toFloat(row_ptr[idx]));
            if (is_random_mode) {
                sel[idx] = sel_row_ptr == nullptr
                               ? laser_generated_select_noise(
                                     generated_row_seed, row, idx)
                               : toFloat(sel_row_ptr[idx]);
            }
        }
        __syncthreads();
    } else {
        float thread_max = kNegInf;
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            float val = toFloat(row_ptr[idx]);
            thread_max = max(thread_max, val);
        }
        float max_val = BlockReduceF(floatStorage).Reduce(thread_max, CubMaxOp());
        if (threadIdx.x == 0) {
            row_max = max_val;
        }
        __syncthreads();

        float thread_sum = 0.f;
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            float val = expf(toFloat(row_ptr[idx]) - row_max);
            probs[idx] = val;
            thread_sum += val;
            if (is_random_mode) {
                sel[idx] = sel_row_ptr == nullptr
                               ? laser_generated_select_noise(
                                     generated_row_seed, row, idx)
                               : toFloat(sel_row_ptr[idx]);
            }
        }
        float sum_val = BlockReduceF(floatStorage).Reduce(thread_sum, CubAddOp());
        if (threadIdx.x == 0) {
            row_sum = sum_val;
        }
        __syncthreads();

        const float inv_sum = 1.f / row_sum;
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            probs[idx] *= inv_sum;
        }
        __syncthreads();
    }

    float topk_mass = 0.f;
    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
        cub_kvp thread_kvp;
        thread_kvp.key = -1;
        thread_kvp.value = kNegInf;
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            float val = probs[idx];
            bool skip = false;
            for (int j = 0; j < k_idx; ++j) {
                if (baseline_idx[j] == idx) {
                    skip = true;
                    break;
                }
            }
            if (skip) {
                continue;
            }
            if (val > thread_kvp.value) {
                thread_kvp.value = val;
                thread_kvp.key = idx;
            }
        }
        cub_kvp result = BlockReduceKVP(kvpStorage).Reduce(thread_kvp, cub::ArgMax());
        if (threadIdx.x == 0) {
            baseline_idx[k_idx] = result.key;
            if (k_idx == 0) {
                baseline_max = result.value;
            }
            if (k_idx + 1 == top_k) {
                baseline_kth = result.value;
            }
            if constexpr (!EPSILON_HIGH_IS_ONE) {
                topk_mass += result.value;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if constexpr (EPSILON_HIGH_IS_ONE) {
            // With epsilon_high == 1, normalized top-k mass is below 1 unless
            // top-k covers every expert, so avoid accumulating it in this variant.
            needs_laser = (top_k < num_experts) ? 1 : 0;
        } else {
            needs_laser = (topk_mass < epsilon_high) ? 1 : 0;
        }
    }
    __syncthreads();

    float* out_w_row = output + row * top_k;
    IndType* out_i_row = indices + row * top_k;

    if (!needs_laser) {
        if (threadIdx.x == 0) {
            for (int k_idx = 0; k_idx < top_k; ++k_idx) {
                const int raw_idx = baseline_idx[k_idx];
                const int idx = raw_idx >= 0 ? raw_idx : 0;
                const float val = raw_idx >= 0 ? probs[raw_idx] : 0.0f;
                out_w_row[k_idx] = val;
                out_i_row[k_idx] = static_cast<IndType>(idx);
                if constexpr (!COMM_ONLY) {
                    if (idx >= 0) {
                        atomicAdd(counts + idx, 1.0f);
                    }
                }
            }
        }
        return;
    }

    const float threshold =
        (t_fix_use_topk_ref ? baseline_kth : baseline_max) * t_fix;
    for (int c_idx = 0; c_idx < max_candidates; ++c_idx) {
        cub_kvp thread_kvp;
        thread_kvp.key = -1;
        thread_kvp.value = kNegInf;
        for (int idx = threadIdx.x; idx < num_experts; idx += TPB) {
            float prob = probs[idx];
            bool in_baseline = false;
            for (int j = 0; j < top_k; ++j) {
                if (baseline_idx[j] == idx) {
                    in_baseline = true;
                    break;
                }
            }
            const bool mask_T = (prob >= threshold) || in_baseline;
            if (!mask_T) {
                continue;
            }
            float score = is_random_mode ? sel[idx] : prob;
            bool skip = false;
            for (int j = 0; j < c_idx; ++j) {
                if (cand_idx[j] == idx) {
                    skip = true;
                    break;
                }
            }
            if (skip) {
                continue;
            }
            if (score > thread_kvp.value) {
                thread_kvp.value = score;
                thread_kvp.key = idx;
            }
        }
        cub_kvp result = BlockReduceKVP(kvpStorage).Reduce(thread_kvp, cub::ArgMax());
        if (threadIdx.x == 0) {
            cand_idx[c_idx] = (result.value > kNegInf * 0.5f) ? result.key : -1;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Subsample m_choices from candidate list using subsample_noise.
        for (int s_idx = 0; s_idx < m_choices; ++s_idx) {
            float best_val = kNegInf;
            int best_pos = -1;
            for (int c_idx = 0; c_idx < max_candidates; ++c_idx) {
                const int idx = cand_idx[c_idx];
                if (idx < 0) {
                    continue;
                }
                const int sub_idx =
                    subsample_noise_is_compact ? c_idx : idx;
                // Deterministic mode: positional key in (0, 1); extraction
                // is score-descending here for non-random mode, which the op
                // enforces for this flag.
                float val =
                    deterministic_pool_cut
                        ? static_cast<float>(max_candidates - c_idx) /
                              static_cast<float>(max_candidates + 1)
                    : subsample_noise_is_generated
                        ? laser_generated_subsample_noise(
                              generated_row_seed,
                              row,
                              c_idx)
                        : toFloat(sub_row_ptr[sub_idx]);
                if (stratified_pool) {
                    val += laser_stratify_bonus(
                        idx, baseline_idx, top_k, expert_locality_ranks,
                        locality_costs, token_owner_rank, token_node,
                        token_tiers, use_token_locality);
                }
                if (val > best_val || (val == best_val && (best_pos < 0 || idx < cand_idx[best_pos]))) {
                    best_val = val;
                    best_pos = c_idx;
                }
            }
            if (best_pos >= 0 && best_val > kNegInf * 0.5f) {
                subset_idx[s_idx] = cand_idx[best_pos];
                cand_idx[best_pos] = -1;
            } else {
                subset_idx[s_idx] = -1;
            }
        }

        // Final top-k selection using load-adjusted score plus the incremental
        // cost of opening a new remote destination rank.
        LaserFanoutState fanout_state{0ULL, 0ULL};
        for (int k_idx = 0; k_idx < top_k; ++k_idx) {
            if (k_idx < freeze_top_slots) {
                // Frozen slot: keep native routing. Swapping the strongest
                // expert costs far more score mass than swapping the weakest,
                // but one t_fix charges them the same, so pinning the leading
                // slots is what lets the threshold be loosened for the rest.
                const int forced = baseline_idx[k_idx];
                if (forced >= 0) {
                    out_w_row[k_idx] = probs[forced];
                    out_i_row[k_idx] = static_cast<IndType>(forced);
                    if (minimize_fanout) {
                        laser_fanout_mark_rank(
                            fanout_state, expert_locality_ranks[forced]);
                    }
                    if constexpr (!COMM_ONLY) {
                        atomicAdd(counts + forced, 1.0f);
                    }
                    // Retire it from the pool so a later slot cannot repeat it.
                    for (int s_idx = 0; s_idx < m_choices; ++s_idx) {
                        if (subset_idx[s_idx] == forced) {
                            subset_idx[s_idx] = -1;
                            break;
                        }
                    }
                    continue;
                }
            }
            float best_val = kNegInf;
            int best_pos = -1;
            for (int s_idx = 0; s_idx < m_choices; ++s_idx) {
                const int idx = subset_idx[s_idx];
                if (idx < 0) {
                    continue;
                }
                const float locality_cost =
                    use_token_locality
                        ? laser_token_locality_cost(
                              expert_locality_ranks[idx], token_owner_rank,
                              token_node, token_tiers)
                        : locality_costs[idx];
                float val = probs[idx] - locality_cost * locality_penalty_scale;
                if constexpr (!COMM_ONLY) {
                    val -= loads[idx] * load_scale_factor;
                }
                if (minimize_fanout && k_idx > 0 &&
                    laser_fanout_opens_remote_peer(
                        expert_locality_ranks[idx],
                        fanout_token_source_rank, fanout_state)) {
                    val -= locality_penalty_scale;
                }
                if (val > best_val || (val == best_val && (best_pos < 0 || idx < subset_idx[best_pos]))) {
                    best_val = val;
                    best_pos = s_idx;
                }
            }
            int expert = (best_pos >= 0) ? subset_idx[best_pos] : -1;
            float prob = (expert >= 0) ? probs[expert] : 0.f;
            if (expert < 0) {
                const int safe_idx = baseline_idx[k_idx];
                expert = safe_idx >= 0 ? safe_idx : 0;
                prob = safe_idx >= 0 ? probs[safe_idx] : 0.f;
            }
            if (minimize_fanout && expert >= 0) {
                laser_fanout_mark_rank(
                    fanout_state, expert_locality_ranks[expert]);
            }
            out_w_row[k_idx] = prob;
            out_i_row[k_idx] = static_cast<IndType>(expert);
            if constexpr (!COMM_ONLY) {
                if (expert >= 0) {
                    atomicAdd(counts + expert, 1.0f);
                }
            }
            if (best_pos >= 0) {
                subset_idx[best_pos] = -1;
            }
        }
    }
}

namespace detail {
// Constructs constants needed to partition the work across threads at compile time.
template <int EXPERTS, int BYTES_PER_LDG, int WARP_SIZE_PARAM, typename InputType>
struct TopkConstants {
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputType);
    static_assert(EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0 ||
                      EXPERTS % (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0,
                  "Invalid expert config");
    static constexpr int VECs_PER_THREAD = MAX(1, EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM));
    static constexpr int VPT = VECs_PER_THREAD * ELTS_PER_LDG;
    static constexpr int THREADS_PER_ROW = EXPERTS / VPT;
    static const int ROWS_PER_WARP = WARP_SIZE_PARAM / THREADS_PER_ROW;
};
} // namespace detail

template <
    bool COMM_ONLY,
    bool EPSILON_HIGH_IS_ONE,
    int EXPERTS,
    int WARPS_PER_TB,
    int WARP_SIZE_PARAM,
    int MAX_BYTES_PER_LDG,
    int WARP_MAX_CANDIDATES,
    int WARP_MAX_M_CHOICES,
    bool FAST_COMM_ONLY_EPS_ONE_ONLY,
    typename IndType,
    typename InputType>
void laserRoutingLauncherHelper(
    const InputType* input,
    const InputType* select_noise,
    const InputType* subsample_noise,
    const float* loads,
    const float* locality_costs,
    const int* expert_locality_ranks,
    const int* token_owner_ranks,
    float* output,
    IndType* indices,
    float* counts,
    const int num_rows,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float epsilon_high,
    const float t_fix,
    const float load_scale_factor,
    const float locality_penalty_scale,
    const bool is_random_mode,
    const bool use_token_locality,
    const bool minimize_fanout,
    const int fanout_source_rank,
    const LaserTokenTierParams token_tiers,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    const int scoring_func,
    const int freeze_top_slots,
    const bool stratified_pool,
    const bool deterministic_pool_cut,
    cudaStream_t stream)
{
    static constexpr int BYTES_PER_LDG = MIN(MAX_BYTES_PER_LDG, sizeof(InputType) * EXPERTS);
    using Constants = detail::TopkConstants<EXPERTS, BYTES_PER_LDG, WARP_SIZE_PARAM, InputType>;
    static constexpr int VPT = Constants::VPT;
    static constexpr int ROWS_PER_WARP = Constants::ROWS_PER_WARP;

    const int num_warps = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const int num_blocks = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

    dim3 block_dim(WARP_SIZE_PARAM, WARPS_PER_TB);
    laserRoutingSoftmax<
        COMM_ONLY, EPSILON_HIGH_IS_ONE, VPT, EXPERTS, WARPS_PER_TB,
        BYTES_PER_LDG, WARP_SIZE_PARAM, WARP_MAX_CANDIDATES,
        WARP_MAX_M_CHOICES, FAST_COMM_ONLY_EPS_ONE_ONLY, IndType, InputType>
        <<<num_blocks, block_dim, 0, stream>>>(
            input, select_noise, subsample_noise, loads, locality_costs,
            expert_locality_ranks, token_owner_ranks,
            output, indices, counts, num_rows, top_k, max_candidates,
            m_choices, epsilon_high, t_fix, load_scale_factor,
            locality_penalty_scale, is_random_mode, use_token_locality,
            minimize_fanout, fanout_source_rank, token_tiers,
            t_fix_use_topk_ref, subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots, stratified_pool,
            deterministic_pool_cut);
}

#ifndef USE_ROCM
#define LAUNCH_LASER_CONFIG(                                             \
    NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES, MAX_C, MAX_M, FAST_ONLY)       \
    static_assert(WARP_SIZE == 32,                                       \
                  "Unsupported warp size. Only 32 is supported for CUDA"); \
    laserRoutingLauncherHelper<                                          \
        COMM_ONLY, EPSILON_HIGH_IS_ONE, NUM_EXPERTS, WARPS_PER_TB,       \
        WARP_SIZE, MAX_BYTES, MAX_C, MAX_M, FAST_ONLY, IndType,          \
        InputType>(                                                       \
        input, select_noise, subsample_noise, loads, locality_costs,      \
        expert_locality_ranks, token_owner_ranks, output, indices, counts, \
        num_rows, top_k, max_candidates, m_choices, epsilon_high, t_fix,  \
        load_scale_factor, locality_penalty_scale, is_random_mode,        \
        use_token_locality, minimize_fanout, fanout_source_rank,          \
        token_tiers, t_fix_use_topk_ref, subsample_noise_is_compact,      \
        subsample_noise_is_generated, subsample_noise_is_device_counter,  \
        subsample_seed, scoring_func, freeze_top_slots, stratified_pool,  \
        deterministic_pool_cut, stream);
#else
#define LAUNCH_LASER_CONFIG(                                              \
    NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES, MAX_C, MAX_M, FAST_ONLY)        \
    if (WARP_SIZE == 64) {                                                \
        laserRoutingLauncherHelper<                                       \
            COMM_ONLY, EPSILON_HIGH_IS_ONE, NUM_EXPERTS, WARPS_PER_TB,    \
            64, MAX_BYTES, MAX_C, MAX_M, FAST_ONLY, IndType, InputType>(  \
            input, select_noise, subsample_noise, loads, locality_costs,   \
            expert_locality_ranks, token_owner_ranks, output, indices,     \
            counts, num_rows, top_k, max_candidates, m_choices,            \
            epsilon_high, t_fix, load_scale_factor,                        \
            locality_penalty_scale, is_random_mode, use_token_locality,    \
            minimize_fanout, fanout_source_rank, token_tiers,              \
            t_fix_use_topk_ref, subsample_noise_is_compact,                \
            subsample_noise_is_generated,                                  \
            subsample_noise_is_device_counter, subsample_seed,             \
            scoring_func, freeze_top_slots, stratified_pool,               \
            deterministic_pool_cut, stream);                               \
    } else if (WARP_SIZE == 32) {                                         \
        laserRoutingLauncherHelper<                                       \
            COMM_ONLY, EPSILON_HIGH_IS_ONE, NUM_EXPERTS, WARPS_PER_TB,    \
            32, MAX_BYTES, MAX_C, MAX_M, FAST_ONLY, IndType, InputType>(  \
            input, select_noise, subsample_noise, loads, locality_costs,   \
            expert_locality_ranks, token_owner_ranks, output, indices,     \
            counts, num_rows, top_k, max_candidates, m_choices,            \
            epsilon_high, t_fix, load_scale_factor,                        \
            locality_penalty_scale, is_random_mode, use_token_locality,    \
            minimize_fanout, fanout_source_rank, token_tiers,              \
            t_fix_use_topk_ref, subsample_noise_is_compact,                \
            subsample_noise_is_generated,                                  \
            subsample_noise_is_device_counter, subsample_seed,             \
            scoring_func, freeze_top_slots, stratified_pool,               \
            deterministic_pool_cut, stream);                               \
    } else {                                                              \
        assert(false && "Unsupported warp size. Only 32 and 64 are supported"); \
    }
#endif

#define LAUNCH_LASER(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES)                \
    LAUNCH_LASER_CONFIG(                                                  \
        NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES, kMaxCandidatesSupported,    \
        kMaxMChoicesSupported, false)

#define LAUNCH_LASER_WIDE32(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES)         \
    LAUNCH_LASER_CONFIG(                                                  \
        NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES,                             \
        kMaxWideWarpCandidatesSupported,                                  \
        kMaxWideWarpMChoicesSupported, true)

// Same C/M<=32 width as LAUNCH_LASER_WIDE32 but WITHOUT the fast-only
// specialization. The fast pool construction extracts candidates in
// probability-descending order, which random mode does not use, so random
// rows need the general branch. Instantiating it at width 32 keeps them on
// the warp kernel instead of the one-block-per-token generic fallback.
#define LAUNCH_LASER_WIDE32_GENERAL(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES) \
    LAUNCH_LASER_CONFIG(                                                  \
        NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES,                             \
        kMaxWideWarpCandidatesSupported,                                  \
        kMaxWideWarpMChoicesSupported, false)

template <bool COMM_ONLY, bool EPSILON_HIGH_IS_ONE, typename IndType, typename InputType>
void laserRoutingKernelLauncherImpl(
    const InputType* input,
    const InputType* select_noise,
    const InputType* subsample_noise,
    const float* loads,
    const float* locality_costs,
    const int* expert_locality_ranks,
    const int* token_owner_ranks,
    float* output,
    IndType* indices,
    float* counts,
    const int num_rows,
    const int num_experts,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float epsilon_high,
    const float t_fix,
    const float load_scale_factor,
    const float locality_penalty_scale,
    const bool is_random_mode,
    const bool use_token_locality,
    const bool minimize_fanout,
    const int fanout_source_rank,
    const LaserTokenTierParams token_tiers,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    const int scoring_func,
    const int freeze_top_slots,
    const bool stratified_pool,
    const bool deterministic_pool_cut,
    cudaStream_t stream)
{
    static constexpr int WARPS_PER_TB = 4;
    static constexpr int BYTES_PER_LDG_POWER_OF_2 = 16;
#ifndef USE_ROCM
    static constexpr int BYTES_PER_LDG_MULTIPLE_64 =
        (std::is_same_v<InputType, __nv_bfloat16> || std::is_same_v<InputType, __half>) ? 4 : 8;
#endif

    // freeze_top_slots and locality-stratified pooling are implemented in the
    // generic one-block-per-token kernel and in the warp kernels' comm-only
    // epsilon=1 fast branch (laser_warp_pool_bonus + the freeze bias). Only
    // the warp kernels' general branch would silently ignore them -- and
    // silently returning a different routing rule than the caller asked for
    // is worse than losing the fast path -- so pool-rule configurations may
    // take a warp kernel only when the fast branch is guaranteed to run.
    const bool experimental_pool_rules =
        freeze_top_slots > 0 || stratified_pool;
    const bool pool_rules_on_fast_branch =
        COMM_ONLY && EPSILON_HIGH_IS_ONE && !is_random_mode &&
        top_k < num_experts;

    // C=32 is a common DeepSeek serving configuration. Keep it off the
    // one-block-per-token generic fallback when the compile-time/runtime
    // conditions select the existing comm-only epsilon=1 non-random fast
    // algorithm. Restricting the extra instantiations to common E=32/64/128
    // rows bounds binary size; other expert widths retain the generic fallback.
    if constexpr (COMM_ONLY && EPSILON_HIGH_IS_ONE) {
        const bool wide32_width_ok =
            top_k <= kMaxTopKSupported &&
            max_candidates > kMaxCandidatesSupported &&
            max_candidates <= kMaxWideWarpCandidatesSupported &&
            m_choices <= kMaxWideWarpMChoicesSupported;
        const bool use_wide32_warp_kernel =
            wide32_width_ok && !is_random_mode;
        // Random mode cannot use the fast-only specialization (its pool
        // extraction is probability-descending), but it can still run the
        // general warp branch at width 32 rather than falling all the way to
        // the one-block-per-token generic kernel.
        const bool use_wide32_general_kernel =
            wide32_width_ok && is_random_mode && !experimental_pool_rules;
        if (use_wide32_warp_kernel) {
            switch (num_experts) {
                case 32:
                    LAUNCH_LASER_WIDE32(
                        32, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 64:
                    LAUNCH_LASER_WIDE32(
                        64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 128:
                    LAUNCH_LASER_WIDE32(
                        128, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 256:
                    LAUNCH_LASER_WIDE32(
                        256, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                default:
                    break;
            }
        } else if (use_wide32_general_kernel) {
            switch (num_experts) {
                case 32:
                    LAUNCH_LASER_WIDE32_GENERAL(
                        32, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 64:
                    LAUNCH_LASER_WIDE32_GENERAL(
                        64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 128:
                    LAUNCH_LASER_WIDE32_GENERAL(
                        128, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                case 256:
                    LAUNCH_LASER_WIDE32_GENERAL(
                        256, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                    return;
                default:
                    break;
            }
        }
    }

    // Use the register-backed warp layout for measured small-expert rows and
    // the larger-expert regimes.
    const bool use_warp_kernel =
        (((num_experts == 2 || num_experts == 4) && top_k < num_experts) ||
         num_experts == 8 || num_experts == 16 || num_experts == 32 ||
         num_experts >= 64) &&
        (top_k <= kMaxTopKSupported) &&
        (max_candidates <= kMaxCandidatesSupported) &&
        (m_choices <= kMaxMChoicesSupported);

    if (use_warp_kernel &&
        (!experimental_pool_rules || pool_rules_on_fast_branch)) {
        switch (num_experts) {
            case 1:
                LAUNCH_LASER(1, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 2:
                LAUNCH_LASER(2, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 4:
                LAUNCH_LASER(4, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 8:
                LAUNCH_LASER(8, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 16:
                LAUNCH_LASER(16, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 32:
                LAUNCH_LASER(32, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 64:
                LAUNCH_LASER(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 128:
                LAUNCH_LASER(128, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 256:
                LAUNCH_LASER(256, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
            case 512:
                LAUNCH_LASER(512, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
                return;
#ifndef USE_ROCM
            case 192:
                LAUNCH_LASER(192, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
                return;
            case 320:
                LAUNCH_LASER(320, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
                return;
            case 384:
                LAUNCH_LASER(384, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
                return;
            case 448:
                LAUNCH_LASER(448, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
                return;
            case 576:
                LAUNCH_LASER(576, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
                return;
#endif
            default:
                break;
        }
    }

    // Fallback generic kernel.
    static constexpr int TPB = 256;
    size_t shared_mem = sizeof(float) * num_experts; // probs
    if (is_random_mode) {
        shared_mem += sizeof(float) * num_experts; // sel scores
    }
    shared_mem += sizeof(int) * (top_k + max_candidates + m_choices);
    laserRoutingGeneric<COMM_ONLY, EPSILON_HIGH_IS_ONE, TPB, IndType, InputType><<<num_rows, TPB, shared_mem, stream>>>(
        input, select_noise, subsample_noise, loads, locality_costs,
        expert_locality_ranks, token_owner_ranks,
        output, indices, counts, num_rows,
        num_experts, top_k, max_candidates, m_choices, epsilon_high, t_fix, load_scale_factor,
        locality_penalty_scale, is_random_mode, use_token_locality,
        minimize_fanout, fanout_source_rank, token_tiers,
        t_fix_use_topk_ref, subsample_noise_is_compact,
        subsample_noise_is_generated, subsample_noise_is_device_counter,
        subsample_seed, scoring_func, freeze_top_slots, stratified_pool,
        deterministic_pool_cut);
}

#undef LAUNCH_LASER_WIDE32_GENERAL
#undef LAUNCH_LASER_WIDE32
#undef LAUNCH_LASER
#undef LAUNCH_LASER_CONFIG

template <bool COMM_ONLY, typename IndType, typename InputType>
void laserRoutingKernelLauncher(
    const InputType* input,
    const InputType* select_noise,
    const InputType* subsample_noise,
    const float* loads,
    const float* locality_costs,
    const int* expert_locality_ranks,
    const int* token_owner_ranks,
    float* output,
    IndType* indices,
    float* counts,
    const int num_rows,
    const int num_experts,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float epsilon_high,
    const float t_fix,
    const float load_scale_factor,
    const float locality_penalty_scale,
    const bool is_random_mode,
    const bool use_token_locality,
    const bool minimize_fanout,
    const int fanout_source_rank,
    const LaserTokenTierParams token_tiers,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    const int scoring_func,
    const int freeze_top_slots,
    const bool stratified_pool,
    const bool deterministic_pool_cut,
    cudaStream_t stream)
{
    if (epsilon_high == 1.0f) {
        laserRoutingKernelLauncherImpl<COMM_ONLY, true, IndType, InputType>(
            input, select_noise, subsample_noise, loads, locality_costs,
            expert_locality_ranks, token_owner_ranks, output, indices, counts,
            num_rows, num_experts, top_k, max_candidates, m_choices,
            epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
            is_random_mode, use_token_locality, minimize_fanout,
            fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
    } else {
        laserRoutingKernelLauncherImpl<COMM_ONLY, false, IndType, InputType>(
            input, select_noise, subsample_noise, loads, locality_costs,
            expert_locality_ranks, token_owner_ranks, output, indices, counts,
            num_rows, num_experts, top_k, max_candidates, m_choices,
            epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
            is_random_mode, use_token_locality, minimize_fanout,
            fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
    }
}

// ====================================================================
// Post-balancing (capacity + pool-constrained greedy placement)
// ====================================================================
//
// Runs AFTER the assignment kernels above have populated topk_indices /
// topk_weights, as an optional second stage inside the same laser_routing
// op (gated by the post_balance flag). It is a hard load rebalance layered
// on top of whatever assignment the earlier stage produced (comm-only or
// any other LASER mode):
//
//   1. Count per-EP-rank load; cap = ceil(capacity_factor * mean_rank_load).
//      A rank above cap is "too heavy" and may shed load down to cap; a rank
//      below cap may receive load up to cap.
//   2. Reconstruct each token's LASER candidate subset (top max_candidates
//      experts clearing the t_fix threshold, then m_choices selected from
//      that pool). A token may ONLY be redirected within this subset, so the
//      move stays inside the same C-to-M candidate CONTRACT used by LASER
//      assignment. With generated (device-counter) subsample noise the
//      reconstruction draws fresh seeds, so when post-balancing is layered on
//      a subsampling assignment the two M-subsets are contract-equal
//      (t_fix-gated top-C) but not bit-identical; with explicit dense noise
//      they match exactly. post_balance_only's plain top-k first stage is
//      unaffected either way.
//   3. Each token considers its current slots from weakest to strongest. A
//      successful redirect atomically reserves both destination room and one
//      unit of source excess before rewriting the slot. A mover with no
//      eligible pool candidate stays put (best-effort within the pool).
//
// The stage uses only the per-rank-local inputs the op receives: there is no
// cross-rank communication. The initial load counts are order-independent and
// redirect reservations are atomic,
// so no destination can exceed cap, but which equally eligible token wins a
// reservation is intentionally nondeterministic. This is safe on rank-local
// DeepEP batches; union-batch backends disable this stage in Python.

// Compute the graph-live capacity. A device scalar can change between graph
// replays. NaN and factors below one fail safe to the mean; a factor at least
// num_ranks makes cap == n without overflowing the multiplication.
__device__ __forceinline__ int laser_post_balance_cap(
    const long n,
    const int num_ranks,
    const float capacity_factor,
    const float* __restrict__ capacity_factor_ptr) {
    double factor = capacity_factor_ptr != nullptr
                        ? static_cast<double>(capacity_factor_ptr[0])
                        : static_cast<double>(capacity_factor);
    if (factor != factor || factor < 1.0) {
        factor = 1.0;
    }
    const double mean_ceil =
        ceil(static_cast<double>(n) / static_cast<double>(num_ranks));
    double cap_d =
        factor >= static_cast<double>(num_ranks)
            ? static_cast<double>(n)
            : ceil(factor * static_cast<double>(n) /
                   static_cast<double>(num_ranks));
    cap_d = cap_d < mean_ceil ? mean_ceil : cap_d;
    cap_d = cap_d > static_cast<double>(n) ? static_cast<double>(n) : cap_d;
    cap_d = cap_d < 1.0 ? 1.0 : cap_d;
    return static_cast<int>(cap_d);
}

// Relaxed read of a live rank load. The scan that uses it only ranks
// candidates; the binding reservation is still an atomic claim that rolls back
// on failure, so a slightly stale value costs at most one retry. Reading via
// atomicAdd(ptr, 0) instead makes every candidate inspection a full atomic RMW
// on a num_ranks-sized histogram shared by every token in flight, which is
// where post-balance placement spent most of its time.
__device__ __forceinline__ int laser_read_rank_load(
    const int* __restrict__ rank_load,
    const int rank) {
    return *reinterpret_cast<const volatile int*>(rank_load + rank);
}

// Atomically increment a rank load only while it is below cap. Reserve once
// with atomicAdd and roll back an over-cap reservation instead of spinning on
// atomicCAS. Under heavy skew, thousands of movers can target the same rank;
// the CAS loop makes every failed contender repeatedly serialize on that one
// counter. Fetch-add gives each contender a unique position in one round trip,
// while the rollback preserves the final load <= cap invariant.
__device__ __forceinline__ bool laser_post_balance_claim_room(
    int* __restrict__ load,
    const int cap) {
    const int previous = atomicAdd(load, 1);
    if (previous < cap) {
        return true;
    }
    atomicSub(load, 1);
    return false;
}

// Atomically decrement a rank load only while it remains above cap. As above,
// use one reservation plus rollback rather than an open-ended CAS loop.
__device__ __forceinline__ bool laser_post_balance_claim_excess(
    int* __restrict__ load,
    const int cap) {
    const int previous = atomicSub(load, 1);
    if (previous > cap) {
        return true;
    }
    atomicAdd(load, 1);
    return false;
}

// One thread per assignment slot: fold the slot's owner rank into the initial
// per-rank load histogram. rank_load must be zeroed before launch.
template <typename IndType>
__global__ void laserPostBalanceCount(
    const IndType* __restrict__ topk_ids,
    const int* __restrict__ rank_of_expert,
    int* __restrict__ rank_load,
    const int num_rows,
    const int top_k,
    const int num_experts,
    const int num_ranks) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long n = static_cast<long>(num_rows) * top_k;
    if (i >= n) {
        return;
    }
    const int e = static_cast<int>(topk_ids[i]);
    int r = (e >= 0 && e < num_experts) ? rank_of_expert[e] : 0;
    if (r < 0) {
        r = 0;
    } else if (r >= num_ranks) {
        r = num_ranks - 1;
    }
    // Warp-aggregated atomics: lanes routing to the same rank do one atomicAdd
    // for the peer group instead of one atomicAdd each.
    const unsigned lane = threadIdx.x & 31u;
    const unsigned active = __activemask();
    const unsigned peers = __match_any_sync(active, r);
    const int leader = __ffs(static_cast<int>(peers)) - 1;
    if (static_cast<int>(lane) == leader) {
        atomicAdd(&rank_load[r], __popc(peers));
    }
}

// One warp per token: reconstruct the LASER C-to-M candidate subset. First it
// extracts the top max_candidates experts by gating prob that clear the t_fix
// threshold, with the baseline top_k always kept; then it keeps m_choices from
// that C pool using the same generated/explicit subsample noise convention as
// the assignment kernel. Re-deriving here lets post_balance_only keep a plain
// top-k first-stage assignment while still constraining moves to the LASER
// subset.
template <typename InputType, typename IndType, int CACHED_VALUES_PER_LANE = 0>
__global__ void laserPostBalanceDerivePools(
    const InputType* __restrict__ gating,
    const InputType* __restrict__ subsample_noise,
    const IndType* __restrict__ topk_ids,
    const int* __restrict__ rank_of_expert,
    int* __restrict__ pool_ids,
    float* __restrict__ pool_prob,
    const int num_rows,
    const int num_experts,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float t_fix,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    int* __restrict__ rank_load,
    const int num_ranks,
    const float capacity_factor,
    const float* __restrict__ capacity_factor_ptr,
    const int scoring_func,
    const bool deterministic_pool_cut) {
    // One warp per token (launched as such): lane L owns the strided experts
    // L, L+warp_size, ... . The per-thread work (row_max, row_sum, and each
    // selection pass) is split across the warp lanes and combined with
    // shuffles. The one-warp-per-token layout supplies far more resident work
    // than the old one-thread-per-token launch, which was severely
    // under-occupied (a single wave of ceil(num_rows/256) blocks on a
    // >100-SM GPU).
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const long m =
        static_cast<long>(blockIdx.x) * warps_per_block +
        (threadIdx.x / WARP_SIZE);
    const bool row_valid = m < num_rows;
    const int row_slot = threadIdx.x / WARP_SIZE;
    unsigned long long generated_row_seed =
        static_cast<unsigned long long>(subsample_seed);
    __shared__ unsigned long long generated_cta_seed_base;
    if (subsample_noise_is_generated && subsample_noise_is_device_counter) {
        if (threadIdx.x == 0) {
            const int rows_left =
                num_rows - static_cast<int>(blockIdx.x) * warps_per_block;
            const int rows_to_reserve =
                rows_left >= warps_per_block ? warps_per_block
                                             : max(rows_left, 0);
            generated_cta_seed_base =
                atomicAdd(
                    laser_seed_counter_ptr(subsample_noise),
                    static_cast<unsigned long long>(rows_to_reserve)) +
                0x9e3779b97f4a7c15ULL;
        }
        __syncthreads();
        if (row_valid) {
            generated_row_seed =
                generated_cta_seed_base +
                static_cast<unsigned long long>(row_slot);
        }
    }
    // Count ran immediately before this kernel on the same stream. If no rank
    // exceeds capacity, no placement can occur, so skip the expensive C-pass
    // row scans and leave the pool workspace untouched. One thread checks the
    // tiny rank histogram for the whole block.
    __shared__ int block_has_excess;
    __shared__ int block_cap;
    if (threadIdx.x == 0) {
        const long n = static_cast<long>(num_rows) * top_k;
        const int cap = laser_post_balance_cap(
            n, num_ranks, capacity_factor, capacity_factor_ptr);
        block_cap = cap;
        int has_excess = 0;
        for (int r = 0; r < num_ranks; ++r) {
            if (rank_load[r] > cap) {
                has_excess = 1;
                break;
            }
        }
        block_has_excess = has_excess;
        if (blockIdx.x == 0) {
            // The extra rank-load workspace slot carries this result across
            // the kernel boundary. Place can then return before per-token cap
            // calculation and slot scans on already-balanced batches.
            rank_load[num_ranks] = has_excess;
        }
    }
    __syncthreads();
    if (block_has_excess == 0) {
        return;
    }
    if (!row_valid) {  // whole warp shares m, so it exits together
        return;
    }
    // Only tokens holding at least one slot on an over-cap rank can shed
    // load: the over-cap set is fixed once Count has run (Place lets a rank
    // rise only to cap and fall only toward it), so a token that fails this
    // test can never pass Place's src-over-cap check and its pool is never
    // read. Skip the expensive extraction for it. The one -1 sentinel keeps
    // the (reused) pool workspace self-describing.
    bool slot_on_over_cap_rank = false;
    if (lane < top_k) {
        const int slot_expert = static_cast<int>(
            topk_ids[m * static_cast<long>(top_k) + lane]);
        int slot_rank = (slot_expert >= 0 && slot_expert < num_experts)
                            ? rank_of_expert[slot_expert]
                            : 0;
        if (slot_rank < 0) {
            slot_rank = 0;
        } else if (slot_rank >= num_ranks) {
            slot_rank = num_ranks - 1;
        }
        slot_on_over_cap_rank = rank_load[slot_rank] > block_cap;
    }
    if (__ballot_sync(0xffffffffu, slot_on_over_cap_rank) == 0u) {
        if (lane == 0) {
            pool_ids[m * static_cast<long>(m_choices)] = -1;
        }
        return;
    }

    const InputType* grow = gating + m * static_cast<long>(num_experts);
    const int sub_row_stride =
        subsample_noise_is_compact ? max_candidates : num_experts;
    const InputType* sub_row_ptr =
        subsample_noise_is_generated
            ? nullptr
            : subsample_noise + m * static_cast<long>(sub_row_stride);
    // Common MoE widths (8/64/128 experts) fit 1/2/4 values per lane. Cache
    // them once so row max, row sum, and every one of the C extraction rounds
    // reuse registers instead of rereading the same gating row C+2 times.
    float cached_values[CACHED_VALUES_PER_LANE > 0
                            ? CACHED_VALUES_PER_LANE
                            : 1];
    if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
        for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
            const int e = lane + i * WARP_SIZE;
            cached_values[i] =
                e < num_experts ? toFloat(grow[e]) : -FLT_MAX;
        }
    }
    float row_max = -FLT_MAX;
    if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
        for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
            const float v = cached_values[i];
            row_max = v > row_max ? v : row_max;
        }
    } else {
        for (int e = lane; e < num_experts; e += WARP_SIZE) {
            const float v = toFloat(grow[e]);
            row_max = v > row_max ? v : row_max;
        }
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float o = VLLM_SHFL_XOR_SYNC(row_max, off);
        row_max = o > row_max ? o : row_max;
    }
    float row_sum = 0.0f;
    if (scoring_func == kLaserScoringSoftmax) {
        if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
            for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e < num_experts) {
                    row_sum += expf(cached_values[i] - row_max);
                }
            }
        } else {
            for (int e = lane; e < num_experts; e += WARP_SIZE) {
                row_sum += expf(toFloat(grow[e]) - row_max);
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            row_sum += VLLM_SHFL_XOR_SYNC(row_sum, off);
        }
    }
    // Extract up to max_candidates experts by descending gating value. softmax
    // and sigmoid are both monotonic in the logit, so ranking by the raw value
    // matches ranking by prob; prob is materialized only for kept candidates.
    //
    // The experts are ordered by the strict total order "value descending,
    // expert-index ascending". Selecting the top max_candidates in that order
    // needs no membership set: each pass takes the largest expert strictly
    // *after* the previous pick in that order (index uniqueness makes it
    // strict). Each lane finds its strided-local best; a warp butterfly then
    // merges the lane bests into the global pick, so every lane holds the same
    // prev_val/prev_e for the next pass and lane 0 writes the result.
    int found = 0;
    int candidate_count = 0;
    float prev_val = 0.0f;
    int prev_e = -1;  // -1 sentinel: the first pass has no predecessor.
    const int early_ref = t_fix_use_topk_ref ? (top_k - 1) : 0;
    float early_ref_prob = 0.0f;
    int cand_ids[kMaxCandidatesSupported];
    float cand_probs[kMaxCandidatesSupported];
#pragma unroll
    for (int c = 0; c < kMaxCandidatesSupported; ++c) {
        cand_ids[c] = -1;
        cand_probs[c] = 0.0f;
    }
    for (int c = 0; c < max_candidates; ++c) {
        float best = -FLT_MAX;
        int best_e = -1;
        if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
            for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e >= num_experts) {
                    continue;
                }
                const float v = cached_values[i];
                if (prev_e >= 0 &&
                    !(v < prev_val || (v == prev_val && e > prev_e))) {
                    continue;
                }
                if (v > best ||
                    (v == best && (best_e < 0 || e < best_e))) {
                    best = v;
                    best_e = e;
                }
            }
        } else {
            for (int e = lane; e < num_experts; e += WARP_SIZE) {
                const float v = toFloat(grow[e]);
                // Skip anything at-or-before the previous pick in the total
                // order.
                if (prev_e >= 0 &&
                    !(v < prev_val || (v == prev_val && e > prev_e))) {
                    continue;
                }
                if (v > best ||
                    (v == best && (best_e < 0 || e < best_e))) {
                    best = v;
                    best_e = e;
                }
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = VLLM_SHFL_XOR_SYNC(best, off);
            const int oe = VLLM_SHFL_XOR_SYNC(best_e, off);
            // Take the other lane's pick iff it ranks strictly before ours in
            // the total order (a valid pick always beats an invalid one).
            if (oe >= 0 &&
                (best_e < 0 || ov > best || (ov == best && oe < best_e))) {
                best = ov;
                best_e = oe;
            }
        }
        if (best_e < 0) {  // fewer than max_candidates experts exist
            cand_ids[c] = -1;
            cand_probs[c] = 0.0f;
            continue;
        }
        prev_val = best;
        prev_e = best_e;
        const float prob = (scoring_func == kLaserScoringSigmoid)
                               ? laser_sigmoid_accurate(best)
                               : expf(best - row_max) / row_sum;
        if (c == early_ref) {
            early_ref_prob = prob;
        }
        if (c >= top_k && prob < t_fix * early_ref_prob) {
            // Values are descending, so every later candidate also fails
            // the t_fix threshold -- the same early stop the wide kernel
            // already takes. The post-loop filter below then sees only -1s.
            break;
        }
        ++found;
        cand_ids[c] = best_e;
        cand_probs[c] = prob;
    }
    // t_fix threshold anchored on the reference candidate (s(1) or s(k));
    // candidates past the baseline top_k that fall below it leave the pool.
    const int ref = t_fix_use_topk_ref ? (top_k - 1) : 0;
    const float ref_prob = (ref < found) ? cand_probs[ref] : 0.0f;
    const float threshold = t_fix * ref_prob;
    for (int c = 0; c < max_candidates; ++c) {
        if (c >= top_k && cand_ids[c] >= 0 && cand_probs[c] < threshold) {
            cand_ids[c] = -1;
        }
        if (cand_ids[c] >= 0) {
            candidate_count += 1;
        }
    }

    const long out_base = m * static_cast<long>(m_choices);
    if (candidate_count <= m_choices) {
        // Fast path: every surviving candidate fits, emit them in candidate
        // order. Cheap and serial on lane 0 (the candidate arrays are on every
        // lane, so lane 0's copy is authoritative).
        if (lane == 0) {
            int out = 0;
            for (int c = 0; c < max_candidates && out < m_choices; ++c) {
                if (cand_ids[c] < 0) {
                    continue;
                }
                pool_ids[out_base + out] = cand_ids[c];
                pool_prob[out_base + out] = cand_probs[c];
                ++out;
            }
            for (; out < m_choices; ++out) {
                pool_ids[out_base + out] = -1;
                pool_prob[out_base + out] = 0.0f;
            }
        }
    } else {
        // Warp-parallel subsample selection. Lane c owns candidate c (c <
        // max_candidates <= 16); every lane already holds the full cand_ids /
        // cand_probs from the extraction butterfly, so each lane reads only its
        // own entry. Each of the m_choices rounds does one warp butterfly that
        // picks the highest-noise unselected candidate, ties -> lowest index,
        // exactly matching the old lane-0 serial scan. The noise loads are now
        // one-per-lane instead of a serial max_candidates-long scan on lane 0.
        const bool owns = lane < max_candidates && cand_ids[lane] >= 0;
        const int sub_idx =
            subsample_noise_is_compact ? lane : (owns ? cand_ids[lane] : 0);
        const float my_noise =
            owns ? (deterministic_pool_cut
                        ? static_cast<float>(max_candidates - lane) /
                              static_cast<float>(max_candidates + 1)
                    : subsample_noise_is_generated
                        ? laser_generated_subsample_noise(
                              generated_row_seed, static_cast<int>(m), lane)
                        : toFloat(sub_row_ptr[sub_idx]))
                 : kNegInf;
        uint32_t selected_mask = 0u;
        for (int s = 0; s < m_choices; ++s) {
            const bool avail = owns && ((selected_mask >> lane) & 1u) == 0u;
            float noise = avail ? my_noise : kNegInf;
            int cc = avail ? lane : -1;
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float on = VLLM_SHFL_XOR_SYNC(noise, off);
                const int oc = VLLM_SHFL_XOR_SYNC(cc, off);
                // Take the other lane iff it ranks strictly before ours by
                // (noise desc, index asc); an invalid pick (oc<0) never wins.
                if (oc >= 0 &&
                    (cc < 0 || on > noise || (on == noise && oc < cc))) {
                    noise = on;
                    cc = oc;
                }
            }
            if (cc >= 0 && noise > kNegInf * 0.5f) {
                selected_mask |= (1u << cc);  // identical on every lane
                if (lane == 0) {
                    pool_ids[out_base + s] = cand_ids[cc];
                    pool_prob[out_base + s] = cand_probs[cc];
                }
            } else if (lane == 0) {
                pool_ids[out_base + s] = -1;
                pool_prob[out_base + s] = 0.0f;
            }
        }
    }
}

// Width-specialized post-balance pool reconstruction for 16 < C <= 64.
// Unlike the C<=16 kernel above, candidates are distributed across the warp:
// lane L owns candidate L and, when needed, L+warp_size. This keeps only one
// or two ids/probabilities per lane instead of replicating a C-sized array in
// every thread. Since candidates are extracted in descending probability,
// the first post-top-k value below the t_fix threshold proves that every later
// value is also ineligible, so the expensive top-C loop can stop early.
template <
    typename InputType,
    typename IndType,
    int MAX_CANDIDATES,
    int CACHED_VALUES_PER_LANE = 0>
__global__ void laserPostBalanceDerivePoolsWide(
    const InputType* __restrict__ gating,
    const InputType* __restrict__ subsample_noise,
    const IndType* __restrict__ topk_ids,
    const int* __restrict__ rank_of_expert,
    int* __restrict__ pool_ids,
    float* __restrict__ pool_prob,
    const int num_rows,
    const int num_experts,
    const int top_k,
    const int max_candidates,
    const int m_choices,
    const float t_fix,
    const bool t_fix_use_topk_ref,
    const bool subsample_noise_is_compact,
    const bool subsample_noise_is_generated,
    const bool subsample_noise_is_device_counter,
    const uint64_t subsample_seed,
    int* __restrict__ rank_load,
    const int num_ranks,
    const float capacity_factor,
    const float* __restrict__ capacity_factor_ptr,
    const int scoring_func,
    const bool deterministic_pool_cut) {
    static_assert(
        MAX_CANDIDATES == 32 || MAX_CANDIDATES == 64,
        "wide post-balance derive supports C=32 or C=64 specializations");

    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const long m =
        static_cast<long>(blockIdx.x) * warps_per_block +
        (threadIdx.x / WARP_SIZE);
    const bool row_valid = m < num_rows;
    const int row_slot = threadIdx.x / WARP_SIZE;
    unsigned long long generated_row_seed =
        static_cast<unsigned long long>(subsample_seed);
    __shared__ unsigned long long generated_cta_seed_base;
    if (subsample_noise_is_generated && subsample_noise_is_device_counter) {
        if (threadIdx.x == 0) {
            const int rows_left =
                num_rows - static_cast<int>(blockIdx.x) * warps_per_block;
            const int rows_to_reserve =
                rows_left >= warps_per_block ? warps_per_block
                                             : max(rows_left, 0);
            generated_cta_seed_base =
                atomicAdd(
                    laser_seed_counter_ptr(subsample_noise),
                    static_cast<unsigned long long>(rows_to_reserve)) +
                0x9e3779b97f4a7c15ULL;
        }
        __syncthreads();
        if (row_valid) {
            generated_row_seed =
                generated_cta_seed_base +
                static_cast<unsigned long long>(row_slot);
        }
    }

    // Preserve the existing balanced-batch fast exit. The extra rank-load slot
    // communicates this CTA-independent result to the placement kernel.
    __shared__ int block_has_excess;
    __shared__ int block_cap;
    if (threadIdx.x == 0) {
        const long n = static_cast<long>(num_rows) * top_k;
        const int cap = laser_post_balance_cap(
            n, num_ranks, capacity_factor, capacity_factor_ptr);
        block_cap = cap;
        int has_excess = 0;
        for (int r = 0; r < num_ranks; ++r) {
            if (rank_load[r] > cap) {
                has_excess = 1;
                break;
            }
        }
        block_has_excess = has_excess;
        if (blockIdx.x == 0) {
            rank_load[num_ranks] = has_excess;
        }
    }
    __syncthreads();
    if (block_has_excess == 0) {
        return;
    }
    if (!row_valid) {
        return;
    }

    // Only tokens holding at least one slot on an over-cap rank can shed
    // load: the over-cap set is fixed once Count has run (Place lets a rank
    // rise only to cap and fall only toward it), so a token that fails this
    // test can never pass Place's src-over-cap check and its pool is never
    // read. Skip the expensive extraction for it. The one -1 sentinel keeps
    // the (reused) pool workspace self-describing.
    bool slot_on_over_cap_rank = false;
    if (lane < top_k) {
        const int slot_expert = static_cast<int>(
            topk_ids[m * static_cast<long>(top_k) + lane]);
        int slot_rank = (slot_expert >= 0 && slot_expert < num_experts)
                            ? rank_of_expert[slot_expert]
                            : 0;
        if (slot_rank < 0) {
            slot_rank = 0;
        } else if (slot_rank >= num_ranks) {
            slot_rank = num_ranks - 1;
        }
        slot_on_over_cap_rank = rank_load[slot_rank] > block_cap;
    }
    if (__ballot_sync(0xffffffffu, slot_on_over_cap_rank) == 0u) {
        if (lane == 0) {
            pool_ids[m * static_cast<long>(m_choices)] = -1;
        }
        return;
    }

    const InputType* grow = gating + m * static_cast<long>(num_experts);
    const int sub_row_stride =
        subsample_noise_is_compact ? max_candidates : num_experts;
    const InputType* sub_row_ptr =
        subsample_noise_is_generated
            ? nullptr
            : subsample_noise + m * static_cast<long>(sub_row_stride);

    float cached_values[CACHED_VALUES_PER_LANE > 0
                            ? CACHED_VALUES_PER_LANE
                            : 1];
    if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
        for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
            const int e = lane + i * WARP_SIZE;
            cached_values[i] =
                e < num_experts ? toFloat(grow[e]) : -FLT_MAX;
        }
    }

    float row_max = -FLT_MAX;
    if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
        for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
            const float v = cached_values[i];
            row_max = v > row_max ? v : row_max;
        }
    } else {
        for (int e = lane; e < num_experts; e += WARP_SIZE) {
            const float v = toFloat(grow[e]);
            row_max = v > row_max ? v : row_max;
        }
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float o = VLLM_SHFL_XOR_SYNC(row_max, off);
        row_max = o > row_max ? o : row_max;
    }

    float row_sum = 0.0f;
    if (scoring_func == kLaserScoringSoftmax) {
        if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
            for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e < num_experts) {
                    row_sum += expf(cached_values[i] - row_max);
                }
            }
        } else {
            for (int e = lane; e < num_experts; e += WARP_SIZE) {
                row_sum += expf(toFloat(grow[e]) - row_max);
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            row_sum += VLLM_SHFL_XOR_SYNC(row_sum, off);
        }
    }

    // A lane owns at most two candidate records. Scalars avoid runtime-indexed
    // C-sized arrays and the resulting local-memory/stack pressure.
    int cand_id0 = -1;
    float cand_prob0 = 0.0f;
    int cand_id1 = -1;
    float cand_prob1 = 0.0f;
    int candidate_count = 0;
    float prev_val = 0.0f;
    int prev_e = -1;
    const int ref = t_fix_use_topk_ref ? (top_k - 1) : 0;
    float ref_prob = 0.0f;

    for (int c = 0; c < max_candidates; ++c) {
        float best = -FLT_MAX;
        int best_e = -1;
        if constexpr (CACHED_VALUES_PER_LANE > 0) {
#pragma unroll
            for (int i = 0; i < CACHED_VALUES_PER_LANE; ++i) {
                const int e = lane + i * WARP_SIZE;
                if (e >= num_experts) {
                    continue;
                }
                const float v = cached_values[i];
                if (prev_e >= 0 &&
                    !(v < prev_val || (v == prev_val && e > prev_e))) {
                    continue;
                }
                if (v > best ||
                    (v == best && (best_e < 0 || e < best_e))) {
                    best = v;
                    best_e = e;
                }
            }
        } else {
            for (int e = lane; e < num_experts; e += WARP_SIZE) {
                const float v = toFloat(grow[e]);
                if (prev_e >= 0 &&
                    !(v < prev_val || (v == prev_val && e > prev_e))) {
                    continue;
                }
                if (v > best ||
                    (v == best && (best_e < 0 || e < best_e))) {
                    best = v;
                    best_e = e;
                }
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ov = VLLM_SHFL_XOR_SYNC(best, off);
            const int oe = VLLM_SHFL_XOR_SYNC(best_e, off);
            if (oe >= 0 &&
                (best_e < 0 || ov > best || (ov == best && oe < best_e))) {
                best = ov;
                best_e = oe;
            }
        }
        if (best_e < 0) {
            break;
        }

        prev_val = best;
        prev_e = best_e;
        const float prob = (scoring_func == kLaserScoringSigmoid)
                               ? laser_sigmoid_accurate(best)
                               : expf(best - row_max) / row_sum;
        if (c == ref) {
            ref_prob = prob;
        }
        if (c >= top_k && prob < t_fix * ref_prob) {
            // Scores are descending, so every later candidate also fails.
            break;
        }

        if ((c & (WARP_SIZE - 1)) == lane) {
            if (c < WARP_SIZE) {
                cand_id0 = best_e;
                cand_prob0 = prob;
            } else if (MAX_CANDIDATES > WARP_SIZE) {
                cand_id1 = best_e;
                cand_prob1 = prob;
            }
        }
        ++candidate_count;
    }

    const long out_base = m * static_cast<long>(m_choices);
    if (candidate_count <= m_choices) {
        // Qualified candidates are a dense prefix. Write the prefix in
        // parallel and one sentinel; placement stops there, so the unused tail
        // need not be initialized on every routing call.
        if (lane < candidate_count) {
            pool_ids[out_base + lane] = cand_id0;
            pool_prob[out_base + lane] = cand_prob0;
        }
        if (MAX_CANDIDATES > WARP_SIZE) {
            const int c1 = lane + WARP_SIZE;
            if (c1 < candidate_count) {
                pool_ids[out_base + c1] = cand_id1;
                pool_prob[out_base + c1] = cand_prob1;
            }
        }
        if (lane == 0 && candidate_count < m_choices) {
            pool_ids[out_base + candidate_count] = -1;
            pool_prob[out_base + candidate_count] = 0.0f;
        }
        return;
    }

    // The rare C->M subsample path supports up to two candidates per lane.
    // Each lane first picks its better unselected local candidate, then one
    // warp butterfly chooses the global winner. Selection state is lane-local,
    // so a cross-warp bit mask is unnecessary for C=64.
    const bool owns0 = lane < candidate_count;
    const int c1 = lane + WARP_SIZE;
    const bool owns1 =
        MAX_CANDIDATES > WARP_SIZE && c1 < candidate_count;
    float noise0 = kNegInf;
    float noise1 = kNegInf;
    if (owns0) {
        const int sub_idx =
            subsample_noise_is_compact ? lane : cand_id0;
        noise0 = deterministic_pool_cut
                     ? static_cast<float>(max_candidates - lane) /
                           static_cast<float>(max_candidates + 1)
                 : subsample_noise_is_generated
                     ? laser_generated_subsample_noise(
                           generated_row_seed, static_cast<int>(m), lane)
                     : toFloat(sub_row_ptr[sub_idx]);
    }
    if (owns1) {
        const int sub_idx =
            subsample_noise_is_compact ? c1 : cand_id1;
        noise1 = deterministic_pool_cut
                     ? static_cast<float>(max_candidates - c1) /
                           static_cast<float>(max_candidates + 1)
                 : subsample_noise_is_generated
                     ? laser_generated_subsample_noise(
                           generated_row_seed, static_cast<int>(m), c1)
                     : toFloat(sub_row_ptr[sub_idx]);
    }
    if (!(noise0 > kNegInf * 0.5f)) {
        noise0 = kNegInf;
    }
    if (!(noise1 > kNegInf * 0.5f)) {
        noise1 = kNegInf;
    }

    // Keeping M of C by repeated argmax costs M butterfly rounds, and lane 0
    // then writes all M entries serially. When M is more than half of C -- the
    // served pb-only pool is 22 of 32 -- evicting the weakest C - M yields the
    // same pool membership in a third of the rounds, and the survivors can be
    // placed in parallel with a ballot prefix count. Pool order becomes
    // probability-descending rather than noise-descending; placement ranks
    // candidates by (rank load, probability), so order only breaks exact ties.
    const int evict_count = candidate_count - m_choices;
    if (evict_count > 0 && evict_count < m_choices) {
        bool evicted0 = false;
        bool evicted1 = false;
        for (int e = 0; e < evict_count; ++e) {
            float worst = kPosInf;
            int cc = -1;
            if (owns0 && !evicted0) {
                worst = noise0;
                cc = lane;
            }
            if (owns1 && !evicted1 &&
                (cc < 0 || noise1 < worst ||
                 (noise1 == worst && c1 > cc))) {
                worst = noise1;
                cc = c1;
            }
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float on = VLLM_SHFL_XOR_SYNC(worst, off);
                const int oc = VLLM_SHFL_XOR_SYNC(cc, off);
                // Selecting top-M keeps the lowest index on a tie, so
                // eviction drops the highest index on a tie.
                if (oc >= 0 &&
                    (cc < 0 || on < worst || (on == worst && oc > cc))) {
                    worst = on;
                    cc = oc;
                }
            }
            if (cc < 0) {
                break;
            }
            const int owner = cc & (WARP_SIZE - 1);
            if (lane == owner) {
                if (cc < WARP_SIZE) {
                    evicted0 = true;
                } else {
                    evicted1 = true;
                }
            }
        }
        const uint32_t survivors0 =
            __ballot_sync(0xffffffffu, owns0 && !evicted0);
        const uint32_t survivors1 =
            __ballot_sync(0xffffffffu, owns1 && !evicted1);
        const uint32_t below = (1u << lane) - 1u;
        const int survivors0_count = __popc(survivors0);
        if (owns0 && !evicted0) {
            const int out = __popc(survivors0 & below);
            pool_ids[out_base + out] = cand_id0;
            pool_prob[out_base + out] = cand_prob0;
        }
        if (owns1 && !evicted1) {
            const int out = survivors0_count + __popc(survivors1 & below);
            pool_ids[out_base + out] = cand_id1;
            pool_prob[out_base + out] = cand_prob1;
        }
        const int written = survivors0_count + __popc(survivors1);
        for (int s = written + lane; s < m_choices; s += WARP_SIZE) {
            pool_ids[out_base + s] = -1;
            pool_prob[out_base + s] = 0.0f;
        }
        return;
    }

    bool selected0 = false;
    bool selected1 = false;
    for (int s = 0; s < m_choices; ++s) {
        float noise = kNegInf;
        int cc = -1;
        if (owns0 && !selected0) {
            noise = noise0;
            cc = lane;
        }
        if (owns1 && !selected1 &&
            (cc < 0 || noise1 > noise ||
             (noise1 == noise && c1 < cc))) {
            noise = noise1;
            cc = c1;
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float on = VLLM_SHFL_XOR_SYNC(noise, off);
            const int oc = VLLM_SHFL_XOR_SYNC(cc, off);
            if (oc >= 0 &&
                (cc < 0 || on > noise || (on == noise && oc < cc))) {
                noise = on;
                cc = oc;
            }
        }

        if (!(cc >= 0 && noise > kNegInf * 0.5f)) {
            if (lane == 0) {
                pool_ids[out_base + s] = -1;
                pool_prob[out_base + s] = 0.0f;
            }
            break;
        }

        const int owner = cc & (WARP_SIZE - 1);
        int owner_id = cand_id0;
        float owner_prob = cand_prob0;
        if (MAX_CANDIDATES > WARP_SIZE) {
            if (cc >= WARP_SIZE) {
                owner_id = cand_id1;
                owner_prob = cand_prob1;
            }
        }
        const int winner_id = VLLM_SHFL_SYNC(owner_id, owner);
        const float winner_prob = VLLM_SHFL_SYNC(owner_prob, owner);
        if (lane == owner) {
            if (cc < WARP_SIZE) {
                selected0 = true;
            } else {
                selected1 = true;
            }
        }
        if (lane == 0) {
            pool_ids[out_base + s] = winner_id;
            pool_prob[out_base + s] = winner_prob;
        }
    }
}

template <typename InputType, typename IndType, int CACHED_VALUES_PER_LANE>
void launchLaserPostBalanceDerivePoolsCached(
    const InputType* gating,
    const InputType* subsample_noise,
    const IndType* topk_ids,
    const int* rank_of_expert,
    int* pool_ids,
    float* pool_prob,
    int num_rows,
    int num_experts,
    int top_k,
    int max_candidates,
    int m_choices,
    float t_fix,
    bool t_fix_use_topk_ref,
    bool subsample_noise_is_compact,
    bool subsample_noise_is_generated,
    bool subsample_noise_is_device_counter,
    uint64_t subsample_seed,
    int* rank_load,
    int num_ranks,
    float capacity_factor,
    const float* capacity_factor_ptr,
    int scoring_func,
    bool deterministic_pool_cut,
    cudaStream_t stream) {
    constexpr int TPB = 256;
    const int warps_per_tpb = TPB / WARP_SIZE;
    const int dblk = (num_rows + warps_per_tpb - 1) / warps_per_tpb;
#define POST_BALANCE_DERIVE_ARGS                                         \
    gating, subsample_noise, topk_ids, rank_of_expert, pool_ids,         \
        pool_prob, num_rows, num_experts,                                \
        top_k, max_candidates, m_choices, t_fix, t_fix_use_topk_ref,     \
        subsample_noise_is_compact, subsample_noise_is_generated,        \
        subsample_noise_is_device_counter, subsample_seed, rank_load,    \
        num_ranks, capacity_factor, capacity_factor_ptr, scoring_func,   \
        deterministic_pool_cut
    if (max_candidates <= kMaxCandidatesSupported) {
        laserPostBalanceDerivePools<InputType, IndType,
                                    CACHED_VALUES_PER_LANE>
            <<<dblk, TPB, 0, stream>>>(POST_BALANCE_DERIVE_ARGS);
    } else if (max_candidates <= 32) {
        laserPostBalanceDerivePoolsWide<
            InputType, IndType, 32, CACHED_VALUES_PER_LANE>
            <<<dblk, TPB, 0, stream>>>(POST_BALANCE_DERIVE_ARGS);
    } else {
        laserPostBalanceDerivePoolsWide<
            InputType, IndType, 64, CACHED_VALUES_PER_LANE>
            <<<dblk, TPB, 0, stream>>>(POST_BALANCE_DERIVE_ARGS);
    }
#undef POST_BALANCE_DERIVE_ARGS
}

// Shared by the production driver and the standalone benchmark harness so
// correctness/performance checks exercise the exact same width dispatch.
template <typename InputType, typename IndType>
void launchLaserPostBalanceDerivePools(
    const InputType* gating,
    const InputType* subsample_noise,
    const IndType* topk_ids,
    const int* rank_of_expert,
    int* pool_ids,
    float* pool_prob,
    int num_rows,
    int num_experts,
    int top_k,
    int max_candidates,
    int m_choices,
    float t_fix,
    bool t_fix_use_topk_ref,
    bool subsample_noise_is_compact,
    bool subsample_noise_is_generated,
    bool subsample_noise_is_device_counter,
    uint64_t subsample_seed,
    int* rank_load,
    int num_ranks,
    float capacity_factor,
    const float* capacity_factor_ptr,
    int scoring_func,
    bool deterministic_pool_cut,
    cudaStream_t stream) {
    TORCH_CHECK(max_candidates > 0 &&
                    max_candidates <= kMaxPostBalanceCandidatesSupported,
                "post-balance derive max_candidates must be in [1, ",
                kMaxPostBalanceCandidatesSupported, "], got ",
                max_candidates);
    TORCH_CHECK(m_choices > 0 && m_choices <= max_candidates &&
                    m_choices <= kMaxPostBalanceMChoicesSupported,
                "post-balance derive m_choices must be in [1, ",
                MIN(max_candidates, kMaxPostBalanceMChoicesSupported),
                "], got ", m_choices);

#define LAUNCH_POST_BALANCE_DERIVE(CACHED_VALUES)                         \
    launchLaserPostBalanceDerivePoolsCached<                              \
        InputType, IndType, CACHED_VALUES>(                               \
        gating, subsample_noise, topk_ids, rank_of_expert, pool_ids,      \
        pool_prob, num_rows,                                              \
        num_experts, top_k, max_candidates, m_choices, t_fix,             \
        t_fix_use_topk_ref, subsample_noise_is_compact,                   \
        subsample_noise_is_generated, subsample_noise_is_device_counter,  \
        subsample_seed, rank_load, num_ranks, capacity_factor,            \
        capacity_factor_ptr, scoring_func, deterministic_pool_cut,        \
        stream)
    if (num_experts <= 32) {
        LAUNCH_POST_BALANCE_DERIVE(1);
    } else if (num_experts <= 64) {
        LAUNCH_POST_BALANCE_DERIVE(2);
    } else if (num_experts <= 128) {
        LAUNCH_POST_BALANCE_DERIVE(4);
    } else {
        LAUNCH_POST_BALANCE_DERIVE(0);
    }
#undef LAUNCH_POST_BALANCE_DERIVE
}

// One thread per token. A warp-per-token variant that parallelised the pool
// scan across lanes was tried and reverted: it cut placement from 212us to
// 97us but badly degraded rebalancing quality (Qwen 32-rank post-balance
// imbalance drifted 2.24 from the deterministic reference instead of 0.03),
// because spreading each token over a warp changes the order in which tokens
// claim rank capacity. The unit tests did not catch it -- they check the
// capacity contract and conservation, not how well the stage actually
// balances -- so validate_kernel_vs_replay is the gate for any retry.
//
// One thread per token. Consider that token's current slots from weakest to
// strongest. For each slot on a rank still above cap, choose the highest-prob
// nonduplicate pool expert on the currently least-loaded rank with room. The
// destination increment is reserved first, followed by the source decrement;
// a lost source race releases the destination reservation. Consequently every
// successful rewrite preserves the total assignment count and no destination
// can cross cap. A heavy source can remain above cap when its token pools offer
// insufficient cross-rank alternatives or when a best-effort parallel race
// exhausts the immediately visible rooms.
template <typename IndType>
__global__ void laserPostBalancePlace(
    IndType* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    float* __restrict__ counts,
    int* __restrict__ rank_load,
    const int* __restrict__ rank_of_expert,
    const int* __restrict__ pool_ids,
    const float* __restrict__ pool_prob,
    const int num_rows,
    const int top_k,
    const int num_experts,
    const int pool_width,
    const int num_ranks,
    const float capacity_factor,
    const float* __restrict__ capacity_factor_ptr,
    const bool accuracy_first,
    const bool update_counts) {
    const long m = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (rank_load[num_ranks] == 0) {
        return;
    }
    if (m >= num_rows) {
        return;
    }
    const long id_base = m * static_cast<long>(top_k);
    const long pool_base = m * static_cast<long>(pool_width);
    const long n = static_cast<long>(num_rows) * top_k;
    const int cap = laser_post_balance_cap(
        n, num_ranks, capacity_factor, capacity_factor_ptr);
    // Two ranks leave exactly one destination: the candidate scan below drops
    // everything with rr == src, so every survivor sits on the other rank. A
    // lost claim there means that rank is at cap, and a rescan can only
    // re-find it -- or chase a transient rollback from a racing mover whose
    // source claim failed. Retrying for that is a bad trade at two ranks,
    // where every contender's add/sub lands on one load counter: it doubles
    // the traffic on the hotspot to salvage a race. Stop after the first lost
    // claim instead, bounding the slot at one scan and one claim. With three
    // or more ranks the rescan has genuinely different ranks to try, which is
    // what the retry is for, so the loop is unchanged there.
    const bool single_destination_rank = (num_ranks == 2);

    // This thread is the sole writer of its token's slots, so one register
    // copy stays coherent for the kernel's lifetime and replaces the O(K^2)
    // weakest-scan re-reads and the per-attempt id snapshots from global
    // memory. top_k is bounded by kMaxTopKSupported before launch.
    float slot_w[kMaxTopKSupported];
    int slot_e[kMaxTopKSupported];
#pragma unroll
    for (int kk = 0; kk < kMaxTopKSupported; ++kk) {
        slot_w[kk] = kk < top_k ? topk_weights[id_base + kk] : FLT_MAX;
        slot_e[kk] =
            kk < top_k ? static_cast<int>(topk_ids[id_base + kk]) : -1;
    }

    uint32_t considered = 0u;
    for (int pass = 0; pass < top_k; ++pass) {
        int k = -1;
        float weakest = FLT_MAX;
        for (int kk = 0; kk < top_k; ++kk) {
            if ((considered & (1u << kk)) != 0u) {
                continue;
            }
            float weight = slot_w[kk];
            if (!(weight >= 0.0f)) {
                weight = -FLT_MAX;  // non-finite/negative is weakest
            }
            if (k < 0 || weight < weakest ||
                (weight == weakest && kk > k)) {
                k = kk;
                weakest = weight;
            }
        }
        if (k < 0) {
            break;
        }
        considered |= (1u << k);

        const int cur = slot_e[k];
        if (cur < 0 || cur >= num_experts) {
            continue;
        }
        const int src = rank_of_expert[cur];
        if (src < 0 || src >= num_ranks ||
            laser_read_rank_load(rank_load, src) <= cap) {
            continue;
        }

        // A failed claim means another token filled that room. Re-scan live
        // loads so a different rank can be tried in this same pass.
        for (int attempt = 0; attempt < pool_width; ++attempt) {
            int best_rank = -1;
            int best_load = 0;
            int best_e = -1;
            float best_prob = 0.0f;
            for (int c = 0; c < pool_width; ++c) {
                const int e = pool_ids[pool_base + c];
                // DerivePools emits a dense valid prefix followed by one -1
                // sentinel. Avoid scanning the M-sized scratch tail when the
                // t_fix-qualified pool is much smaller than m_choices.
                if (e < 0) {
                    break;
                }
                if (e >= num_experts) {
                    continue;
                }
                const int rr = rank_of_expert[e];
                if (rr < 0 || rr >= num_ranks || rr == src) {
                    continue;
                }
                bool dup = false;
#pragma unroll
                for (int kk = 0; kk < kMaxTopKSupported; ++kk) {
                    if (slot_e[kk] == e) {
                        dup = true;
                    }
                }
                if (dup) {
                    continue;
                }
                const int load = laser_read_rank_load(rank_load, rr);
                if (load >= cap) {
                    continue;
                }
                const float prob = pool_prob[pool_base + c];
                // Default: shed to the least-loaded rank with room, prob as
                // the tie-break. accuracy_first inverts the ordering: any
                // under-cap destination satisfies the capacity contract, so
                // preferring the highest-prob candidate preserves more score
                // mass at the same post-balance straggler load. Gated on
                // validate_kernel_vs_replay like every placement change.
                const bool better =
                    best_e < 0 ||
                    (accuracy_first
                         ? (prob > best_prob ||
                            (prob == best_prob && load < best_load) ||
                            (prob == best_prob && load == best_load &&
                             e < best_e))
                         : (load < best_load ||
                            (load == best_load && prob > best_prob) ||
                            (load == best_load && prob == best_prob &&
                             e < best_e)));
                if (better) {
                    best_rank = rr;
                    best_load = load;
                    best_e = e;
                    best_prob = prob;
                }
            }
            if (best_e < 0) {
                break;
            }

            if (!laser_post_balance_claim_room(
                    &rank_load[best_rank], cap)) {
                if (single_destination_rank) {
                    break;
                }
                continue;
            }
            if (!laser_post_balance_claim_excess(&rank_load[src], cap)) {
                atomicSub(&rank_load[best_rank], 1);
                break;
            }

            topk_ids[id_base + k] = static_cast<IndType>(best_e);
            topk_weights[id_base + k] = best_prob;
            slot_e[k] = best_e;
            slot_w[k] = best_prob;
            if (update_counts) {
                atomicAdd(&counts[cur], -1.0f);
                atomicAdd(&counts[best_e], 1.0f);
            }
            break;
        }
    }
}

// Optional fused epilogue: renormalize each row's top_k weights to sum to 1.
// Replaces the two eager Python launches (sum + div) per routing call; runs
// after post-balancing so rewritten slot weights are included. A zero row sum
// (pathological all-zero weights) is left untouched instead of producing
// NaNs, which is the only intended deviation from the Python sum/div_ pair.
__global__ void laserRenormalizeRows(
    float* __restrict__ topk_weights,
    const int num_rows,
    const int top_k) {
    const long row = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= num_rows) {
        return;
    }
    float* w = topk_weights + row * static_cast<long>(top_k);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum += w[k];
    }
    if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int k = 0; k < top_k; ++k) {
            w[k] *= inv;
        }
    }
}

} // namespace moe
} // namespace vllm

namespace {

std::atomic<uint64_t> g_laser_subsample_seed_counter{0};

uint64_t next_laser_subsample_seed() {
    return g_laser_subsample_seed_counter.fetch_add(
               1,
               std::memory_order_relaxed) +
           0x9e3779b97f4a7c15ULL;
}

} // namespace

// C++ bindings

template <typename ComputeType>
void dispatch_laser_routing_launch(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_indices,
    torch::Tensor& counts,
    torch::Tensor& gating_output,
    torch::Tensor& loads,
    torch::Tensor& locality_costs,
    torch::Tensor& expert_locality_ranks,
    torch::Tensor& token_owner_ranks,
    torch::Tensor& select_noise,
    torch::Tensor& subsample_noise,
    int num_rows,
    int num_experts,
    int top_k,
    int max_candidates,
    int m_choices,
    float epsilon_high,
    float t_fix,
    float load_scale_factor,
    float locality_penalty_scale,
    bool is_random_mode,
    bool use_token_locality,
    bool minimize_fanout,
    int fanout_source_rank,
    const vllm::moe::LaserTokenTierParams token_tiers,
    bool t_fix_use_topk_ref,
    bool comm_cost_only,
    bool subsample_noise_is_compact,
    bool subsample_noise_is_generated,
    bool subsample_noise_is_device_counter,
    uint64_t subsample_seed,
    int scoring_func,
    int freeze_top_slots,
    bool stratified_pool,
    bool deterministic_pool_cut,
    cudaStream_t stream)
{
    // An empty select_noise means the kernel generates it per (row, expert)
    // from the shared per-row seed instead of reading a dense tensor.
    const void* select_noise_raw =
        select_noise.numel() == 0 ? nullptr : select_noise.data_ptr();
    if (topk_indices.scalar_type() == at::ScalarType::Int) {
        if (comm_cost_only) {
            vllm::moe::laserRoutingKernelLauncher<true, int, ComputeType>(
                reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
                reinterpret_cast<const ComputeType*>(select_noise_raw),
                reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
                loads.data_ptr<float>(),
                locality_costs.data_ptr<float>(),
                expert_locality_ranks.data_ptr<int>(),
                token_owner_ranks.data_ptr<int>(),
                topk_weights.data_ptr<float>(),
                topk_indices.data_ptr<int>(),
                counts.data_ptr<float>(),
                num_rows, num_experts, top_k, max_candidates, m_choices,
                epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
                is_random_mode, use_token_locality, minimize_fanout,
                fanout_source_rank, token_tiers, t_fix_use_topk_ref,
                subsample_noise_is_compact,
                subsample_noise_is_generated, subsample_noise_is_device_counter,
                subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
            return;
        }
        vllm::moe::laserRoutingKernelLauncher<false, int, ComputeType>(
            reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
            reinterpret_cast<const ComputeType*>(select_noise_raw),
            reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
            loads.data_ptr<float>(),
            locality_costs.data_ptr<float>(),
            expert_locality_ranks.data_ptr<int>(),
            token_owner_ranks.data_ptr<int>(),
            topk_weights.data_ptr<float>(),
            topk_indices.data_ptr<int>(),
            counts.data_ptr<float>(),
            num_rows, num_experts, top_k, max_candidates, m_choices,
            epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
            is_random_mode, use_token_locality, minimize_fanout,
            fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
    } else if (topk_indices.scalar_type() == at::ScalarType::UInt32) {
        if (comm_cost_only) {
            vllm::moe::laserRoutingKernelLauncher<true, uint32_t, ComputeType>(
                reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
                reinterpret_cast<const ComputeType*>(select_noise_raw),
                reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
                loads.data_ptr<float>(),
                locality_costs.data_ptr<float>(),
                expert_locality_ranks.data_ptr<int>(),
                token_owner_ranks.data_ptr<int>(),
                topk_weights.data_ptr<float>(),
                topk_indices.data_ptr<uint32_t>(),
                counts.data_ptr<float>(),
                num_rows, num_experts, top_k, max_candidates, m_choices,
                epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
                is_random_mode, use_token_locality, minimize_fanout,
                fanout_source_rank, token_tiers, t_fix_use_topk_ref,
                subsample_noise_is_compact,
                subsample_noise_is_generated, subsample_noise_is_device_counter,
                subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
            return;
        }
        vllm::moe::laserRoutingKernelLauncher<false, uint32_t, ComputeType>(
            reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
            reinterpret_cast<const ComputeType*>(select_noise_raw),
            reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
            loads.data_ptr<float>(),
            locality_costs.data_ptr<float>(),
            expert_locality_ranks.data_ptr<int>(),
            token_owner_ranks.data_ptr<int>(),
            topk_weights.data_ptr<float>(),
            topk_indices.data_ptr<uint32_t>(),
            counts.data_ptr<float>(),
            num_rows, num_experts, top_k, max_candidates, m_choices,
            epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
            is_random_mode, use_token_locality, minimize_fanout,
            fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
    } else {
        TORCH_CHECK(topk_indices.scalar_type() == at::ScalarType::Long);
        if (comm_cost_only) {
            vllm::moe::laserRoutingKernelLauncher<true, int64_t, ComputeType>(
                reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
                reinterpret_cast<const ComputeType*>(select_noise_raw),
                reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
                loads.data_ptr<float>(),
                locality_costs.data_ptr<float>(),
                expert_locality_ranks.data_ptr<int>(),
                token_owner_ranks.data_ptr<int>(),
                topk_weights.data_ptr<float>(),
                topk_indices.data_ptr<int64_t>(),
                counts.data_ptr<float>(),
                num_rows, num_experts, top_k, max_candidates, m_choices,
                epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
                is_random_mode, use_token_locality, minimize_fanout,
                fanout_source_rank, token_tiers, t_fix_use_topk_ref,
                subsample_noise_is_compact,
                subsample_noise_is_generated, subsample_noise_is_device_counter,
                subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
            return;
        }
        vllm::moe::laserRoutingKernelLauncher<false, int64_t, ComputeType>(
            reinterpret_cast<const ComputeType*>(gating_output.data_ptr()),
            reinterpret_cast<const ComputeType*>(select_noise_raw),
            reinterpret_cast<const ComputeType*>(subsample_noise.data_ptr()),
            loads.data_ptr<float>(),
            locality_costs.data_ptr<float>(),
            expert_locality_ranks.data_ptr<int>(),
            token_owner_ranks.data_ptr<int>(),
            topk_weights.data_ptr<float>(),
            topk_indices.data_ptr<int64_t>(),
            counts.data_ptr<float>(),
            num_rows, num_experts, top_k, max_candidates, m_choices,
            epsilon_high, t_fix, load_scale_factor, locality_penalty_scale,
            is_random_mode, use_token_locality, minimize_fanout,
            fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, freeze_top_slots,
            stratified_pool, deterministic_pool_cut, stream);
    }
}

// Second-stage post-balancing driver. Launches the kernels above on the
// assignment stream (so they run strictly after the assignment kernel) using
// scratch allocated from the caching allocator; sizes are fixed for a given
// (num_rows, top_k, m_choices, num_ranks), so this is CUDA-graph-capture
// safe. capacity_factor_ptr (device float scalar) overrides capacity_factor
// when non-null so the online tuner can retarget it between graph replays.
template <typename IndType, typename InputType>
void launch_laser_post_balance(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_indices,
    torch::Tensor& counts,
    torch::Tensor& gating_output,
    torch::Tensor& subsample_noise,
    const torch::Tensor& rank_of_expert,
    int num_rows,
    int num_experts,
    int top_k,
    int max_candidates,
    int m_choices,
    int num_ranks,
    float capacity_factor,
    const float* capacity_factor_ptr,
    float t_fix,
    bool t_fix_use_topk_ref,
    bool subsample_noise_is_compact,
    bool subsample_noise_is_generated,
    bool subsample_noise_is_device_counter,
    uint64_t subsample_seed,
    int scoring_func,
    bool deterministic_pool_cut,
    bool accuracy_first,
    bool update_counts,
    const std::optional<torch::Tensor>& rank_load_workspace,
    const std::optional<torch::Tensor>& pool_ids_workspace,
    const std::optional<torch::Tensor>& pool_prob_workspace,
    cudaStream_t stream)
{
    const long n = static_cast<long>(num_rows) * top_k;
    if (n <= 0 || num_ranks <= 1) {
        return;
    }

    const auto i32_opts = topk_weights.options().dtype(at::kInt);
    const auto f32_opts = topk_weights.options().dtype(at::kFloat);

    // rank_load starts as the initial histogram and is updated transactionally
    // by place, so its final value also matches the rewritten assignments.
    torch::Tensor rank_load;
    if (rank_load_workspace.has_value()) {
        rank_load = rank_load_workspace.value();
        rank_load.zero_();
    } else {
        rank_load = at::zeros({num_ranks + 1}, i32_opts);
    }

    constexpr int TPB = 256;
    const int nblk = static_cast<int>((n + TPB - 1) / TPB);
    vllm::moe::laserPostBalanceCount<IndType><<<nblk, TPB, 0, stream>>>(
        topk_indices.data_ptr<IndType>(),
        rank_of_expert.data_ptr<int>(),
        rank_load.data_ptr<int>(),
        num_rows, top_k, num_experts, num_ranks);

    const int64_t pool_elements =
        static_cast<int64_t>(num_rows) * m_choices;
    torch::Tensor pool_ids = pool_ids_workspace.has_value()
                                 ? pool_ids_workspace.value()
                                 : at::empty({pool_elements}, i32_opts);
    torch::Tensor pool_prob = pool_prob_workspace.has_value()
                                  ? pool_prob_workspace.value()
                                  : at::empty({pool_elements}, f32_opts);
    vllm::moe::launchLaserPostBalanceDerivePools<InputType, IndType>(
        reinterpret_cast<const InputType*>(gating_output.data_ptr()),
        reinterpret_cast<const InputType*>(subsample_noise.data_ptr()),
        topk_indices.data_ptr<IndType>(),
        rank_of_expert.data_ptr<int>(),
        pool_ids.data_ptr<int>(), pool_prob.data_ptr<float>(), num_rows,
        num_experts, top_k, max_candidates, m_choices, t_fix,
        t_fix_use_topk_ref, subsample_noise_is_compact,
        subsample_noise_is_generated, subsample_noise_is_device_counter,
        subsample_seed, rank_load.data_ptr<int>(), num_ranks, capacity_factor,
        capacity_factor_ptr, scoring_func, deterministic_pool_cut, stream);

    // One thread per token leaves a small grid at 256 threads per block
    // (4096 tokens -> 16 blocks), concentrating the latency-bound serial
    // scans on a few SMs. A smaller block spreads the same threads across
    // 4x the SMs without changing per-token semantics; claim ordering was
    // already nondeterministic. Any change here is gated on
    // validate_kernel_vs_replay, like every place change.
    constexpr int PLACE_TPB = 64;
    const int place_blk = (num_rows + PLACE_TPB - 1) / PLACE_TPB;
    vllm::moe::laserPostBalancePlace<IndType>
        <<<place_blk, PLACE_TPB, 0, stream>>>(
        topk_indices.data_ptr<IndType>(),
        topk_weights.data_ptr<float>(),
        counts.data_ptr<float>(),
        rank_load.data_ptr<int>(),
        rank_of_expert.data_ptr<int>(),
        pool_ids.data_ptr<int>(),
        pool_prob.data_ptr<float>(), num_rows, top_k, num_experts, m_choices,
        num_ranks, capacity_factor, capacity_factor_ptr, accuracy_first,
        update_counts);
}

template <typename InputType>
void dispatch_laser_post_balance(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_indices,
    torch::Tensor& counts,
    torch::Tensor& gating_output,
    torch::Tensor& subsample_noise,
    const torch::Tensor& rank_of_expert,
    int num_rows,
    int num_experts,
    int top_k,
    int max_candidates,
    int m_choices,
    int num_ranks,
    float capacity_factor,
    const float* capacity_factor_ptr,
    float t_fix,
    bool t_fix_use_topk_ref,
    bool subsample_noise_is_compact,
    bool subsample_noise_is_generated,
    bool subsample_noise_is_device_counter,
    uint64_t subsample_seed,
    int scoring_func,
    bool deterministic_pool_cut,
    bool accuracy_first,
    bool update_counts,
    const std::optional<torch::Tensor>& rank_load_workspace,
    const std::optional<torch::Tensor>& pool_ids_workspace,
    const std::optional<torch::Tensor>& pool_prob_workspace,
    cudaStream_t stream)
{
    if (topk_indices.scalar_type() == at::ScalarType::Int) {
        launch_laser_post_balance<int, InputType>(
            topk_weights, topk_indices, counts, gating_output, subsample_noise,
            rank_of_expert, num_rows, num_experts, top_k, max_candidates,
            m_choices, num_ranks, capacity_factor, capacity_factor_ptr, t_fix,
            t_fix_use_topk_ref, subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, deterministic_pool_cut,
            accuracy_first, update_counts, rank_load_workspace,
            pool_ids_workspace, pool_prob_workspace, stream);
    } else if (topk_indices.scalar_type() == at::ScalarType::UInt32) {
        launch_laser_post_balance<uint32_t, InputType>(
            topk_weights, topk_indices, counts, gating_output, subsample_noise,
            rank_of_expert, num_rows, num_experts, top_k, max_candidates,
            m_choices, num_ranks, capacity_factor, capacity_factor_ptr, t_fix,
            t_fix_use_topk_ref, subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, deterministic_pool_cut,
            accuracy_first, update_counts, rank_load_workspace,
            pool_ids_workspace, pool_prob_workspace, stream);
    } else {
        TORCH_CHECK(topk_indices.scalar_type() == at::ScalarType::Long);
        launch_laser_post_balance<int64_t, InputType>(
            topk_weights, topk_indices, counts, gating_output, subsample_noise,
            rank_of_expert, num_rows, num_experts, top_k, max_candidates,
            m_choices, num_ranks, capacity_factor, capacity_factor_ptr, t_fix,
            t_fix_use_topk_ref, subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, scoring_func, deterministic_pool_cut,
            accuracy_first, update_counts, rank_load_workspace,
            pool_ids_workspace, pool_prob_workspace, stream);
    }
}

void laser_routing(
    torch::Tensor& topk_weights,            // [num_rows, top_k]
    torch::Tensor& topk_indices,            // [num_rows, top_k]
    torch::Tensor& counts,                  // [num_experts]
    torch::Tensor& gating_output,           // [num_rows, num_experts]
    torch::Tensor& loads,                   // [num_experts]
    torch::Tensor& locality_costs,          // [num_experts]
    torch::Tensor& expert_locality_ranks,   // [num_experts]
    torch::Tensor& token_owner_ranks,        // [num_rows]
    torch::Tensor& select_noise,            // [num_rows, num_experts]
    torch::Tensor& subsample_noise,         // [num_rows, num_experts], [num_rows, max_candidates], [num_rows, 0], or int64[1]
    int64_t top_k,
    int64_t max_candidates,
    int64_t m_choices,
    double epsilon_high,
    double t_fix,
    double load_scale_factor,
    double locality_penalty_scale,
    bool is_random_mode,
    bool use_token_locality,
    int64_t scoring_func,
    const std::optional<torch::Tensor>& rank_node_ids,
    double token_tier_local,
    double token_tier_intra,
    double token_tier_inter,
    bool t_fix_use_topk_ref,
    bool post_balance,
    double post_balance_capacity_factor,
    int64_t post_balance_num_ranks,
    const std::optional<torch::Tensor>& post_balance_expert_ranks,
    const std::optional<torch::Tensor>& post_balance_capacity,
    int64_t post_balance_max_candidates,
    int64_t post_balance_m_choices,
    bool minimize_fanout,
    int64_t fanout_source_rank,
    int64_t fanout_num_ranks,
    const std::optional<torch::Tensor>& post_balance_rank_load_workspace,
    const std::optional<torch::Tensor>& post_balance_pool_ids_workspace,
    const std::optional<torch::Tensor>& post_balance_pool_prob_workspace,
    int64_t freeze_top_slots,
    bool locality_stratified_pool,
    bool renormalize,
    bool deterministic_pool_cut,
    bool post_balance_accuracy_first)
{
    TORCH_CHECK(gating_output.dim() == 2 && gating_output.size(1) > 0,
                "gating_output must have shape [num_rows, num_experts] with "
                "num_experts > 0");
    const int num_experts = gating_output.size(-1);
    const int num_rows = gating_output.numel() / num_experts;

    TORCH_CHECK(gating_output.is_cuda(), "gating_output must be a CUDA tensor");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be a CUDA tensor");
    TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be a CUDA tensor");
    TORCH_CHECK(counts.is_cuda(), "counts must be a CUDA tensor");
    TORCH_CHECK(loads.is_cuda(), "loads must be a CUDA tensor");
    TORCH_CHECK(locality_costs.is_cuda(),
                "locality_costs must be a CUDA tensor");
    TORCH_CHECK(expert_locality_ranks.is_cuda(),
                "expert_locality_ranks must be a CUDA tensor");
    TORCH_CHECK(token_owner_ranks.is_cuda(),
                "token_owner_ranks must be a CUDA tensor");
    TORCH_CHECK(select_noise.is_cuda(), "select_noise must be a CUDA tensor");
    TORCH_CHECK(subsample_noise.is_cuda(),
                "subsample_noise must be a CUDA tensor");
    TORCH_CHECK(loads.dim() == 1 && loads.size(0) == num_experts,
                "loads must have shape [num_experts]");
    TORCH_CHECK(locality_costs.dim() == 1 && locality_costs.size(0) == num_experts,
                "locality_costs must have shape [num_experts]");
    if (use_token_locality || minimize_fanout) {
        TORCH_CHECK(expert_locality_ranks.dim() == 1 &&
                        expert_locality_ranks.size(0) == num_experts,
                    "expert_locality_ranks must have shape [num_experts]");
    }
    if (use_token_locality) {
        TORCH_CHECK(token_owner_ranks.dim() == 1 &&
                        token_owner_ranks.size(0) == num_rows,
                    "token_owner_ranks must have shape [num_rows]");
    }
    // An empty select_noise selects in-kernel generation (random mode only);
    // anything else must be the dense per-(row, expert) noise tensor.
    const bool select_noise_is_generated = select_noise.numel() == 0;
    TORCH_CHECK(select_noise_is_generated ||
                    select_noise.sizes() == gating_output.sizes(),
                "select_noise must match gating_output shape, or be empty "
                "for generated select noise");
    const bool subsample_noise_is_device_counter =
        subsample_noise.dim() == 1 &&
        subsample_noise.numel() == 1 &&
        subsample_noise.scalar_type() == at::ScalarType::Long;
    TORCH_CHECK(
        subsample_noise_is_device_counter ||
            (subsample_noise.dim() == 2 && subsample_noise.size(0) == num_rows),
                "subsample_noise must have shape [num_rows, num_experts], "
                "[num_rows, max_candidates], [num_rows, 0], or int64[1]");
    TORCH_CHECK(select_noise.scalar_type() == gating_output.scalar_type(),
                "select_noise dtype must match gating_output dtype");
    TORCH_CHECK(subsample_noise_is_device_counter ||
                    subsample_noise.scalar_type() == gating_output.scalar_type(),
                "subsample_noise dtype must match gating_output dtype unless it "
                "is the int64 generated-noise counter");

    const auto gating_device = gating_output.device();
    TORCH_CHECK(topk_weights.device() == gating_device &&
                    topk_indices.device() == gating_device &&
                    counts.device() == gating_device &&
                    loads.device() == gating_device &&
                    locality_costs.device() == gating_device &&
                    expert_locality_ranks.device() == gating_device &&
                    token_owner_ranks.device() == gating_device &&
                    select_noise.device() == gating_device &&
                    subsample_noise.device() == gating_device,
                "all laser_routing tensors must be on the same CUDA device");

    int safe_top_k = static_cast<int>(top_k);
    int safe_max_candidates = static_cast<int>(max_candidates);
    int safe_m_choices = static_cast<int>(m_choices);

    TORCH_CHECK(safe_top_k >= 1 && safe_top_k <= num_experts,
                "top_k must be in [1, num_experts], got ", safe_top_k,
                " for num_experts=", num_experts);
    safe_max_candidates = MAX(safe_max_candidates, safe_top_k);
    safe_max_candidates = MIN(safe_max_candidates, num_experts);
    safe_m_choices = MAX(safe_m_choices, safe_top_k);
    safe_m_choices = MIN(safe_m_choices, safe_max_candidates);
    const int subsample_noise_cols =
        subsample_noise_is_device_counter
            ? 0
            : static_cast<int>(subsample_noise.size(1));
    const bool subsample_noise_is_generated =
        subsample_noise_is_device_counter || subsample_noise_cols == 0;
    const bool subsample_noise_is_compact =
        subsample_noise_cols != num_experts &&
        subsample_noise_cols == safe_max_candidates;
    TORCH_CHECK(
        subsample_noise_cols == num_experts || subsample_noise_is_compact ||
            subsample_noise_is_generated,
        "subsample_noise must have second dimension num_experts (",
        num_experts, ") or clamped max_candidates (", safe_max_candidates,
        ") or 0/int64[1] for generated subsample noise, got ",
        subsample_noise_cols);
    // One per-row seed feeds both generated streams (subsample and select),
    // separated by their diffusion constants. A device counter advances per
    // launch and so survives CUDA-graph replay; the host seed is baked into a
    // captured graph, so callers that capture must pass the counter.
    const bool needs_host_seed =
        (subsample_noise_is_generated ||
         (select_noise_is_generated && is_random_mode)) &&
        !subsample_noise_is_device_counter;
    const uint64_t subsample_seed =
        needs_host_seed ? next_laser_subsample_seed() : 0;

    TORCH_CHECK(topk_weights.scalar_type() == at::ScalarType::Float,
                "topk_weights must be float32");
    TORCH_CHECK(counts.scalar_type() == at::ScalarType::Float,
                "counts must be float32");
    TORCH_CHECK(loads.scalar_type() == at::ScalarType::Float,
                "loads must be float32");
    TORCH_CHECK(locality_costs.scalar_type() == at::ScalarType::Float,
                "locality_costs must be float32");
    TORCH_CHECK(expert_locality_ranks.scalar_type() == at::ScalarType::Int,
                "expert_locality_ranks must be int32");
    TORCH_CHECK(token_owner_ranks.scalar_type() == at::ScalarType::Int,
                "token_owner_ranks must be int32");

    TORCH_CHECK(topk_weights.is_contiguous(), "topk_weights must be contiguous");
    TORCH_CHECK(topk_indices.is_contiguous(), "topk_indices must be contiguous");
    TORCH_CHECK(counts.is_contiguous(), "counts must be contiguous");
    TORCH_CHECK(gating_output.is_contiguous(), "gating_output must be contiguous");
    TORCH_CHECK(loads.is_contiguous(), "loads must be contiguous");
    TORCH_CHECK(locality_costs.is_contiguous(),
                "locality_costs must be contiguous");
    if (use_token_locality || minimize_fanout) {
        TORCH_CHECK(expert_locality_ranks.is_contiguous(),
                    "expert_locality_ranks must be contiguous");
    }
    if (use_token_locality) {
        TORCH_CHECK(token_owner_ranks.is_contiguous(),
                    "token_owner_ranks must be contiguous");
    }
    TORCH_CHECK(select_noise.is_contiguous(), "select_noise must be contiguous");
    TORCH_CHECK(subsample_noise.is_contiguous(), "subsample_noise must be contiguous");
    TORCH_CHECK(topk_weights.dim() == 2 &&
                    topk_weights.size(0) == num_rows &&
                    topk_weights.size(1) == safe_top_k,
                "topk_weights must have shape [num_rows, top_k]");
    TORCH_CHECK(topk_indices.dim() == 2 &&
                    topk_indices.size(0) == num_rows &&
                    topk_indices.size(1) == safe_top_k,
                "topk_indices must have shape [num_rows, top_k]");
    TORCH_CHECK(counts.dim() == 1 && counts.size(0) == num_experts,
                "counts must have shape [num_experts]");

    if (num_rows == 0) {
        return;
    }

    const at::cuda::OptionalCUDAGuard device_guard(device_of(gating_output));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool comm_cost_only = static_cast<float>(load_scale_factor) == 0.0f;
    const bool safe_minimize_fanout = minimize_fanout && safe_top_k > 1;
    const int safe_fanout_source_rank = static_cast<int>(fanout_source_rank);
    const int safe_fanout_num_ranks = static_cast<int>(fanout_num_ranks);
    if (safe_minimize_fanout) {
        TORCH_CHECK(safe_fanout_num_ranks >= 1 &&
                        safe_fanout_num_ranks <= 128,
                    "fanout_num_ranks must be in [1, 128] when "
                    "minimize_fanout is enabled, got ",
                    safe_fanout_num_ranks);
        TORCH_CHECK(safe_fanout_source_rank >= 0 &&
                        safe_fanout_source_rank < safe_fanout_num_ranks,
                    "fanout_source_rank must be in [0, fanout_num_ranks), got ",
                    safe_fanout_source_rank, " for ", safe_fanout_num_ranks,
                    " ranks");
    }

    // Hierarchical token-locality tiers; absent rank_node_ids preserves the
    // legacy binary same-rank/remote cost via the 0/1/1 defaults.
    const int* rank_node_ids_ptr = nullptr;
    if (rank_node_ids.has_value()) {
        const torch::Tensor& node_ids = rank_node_ids.value();
        TORCH_CHECK(node_ids.is_cuda(), "rank_node_ids must be a CUDA tensor");
        TORCH_CHECK(node_ids.scalar_type() == at::ScalarType::Int,
                    "rank_node_ids must be int32");
        TORCH_CHECK(node_ids.dim() == 1 && node_ids.is_contiguous(),
                    "rank_node_ids must be a contiguous 1-D tensor");
        rank_node_ids_ptr = node_ids.data_ptr<int>();
    }
    const vllm::moe::LaserTokenTierParams token_tiers{
        rank_node_ids_ptr,
        static_cast<float>(token_tier_local),
        static_cast<float>(token_tier_intra),
        static_cast<float>(token_tier_inter)};
    TORCH_CHECK(freeze_top_slots >= 0,
                "freeze_top_slots must be >= 0, got ", freeze_top_slots);
    // Freezing every slot would make LASER a no-op rather than an error, but
    // it is far more likely to be a misconfiguration, so clamp loudly.
    TORCH_CHECK(freeze_top_slots < top_k,
                "freeze_top_slots (", freeze_top_slots,
                ") must be < top_k (", top_k, ")");
    TORCH_CHECK(!(deterministic_pool_cut && is_random_mode),
                "deterministic_pool_cut requires non-random candidate "
                "selection (the positional cut key assumes score-descending "
                "extraction)");
    const int safe_freeze_top_slots = static_cast<int>(freeze_top_slots);
    const int safe_scoring_func = static_cast<int>(scoring_func);
    TORCH_CHECK(safe_scoring_func == vllm::moe::kLaserScoringSoftmax ||
                    safe_scoring_func == vllm::moe::kLaserScoringSigmoid,
                "scoring_func must be 0 (softmax) or 1 (sigmoid), got ",
                safe_scoring_func);

    if (gating_output.scalar_type() == at::ScalarType::Float) {
        dispatch_laser_routing_launch<float>(
            topk_weights, topk_indices, counts, gating_output, loads,
            locality_costs, expert_locality_ranks, token_owner_ranks, select_noise,
            subsample_noise, num_rows, num_experts, safe_top_k,
            safe_max_candidates, safe_m_choices,
            static_cast<float>(epsilon_high), static_cast<float>(t_fix),
            static_cast<float>(load_scale_factor),
            static_cast<float>(locality_penalty_scale), is_random_mode,
            use_token_locality, safe_minimize_fanout,
            safe_fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            comm_cost_only,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, safe_scoring_func, safe_freeze_top_slots,
            locality_stratified_pool, deterministic_pool_cut, stream);
    } else if (gating_output.scalar_type() == at::ScalarType::Half) {
        dispatch_laser_routing_launch<__half>(
            topk_weights, topk_indices, counts, gating_output, loads,
            locality_costs, expert_locality_ranks, token_owner_ranks, select_noise,
            subsample_noise, num_rows, num_experts, safe_top_k,
            safe_max_candidates, safe_m_choices,
            static_cast<float>(epsilon_high), static_cast<float>(t_fix),
            static_cast<float>(load_scale_factor),
            static_cast<float>(locality_penalty_scale), is_random_mode,
            use_token_locality, safe_minimize_fanout,
            safe_fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            comm_cost_only,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, safe_scoring_func, safe_freeze_top_slots,
            locality_stratified_pool, deterministic_pool_cut, stream);
    } else if (gating_output.scalar_type() == at::ScalarType::BFloat16) {
        dispatch_laser_routing_launch<__nv_bfloat16>(
            topk_weights, topk_indices, counts, gating_output, loads,
            locality_costs, expert_locality_ranks, token_owner_ranks, select_noise,
            subsample_noise, num_rows, num_experts, safe_top_k,
            safe_max_candidates, safe_m_choices,
            static_cast<float>(epsilon_high), static_cast<float>(t_fix),
            static_cast<float>(load_scale_factor),
            static_cast<float>(locality_penalty_scale), is_random_mode,
            use_token_locality, safe_minimize_fanout,
            safe_fanout_source_rank, token_tiers, t_fix_use_topk_ref,
            comm_cost_only,
            subsample_noise_is_compact,
            subsample_noise_is_generated, subsample_noise_is_device_counter,
            subsample_seed, safe_scoring_func, safe_freeze_top_slots,
            locality_stratified_pool, deterministic_pool_cut, stream);
    } else {
        TORCH_CHECK(false, "Unsupported gating_output data type: ", gating_output.scalar_type());
    }

    // Optional second stage: hard load rebalance over the finalized
    // assignment (see the post-balancing section above), on the same stream
    // so it runs strictly after the assignment kernel. num_ranks is the EP
    // world size; a single rank has nothing to rebalance, and top_k ==
    // num_experts leaves no routing freedom, so both are skipped.
    TORCH_CHECK(!post_balance || post_balance_num_ranks >= 1,
                "post_balance_num_ranks must be >= 1 when post_balance is "
                "enabled, got ", post_balance_num_ranks);
    const int safe_num_ranks = static_cast<int>(post_balance_num_ranks);
    if (post_balance && num_rows > 0 && safe_num_ranks > 1 &&
        safe_top_k < num_experts) {
        TORCH_CHECK(!is_random_mode,
                    "post_balance does not support random candidate routing");
        TORCH_CHECK(safe_top_k <= vllm::moe::kMaxTopKSupported,
                    "post_balance supports top_k <= ",
                    vllm::moe::kMaxTopKSupported, ", got ", safe_top_k);
        TORCH_CHECK(post_balance_max_candidates <=
                        vllm::moe::kMaxPostBalanceCandidatesSupported,
                    "post_balance_max_candidates must be <= ",
                    vllm::moe::kMaxPostBalanceCandidatesSupported, ", got ",
                    post_balance_max_candidates);
        TORCH_CHECK(post_balance_m_choices <=
                        vllm::moe::kMaxPostBalanceMChoicesSupported,
                    "post_balance_m_choices must be <= ",
                    vllm::moe::kMaxPostBalanceMChoicesSupported, ", got ",
                    post_balance_m_choices);
        TORCH_CHECK(post_balance_expert_ranks.has_value(),
                    "post_balance requires post_balance_expert_ranks");
        const torch::Tensor& roe = post_balance_expert_ranks.value();
        TORCH_CHECK(roe.is_cuda() && roe.scalar_type() == at::ScalarType::Int &&
                        roe.dim() == 1 && roe.size(0) == num_experts &&
                        roe.is_contiguous() && roe.device() == gating_device,
                    "post_balance_expert_ranks must be a contiguous int32 CUDA "
                    "tensor of shape [num_experts] on the routing device");
        // Capacity factor: a device scalar (tuner-writable, read at graph
        // replay) takes precedence; otherwise the host double is used and
        // validated. The kernel clamps the value either way.
        const float* capacity_ptr = nullptr;
        if (post_balance_capacity.has_value()) {
            const torch::Tensor& cap_t = post_balance_capacity.value();
            TORCH_CHECK(cap_t.is_cuda() &&
                            cap_t.scalar_type() == at::ScalarType::Float &&
                            cap_t.numel() == 1 && cap_t.is_contiguous() &&
                            cap_t.device() == gating_device,
                        "post_balance_capacity must be a contiguous float32 "
                        "CUDA tensor with a single element on the routing device");
            capacity_ptr = cap_t.data_ptr<float>();
        } else {
            TORCH_CHECK(!std::isnan(post_balance_capacity_factor) &&
                            post_balance_capacity_factor >= 1.0,
                        "post_balance_capacity_factor must be >= 1.0, got ",
                        post_balance_capacity_factor);
        }
        const float capacity_factor =
            static_cast<float>(post_balance_capacity_factor);
        // The reconstructed candidate pool can differ from the assignment
        // pool. post_balance_only uses a top-k assignment but still wants a
        // t_fix-gated LASER pool for legal moves.
        int pb_max_candidates =
            post_balance_max_candidates > 0
                ? static_cast<int>(post_balance_max_candidates)
                : safe_max_candidates;
        pb_max_candidates = MAX(pb_max_candidates, safe_top_k);
        pb_max_candidates = MIN(pb_max_candidates, num_experts);
        pb_max_candidates = MIN(
            pb_max_candidates,
            vllm::moe::kMaxPostBalanceCandidatesSupported);
        int pb_m_choices =
            post_balance_m_choices > 0
                ? static_cast<int>(post_balance_m_choices)
                : pb_max_candidates;
        pb_m_choices = MAX(pb_m_choices, safe_top_k);
        pb_m_choices = MIN(pb_m_choices, pb_max_candidates);
        pb_m_choices = MIN(
            pb_m_choices, vllm::moe::kMaxPostBalanceMChoicesSupported);
        TORCH_CHECK(
            !(subsample_noise_is_compact &&
              pb_m_choices < pb_max_candidates &&
              pb_max_candidates != safe_max_candidates),
            "compact subsample_noise uses the assignment max_candidates stride; "
            "post-balance C->M with a different max_candidates requires full "
            "[num_rows, num_experts] or generated subsample noise");
        const int64_t pool_elements =
            static_cast<int64_t>(num_rows) * pb_m_choices;
        const auto validate_workspace = [&gating_device](
                                            const std::optional<torch::Tensor>& ws,
                                            at::ScalarType dtype,
                                            int64_t min_elements,
                                            const char* name) {
            if (!ws.has_value()) {
                return;
            }
            const torch::Tensor& tensor = ws.value();
            TORCH_CHECK(tensor.is_cuda() && tensor.device() == gating_device &&
                            tensor.scalar_type() == dtype &&
                            tensor.is_contiguous() &&
                            tensor.numel() >= min_elements,
                        name, " must be a contiguous CUDA tensor on the routing "
                        "device with dtype ", dtype, " and at least ",
                        min_elements, " elements");
        };
        validate_workspace(
            post_balance_rank_load_workspace, at::ScalarType::Int,
            safe_num_ranks + 1, "post_balance_rank_load_workspace");
        validate_workspace(
            post_balance_pool_ids_workspace, at::ScalarType::Int,
            pool_elements, "post_balance_pool_ids_workspace");
        validate_workspace(
            post_balance_pool_prob_workspace, at::ScalarType::Float,
            pool_elements, "post_balance_pool_prob_workspace");
        if (gating_output.scalar_type() == at::ScalarType::Float) {
            dispatch_laser_post_balance<float>(
                topk_weights, topk_indices, counts, gating_output,
                subsample_noise,
                roe, num_rows, num_experts, safe_top_k, pb_max_candidates,
                pb_m_choices, safe_num_ranks, capacity_factor, capacity_ptr,
                static_cast<float>(t_fix), t_fix_use_topk_ref,
                subsample_noise_is_compact, subsample_noise_is_generated,
                subsample_noise_is_device_counter, subsample_seed,
                safe_scoring_func, deterministic_pool_cut,
                post_balance_accuracy_first, !comm_cost_only,
                post_balance_rank_load_workspace,
                post_balance_pool_ids_workspace,
                post_balance_pool_prob_workspace, stream);
        } else if (gating_output.scalar_type() == at::ScalarType::Half) {
            dispatch_laser_post_balance<__half>(
                topk_weights, topk_indices, counts, gating_output,
                subsample_noise,
                roe, num_rows, num_experts, safe_top_k, pb_max_candidates,
                pb_m_choices, safe_num_ranks, capacity_factor, capacity_ptr,
                static_cast<float>(t_fix), t_fix_use_topk_ref,
                subsample_noise_is_compact, subsample_noise_is_generated,
                subsample_noise_is_device_counter, subsample_seed,
                safe_scoring_func, deterministic_pool_cut,
                post_balance_accuracy_first, !comm_cost_only,
                post_balance_rank_load_workspace,
                post_balance_pool_ids_workspace,
                post_balance_pool_prob_workspace, stream);
        } else {  // BFloat16; the dtype was already validated above.
            dispatch_laser_post_balance<__nv_bfloat16>(
                topk_weights, topk_indices, counts, gating_output,
                subsample_noise,
                roe, num_rows, num_experts, safe_top_k, pb_max_candidates,
                pb_m_choices, safe_num_ranks, capacity_factor, capacity_ptr,
                static_cast<float>(t_fix), t_fix_use_topk_ref,
                subsample_noise_is_compact, subsample_noise_is_generated,
                subsample_noise_is_device_counter, subsample_seed,
                safe_scoring_func, deterministic_pool_cut,
                post_balance_accuracy_first, !comm_cost_only,
                post_balance_rank_load_workspace,
                post_balance_pool_ids_workspace,
                post_balance_pool_prob_workspace, stream);
        }
    }

    // Optional fused renormalization. Runs after post-balancing (still on the
    // routing stream) so rewritten slot weights are included, replacing the
    // two eager sum/div launches the Python side otherwise issues per call.
    if (renormalize) {
        constexpr int kRenormTPB = 256;
        const int renorm_blocks = (num_rows + kRenormTPB - 1) / kRenormTPB;
        vllm::moe::laserRenormalizeRows<<<renorm_blocks, kRenormTPB, 0,
                                          stream>>>(
            topk_weights.data_ptr<float>(), num_rows, safe_top_k);
    }
}
