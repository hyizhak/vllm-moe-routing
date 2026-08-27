#pragma once

#include <torch/all.h>

void topk_softmax(torch::Tensor& topk_weights, torch::Tensor& topk_indices,
                  torch::Tensor& token_expert_indices,
                  torch::Tensor& gating_output, bool renormalize);

void laser_routing(torch::Tensor& topk_weights, torch::Tensor& topk_indices,
                   torch::Tensor& counts, torch::Tensor& gating_output,
                   torch::Tensor& loads, torch::Tensor& locality_costs,
                   torch::Tensor& expert_locality_ranks,
                   torch::Tensor& token_owner_ranks,
                   torch::Tensor& select_noise,
                   torch::Tensor& subsample_noise, int64_t top_k,
                   int64_t max_candidates, int64_t m_choices,
                   double epsilon_high, double t_fix,
                   double load_scale_factor, double locality_penalty_scale,
                   bool is_random_mode, bool use_token_locality,
                   int64_t scoring_func,
                   const std::optional<torch::Tensor>& rank_node_ids,
                   double token_tier_local, double token_tier_intra,
                   double token_tier_inter, bool t_fix_use_topk_ref,
                   bool post_balance, double post_balance_capacity_factor,
                   int64_t post_balance_num_ranks,
                   const std::optional<torch::Tensor>& post_balance_expert_ranks,
                   const std::optional<torch::Tensor>& post_balance_capacity,
                   int64_t post_balance_max_candidates,
                   int64_t post_balance_m_choices, bool minimize_fanout,
                   int64_t fanout_source_rank, int64_t fanout_num_ranks,
                   const std::optional<torch::Tensor>&
                       post_balance_rank_load_workspace,
                   const std::optional<torch::Tensor>&
                       post_balance_pool_ids_workspace,
                   const std::optional<torch::Tensor>&
                       post_balance_pool_prob_workspace,
                   int64_t freeze_top_slots, bool locality_stratified_pool,
                   bool renormalize, bool deterministic_pool_cut,
                   bool post_balance_accuracy_first);

void moe_sum(torch::Tensor& input, torch::Tensor& output);

void moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                          int64_t block_size, torch::Tensor sorted_token_ids,
                          torch::Tensor experts_ids,
                          torch::Tensor num_tokens_post_pad);

void batched_moe_align_block_size(int64_t max_tokens_per_batch,
                                  int64_t block_size,
                                  torch::Tensor const& expert_num_tokens,
                                  torch::Tensor sorted_ids,
                                  torch::Tensor expert_ids,
                                  torch::Tensor num_tokens_post_pad);

void moe_lora_align_block_size(
    torch::Tensor topk_ids, torch::Tensor token_lora_mapping,
    int64_t num_experts, int64_t block_size, int64_t max_loras,
    int64_t max_num_tokens_padded, int64_t max_num_m_blocks,
    torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad, torch::Tensor adapter_enabled,
    torch::Tensor lora_ids);
#ifndef USE_ROCM
torch::Tensor moe_wna16_gemm(torch::Tensor input, torch::Tensor output,
                             torch::Tensor b_qweight, torch::Tensor b_scales,
                             std::optional<torch::Tensor> b_qzeros,
                             std::optional<torch::Tensor> topk_weights,
                             torch::Tensor sorted_token_ids,
                             torch::Tensor expert_ids,
                             torch::Tensor num_tokens_post_pad, int64_t top_k,
                             int64_t BLOCK_SIZE_M, int64_t BLOCK_SIZE_N,
                             int64_t BLOCK_SIZE_K, int64_t bit);

std::tuple<torch::Tensor, torch::Tensor> grouped_topk(
    torch::Tensor const& scores, int64_t n_group, int64_t topk_group,
    int64_t topk, bool renormalize, double routed_scaling_factor,
    torch::Tensor const& bias, int64_t scoring_func);
#endif

bool moe_permute_unpermute_supported();

void shuffle_rows(const torch::Tensor& input_tensor,
                  const torch::Tensor& dst2src_map,
                  torch::Tensor& output_tensor);
