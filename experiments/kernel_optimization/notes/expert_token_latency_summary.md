# Synthetic Expert Token-Count Latency Summary

- Date: 2026-07-02
- Script: `experiments/kernel_optimization/profile_mixtral_expert_token_latency.py`
- Method: synthetic `topk_ids` assignments with 512 token rows. The number of rows routed to expert 0 was swept from 0 to 512 while other assignments were round-robin balanced over the remaining experts.
- Timing: CUDA events on NVIDIA A100 80GB PCIe, BF16, 5 warmup calls, 3 samples x 10 iterations per point.

| model | shape preset | figure | avg at 0 hot | avg at 512 hot | largest avg |
|---|---|---|---:|---:|---:|
| Mixtral-8x7B | E=8, top-k=2, H=4096, I=14336, TP=2 | `plots/mixtral_expert_token_latency.svg` | 2.044826 ms | 2.169651 ms | 2.321579 ms at 448 |
| Qwen3-30B-A3B | E=128, top-k=8, H=2048, I=768, TP=2 | `plots/qwen_expert_token_latency.svg` | 0.617643 ms | 0.626381 ms | 0.628019 ms at 448 |
| DeepSeek-MoE-16B | E=64, top-k=6, H=2048, I=1408, TP=2 | `plots/deepseek_expert_token_latency.svg` | 0.607573 ms | 0.624572 ms | 0.635904 ms at 448 |

## Takeaway

The synthetic curves do not show a large latency cliff from sending more token rows to one expert for these shapes. Qwen and DeepSeek have a small upward drift as expert 0 gets hotter, while Mixtral is noisier and non-monotonic under this short run. The measured effect is much smaller than the absolute MoE execution time, so any routing policy change should still be judged with end-to-end serving measurements.

## Artifacts

- Mixtral: `mixtral_expert_token_latency.md`, `mixtral_expert_token_latency.json`, `mixtral_expert_token_latency.csv`
- Qwen: `qwen_expert_token_latency.md`, `qwen_expert_token_latency.json`, `qwen_expert_token_latency.csv`
- DeepSeek: `deepseek_expert_token_latency.md`, `deepseek_expert_token_latency.json`, `deepseek_expert_token_latency.csv`
