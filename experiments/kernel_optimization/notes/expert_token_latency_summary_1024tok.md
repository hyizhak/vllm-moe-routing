# Synthetic Expert Token-Count Latency Summary, 1024 Tokens

- Date: 2026-07-02
- Script: `experiments/kernel_optimization/profile_mixtral_expert_token_latency.py`
- Method: synthetic `topk_ids` assignments with 1024 token rows. The number of rows routed to expert 0 was swept from 0 to 1024 while other assignments were round-robin balanced over the remaining experts.
- Timing: CUDA events on NVIDIA A100 80GB PCIe, BF16, 5 warmup calls, 3 samples x 10 iterations per point.

| model | shape preset | figure | avg at 0 hot | avg at 1024 hot | largest avg |
|---|---|---|---:|---:|---:|
| Mixtral-8x7B | E=8, top-k=2, H=4096, I=14336, TP=2 | `plots/mixtral_expert_token_latency_1024tok.svg` | 3.242564 ms | 3.554850 ms | 3.574955 ms at 640 |
| Qwen3-30B-A3B | E=128, top-k=8, H=2048, I=768, TP=2 | `plots/qwen_expert_token_latency_1024tok.svg` | 0.702839 ms | 0.716220 ms | 0.716663 ms at 768 |
| DeepSeek-MoE-16B | E=64, top-k=6, H=2048, I=1408, TP=2 | `plots/deepseek_expert_token_latency_1024tok.svg` | 0.719428 ms | 0.792883 ms | 0.792883 ms at 1024 |

## Takeaway

At 1024 token rows, the hot-expert effect is more visible than in the 512-token sweep, especially for DeepSeek. Mixtral remains noisy and non-monotonic, Qwen shows a modest step once the hot expert exceeds roughly 640 token rows, and DeepSeek shows the clearest upward drift as expert 0 receives more assignments.

## Artifacts

- Mixtral: `mixtral_expert_token_latency_1024tok.md`, `mixtral_expert_token_latency_1024tok.json`, `mixtral_expert_token_latency_1024tok.csv`
- Qwen: `qwen_expert_token_latency_1024tok.md`, `qwen_expert_token_latency_1024tok.json`, `qwen_expert_token_latency_1024tok.csv`
- DeepSeek: `deepseek_expert_token_latency_1024tok.md`, `deepseek_expert_token_latency_1024tok.json`, `deepseek_expert_token_latency_1024tok.csv`
