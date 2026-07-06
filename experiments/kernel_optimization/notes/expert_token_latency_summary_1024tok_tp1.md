# Synthetic Expert Token-Count Latency Summary, 1024 Tokens, No TP

- Date: 2026-07-02
- Script: `experiments/kernel_optimization/profile_mixtral_expert_token_latency.py`
- Method: synthetic `topk_ids` assignments with 1024 token rows. The number of rows routed to expert 0 was swept from 0 to 1024 while other assignments were round-robin balanced over the remaining experts.
- Tensor parallelism: disabled for this synthetic expert run (`--tp-size 1`), so each expert uses the full intermediate size locally.
- Timing: CUDA events on NVIDIA A100 80GB PCIe, BF16, 5 warmup calls, 3 samples x 10 iterations per point.
- Figures: y-axis is latency delta percentage versus the `0` hot-token point.

| model | shape preset | figure | avg at 0 hot | avg at 1024 hot | delta at 1024 | largest avg |
|---|---|---|---:|---:|---:|---:|
| Mixtral-8x7B | E=8, top-k=2, H=4096, I=14336, TP=1 | `plots/mixtral_expert_token_latency_1024tok_tp1.svg` | 7.465199 ms | 7.774891 ms | +4.15% | 8.009386 ms at 640 |
| Qwen3-30B-A3B | E=128, top-k=8, H=2048, I=768, TP=1 | `plots/qwen_expert_token_latency_1024tok_tp1.svg` | 1.366323 ms | 1.399535 ms | +2.43% | 1.399535 ms at 1024 |
| DeepSeek-MoE-16B | E=64, top-k=6, H=2048, I=1408, TP=1 | `plots/deepseek_expert_token_latency_1024tok_tp1.svg` | 1.386530 ms | 1.574195 ms | +13.53% | 1.574195 ms at 1024 |

## Takeaway

Removing TP roughly doubles the local expert compute dimension and makes the hot-expert effect easier to see. Qwen still shows a small drift, Mixtral remains noisy and non-monotonic, and DeepSeek shows the clearest sensitivity, reaching +13.53% at the all-hot point.

## Artifacts

- Mixtral: `mixtral_expert_token_latency_1024tok_tp1.md`, `mixtral_expert_token_latency_1024tok_tp1.json`, `mixtral_expert_token_latency_1024tok_tp1.csv`
- Qwen: `qwen_expert_token_latency_1024tok_tp1.md`, `qwen_expert_token_latency_1024tok_tp1.json`, `qwen_expert_token_latency_1024tok_tp1.csv`
- DeepSeek: `deepseek_expert_token_latency_1024tok_tp1.md`, `deepseek_expert_token_latency_1024tok_tp1.json`, `deepseek_expert_token_latency_1024tok_tp1.csv`
