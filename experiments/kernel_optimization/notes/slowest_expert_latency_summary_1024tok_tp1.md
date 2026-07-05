# Synthetic Slowest-Expert Latency Summary, 1024 Tokens, No TP

- Date: 2026-07-02
- Script: `experiments/kernel_optimization/profile_mixtral_expert_token_latency.py`
- Metric: `slowest-expert`.
- Method: synthetic `topk_ids` assignments with 1024 token rows. For each hot-count point, the script computes per-expert assignment counts, times isolated single-expert MLP execution for each unique count, and reports the slowest measured expert latency.
- Important distinction: this is not the full grouped `fused_experts(...)` latency. It measures isolated expert MLP latency for the routed counts, so it answers "how long would the slowest local expert's compute take?" rather than "how long did the whole MoE op take?"
- Tensor parallelism: disabled (`--tp-size 1`), so each expert uses the full intermediate size locally.
- Timing: CUDA events on NVIDIA A100 80GB PCIe, BF16, 10 warmup calls, 10 samples x 10 iterations per point.
- Filtering: reported stats use MAD filtering with modified z-score cutoff 3.5. Raw samples and raw averages are retained in JSON/CSV.
- Figures: x-axis is max-load violation `(max - mean) / mean`, where `max` is the largest expert assignment count and `mean` is the mean assignment count across experts. Y-axis is filtered latency delta percentage versus the `0` hot-token point.

| model | shape preset | figure | filtered avg at 0 hot | filtered avg at 1024 hot | delta at 1024 | largest filtered avg | filtered outliers |
|---|---|---|---:|---:|---:|---:|---:|
| Mixtral-8x7B | E=8, top-k=2, H=4096, I=14336, TP=1 | `plots/mixtral_slowest_expert_latency_1024tok_tp1.svg` | 0.729395 ms | 1.833916 ms | +151.43% | 1.833916 ms at 1024 | 15 |
| Qwen3-30B-A3B | E=128, top-k=8, H=2048, I=768, TP=1 | `plots/qwen_slowest_expert_latency_1024tok_tp1.svg` | 0.059156 ms | 0.073759 ms | +24.68% | 0.073759 ms at 1024 | 5 |
| DeepSeek-MoE-16B | E=64, top-k=6, H=2048, I=1408, TP=1 | `plots/deepseek_slowest_expert_latency_1024tok_tp1.svg` | 0.058789 ms | 0.117535 ms | +99.93% | 0.117535 ms at 1024 | 2 |

## Takeaway

The isolated slowest-expert metric scales much more directly with the hottest expert's token count than the whole `fused_experts(...)` metric. Mixtral has the largest absolute slowest-expert cost because its expert intermediate size is much larger. Qwen has the smallest isolated expert cost, while DeepSeek shows roughly a 2x slowest-expert increase from the balanced baseline to the all-hot point.

## Artifacts

- Mixtral: `mixtral_slowest_expert_latency_1024tok_tp1.md`, `mixtral_slowest_expert_latency_1024tok_tp1.json`, `mixtral_slowest_expert_latency_1024tok_tp1.csv`
- Qwen: `qwen_slowest_expert_latency_1024tok_tp1.md`, `qwen_slowest_expert_latency_1024tok_tp1.json`, `qwen_slowest_expert_latency_1024tok_tp1.csv`
- DeepSeek: `deepseek_slowest_expert_latency_1024tok_tp1.md`, `deepseek_slowest_expert_latency_1024tok_tp1.json`, `deepseek_slowest_expert_latency_1024tok_tp1.csv`
