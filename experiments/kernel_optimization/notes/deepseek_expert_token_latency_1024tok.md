# DeepSeek-MoE-16B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:47:58
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `deepseek` (`deepseek-ai/deepseek-moe-16b-chat`).
- MoE shape: hidden size `2048`, intermediate size `1408`, experts `64`, TP size `2`, local shard intermediate `1408`.
- Synthetic routing: `1024` token rows, `top_k=6`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/deepseek_expert_token_latency_1024tok.svg`
- Raw data: `experiments/kernel_optimization/notes/deepseek_expert_token_latency_1024tok.json` and `experiments/kernel_optimization/notes/deepseek_expert_token_latency_1024tok.csv`

## Result

- First point: `0` hot tokens, `0.719428 ms` average.
- Last point: `1024` hot tokens, `0.792883 ms` average (+10.21% versus first point).
- Fastest point: `0` hot tokens, `0.719428 ms` average.
- Slowest point: `1024` hot tokens, `0.792883 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 98 | 0.719428 | 0.719462 | 0.719974 |
| 64 | 64 | 98 | 0.750421 | 0.750490 | 0.751309 |
| 128 | 128 | 128 | 0.745438 | 0.743834 | 0.749568 |
| 256 | 256 | 256 | 0.761378 | 0.762061 | 0.763290 |
| 384 | 384 | 384 | 0.760764 | 0.760525 | 0.761651 |
| 512 | 512 | 512 | 0.771106 | 0.771277 | 0.771584 |
| 640 | 640 | 640 | 0.777865 | 0.777933 | 0.778138 |
| 768 | 768 | 768 | 0.767556 | 0.767386 | 0.768922 |
| 896 | 896 | 896 | 0.774793 | 0.775475 | 0.776909 |
| 1024 | 1024 | 1024 | 0.792883 | 0.793293 | 0.793600 |
