# Qwen3-30B-A3B Expert Token-Count Latency Profile

- Date: 2026-07-02T09:34:57
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `qwen` (`Qwen/Qwen3-30B-A3B-Instruct-2507`).
- MoE shape: hidden size `2048`, intermediate size `768`, experts `128`, TP size `2`, local shard intermediate `768`.
- Synthetic routing: `512` token rows, `top_k=8`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/qwen_expert_token_latency.svg`
- Raw data: `experiments/kernel_optimization/notes/qwen_expert_token_latency.json` and `experiments/kernel_optimization/notes/qwen_expert_token_latency.csv`

## Result

- First point: `0` hot tokens, `0.617643 ms` average.
- Last point: `512` hot tokens, `0.626381 ms` average (+1.41% versus first point).
- Fastest point: `0` hot tokens, `0.617643 ms` average.
- Slowest point: `448` hot tokens, `0.628019 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 33 | 0.617643 | 0.617472 | 0.618086 |
| 32 | 32 | 33 | 0.621875 | 0.621773 | 0.622899 |
| 64 | 64 | 64 | 0.621158 | 0.621158 | 0.621670 |
| 128 | 128 | 128 | 0.623957 | 0.623923 | 0.624742 |
| 192 | 192 | 192 | 0.623343 | 0.623206 | 0.623821 |
| 256 | 256 | 256 | 0.625937 | 0.625459 | 0.627200 |
| 320 | 320 | 320 | 0.625050 | 0.624947 | 0.625562 |
| 384 | 384 | 384 | 0.624742 | 0.624640 | 0.625152 |
| 448 | 448 | 448 | 0.628019 | 0.627814 | 0.628531 |
| 512 | 512 | 512 | 0.626381 | 0.626483 | 0.626790 |
