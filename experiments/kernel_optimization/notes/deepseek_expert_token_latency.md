# DeepSeek-MoE-16B Expert Token-Count Latency Profile

- Date: 2026-07-02T09:35:25
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `deepseek` (`deepseek-ai/deepseek-moe-16b-chat`).
- MoE shape: hidden size `2048`, intermediate size `1408`, experts `64`, TP size `2`, local shard intermediate `1408`.
- Synthetic routing: `512` token rows, `top_k=6`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/deepseek_expert_token_latency.svg`
- Raw data: `experiments/kernel_optimization/notes/deepseek_expert_token_latency.json` and `experiments/kernel_optimization/notes/deepseek_expert_token_latency.csv`

## Result

- First point: `0` hot tokens, `0.607573 ms` average.
- Last point: `512` hot tokens, `0.624572 ms` average (+2.80% versus first point).
- Fastest point: `0` hot tokens, `0.607573 ms` average.
- Slowest point: `448` hot tokens, `0.635904 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 49 | 0.607573 | 0.608051 | 0.608154 |
| 32 | 32 | 49 | 0.617882 | 0.617472 | 0.619110 |
| 64 | 64 | 64 | 0.615970 | 0.615834 | 0.617062 |
| 128 | 128 | 128 | 0.620271 | 0.620237 | 0.620544 |
| 192 | 192 | 192 | 0.620578 | 0.620749 | 0.620954 |
| 256 | 256 | 256 | 0.622080 | 0.621978 | 0.622899 |
| 320 | 320 | 320 | 0.626790 | 0.627098 | 0.627098 |
| 384 | 384 | 384 | 0.625050 | 0.625050 | 0.625562 |
| 448 | 448 | 448 | 0.635904 | 0.640307 | 0.641536 |
| 512 | 512 | 512 | 0.624572 | 0.624128 | 0.625664 |
