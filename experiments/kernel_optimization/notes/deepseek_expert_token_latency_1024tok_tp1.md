# DeepSeek-MoE-16B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:57:30
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `deepseek` (`deepseek-ai/deepseek-moe-16b-chat`).
- MoE shape: hidden size `2048`, intermediate size `1408`, experts `64`, TP size `1`, local shard intermediate `2816`.
- Synthetic routing: `1024` token rows, `top_k=6`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/deepseek_expert_token_latency_1024tok_tp1.svg`
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/deepseek_expert_token_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/deepseek_expert_token_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `1.386530 ms` average.
- Last point: `1024` hot tokens, `1.574195 ms` average (+13.53% versus first point).
- Fastest point: `0` hot tokens, `1.386530 ms` average.
- Slowest point: `1024` hot tokens, `1.574195 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 98 | 1.386530 | 1.376768 | 1.406669 |
| 64 | 64 | 98 | 1.573990 | 1.569587 | 1.582899 |
| 128 | 128 | 128 | 1.437594 | 1.440461 | 1.447834 |
| 256 | 256 | 256 | 1.468621 | 1.464627 | 1.479680 |
| 384 | 384 | 384 | 1.473399 | 1.473331 | 1.473843 |
| 512 | 512 | 512 | 1.480465 | 1.481523 | 1.484698 |
| 640 | 640 | 640 | 1.494084 | 1.494221 | 1.494630 |
| 768 | 768 | 768 | 1.524975 | 1.523610 | 1.528013 |
| 896 | 896 | 896 | 1.537161 | 1.536614 | 1.539789 |
| 1024 | 1024 | 1024 | 1.574195 | 1.564058 | 1.595085 |
