# Mixtral-8x7B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:55:58
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `mixtral` (`neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`).
- MoE shape: hidden size `4096`, intermediate size `14336`, experts `8`, TP size `1`, local shard intermediate `28672`.
- Synthetic routing: `1024` token rows, `top_k=2`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/mixtral_expert_token_latency_1024tok_tp1.svg`
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/mixtral_expert_token_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/mixtral_expert_token_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `7.465199 ms` average.
- Last point: `1024` hot tokens, `7.774891 ms` average (+4.15% versus first point).
- Fastest point: `768` hot tokens, `7.273028 ms` average.
- Slowest point: `640` hot tokens, `8.009386 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 293 | 7.465199 | 7.482983 | 7.510630 |
| 64 | 64 | 284 | 7.618867 | 7.647232 | 7.648563 |
| 128 | 128 | 275 | 7.737208 | 7.737037 | 7.743488 |
| 256 | 256 | 257 | 7.562172 | 7.432704 | 7.861658 |
| 384 | 384 | 384 | 7.472299 | 7.492915 | 7.507968 |
| 512 | 512 | 512 | 7.358396 | 7.359078 | 7.366656 |
| 640 | 640 | 640 | 8.009386 | 7.998259 | 8.063181 |
| 768 | 768 | 768 | 7.273028 | 7.261491 | 7.297024 |
| 896 | 896 | 896 | 7.508617 | 7.504691 | 7.520666 |
| 1024 | 1024 | 1024 | 7.774891 | 7.778509 | 7.778611 |
