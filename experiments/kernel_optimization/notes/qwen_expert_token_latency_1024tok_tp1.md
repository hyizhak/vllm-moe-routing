# Qwen3-30B-A3B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:56:32
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `qwen` (`Qwen/Qwen3-30B-A3B-Instruct-2507`).
- MoE shape: hidden size `2048`, intermediate size `768`, experts `128`, TP size `1`, local shard intermediate `1536`.
- Synthetic routing: `1024` token rows, `top_k=8`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/qwen_expert_token_latency_1024tok_tp1.svg`
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/qwen_expert_token_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/qwen_expert_token_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `1.366323 ms` average.
- Last point: `1024` hot tokens, `1.399535 ms` average (+2.43% versus first point).
- Fastest point: `0` hot tokens, `1.366323 ms` average.
- Slowest point: `1024` hot tokens, `1.399535 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 65 | 1.366323 | 1.365709 | 1.372672 |
| 64 | 64 | 65 | 1.386325 | 1.386906 | 1.387213 |
| 128 | 128 | 128 | 1.379465 | 1.379226 | 1.380045 |
| 256 | 256 | 256 | 1.377792 | 1.377997 | 1.378611 |
| 384 | 384 | 384 | 1.383014 | 1.383014 | 1.383629 |
| 512 | 512 | 512 | 1.386359 | 1.385984 | 1.387315 |
| 640 | 640 | 640 | 1.388749 | 1.388954 | 1.389056 |
| 768 | 768 | 768 | 1.383561 | 1.383936 | 1.383936 |
| 896 | 896 | 896 | 1.393664 | 1.393664 | 1.394688 |
| 1024 | 1024 | 1024 | 1.399535 | 1.399603 | 1.399603 |
