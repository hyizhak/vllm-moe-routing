# Qwen3-30B-A3B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:47:15
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `qwen` (`Qwen/Qwen3-30B-A3B-Instruct-2507`).
- MoE shape: hidden size `2048`, intermediate size `768`, experts `128`, TP size `2`, local shard intermediate `768`.
- Synthetic routing: `1024` token rows, `top_k=8`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/qwen_expert_token_latency_1024tok.svg`
- Raw data: `experiments/kernel_optimization/notes/qwen_expert_token_latency_1024tok.json` and `experiments/kernel_optimization/notes/qwen_expert_token_latency_1024tok.csv`

## Result

- First point: `0` hot tokens, `0.702839 ms` average.
- Last point: `1024` hot tokens, `0.716220 ms` average (+1.90% versus first point).
- Fastest point: `256` hot tokens, `0.701679 ms` average.
- Slowest point: `768` hot tokens, `0.716663 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 65 | 0.702839 | 0.702669 | 0.703386 |
| 64 | 64 | 65 | 0.703010 | 0.703181 | 0.704922 |
| 128 | 128 | 128 | 0.703590 | 0.698470 | 0.713933 |
| 256 | 256 | 256 | 0.701679 | 0.701542 | 0.702157 |
| 384 | 384 | 384 | 0.702635 | 0.702669 | 0.702771 |
| 512 | 512 | 512 | 0.705331 | 0.704717 | 0.706867 |
| 640 | 640 | 640 | 0.715196 | 0.715162 | 0.715264 |
| 768 | 768 | 768 | 0.716663 | 0.716698 | 0.717005 |
| 896 | 896 | 896 | 0.715264 | 0.714547 | 0.716902 |
| 1024 | 1024 | 1024 | 0.716220 | 0.716083 | 0.716493 |
