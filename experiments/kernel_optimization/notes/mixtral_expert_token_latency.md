# Mixtral-8x7B Expert Token-Count Latency Profile

- Date: 2026-07-02T09:34:29
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `mixtral` (`neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`).
- MoE shape: hidden size `4096`, intermediate size `14336`, experts `8`, TP size `2`, local shard intermediate `14336`.
- Synthetic routing: `512` token rows, `top_k=2`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/mixtral_expert_token_latency.svg`
- Raw data: `experiments/kernel_optimization/notes/mixtral_expert_token_latency.json` and `experiments/kernel_optimization/notes/mixtral_expert_token_latency.csv`

## Result

- First point: `0` hot tokens, `2.044826 ms` average.
- Last point: `512` hot tokens, `2.169651 ms` average (+6.10% versus first point).
- Fastest point: `256` hot tokens, `1.914197 ms` average.
- Slowest point: `448` hot tokens, `2.321579 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 147 | 2.044826 | 2.042266 | 2.106061 |
| 32 | 32 | 142 | 2.084352 | 2.083738 | 2.123674 |
| 64 | 64 | 138 | 2.167194 | 2.166886 | 2.169139 |
| 128 | 128 | 129 | 2.147669 | 2.146918 | 2.150810 |
| 192 | 192 | 192 | 2.123537 | 2.123571 | 2.123674 |
| 256 | 256 | 256 | 1.914197 | 1.918054 | 1.928192 |
| 320 | 320 | 320 | 2.212489 | 2.212557 | 2.213274 |
| 384 | 384 | 384 | 2.037931 | 2.038272 | 2.038579 |
| 448 | 448 | 448 | 2.321579 | 2.317722 | 2.331546 |
| 512 | 512 | 512 | 2.169651 | 2.170470 | 2.183987 |
