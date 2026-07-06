# Mixtral-8x7B Expert Token-Count Latency Profile

- Date: 2026-07-02T10:46:42
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `mixtral` (`neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`).
- MoE shape: hidden size `4096`, intermediate size `14336`, experts `8`, TP size `2`, local shard intermediate `14336`.
- Synthetic routing: `1024` token rows, `top_k=2`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Timing: CUDA events, `5` warmup calls, `3` samples x `10` iterations.
- Figure: `experiments/kernel_optimization/notes/plots/mixtral_expert_token_latency_1024tok.svg`
- Raw data: `experiments/kernel_optimization/notes/mixtral_expert_token_latency_1024tok.json` and `experiments/kernel_optimization/notes/mixtral_expert_token_latency_1024tok.csv`

## Result

- First point: `0` hot tokens, `3.242564 ms` average.
- Last point: `1024` hot tokens, `3.554850 ms` average (+9.63% versus first point).
- Fastest point: `0` hot tokens, `3.242564 ms` average.
- Slowest point: `640` hot tokens, `3.574955 ms` average.

## Data

| hot expert tokens | expert 0 assignments | max expert assignments | avg ms | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 293 | 3.242564 | 3.316736 | 3.370496 |
| 64 | 64 | 284 | 3.300455 | 3.338650 | 3.413914 |
| 128 | 128 | 275 | 3.431629 | 3.431629 | 3.432960 |
| 256 | 256 | 257 | 3.285914 | 3.286016 | 3.286938 |
| 384 | 384 | 384 | 3.357799 | 3.367834 | 3.369677 |
| 512 | 512 | 512 | 3.291238 | 3.296666 | 3.301786 |
| 640 | 640 | 640 | 3.574955 | 3.581747 | 3.589632 |
| 768 | 768 | 768 | 3.406473 | 3.416781 | 3.466650 |
| 896 | 896 | 896 | 3.481361 | 3.463373 | 3.518259 |
| 1024 | 1024 | 1024 | 3.554850 | 3.554099 | 3.559629 |
