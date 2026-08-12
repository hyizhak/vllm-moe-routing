# Router-score LASER scalability replay

This study replays deterministic routing from router logits captured during vanilla HumanEval inference. Experts have one linear owner; when GPUs exceed experts, the additional ranks are empty rather than receiving fabricated replicas.

## Captured evidence

| Model | Checkpoint | Prompts | Layers | Launches | Token-layer rows | Router scores |
|---|---|---:|---:|---:|---:|---:|
| mixtral | `neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8` | 32 | 32 | 2,048 | 177,568 | 1,420,544 |
| deepseek | `deepseek-ai/deepseek-moe-16b-chat` | 32 | 27 | 1,728 | 150,390 | 9,624,960 |
| qwen | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 32 | 48 | 3,072 | 212,448 | 27,193,344 |

## Token-weighted results

Every delta is `Top-k - method`: positive means the method is lower (better), while negative means it is higher (worse). These signed differences can be negative even though every underlying metric is non-negative. Score loss is relative selected probability mass loss versus native Top-k.

`LASER load` is PB-only routing applied to native Top-k; `LASER combined` applies communication-aware LASER followed by PB.

| Model | GPUs | Method | Global I | Dispatch I | Remote | Fan-out | Δglobal I | Δremote | Δfan-out | Score loss |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixtral | 2 | Top-k | 1.119 | 1.128 | 0.499 | 1.580 | +0.000 | +0.000 | +0.000 | 0.00% |
| mixtral | 2 | LASER comm | 1.111 | 1.258 | 0.383 | 1.472 | +0.009 | +0.116 | +0.108 | 4.99% |
| mixtral | 2 | LASER combined | 1.032 | 1.113 | 0.455 | 1.486 | +0.087 | +0.044 | +0.093 | 4.94% |
| mixtral | 2 | LASER load | 1.088 | 1.095 | 0.499 | 1.576 | +0.031 | +0.000 | +0.004 | 0.67% |
| mixtral | 4 | Top-k | 1.298 | 1.355 | 0.750 | 1.858 | +0.000 | +0.000 | +0.000 | 0.00% |
| mixtral | 4 | LASER comm | 1.299 | 1.490 | 0.668 | 1.790 | -0.001 | +0.082 | +0.068 | 3.49% |
| mixtral | 4 | LASER combined | 1.172 | 1.215 | 0.728 | 1.815 | +0.127 | +0.023 | +0.043 | 4.37% |
| mixtral | 4 | LASER load | 1.183 | 1.213 | 0.750 | 1.859 | +0.115 | +0.000 | -0.001 | 1.80% |
| mixtral | 8 | Top-k | 1.600 | 1.835 | 0.875 | 2.000 | +0.000 | +0.000 | +0.000 | 0.00% |
| mixtral | 8 | LASER comm | 1.589 | 1.887 | 0.834 | 2.000 | +0.011 | +0.041 | +0.000 | 1.40% |
| mixtral | 8 | LASER combined | 1.378 | 1.532 | 0.862 | 2.000 | +0.223 | +0.013 | +0.000 | 3.56% |
| mixtral | 8 | LASER load | 1.382 | 1.534 | 0.875 | 2.000 | +0.219 | +0.000 | +0.000 | 2.66% |
| mixtral | 16 | Top-k | 3.201 | 4.022 | 0.936 | 2.000 | +0.000 | +0.000 | +0.000 | 0.00% |
| mixtral | 16 | LASER comm | 3.189 | 4.072 | 0.916 | 2.000 | +0.011 | +0.020 | +0.000 | 0.82% |
| mixtral | 16 | LASER combined | 3.078 | 3.791 | 0.920 | 2.000 | +0.122 | +0.016 | +0.000 | 1.76% |
| mixtral | 16 | LASER load | 3.085 | 3.750 | 0.936 | 2.000 | +0.116 | +0.000 | +0.000 | 1.06% |
| mixtral | 32 | Top-k | 6.401 | 8.961 | 0.969 | 2.000 | +0.000 | +0.000 | +0.000 | 0.00% |
| mixtral | 32 | LASER comm | 6.384 | 8.991 | 0.958 | 2.000 | +0.018 | +0.010 | +0.000 | 0.54% |
| mixtral | 32 | LASER combined | 6.383 | 8.990 | 0.958 | 2.000 | +0.018 | +0.010 | +0.000 | 0.54% |
| mixtral | 32 | LASER load | 6.401 | 8.960 | 0.969 | 2.000 | +0.000 | +0.000 | +0.000 | 0.01% |
| deepseek | 2 | Top-k | 1.073 | 1.079 | 0.501 | 1.977 | +0.000 | +0.000 | +0.000 | 0.00% |
| deepseek | 2 | LASER comm | 1.077 | 1.175 | 0.419 | 1.908 | -0.005 | +0.082 | +0.068 | 3.67% |
| deepseek | 2 | LASER combined | 1.025 | 1.094 | 0.460 | 1.920 | +0.048 | +0.041 | +0.057 | 3.55% |
| deepseek | 2 | LASER load | 1.058 | 1.064 | 0.500 | 1.973 | +0.015 | +0.000 | +0.004 | 0.19% |
| deepseek | 4 | Top-k | 1.197 | 1.234 | 0.750 | 3.348 | +0.000 | +0.000 | +0.000 | 0.00% |
| deepseek | 4 | LASER comm | 1.210 | 1.294 | 0.707 | 3.080 | -0.013 | +0.043 | +0.268 | 3.50% |
| deepseek | 4 | LASER combined | 1.119 | 1.146 | 0.732 | 3.145 | +0.077 | +0.018 | +0.202 | 3.82% |
| deepseek | 4 | LASER load | 1.122 | 1.141 | 0.750 | 3.327 | +0.074 | +0.000 | +0.020 | 0.80% |
| deepseek | 8 | Top-k | 1.397 | 1.553 | 0.875 | 4.541 | +0.000 | +0.000 | +0.000 | 0.00% |
| deepseek | 8 | LASER comm | 1.412 | 1.608 | 0.853 | 4.249 | -0.015 | +0.022 | +0.292 | 2.84% |
| deepseek | 8 | LASER combined | 1.222 | 1.301 | 0.868 | 4.382 | +0.175 | +0.007 | +0.159 | 3.77% |
| deepseek | 8 | LASER load | 1.217 | 1.290 | 0.875 | 4.550 | +0.180 | +0.000 | -0.009 | 1.54% |
| deepseek | 16 | Top-k | 1.713 | 2.220 | 0.937 | 5.330 | +0.000 | +0.000 | +0.000 | 0.00% |
| deepseek | 16 | LASER comm | 1.720 | 2.290 | 0.927 | 5.140 | -0.008 | +0.011 | +0.190 | 2.34% |
| deepseek | 16 | LASER combined | 1.474 | 1.895 | 0.936 | 5.316 | +0.239 | +0.002 | +0.014 | 3.80% |
| deepseek | 16 | LASER load | 1.450 | 1.827 | 0.937 | 5.397 | +0.262 | +0.000 | -0.067 | 2.33% |
| deepseek | 32 | Top-k | 2.281 | 3.658 | 0.969 | 5.769 | +0.000 | +0.000 | +0.000 | 0.00% |
| deepseek | 32 | LASER comm | 2.279 | 3.804 | 0.963 | 5.689 | +0.002 | +0.005 | +0.079 | 2.07% |
| deepseek | 32 | LASER combined | 2.048 | 3.257 | 0.966 | 5.785 | +0.233 | +0.003 | -0.016 | 3.36% |
| deepseek | 32 | LASER load | 2.034 | 3.232 | 0.969 | 5.803 | +0.247 | +0.000 | -0.035 | 1.84% |
| qwen | 2 | Top-k | 1.131 | 1.134 | 0.499 | 1.992 | +0.000 | +0.000 | +0.000 | 0.00% |
| qwen | 2 | LASER comm | 1.137 | 1.204 | 0.425 | 1.940 | -0.006 | +0.074 | +0.052 | 3.15% |
| qwen | 2 | LASER combined | 1.065 | 1.116 | 0.469 | 1.961 | +0.066 | +0.030 | +0.031 | 2.97% |
| qwen | 2 | LASER load | 1.086 | 1.088 | 0.500 | 1.984 | +0.045 | +0.000 | +0.008 | 0.54% |
| qwen | 4 | Top-k | 1.358 | 1.380 | 0.750 | 3.613 | +0.000 | +0.000 | +0.000 | 0.00% |
| qwen | 4 | LASER comm | 1.386 | 1.433 | 0.712 | 3.326 | -0.029 | +0.038 | +0.287 | 3.22% |
| qwen | 4 | LASER combined | 1.200 | 1.211 | 0.742 | 3.467 | +0.158 | +0.009 | +0.146 | 3.60% |
| qwen | 4 | LASER load | 1.190 | 1.198 | 0.750 | 3.570 | +0.168 | +0.000 | +0.043 | 1.62% |
| qwen | 8 | Top-k | 1.701 | 1.792 | 0.874 | 5.357 | +0.000 | +0.000 | +0.000 | 0.00% |
| qwen | 8 | LASER comm | 1.742 | 1.864 | 0.855 | 4.961 | -0.041 | +0.019 | +0.396 | 2.64% |
| qwen | 8 | LASER combined | 1.453 | 1.504 | 0.871 | 5.243 | +0.248 | +0.003 | +0.114 | 3.63% |
| qwen | 8 | LASER load | 1.429 | 1.475 | 0.875 | 5.366 | +0.273 | +0.000 | -0.009 | 2.17% |
| qwen | 16 | Top-k | 2.424 | 2.743 | 0.938 | 6.576 | +0.000 | +0.000 | +0.000 | 0.00% |
| qwen | 16 | LASER comm | 2.458 | 2.844 | 0.928 | 6.262 | -0.034 | +0.010 | +0.314 | 2.14% |
| qwen | 16 | LASER combined | 2.120 | 2.318 | 0.936 | 6.612 | +0.304 | +0.002 | -0.036 | 3.33% |
| qwen | 16 | LASER load | 2.092 | 2.274 | 0.938 | 6.693 | +0.332 | +0.000 | -0.118 | 2.12% |
| qwen | 32 | Top-k | 3.741 | 4.405 | 0.969 | 7.329 | +0.000 | +0.000 | +0.000 | 0.00% |
| qwen | 32 | LASER comm | 3.742 | 4.569 | 0.964 | 7.156 | -0.001 | +0.005 | +0.173 | 1.85% |
| qwen | 32 | LASER combined | 3.378 | 3.854 | 0.967 | 7.411 | +0.363 | +0.002 | -0.082 | 2.89% |
| qwen | 32 | LASER load | 3.367 | 3.815 | 0.969 | 7.435 | +0.374 | +0.000 | -0.106 | 1.79% |

## Replay contract and limitations

- C-to-M selection seed: `20260710`; `epsilon_high=1.0` and `t_fix=0.3` anchored at the strongest Top-k score.
- Post-balance capacity factor: `1.1`; token/slot processing order is deterministic rather than CUDA-atomic.
- Captured logits come from vanilla model trajectories. Offline LASER does not feed changed expert outputs back into later-layer hidden states.
- Virtual source ranks receive captured rows round-robin. This removes unknown request-to-rank scheduling as a confounder.
- Native DeepSeek grouped routing metadata is retained. In this checkpoint the capture reports a single expert group, making it equivalent to ordinary Top-k.
- These are routing replays, not multi-GPU latency measurements.
