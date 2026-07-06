# DeepSeek-MoE-16B Expert Token-Count Latency Profile

- Date: 2026-07-02T11:14:23
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `deepseek` (`deepseek-ai/deepseek-moe-16b-chat`).
- MoE shape: hidden size `2048`, intermediate size `1408`, experts `64`, TP size `1`, local shard intermediate `2816`.
- Synthetic routing: `1024` token rows, `top_k=6`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Metric: `slowest-expert`.
- Timing: CUDA events, `10` warmup calls, `10` samples x `10` iterations.
- Outlier filtering: `filter_outliers=True`, `outlier_z=3.5`. Reported latency stats and figure deltas use the filtered samples; raw samples are retained in the JSON.
- Figure: `experiments/kernel_optimization/notes/plots/deepseek_slowest_expert_latency_1024tok_tp1.svg`
- Figure x-axis: `max-violation`.
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/deepseek_slowest_expert_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/deepseek_slowest_expert_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `0.058789 ms` average.
- Last point: `1024` hot tokens, `0.117535 ms` average (+99.93% versus first point).
- Fastest point: `0` hot tokens, `0.058789 ms` average.
- Slowest point: `1024` hot tokens, `0.117535 ms` average.

## Data

| hot expert tokens | max violation | expert 0 assignments | max expert assignments | slowest expert tokens | filtered avg ms | raw avg ms | outliers | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.020833 | 0 | 98 | 98 | 0.058789 | 0.058921 | 1 | 0.058778 | 0.058982 |
| 64 | 0.020833 | 64 | 98 | 98 | 0.058890 | 0.058890 | 0 | 0.058675 | 0.059597 |
| 128 | 0.333333 | 128 | 128 | 98 | 0.059255 | 0.059361 | 1 | 0.059085 | 0.059904 |
| 256 | 1.666667 | 256 | 256 | 256 | 0.060426 | 0.060426 | 0 | 0.060314 | 0.061030 |
| 384 | 3.000000 | 384 | 384 | 384 | 0.064000 | 0.064000 | 0 | 0.064000 | 0.064205 |
| 512 | 4.333333 | 512 | 512 | 512 | 0.071025 | 0.071025 | 0 | 0.071066 | 0.071066 |
| 640 | 5.666667 | 640 | 640 | 640 | 0.096195 | 0.096195 | 0 | 0.096154 | 0.096358 |
| 768 | 7.000000 | 768 | 768 | 768 | 0.099215 | 0.099215 | 0 | 0.099226 | 0.099430 |
| 896 | 8.333333 | 896 | 896 | 896 | 0.116101 | 0.116101 | 0 | 0.116019 | 0.116224 |
| 1024 | 9.666667 | 1024 | 1024 | 1024 | 0.117535 | 0.117535 | 0 | 0.117453 | 0.117658 |
