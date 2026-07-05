# Qwen3-30B-A3B Expert Token-Count Latency Profile

- Date: 2026-07-02T11:13:47
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `qwen` (`Qwen/Qwen3-30B-A3B-Instruct-2507`).
- MoE shape: hidden size `2048`, intermediate size `768`, experts `128`, TP size `1`, local shard intermediate `1536`.
- Synthetic routing: `1024` token rows, `top_k=8`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Metric: `slowest-expert`.
- Timing: CUDA events, `10` warmup calls, `10` samples x `10` iterations.
- Outlier filtering: `filter_outliers=True`, `outlier_z=3.5`. Reported latency stats and figure deltas use the filtered samples; raw samples are retained in the JSON.
- Figure: `experiments/kernel_optimization/notes/plots/qwen_slowest_expert_latency_1024tok_tp1.svg`
- Figure x-axis: `max-violation`.
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/qwen_slowest_expert_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/qwen_slowest_expert_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `0.059156 ms` average.
- Last point: `1024` hot tokens, `0.073759 ms` average (+24.68% versus first point).
- Fastest point: `128` hot tokens, `0.058957 ms` average.
- Slowest point: `1024` hot tokens, `0.073759 ms` average.

## Data

| hot expert tokens | max violation | expert 0 assignments | max expert assignments | slowest expert tokens | filtered avg ms | raw avg ms | outliers | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.015625 | 0 | 65 | 65 | 0.059156 | 0.059156 | 0 | 0.058470 | 0.060621 |
| 64 | 0.015625 | 64 | 65 | 65 | 0.059873 | 0.059873 | 0 | 0.058675 | 0.062054 |
| 128 | 1.000000 | 128 | 128 | 128 | 0.058957 | 0.059668 | 2 | 0.058573 | 0.059699 |
| 256 | 3.000000 | 256 | 256 | 256 | 0.060406 | 0.060406 | 0 | 0.060416 | 0.062259 |
| 384 | 5.000000 | 384 | 384 | 384 | 0.059403 | 0.059556 | 1 | 0.059290 | 0.059904 |
| 512 | 7.000000 | 512 | 512 | 512 | 0.059529 | 0.059658 | 1 | 0.059494 | 0.059802 |
| 640 | 9.000000 | 640 | 640 | 640 | 0.060928 | 0.060979 | 1 | 0.060928 | 0.061030 |
| 768 | 11.000000 | 768 | 768 | 768 | 0.062167 | 0.062167 | 0 | 0.062157 | 0.062259 |
| 896 | 13.000000 | 896 | 896 | 896 | 0.072561 | 0.072561 | 0 | 0.072499 | 0.072704 |
| 1024 | 15.000000 | 1024 | 1024 | 1024 | 0.073759 | 0.073759 | 0 | 0.073728 | 0.073830 |
