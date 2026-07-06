# Mixtral-8x7B Expert Token-Count Latency Profile

- Date: 2026-07-02T11:13:16
- Device: NVIDIA A100 80GB PCIe
- Dtype: `bfloat16`
- Model preset: `mixtral` (`neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`).
- MoE shape: hidden size `4096`, intermediate size `14336`, experts `8`, TP size `1`, local shard intermediate `28672`.
- Synthetic routing: `1024` token rows, `top_k=2`, expert 0 hot-count sweep; remaining assignments are round-robin balanced over experts 1..E-1.
- Metric: `slowest-expert`.
- Timing: CUDA events, `10` warmup calls, `10` samples x `10` iterations.
- Outlier filtering: `filter_outliers=True`, `outlier_z=3.5`. Reported latency stats and figure deltas use the filtered samples; raw samples are retained in the JSON.
- Figure: `experiments/kernel_optimization/notes/plots/mixtral_slowest_expert_latency_1024tok_tp1.svg`
- Figure x-axis: `max-violation`.
- Figure y-axis: average latency delta percentage versus the first sweep point (`0` hot tokens).
- Raw data: `experiments/kernel_optimization/notes/mixtral_slowest_expert_latency_1024tok_tp1.json` and `experiments/kernel_optimization/notes/mixtral_slowest_expert_latency_1024tok_tp1.csv`

## Result

- First point: `0` hot tokens, `0.729395 ms` average.
- Last point: `1024` hot tokens, `1.833916 ms` average (+151.43% versus first point).
- Fastest point: `128` hot tokens, `0.719555 ms` average.
- Slowest point: `1024` hot tokens, `1.833916 ms` average.

## Data

| hot expert tokens | max violation | expert 0 assignments | max expert assignments | slowest expert tokens | filtered avg ms | raw avg ms | outliers | p50 ms | p90 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.144531 | 0 | 293 | 293 | 0.729395 | 0.729528 | 1 | 0.729395 | 0.729600 |
| 64 | 0.109375 | 64 | 284 | 284 | 0.729259 | 0.728484 | 1 | 0.729293 | 0.729395 |
| 128 | 0.074219 | 128 | 275 | 275 | 0.719555 | 0.719555 | 0 | 0.719462 | 0.719872 |
| 256 | 0.003906 | 256 | 257 | 257 | 0.721992 | 0.721992 | 0 | 0.718746 | 0.734413 |
| 384 | 0.500000 | 384 | 384 | 384 | 0.775567 | 0.775567 | 0 | 0.775578 | 0.775782 |
| 512 | 1.000000 | 512 | 512 | 512 | 0.991514 | 0.989133 | 2 | 0.991437 | 0.991744 |
| 640 | 1.500000 | 640 | 640 | 640 | 1.226411 | 1.214556 | 4 | 1.226342 | 1.226445 |
| 768 | 2.000000 | 768 | 768 | 768 | 1.419302 | 1.406321 | 2 | 1.417830 | 1.427149 |
| 896 | 2.500000 | 896 | 896 | 896 | 1.712299 | 1.701140 | 1 | 1.708544 | 1.730048 |
| 1024 | 3.000000 | 1024 | 1024 | 1024 | 1.833916 | 1.822874 | 4 | 1.833677 | 1.834291 |
