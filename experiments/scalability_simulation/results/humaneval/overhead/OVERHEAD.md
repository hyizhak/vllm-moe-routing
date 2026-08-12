# Routing-kernel overhead measurement

All latencies below are CUDA-event measurements on one idle GPU. `Ours total` combines the serving-style comm-cost routing call with a restore-subtracted timing of the complete active post-balance stage (rank reset/count, pool derivation, and placement with real movers). The largest shape for each model also passes the harness's Python-golden correctness checks.

Capacity factor: `1.1`. Dtype: `bfloat16`.

```text
0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 580.82.07, 97887 MiB
1, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 580.82.07, 97887 MiB
```

Production-op invariant evidence: [`e2e_correctness.json`](e2e_correctness.json).

## Measured local-token matrix

| Model | Tokens | Top-k | Comm route | Post-balance | Ours total | Increment / MoE layer |
|---|---:|---:|---:|---:|---:|---:|
| mixtral | 64 | 16.67 us | 23.26 us | 33.73 us | 56.99 us | 40.32 us |
| mixtral | 128 | 16.22 us | 23.29 us | 33.60 us | 56.89 us | 40.66 us |
| mixtral | 256 | 15.92 us | 22.60 us | 32.83 us | 55.43 us | 39.51 us |
| mixtral | 512 | 16.90 us | 23.61 us | 33.44 us | 57.05 us | 40.15 us |
| deepseek | 64 | 16.60 us | 23.10 us | 42.37 us | 65.47 us | 48.87 us |
| deepseek | 128 | 16.27 us | 23.83 us | 43.62 us | 67.45 us | 51.18 us |
| deepseek | 256 | 16.55 us | 23.53 us | 44.32 us | 67.85 us | 51.30 us |
| deepseek | 512 | 16.77 us | 23.43 us | 47.04 us | 70.47 us | 53.70 us |
| qwen | 64 | 16.14 us | 22.85 us | 55.62 us | 78.47 us | 62.33 us |
| qwen | 128 | 17.66 us | 24.91 us | 56.13 us | 81.04 us | 63.39 us |
| qwen | 256 | 16.68 us | 23.35 us | 59.20 us | 82.55 us | 65.87 us |
| qwen | 512 | 17.24 us | 24.25 us | 58.66 us | 82.90 us | 65.66 us |

## Launch-scale accounting at the HumanEval median shape

The critical-path column does not multiply latency by GPU count because GPU ranks launch concurrently. Cluster GPU-time and launch count do scale with GPU count. These columns are accounting based on the measured single-GPU kernel latency, not physical 4–32 GPU measurements.

| Model | GPUs | HumanEval p50 / measured tokens | MoE layers | Baseline / ours launches | Incremental critical path | Incremental cluster GPU-time |
|---|---:|---:|---:|---:|---:|---:|
| mixtral | 2 | 194/256 | 32 | 64/384 | 1.264 ms | 2.529 GPU-ms |
| mixtral | 4 | 194/256 | 32 | 128/768 | 1.264 ms | 5.057 GPU-ms |
| mixtral | 8 | 194/256 | 32 | 256/1536 | 1.264 ms | 10.114 GPU-ms |
| mixtral | 16 | 194/256 | 32 | 512/3072 | 1.264 ms | 20.229 GPU-ms |
| mixtral | 32 | 194/256 | 32 | 1024/6144 | 1.264 ms | 40.457 GPU-ms |
| deepseek | 2 | 366/512 | 27 | 54/324 | 1.450 ms | 2.900 GPU-ms |
| deepseek | 4 | 366/512 | 27 | 108/648 | 1.450 ms | 5.799 GPU-ms |
| deepseek | 8 | 366/512 | 27 | 216/1296 | 1.450 ms | 11.599 GPU-ms |
| deepseek | 16 | 366/512 | 27 | 432/2592 | 1.450 ms | 23.198 GPU-ms |
| deepseek | 32 | 366/512 | 27 | 864/5184 | 1.450 ms | 46.396 GPU-ms |
| qwen | 2 | 183/256 | 48 | 96/576 | 3.162 ms | 6.323 GPU-ms |
| qwen | 4 | 183/256 | 48 | 192/1152 | 3.162 ms | 12.647 GPU-ms |
| qwen | 8 | 183/256 | 48 | 384/2304 | 3.162 ms | 25.294 GPU-ms |
| qwen | 16 | 183/256 | 48 | 768/4608 | 3.162 ms | 50.588 GPU-ms |
| qwen | 32 | 183/256 | 48 | 1536/9216 | 3.162 ms | 101.175 GPU-ms |

## Interpretation limits

- This isolates routing. It must not be presented as end-to-end request latency or throughput overhead; MoE GEMMs, all-to-all, attention, and scheduler overlap are outside the timing region.
- CUDA-event timing excludes Python wall time but includes device work from output allocation/fill in the serving-style routing call. Scratch buffers in the post-balance harness are preallocated, as in steady-state serving.
- Ours uses six device operations per MoE layer: random subsample fill, comm-cost routing, rank-load reset, rank counting, candidate-pool derivation, and placement. Top-k uses one fused routing launch.
- Post-balance timings force a skewed assignment so derive/place take their active paths. Already-balanced launches return early after the rank count and are cheaper; the reported post-balance value is therefore a conservative active-stage overhead.
- The full active-stage timing restores the same skewed first-stage assignment before every iteration, then subtracts a separately measured restore-only time. This keeps placement mover atomics in the timing without charging for harness-only copies.
- The 64/128/256/512 shapes bracket the measured HumanEval p05–p95 local launch sizes. The scale table chooses the first measured shape at or above each trace median and therefore errs slightly upward.
