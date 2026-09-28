# mixtral / gsm8k / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:36:48+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.27 | +0.54 | +0.54 | -6.48 | -6.46 | +0.46 | -0.53 | - |
| 5 | -0.03 | -0.69 | -0.69 | -7.45 | -2.76 | -0.70 | -0.97 | clean-sweep |
| 8 | -0.06 | -2.60 | -2.60 | -4.24 | -3.55 | -2.61 | -3.29 | clean-sweep |
| 12 | +0.19 | -2.87 | -2.87 | -2.21 | -3.63 | -2.87 | -3.64 | clean-sweep |
| 17 | +0.65 | -4.88 | -4.88 | -4.51 | -4.17 | -4.88 | -6.33 | clean-sweep |
| 20 | +0.61 | -3.37 | -3.37 | -2.95 | -5.66 | -3.37 | -4.39 | clean-sweep |
| 30 | +1.21 | -3.52 | -3.52 | +1.71 | -4.84 | -3.53 | -2.97 | - |
| 50 | +2.09 | -4.07 | -4.07 | -12.09 | -3.35 | -4.07 | -3.79 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 464.7 | 35.35 | 35.54 | 87.6 | 81.9 | 106.6 | 99.7 | 0.00 | 0.00 |
| 5 | 1 | 1094.7 | 1094.4 | 43.91 | 43.61 | 97.3 | 90.0 | 116.2 | 113.0 | 0.31 | 0.21 |
| 8 | 1 | 1723.7 | 1722.6 | 54.02 | 52.62 | 105.7 | 101.3 | 132.7 | 128.0 | 0.30 | 0.13 |
| 12 | 1 | 2532.8 | 2537.6 | 72.52 | 70.44 | 138.3 | 135.3 | 163.6 | 157.7 | 0.70 | 0.66 |
| 17 | 1 | 3348.9 | 3370.7 | 97.01 | 92.27 | 174.3 | 166.5 | 210.9 | 202.1 | 0.06 | 0.09 |
| 20 | 1 | 3782.2 | 3805.4 | 111.64 | 107.88 | 195.3 | 189.5 | 238.3 | 224.8 | 0.64 | 0.10 |
| 30 | 1 | 4901.3 | 4960.5 | 164.04 | 158.26 | 325.9 | 331.5 | 337.3 | 321.0 | 0.00 | 0.28 |
| 50 | 1 | 5832.9 | 5954.6 | 311.64 | 298.96 | 728.9 | 640.7 | 631.6 | 610.4 | 0.65 | 0.33 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.40 | +2.09 | -0.27 | 5/8 |
| TPOT | -3.12 | -4.88 | +0.54 | 7/8 |
| ITL | -3.12 | -4.88 | +0.54 | 7/8 |
| p99 ITL | -4.37 | -12.09 | +1.71 | 7/8 |
| med TTFT | -3.90 | -6.46 | -2.76 | 8/8 |
| e2el | -3.12 | -4.88 | +0.46 | 7/8 |
| p99 TPOT | -3.47 | -6.33 | -0.53 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-pb-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 7/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.31 | +0.78 | +0.78 | -6.98 | -4.69 | +0.70 | -0.18 | - |
| 5 | -0.08 | -1.11 | -1.11 | -7.19 | -3.15 | -1.12 | -1.47 | clean-sweep |
| 8 | -0.12 | -1.90 | -1.90 | -1.59 | -3.18 | -1.90 | -2.16 | clean-sweep |
| 12 | +0.25 | -3.72 | -3.72 | -4.69 | -4.62 | -3.72 | -4.43 | clean-sweep |
| 17 | +0.31 | -3.59 | -3.59 | -6.98 | -2.83 | -3.59 | -4.70 | clean-sweep |
| 20 | +0.57 | -3.55 | -3.55 | -3.81 | -4.91 | -3.55 | -4.76 | clean-sweep |
| 30 | +0.86 | -2.32 | -2.32 | -1.61 | -4.45 | -2.34 | -1.90 | clean-sweep |
| 50 | +2.17 | -3.37 | -3.37 | -8.70 | -2.91 | -3.38 | -3.07 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 464.5 | 35.35 | 35.63 | 87.6 | 81.5 | 106.6 | 101.6 | 0.00 | 0.00 |
| 5 | 1 | 1094.7 | 1093.8 | 43.91 | 43.42 | 97.3 | 90.3 | 116.2 | 112.5 | 0.31 | 0.00 |
| 8 | 1 | 1723.7 | 1721.7 | 54.02 | 53.00 | 105.7 | 104.1 | 132.7 | 128.5 | 0.30 | 0.04 |
| 12 | 1 | 2532.8 | 2539.3 | 72.52 | 69.82 | 138.3 | 131.8 | 163.6 | 156.1 | 0.70 | 0.83 |
| 17 | 1 | 3348.9 | 3359.4 | 97.01 | 93.53 | 174.3 | 162.2 | 210.9 | 204.9 | 0.06 | 0.15 |
| 20 | 1 | 3782.2 | 3803.9 | 111.64 | 107.68 | 195.3 | 187.8 | 238.3 | 226.6 | 0.64 | 0.03 |
| 30 | 1 | 4901.3 | 4943.3 | 164.04 | 160.23 | 325.9 | 320.7 | 337.3 | 322.3 | 0.00 | 0.14 |
| 50 | 1 | 5832.9 | 5959.3 | 311.64 | 301.14 | 728.9 | 665.5 | 631.6 | 613.2 | 0.65 | 0.29 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.28 | +2.17 | -0.31 | 5/8 |
| TPOT | -2.85 | -3.72 | +0.78 | 7/8 |
| ITL | -2.85 | -3.72 | +0.78 | 7/8 |
| p99 ITL | -5.83 | -8.70 | -1.59 | 8/8 |
| med TTFT | -3.82 | -4.91 | -2.83 | 8/8 |
| e2el | -2.86 | -3.72 | +0.70 | 7/8 |
| p99 TPOT | -2.61 | -4.76 | -0.18 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-pb-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 7/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.41 | +1.01 | +1.01 | -6.91 | -0.44 | +0.96 | +0.26 | - |
| 5 | -0.20 | -0.34 | -0.34 | -7.00 | -2.94 | -0.36 | -0.93 | clean-sweep |
| 8 | -0.10 | -2.19 | -2.19 | -4.41 | -2.02 | -2.19 | -2.79 | clean-sweep |
| 12 | -0.12 | -3.53 | -3.53 | -6.30 | -1.42 | -3.52 | -4.29 | clean-sweep |
| 17 | +0.37 | -3.64 | -3.64 | -2.26 | -3.69 | -3.65 | -4.47 | clean-sweep |
| 20 | +0.42 | -3.36 | -3.36 | -3.12 | -4.42 | -3.35 | -3.91 | clean-sweep |
| 30 | +1.12 | -3.90 | -3.90 | -0.06 | -5.35 | -3.91 | -2.98 | clean-sweep |
| 50 | +1.84 | -3.32 | -3.32 | -7.07 | -1.52 | -3.32 | -2.79 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 464.0 | 35.35 | 35.71 | 87.6 | 81.5 | 106.6 | 106.1 | 0.00 | 0.00 |
| 5 | 1 | 1094.7 | 1092.5 | 43.91 | 43.76 | 97.3 | 90.4 | 116.2 | 112.8 | 0.31 | 0.43 |
| 8 | 1 | 1723.7 | 1722.0 | 54.02 | 52.84 | 105.7 | 101.1 | 132.7 | 130.1 | 0.30 | 0.49 |
| 12 | 1 | 2532.8 | 2529.7 | 72.52 | 69.96 | 138.3 | 129.6 | 163.6 | 161.3 | 0.70 | 0.18 |
| 17 | 1 | 3348.9 | 3361.3 | 97.01 | 93.48 | 174.3 | 170.4 | 210.9 | 203.1 | 0.06 | 0.73 |
| 20 | 1 | 3782.2 | 3798.0 | 111.64 | 107.89 | 195.3 | 189.2 | 238.3 | 227.8 | 0.64 | 0.33 |
| 30 | 1 | 4901.3 | 4956.2 | 164.04 | 157.64 | 325.9 | 325.7 | 337.3 | 319.2 | 0.00 | 0.08 |
| 50 | 1 | 5832.9 | 5940.4 | 311.64 | 301.30 | 728.9 | 677.4 | 631.6 | 622.0 | 0.65 | 0.07 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.13 | +1.84 | -0.41 | 4/8 |
| TPOT | -3.34 | -3.90 | +1.01 | 7/8 |
| ITL | -3.34 | -3.90 | +1.01 | 7/8 |
| p99 ITL | -5.36 | -7.07 | -0.06 | 8/8 |
| med TTFT | -2.48 | -5.35 | -0.44 | 8/8 |
| e2el | -3.34 | -3.91 | +0.96 | 7/8 |
| p99 TPOT | -2.89 | -4.47 | +0.26 | 7/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-pb-only-6-5-dpep4-deepep-ll-results`

</details>
