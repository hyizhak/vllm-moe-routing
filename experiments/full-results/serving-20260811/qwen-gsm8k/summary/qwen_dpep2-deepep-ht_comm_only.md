# qwen / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:32:58+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22, 26, 30
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.29 | +6.12 | +6.12 | +4.42 | +6.28 | +6.12 | +6.00 | - |
| 4 | -1.03 | +6.66 | +6.66 | +4.38 | +3.81 | +6.65 | +6.22 | - |
| 8 | -2.04 | +6.90 | +6.90 | +5.95 | +2.88 | +6.88 | +7.54 | - |
| 12 | -0.89 | +1.88 | +1.88 | +0.49 | +0.48 | +1.89 | +0.74 | - |
| 16 | -1.13 | +1.25 | +1.25 | +7.99 | -0.80 | +1.25 | +0.82 | - |
| 20 | -0.84 | +0.82 | +0.82 | -2.35 | +0.10 | +0.81 | +0.27 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 422.6 | 417.2 | 59.77 | 63.42 | 84.8 | 88.6 | 115.2 | 122.5 | 0.14 | 0.30 |
| 4 | 3 | 772.9 | 765.0 | 63.70 | 67.95 | 98.8 | 103.1 | 128.3 | 133.2 | 0.32 | 0.60 |
| 8 | 3 | 1564.0 | 1532.0 | 88.45 | 94.56 | 160.5 | 170.1 | 178.8 | 184.0 | 0.37 | 1.15 |
| 12 | 3 | 2094.6 | 2075.9 | 146.06 | 148.81 | 281.5 | 282.9 | 281.7 | 283.0 | 0.67 | 1.30 |
| 16 | 3 | 2582.2 | 2553.1 | 179.51 | 181.75 | 355.6 | 384.0 | 345.8 | 343.0 | 0.32 | 1.07 |
| 20 | 3 | 3241.6 | 3214.5 | 170.53 | 171.93 | 361.3 | 352.8 | 343.1 | 343.5 | 0.94 | 0.59 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -1.08 | -0.84 | -2.04 | 0/6 |
| TPOT | +4.00 | +0.82 | +6.90 | 0/6 |
| ITL | +4.00 | +0.82 | +6.90 | 0/6 |
| p99 ITL | +4.40 | -2.35 | +7.99 | 1/6 |
| med TTFT | +1.68 | -0.80 | +6.28 | 1/6 |
| e2el | +4.01 | +0.81 | +6.88 | 0/6 |
| p99 TPOT | +3.41 | +0.27 | +7.54 | 0/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-gsm8k/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-gsm8k/qwen-laser-comm-only-32-10-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.40 | +6.29 | +6.29 | +0.01 | +4.47 | +6.27 | +6.33 | - |
| 4 | -1.41 | +5.71 | +5.71 | +0.86 | +2.32 | +5.69 | +4.86 | - |
| 8 | +0.09 | -4.09 | -4.09 | -3.99 | -4.94 | -4.09 | -6.95 | clean-sweep |
| 12 | +4.65 | -12.40 | -12.40 | -11.70 | -11.51 | -12.38 | -11.76 | clean-sweep |
| 16 | +3.77 | -7.39 | -7.39 | -2.50 | -5.56 | -7.37 | -5.07 | clean-sweep |
| 20 | +3.77 | -8.33 | -8.33 | -3.76 | -5.99 | -8.31 | -6.64 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 422.6 | 416.7 | 59.77 | 63.52 | 84.8 | 84.8 | 115.2 | 120.4 | 0.14 | 0.14 |
| 4 | 3 | 772.9 | 762.0 | 63.70 | 67.34 | 98.8 | 99.6 | 128.3 | 131.2 | 0.32 | 0.46 |
| 8 | 3 | 1564.0 | 1565.4 | 88.45 | 84.83 | 160.5 | 154.1 | 178.8 | 170.0 | 0.37 | 0.60 |
| 12 | 3 | 2094.6 | 2192.0 | 146.06 | 127.95 | 281.5 | 248.6 | 281.7 | 249.2 | 0.67 | 1.28 |
| 16 | 3 | 2582.2 | 2679.5 | 179.51 | 166.23 | 355.6 | 346.7 | 345.8 | 326.5 | 0.32 | 0.27 |
| 20 | 3 | 3241.6 | 3363.6 | 170.53 | 156.32 | 361.3 | 347.8 | 343.1 | 322.6 | 0.94 | 1.44 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.93 | +4.65 | -1.41 | 4/6 |
| TPOT | -5.74 | -12.40 | +6.29 | 4/6 |
| ITL | -5.74 | -12.40 | +6.29 | 4/6 |
| p99 ITL | -3.13 | -11.70 | +0.86 | 4/6 |
| med TTFT | -5.25 | -11.51 | +4.47 | 4/6 |
| e2el | -5.73 | -12.38 | +6.27 | 4/6 |
| p99 TPOT | -5.86 | -11.76 | +6.33 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-gsm8k/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-gsm8k/qwen-laser-comm-only-32-16-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.96 | +5.07 | +5.07 | +1.40 | +0.01 | +5.05 | +5.17 | - |
| 4 | -0.94 | +3.62 | +3.62 | -2.38 | +0.03 | +3.60 | +2.71 | - |
| 8 | +0.50 | -8.82 | -8.82 | -8.85 | -7.47 | -8.80 | -12.96 | clean-sweep |
| 12 | +7.14 | -18.27 | -18.27 | -19.68 | -15.79 | -18.25 | -17.86 | clean-sweep |
| 16 | +6.77 | -11.89 | -11.89 | -7.58 | -6.01 | -11.85 | -7.95 | clean-sweep |
| 20 | +5.16 | -9.52 | -9.52 | -5.88 | -7.76 | -9.49 | -7.19 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.6 | 418.6 | 59.77 | 62.80 | 84.8 | 86.0 | 115.2 | 115.3 | 0.14 | 0.12 |
| 4 | 4 | 772.9 | 765.7 | 63.70 | 66.01 | 98.8 | 96.4 | 128.3 | 128.3 | 0.32 | 0.19 |
| 8 | 4 | 1564.0 | 1571.8 | 88.45 | 80.65 | 160.5 | 146.3 | 178.8 | 165.5 | 0.37 | 0.70 |
| 12 | 4 | 2094.6 | 2244.2 | 146.06 | 119.37 | 281.5 | 226.1 | 281.7 | 237.2 | 0.67 | 0.65 |
| 16 | 4 | 2582.2 | 2757.0 | 179.51 | 158.17 | 355.6 | 328.6 | 345.8 | 325.0 | 0.32 | 0.56 |
| 20 | 4 | 3241.6 | 3408.9 | 170.53 | 154.29 | 361.3 | 340.1 | 343.1 | 316.5 | 0.94 | 0.83 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.83 | +7.14 | -0.96 | 4/6 |
| TPOT | -9.17 | -18.27 | +5.07 | 4/6 |
| ITL | -9.17 | -18.27 | +5.07 | 4/6 |
| p99 ITL | -6.73 | -19.68 | +1.40 | 5/6 |
| med TTFT | -6.74 | -15.79 | +0.03 | 4/6 |
| e2el | -9.14 | -18.25 | +5.05 | 4/6 |
| p99 TPOT | -7.57 | -17.86 | +5.17 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-gsm8k/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-gsm8k/qwen-laser-comm-only-32-22-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=26) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.10 | +5.29 | +5.29 | +0.24 | +2.12 | +5.27 | +5.17 | - |
| 4 | -1.25 | +3.59 | +3.59 | -2.23 | +1.65 | +3.57 | +2.45 | - |
| 8 | +0.63 | -9.07 | -9.07 | -9.07 | -9.53 | -9.06 | -13.88 | clean-sweep |
| 12 | +7.16 | -19.08 | -19.08 | -19.47 | -16.57 | -19.06 | -18.96 | clean-sweep |
| 16 | +7.31 | -12.43 | -12.43 | -7.19 | -7.54 | -12.39 | -8.18 | clean-sweep |
| 20 | +5.79 | -9.88 | -9.88 | -6.72 | -8.95 | -9.84 | -7.01 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.6 | 418.0 | 59.77 | 62.93 | 84.8 | 85.0 | 115.2 | 117.7 | 0.14 | 0.33 |
| 4 | 4 | 772.9 | 763.3 | 63.70 | 65.98 | 98.8 | 96.6 | 128.3 | 130.4 | 0.32 | 0.64 |
| 8 | 4 | 1564.0 | 1573.9 | 88.45 | 80.43 | 160.5 | 146.0 | 178.8 | 161.8 | 0.37 | 0.51 |
| 12 | 4 | 2094.6 | 2244.7 | 146.06 | 118.19 | 281.5 | 226.7 | 281.7 | 235.0 | 0.67 | 1.15 |
| 16 | 4 | 2582.2 | 2770.9 | 179.51 | 157.19 | 355.6 | 330.0 | 345.8 | 319.7 | 0.32 | 0.83 |
| 20 | 4 | 3241.6 | 3429.1 | 170.53 | 153.67 | 361.3 | 337.0 | 343.1 | 312.4 | 0.94 | 0.52 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.21 | +7.31 | -1.25 | 4/6 |
| TPOT | -9.48 | -19.08 | +5.29 | 4/6 |
| ITL | -9.48 | -19.08 | +5.29 | 4/6 |
| p99 ITL | -6.96 | -19.47 | +0.24 | 5/6 |
| med TTFT | -8.24 | -16.57 | +2.12 | 4/6 |
| e2el | -9.45 | -19.06 | +5.27 | 4/6 |
| p99 TPOT | -7.59 | -18.96 | +5.17 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-gsm8k/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-gsm8k/qwen-laser-comm-only-32-26-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=30) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.92 | +4.86 | +4.86 | -0.85 | +0.52 | +4.84 | +5.31 | - |
| 4 | -0.96 | +3.67 | +3.67 | -1.04 | -0.87 | +3.63 | +2.68 | - |
| 8 | +0.78 | -9.55 | -9.55 | -11.05 | -9.38 | -9.54 | -13.89 | clean-sweep |
| 12 | +7.36 | -19.23 | -19.23 | -21.33 | -16.67 | -19.20 | -18.96 | clean-sweep |
| 16 | +7.34 | -12.75 | -12.75 | -5.46 | -8.38 | -12.70 | -8.52 | clean-sweep |
| 20 | +5.52 | -8.61 | -8.61 | -2.98 | -5.73 | -8.56 | -5.10 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.6 | 418.7 | 59.77 | 62.67 | 84.8 | 84.1 | 115.2 | 115.8 | 0.14 | 0.00 |
| 4 | 4 | 772.9 | 765.5 | 63.70 | 66.04 | 98.8 | 97.7 | 128.3 | 127.2 | 0.32 | 0.36 |
| 8 | 4 | 1564.0 | 1576.2 | 88.45 | 80.00 | 160.5 | 142.8 | 178.8 | 162.0 | 0.37 | 0.41 |
| 12 | 4 | 2094.6 | 2248.8 | 146.06 | 117.98 | 281.5 | 221.5 | 281.7 | 234.7 | 0.67 | 0.50 |
| 16 | 4 | 2582.2 | 2771.7 | 179.51 | 156.63 | 355.6 | 336.2 | 345.8 | 316.8 | 0.32 | 0.82 |
| 20 | 4 | 3241.6 | 3420.4 | 170.53 | 155.85 | 361.3 | 350.6 | 343.1 | 323.5 | 0.94 | 0.70 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.15 | +7.36 | -0.96 | 4/6 |
| TPOT | -9.08 | -19.23 | +4.86 | 4/6 |
| ITL | -9.08 | -19.23 | +4.86 | 4/6 |
| p99 ITL | -4.22 | -21.33 | -0.85 | 6/6 |
| med TTFT | -7.06 | -16.67 | +0.52 | 5/6 |
| e2el | -9.05 | -19.20 | +4.84 | 4/6 |
| p99 TPOT | -6.81 | -18.96 | +5.31 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-gsm8k/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-gsm8k/qwen-laser-comm-only-32-30-dpep2-deepep-ht-results`

</details>
