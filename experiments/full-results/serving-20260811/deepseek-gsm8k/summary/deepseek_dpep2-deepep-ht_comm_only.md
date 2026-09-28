# deepseek / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:33:05+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22, 26, 30
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.57 | -13.75 | -13.75 | -8.75 | -11.81 | -13.73 | -13.03 | clean-sweep |
| 4 | +2.61 | -12.42 | -12.42 | -4.11 | -6.25 | -12.37 | -10.99 | clean-sweep |
| 8 | +2.18 | -10.60 | -10.60 | -9.61 | -6.49 | -10.56 | -9.86 | clean-sweep |
| 12 | +1.84 | -6.90 | -6.90 | -6.06 | -4.69 | -6.87 | -7.19 | clean-sweep |
| 16 | +2.32 | -10.39 | -10.39 | -13.26 | -8.38 | -10.38 | -11.76 | clean-sweep |
| 20 | +4.36 | -14.66 | -14.66 | -13.37 | -13.74 | -14.64 | -14.94 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 437.1 | 448.3 | 47.89 | 41.31 | 55.5 | 50.6 | 86.9 | 76.7 | 0.00 | 0.00 |
| 4 | 3 | 800.6 | 821.5 | 48.91 | 42.84 | 58.3 | 55.9 | 87.5 | 82.0 | 0.40 | 0.44 |
| 8 | 3 | 1664.5 | 1700.9 | 51.54 | 46.08 | 74.2 | 67.0 | 100.4 | 93.9 | 0.25 | 0.53 |
| 12 | 3 | 2503.7 | 2549.8 | 59.06 | 54.98 | 94.9 | 89.2 | 120.1 | 114.5 | 0.50 | 0.32 |
| 16 | 3 | 3186.8 | 3260.7 | 80.22 | 71.88 | 139.0 | 120.6 | 157.0 | 143.8 | 0.32 | 0.38 |
| 20 | 3 | 3671.5 | 3831.4 | 110.84 | 94.59 | 199.1 | 172.5 | 216.7 | 186.9 | 0.57 | 0.88 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.44 | +4.36 | +1.84 | 6/6 |
| TPOT | -11.51 | -14.66 | -6.90 | 6/6 |
| ITL | -11.51 | -14.66 | -6.90 | 6/6 |
| p99 ITL | -9.18 | -13.37 | -4.11 | 6/6 |
| med TTFT | -7.44 | -13.74 | -4.69 | 6/6 |
| e2el | -11.47 | -14.64 | -6.87 | 6/6 |
| p99 TPOT | -11.37 | -14.94 | -7.19 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-laser-comm-only-32-10-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.81 | -14.53 | -14.53 | -10.73 | -10.75 | -14.50 | -13.87 | clean-sweep |
| 4 | +2.57 | -12.63 | -12.63 | -7.93 | -7.36 | -12.59 | -11.37 | clean-sweep |
| 8 | +2.11 | -11.80 | -11.80 | -12.32 | -9.35 | -11.78 | -11.65 | clean-sweep |
| 12 | +2.33 | -12.23 | -12.23 | -14.02 | -11.48 | -12.22 | -14.02 | clean-sweep |
| 16 | +3.58 | -19.31 | -19.31 | -22.44 | -15.93 | -19.29 | -21.98 | clean-sweep |
| 20 | +7.21 | -24.78 | -24.78 | -23.78 | -22.88 | -24.76 | -26.97 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 437.1 | 449.3 | 47.89 | 40.93 | 55.5 | 49.5 | 86.9 | 77.6 | 0.00 | 0.33 |
| 4 | 3 | 800.6 | 821.2 | 48.91 | 42.74 | 58.3 | 53.6 | 87.5 | 81.0 | 0.40 | 0.37 |
| 8 | 3 | 1664.5 | 1699.6 | 51.54 | 45.46 | 74.2 | 65.0 | 100.4 | 91.0 | 0.25 | 0.58 |
| 12 | 3 | 2503.7 | 2562.0 | 59.06 | 51.83 | 94.9 | 81.6 | 120.1 | 106.3 | 0.50 | 0.34 |
| 16 | 3 | 3186.8 | 3300.8 | 80.22 | 64.73 | 139.0 | 107.8 | 157.0 | 132.0 | 0.32 | 0.86 |
| 20 | 3 | 3671.5 | 3936.0 | 110.84 | 83.38 | 199.1 | 151.8 | 216.7 | 167.1 | 0.57 | 0.53 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.69 | +7.21 | +2.11 | 6/6 |
| TPOT | -13.58 | -24.78 | -11.80 | 6/6 |
| ITL | -13.58 | -24.78 | -11.80 | 6/6 |
| p99 ITL | -13.17 | -23.78 | -7.93 | 6/6 |
| med TTFT | -11.12 | -22.88 | -7.36 | 6/6 |
| e2el | -13.54 | -24.76 | -11.78 | 6/6 |
| p99 TPOT | -13.94 | -26.97 | -11.37 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-laser-comm-only-32-16-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.81 | -15.26 | -15.26 | -11.26 | -10.93 | -15.22 | -14.58 | clean-sweep |
| 4 | +2.77 | -13.90 | -13.90 | -8.52 | -8.06 | -13.86 | -12.79 | clean-sweep |
| 8 | +2.23 | -12.36 | -12.36 | -12.71 | -10.36 | -12.34 | -12.11 | clean-sweep |
| 12 | +2.51 | -13.32 | -13.32 | -13.82 | -10.36 | -13.30 | -15.05 | clean-sweep |
| 16 | +3.97 | -21.52 | -21.52 | -24.61 | -18.90 | -21.50 | -24.38 | clean-sweep |
| 20 | +7.23 | -25.56 | -25.56 | -26.03 | -21.69 | -25.52 | -27.32 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.1 | 449.3 | 47.89 | 40.59 | 55.5 | 49.2 | 86.9 | 77.4 | 0.00 | 0.03 |
| 4 | 4 | 800.6 | 822.8 | 48.91 | 42.12 | 58.3 | 53.3 | 87.5 | 80.4 | 0.40 | 0.12 |
| 8 | 4 | 1664.5 | 1701.7 | 51.54 | 45.17 | 74.2 | 64.7 | 100.4 | 90.0 | 0.25 | 0.66 |
| 12 | 4 | 2503.7 | 2566.6 | 59.06 | 51.19 | 94.9 | 81.8 | 120.1 | 107.6 | 0.50 | 0.74 |
| 16 | 4 | 3186.8 | 3313.3 | 80.22 | 62.96 | 139.0 | 104.8 | 157.0 | 127.3 | 0.32 | 0.79 |
| 20 | 4 | 3671.5 | 3936.8 | 110.84 | 82.51 | 199.1 | 147.3 | 216.7 | 169.7 | 0.57 | 0.51 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.79 | +7.23 | +2.23 | 6/6 |
| TPOT | -14.58 | -25.56 | -12.36 | 6/6 |
| ITL | -14.58 | -25.56 | -12.36 | 6/6 |
| p99 ITL | -13.27 | -26.03 | -8.52 | 6/6 |
| med TTFT | -10.65 | -21.69 | -8.06 | 6/6 |
| e2el | -14.54 | -25.52 | -12.34 | 6/6 |
| p99 TPOT | -14.81 | -27.32 | -12.11 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-laser-comm-only-32-22-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=26) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.57 | -13.89 | -13.89 | -10.86 | -13.59 | -13.88 | -13.26 | clean-sweep |
| 4 | +2.64 | -13.18 | -13.18 | -8.25 | -7.56 | -13.14 | -12.35 | clean-sweep |
| 8 | +2.16 | -12.36 | -12.36 | -13.45 | -9.42 | -12.34 | -12.27 | clean-sweep |
| 12 | +2.42 | -13.07 | -13.07 | -13.26 | -11.43 | -13.05 | -15.46 | clean-sweep |
| 16 | +3.89 | -22.46 | -22.46 | -25.17 | -19.23 | -22.43 | -25.26 | clean-sweep |
| 20 | +7.49 | -26.95 | -26.95 | -27.05 | -24.01 | -26.92 | -29.48 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.1 | 448.3 | 47.89 | 41.24 | 55.5 | 49.5 | 86.9 | 75.1 | 0.00 | 0.00 |
| 4 | 4 | 800.6 | 821.7 | 48.91 | 42.47 | 58.3 | 53.4 | 87.5 | 80.9 | 0.40 | 0.29 |
| 8 | 4 | 1664.5 | 1700.5 | 51.54 | 45.17 | 74.2 | 64.2 | 100.4 | 90.9 | 0.25 | 0.95 |
| 12 | 4 | 2503.7 | 2564.2 | 59.06 | 51.34 | 94.9 | 82.4 | 120.1 | 106.4 | 0.50 | 0.50 |
| 16 | 4 | 3186.8 | 3310.9 | 80.22 | 62.20 | 139.0 | 104.0 | 157.0 | 126.8 | 0.32 | 0.49 |
| 20 | 4 | 3671.5 | 3946.4 | 110.84 | 80.97 | 199.1 | 145.3 | 216.7 | 164.6 | 0.57 | 0.44 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.61 | +7.49 | +2.16 | 6/6 |
| TPOT | -13.53 | -26.95 | -12.36 | 6/6 |
| ITL | -13.53 | -26.95 | -12.36 | 6/6 |
| p99 ITL | -13.36 | -27.05 | -8.25 | 6/6 |
| med TTFT | -12.51 | -24.01 | -7.56 | 6/6 |
| e2el | -13.51 | -26.92 | -12.34 | 6/6 |
| p99 TPOT | -14.36 | -29.48 | -12.27 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-laser-comm-only-32-26-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=30) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.66 | -14.03 | -14.03 | -10.26 | -13.18 | -14.02 | -13.33 | clean-sweep |
| 4 | +2.71 | -13.50 | -13.50 | -8.31 | -6.10 | -13.45 | -12.81 | clean-sweep |
| 8 | +2.18 | -12.00 | -12.00 | -11.34 | -9.62 | -11.98 | -11.91 | clean-sweep |
| 12 | +2.36 | -12.92 | -12.92 | -13.51 | -11.87 | -12.90 | -15.29 | clean-sweep |
| 16 | +3.60 | -19.54 | -19.54 | -21.71 | -15.25 | -19.51 | -22.88 | clean-sweep |
| 20 | +7.34 | -25.24 | -25.24 | -24.16 | -22.58 | -25.21 | -27.03 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.1 | 448.7 | 47.89 | 41.17 | 55.5 | 49.8 | 86.9 | 75.5 | 0.00 | 0.00 |
| 4 | 4 | 800.6 | 822.3 | 48.91 | 42.31 | 58.3 | 53.4 | 87.5 | 82.1 | 0.40 | 0.09 |
| 8 | 4 | 1664.5 | 1700.9 | 51.54 | 45.36 | 74.2 | 65.8 | 100.4 | 90.8 | 0.25 | 0.52 |
| 12 | 4 | 2503.7 | 2562.8 | 59.06 | 51.43 | 94.9 | 82.1 | 120.1 | 105.8 | 0.50 | 0.54 |
| 16 | 4 | 3186.8 | 3301.7 | 80.22 | 64.54 | 139.0 | 108.8 | 157.0 | 133.0 | 0.32 | 0.55 |
| 20 | 4 | 3671.5 | 3940.9 | 110.84 | 82.86 | 199.1 | 151.0 | 216.7 | 167.7 | 0.57 | 0.50 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.69 | +7.34 | +2.18 | 6/6 |
| TPOT | -13.77 | -25.24 | -12.00 | 6/6 |
| ITL | -13.77 | -25.24 | -12.00 | 6/6 |
| p99 ITL | -12.43 | -24.16 | -8.31 | 6/6 |
| med TTFT | -12.52 | -22.58 | -6.10 | 6/6 |
| e2el | -13.74 | -25.21 | -11.98 | 6/6 |
| p99 TPOT | -14.31 | -27.03 | -11.91 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-gsm8k/deepseek-laser-comm-only-32-30-dpep2-deepep-ht-results`

</details>
