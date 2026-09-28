# mixtral / humaneval / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:37:00+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.27 | -1.76 | -1.76 | -7.46 | -1.03 | -1.79 | -6.09 | clean-sweep |
| 5 | +0.21 | -2.40 | -2.40 | -4.08 | -3.59 | -2.41 | -4.14 | clean-sweep |
| 8 | +0.75 | -8.46 | -8.46 | -11.07 | -10.58 | -8.47 | -9.75 | clean-sweep |
| 12 | +1.71 | -7.84 | -7.84 | -6.16 | -4.65 | -7.83 | -9.33 | clean-sweep |
| 17 | +3.04 | -6.89 | -6.89 | -9.49 | -2.64 | -6.87 | -4.68 | clean-sweep |
| 20 | +4.46 | -8.20 | -8.20 | -7.66 | -5.37 | -8.18 | -6.07 | clean-sweep |
| 30 | +6.34 | -9.14 | -9.14 | -7.96 | -8.73 | -9.15 | -7.21 | clean-sweep |
| 50 | +8.05 | -8.87 | -8.87 | -10.39 | -24.10 | -9.23 | -7.72 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 463.6 | 39.15 | 38.46 | 144.3 | 133.5 | 138.5 | 137.1 | 0.00 | 0.00 |
| 5 | 1 | 1086.0 | 1088.4 | 54.67 | 53.35 | 184.4 | 176.9 | 165.7 | 159.8 | 0.00 | 0.64 |
| 8 | 1 | 1690.0 | 1702.6 | 77.07 | 70.54 | 207.9 | 184.9 | 213.7 | 191.1 | 0.52 | 0.68 |
| 12 | 1 | 2402.3 | 2443.4 | 113.65 | 104.73 | 292.0 | 274.0 | 270.5 | 257.9 | 0.00 | 0.54 |
| 17 | 1 | 3079.1 | 3172.7 | 154.57 | 143.92 | 365.1 | 330.4 | 355.0 | 345.6 | 0.12 | 0.16 |
| 20 | 1 | 3383.0 | 3533.9 | 181.57 | 166.69 | 422.0 | 389.7 | 424.0 | 401.2 | 0.08 | 0.19 |
| 30 | 1 | 4108.5 | 4368.7 | 262.38 | 238.39 | 735.7 | 677.2 | 711.4 | 649.3 | 0.00 | 0.11 |
| 50 | 1 | 4670.2 | 5046.3 | 456.67 | 416.15 | 3252.9 | 2915.0 | 4154.9 | 3153.5 | 0.11 | 0.15 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.38 | +8.05 | -0.27 | 7/8 |
| TPOT | -8.02 | -9.14 | -1.76 | 8/8 |
| ITL | -8.02 | -9.14 | -1.76 | 8/8 |
| p99 ITL | -7.81 | -11.07 | -4.08 | 8/8 |
| med TTFT | -5.01 | -24.10 | -1.03 | 8/8 |
| e2el | -8.00 | -9.23 | -1.79 | 8/8 |
| p99 TPOT | -6.65 | -9.75 | -4.14 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-pb-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.30 | -1.19 | -1.19 | -7.90 | -1.85 | -1.24 | -4.75 | clean-sweep |
| 5 | +0.14 | -3.66 | -3.66 | -5.95 | -5.33 | -3.70 | -6.23 | clean-sweep |
| 8 | +0.80 | -8.70 | -8.70 | -11.02 | -10.10 | -8.71 | -10.63 | clean-sweep |
| 12 | +1.55 | -7.91 | -7.91 | -2.86 | -9.06 | -7.89 | -9.14 | clean-sweep |
| 17 | +3.31 | -7.26 | -7.26 | -0.33 | -7.37 | -7.25 | -5.01 | clean-sweep |
| 20 | +4.58 | -9.42 | -9.42 | -8.84 | -8.39 | -9.42 | -8.26 | clean-sweep |
| 30 | +6.38 | -9.32 | -9.32 | -5.34 | -9.16 | -9.32 | -8.00 | clean-sweep |
| 50 | +8.15 | -9.25 | -9.25 | -7.89 | -21.67 | -9.55 | -7.87 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 463.5 | 39.15 | 38.68 | 144.3 | 132.9 | 138.5 | 135.9 | 0.00 | 0.00 |
| 5 | 1 | 1086.0 | 1087.6 | 54.67 | 52.67 | 184.4 | 173.5 | 165.7 | 156.9 | 0.00 | 0.00 |
| 8 | 1 | 1690.0 | 1703.5 | 77.07 | 70.36 | 207.9 | 185.0 | 213.7 | 192.1 | 0.52 | 0.62 |
| 12 | 1 | 2402.3 | 2439.5 | 113.65 | 104.66 | 292.0 | 283.6 | 270.5 | 245.9 | 0.00 | 0.55 |
| 17 | 1 | 3079.1 | 3181.0 | 154.57 | 143.35 | 365.1 | 363.9 | 355.0 | 328.8 | 0.12 | 0.51 |
| 20 | 1 | 3383.0 | 3537.9 | 181.57 | 164.47 | 422.0 | 384.7 | 424.0 | 388.4 | 0.08 | 0.00 |
| 30 | 1 | 4108.5 | 4370.5 | 262.38 | 237.92 | 735.7 | 696.4 | 711.4 | 646.2 | 0.00 | 0.03 |
| 50 | 1 | 4670.2 | 5050.8 | 456.67 | 414.43 | 3252.9 | 2996.2 | 4154.9 | 3254.7 | 0.11 | 0.48 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.43 | +8.15 | -0.30 | 7/8 |
| TPOT | -8.31 | -9.42 | -1.19 | 8/8 |
| ITL | -8.31 | -9.42 | -1.19 | 8/8 |
| p99 ITL | -6.92 | -11.02 | -0.33 | 8/8 |
| med TTFT | -8.73 | -21.67 | -1.85 | 8/8 |
| e2el | -8.30 | -9.55 | -1.24 | 8/8 |
| p99 TPOT | -7.93 | -10.63 | -4.75 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-pb-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 7/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.35 | -1.52 | -1.52 | -7.86 | -3.26 | -1.58 | -4.38 | clean-sweep |
| 5 | +0.13 | -3.72 | -3.72 | -4.75 | -5.00 | -3.74 | -5.69 | clean-sweep |
| 8 | +0.73 | -8.15 | -8.15 | -10.69 | -9.11 | -8.13 | -8.81 | clean-sweep |
| 12 | +1.76 | -7.33 | -7.33 | +0.74 | -6.62 | -7.32 | -8.20 | - |
| 17 | +3.16 | -7.53 | -7.53 | -7.76 | -6.53 | -7.51 | -5.15 | clean-sweep |
| 20 | +4.40 | -8.44 | -8.44 | -9.38 | -6.17 | -8.43 | -6.24 | clean-sweep |
| 30 | +6.71 | -9.99 | -9.99 | -8.93 | -10.75 | -10.00 | -7.94 | clean-sweep |
| 50 | +8.01 | -9.09 | -9.09 | -6.30 | -18.88 | -9.30 | -7.69 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 463.3 | 39.15 | 38.55 | 144.3 | 132.9 | 138.5 | 134.0 | 0.00 | 0.00 |
| 5 | 1 | 1086.0 | 1087.5 | 54.67 | 52.64 | 184.4 | 175.7 | 165.7 | 157.4 | 0.00 | 0.00 |
| 8 | 1 | 1690.0 | 1702.3 | 77.07 | 70.78 | 207.9 | 185.7 | 213.7 | 194.2 | 0.52 | 0.83 |
| 12 | 1 | 2402.3 | 2444.6 | 113.65 | 105.32 | 292.0 | 294.1 | 270.5 | 252.6 | 0.00 | 0.17 |
| 17 | 1 | 3079.1 | 3176.3 | 154.57 | 142.94 | 365.1 | 336.8 | 355.0 | 331.8 | 0.12 | 0.76 |
| 20 | 1 | 3383.0 | 3531.8 | 181.57 | 166.24 | 422.0 | 382.4 | 424.0 | 397.9 | 0.08 | 0.34 |
| 30 | 1 | 4108.5 | 4384.3 | 262.38 | 236.18 | 735.7 | 670.0 | 711.4 | 634.9 | 0.00 | 0.09 |
| 50 | 1 | 4670.2 | 5044.5 | 456.67 | 415.16 | 3252.9 | 3048.0 | 4154.9 | 3370.4 | 0.11 | 0.20 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.46 | +8.01 | -0.35 | 7/8 |
| TPOT | -7.84 | -9.99 | -1.52 | 8/8 |
| ITL | -7.84 | -9.99 | -1.52 | 8/8 |
| p99 ITL | -7.81 | -10.69 | +0.74 | 7/8 |
| med TTFT | -6.57 | -18.88 | -3.26 | 8/8 |
| e2el | -7.82 | -10.00 | -1.58 | 8/8 |
| p99 TPOT | -6.96 | -8.81 | -4.38 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-pb-only-6-5-dpep4-deepep-ll-results`

</details>
