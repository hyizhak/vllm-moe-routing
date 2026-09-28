# deepseek / humaneval / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:32:53+00:00
- model: `deepseek` | dataset filter: `humaneval` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22, 26, 30
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/deepseek-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.56 | -13.93 | -13.93 | -8.13 | -6.10 | -13.87 | -13.27 | clean-sweep |
| 4 | +2.60 | -12.40 | -12.40 | -7.80 | -8.89 | -12.36 | -10.69 | clean-sweep |
| 8 | +2.31 | -11.43 | -11.43 | -10.58 | -7.69 | -11.41 | -10.87 | clean-sweep |
| 12 | +1.99 | -10.51 | -10.51 | -11.32 | -8.73 | -10.49 | -11.56 | clean-sweep |
| 16 | +2.98 | -11.26 | -11.26 | -3.12 | -9.11 | -11.23 | -10.91 | clean-sweep |
| 20 | +3.63 | -10.01 | -10.01 | -8.80 | -6.09 | -9.98 | -8.56 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 437.6 | 448.8 | 48.98 | 42.15 | 80.6 | 74.0 | 97.8 | 91.9 | 0.08 | 0.17 |
| 4 | 3 | 802.2 | 823.0 | 51.30 | 44.94 | 95.7 | 88.2 | 108.8 | 99.2 | 0.08 | 0.09 |
| 8 | 3 | 1661.1 | 1699.4 | 58.25 | 51.59 | 120.9 | 108.1 | 127.9 | 118.1 | 0.63 | 0.61 |
| 12 | 3 | 2462.2 | 2511.2 | 79.63 | 71.26 | 171.7 | 152.2 | 171.2 | 156.3 | 0.58 | 0.53 |
| 16 | 3 | 3023.4 | 3113.6 | 115.44 | 102.45 | 227.7 | 220.6 | 240.9 | 218.9 | 0.43 | 0.45 |
| 20 | 3 | 3472.0 | 3598.1 | 145.77 | 131.17 | 278.5 | 254.0 | 284.6 | 267.2 | 0.40 | 0.46 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.58 | +3.63 | +1.99 | 6/6 |
| TPOT | -11.35 | -13.93 | -10.01 | 6/6 |
| ITL | -11.35 | -13.93 | -10.01 | 6/6 |
| p99 ITL | -8.46 | -11.32 | -3.12 | 6/6 |
| med TTFT | -8.21 | -9.11 | -6.09 | 6/6 |
| e2el | -11.32 | -13.87 | -9.98 | 6/6 |
| p99 TPOT | -10.89 | -13.27 | -8.56 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-humaneval/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-humaneval/deepseek-laser-comm-only-32-10-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.63 | -14.71 | -14.71 | -13.40 | -10.29 | -14.67 | -14.82 | clean-sweep |
| 4 | +2.45 | -12.94 | -12.94 | -12.04 | -13.69 | -12.93 | -11.14 | clean-sweep |
| 8 | +2.34 | -14.37 | -14.37 | -17.62 | -12.82 | -14.36 | -15.19 | clean-sweep |
| 12 | +2.98 | -17.96 | -17.96 | -19.18 | -16.35 | -17.94 | -21.66 | clean-sweep |
| 16 | +5.28 | -20.34 | -20.34 | -17.24 | -18.88 | -20.32 | -21.07 | clean-sweep |
| 20 | +6.35 | -16.08 | -16.08 | -8.65 | -10.02 | -16.04 | -13.16 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 437.6 | 449.1 | 48.98 | 41.77 | 80.6 | 69.8 | 97.8 | 87.8 | 0.08 | 0.23 |
| 4 | 3 | 802.2 | 821.9 | 51.30 | 44.67 | 95.7 | 84.2 | 108.8 | 93.9 | 0.08 | 0.08 |
| 8 | 3 | 1661.1 | 1700.0 | 58.25 | 49.88 | 120.9 | 99.6 | 127.9 | 111.5 | 0.63 | 0.40 |
| 12 | 3 | 2462.2 | 2535.6 | 79.63 | 65.33 | 171.7 | 138.7 | 171.2 | 143.2 | 0.58 | 0.97 |
| 16 | 3 | 3023.4 | 3183.1 | 115.44 | 91.96 | 227.7 | 188.4 | 240.9 | 195.4 | 0.43 | 1.09 |
| 20 | 3 | 3472.0 | 3692.5 | 145.77 | 122.33 | 278.5 | 254.4 | 284.6 | 256.0 | 0.40 | 0.56 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.80 | +6.35 | +2.34 | 6/6 |
| TPOT | -15.39 | -20.34 | -12.94 | 6/6 |
| ITL | -15.39 | -20.34 | -12.94 | 6/6 |
| p99 ITL | -15.32 | -19.18 | -8.65 | 6/6 |
| med TTFT | -13.25 | -18.88 | -10.02 | 6/6 |
| e2el | -15.35 | -20.32 | -12.93 | 6/6 |
| p99 TPOT | -15.01 | -21.66 | -11.14 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-humaneval/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-humaneval/deepseek-laser-comm-only-32-16-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.66 | -15.00 | -15.00 | -13.36 | -9.56 | -14.96 | -15.08 | clean-sweep |
| 4 | +2.34 | -13.58 | -13.58 | -12.80 | -15.02 | -13.59 | -12.74 | clean-sweep |
| 8 | +2.50 | -14.85 | -14.85 | -17.46 | -15.04 | -14.85 | -15.30 | clean-sweep |
| 12 | +3.15 | -19.33 | -19.33 | -19.03 | -17.33 | -19.31 | -23.54 | clean-sweep |
| 16 | +5.36 | -20.84 | -20.84 | -16.85 | -19.54 | -20.82 | -21.06 | clean-sweep |
| 20 | +7.31 | -20.19 | -20.19 | -16.70 | -12.93 | -20.14 | -17.75 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.6 | 449.3 | 48.98 | 41.63 | 80.6 | 69.8 | 97.8 | 88.5 | 0.08 | 0.00 |
| 4 | 4 | 802.2 | 821.0 | 51.30 | 44.34 | 95.7 | 83.4 | 108.8 | 92.5 | 0.08 | 0.37 |
| 8 | 4 | 1661.1 | 1702.7 | 58.25 | 49.60 | 120.9 | 99.8 | 127.9 | 108.7 | 0.63 | 0.58 |
| 12 | 4 | 2462.2 | 2539.7 | 79.63 | 64.24 | 171.7 | 139.0 | 171.2 | 141.5 | 0.58 | 0.66 |
| 16 | 4 | 3023.4 | 3185.3 | 115.44 | 91.39 | 227.7 | 189.3 | 240.9 | 193.8 | 0.43 | 0.44 |
| 20 | 4 | 3472.0 | 3725.9 | 145.77 | 116.34 | 278.5 | 232.0 | 284.6 | 247.8 | 0.40 | 0.62 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.91 | +7.31 | +2.34 | 6/6 |
| TPOT | -17.17 | -20.84 | -13.58 | 6/6 |
| ITL | -17.17 | -20.84 | -13.58 | 6/6 |
| p99 ITL | -16.78 | -19.03 | -12.80 | 6/6 |
| med TTFT | -15.03 | -19.54 | -9.56 | 6/6 |
| e2el | -17.13 | -20.82 | -13.59 | 6/6 |
| p99 TPOT | -16.53 | -23.54 | -12.74 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-humaneval/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-humaneval/deepseek-laser-comm-only-32-22-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=26) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.62 | -15.01 | -15.01 | -14.03 | -7.37 | -14.95 | -15.10 | clean-sweep |
| 4 | +2.43 | -13.99 | -13.99 | -14.15 | -12.52 | -13.97 | -13.41 | clean-sweep |
| 8 | +2.38 | -15.16 | -15.16 | -19.20 | -13.64 | -15.15 | -15.66 | clean-sweep |
| 12 | +3.11 | -19.95 | -19.95 | -19.22 | -16.34 | -19.91 | -23.92 | clean-sweep |
| 16 | +5.56 | -22.16 | -22.16 | -18.81 | -19.22 | -22.13 | -23.03 | clean-sweep |
| 20 | +6.59 | -17.16 | -17.16 | -12.25 | -11.85 | -17.12 | -14.08 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.6 | 449.1 | 48.98 | 41.63 | 80.6 | 69.3 | 97.8 | 90.6 | 0.08 | 0.00 |
| 4 | 4 | 802.2 | 821.7 | 51.30 | 44.12 | 95.7 | 82.2 | 108.8 | 95.2 | 0.08 | 0.28 |
| 8 | 4 | 1661.1 | 1700.7 | 58.25 | 49.42 | 120.9 | 97.7 | 127.9 | 110.4 | 0.63 | 0.53 |
| 12 | 4 | 2462.2 | 2538.9 | 79.63 | 63.75 | 171.7 | 138.7 | 171.2 | 143.2 | 0.58 | 0.76 |
| 16 | 4 | 3023.4 | 3191.5 | 115.44 | 89.85 | 227.7 | 184.9 | 240.9 | 194.6 | 0.43 | 0.48 |
| 20 | 4 | 3472.0 | 3701.0 | 145.77 | 120.75 | 278.5 | 244.4 | 284.6 | 250.8 | 0.40 | 0.36 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.87 | +6.59 | +2.38 | 6/6 |
| TPOT | -16.16 | -22.16 | -13.99 | 6/6 |
| ITL | -16.16 | -22.16 | -13.99 | 6/6 |
| p99 ITL | -16.48 | -19.22 | -12.25 | 6/6 |
| med TTFT | -13.08 | -19.22 | -7.37 | 6/6 |
| e2el | -16.14 | -22.13 | -13.97 | 6/6 |
| p99 TPOT | -15.38 | -23.92 | -13.41 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-humaneval/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-humaneval/deepseek-laser-comm-only-32-26-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=30) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +2.70 | -15.15 | -15.15 | -13.50 | -9.40 | -15.11 | -15.06 | clean-sweep |
| 4 | +2.58 | -14.20 | -14.20 | -13.33 | -12.75 | -14.19 | -13.14 | clean-sweep |
| 8 | +2.59 | -15.08 | -15.08 | -16.65 | -13.18 | -15.07 | -15.12 | clean-sweep |
| 12 | +3.30 | -19.52 | -19.52 | -18.33 | -18.26 | -19.50 | -23.35 | clean-sweep |
| 16 | +5.65 | -21.73 | -21.73 | -18.21 | -21.46 | -21.72 | -22.47 | clean-sweep |
| 20 | +6.50 | -16.60 | -16.60 | -10.89 | -10.75 | -16.56 | -13.19 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 437.6 | 449.4 | 48.98 | 41.56 | 80.6 | 69.7 | 97.8 | 88.6 | 0.08 | 0.02 |
| 4 | 4 | 802.2 | 822.9 | 51.30 | 44.02 | 95.7 | 82.9 | 108.8 | 95.0 | 0.08 | 0.18 |
| 8 | 4 | 1661.1 | 1704.1 | 58.25 | 49.46 | 120.9 | 100.7 | 127.9 | 111.0 | 0.63 | 0.46 |
| 12 | 4 | 2462.2 | 2543.4 | 79.63 | 64.09 | 171.7 | 140.2 | 171.2 | 140.0 | 0.58 | 0.73 |
| 16 | 4 | 3023.4 | 3194.1 | 115.44 | 90.35 | 227.7 | 186.2 | 240.9 | 189.2 | 0.43 | 0.32 |
| 20 | 4 | 3472.0 | 3697.8 | 145.77 | 121.58 | 278.5 | 248.1 | 284.6 | 254.0 | 0.40 | 0.46 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.00 | +6.50 | +2.58 | 6/6 |
| TPOT | -15.87 | -21.73 | -14.20 | 6/6 |
| ITL | -15.87 | -21.73 | -14.20 | 6/6 |
| p99 ITL | -15.07 | -18.33 | -10.89 | 6/6 |
| med TTFT | -12.97 | -21.46 | -9.40 | 6/6 |
| e2el | -15.84 | -21.72 | -14.19 | 6/6 |
| p99 TPOT | -15.09 | -23.35 | -13.14 | 6/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/deepseek-humaneval/deepseek-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/deepseek-humaneval/deepseek-laser-comm-only-32-30-dpep2-deepep-ht-results`

</details>
