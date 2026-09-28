# deepseek / gsm8k / dpep8-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:34:37+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep8-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=12 | m values: 7, 8, 9
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/dp8-gsm8k/gsm8k/comm-only`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=7) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | -2.26 | -0.18 | +0.07 | -0.23 | +8.98 | +1.41 | +1.72 | - |
| 196 | +0.09 | +5.41 | +5.42 | +10.04 | -13.16 | +4.92 | +5.48 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15353.9 | 15006.5 | 199.09 | 198.73 | 844.9 | 842.9 | 2465.3 | 2686.6 | n/a | n/a |
| 196 | 1 | 13981.7 | 13994.2 | 303.12 | 319.50 | 1307.6 | 1439.0 | 18457.7 | 16028.1 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -1.09 | +0.09 | -2.26 | 1/2 |
| TPOT | +2.61 | -0.18 | +5.41 | 1/2 |
| ITL | +2.74 | +0.07 | +5.42 | 0/2 |
| p99 ITL | +4.91 | -0.23 | +10.04 | 1/2 |
| med TTFT | -2.09 | -13.16 | +8.98 | 1/2 |
| e2el | +3.17 | +1.41 | +4.92 | 0/2 |
| p99 TPOT | +3.60 | +1.72 | +5.48 | 0/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-laser-comm-only-12-7-dpep8-deepep-ll-results`

</details>

## LASER-Comm (d=8) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | -1.13 | +0.46 | +0.54 | +1.15 | +21.21 | +1.47 | +0.65 | - |
| 196 | -0.63 | +4.03 | +3.99 | +5.72 | -6.01 | +3.58 | +3.39 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15353.9 | 15180.6 | 199.09 | 200.01 | 844.9 | 854.6 | 2465.3 | 2988.3 | n/a | n/a |
| 196 | 1 | 13981.7 | 13893.1 | 303.12 | 315.35 | 1307.6 | 1382.4 | 18457.7 | 17349.1 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.88 | -0.63 | -1.13 | 0/2 |
| TPOT | +2.25 | +0.46 | +4.03 | 0/2 |
| ITL | +2.26 | +0.54 | +3.99 | 0/2 |
| p99 ITL | +3.44 | +1.15 | +5.72 | 0/2 |
| med TTFT | +7.60 | -6.01 | +21.21 | 1/2 |
| e2el | +2.52 | +1.47 | +3.58 | 0/2 |
| p99 TPOT | +2.02 | +0.65 | +3.39 | 0/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-laser-comm-only-12-8-dpep8-deepep-ll-results`

</details>

## LASER-Comm (d=9) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | -2.36 | +3.35 | +3.39 | +6.27 | -5.27 | +5.19 | +3.80 | - |
| 196 | -2.48 | +6.78 | +7.01 | +7.83 | +3.05 | +6.93 | +5.60 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15353.9 | 14992.2 | 199.09 | 205.77 | 844.9 | 897.9 | 2465.3 | 2335.4 | n/a | n/a |
| 196 | 1 | 13981.7 | 13634.9 | 303.12 | 323.67 | 1307.6 | 1410.0 | 18457.7 | 19020.7 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -2.42 | -2.36 | -2.48 | 0/2 |
| TPOT | +5.07 | +3.35 | +6.78 | 0/2 |
| ITL | +5.20 | +3.39 | +7.01 | 0/2 |
| p99 ITL | +7.05 | +6.27 | +7.83 | 0/2 |
| med TTFT | -1.11 | -5.27 | +3.05 | 1/2 |
| e2el | +6.06 | +5.19 | +6.93 | 0/2 |
| p99 TPOT | +4.70 | +3.80 | +5.60 | 0/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/comm-only/deepseek-laser-comm-only-12-9-dpep8-deepep-ll-results`

</details>
