# deepseek / gsm8k / dpep8-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:34:42+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep8-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=12 | m values: 7, 8, 9
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/dp8-gsm8k/gsm8k/post-balance-only`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=7) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | +13.82 | -53.46 | -52.07 | -55.44 | +364.28 | -35.22 | -58.03 | - |
| 196 | +4.98 | -28.11 | -27.31 | -16.77 | +75.14 | -13.53 | -18.32 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15077.0 | 17160.9 | 199.14 | 92.68 | 841.0 | 374.8 | 2740.6 | 12724.3 | n/a | n/a |
| 196 | 1 | 14002.2 | 14699.8 | 317.09 | 227.97 | 1391.1 | 1157.8 | 16020.9 | 28059.0 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +9.40 | +13.82 | +4.98 | 2/2 |
| TPOT | -40.78 | -53.46 | -28.11 | 2/2 |
| ITL | -39.69 | -52.07 | -27.31 | 2/2 |
| p99 ITL | -36.11 | -55.44 | -16.77 | 2/2 |
| med TTFT | +219.71 | +75.14 | +364.28 | 0/2 |
| e2el | -24.38 | -35.22 | -13.53 | 2/2 |
| p99 TPOT | -38.17 | -58.03 | -18.32 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-laser-pb-only-12-7-dpep8-deepep-ll-results`

</details>

## LASER-Load (d=8) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | +10.74 | -52.95 | -51.36 | -52.16 | +370.41 | -33.21 | -56.58 | - |
| 196 | +6.44 | -37.13 | -35.89 | -22.88 | +68.07 | -19.02 | -24.70 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15077.0 | 16696.8 | 199.14 | 93.70 | 841.0 | 402.3 | 2740.6 | 12892.4 | n/a | n/a |
| 196 | 1 | 14002.2 | 14904.1 | 317.09 | 199.35 | 1391.1 | 1072.8 | 16020.9 | 26926.4 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +8.59 | +10.74 | +6.44 | 2/2 |
| TPOT | -45.04 | -52.95 | -37.13 | 2/2 |
| ITL | -43.62 | -51.36 | -35.89 | 2/2 |
| p99 ITL | -37.52 | -52.16 | -22.88 | 2/2 |
| med TTFT | +219.24 | +68.07 | +370.41 | 0/2 |
| e2el | -26.12 | -33.21 | -19.02 | 2/2 |
| p99 TPOT | -40.64 | -56.58 | -24.70 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-laser-pb-only-12-8-dpep8-deepep-ll-results`

</details>

## LASER-Load (d=9) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 128 | +6.61 | -24.30 | -24.28 | -16.83 | +88.92 | -16.95 | -22.13 | - |
| 196 | +5.79 | -21.31 | -20.82 | -9.44 | +53.56 | -11.54 | -13.12 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 15077.0 | 16073.8 | 199.14 | 150.75 | 841.0 | 699.5 | 2740.6 | 5177.6 | n/a | n/a |
| 196 | 1 | 14002.2 | 14812.3 | 317.09 | 249.51 | 1391.1 | 1259.8 | 16020.9 | 24600.9 | n/a | n/a |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +6.20 | +6.61 | +5.79 | 2/2 |
| TPOT | -22.81 | -24.30 | -21.31 | 2/2 |
| ITL | -22.55 | -24.28 | -20.82 | 2/2 |
| p99 ITL | -13.14 | -16.83 | -9.44 | 2/2 |
| med TTFT | +71.24 | +53.56 | +88.92 | 0/2 |
| e2el | -14.25 | -16.95 | -11.54 | 2/2 |
| p99 TPOT | -17.62 | -22.13 | -13.12 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-dpep8-deepep-ll-results`
- laser: `./full-results/dp8-gsm8k/gsm8k/post-balance-only/deepseek-laser-pb-only-12-9-dpep8-deepep-ll-results`

</details>
