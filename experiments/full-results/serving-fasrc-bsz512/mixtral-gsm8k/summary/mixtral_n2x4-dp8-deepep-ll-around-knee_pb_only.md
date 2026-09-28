# mixtral / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:33:58+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=5) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 15 | -0.23 | +1.90 | +1.90 | -4.08 | -1.24 | +1.87 | +1.68 | - |
| 30 | -0.26 | +0.86 | +0.86 | -5.90 | -0.16 | +0.85 | +0.41 | - |
| 44 | -0.25 | -0.38 | -0.38 | -4.33 | -1.23 | -0.39 | -0.82 | clean-sweep |
| 58 | -0.22 | -1.61 | -1.57 | -2.05 | -1.45 | -1.61 | -2.08 | clean-sweep |
| 75 | -0.20 | -0.71 | -1.01 | -3.59 | -2.00 | -0.73 | -0.68 | clean-sweep |
| 89 | -0.82 | -0.40 | -1.12 | +2.20 | +1.04 | -0.36 | -0.34 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 1 | 3451.3 | 3443.3 | 20.75 | 21.14 | 30.3 | 29.1 | 45.7 | 45.1 | 0.00 | 0.00 |
| 30 | 1 | 6680.1 | 6662.6 | 22.87 | 23.07 | 33.3 | 31.3 | 49.7 | 49.6 | 0.00 | 0.00 |
| 44 | 1 | 9709.0 | 9684.7 | 25.02 | 24.93 | 36.3 | 34.7 | 54.8 | 54.1 | 0.01 | 0.00 |
| 58 | 1 | 12668.0 | 12639.7 | 26.96 | 26.53 | 45.4 | 44.5 | 61.6 | 60.7 | 0.00 | 0.00 |
| 75 | 1 | 16360.2 | 16327.6 | 28.32 | 28.11 | 63.8 | 61.5 | 71.5 | 70.0 | 0.03 | 0.04 |
| 89 | 1 | 19126.8 | 18970.9 | 29.03 | 28.91 | 81.0 | 82.8 | 88.3 | 89.2 | 0.00 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.24 | -0.20 | -0.82 | 0/6 |
| TPOT | -0.39 | -1.61 | +1.90 | 4/6 |
| ITL | -0.70 | -1.57 | +1.90 | 4/6 |
| p99 ITL | -3.84 | -5.90 | +2.20 | 5/6 |
| med TTFT | -1.23 | -2.00 | +1.04 | 5/6 |
| e2el | -0.37 | -1.61 | +1.87 | 4/6 |
| p99 TPOT | -0.51 | -2.08 | +1.68 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k/mixtral-laser-pb-only-6-5-n2x4-dp8-deepep-ll-around-knee-results`

</details>
