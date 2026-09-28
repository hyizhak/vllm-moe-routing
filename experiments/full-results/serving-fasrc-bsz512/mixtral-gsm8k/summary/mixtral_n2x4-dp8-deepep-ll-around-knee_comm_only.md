# mixtral / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:33:52+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 15 | -0.02 | -0.17 | -0.17 | -2.73 | -2.27 | -0.19 | +0.01 | - |
| 30 | -0.08 | -0.32 | -0.32 | -5.41 | +0.05 | -0.33 | -0.93 | - |
| 44 | -0.05 | -0.90 | -0.90 | -1.47 | -1.99 | -0.91 | -1.25 | clean-sweep |
| 58 | -0.14 | -1.80 | -1.66 | +6.51 | -0.30 | -1.78 | -2.06 | - |
| 75 | +0.02 | -1.60 | -1.62 | -0.36 | -1.14 | -1.59 | -1.72 | clean-sweep |
| 89 | +0.09 | -1.44 | -2.21 | -3.30 | +3.64 | -1.32 | -1.26 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 1 | 3451.3 | 3450.5 | 20.75 | 20.71 | 30.3 | 29.5 | 45.7 | 44.6 | 0.00 | 0.00 |
| 30 | 1 | 6680.1 | 6674.7 | 22.87 | 22.80 | 33.3 | 31.5 | 49.7 | 49.7 | 0.00 | 0.00 |
| 44 | 1 | 9709.0 | 9704.7 | 25.02 | 24.80 | 36.3 | 35.8 | 54.8 | 53.7 | 0.01 | 0.01 |
| 58 | 1 | 12668.0 | 12649.8 | 26.96 | 26.48 | 45.4 | 48.3 | 61.6 | 61.4 | 0.00 | 0.00 |
| 75 | 1 | 16360.2 | 16363.4 | 28.32 | 27.86 | 63.8 | 63.5 | 71.5 | 70.6 | 0.03 | 0.00 |
| 89 | 1 | 19126.8 | 19143.5 | 29.03 | 28.61 | 81.0 | 78.3 | 88.3 | 91.5 | 0.00 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.03 | +0.09 | -0.14 | 2/6 |
| TPOT | -1.17 | -1.80 | -0.17 | 6/6 |
| ITL | -1.26 | -2.21 | -0.17 | 6/6 |
| p99 ITL | -2.10 | -5.41 | +6.51 | 5/6 |
| med TTFT | -0.72 | -2.27 | +3.64 | 4/6 |
| e2el | -1.11 | -1.78 | -0.19 | 6/6 |
| p99 TPOT | -1.26 | -2.06 | +0.01 | 5/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/mixtral-gsm8k/mixtral-laser-comm-only-6-5-n2x4-dp8-deepep-ll-around-knee-results`

</details>
