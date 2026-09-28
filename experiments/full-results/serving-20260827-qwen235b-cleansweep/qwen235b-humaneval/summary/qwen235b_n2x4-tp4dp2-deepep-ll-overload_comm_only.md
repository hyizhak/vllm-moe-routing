# qwen235b / humaneval / n2x4-tp4dp2-deepep-ll-overload / comm-only (full-results)

- generated: 2026-09-03T14:34:14+00:00
- model: `qwen235b` | dataset filter: `humaneval` | parallelism: `n2x4-tp4dp2-deepep-ll-overload`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | -0.26 | +1.04 | +1.04 | +0.24 | +4.47 | +1.06 | +0.51 | - |
| 9 | -0.20 | +0.26 | +0.26 | +0.54 | +1.33 | +0.57 | +0.28 | - |
| 13 | -0.49 | +0.36 | +0.36 | -3.62 | +0.56 | +0.49 | +0.27 | - |
| 19 | -0.26 | +0.23 | +0.23 | -8.40 | +0.80 | +0.25 | +0.16 | - |
| 27 | -0.20 | +0.18 | +0.18 | -3.66 | +0.19 | +0.18 | +0.16 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1250.1 | 1246.9 | 338.13 | 341.64 | 400.5 | 401.4 | 784.0 | 819.0 | 0.00 | 0.00 |
| 9 | 1 | 1439.8 | 1436.9 | 367.26 | 368.21 | 407.8 | 410.0 | 42338.5 | 42902.8 | 0.00 | 0.00 |
| 13 | 1 | 1493.6 | 1486.2 | 374.56 | 375.89 | 444.3 | 428.2 | 134843.8 | 135601.8 | 0.00 | 0.00 |
| 19 | 1 | 1513.6 | 1509.6 | 378.53 | 379.41 | 440.8 | 403.8 | 236350.5 | 238236.6 | 0.06 | 0.11 |
| 27 | 1 | 1524.8 | 1521.7 | 380.88 | 381.55 | 421.3 | 405.9 | 238129.6 | 238573.1 | 0.02 | 0.38 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.26 | -0.20 | -0.49 | 0/5 |
| TPOT | +0.26 | +0.18 | +1.04 | 0/5 |
| ITL | +0.26 | +0.18 | +1.04 | 0/5 |
| p99 ITL | -3.62 | -8.40 | +0.54 | 3/5 |
| med TTFT | +0.80 | +0.19 | +4.47 | 0/5 |
| e2el | +0.49 | +0.18 | +1.06 | 0/5 |
| p99 TPOT | +0.27 | +0.16 | +0.51 | 0/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval/qwen235b-n2x4-tp4dp2-deepep-ll-overload-results`
- laser: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval/qwen235b-laser-comm-only-32-22-n2x4-tp4dp2-deepep-ll-overload-results`

</details>
