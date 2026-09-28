# qwen235b / humaneval / n2x4-tp4dp2-deepep-ll-overload / post-balance-only (full-results)

- generated: 2026-09-03T14:34:19+00:00
- model: `qwen235b` | dataset filter: `humaneval` | parallelism: `n2x4-tp4dp2-deepep-ll-overload`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 5/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | +0.26 | -6.00 | -6.00 | -4.20 | -13.49 | -6.08 | -6.76 | clean-sweep |
| 9 | +4.37 | -4.80 | -4.80 | -0.49 | -18.21 | -8.81 | -4.94 | clean-sweep |
| 13 | +4.84 | -4.98 | -4.98 | -2.34 | -10.25 | -7.15 | -4.17 | clean-sweep |
| 19 | +5.16 | -5.13 | -5.13 | -3.98 | -5.03 | -5.61 | -4.31 | clean-sweep |
| 27 | +5.25 | -5.16 | -5.16 | -6.76 | -5.14 | -5.32 | -4.38 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1250.1 | 1253.3 | 338.13 | 317.83 | 400.5 | 383.6 | 784.0 | 678.2 | 0.00 | 0.00 |
| 9 | 1 | 1439.8 | 1502.7 | 367.26 | 349.64 | 407.8 | 405.8 | 42338.5 | 34626.6 | 0.00 | 0.00 |
| 13 | 1 | 1493.6 | 1565.9 | 374.56 | 355.89 | 444.3 | 433.9 | 134843.8 | 121027.1 | 0.00 | 0.00 |
| 19 | 1 | 1513.6 | 1591.6 | 378.53 | 359.11 | 440.8 | 423.2 | 236350.5 | 224468.4 | 0.06 | 0.00 |
| 27 | 1 | 1524.8 | 1604.8 | 380.88 | 361.21 | 421.3 | 392.8 | 238129.6 | 225878.5 | 0.02 | 0.14 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +4.84 | +5.25 | +0.26 | 5/5 |
| TPOT | -5.13 | -6.00 | -4.80 | 5/5 |
| ITL | -5.13 | -6.00 | -4.80 | 5/5 |
| p99 ITL | -3.98 | -6.76 | -0.49 | 5/5 |
| med TTFT | -10.25 | -18.21 | -5.03 | 5/5 |
| e2el | -6.08 | -8.81 | -5.32 | 5/5 |
| p99 TPOT | -4.38 | -6.76 | -4.17 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval/qwen235b-n2x4-tp4dp2-deepep-ll-overload-results`
- laser: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-humaneval/qwen235b-laser-pb-only-32-22-n2x4-tp4dp2-deepep-ll-overload-results`

</details>
