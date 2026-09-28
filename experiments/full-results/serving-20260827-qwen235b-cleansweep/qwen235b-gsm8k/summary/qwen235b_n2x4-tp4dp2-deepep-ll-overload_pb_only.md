# qwen235b / gsm8k / n2x4-tp4dp2-deepep-ll-overload / post-balance-only (full-results)

- generated: 2026-09-03T14:34:31+00:00
- model: `qwen235b` | dataset filter: `gsm8k` | parallelism: `n2x4-tp4dp2-deepep-ll-overload`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | +0.02 | -1.19 | -1.19 | -2.30 | +0.23 | -1.18 | -2.35 | - |
| 9 | +3.02 | -3.55 | -3.55 | -2.78 | -51.24 | -6.85 | -4.17 | clean-sweep |
| 13 | +3.68 | -3.95 | -3.95 | -2.13 | -10.52 | -6.79 | -3.97 | clean-sweep |
| 19 | +4.16 | -4.28 | -4.28 | -3.52 | -4.90 | -4.81 | -3.95 | clean-sweep |
| 27 | +4.38 | -4.39 | -4.39 | -4.37 | -4.50 | -4.45 | -3.64 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1267.8 | 1268.0 | 265.34 | 262.19 | 373.5 | 364.9 | 450.4 | 451.5 | 0.00 | 0.00 |
| 9 | 1 | 1728.2 | 1780.5 | 352.01 | 339.53 | 428.1 | 416.2 | 6561.3 | 3199.1 | 0.24 | 0.13 |
| 13 | 1 | 1836.5 | 1904.1 | 363.91 | 349.53 | 487.0 | 476.6 | 73796.8 | 66029.8 | 0.06 | 0.03 |
| 19 | 1 | 1888.2 | 1966.8 | 369.85 | 354.01 | 577.1 | 556.8 | 164819.6 | 156750.5 | 0.21 | 0.05 |
| 27 | 1 | 1913.4 | 1997.3 | 372.14 | 355.81 | 587.6 | 561.9 | 170567.2 | 162896.1 | 0.35 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.68 | +4.38 | +0.02 | 5/5 |
| TPOT | -3.95 | -4.39 | -1.19 | 5/5 |
| ITL | -3.95 | -4.39 | -1.19 | 5/5 |
| p99 ITL | -2.78 | -4.37 | -2.13 | 5/5 |
| med TTFT | -4.90 | -51.24 | +0.23 | 4/5 |
| e2el | -4.81 | -6.85 | -1.18 | 5/5 |
| p99 TPOT | -3.95 | -4.17 | -2.35 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k/qwen235b-n2x4-tp4dp2-deepep-ll-overload-results`
- laser: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k/qwen235b-laser-pb-only-32-22-n2x4-tp4dp2-deepep-ll-overload-results`

</details>
