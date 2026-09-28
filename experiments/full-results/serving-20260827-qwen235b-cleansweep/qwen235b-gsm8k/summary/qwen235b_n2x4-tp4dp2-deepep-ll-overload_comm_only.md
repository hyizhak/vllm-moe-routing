# qwen235b / gsm8k / n2x4-tp4dp2-deepep-ll-overload / comm-only (full-results)

- generated: 2026-09-03T14:34:25+00:00
- model: `qwen235b` | dataset filter: `gsm8k` | parallelism: `n2x4-tp4dp2-deepep-ll-overload`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | +0.05 | +0.45 | +0.45 | -0.19 | +1.16 | +0.46 | -0.03 | - |
| 9 | +0.70 | -0.55 | -0.55 | +0.61 | -7.87 | -1.06 | -0.80 | - |
| 13 | +0.63 | -0.69 | -0.69 | -3.37 | -1.86 | -1.18 | -0.77 | clean-sweep |
| 19 | +0.75 | -0.74 | -0.74 | -3.00 | -0.93 | -0.80 | -0.64 | clean-sweep |
| 27 | +0.65 | -0.71 | -0.71 | -2.44 | -0.74 | -0.71 | -0.62 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1267.8 | 1268.4 | 265.34 | 266.53 | 373.5 | 372.7 | 450.4 | 455.7 | 0.00 | 0.00 |
| 9 | 1 | 1728.2 | 1740.3 | 352.01 | 350.09 | 428.1 | 430.7 | 6561.3 | 6045.1 | 0.24 | 0.00 |
| 13 | 1 | 1836.5 | 1848.1 | 363.91 | 361.39 | 487.0 | 470.5 | 73796.8 | 72423.9 | 0.06 | 0.12 |
| 19 | 1 | 1888.2 | 1902.3 | 369.85 | 367.11 | 577.1 | 559.8 | 164819.6 | 163289.5 | 0.21 | 0.08 |
| 27 | 1 | 1913.4 | 1925.9 | 372.14 | 369.50 | 587.6 | 573.3 | 170567.2 | 169308.3 | 0.35 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.65 | +0.75 | +0.05 | 5/5 |
| TPOT | -0.69 | -0.74 | +0.45 | 4/5 |
| ITL | -0.69 | -0.74 | +0.45 | 4/5 |
| p99 ITL | -2.44 | -3.37 | +0.61 | 4/5 |
| med TTFT | -0.93 | -7.87 | +1.16 | 4/5 |
| e2el | -0.80 | -1.18 | +0.46 | 4/5 |
| p99 TPOT | -0.64 | -0.80 | -0.03 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k/qwen235b-n2x4-tp4dp2-deepep-ll-overload-results`
- laser: `./full-results/serving-20260827-qwen235b-cleansweep/qwen235b-gsm8k/qwen235b-laser-comm-only-32-22-n2x4-tp4dp2-deepep-ll-overload-results`

</details>
