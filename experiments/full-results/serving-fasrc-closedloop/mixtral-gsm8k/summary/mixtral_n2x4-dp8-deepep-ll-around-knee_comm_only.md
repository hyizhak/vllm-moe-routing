# mixtral / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:37:27+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 3 paired | 3 comparable | 0 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -0.73 | +0.79 | +0.72 | +1.31 | -2.55 | +0.79 | +0.22 | - |
| 1024 | -5.22 | +6.77 | +4.55 | +4.65 | -3.29 | +5.50 | +6.89 | - |
| 2048 | +6.26 | -12.35 | -8.50 | -7.34 | +2.24 | -3.61 | -12.22 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 20373.2 | 20223.7 | 23.29 | 23.48 | 50.7 | 51.3 | 375.6 | 366.0 | 0.00 | 0.00 |
| 1024 | 1 | 25483.8 | 24154.2 | 34.40 | 36.73 | 138.2 | 144.6 | 1396.1 | 1350.1 | 0.00 | 0.03 |
| 2048 | 1 | 21787.5 | 23152.1 | 67.11 | 58.82 | 382.0 | 353.9 | 3669.5 | 3751.5 | 0.01 | 0.05 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.73 | +6.26 | -5.22 | 1/3 |
| TPOT | +0.79 | -12.35 | +6.77 | 1/3 |
| ITL | +0.72 | -8.50 | +4.55 | 1/3 |
| p99 ITL | +1.31 | -7.34 | +4.65 | 1/3 |
| med TTFT | -2.55 | -3.29 | +2.24 | 2/3 |
| e2el | +0.79 | -3.61 | +5.50 | 1/3 |
| p99 TPOT | +0.22 | -12.22 | +6.89 | 1/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k/mixtral-laser-comm-only-6-5-n2x4-dp8-deepep-ll-around-knee-results`

</details>
