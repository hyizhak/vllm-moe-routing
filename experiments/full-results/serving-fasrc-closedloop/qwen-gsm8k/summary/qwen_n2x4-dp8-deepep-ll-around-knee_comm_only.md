# qwen / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:37:05+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 4 paired | 4 comparable | 0 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -1.54 | +1.53 | +1.53 | -1.43 | -1.86 | +1.59 | +2.13 | - |
| 1024 | +2.66 | -2.47 | -2.66 | -2.05 | -22.20 | -2.67 | -1.48 | clean-sweep |
| 2048 | +1.32 | -3.52 | -3.57 | -1.70 | +53.39 | -1.25 | -1.62 | - |
| 4096 | +11.14 | -29.88 | -28.16 | +9.48 | +47.46 | -8.74 | -7.24 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 9862.1 | 9710.0 | 49.47 | 50.23 | 151.0 | 148.8 | 384.1 | 377.0 | 0.28 | 0.26 |
| 1024 | 1 | 8638.3 | 8867.9 | 112.71 | 109.93 | 217.3 | 212.8 | 778.7 | 605.8 | 0.57 | 0.50 |
| 2048 | 1 | 11927.1 | 12084.0 | 156.82 | 151.31 | 422.6 | 415.4 | 1842.8 | 2826.7 | 0.52 | 0.60 |
| 4096 | 1 | 14004.2 | 15563.9 | 195.43 | 137.04 | 782.6 | 856.8 | 20162.3 | 29731.2 | 0.42 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.99 | +11.14 | -1.54 | 3/4 |
| TPOT | -2.99 | -29.88 | +1.53 | 3/4 |
| ITL | -3.11 | -28.16 | +1.53 | 3/4 |
| p99 ITL | -1.57 | -2.05 | +9.48 | 3/4 |
| med TTFT | +22.80 | -22.20 | +53.39 | 2/4 |
| e2el | -1.96 | -8.74 | +1.59 | 3/4 |
| p99 TPOT | -1.55 | -7.24 | +2.13 | 3/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/qwen-gsm8k/qwen-laser-comm-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
