# deepseek / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:37:16+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 3 paired | 3 comparable | 0 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -2.29 | +2.49 | +2.48 | -1.90 | -5.67 | +2.36 | +3.56 | - |
| 1024 | -0.01 | +1.77 | +2.22 | +4.33 | -12.83 | +0.21 | +1.09 | - |
| 2048 | -2.49 | +3.07 | +3.25 | +3.05 | -0.88 | +2.49 | +4.65 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 17559.5 | 17157.0 | 27.34 | 28.02 | 82.7 | 81.1 | 306.6 | 289.2 | 0.07 | 0.11 |
| 1024 | 1 | 22355.4 | 22352.2 | 39.13 | 39.83 | 136.4 | 142.3 | 1582.7 | 1379.6 | 0.00 | 0.19 |
| 2048 | 1 | 20623.3 | 20110.7 | 80.59 | 83.07 | 360.2 | 371.2 | 2859.9 | 2834.7 | 0.00 | 0.08 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -2.29 | -0.01 | -2.49 | 0/3 |
| TPOT | +2.49 | +1.77 | +3.07 | 0/3 |
| ITL | +2.48 | +2.22 | +3.25 | 0/3 |
| p99 ITL | +3.05 | -1.90 | +4.33 | 1/3 |
| med TTFT | -5.67 | -12.83 | -0.88 | 3/3 |
| e2el | +2.36 | +0.21 | +2.49 | 0/3 |
| p99 TPOT | +3.56 | +1.09 | +4.65 | 0/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k/deepseek-laser-comm-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
