# qwen / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:33:31+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | -0.89 | +8.84 | +8.84 | +2.36 | +2.04 | +8.76 | +7.19 | - |
| 12 | -0.69 | +3.67 | +3.67 | +0.94 | +3.34 | +3.67 | +3.01 | - |
| 18 | -0.26 | +0.36 | +0.36 | +4.53 | +2.00 | +0.37 | +0.18 | - |
| 24 | -0.07 | -0.43 | -0.43 | +1.90 | +0.38 | -0.42 | -1.40 | - |
| 33 | +0.20 | -0.53 | -0.53 | -1.89 | +0.16 | -0.53 | -0.62 | - |
| 44 | +0.11 | +1.39 | +1.39 | +2.74 | +3.35 | +1.41 | +1.97 | - |
| 54 | -0.10 | +0.30 | +0.30 | -0.04 | +2.29 | +0.32 | +0.58 | - |
| 63 | -0.60 | +0.97 | +0.97 | +0.37 | +23.14 | +1.95 | +1.72 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1421.2 | 1408.6 | 52.61 | 57.26 | 119.6 | 122.4 | 144.4 | 147.4 | 0.28 | 0.39 |
| 12 | 1 | 2676.6 | 2658.1 | 106.09 | 109.98 | 167.7 | 169.3 | 204.9 | 211.7 | 0.15 | 0.33 |
| 18 | 1 | 3903.7 | 3893.7 | 132.25 | 132.73 | 190.0 | 198.6 | 242.1 | 246.9 | 0.18 | 0.00 |
| 24 | 1 | 5082.0 | 5078.6 | 150.02 | 149.37 | 242.5 | 247.2 | 276.4 | 277.5 | 0.35 | 0.00 |
| 33 | 1 | 6978.6 | 6992.3 | 170.98 | 170.07 | 344.7 | 338.2 | 314.8 | 315.3 | 0.51 | 0.31 |
| 44 | 1 | 9126.9 | 9137.1 | 186.95 | 189.55 | 470.1 | 483.0 | 368.5 | 380.8 | 0.71 | 0.00 |
| 54 | 2 | 10929.7 | 10919.2 | 189.70 | 190.28 | 540.9 | 540.7 | 514.7 | 526.5 | 0.46 | 0.18 |
| 63 | 1 | 12134.9 | 12062.4 | 192.25 | 194.12 | 626.7 | 629.0 | 2708.1 | 3334.7 | 0.63 | 0.06 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.18 | +0.20 | -0.89 | 2/8 |
| TPOT | +0.67 | -0.53 | +8.84 | 2/8 |
| ITL | +0.67 | -0.53 | +8.84 | 2/8 |
| p99 ITL | +1.42 | -1.89 | +4.53 | 2/8 |
| med TTFT | +2.16 | +0.16 | +23.14 | 0/8 |
| e2el | +0.89 | -0.53 | +8.76 | 2/8 |
| p99 TPOT | +1.15 | -1.40 | +7.19 | 2/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/qwen-gsm8k/qwen-laser-comm-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
