# LASER comm-only controlled A/B profiling sweep — 2026-08-12

12 cells (3 models x 2 datasets x bs{32,256}/rank) x 3 m-values, DP=EP=2, DeepEP high-throughput, eager, forced-token replay, symmetric (forward + reversed recordings). All 36 configs pass every validity gate in both directions; sweep failures=0.

## Per-step decode wall delta (LASER - baseline, ms; mean over ranks)

| config | fwd | rev | valid (f/r) | trims (f/r) |
|---|---|---|---|---|
| deepseek-gsm8k-bs256-m22 | -10.61 | -11.53 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs256-m26 | -10.73 | -12.75 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs256-m30 | -10.37 | -9.58 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs32-m22 | -6.33 | -7.25 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs32-m26 | -6.42 | -6.27 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs32-m30 | -6.37 | -7.19 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs256-m22 | -21.00 | -20.24 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs256-m26 | -21.29 | -20.54 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs256-m30 | -21.37 | -21.59 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs32-m22 | -8.06 | -6.27 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs32-m26 | -6.82 | -5.28 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs32-m30 | -6.60 | -5.80 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs256-m3 | -12.73 | -11.15 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs256-m4 | -18.97 | -19.60 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs256-m5 | -23.46 | -22.13 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs32-m3 | -0.55 | -0.35 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs32-m4 | -0.53 | -0.63 | True/True | (4, 2)/(4, 2) |
| mixtral-gsm8k-bs32-m5 | -1.15 | -1.11 | True/True | (4, 2)/(4, 2) |
| mixtral-humaneval-bs256-m3 | -15.28 | -9.78 | True/True | (4, 2)/(4, 2) |
| mixtral-humaneval-bs256-m4 | -25.18 | -22.76 | True/True | (4, 2)/(4, 3) |
| mixtral-humaneval-bs256-m5 | -28.44 | -26.73 | True/True | (4, 2)/(4, 2) |
| mixtral-humaneval-bs32-m3 | -0.27 | -1.09 | True/True | (4, 2)/(4, 2) |
| mixtral-humaneval-bs32-m4 | -0.95 | -1.14 | True/True | (4, 2)/(4, 2) |
| mixtral-humaneval-bs32-m5 | -1.12 | -1.72 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs256-m22 | -18.76 | -19.80 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs256-m26 | -19.33 | -18.96 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs256-m30 | -19.40 | -17.44 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs32-m22 | +1.47 | +2.68 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs32-m26 | +2.82 | +4.14 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs32-m30 | +2.56 | +0.92 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs256-m22 | -27.89 | -32.19 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs256-m26 | -30.39 | -27.50 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs256-m30 | -30.82 | -32.01 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs32-m22 | +3.86 | +2.10 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs32-m26 | +0.96 | +4.01 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs32-m30 | +2.34 | +3.42 | True/True | (4, 2)/(4, 2) |

mixtral-humaneval-bs256-m4's reversed leg needed tail trim 3 (drain divergence at raw step 256 of 259; head races and the final two steps were already inside the standard (4,2) trims). Everything else ran at trims (4,2).

## Instrumentation overhead (collected from the traces)

Sidecar staging = the pinned D2H copies of the DeepEP stats sidecar (dedicated kernel-classifier group; 2 copies per MoE layer per step). nsys = Nsight's self-recorded PROFILER_OVERHEAD events within the analyzed step span. Both are paid identically by the A and B arms; paired deltas cancel them by construction.

- Sidecar staging: 30-72 us/step (0.021-0.071 % of step wall) across 140 run-ranks
- nsys in-trace overhead fraction: 1.7e-04-1.4e-03
- Per-run values: analysis/paired.json -> a|b.instrumentation (early cells: analysis/*.kernel_map.json -> diagnostics).

## Companion data

- iagg_rf_assignment.csv: exact assignment-level I_agg / MV / RF per config (baseline RF pinned at 0.500 for EP=2; LASER reaches 0.30-0.41 depending on model/dataset).
- Per-config figures under <config>/figures/ (exclusive stacked breakdowns fwd/rev, delta waterfalls, paired delta-CDFs, numbers files).
- Sweep log: sweep.log; per-stage logs in each config dir.
