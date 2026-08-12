# HumanEval routing scalability simulation

These are trace-calibrated projections, not measurements on 4–32 GPUs. The intervals are p05–p95 variation across measured HumanEval launches; they are not statistical confidence intervals.

Matched CUDA overhead measurements: [overhead/OVERHEAD.md](overhead/OVERHEAD.md).

## Central projection

`I` is destination-GPU max/mean load within a source-rank dispatch, averaged over source ranks (1.0 is ideal and matches the logging/post-balance scope). `Remote` is the assignment-level remote fraction. `Fan-out` is the expected number of destination GPUs touched by one token.

| Model | GPUs | Top-k I | Ours I | Top-k remote | Ours remote | Top-k fan-out | Ours fan-out | Excess-I mitigated (negative=worse) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixtral | 2 | 1.096 | 1.094 | 0.500 | 0.454 | 1.495 | 1.496 | 5.0% |
| mixtral | 4 | 1.244 | 1.100 | 0.750 | 0.725 | 1.744 | 1.748 | 58.9% |
| mixtral | 8 | 1.539 | 1.100 | 0.875 | 0.862 | 1.869 | 1.875 | 81.1% |
| mixtral | 16 | 2.000 | 1.100 | 0.875 | 0.931 | 1.926 | 1.937 | 90.0% |
| mixtral | 32 | 4.000 | 1.100 | 0.875 | 0.966 | 1.955 | 1.968 | 96.7% |
| deepseek | 2 | 1.029 | 1.095 | 0.500 | 0.453 | 1.968 | 1.964 | -204.6% |
| deepseek | 4 | 1.081 | 1.100 | 0.750 | 0.725 | 3.285 | 3.283 | -24.1% |
| deepseek | 8 | 1.172 | 1.100 | 0.875 | 0.862 | 4.404 | 4.406 | 41.7% |
| deepseek | 16 | 1.351 | 1.100 | 0.938 | 0.931 | 5.130 | 5.136 | 71.5% |
| deepseek | 32 | 1.706 | 1.100 | 0.969 | 0.966 | 5.543 | 5.550 | 85.8% |
| qwen | 2 | 1.103 | 1.078 | 0.500 | 0.475 | 1.990 | 1.991 | 50.8% |
| qwen | 4 | 1.273 | 1.100 | 0.750 | 0.725 | 3.568 | 3.589 | 63.4% |
| qwen | 8 | 1.603 | 1.100 | 0.875 | 0.862 | 5.169 | 5.245 | 83.4% |
| qwen | 16 | 2.244 | 1.100 | 0.938 | 0.931 | 6.338 | 6.450 | 92.0% |
| qwen | 32 | 3.514 | 1.100 | 0.969 | 0.966 | 7.045 | 7.177 | 96.0% |

## Key findings

- **Mixtral:** at 32 GPUs, post-balance removes 96.7% of top-k's excess rank imbalance. The baseline-minus-ours remote delta is +4.6 percentage points at 2 GPUs and -9.1 points at 32 GPUs (positive is better); 32-GPU fan-out changes by +0.013 ranks/token.
- **Deepseek:** at 32 GPUs, post-balance removes 85.8% of top-k's excess rank imbalance. The baseline-minus-ours remote delta is +4.7 percentage points at 2 GPUs and +0.3 points at 32 GPUs (positive is better); 32-GPU fan-out changes by +0.007 ranks/token.
- **Qwen:** at 32 GPUs, post-balance removes 96.0% of top-k's excess rank imbalance. The baseline-minus-ours remote delta is +2.5 percentage points at 2 GPUs and +0.3 points at 32 GPUs (positive is better); 32-GPU fan-out changes by +0.132 ranks/token.

The balance result strengthens with scale, but the communication result does not: a fixed-width candidate pool is progressively less likely to contain a source-local expert, and the hard cap can spend locality to repair overload. The data therefore supports a strong balance claim, not a blanket claim that every communication metric improves at 32 GPUs.

## Calibration evidence

| Model | Clean top-k launches | HumanEval tokens/launch p05/p50/p95 | Measured top-k remote (2 GPU) | Measured comm-cost remote (2 GPU) | Measured/projected comm I | Fitted remote redirects |
|---|---:|---:|---:|---:|---:|---:|
| mixtral | 10816 | 70/194/497 | 0.500 | 0.420 | 1.179/1.160 | 16.0% |
| deepseek | 9126 | 234/366/500 | 0.500 | 0.443 | 1.120/1.114 | 11.4% |
| qwen | 16224 | 38/183/498 | 0.499 | 0.453 | 1.129/1.094 | 9.2% |

## Fairness and interpretation

- Both methods see the same reconstructed expert distribution and the same HumanEval launch. Post-balancing uses a 1.10× per-rank capacity and considers only assignments above that cap.
- The old logs retain the maximum expert load and the two-rank split, not all expert counts. We therefore use the maximum-entropy distribution consistent with both observations. This is a conservative skew model.
- Larger-scale comm-cost efficacy is reduced by candidate availability: the fitted 2-GPU redirect rate is multiplied by the ratio of the M-wide pool's local-candidate probability at the target scale versus 2 GPUs.
- Post-balance is also candidate-limited: excess traffic moves only with the modeled probability that an M-wide pool contains an underloaded rank. Unsuccessful excess stays on its original rank, matching the production kernel's best-effort contract.
- Mixtral has only 8 experts. At 16/32 GPUs this simulation evenly replicates each expert 2×/4× and gives the score-only baseline local-replica affinity. Those points are replicated-EP projections, not pure one-expert-owner EP configurations.
- Fan-out uses the standard conditional-assignment independence approximation. It is most accurate for DeepSeek/Qwen (E much larger than top-k) and mildly conservative for Mixtral's E=8, top-k=2 case.
- This simulation covers routing traffic and balance, not end-to-end throughput. Kernel overhead is reported separately from measured CUDA microbenchmarks.
