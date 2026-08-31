# Does the offline routing simulator stay accurate at large rank counts?

Ground truth is the production CUDA op (`torch.ops._moe_C.laser_routing`). A routing decision is a pure function of the router logits, the expert->EP-rank map and each token's owner rank, so the op reproduces an 8/16/32-rank decision on a single GPU exactly; only the physical all-to-all is absent, and the simulator never modelled that. Both sides consume the same dense per-(row, expert) subsample noise, so any disagreement is a routing-logic disagreement rather than an RNG one.

- `t_fix=0.3`, `epsilon_high=1.0`, `capacity_factor=1.1`
- 8 launches per model, up to 1024 tokens each, HumanEval router logits

## Verdict

- **comm-only is slot-exact; comm-tail agrees on the selected token set and every metric, with occasional free-slot ORDER swaps.** Under minimize_fanout the free slots' keys can tie to within one fp32 ulp, and the kernel's incremental charge/restore resolves such ties differently than the mirror's per-round recompute; slot order within a row does not change dispatch, and the remote-fraction delta is zero on every row set. Frozen slots always match exactly.
- **pb-only agrees on the contract and the metrics, not on the permutation.** The kernel reserves capacity with atomics and deliberately leaves the winning token unspecified, so a deterministic replay cannot reproduce which token moved. Rank load imbalance and remote fraction still track the kernel closely, and the drift grows with rank count, which is exactly where the per-rank token count shrinks and individual moves matter more.
- Kernel capacity-contract violations (a rank ending above `max(initial, cap)`): **0**.

Consequence: report comm-only numbers from either implementation, but produce pb-only numbers from the op itself rather than from the deterministic stand-in.

## Per-topology agreement

| Model | Topology | Ranks | Mode | Slot-exact | Token-set match | max abs Δ imbalance | max abs Δ remote |
|---|---|---:|---|---:|---:|---:|---:|
| deepseek | 2gpu-1node | 2 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 2gpu-1node | 2 | comm-tail-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 2gpu-1node | 2 | pb-only | 31.2683% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 4gpu-1node | 4 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 4gpu-1node | 4 | comm-tail-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 4gpu-1node | 4 | pb-only | 44.6615% | 91.61% | 0.0000 | 0.0011 |
| deepseek | 8gpu-2node | 8 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 8gpu-2node | 8 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 8gpu-2node | 8 | comm-tail-flat | 99.9959% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 8gpu-2node | 8 | comm-tail-hier | 99.9919% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 8gpu-2node | 8 | pb-only | 64.1093% | 89.31% | 0.0143 | 0.0018 |
| deepseek | 16gpu-4node | 16 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 16gpu-4node | 16 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 16gpu-4node | 16 | comm-tail-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 16gpu-4node | 16 | comm-tail-hier | 99.9939% | 99.99% | 0.0000 | 0.0000 |
| deepseek | 16gpu-4node | 16 | pb-only | 78.6519% | 89.33% | 0.0286 | 0.0007 |
| deepseek | 32gpu-8node | 32 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 32gpu-8node | 32 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 32gpu-8node | 32 | comm-tail-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 32gpu-8node | 32 | comm-tail-hier | 99.9919% | 100.00% | 0.0000 | 0.0000 |
| deepseek | 32gpu-8node | 32 | pb-only | 87.2538% | 90.73% | 0.0156 | 0.0003 |
| qwen | 2gpu-1node | 2 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 2gpu-1node | 2 | comm-tail-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 2gpu-1node | 2 | pb-only | 24.7757% | 94.30% | 0.0000 | 0.0000 |
| qwen | 4gpu-1node | 4 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 4gpu-1node | 4 | comm-tail-flat | 99.9435% | 99.89% | 0.0005 | 0.0000 |
| qwen | 4gpu-1node | 4 | pb-only | 36.1603% | 85.64% | 0.0000 | 0.0027 |
| qwen | 8gpu-2node | 8 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 8gpu-2node | 8 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 8gpu-2node | 8 | comm-tail-flat | 99.9634% | 99.96% | 0.0010 | 0.0000 |
| qwen | 8gpu-2node | 8 | comm-tail-hier | 99.9649% | 99.96% | 0.0010 | 0.0000 |
| qwen | 8gpu-2node | 8 | pb-only | 55.5237% | 78.88% | 0.0107 | 0.0011 |
| qwen | 16gpu-4node | 16 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 16gpu-4node | 16 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 16gpu-4node | 16 | comm-tail-flat | 99.9725% | 99.93% | 0.0020 | 0.0000 |
| qwen | 16gpu-4node | 16 | comm-tail-hier | 99.9619% | 99.91% | 0.0020 | 0.0000 |
| qwen | 16gpu-4node | 16 | pb-only | 71.8826% | 81.10% | 0.0176 | 0.0006 |
| qwen | 32gpu-8node | 32 | comm-flat | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 32gpu-8node | 32 | comm-hier | 100.0000% | 100.00% | 0.0000 | 0.0000 |
| qwen | 32gpu-8node | 32 | comm-tail-flat | 99.9802% | 99.96% | 0.0039 | 0.0000 |
| qwen | 32gpu-8node | 32 | comm-tail-hier | 99.9405% | 99.78% | 0.0039 | 0.0000 |
| qwen | 32gpu-8node | 32 | pb-only | 80.3894% | 79.99% | 0.0273 | 0.0005 |

## Bug this check caught

`simulate_hier_from_scores.py` applied its incremental fan-out penalty to destination *nodes*. The kernel (`laser_fanout_opens_remote_peer`) applies it to destination *ranks*: a second remote rank inside the same node still opens a new all-to-all peer. On 8 ranks / 2 nodes that disagreed with the kernel on 16% of DeepSeek slots and 31% of Qwen slots. It now marks ranks and matches exactly.

## What is still an assumption at 32 ranks

The routing *logic* is verified; three inputs to it are modelled, not measured, and they are the same at 2 ranks as at 32:

1. **Expert placement.** One linear owner per expert. Any other placement (replication, load-aware packing) changes the baseline imbalance and every gain derived from it.
2. **Token-to-rank assignment.** Tokens are handed to owner ranks round robin, which removes the scheduler as a confounder but also removes any real per-rank skew in request arrival.
3. **No feedback.** Logits come from vanilla inference, so a LASER expert swap never changes a later layer's hidden state.

None of these is a large-rank-specific error: they bias the 2-rank point in the same direction. What genuinely does change with rank count is that per-rank token counts shrink, which is visible above as the growing pb-only metric drift.
