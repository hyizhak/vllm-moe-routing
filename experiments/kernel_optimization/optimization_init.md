# Kernel Optimization Initialization

1. Read `experiments/kernel_optimization/notes/optimization_rules.md`.
2. Read `experiments/kernel_optimization/notes/perf_log.md`.
3. Continue the next optimization round from the most recent logged result.

## LASER routing-kernel optimization (2026-08)

Timing, profiling and kernel-internal correctness for the LASER routing op. The
routing *decisions* and the topology studies live in
`experiments/scalability_simulation/`; only cost lives here.

- `bench_shipped_arms.py` — routing-op cost of the arms that actually ship:
  plain top-k, comm-only, pb-only. Start here.
- `bench_pool_rules.py` — cost of the comm-tail candidate-pool rules
  (`freeze_top_slots`, `locality_stratified_pool`) across m_choices and batch
  sizes.
- `profile_pb_stages.py` — per-kernel breakdown of pb-only. This is what showed
  that placement, not pool derivation, is ~74-78% of pb-only cost.
- `verify_pb_pool_semantics.py` — checks the post-balance pool rewrite kept
  membership, the dense-prefix-plus-sentinel invariant the placement kernel
  relies on, and the id/prob pairing placement ranks by.

Two measurement traps these hit, both of which produced confidently wrong
numbers before being found:

1. **Do not drive routing benchmarks with `torch.randn` gating.** A random
   gating distribution is far flatter than a real one, so many more experts
   clear the `t_fix` threshold, which changes how much work the kernel does and
   even which code path runs. Repeat runs of one configuration disagreed by 15%.
   These scripts replay captured router logits, averaged over several layers
   because the qualified-candidate count varies a lot by layer.
2. **The first `torch.profiler` session in a process can return no device
   events**, which reads as a table of zeros rather than an error.
   `profile_pb_stages.py` burns a warm-up session and fails loudly if no
   device timings come back.

Current state (4096 tokens, us/call, original kernel -> optimized):

| arm | deepseek | qwen |
|---|---|---|
| plain top-k | 6.8 -> 6.9 | 9.2 -> 9.6 |
| comm-only | 65.3 -> 58.0 | 64.5 -> 55.4 |
| pb-only | 155.5 -> 125.6 | 272.2 -> 206.3 |

pb-only is still the most expensive arm by a wide margin, with placement at
~74-78% of it. The remaining cost is the serial per-token pool scan; a
warp-per-token rewrite was tried and reverted because it degraded rebalancing
quality (see the comment at `laserPostBalancePlace`).
