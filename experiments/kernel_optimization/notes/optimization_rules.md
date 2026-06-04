# Kernel Optimization Rules

## Workspace Paths

- Active rules file: `experiments/kernel_optimization/notes/optimization_rules.md`
- Performance log: `experiments/kernel_optimization/notes/perf_log.md`
- Performance plots: `experiments/kernel_optimization/notes/plots/`
- Experiment runner: `experiments/kernel_optimization/run.py`
- Primary LASER kernel target: `csrc/moe/laser_routing_kernels.cu`

---

## Core Optimization Guidelines

1. **Make only one code change at a time**
   - Do not modify multiple optimisation aspects simultaneously.
   - Each round should test one clear hypothesis.
   - The cause of any performance change must be attributable to the single modification made in that round.

2. **Record every modification**
   - Document all attempted changes in `experiments/kernel_optimization/notes/perf_log.md`.
   - Record both successful and unsuccessful attempts.
   - For each round, include:
     - round number;
     - changed file;
     - optimisation hypothesis;
     - exact code change;
     - correctness result;
     - performance before and after;
     - observed speedup or slowdown;
     - decision: keep, rollback, or investigate further.

3. **Plot performance trends**
   - Update plots after performance-relevant rounds.
   - Store plots under `experiments/kernel_optimization/notes/plots/`.
   - At minimum, track:
     - latency per round;
     - speedup relative to baseline;
     - speedup relative to previous successful round.
   - If profiler data is available, also track:
     - achieved memory bandwidth;
     - achieved FLOP/s;
     - achieved occupancy;
     - register count;
     - shared memory usage;
     - key warp stall reasons.

4. **Restrict code changes to files under `csrc/`**
   - Kernel and CUDA/C++ implementation changes must stay under `csrc/`.
   - Do not modify `experiments/kernel_optimization/run.py` unless there is a confirmed bug in the evaluation code itself.
   - Updating notes and plots under `experiments/kernel_optimization/notes/` is allowed and required for documentation.

5. **Limit each optimisation round to within 10 minutes**
   - Each round should contain one bounded change, one correctness check, one performance test, and one log update.
   - If the round exceeds the time budget, stop, record the partial result, and avoid making broad speculative changes.

6. **Print performance results after each optimisation round**
   - Always print correctness status first.
   - Only print performance numbers after correctness has passed.
   - Report both absolute runtime and relative speedup.

7. **Correctness is mandatory**
   - After every code change, run correctness tests first.
   - Do not proceed to performance testing if correctness fails.
   - Do not keep an optimisation that changes numerical results beyond the accepted tolerance.
   - For suspicious memory behaviour, use debug checks or sanitisation before further optimisation.

8. **Commit effective optimisations**
   - Commit only successful optimisation rounds.
   - The commit message should be concise and specific.
   - Example:
     - `Optimize LASER routing memory coalescing`
     - `Reduce register pressure in LASER routing kernel`
     - `Use warp-level reduction in LASER routing kernel`
   - Failed experiments should be logged but not committed as code changes unless explicitly useful for future reference.

---

## Single-Kernel Optimization Strategy

The optimisation process must be **profiler-first**, not checklist-first.

Do not apply an optimisation merely because it is commonly recommended. Apply it only when it attacks the measured bottleneck of the current kernel.

### Stage 0: Establish Baseline and Correctness

Before changing the kernel:

- Read `experiments/kernel_optimization/notes/perf_log.md`.
- Identify the latest correct and fastest known implementation.
- Run the current baseline.
- Record:
  - runtime;
  - correctness result;
  - input shapes / workload configuration;
  - GPU model, if available;
  - CUDA version, if available;
  - compiler flags, if relevant;
  - registers per thread, if available;
  - shared memory per block, if available;
  - achieved occupancy, if available.

The first round after initialisation should establish or confirm the baseline unless a reliable baseline already exists in the performance log.

---

### Stage 1: Classify the Bottleneck

Before selecting an optimisation, classify the kernel as one or more of the following:

1. **Memory-bound**
   - Runtime is dominated by global memory traffic, poor coalescing, cache misses, inefficient stores, or redundant loads.

2. **Compute-bound**
   - Runtime is dominated by arithmetic throughput, expensive operations, repeated index computation, or insufficient use of specialised hardware.

3. **Latency- or scheduler-bound**
   - Runtime is dominated by warp stalls, dependency chains, low eligible warps, branch divergence, synchronisation, or insufficient latency hiding.

4. **Launch-overhead-bound**
   - Runtime is dominated by kernel launch overhead, usually for very small kernels called repeatedly.

5. **Instruction- or register-pressure-bound**
   - Runtime is affected by excessive register usage, spilling to local memory, low occupancy, or poor instruction scheduling.

Use available evidence from the experiment runner, compiler output, profiler output, or timing trends. If detailed profiler data is unavailable, infer cautiously from runtime behaviour and code structure.

---

### Stage 2A: Memory-Bound Optimisation Path

Apply this path only when the kernel is memory-bound.

Priority order:

1. **Reduce global memory traffic**
   - Avoid redundant loads and stores.
   - Reuse values already in registers.
   - Avoid writing intermediate values to global memory unless necessary.

2. **Improve memory coalescing**
   - Consecutive threads should access consecutive memory addresses whenever possible.
   - Check both loads and stores.
   - Reorder indexing logic if it improves coalescing without changing semantics.

3. **Improve memory alignment**
   - Ensure aligned access where possible.
   - Use vectorised loads/stores only when alignment and boundary conditions are safe.

4. **Use vectorised memory operations**
   - Consider `float2`, `float4`, `half2`, `int2`, or `int4` only when:
     - the pointer is properly aligned;
     - the access pattern is contiguous;
     - boundary handling is correct;
     - vectorisation does not increase register pressure excessively.

5. **Use register tiling**
   - Prefer register reuse when data is reused by the same thread.
   - Avoid unnecessary shared memory if per-thread register reuse is sufficient.

6. **Use shared memory tiling**
   - Use shared memory only when there is clear cross-thread reuse or when it improves memory access patterns.
   - Avoid using shared memory as a default optimisation.
   - Account for occupancy reduction caused by shared memory usage.

7. **Avoid shared memory bank conflicts**
   - Check shared memory indexing.
   - Add padding only when bank conflicts are likely and measurable.

8. **Consider asynchronous copy or double buffering**
   - Use only for tiled kernels with meaningful overlap between memory movement and computation.
   - Do not add double buffering unless the kernel has enough work per tile to hide memory latency.

---

### Stage 2B: Compute-Bound Optimisation Path

Apply this path only when the kernel is compute-bound.

Priority order:

1. **Remove redundant arithmetic**
   - Hoist loop-invariant computations.
   - Avoid repeated index calculations.
   - Replace repeated divisions or modulo operations where possible.

2. **Simplify expensive operations**
   - Reduce use of division, square root, transcendental functions, and complex conditionals.
   - Use approximate or fast math only when the numerical tolerance allows it.

3. **Increase instruction-level parallelism**
   - Let each thread perform independent work when possible.
   - Reduce long dependency chains.
   - Avoid serial accumulation patterns if they can be safely restructured.

4. **Use loop unrolling selectively**
   - Unroll small fixed loops when it improves scheduling.
   - Do not unroll if it causes register spilling or instruction cache pressure.

5. **Use mixed precision only when valid**
   - Use FP16, BF16, TF32, or FP8 only if the algorithm and tolerance permit.
   - Always verify numerical stability.
   - Treat mixed precision as an algorithmic change, not merely a fine-tuning step.

6. **Use Tensor Cores only for eligible computation**
   - Consider WMMA/MMA only if the operation can be expressed as matrix or tile operations.
   - Do not force Tensor Cores onto irregular routing, scatter/gather, or control-heavy logic unless the computation structure truly matches.

---

### Stage 2C: Latency-, Scheduler-, or Occupancy-Bound Optimisation Path

Apply this path when stalls, divergence, synchronisation, low eligible warps, or poor occupancy dominate.

Priority order:

1. **Reduce warp divergence**
   - Minimise branch divergence within a warp.
   - Separate divergent paths if doing so improves coherence.
   - Avoid per-thread control flow that causes most lanes to idle.

2. **Reduce synchronisation overhead**
   - Remove unnecessary `__syncthreads()`.
   - Use warp-level synchronisation when block-level synchronisation is not required.
   - Ensure synchronisation remains correct before shared memory reuse.

3. **Use warp-level primitives**
   - Use `__shfl_sync` for warp-local reductions, scans, and broadcasts.
   - Use `__ballot_sync` for warp-level predicates and compaction patterns.
   - Prefer warp primitives over shared memory when communication is warp-local.

4. **Tune block size**
   - Use block sizes that are multiples of 32.
   - Compare several reasonable block sizes rather than assuming one is optimal.
   - Avoid block sizes that produce low occupancy or excessive scheduling overhead.

5. **Balance occupancy and register pressure**
   - Do not blindly maximise occupancy.
   - High occupancy is useful only if it improves latency hiding.
   - If higher occupancy causes register spilling or less efficient per-thread work, it may hurt performance.

6. **Reduce register spilling**
   - Check register usage after each change.
   - Reduce live variable ranges.
   - Avoid excessive unrolling or large per-thread temporary arrays.

---

### Stage 2D: Launch-Overhead-Bound Optimisation Path

Apply this path only if the kernel is very small or called many times.

Priority order:

1. **Batch small work units**
   - Increase work per launch if possible.

2. **Fuse neighbouring operations only if scope permits**
   - Kernel fusion is not a default single-kernel optimisation.
   - Use fusion only when changing the surrounding CUDA/C++ call path under `csrc/` is allowed and correctness remains clear.

3. **Consider CUDA Graphs only when appropriate**
   - CUDA Graphs reduce repeated launch overhead.
   - They are usually irrelevant for one large standalone kernel.

4. **Consider persistent kernels only for suitable workloads**
   - Use persistent kernels only when scheduling overhead or repeated global memory traffic dominates.
   - Do not use persistent kernels as a default optimisation.

---

### Stage 2E: Hardware-Specific Optimisation Path

Use this path after identifying the bottleneck and target GPU.

Check hardware-specific constraints:

- compute capability;
- SM count;
- maximum resident warps per SM;
- maximum resident blocks per SM;
- register file size;
- maximum registers per thread/block;
- shared memory per block and per SM;
- L1/shared memory configuration;
- L2 cache size;
- HBM/global memory bandwidth;
- Tensor Core support;
- support for `cp.async`;
- support for TMA;
- support for WGMMA;
- support for thread-block clusters or distributed shared memory.

Apply hardware-specific features only when the kernel structure benefits from them.

Examples:

- Use `cp.async` or double buffering only for tiled global-to-shared memory movement.
- Use TMA only when the data movement pattern is sufficiently structured.
- Use WGMMA only for warp-group matrix operations.
- Use cluster-level features only when inter-block cooperation is genuinely useful.

---

### Stage 3: Iterative Optimisation Rule

For each optimisation round:

1. State the hypothesis.
2. Modify one thing.
3. Run correctness tests.
4. If correctness fails:
   - stop performance testing;
   - record the failure;
   - rollback or fix the correctness issue.
5. If correctness passes:
   - run performance tests;
   - compare against both baseline and previous successful round;
   - update the performance log;
   - update plots if performance changed meaningfully.
6. Keep the change only if:
   - correctness passes;
   - runtime improves beyond noise;
   - no serious regression appears in resource usage.
7. Otherwise:
   - rollback the code change;
   - keep the log entry.

Unless the benchmark defines a different threshold, treat changes below approximately 3% as possible noise.

---

### Stage 4: No-Progress Rule

If three consecutive optimisation rounds produce no meaningful improvement:

1. Re-profile the latest correct kernel.
2. Check whether the bottleneck classification has changed.
3. Inspect compiler output, PTX, or SASS if useful.
4. Review whether the previous attempts attacked the wrong bottleneck.
5. Search for new optimisation strategies.
6. Prioritise hardware-specific references for the actual target GPU.
7. Try a different optimisation path rather than continuing the same tactic.

When searching for new strategies, pay special attention to:

- target GPU architecture;
- CUDA compute capability;
- routing/scatter/gather optimisation patterns;
- memory coalescing for irregular access;
- warp-level compaction;
- block-level prefix/reduction patterns;
- occupancy and register-pressure trade-offs;
- architecture-specific memory movement features.

---

## Optimisation Checklist

Use this checklist according to the measured bottleneck. Do not apply every item blindly.

### A. Measurement and Correctness

- [ ] Read existing performance log.
- [ ] Identify latest correct baseline.
- [ ] Run correctness test before optimisation.
- [ ] Define or confirm numerical tolerance.
- [ ] Use warm-up before timing.
- [ ] Use stable timing method.
- [ ] Record runtime.
- [ ] Record input shape and workload configuration.
- [ ] Record GPU and CUDA environment if available.
- [ ] Run correctness test after every change.
- [ ] Use memory checking tools if illegal access is suspected.

---

### B. Bottleneck Diagnosis

- [ ] Determine whether the kernel is memory-bound.
- [ ] Determine whether the kernel is compute-bound.
- [ ] Determine whether the kernel is latency- or scheduler-bound.
- [ ] Determine whether the kernel is launch-overhead-bound.
- [ ] Check register usage.
- [ ] Check shared memory usage.
- [ ] Check occupancy.
- [ ] Check warp stall reasons if profiler data is available.
- [ ] Check global memory load/store efficiency if profiler data is available.
- [ ] Check whether the bottleneck changed after the latest optimisation.

---

### C. Memory-Bound Checklist

- [ ] Global memory loads are coalesced.
- [ ] Global memory stores are coalesced.
- [ ] Consecutive threads access consecutive addresses where possible.
- [ ] Global memory accesses are aligned where possible.
- [ ] Redundant global loads are removed.
- [ ] Redundant global stores are removed.
- [ ] Frequently reused values are kept in registers.
- [ ] Shared memory is used only when there is cross-thread reuse or access-pattern improvement.
- [ ] Shared memory bank conflicts are avoided.
- [ ] Vectorised loads/stores are used only when alignment and bounds are safe.
- [ ] Boundary checks protect all vectorised memory operations.
- [ ] Double buffering or asynchronous copy is considered only for tiled kernels.

---

### D. Compute-Bound Checklist

- [ ] Redundant arithmetic is removed.
- [ ] Loop-invariant computations are hoisted.
- [ ] Expensive division/modulo operations are reduced where possible.
- [ ] Index computation is simplified.
- [ ] Fast math is used only when accuracy permits.
- [ ] Instruction-level parallelism is improved.
- [ ] Loop unrolling is used only when it does not cause register spilling.
- [ ] Mixed precision is used only when numerical tolerance permits.
- [ ] Tensor Cores are considered only for eligible matrix/tile operations.

---

### E. Latency, Scheduler, and Occupancy Checklist

- [ ] Warp divergence is reduced.
- [ ] Long dependency chains are reduced.
- [ ] Unnecessary `__syncthreads()` calls are removed.
- [ ] Warp-level primitives are used for warp-local communication.
- [ ] Block size is tuned as a multiple of 32.
- [ ] Occupancy is sufficient for latency hiding.
- [ ] Occupancy is not maximised blindly.
- [ ] Register pressure is checked.
- [ ] Local memory spilling is avoided.
- [ ] Per-thread work is balanced against occupancy.

---

### F. Scope-Dependent Checklist

- [ ] Kernel fusion is considered only if neighbouring operations can be changed under `csrc/`.
- [ ] CUDA Graphs are considered only if launch overhead is significant.
- [ ] Persistent kernels are considered only if scheduling overhead or repeated global memory traffic dominates.
- [ ] Hardware-specific features are considered only after identifying the target GPU and bottleneck.

---

### G. Correctness Checklist

- [ ] All thread bounds are checked.
- [ ] All array accesses are in bounds.
- [ ] Vectorised accesses have safe tail handling.
- [ ] Shared memory is synchronised before reuse.
- [ ] No missing `__syncthreads()` where block-level synchronisation is required.
- [ ] No unnecessary `__syncthreads()` where warp-level synchronisation is enough.
- [ ] Data types and casts are correct.
- [ ] Integer overflow is considered in indexing.
- [ ] NaN and Inf behaviour is acceptable.
- [ ] Numerical error stays within tolerance.
- [ ] Race conditions are ruled out.
- [ ] Correctness passes before performance is measured.

---

## Required Performance Log Format

Each optimisation round in `experiments/kernel_optimization/notes/perf_log.md` should use the following structure:

```markdown
## Round N: <short title>

- Date:
- Changed file:
- Commit before change:
- Optimisation hypothesis:
- Bottleneck targeted:
- Exact change:
- Correctness result:
- Baseline runtime:
- Previous best runtime:
- New runtime:
- Speedup vs baseline:
- Speedup vs previous best:
- Resource changes:
  - registers per thread:
  - shared memory per block:
  - occupancy:
  - notable profiler metrics:
- Decision:
  - keep / rollback / investigate further
- Notes:
- Next hypothesis:
```

---

## At Each Initialization

1. Read this file: `experiments/kernel_optimization/notes/optimization_rules.md`.
2. Read the performance log: `experiments/kernel_optimization/notes/perf_log.md`.
3. Inspect the latest successful optimisation round.
4. Identify the current best known correct implementation.
5. Check whether there are uncommitted changes.
6. If no reliable baseline exists, run the baseline before editing code.
7. Continue the next optimisation round based on prior records.
8. Do not repeat failed optimisation tactics unless new evidence suggests they may now work.

---

## Summary Rule

Optimise by evidence.

The required loop is:

```text
correctness -> baseline -> profile/classify -> one change -> correctness -> performance -> log -> plot -> keep or rollback
```

Do not optimise by applying a generic checklist in order.  
Always optimise the measured bottleneck of the current kernel.