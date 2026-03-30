# Performance Log

Use this file to append one entry per optimization round.

## Template

### Round N
- Date:
- Kernel file:
- Single change made:
- Correctness check:
- Benchmark command:
- Benchmark result:
- Delta vs previous round:
- Decision:
- Commit:
- Notes:

### Round 1
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Moved candidate `subsample_noise` loads and `m_choices` subset selection in the warp-specialized kernel to the row leader, then broadcast the chosen subset to the row group.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: `avg_ms=0.07319`, `p50_ms=0.07270`, `p90_ms=0.07373`, `routes_per_s=447740296.70`
- Delta vs previous round: `+0.00274 ms` vs baseline `0.07044 ms` on `4096x128, top_k=8, bf16` (`+3.9%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Correctness held, but the change likely increased register pressure or shuffle overhead enough to outweigh the saved duplicate scalar work.

### Round 2
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Eliminated the extra full-row probability rescan after final LASER top-k selection by carrying the selected probability through the existing warp argmax reduction.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: Confirmation run reported `avg_ms=0.06920`, `p50_ms=0.06861`, `p90_ms=0.07066`, `routes_per_s=473512866.27`
- Delta vs previous round: `-0.00398 ms` vs Round 1 rejected build (`-5.4%`) and `-0.00124 ms` vs the pre-round baseline `0.07044 ms` (`-1.8%`).
- Decision: Accepted.
- Commit: `c4817a956`
- Notes: The first steady-state run after rebuild was also faster at `avg_ms=0.06989`, so the win reproduced across two measurements on `4096x128, top_k=8, bf16`.

### Round 3
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Replaced the final subset-score construction scan with a subset-driven scatter into `row_work` for the owning threads in the warp-specialized kernel.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06958`, confirmation run `avg_ms=0.06916`, `p50_ms=0.06861`, `p90_ms=0.07066`, `routes_per_s=473793300.91`
- Delta vs previous round: Mixed and effectively flat versus Round 2 `avg_ms=0.06920`; one run was `+0.55%` slower and the confirmation run was only `-0.06%` faster.
- Decision: Rejected and reverted.
- Commit: None
- Notes: The change removed comparisons but did not produce a stable throughput gain, so it was not kept.

### Round 4
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Replaced the `mask_T` baseline-membership scan with a per-thread local baseline bitmask in the warp-specialized kernel.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06888`, confirmation run `avg_ms=0.06901`, `p50_ms=0.06861`, `p90_ms=0.07066`, `routes_per_s=474847893.33`
- Delta vs previous round: `-0.00032 ms` vs accepted Round 2 `avg_ms=0.06920` on the confirmation run (`-0.28%`), with the first run at `-0.46%`.
- Decision: Accepted.
- Commit: `e97f7c4a7`
- Notes: This is a small but repeatable gain, and it keeps the rest of the control flow unchanged.

### Round 5
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Replaced the final subset-membership scan with a per-thread local subset bitmask in the warp-specialized kernel.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06569`, confirmation run `avg_ms=0.06585`, `p50_ms=0.06554`, `p90_ms=0.06656`, `routes_per_s=497589799.85`
- Delta vs previous round: `-0.00315 ms` vs accepted Round 4 `avg_ms=0.06901` on the confirmation run (`-4.6%`).
- Decision: Accepted.
- Commit: `9025e844d`
- Notes: This was the biggest win so far and materially changed the trend, so the curve is not flat yet.

### Round 6
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Specialized the `mask_T` construction so deterministic mode uses `row_probs` directly instead of first copying into `row_sel`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06637`, confirmation run `avg_ms=0.06608`, `p50_ms=0.06554`, `p90_ms=0.06656`, `routes_per_s=495893382.79`
- Delta vs previous round: `+0.00023 ms` vs accepted Round 5 `avg_ms=0.06585` on the confirmation run (`+0.34%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: This removed a small amount of work in the deterministic branch, but the duplicated control flow did not beat the simpler shared path.

### Round 7
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Removed the full-row `row_loads` preload and fetched `loads[col + ii]` only for elements that survived into the final subset score stage.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06569`, confirmation run `avg_ms=0.06694`, `p50_ms=0.06656`, `p90_ms=0.06758`, `routes_per_s=489521184.83`
- Delta vs previous round: `+0.00138 ms` vs the current confirmed baseline `0.06556 ms` (`+2.1%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Avoiding the preload increased the steady-state cost, likely because the direct `loads` access lost useful locality.

### Round 8
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Kept the `row_loads` preload but moved it down to immediately before the final subset-score pass to shorten its live range.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06579`, confirmation run `avg_ms=0.06698`, `p50_ms=0.06656`, `p90_ms=0.06758`, `routes_per_s=489221829.71`
- Delta vs previous round: `+0.00142 ms` vs the current confirmed baseline `0.06556 ms` (`+2.2%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Shortening the live range did not offset the extra scheduling disruption from moving the preload later.

### Round 9
- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Carried the winning thread-local position through candidate-selection reduction so clearing the chosen slot no longer recomputed it with integer division and modulo.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Benchmark result: First run `avg_ms=0.06607`, confirmation run `avg_ms=0.06582`, `p50_ms=0.06554`, `p90_ms=0.06656`, `routes_per_s=497822029.14`
- Delta vs previous round: `+0.00027 ms` vs the current confirmed baseline `0.06556 ms` (`+0.4%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: This removed integer arithmetic from candidate clearing, but the extra reduction state did not pay for itself.

## Current Accepted State

- Date: 2026-03-30
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Active accepted rounds: Round 2 (`c4817a956`), Round 4 (`e97f7c4a7`), Round 5 (`9025e844d`)
- Recheck command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 20 --iters 100`
- Recheck result: First run `avg_ms=0.06643`, confirmation run `avg_ms=0.06556`, `4096x128, top_k=8, bf16`
- Delta vs original baseline: `-0.00488 ms` vs `0.07044 ms` (`-6.9%`)
- Stop condition: Rounds 7 through 9 all regressed or stayed flat after confirmation, so no post-Round-5 kernel change was kept.
