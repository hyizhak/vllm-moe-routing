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

### Round 10
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Added a compile-time `USE_LOCALITY` specialization and dispatch so `locality_penalty_scale == 0.0f` skips the `locality_costs` preload/register array and final locality subtraction in the warp-specialized and generic kernels.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit,installed --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit,installed --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true` for both backends on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`, comparing pre-change and modified JIT builds on the same RTX PRO 6000 Blackwell GPU because prior logged results were measured on different hardware.
- Benchmark result: Modified long run `avg_ms=0.04880`, `p50_ms=0.04522`, `p90_ms=0.04797`; pre-change long run `avg_ms=0.04659`, `p50_ms=0.04614`, `p90_ms=0.04794`. Shorter `--warmup 20 --iters 100` runs were noisy: modified `avg_ms=0.04633` in the first run and `0.05599` in confirmation.
- Delta vs previous round: `+0.00222 ms` vs same-GPU pre-change JIT baseline on the long run (`+4.8%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Static resource usage improved for the zero-locality specialization, but the runtime did not. The extra template split and dispatch did not produce a reliable throughput win on Blackwell under the current shared-GPU conditions.

### Round 11
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Increased the warp-specialized launch geometry from `WARPS_PER_TB=4` to `WARPS_PER_TB=8`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04719`, `p50_ms=0.04720`, `p90_ms=0.04813` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00060 ms` vs same-GPU pre-change baseline `0.04659 ms` (`+1.3%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Larger CTAs reduced block count but did not improve throughput for this small routing kernel on the shared Blackwell GPU.

### Round 12
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Decreased the warp-specialized launch geometry from `WARPS_PER_TB=4` to `WARPS_PER_TB=2`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04668`, `p50_ms=0.04611`, `p90_ms=0.04784` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00009 ms` vs same-GPU pre-change baseline `0.04659 ms` (`+0.2%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: The smaller CTA geometry was effectively flat, but it did not produce a confirmed improvement.

### Round 13
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Added the second `__launch_bounds__` argument for the warp-specialized kernel: `__launch_bounds__(WARPS_PER_CTA * WARP_SIZE_PARAM, 12)`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.04397`, `p50_ms=0.04371`, `p90_ms=0.04483`; confirmation run `avg_ms=0.04421`, `p50_ms=0.04435`, `p90_ms=0.04467` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `-0.00238 ms` vs same-GPU pre-change baseline `0.04659 ms` on the confirmation run (`-5.1%`, faster); first run was `-5.6%`.
- Decision: Accepted.
- Commit: `9fac6a70d`
- Notes: This followed the required research step after three rejected rounds. NVIDIA's Blackwell tuning guide reports a 64K-register SM file and 48 max concurrent warps per SM for compute capability 12.0, and the CUDA guide documents that the second launch-bounds argument constrains registers to fit a target number of blocks per SM. On this build, the default bf16 `128`-expert specialization dropped from `REG:56` to `REG:40`, enough for the intended 12 resident 128-thread CTAs on Blackwell.

### Round 14
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Relaxed the warp-specialized launch bound from `minBlocksPerMultiprocessor=12` to `11`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04704`, `p50_ms=0.04707`, `p90_ms=0.04762` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00125 ms` vs current accepted same-GPU recheck `0.04579 ms` (`+2.7%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Loosening the launch bound gave back too much occupancy benefit; the prior `12` setting remains the best measured point.

### Round 15
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Added a uniform runtime `locality_penalty_scale != 0.0f` guard around the warp-specialized `locality_costs` preload and final locality subtraction.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1`, `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04584`, `p50_ms=0.04595`, `p90_ms=0.04688` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00004 ms` vs current accepted same-GPU recheck `0.04579 ms` (`+0.1%`, effectively flat but slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Avoiding the zero-locality global loads did not compensate for the added branch and scheduling effects under the current launch-bound regime.

### Round 16
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Changed only the `num_experts=128` warp-specialized launch from 16-byte loads to 8-byte loads.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.05066`, `p50_ms=0.04992`, `p90_ms=0.05107` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00487 ms` vs current accepted same-GPU recheck `0.04579 ms` (`+10.6%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: The lower per-thread row state did not offset the worse one-row-per-warp geometry and additional reduction width.

### Round 17
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Changed the final LASER output top-k loop from `#pragma unroll 1` to `#pragma unroll 8`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04690`, `p50_ms=0.04598`, `p90_ms=0.04794` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00111 ms` vs current accepted same-GPU recheck `0.04579 ms` (`+2.4%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: The explicit unroll increased code pressure enough to lose against the existing rolled loop under the 40-register launch-bound cap.

### Round 18
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Removed the `idx >= 0` / `expert >= 0` guards around the warp-specialized output-path count atomics, relying on the top-k and LASER candidate invariants.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.04618`, `p50_ms=0.04614`, `p90_ms=0.04707` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs previous round: `+0.00039 ms` vs current accepted same-GPU recheck `0.04579 ms` (`+0.9%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: The compiler likely already handled these guards cheaply; removing them did not improve the hot path.

### Round 19
- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Changed `WARPS_PER_TB` from 4 to 3 in the warp-specialized launcher.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1` and `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 0 --iters 1 --random-mode` both reported `ids_match=true`, `counts_match=true`, `weights_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.04553`, `p50_ms=0.04550`, `p90_ms=0.04637`; confirmation run `avg_ms=0.04473`, `p50_ms=0.04448`, `p90_ms=0.04554` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`. A back-to-back accepted 4-warp baseline run then measured `avg_ms=0.04463`, `p50_ms=0.04445`, `p90_ms=0.04496`.
- Delta vs previous round: `+0.00011 ms` vs the back-to-back accepted baseline on confirmation (`+0.2%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: The 3-warp geometry was competitive but did not beat a same-session accepted-baseline recheck.

## Current Accepted State

- Date: 2026-05-13
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Active accepted rounds: Round 2 (`c4817a956`), Round 4 (`e97f7c4a7`), Round 5 (`9025e844d`), Round 13
- Recheck command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Recheck result: First run `avg_ms=0.04397`, confirmation run `avg_ms=0.04421`, `4096x128, top_k=8, bf16` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`
- Delta vs same-GPU pre-Round-13 baseline: `-0.00238 ms` vs `0.04659 ms` (`-5.1%`)
- Stop condition: Round 13 produced a significant same-GPU improvement and is the current accepted state.
