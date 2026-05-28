# Kernel Optimization Performance Log

Fresh log started on 2026-05-28.

## Baseline
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Description: Current working-tree kernel before the first optimization in this log.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit` and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode` both reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.046453568`, `p50_ms=0.046560001`, `p90_ms=0.047680002`, `routes_per_s=705392530.65` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Notes: This baseline uses the fresh `experiments/kernel_optimization/run.py` evaluator with a torch reference ground truth.

## Rounds

### Round 1
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Removed the warp-specialized `row_locality_costs` preload and loaded locality costs only for experts that survived into final subset scoring.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --force-rebuild`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.047555168`, `p50_ms=0.047072001`, `p90_ms=0.048512001`, `routes_per_s=689052342.82` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs baseline: `+0.001101600 ms` (`+2.4%`, slower) versus baseline `avg_ms=0.046453568`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: Direct subset-only locality reads reduced redundant global loads on paper, but it lost to the existing full-row preload, likely due less favorable scheduling/cache behavior in the final scoring path.

### Round 2
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Narrowed the warp-specialized local `baseline_idx` and `candidate_idx` arrays from `int` to `int16_t`, since that path only handles expert counts up to 576.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.045423552`, `p50_ms=0.045375999`, `p90_ms=0.046688002`, `routes_per_s=721387880.13`; confirmation run `avg_ms=0.044864160`, `p50_ms=0.044640001`, `p90_ms=0.046048000`, `routes_per_s=730382555.06` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs baseline: Confirmation `-0.001589408 ms` (`-3.4%`, faster) versus baseline `avg_ms=0.046453568`; first run was `-0.001030016 ms` (`-2.2%`, faster).
- Decision: Accepted.
- Commit: This commit.
- Notes: `cuobjdump --dump-resource-usage` showed the default bf16/int32 128-expert warp-specialized instantiation at `REG:40 STACK:272`, down from the baseline `REG:40 STACK:320`.
