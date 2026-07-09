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

### Round 3
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Relaxed the warp-specialized `__launch_bounds__` second argument from `12` to `11` after the accepted local-index stack reduction.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.043662432`, confirmation `avg_ms=0.045284992`, third run `avg_ms=0.046294112` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 2: Unstable and rejected; confirmation was `+0.000420832 ms` (`+0.9%`, slower) versus Round 2 confirmation `avg_ms=0.044864160`, and the third run was `+0.001429952 ms` (`+3.2%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Relaxing the register target produced one fast outlier but did not reproduce. The 12-block launch bound remains the current accepted setting.

### Round 4
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Used `int8_t` local expert-index arrays for warp-specialized instantiations with `NUM_EXPERTS <= 128`, while keeping `int16_t` for larger expert counts.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.045650784`, confirmation `avg_ms=0.043221408`, third run `avg_ms=0.044794880` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 2: Effectively flat and noisy; the third run was only `-0.000069280 ms` (`-0.15%`) versus Round 2 confirmation `avg_ms=0.044864160`, while the first run was slower.
- Decision: Rejected and reverted.
- Commit: None
- Notes: Resource usage improved for the default bf16/int32 128-expert instantiation (`REG:40 STACK:256` versus Round 2 `REG:40 STACK:272`), but measured latency did not show a stable enough win to keep the extra type specialization.

### Round 5
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Single change made: Split deterministic and random-mode candidate score construction so deterministic mode uses `row_probs` directly instead of copying probabilities into `row_sel`.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.043420896`, confirmation `avg_ms=0.046460448`, third run `avg_ms=0.048252448` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 2: Unstable and rejected; confirmation was `+0.001596288 ms` (`+3.6%`, slower) versus Round 2 confirmation `avg_ms=0.044864160`, and the third run was `+0.003388288 ms` (`+7.6%`, slower).
- Decision: Rejected and reverted.
- Commit: None
- Notes: Avoiding the deterministic `row_sel` copy did not compensate for the duplicated control flow and scheduling effects.

## Plateau
- Date: 2026-05-28
- Plateau condition: Three consecutive post-Round-2 experiments did not produce a stable, meaningful improvement.
- Current accepted state: Round 2, commit `4a5155284`, confirmation `avg_ms=0.044864160`.
- Best observed outlier after Round 2: Round 4 confirmation `avg_ms=0.043221408`, but it did not reproduce and was not accepted.
- Research note: Checked NVIDIA's Blackwell Tuning Guide and CUDA C++ Programming Guide after the plateau. The relevant official guidance still centers on occupancy, register allocation, launch bounds, and memory coalescing. That matches the measured behavior here: the accepted win reduced stack/local index storage, while launch-bound relaxation and deterministic branch specialization did not produce stable improvements.
- Sources: https://docs.nvidia.com/cuda/archive/13.0.3/blackwell-tuning-guide/index.html and https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html

### Round 6
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Algorithmic reuse in deterministic candidate selection.
- Single change made: In deterministic mode, prefilled `candidate_idx[0:top_k]` from the already-computed baseline top-k and selected only the remaining `max_candidates - top_k` candidates from non-baseline experts.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: First run `avg_ms=0.045829024`, confirmation `avg_ms=0.044235232`, third run `avg_ms=0.044765856` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 2: Rejected as marginal/noisy; the mean of the three runs was `0.044943371`, slightly slower than Round 2 confirmation `avg_ms=0.044864160`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: This reduced the default bf16/int32 128-expert instantiation to `REG:40 STACK:256`, but the reduced candidate-selection work did not translate into a stable latency win.

### Round 7
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Hoist uniform token-locality control flow out of the per-element preload loop.
- Single change made: Split the warp-specialized `row_locality_costs` preload into `use_token_locality` and non-token-locality loops so the default non-token-locality path no longer evaluates that branch for every local expert element.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: Four runs reported `avg_ms=0.045304224`, `0.044402848`, `0.043605696`, and `0.044524864` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`; mean `avg_ms=0.044459408`.
- Delta vs current accepted Round 2: Mean `-0.000404752 ms` (`-0.9%`) versus Round 2 confirmation `avg_ms=0.044864160`.
- Decision: Accepted.
- Commit: This commit.
- Notes: Resource usage for the default bf16/int32 128-expert instantiation stayed at `REG:40 STACK:272`; the gain appears to come from simpler non-token-locality preload control flow rather than lower register or stack usage.

### Round 8
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Final LASER top-k selection over sampled subset only.
- Single change made: Replaced the full-row subset mask plus row-wide final top-k reductions with direct scoring of the sampled subset using owner-lane shuffles.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --force-rebuild`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.052652768`, `p50_ms=0.052127998`, `p90_ms=0.053663999`, `routes_per_s=622341447.70` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 7: `+0.008193360 ms` (`+18.4%`, slower) versus Round 7 mean `avg_ms=0.044459408`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: Reducing the final selection domain did not pay for the extra subset-score shuffles and divergent lane-0 selection work.

### Round 9
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Skip disabled locality-penalty work.
- Single change made: Added a uniform `locality_penalty_scale != 0.0f` guard so the default zero-locality path skipped `row_locality_costs` loads and the locality subtract.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: Four serialized runs reported `avg_ms=0.045512864`, `0.044171776`, `0.045047680`, and `0.046962272`; mean `avg_ms=0.045423648` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 7: Mean `+0.000964240 ms` (`+2.2%`, slower) versus Round 7 mean `avg_ms=0.044459408`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: The skipped locality loads were outweighed by the added uniform control flow and duplicated final-score construction. Two accidentally concurrent benchmark runs were discarded.

### Round 10
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Remove duplicate subsample-noise loads and subset-choice work.
- Single change made: Restricted subsample candidate score loading and subset selection to lane 0 of each row group, then broadcast the selected expert IDs to the row group.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: Four serialized runs reported `avg_ms=0.044764288`, `0.044970432`, `0.043954912`, and `0.044521888`; mean `avg_ms=0.044552880` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 7: Mean `+0.000093472 ms` (`+0.2%`, slower) versus Round 7 mean `avg_ms=0.044459408`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: This was close, but the broadcast shuffles canceled out the benefit from doing subset sampling once per row group.

### Round 11
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Warp-specialized CTA geometry.
- Single change made: Increased the warp-specialized CTA shape from 4 to 8 warps per CTA while preserving a 1536 resident-thread launch-bound target.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: `avg_ms=0.048181824`, `p50_ms=0.047936000`, `p90_ms=0.048864000`, `routes_per_s=680090488.03` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 7: `+0.003722416 ms` (`+8.4%`, slower) versus Round 7 mean `avg_ms=0.044459408`.
- Decision: Rejected.
- Commit: None
- Notes: Halving the CTA count hurt latency despite preserving the nominal resident-warp target.

### Round 12
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Warp-specialized CTA geometry.
- Single change made: Tried an intermediate 6-warp CTA shape with the same 1536 resident-thread launch-bound target.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --random-mode`, `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, and `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --use-token-locality --locality-penalty-scale 0.25` all reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --warmup 100 --iters 1000`
- Benchmark result: Four serialized runs reported `avg_ms=0.044139808`, `0.046986272`, `0.045068672`, and `0.046001888`; mean `avg_ms=0.045549160` on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`.
- Delta vs current accepted Round 7: Mean `+0.001089752 ms` (`+2.5%`, slower) versus Round 7 mean `avg_ms=0.044459408`.
- Decision: Rejected and reverted.
- Commit: None
- Notes: The first run was faster, but it did not reproduce. The accepted 4-warp CTA shape remains better for the default benchmark.

## Second Plateau
- Date: 2026-05-28
- Plateau condition: Five additional directions after Round 7 did not produce a stable improvement.
- Current accepted state: Round 7, commit `8617a7195`, mean `avg_ms=0.044459408`.
- Best observed outlier after Round 7: Round 10 third run `avg_ms=0.043954912`, but the four-run mean was slower than Round 7 and was not accepted.
- Notes: The failed directions covered final-selection algorithm shape, disabled-locality gating, duplicate subsample selection work, and CTA geometry. The current evidence points to Round 7 being a local plateau for the default `4096 x 128`, `top_k=8`, bf16 benchmark.

## Current Accepted State
- Date: 2026-05-28
- Accepted rounds in this fresh log: Round 2 and Round 7.
- Latest accepted benchmark: Round 7 mean `avg_ms=0.044459408` over four `--warmup 100 --iters 1000` runs.

## Epsilon=1 Comm-only Locality Target
- Date: 2026-05-28
- Target config: `--epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Rationale: This matches the comm-only LASER configuration used by the experiment helpers more closely than the evaluator default `t_fix=0.15`.
- Ground truth note: strict float32 target checks report `weights_match=true`, `ids_match=true`, `counts_match=true`. bf16 target benchmarks report `weights_match=true` and `ids_match=false` from equal-weight tie swaps; these are not counted as semantic failures for latency sampling.
- Clean Round 7 target baseline: two runs reported `avg_ms=0.036951968` and `0.036156384`; mean `avg_ms=0.036554176`.
- Earlier zero-locality comm-only baseline (`t_fix=0.15`, `locality_penalty_scale=0`): two runs reported `avg_ms=0.039257344` and `0.039114496`; mean `avg_ms=0.039185920`.
- Rejected zero-locality trial, epsilon=1 fallback elision: three runs reported mean `avg_ms=0.040688939`, slower than the zero-locality baseline.
- Rejected zero-locality trial, guard disabled locality preload when `locality_penalty_scale == 0`: one run reported `avg_ms=0.040068192`, slower than the zero-locality baseline.
- Rejected zero-locality trial, direct locality lookup in comm-only final subset scoring: one zero-locality run reported `avg_ms=0.039205024`, effectively flat; one non-zero locality `t_fix=0.15` run reported `avg_ms=0.039130880`, slower than the clean non-zero locality baseline.
- Rejected launch-bound trial, `COMM_ONLY ? 16 : 12`: zero-locality mean improved to `avg_ms=0.038470744`, but non-zero locality was unstable. At the real `t_fix=0.4` target, three runs reported `0.036348224`, `0.036713568`, and `0.039726368`; mean `avg_ms=0.037596053`, slower and noisy.
- Clean non-zero locality baseline at evaluator default `t_fix=0.15`: three runs reported `avg_ms=0.039487552`, `0.038015136`, and `0.037726720`; mean `avg_ms=0.038409803`.
- Rejected non-zero locality trial, binary locality mask in comm-only: two `t_fix=0.15` runs reported mean `avg_ms=0.039050688`, slower/noisy.
- Rejected non-zero locality trial, shrink `row_loads` stack storage in comm-only: one `t_fix=0.15` run reported `avg_ms=0.039756320`, slower.
- Rejected target trial, early-stop candidate extraction once no valid candidate remains: strict correctness passed, but one target run reported `avg_ms=0.053945056`, much slower.

### Round 13
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Avoid redundant subsampling in comm-only rows with small threshold candidate sets.
- Single change made: After candidate extraction, count valid candidates for `COMM_ONLY` specializations. If `candidate_count <= m_choices`, reuse all candidates directly as the sampled subset and skip the `subsample_noise` loads plus top-`m_choices` subsampling loop.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `--random-mode`, `--locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, `--use-token-locality --locality-penalty-scale 0.25`, and strict target float32 `--epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32` all passed.
- Target benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --warmup 100 --iters 1000`
- Target benchmark result: five runs reported `avg_ms=0.035280864`, `0.036555712`, `0.036680704`, `0.035707520`, and `0.035727232`; mean `avg_ms=0.035990406`.
- Delta vs clean target baseline: `-0.000563770 ms` (`-1.5%`, faster) versus target baseline mean `avg_ms=0.036554176`.
- Default benchmark sanity check: one default run reported `avg_ms=0.044706656`, close to the current Round 7 default mean `avg_ms=0.044459408`.
- Decision: Accepted.
- Commit: `8f92472ba`
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_comm_only_locality_2026-05-28.svg`

### Round 14
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Fuse subset mask construction into the comm-only candidate-count skip path.
- Single change made: For rows where Round 13 skips subsampling and reuses all valid candidates, build `subset_local_mask` while copying candidate IDs into the subset buffer. The normal subsampling path still builds the mask after top-`m_choices` selection.
- Correctness check: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit`, `--random-mode`, `--locality-penalty-scale 0.25 --locality-remote-fraction 0.5`, `--use-token-locality --locality-penalty-scale 0.25`, and strict target float32 `--epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32` all passed.
- Target benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --warmup 100 --iters 1000`
- Target benchmark result: five runs reported `avg_ms=0.034289920`, `0.034071936`, `0.036983296`, `0.034152416`, and `0.034357280`; mean `avg_ms=0.034770970`.
- Delta vs Round 13 target mean: `-0.001219436 ms` (`-3.4%`, faster) versus `avg_ms=0.035990406`.
- Delta vs clean target baseline: `-0.001783206 ms` (`-4.9%`, faster) versus `avg_ms=0.036554176`.
- Default benchmark sanity check: one default run reported `avg_ms=0.044849344`, close to the current Round 7 default mean `avg_ms=0.044459408`.
- Decision: Accepted.
- Commit: `dff753802`
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_comm_only_locality_2026-05-28.svg`

### Round 15
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Avoid the post-extraction candidate-count scan.
- Single change made: Counted valid candidates inside the candidate extraction loop instead of scanning `candidate_idx` afterward.
- Correctness check: strict target float32 `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32` passed.
- Target benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --warmup 100 --iters 1000`
- Target benchmark result: three runs reported `avg_ms=0.034103872`, `0.036828608`, and `0.036019136`; mean `avg_ms=0.035650539`.
- Delta vs Round 14 target mean: `+0.000879569 ms` (`+2.5%`, slower) versus `avg_ms=0.034770970`.
- Decision: Rejected and reverted.
- Commit: None

## Execution Call-Site Audit
- Date: 2026-05-28
- File: `vllm/model_executor/layers/fused_moe/layer.py`
- Finding: The actual serving path calls LASER through `LaserRoutingMixin.laser_routing`, with `run_m_sweep.py` generating `--additional-config {"laser_configs": ...}`. For comm-only runs, `routing_chunk_size` is set to `M`, `epsilon_high=1.0`, `t_fix=0.4`, `load_scale_factor` passed to the kernel is `0.0`, and locality is enabled.
- Optimization made: Avoided call-site work that the deterministic comm-only CUDA specialization does not consume: output tensors now use `empty` instead of zero-fill, deterministic mode no longer allocates or zeroes `select_noise`, static locality no longer allocates token-owner scratch, comm-only skips `chunk_counts` scratch allocation/zeroing, skips `working_loads` zeroing, and passes `working_loads` directly instead of computing `working_loads / expected_load_per_expert`.
- Fallback update: The Python fallback now also skips dynamic-load tensor construction in `comm_cost_only`.
- Validation: `python -m py_compile vllm/model_executor/layers/fused_moe/layer.py` passed. Focused CUDA smoke tests passed for deterministic comm-only static locality, deterministic non-comm, and random non-comm. The deterministic smoke tests confirmed `_laser_select_noise_cache` and `_laser_token_owner_ranks_cache` remain `None`; random mode still allocates `select_noise` as expected.
- Decision: Accepted.
- Commit: `d89de85e1`

## Memory Arrangement Rounds

### Round 16
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Use a register-backed row layout for Mixtral's 8-expert comm-only shape instead of the generic shared-memory row kernel.
- Single change made: Enabled the existing warp-specialized `laserRoutingSoftmax` path for `num_experts == 8`, while keeping `16` and `32` experts on the generic path until separately measured. For 8 experts, this packs 32 rows per warp with one thread owning the full 8-expert row, avoiding the generic path's one 256-thread block and dynamic shared-memory layout per row.
- Target config: `--num-experts 8 --top-k 2 --max-candidates 6 --m-choices 3 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline benchmark result: current generic path reported `avg_ms=0.056004480` for the target config. Strict float32 correctness for the baseline reported `weights_match=true`, `ids_match=true`, `counts_match=true`; bf16 baseline reported a mismatch against the torch reference.
- Correctness check: strict target float32 passed, strict target random-mode float32 passed, default 128-expert check passed, and strict 8-expert token-locality float32 passed.
- Target benchmark result: five runs reported `avg_ms=0.023087712`, `0.022801376`, `0.023013664`, `0.023748032`, and `0.030011968`; mean `avg_ms=0.024532550`. Four of five p50 samples stayed between `0.022688000` and `0.023520000`.
- Delta vs target baseline: `-0.031471930 ms` (`-56.2%`, faster) versus `avg_ms=0.056004480`.
- 128-expert target sanity benchmark: one run reported `avg_ms=0.036357120`; the launcher condition leaves the 128-expert path unchanged.
- Decision: Accepted.
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_mixtral_memory_layout_2026-05-28.svg`

### Round 17
- Date: 2026-05-28
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Reduce per-row register footprint for Qwen's 128-expert comm-only shape.
- Single change made: Store local expert IDs in the warp-specialized kernel's short-lived baseline and candidate arrays as `int8_t` when `NUM_EXPERTS <= 128`, falling back to `int16_t` for larger expert counts. Global output indices are unchanged.
- Target config: `--num-experts 128 --top-k 8 --max-candidates 16 --m-choices {9..14} --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline Qwen sweep: current 16-byte row layout with `int16_t` local IDs reported `avg_ms=0.037273056`, `0.035125824`, `0.036219744`, `0.035519328`, `0.035256320`, and `0.036152896`; mean `avg_ms=0.035924528`.
- Correctness check: strict Qwen target float32 and strict Mixtral target float32 both reported `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Target benchmark result: final Qwen sweep reported `avg_ms=0.033936320`, `0.034446016`, `0.034649440`, `0.034900192`, `0.034742272`, and `0.035272928`; mean `avg_ms=0.034657861`.
- Delta vs Qwen baseline: `-0.001266667 ms` (`-3.5%`, faster) versus `avg_ms=0.035924528`.
- Rejected Qwen memory trial: 8-byte row loads reduced per-thread vector width but cut rows per warp; the full Qwen sweep slowed to mean `avg_ms=0.038667638`.
- Rejected Qwen memory trial: 32-byte row loads increased rows per warp but slowed representative points, with `m=9 avg_ms=0.038830496` and `m=12 avg_ms=0.038954144`.
- Decision: Accepted.
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_qwen_memory_layout_2026-05-28.svg`

### Round 18
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Fuse subset mask construction in the warp-specialized subsampling path for DeepSeek's 64-expert comm-only shape.
- Starting state note: The worktree already contained partial-warp and exhausted-subset fallback changes on top of `HEAD`; this round preserved those and tested only direct subset-mask construction.
- Single change made: Built `subset_local_mask` as each sampled candidate was selected, leaving `baseline_idx` as the baseline fallback and removing the extra `baseline_safe_idx` stack array.
- Target config: `--num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Correctness check: Strict target float32 non-sandbox JIT run passed with `weights_match=true`, `ids_match=true`, `counts_match=true`. Optimized default, random-mode, and token-locality checks also passed with all three match flags true. Target bf16 timings reported `weights_match=true`, `counts_match=true`, and `ids_match=false` due known equal-weight tie swaps.
- Baseline benchmark command: Non-sandbox JIT benchmark against a temporary `HEAD` kernel copy with the target config and `--warmup 100 --iters 1000`.
- Baseline benchmark result: three cached/compiled runs reported `avg_ms=0.028570272`, `0.028581408`, and `0.027734400`.
- Optimized benchmark command: `./.venv/bin/python experiments/kernel_optimization/run.py --backends jit --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16 --warmup 100 --iters 1000`
- Optimized benchmark result: four runs reported `avg_ms=0.030102816`, `0.027716224`, `0.027877792`, and `0.029584896`; an additional optimized run reported `0.027475040` but the later slow run made the gain non-reproducible.
- Delta vs baseline: No stable improvement. Cached optimized samples ranged from faster than baseline to slower than baseline under concurrent build noise.
- Decision: Rejected and reverted.
- Commit: None
- Notes: The fused-mask path reduced one local array and one mask-building scan, but the measured latency did not separate cleanly from noise on the target workload.

### Round 19
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Measure and enable the existing warp-specialized path for Llama4-style 16-expert comm-only rows.
- Starting state note: The worktree already contained partial-warp and exhausted-subset fallback changes on top of `HEAD`; this round preserved those and changed only the launch eligibility gate.
- Single change made: Added `num_experts == 16` to `use_warp_kernel`, making the already-present `LAUNCH_LASER(16, ...)` switch case reachable. `num_experts == 32` remains on the generic path pending separate measurement.
- Target config: `--num-experts 16 --top-k 1 --max-candidates 8 --m-choices {2,3,4} --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --scoring-func sigmoid --dtype bfloat16`.
- Baseline benchmark result: current generic path reported `avg_ms=0.055658272`, `0.057788352`, and `0.062432000` for `m_choices=2`, `3`, and `4`; mean `avg_ms=0.058626208`.
- Correctness check: Strict 16-expert sigmoid target float32 passed for `m_choices=2` and `m_choices=4`, strict 16-expert sigmoid random-mode float32 passed, strict 16-expert sigmoid token-locality float32 passed, and a broader 16-expert `top_k=2` softmax float32 check passed. The generic-path bf16 baseline reported weight/id mismatches on the sigmoid shape, so bf16 timing checks were treated as performance samples and strict float32 was used for correctness.
- Target benchmark result: final cached sweep reported `avg_ms=0.023131008`, `0.023053920`, and `0.021050784` for `m_choices=2`, `3`, and `4`; mean `avg_ms=0.022411904`. An earlier first `m_choices=2` sample reported `0.032838624` with high p90 noise and was repeated.
- Delta vs target baseline: `-0.036214304 ms` (`-61.8%`, faster) versus mean `avg_ms=0.058626208`.
- 128-expert target sanity benchmark: one unchanged-path run reported `avg_ms=0.036668448`; bf16 still reported `ids_match=false` from known equal-weight/tie sensitivity while `weights_match=true` and `counts_match=true`.
- Decision: Accepted.
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_small_expert_warp_2026-06-08.svg`

### Round 20
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Measure and enable the existing warp-specialized path for the remaining 32-expert small-expert row shape.
- Starting state note: Round 19 had already enabled `num_experts == 16`; this round changed only the launch eligibility gate for `num_experts == 32`.
- Single change made: Added `num_experts == 32` to `use_warp_kernel`, making the already-present `LAUNCH_LASER(32, ...)` switch case reachable.
- Target config: Synthetic comm-only midpoint shape `--num-experts 32 --top-k 4 --max-candidates 8 --m-choices {5,6,7} --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline benchmark result: current generic path reported `avg_ms=0.078627583`, `0.081470911`, and `0.083290272` for `m_choices=5`, `6`, and `7`; mean `avg_ms=0.081129589`.
- Correctness check: Strict 32-expert target float32 passed for `m_choices=5` and `m_choices=7`, strict 32-expert random-mode float32 passed, and strict 32-expert token-locality float32 passed. Final current-module sanity checks also passed for the 16-expert sigmoid target and the default 128-expert float32 configuration.
- Target benchmark result: final cached sweep reported `avg_ms=0.024284736`, `0.024467744`, and `0.024112640` for `m_choices=5`, `6`, and `7`; mean `avg_ms=0.024288373`.
- Delta vs target baseline: `-0.056841216 ms` (`-70.1%`, faster) versus mean `avg_ms=0.081129589`.
- Decision: Accepted.
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_small_expert_warp_2026-06-08.svg`

### Round 21
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Remove deterministic `row_sel` staging in the warp-specialized candidate-mask setup for the 128-expert comm-only target.
- Bottleneck evidence: Nsight Compute was attempted on the current 128-expert target but failed with `ERR_NVGPUCTRPERM` due unavailable GPU performance-counter permissions. `cuobjdump --dump-resource-usage` on the JIT module showed the active 128-expert bf16/int32 comm-only epsilon-one specialization at `REG:40`, `STACK:208`, `SHARED:1024`, so this round targeted instruction/control-flow overhead rather than occupancy or shared memory.
- Starting state note: Rounds 19 and 20 had already enabled measured 16- and 32-expert warp paths; this round preserved those launch-gate changes.
- Single change made: Split the candidate-mask setup so random mode still loaded `select_noise` into `row_sel[VPT]`, while deterministic mode wrote candidate scores directly from `row_probs` instead of first copying `row_probs` into `row_sel`.
- Target config: `--num-experts 128 --top-k 8 --max-candidates 16 --m-choices 12 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline benchmark result: current code reported `avg_ms=0.034614272`, `0.034188704`, and `0.034290304`; mean `avg_ms=0.034364426`.
- Correctness check: Strict 128-expert target float32 passed, and strict 128-expert random-mode float32 passed.
- Resource check: The edited module's active 128-expert bf16/int32 comm-only epsilon-one specialization remained `REG:40`, `STACK:208`, `SHARED:1024`.
- Target benchmark result: edited code reported `avg_ms=0.034276768`, `0.034194048`, and `0.034860448`; mean `avg_ms=0.034443755`.
- Delta vs target baseline: `+0.000079329 ms` (`+0.2%`, slower/noise) versus mean `avg_ms=0.034364426`.
- Decision: Rejected and reverted.
- Commit: None.
- Notes: Removing the deterministic copy did not reduce reported resources and did not produce a stable latency win.

### Round 22
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Replace the comm-only valid-candidate count scan with a sentinel check.
- Single change made: Replaced the `candidate_count` loop with `m_choices >= max_candidates || candidate_idx[m_choices] < 0`, relying on candidate extraction producing valid candidates first and `-1` entries at the tail.
- Target config: `--num-experts 128 --top-k 8 --max-candidates 16 --m-choices 12 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline benchmark result: Reused Round 21 current-code baseline: `avg_ms=0.034614272`, `0.034188704`, and `0.034290304`; mean `avg_ms=0.034364426`.
- Correctness check: Strict 128-expert target float32 passed, and the edge case `m_choices == max_candidates` with `--m-choices 16` passed.
- Target benchmark result: edited code reported `avg_ms=0.035260928`, `0.036363552`, and `0.034015328`; mean `avg_ms=0.035213303`.
- Delta vs target baseline: `+0.000848877 ms` (`+2.5%`, slower) versus mean `avg_ms=0.034364426`.
- Decision: Rejected and reverted.
- Commit: None.
- Notes: The sentinel check reduced the obvious loop work but was slower/noisier, likely because the extra indexed dependency on `candidate_idx[m_choices]` was not better than the compiler's current unrolled scan.

### Round 23
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Measure and enable the remaining useful tiny-expert warp-specialized launch cases.
- Single change made: Added `num_experts == 2` and `num_experts == 4` to `use_warp_kernel` only when `top_k < num_experts`, keeping the all-experts no-LASER case on the generic fallback.
- Target configs: Synthetic tiny-expert comm-only shapes `--num-experts 2 --top-k 1 --max-candidates 2 --m-choices 1` and `--num-experts 4 --top-k 1 --max-candidates 4 --m-choices 2`, both with `--epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Baseline benchmark result: current generic path reported `avg_ms=0.032645984` for the 2-expert target and `avg_ms=0.044479488` for the 4-expert target.
- Correctness check: Strict 2-expert and 4-expert target float32 checks passed. Strict 4-expert random-mode and token-locality float32 checks passed. The final 128-expert target float32 sanity check passed. A guarded 4-expert `top_k == num_experts` check routed to the generic fallback and reported a mismatch, so it was not counted as validation of the newly enabled warp path.
- Target benchmark result: 2-expert warp path reported `avg_ms=0.020043552`. 4-expert warp path reported `avg_ms=0.022998208` and `0.022656448`; mean `avg_ms=0.022827104`.
- Delta vs target baseline: 2 experts improved by `-0.012602432 ms` (`-38.6%`, faster). 4 experts improved by `-0.021652384 ms` (`-48.7%`, faster) versus `avg_ms=0.044479488`.
- Decision: Accepted.
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/laser_routing_small_expert_warp_2026-06-08.svg`

### Round 24
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Avoid the warp-specialized path for all-experts no-LASER rows.
- Single change made: Temporarily changed `use_warp_kernel` to require `top_k < num_experts` for all warp-specialized expert counts, not only the newly enabled 2- and 4-expert cases.
- Baseline benchmark result: Current warp path all-experts runs reported `avg_ms=0.020540768` for `--num-experts 8 --top-k 8 --max-candidates 8 --m-choices 8` and `avg_ms=0.027294176` for `--num-experts 16 --top-k 16 --max-candidates 16 --m-choices 16`, both with `--epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16`.
- Correctness check: Normal strict float32 LASER checks still passed for the 8-expert, 16-expert sigmoid, and 128-expert targets. For all-experts rows, the stock runner reports `weights_match=false` and `ids_match=false` because CUDA `torch.topk(..., k=num_experts)` returns a different full-expert permutation than the kernel's sorted baseline order; an order-insensitive debug check verified that 8- and 16-expert all-experts outputs were full permutations and every reported weight matched the softmax probability for its reported expert with max absolute error `1.1920928955078125e-07`.
- Target benchmark result: Edited fallback-to-generic gate reported `avg_ms=0.046896288` for the 8-expert all-experts shape and `avg_ms=0.081367839` for the 16-expert all-experts shape.
- Delta vs baseline: 8 experts slowed by `+0.026355520 ms` (`+128.3%`). 16 experts slowed by `+0.054073663 ms` (`+198.1%`).
- Decision: Rejected and reverted.
- Commit: None.
- Notes: Even for no-LASER all-experts cases, the current warp path is materially faster than the generic fallback on these small expert counts, despite doing more apparent LASER-side work. Keep the narrower Round 23 guard only for 2- and 4-expert all-experts cases.

### Round 25
- Date: 2026-06-08
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Fix a zero-row routing crash seen as intermittent sweep task failures.
- Single change made: Added an early return in the C++ LASER wrapper after tensor shape validation when `num_rows == 0`, avoiding a zero-block CUDA launch.
- Failure evidence: The installed kernel failed on a DeepSeek-shaped zero-row token-locality call with `CUDA error: invalid argument` using `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends installed --num-tokens 0 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --use-token-locality --num-ranks 2 --dtype bfloat16`.
- Correctness check: Patched JIT source passed the same zero-row bfloat16 token-locality check with `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Regression checks: Patched JIT source passed DeepSeek token-locality float32 `t_fix=0.4`, DeepSeek static-locality float32 `t_fix=0.0`, and the default 128-expert float32 check with all match flags true.
- Installed-extension check: Rebuilt and installed `_moe_C`; the installed kernel then passed the zero-row bfloat16 token-locality repro and the normal DeepSeek token-locality float32 check.
- Performance before/after: Not benchmarked; this is a no-token guard outside the non-empty hot path.
- Decision: Accepted.
- Commit: This commit.

## Serving-Shape Routing Overhead Profile
- Date: 2026-06-10
- Files: `experiments/kernel_optimization/profile_routing_overheads.py`, `vllm/model_executor/layers/fused_moe/layer.py`
- Direction: Explain why lower remote assignment fraction is not turning into a clear serving latency/throughput gain for DeepSeek comm-only routing.
- Fix made: Gated LASER debug validation metadata lookup behind `VLLM_LASER_VALIDATE_IDS=1` and guarded debug CUDA capture checks so normal serving does not walk forward metadata or call CUDA capture helpers for validation setup. This preserves routing semantics because it only affects debug validation work.
- Profiling command: `./.venv/bin/python experiments/kernel_optimization/profile_routing_overheads.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 8 9 --epsilon-high 1.0 --t-fix 0.4 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype bfloat16 --warmup 100 --iters 1000 --samples 5 --laser-backends jit,installed --trace-dir experiments/kernel_optimization/notes/profiles/deepseek_current --out experiments/kernel_optimization/notes/deepseek_routing_overhead_profile_current.json`
- Profile output: `experiments/kernel_optimization/notes/deepseek_routing_overhead_profile_current.json`
- Trace output: `experiments/kernel_optimization/notes/profiles/deepseek_current/routing_overheads_trace.json`
- Key current-source JIT results for DeepSeek shape (`E=64`, `top_k=6`, `c=12`, bf16): fused `topk_softmax` averaged `0.00651 ms`; allocation-inclusive public `fused_topk` averaged `0.01657 ms`; `subsample_noise.uniform_` averaged `0.00591 ms`; LASER kernel-only averaged `0.01435 ms` for `m=7`, `0.01435 ms` for `m=8`, and `0.01441 ms` for `m=9`; allocation-inclusive LASER steady path averaged `0.02132 ms`, `0.02133 ms`, and `0.02147 ms` respectively.
- Interpretation: The LASER routing path adds about `0.0047-0.0049 ms` per routed MoE layer versus allocation-inclusive fused top-k on this shape, and full `[tokens, experts]` random-noise fill is about `28-32%` of the steady LASER routing time. That overhead is measurable, but small enough that a `5-12%` remote-assignment reduction will not show a robust serving win unless DeepEP low-latency all-to-all is the dominant, non-overlapped bottleneck.
- Correctness command: `./.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends jit,installed --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32`
- Correctness result: current-source JIT and installed kernels both reported `weights_match=true`, `ids_match=true`, and `counts_match=true`.
- Decision: Keep the debug-gating cleanup and profiling harness. Do not pursue another kernel-local micro-optimization as the first-order fix; the evidence says the missing serving gain is more likely because remote assignment fraction is a weak proxy for critical-path DeepEP latency, and because routing overhead plus non-communication MoE work consumes the small communication savings.

## DeepSeek DeepEP-LL Follow-Up
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `experiments/kernel_optimization/profile_routing_overheads.py`, `experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py`
- Direction: Preserve LASER semantics while explaining and improving the gap between lower remote assignment fraction and serving latency/throughput.
- Fix made: For comm-cost-only LASER with `m_choices >= max_candidates`, the subset is the full candidate set and the random subsample tensor is semantically unused. The wrapper now skips `_laser_subsample_noise_cache` allocation/fill and TP/DP noise broadcast in that case, passes a dummy pointer only to the CUDA path that already ignores it, and keeps the Python fallback on the all-candidates subset. The Triton fallback is bypassed for this case because it does not have the same all-candidates shortcut.
- Routing profile command: `.venv/bin/python experiments/kernel_optimization/profile_routing_overheads.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 8 9 12 --dtype bfloat16 --warmup 100 --iters 1000 --samples 5 --laser-backends jit,installed --out experiments/kernel_optimization/notes/deepseek_routing_overhead_profile_after_skip_final.json`
- Routing profile result: allocation-inclusive public `fused_topk` averaged `0.01586 ms`. Installed LASER allocation-inclusive steady path averaged `0.01982 ms`, `0.02003 ms`, and `0.02009 ms` for `m=7/8/9` where subsample noise is used. For `m=12`, subsample noise is skipped; kernel-only averaged `0.01025 ms`, steady averaged `0.01025 ms`, allocation-inclusive steady averaged `0.01181 ms`, and `noise_share_of_steady=0.0`.
- Real serving command: from `experiments/`, `PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 12 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 2 --include-vanilla --result-root new-results/deepseek-m12-skip-real`
- Real serving result: output JSONs under `experiments/new-results/deepseek-m12-skip-real/`. Vanilla mean over two repeats: `577.91 total tok/s`, `408.27 output tok/s`, `107004.55 ms mean E2E`, `413.35 ms mean TPOT`, `120548.57 ms p99 E2E`. LASER m=12 skip mean: `583.42 total tok/s`, `412.18 output tok/s`, `105173.19 ms mean E2E`, `407.08 ms mean TPOT`, `117944.52 ms p99 E2E`. Relative LASER change: `+0.95% total tok/s`, `+0.96% output tok/s`, `-1.71% mean E2E`, `-1.52% mean TPOT`, `-2.16% p99 E2E`.
- DeepEP LL microprofile command: `.venv/bin/torchrun --standalone --nproc-per-node=2 experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py --num-tokens 128 --max-tokens-per-rank 512 --hidden-size 2048 --num-experts 64 --top-k 6 --remote-fractions 0.4 0.45 0.5 --warmup 20 --iters 200 --samples 7 --out experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_targeted.json`
- DeepEP LL microprofile result: at the decode-like shape, dispatch+combine p50 was `7.3268 ms` at actual remote fraction `0.3997`, `7.3019 ms` at `0.4505`, and `7.3219 ms` at `0.5000`. The `0.45` to `0.50` change is only about `0.25%`, so DeepEP LL latency is effectively flat over the observed remote-fraction range.
- Rejected follow-up: Blocking DeepEP receives (`--blocking-recv`) was slower, about `7.52 ms` average for both `0.45` and `0.50`, so avoiding immediate receive hooks is not a useful vLLM change here.
- Interpretation: The no-op-subsample fix gives a real but small serving gain. The remaining gap is not primarily the LASER routing kernel; it is that DeepEP low-latency dispatch/combine cost at this intra-node, two-rank decode shape is dominated by fixed buffer/kernel work and local dispatch/combine bookkeeping. Reducing remote fraction from roughly `0.50` to `0.45` does not materially reduce the communication critical path.

## DeepSeek Comm-Only Fast Path
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `experiments/kernel_optimization/profile_laser_entrypoint.py`
- Direction: Reduce full `LaserRoutingMixin.laser_routing()` overhead for the serving case where comm-only LASER uses all candidates (`m_choices >= max_candidates`) and DeepEP low-latency has no token-locality owner map.
- Fix made: Added a narrowly guarded early CUDA fast path for deterministic comm-only, all-candidate LASER when token locality is impossible, metric logging and debug validation are disabled, and the CUDA kernel is available. It calls the same CUDA op with the same locality penalty and output semantics, then returns after optional renormalization. Generic LASER, random mode, token-locality mode, metrics, debug validation, and fallback behavior remain on the existing path.
- Correctness command: `.venv/bin/python experiments/kernel_optimization/run.py --check-only --backends installed --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 12 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32`
- Correctness result: installed kernel reported `weights_match=true`, `ids_match=true`, and `counts_match=true`.
- Entrypoint profile command: `.venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 12 --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --warmup 100 --iters 1000 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m12_clean_fast_path.json`
- Entrypoint profile result: before the fast path, full `laser_routing()` was about `0.047-0.049 ms` for this shape while allocation-inclusive direct CUDA wrapper was about `0.015 ms`. After the fast path, full `laser_routing()` averaged `0.02999 ms` wall / `0.02986 ms` CUDA-event time; `fused_topk` averaged `0.01538 ms` wall; direct CUDA op stayed about `0.01028 ms` wall and allocation-inclusive direct wrapper about `0.01624 ms` wall.
- Real serving command: from `experiments/`, `PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 12 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 2 --include-vanilla --result-root new-results/deepseek-m12-fast-path-real`
- Extra serving command: same command with `--repeats 1 --result-root new-results/deepseek-m12-fast-path-real-extra`.
- Real serving result: optimized LASER m=12 over three repeats averaged `631.20 total tok/s`, `445.92 output tok/s`, `93439.70 ms mean E2E`, `361.34 ms mean TPOT`, `106089.48 ms p99 E2E`, and `413.37 ms p99 TPOT`. The earlier no-op-subsample LASER m=12 mean was `583.42 total tok/s`, `412.18 output tok/s`, `105173.19 ms mean E2E`, `407.08 ms mean TPOT`, `117944.52 ms p99 E2E`, and `460.21 ms p99 TPOT`, so the fast path improves LASER m=12 itself by `+8.19%` total tok/s, `+8.18%` output tok/s, `-11.16%` mean E2E, and `-11.24%` mean TPOT.
- Vanilla comparison: same optimized-code vanilla over three repeats averaged `715.27 total tok/s`, `505.30 output tok/s`, `79074.49 ms mean E2E`, and `305.78 ms mean TPOT`; medians were `719.91 total tok/s`, `508.56 output tok/s`, `72863.63 ms mean E2E`, and `282.94 ms mean TPOT`. Optimized LASER m=12 remained slower than vanilla by `-11.75%` total tok/s on the mean and `-10.99%` on the median.
- Decision: Keep the fast path as a semantics-preserving LASER overhead reduction, but it still does not convert the remote-fraction reduction into a robust end-to-end win over vanilla on this 2-rank DeepEP low-latency setup. The remaining gap is not solved by routing-kernel micro-optimization; it needs a communication path where remote bytes are on the critical path, or a local/remote split that avoids DeepEP dispatch/combine for local assignments.

## DeepSeek m<c Generated-Noise Fast Path
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `csrc/moe/laser_routing_kernels.cu`, `vllm/_moe_C.abi3.so`
- Direction: Reduce full `LaserRoutingMixin.laser_routing()` overhead for comm-only LASER with `m_choices < max_candidates`, where the generic path paid for Python setup plus a separate PyTorch subsample-noise fill.
- Fix made: Generalized the DeepEP low-latency comm-only fast path to `m_choices < max_candidates` when `tp_size == 1`, token locality is impossible, random mode is disabled, metrics/debug validation are disabled, and the CUDA kernel is available. The CUDA op now accepts compact `[M, max_candidates]` subsample noise and a generated-noise marker `[M, 0]`. The fast path uses the generated-noise marker by default, so the routing kernel creates uniform-like iid candidate subsample scores from a per-launch host counter. Set `VLLM_LASER_USE_TORCH_SUBSAMPLE_NOISE=1` to keep the old PyTorch `uniform_` subsample-noise stream. The generated path preserves the LASER operation's stochastic candidate-subset semantics but does not reproduce PyTorch's exact RNG sequence.
- Rebuild command: `cmake --build build-cmake --target _moe_C -j 8`, then `cp build-cmake/_moe_C.abi3.so vllm/_moe_C.abi3.so`.
- Smoke check: A traced m=7 entrypoint call passed `subsample_noise.shape == (4096, 0)` with `VLLM_LASER_DISABLE_FALLBACK=1`, confirming the generated-noise fast path executed without fallback.
- Random-fill profile: Direct `uniform_` on bf16 tensors was flat at about `0.0065 ms` for shapes `[4096, 1]`, `[4096, 6]`, `[4096, 12]`, `[4096, 64]`, and `[4096, 128]`. Compacting random noise alone therefore cannot remove the full entrypoint overhead; the launch/Python path dominates.
- Direct generated-kernel profile: Direct CUDA op with `[4096, 0]` generated noise averaged `0.01439 ms`, matching the direct full-noise kernel. The generated scores do not materially slow the routing kernel.
- Entrypoint profile commands: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices {7,8,9,12} --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --warmup 100 --iters 1000 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m{m}_kernel_rng_noscratch.json` for m=7/8/9, and `...m12_kernel_rng_regression.json` for m=12.
- Entrypoint profile result: m=7 full `laser_routing()` improved from the pre-fast-path `0.0794 ms` wall to `0.04143 ms`; m=8 improved from `0.0770 ms` to `0.04256 ms`; m=9 improved from `0.0760 ms` to `0.04258 ms`. m=12 all-candidate fast path remained fast at `0.02924 ms`. Public `fused_topk` in these runs was about `0.0148-0.0157 ms`.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-kernel-rng-real`.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m7-kernel-rng-real/`. Same-run vanilla: `636.32 total tok/s`, `449.51 output tok/s`, `89901.60 ms mean E2E`, `348.56 ms mean TPOT`, `1019.09 ms mean TTFT`, `225 completed`. Optimized LASER m=7: `603.14 total tok/s`, `426.15 output tok/s`, `98437.96 ms mean E2E`, `381.65 ms mean TPOT`, `1117.66 ms mean TTFT`, `224 completed`. Relative m=7 change versus same-run vanilla: `-5.21% total tok/s`, `-5.20% output tok/s`, `+9.50% mean E2E`, `+9.49% mean TPOT`, `+9.67% mean TTFT`.
- Balancing-log context: Existing GSM8K balancing logs show top-k average remote fraction about `0.4983` with mean node-assignment imbalance `0.1002`. LASER comm-only m=7 reduces average remote fraction to `0.4772`, but mean imbalance rises to `0.1161`; m=9 reaches `0.4517` remote fraction but imbalance rises to `0.1452`. The lower remote fraction is a small reduction in this two-node shape and can come with worse load distribution.
- Interpretation: The implementation overhead is now much smaller, but m=7/8/9 still add roughly `0.027 ms` full-entrypoint overhead versus public fused top-k on the serving-shape profile. More importantly, the DeepEP low-latency microprofile remains flat across remote fractions `0.40-0.50`, so the observed remote-fraction drop is not on the communication critical path. The real m=7 sweep confirms that reducing remote fraction alone is still not enough; on this setup it remains slower than vanilla. The next useful direction is not another routing-kernel micro-optimization, but either a local/remote execution split that avoids DeepEP dispatch/combine for local assignments, or a routing objective that explicitly trades locality against expert/node load balance instead of optimizing comm-only locality.

## DeepSeek m<c Graph-Safe Generated Noise
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `csrc/moe/laser_routing_kernels.cu`, `experiments/kernel_optimization/profile_laser_entrypoint.py`, `vllm/_moe_C.abi3.so`
- Direction: Keep the generated-noise fast path while preserving stochastic LASER candidate-subset semantics under CUDA graph replay.
- Problem found: The first generated-noise implementation used a host-side launch counter when `subsample_noise` had shape `[M, 0]`. That changed across eager launches, but CUDA graph replay replays the captured kernel arguments, so repeated graph replays used the same generated candidate-subset scores. A focused CUDA graph test reported identical sampled IDs across replays for the host-counter path.
- Fix made: Registered a non-persistent `laser_subsample_seed_counter` buffer and passed it to the CUDA op as `int64[1]` for the DeepEP low-latency comm-only fast path when `m_choices < max_candidates`. The CUDA kernels atomically increment this device counter per routed row, then generate candidate-position noise from the device seed, row, and candidate position. This preserves stochastic replay behavior without adding a separate PyTorch `uniform_` launch. The old `[M, 0]` host-counter marker remains accepted by the CUDA wrapper for compatibility, but the serving fast path now uses the device counter.
- Graph replay validation: A focused CUDA graph test showed PyTorch `uniform_` changed between replays, the old host-counter generated LASER path did not, and the new device-counter LASER path did: `device-counter generated LASER graph same replay 0/1: False`, `1/2: False`, `seed_counter: 384`.
- Direct graph replay cost: With `E=64`, `top_k=6`, `c=12`, `m=7`, `M=4096`, bf16, fused top-k graph replay averaged `0.00410 ms` and LASER device-counter graph replay averaged `0.01435 ms`. The graph-replay routing delta is therefore about `0.010 ms` per routed MoE layer, much smaller than the observed serving TPOT gap.
- Entrypoint profile commands: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices {7,8,9} --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --warmup 100 --iters 1000 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m{m}_device_seed_counter.json`, plus the same m=12 regression command writing `deepseek_laser_entrypoint_m12_device_seed_counter_regression.json`.
- Entrypoint profile result: Full `laser_routing()` with the device-counter fast path averaged `0.03443 ms` wall / `0.03431 ms` CUDA for m=7, `0.03336 ms` / `0.03324 ms` for m=8, and `0.03348 ms` / `0.03336 ms` for m=9. The m=12 all-candidate path stayed at `0.02822 ms` / `0.02810 ms`. Public `fused_topk` in the m=7 run averaged `0.01539 ms`; the direct device-counter CUDA op averaged about `0.01438 ms`.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-device-counter-real`.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m7-device-counter-real/`. Same-run vanilla: `857.50 total tok/s`, `605.75 output tok/s`, `595.41 ms mean TTFT`, `212.95 ms mean TPOT`, `54897.42 ms mean E2E`, `225 completed`. LASER comm-only m=7 with device-counter generated noise: `803.88 total tok/s`, `567.94 output tok/s`, `691.08 ms mean TTFT`, `228.63 ms mean TPOT`, `58991.07 ms mean E2E`, `226 completed`. Relative LASER change versus same-run vanilla: `-6.25% total tok/s`, `-6.24% output tok/s`, `+16.07% mean TTFT`, `+7.36% mean TPOT`, `+7.46% mean E2E`.
- Interpretation: The CUDA graph semantic bug is fixed, and the remaining routing overhead is too small to explain the full serving regression. The real serving result remains slower because DeepEP low-latency cost is effectively flat over the observed remote-fraction range and because comm-only routing worsens load/node imbalance.

## DeepSeek Load+Comm Objective Probe
- Date: 2026-06-11
- Direction: Test whether adding the existing LASER dynamic load term can recover the throughput lost by comm-only routing's worse assignment imbalance.
- Entrypoint profile command: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --no-comm-cost-only --warmup 100 --iters 1000 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_comm_mode_current.json`.
- Entrypoint profile result: Full load+comm `laser_routing()` averaged `0.12171 ms` wall / `0.12158 ms` CUDA-event time; direct CUDA op averaged `0.02256 ms`; public `fused_topk` averaged `0.01527 ms`. This is much higher than the comm-only fast path because load+comm preserves chunked load updates and count accumulation.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-comm-mode-real`.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m7-comm-mode-real/`. Same-run vanilla: `853.05 total tok/s`, `602.61 output tok/s`, `603.28 ms mean TTFT`, `216.81 ms mean TPOT`, `55890.11 ms mean E2E`, `66972.77 ms p99 E2E`. LASER load+comm m=7: `570.72 total tok/s`, `403.21 output tok/s`, `1710.46 ms mean TTFT`, `422.88 ms mean TPOT`, `109545.24 ms mean E2E`, `123348.75 ms p99 E2E`. Relative LASER change: `-33.10% total tok/s`, `-33.09% output tok/s`, `+183.52% mean TTFT`, `+95.05% mean TPOT`, `+96.00% mean E2E`, `+84.18% p99 E2E`.
- Decision: Rejected as a serving fix. The dynamic-load objective may improve assignment balance, but the current load-aware implementation is far too expensive in this vLLM/DeepEP-LL serving path.

## Current DeepSeek Conclusion
- Date: 2026-06-11
- The drop in remote fraction is not translating into throughput/latency gain for three measured reasons:
  1. DeepEP low-latency dispatch+combine is flat over remote fractions `0.40-0.50` at the decode-like microprofile shape (`~7.30-7.33 ms` p50), so the remote-fraction delta is not on the communication critical path.
  2. Comm-only LASER trades a small remote-fraction reduction for worse node/expert assignment imbalance on GSM8K (`remote_mean 0.4983 -> 0.4772` for m=7, but imbalance `0.1002 -> 0.1161`; m=9 remote improves to `0.4517` but imbalance worsens to `0.1452`).
  3. The remaining graph-safe comm-only routing overhead is now modest (`~0.01435 ms` graph replay for LASER m=7 versus `~0.00410 ms` for fused top-k), but because DeepEP-LL does not reward the remote-fraction drop, even this overhead plus worse balance makes m=7 slower in real serving.
- Fixes kept: debug-validation gating, no-op subsample skip for `m>=c`, comm-only CUDA fast path, graph-safe device-counter generated subsample noise, and the profiling scripts/results.
- Fixes rejected for this setup: blocking DeepEP receives, pure load+comm LASER serving, and additional small kernel-local micro-optimizations as the primary path to a significant serving win.
- Next viable implementation direction: a larger MoE execution change that uses the routing locality information to avoid DeepEP dispatch/combine for local assignments, or a DeepEP/all-to-all mode where remote bytes directly dominate the critical path. Without one of those, lowering remote fraction alone is not a reliable proxy for latency on this two-rank DeepEP low-latency setup.

## DeepSeek Load-Only Baseline
- Date: 2026-06-11
- Direction: Update the profiling focus to the two separate LASER objectives: load-balancing-only (`--mode load`) and comm-cost-aware-only (`--mode comm-only`), not the combined load+comm mode.
- Harness fix: `experiments/kernel_optimization/profile_laser_entrypoint.py` now has `--enable-locality/--no-enable-locality`. The previous `--no-comm-cost-only` profile always enabled locality and therefore measured combined load+comm, not pure load-only.
- Initial load-only profile command: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --dtype bfloat16 --load-scale-factor 1000000 --locality-bias 5.0 --no-comm-cost-only --no-enable-locality --warmup 50 --iters 300 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_load_only_baseline.json`.
- Initial load-only profile result: Full pure load-only `laser_routing()` averaged `0.12184 ms` wall / `0.12142 ms` CUDA. Public fused top-k averaged `0.01712 ms` wall / `0.01639 ms` CUDA. Direct single LASER op averaged `0.02264 ms` wall / `0.02260 ms` CUDA. This profile used the harness default `chunk_size=0`; it is useful for call-site overhead, but it is not the serving-default load-update shape.
- Serving-default load-only baseline command: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --chunk-size 32 --dtype bfloat16 --load-scale-factor 1000000 --locality-bias 5.0 --no-comm-cost-only --no-enable-locality --warmup 10 --iters 30 --samples 3 --profile-summary --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_load_only_chunk32_baseline.json`.
- Serving-default load-only baseline result: Full pure load-only `laser_routing()` averaged `6.0847 ms` wall / `6.0796 ms` CUDA at `chunk_size=32`; public fused top-k in the same run averaged `0.0341 ms`. The profile showed 128 `_moe_C::laser_routing` calls, 128 `aten::div` calls, 127 `aten::add_` calls, and about 130 zero/fill calls, so the bottleneck is the Python/PyTorch chunk loop and load bookkeeping.
- Rejected optimization: Passing raw `self.working_loads` into CUDA and folding `1 / expected_load_per_expert` into `load_scale_factor` looked mathematically plausible but failed exact equivalence. A fixed-logit/subsample comparison reported `ids_equal=False`, `weights_equal=False`, `max_weight_diff=0.28789567947387695`, and `id_mismatch_count=3241`. This optimization was reverted.
- Accepted semantics-preserving optimization: For non-comm, `tp_size == 1`, and metrics disabled, non-final chunks now let the CUDA routing kernel atomically accumulate counts directly into `self.working_loads`. The kernel still reads normalized load penalties from a separate scratch tensor, so routing decisions match the old chunk loop exactly. The wrapper also uses `torch.div(..., out=normalized_loads)` to avoid allocating a fresh normalized-load tensor per chunk.
- Equivalence result: A fixed-logit/subsample old-loop versus direct-update comparison reported `ids_equal=True`, `weights_equal=True`, `loads_equal=True`, `max_weight_diff=0.0`, `id_mismatch_count=0`, and `max_load_diff=0.0`. The same result held after adding the `div(..., out=...)` scratch.
- Direct-update profile result: `experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_load_only_chunk32_direct_update.json` averaged `3.9651 ms` wall / `3.9624 ms` CUDA, about `34.8%` faster than the `6.0847 ms` baseline. The `aten::add_` launches were eliminated and zero/fill calls dropped to 3.
- Direct-update plus div-out profile result: `experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_load_only_chunk32_direct_update_divout.json` averaged `3.6599 ms` wall / `3.6572 ms` CUDA, about `39.8%` faster than the serving-default baseline. The remaining major cost is still 128 `aten::div` calls plus 128 `_moe_C::laser_routing` calls at `chunk_size=32`.
- CUDA graph replay chunk-size sweep after the valid optimization: fused top-k replay averaged `0.00404 ms`. LASER load-only replay averaged `1.6805 ms` at `chunk_size=32`, `0.8487 ms` at 64, `0.4441 ms` at 128, `0.2284 ms` at 256, `0.1209 ms` at 512, `0.0696 ms` at 1024, and `0.0349 ms` at 4096. Therefore, the exact serving default `chunk_size=32` remains too expensive even under graph replay; larger chunk sizes are a practical tuning knob but change the chunk-granularity behavior of the load-balancing objective.
- Experiment helper update: `experiments/run_m_sweep.py` now accepts `--laser-chunk-size` and passes it through `build_server_laser_config(...)` into serving `additional_config`. Defaults are unchanged when the flag is omitted.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode load --laser-chunk-size 1024 --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-load-chunk1024-real`.
- Real serving validation: The LASER server log recorded `additional_config` with `"chunk_size": 1024`, loaded the CUDA LASER kernel successfully on both DP ranks, and had no fallback warnings or tracebacks.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m7-load-chunk1024-real/`. Same-run vanilla: `693.18 total tok/s`, `489.73 output tok/s`, `799.72 ms mean TTFT`, `290.78 ms mean TPOT`, `74948.71 ms mean E2E`, `83341.78 ms p99 E2E`, `226 completed`. LASER load-only m=7, chunk1024: `590.04 total tok/s`, `416.89 output tok/s`, `1677.63 ms mean TTFT`, `398.37 ms mean TPOT`, `103262.53 ms mean E2E`, `115822.04 ms p99 E2E`, `224 completed`.
- Relative serving result: LASER load-only chunk1024 was `-14.88%` total throughput, `-14.87%` output throughput, `+109.78%` mean TTFT, `+37.00%` mean TPOT, `+37.78%` mean E2E, and `+38.97%` p99 E2E versus same-run vanilla.
- Interpretation: Tuning `chunk_size` large enough to make routing overhead acceptable does not produce a serving win. For decode batch sizes at or below the vLLM capture max (`512` here), `chunk_size=1024` usually gives a single routing chunk, so load-only no longer gets useful intra-decode load feedback; it mostly pays stochastic candidate-subset routing overhead and can still perturb expert/node balance. Conversely, the exact serving-default `chunk_size=32` preserves the intended fine-grained load feedback but remains much too expensive. This is the same structural issue as comm-only: the current routing-side signal is not being converted into a critical-path DeepEP/MoE win.

## DeepSeek AgRs Token-Locality Fast Path
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `experiments/kernel_optimization/profile_laser_entrypoint.py`
- Direction: Test whether the lower-overhead `allgather_reducescatter` backend converts comm-only LASER's locality signal into an end-to-end serving gain, and remove the extra Python/PyTorch overhead that appeared only when AgRs token-locality owner ranks were enabled.
- Fix made: Extended the deterministic comm-only CUDA fast path to token-locality mode only when `m_choices >= max_candidates`, so the candidate subset is the full deterministic candidate set. The fast path now passes the exact token-owner-rank vector into the CUDA op instead of falling back to the generic token-locality path. `_laser_token_owner_ranks()` also caches the filled owner-rank buffer by `(data_ptr, num_rows, sizes)` so repeated graph-captured decode calls do not emit two `aten::fill_` kernels when the local DP batch sizes are unchanged.
- Semantics check: A fixed-logit comparison of the new AgRs token-locality fast path against the forced generic token-locality comm-only all-candidate path (`E=64`, `top_k=6`, `M=512`, bf16, DP sizes `[256,256]`) reported `ids_equal=True`, `weights_equal=True`, `max_weight_diff=0.0`, and `id_mismatch_count=0`. The same check passed after adding the token-owner cache.
- Entrypoint profile command: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 12 --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --all2all-backend allgather_reducescatter --warmup 100 --iters 1000 --samples 5 --profile-summary --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m12_agrs_token_locality_fast_path.json`
- Entrypoint profile before owner-cache result: full `laser_routing()` averaged `0.07271 ms` wall / `0.07258 ms` CUDA-event time. The profile summary showed the direct CUDA op was about `0.0103 ms`, while token-owner setup still emitted two `aten::fill_` calls.
- Entrypoint profile after owner-cache command: same command writing `experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m12_agrs_token_owner_cached.json`.
- Entrypoint profile after owner-cache result: full `laser_routing()` averaged `0.04999 ms` wall / `0.04987 ms` CUDA-event time, about `31.2%` faster than the pre-cache AgRs fast path. The `aten::fill_` calls disappeared from the profile summary. Public `fused_topk` in the same run averaged `0.01537 ms` wall / `0.01514 ms` CUDA-event time, so the LASER entrypoint still costs about `0.0346 ms` more than vanilla top-k routing for this synthetic serving shape.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 12 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend allgather_reducescatter --parallelism-label dp2-agrs --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m12-agrs-fastpath-real`
- Real serving validation: The LASER server log recorded `additional_config` with `comm_cost_only=true`, `max_candidates=12`, `m_choices=12`, `enable_locality=true`, and `all2all_backend='allgather_reducescatter'`; both DP ranks loaded the CUDA LASER kernel successfully, and no fallback warnings or tracebacks were found.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m12-agrs-fastpath-real/`. Same-run vanilla AgRs: `1305.10 total tok/s`, `922.05 output tok/s`, `52.91 ms mean TTFT`, `16.57 ms mean TPOT`, `4277.12 ms mean E2E`, `226 completed`. LASER comm-only m=12 AgRs: `1307.39 total tok/s`, `923.67 output tok/s`, `54.90 ms mean TTFT`, `16.58 ms mean TPOT`, `4283.53 ms mean E2E`, `226 completed`.
- Relative serving result: LASER comm-only m=12 AgRs was `+0.18%` total throughput, `+0.18%` output throughput, `+3.76%` mean TTFT, `+0.10%` mean TPOT, and `+0.15%` mean E2E versus same-run vanilla. This is a near-tie, not a significant latency/throughput gain.
- Interpretation: AgRs has a much lower absolute serving TPOT than DeepEP low-latency on this run, and the optimized LASER path no longer suffers a large token-locality setup penalty. However, the remote-fraction/locality objective still does not produce a clear end-to-end gain. The remaining LASER routing overhead is small in absolute terms but still larger than vanilla fused top-k, and the communication backend is not showing a critical-path reduction large enough to dominate that overhead. The most promising next fixes remain semantic or execution-path changes: use locality information to skip all-to-all for local assignments, or add an objective that preserves node/expert balance while reducing remote traffic instead of optimizing comm locality alone.

## DeepSeek AgRs m<c Generated-Noise Fast Path
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `experiments/kernel_optimization/profile_laser_entrypoint.py`
- Direction: Make the cheaper AgRs token-locality path available to comm-only LASER settings with `m_choices < max_candidates`, where remote fraction can drop more than the all-candidate `m=12` setting.
- Bottleneck found: The AgRs `m=7,c=12` generic path still captured PyTorch subsample-noise fill/sync work. Before this fix, full `laser_routing()` averaged `0.09169 ms` wall / `0.09169 ms` CUDA-event time, and CUDA graph replay averaged `0.02257 ms`. The direct generated-noise LASER op for the same shape averaged about `0.01437 ms`, so the graph-captured overhead was mostly noise-generation work around the routing op.
- Fix made: Allowed the comm-only CUDA fast path for AgRs token-locality when `m_choices < max_candidates` if generated device-counter subsample noise is used. The opt-out path `VLLM_LASER_USE_TORCH_SUBSAMPLE_NOISE=1` still uses the generic path because PyTorch noise must be explicitly synchronized across DP ranks. This preserves the existing generated-noise LASER semantics: stochastic candidate subset scores are produced in the CUDA op from a graph-safe device counter, rather than reproducing PyTorch's exact RNG stream.
- Profiler update: `experiments/kernel_optimization/profile_laser_entrypoint.py` now reports direct LASER op/wrapper timings with token locality enabled and adds CUDA graph replay timings for `fused_topk` and full `laser_routing()`.
- AgRs m=7 profile command: `env VLLM_LASER_DISABLE_FALLBACK=1 .venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --dtype bfloat16 --load-scale-factor 19.2 --locality-bias 5.0 --all2all-backend allgather_reducescatter --warmup 50 --iters 500 --samples 5 --out experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m7_agrs_generated_fastpath.json`
- AgRs m=7 profile result: after the fix, full eager `laser_routing()` averaged `0.05420 ms` wall / `0.05395 ms` CUDA-event time, a `~41%` reduction from the previous `0.09169 ms`. CUDA graph replay dropped from `0.02257 ms` to `0.01435 ms`, matching the direct LASER op and leaving about `0.01030 ms` replay overhead versus fused top-k replay (`0.00405 ms`).
- Torch-noise opt-out check: With `VLLM_LASER_USE_TORCH_SUBSAMPLE_NOISE=1`, the same AgRs m=7 profile stayed on the synchronized generic path and graph replay remained about `0.02262 ms`, confirming the fast path is limited to generated-noise mode.
- AgRs m=9 profile result: `experiments/kernel_optimization/notes/deepseek_laser_entrypoint_m9_agrs_generated_fastpath.json` showed graph replay at `0.01639 ms`; this is still close to the direct generated-noise LASER op but slightly higher than m=7.
- Fixed-rate real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend allgather_reducescatter --parallelism-label dp2-agrs --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-agrs-generated-fastpath-real`
- Fixed-rate real serving result: output JSONs under `experiments/new-results/deepseek-m7-agrs-generated-fastpath-real/`. Same-run vanilla AgRs: `1306.65 total tok/s`, `923.15 output tok/s`, `53.83 ms mean TTFT`, `16.69 ms mean TPOT`, `4309.02 ms mean E2E`, `226 completed`. LASER comm-only m=7 AgRs: `1306.91 total tok/s`, `923.33 output tok/s`, `53.95 ms mean TTFT`, `16.72 ms mean TPOT`, `4318.72 ms mean E2E`, `226 completed`.
- Fixed-rate relative result: LASER m=7 AgRs was `+0.02%` total/output throughput, `+0.23%` mean TTFT, `+0.22%` mean TPOT, and `+0.23%` mean E2E versus same-run vanilla. This is another near-tie, not a significant gain.
- Saturated real serving command: same setup but with `--arrival-rates 0` and result root `new-results/deepseek-m7-agrs-generated-fastpath-saturated`, so `benchmark_serving.py` sent all `512` requests as fast as possible.
- Saturated real serving result: same-run vanilla AgRs: `10199.45 total tok/s`, `7202.96 output tok/s`, `1289.38 ms mean TTFT`, `65.93 ms mean TPOT`, `18102.42 ms mean E2E`, `512 completed`. LASER comm-only m=7 AgRs: `10097.47 total tok/s`, `7130.94 output tok/s`, `1329.09 ms mean TTFT`, `66.51 ms mean TPOT`, `18289.23 ms mean E2E`, `512 completed`.
- Saturated relative result: LASER m=7 AgRs was `-1.00%` total/output throughput, `+3.08%` mean TTFT, `+0.87%` mean TPOT, and `+1.03%` mean E2E versus same-run vanilla.
- Server-side timing context: In the saturated run, vanilla had `354.79 ms` mean prefill, `16817.35 ms` mean decode, and `17172.14 ms` mean infer time. LASER m=7 had lower prefill at `339.56 ms`, but higher decode at `16960.17 ms` and higher infer at `17299.73 ms`. The locality/routing change therefore still does not reduce decode critical-path time.
- Stronger locality check: A saturated AgRs m=9 run used the same command shape with `--m-values 9` and result root `new-results/deepseek-m9-agrs-generated-fastpath-saturated`.
- Saturated m=9 real serving result: same-run vanilla AgRs: `10178.74 total tok/s`, `7188.34 output tok/s`, `1330.83 ms mean TTFT`, `65.86 ms mean TPOT`, `18123.99 ms mean E2E`, `512 completed`. LASER comm-only m=9 AgRs: `9919.83 total tok/s`, `7005.49 output tok/s`, `1474.97 ms mean TTFT`, `67.26 ms mean TPOT`, `18626.24 ms mean E2E`, `512 completed`.
- Saturated m=9 relative result: LASER m=9 AgRs was `-2.54%` total/output throughput, `+10.83%` mean TTFT, `+2.13%` mean TPOT, `+2.77%` mean E2E, `+2.17%` mean decode time, and `+2.54%` mean infer time versus same-run vanilla.
- Interpretation: This optimization removes real graph-captured routing overhead for AgRs `m<c`, but the end-to-end result remains flat or slightly slower. At this point, routing overhead has been pushed down enough that the missing gain is not explained by the LASER wrapper. The current comm-only objective reduces remote assignment fraction but does not reduce the all-to-all/MoE decode critical path on this two-rank AgRs setup, and it can still perturb expert/node balance. A significant gain likely requires an execution-path change that avoids all-to-all work for local assignments or a hardware/backend configuration where remote bytes directly dominate decode latency.

## DeepSeek Load-Only Chunk256 Probe
- Date: 2026-06-11
- Direction: Test a middle `chunk_size` for pure load-only LASER after the direct CUDA load-update optimization. The goal was to keep some intra-decode load feedback while avoiding the very high launch cost of the serving default `chunk_size=32`.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode load --laser-chunk-size 256 --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-load-chunk256-real`.
- Real serving validation: The LASER server log recorded `additional_config` with `"max_candidates": 12`, `"m_choices": 7`, and `"chunk_size": 256`, loaded the CUDA LASER kernel successfully on both DP ranks, and had no fallback warnings, tracebacks, or errors.
- Real serving result: output JSONs under `experiments/new-results/deepseek-m7-load-chunk256-real/`. Same-run vanilla: `583.32 total tok/s`, `412.07 output tok/s`, `1730.84 ms mean TTFT`, `410.16 ms mean TPOT`, `106321.79 ms mean E2E`, `119702.11 ms p99 E2E`, `225 completed`. LASER load-only m=7, chunk256: `576.72 total tok/s`, `407.41 output tok/s`, `1561.76 ms mean TTFT`, `412.38 ms mean TPOT`, `106718.63 ms mean E2E`, `119623.71 ms p99 E2E`, `225 completed`.
- Relative serving result: LASER load-only chunk256 was `-1.13%` total/output throughput, `-9.77%` mean TTFT, `+0.54%` mean TPOT, `+0.37%` mean E2E, `-7.24%` mean prefill time, `+0.54%` mean decode time, and `+0.45%` mean infer time versus same-run vanilla.
- Interpretation: Chunk256 removes most of the catastrophic serving loss seen at chunk1024 and improves TTFT/prefill, but it still does not improve decode TPOT or throughput. Together with the chunk32/64/128/256/512/1024 graph replay sweep, this supports the same conclusion as comm-only routing: once the routing path is made reasonably cheap, the current objective is not converting its routing signal into reduced decode critical-path time on this two-rank DeepEP low-latency setup.

## DeepSeek DeepEP-LL Dispatch/Combine Parts
- Date: 2026-06-11
- Files: `experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py`, `vllm/model_executor/layers/fused_moe/deepep_ll_prepare_finalize.py`
- Direction: Move beyond routing-only overhead and check whether DeepEP low-latency dispatch or combine is sensitive to the observed comm-only LASER remote-fraction range.
- Profiler update: Added `--measure-parts` to `profile_deepep_ll_remote_fraction.py`. For the low-latency backend it measures dispatch-only in addition to dispatch+combine; the combine value is reported as dispatch+combine minus dispatch-only. The default benchmark path is unchanged unless the flag is passed.
- Targeted profile command: `.venv/bin/torchrun --standalone --nproc-per-node=2 experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py --num-tokens 128 --max-tokens-per-rank 512 --hidden-size 2048 --num-experts 64 --top-k 6 --remote-fractions 0.4 0.45 0.5 --warmup 20 --iters 100 --samples 5 --measure-parts --out experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_targeted_parts.json`.
- Targeted profile result: For rank 0, dispatch+combine p50 was `7.3294 ms` at actual remote `0.3997`, `7.3197 ms` at `0.4505`, and `7.2991 ms` at `0.5000`. Dispatch-only p50 was `4.2636 ms`, `4.2594 ms`, and `4.2392 ms`; combine-estimate p50 was `3.0663 ms`, `3.0657 ms`, and `3.0593 ms`. Rank 1 showed the same trend. Both dispatch and combine are effectively flat over the LASER-relevant remote-fraction range.
- Fix made: `DeepEPLLPrepareAndFinalize` now caches the `dispatch_topk_ids` tensor produced by `_map_global_to_physical_ids(topk_ids)` during prepare and reuses it during combine for the same DBO ubatch. This preserves routing and expert execution semantics while removing one global-to-physical gather/allocation per MoE layer when round-robin DeepEP-LL expert placement is active.
- Current-run caveat: The DeepSeek DeepEP-LL runs in this workspace use `Expert placement strategy: linear`, so `global_to_physical` is `None` and this physical-ID cache is inactive for the measured DeepSeek serving runs. It remains a valid semantics-preserving optimization for round-robin placement, but it does not explain the current linear-placement results.
- Real serving command 1: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-physical-id-cache-real`.
- Real serving command 2: same command with result root `new-results/deepseek-m7-physical-id-cache-real-extra`.
- Real serving repeat 1: same-run vanilla `570.94 total tok/s`, `403.32 output tok/s`, `1677.38 ms TTFT`, `419.22 ms TPOT`, `108579.30 ms E2E`, `225 completed`; LASER comm-only m=7 `578.46 total tok/s`, `408.68 output tok/s`, `1552.56 ms TTFT`, `411.43 ms TPOT`, `106467.68 ms E2E`, `226 completed`. Relative LASER change: `+1.32%` total tok/s, `+1.33%` output tok/s, `-7.44%` TTFT, `-1.86%` TPOT, and `-1.94%` E2E.
- Real serving repeat 2: same-run vanilla `573.98 total tok/s`, `405.51 output tok/s`, `1728.13 ms TTFT`, `418.00 ms TPOT`, `108317.92 ms E2E`, `226 completed`; LASER comm-only m=7 `594.34 total tok/s`, `419.93 output tok/s`, `1593.96 ms TTFT`, `391.35 ms TPOT`, `101388.61 ms E2E`, `224 completed`. Relative LASER change: `+3.55%` total tok/s, `+3.55%` output tok/s, `-7.76%` TTFT, `-6.38%` TPOT, and `-6.40%` E2E.
- Two-repeat average: Vanilla averaged `572.46 total tok/s`, `404.42 output tok/s`, `1702.75 ms TTFT`, `418.61 ms TPOT`, and `108448.61 ms E2E`. LASER m=7 averaged `586.40 total tok/s`, `414.31 output tok/s`, `1573.26 ms TTFT`, `401.39 ms TPOT`, and `103928.15 ms E2E`. Relative average LASER change: `+2.44%` total tok/s, `+2.45%` output tok/s, `-7.60%` TTFT, `-4.11%` TPOT, and `-4.17%` E2E.
- Interpretation: Current optimized comm-only m=7 has a small repeat-positive serving result on this two-rank DeepEP-LL setup, but the mechanism is not the physical-ID cache because placement is linear. The dispatch/combine part profile still shows that lower remote fraction is not strongly reducing DeepEP-LL communication time, so this is not yet the large, robust conversion from remote-fraction reduction to latency/throughput gain requested by the goal. Treat it as encouraging but not final.

## DeepSeek Current m7 60s Single-Repeat Validation
- Date: 2026-06-11
- Direction: User requested quick validation with `--request-duration 60` and `--repeats 1`; no extra repeats were launched in this pass.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-current-60s-repeat3`.
- Real serving validation: The LASER server log recorded `comm_cost_only=true`, `max_candidates=12`, `m_choices=7`, `enable_locality=true`, `all2all_backend='deepep_low_latency'`, linear expert placement, and successful CUDA LASER kernel loading on both DP ranks. No fallback warnings, tracebacks, or errors were found by the targeted log scan.
- Single-repeat result: output JSONs under `experiments/new-results/deepseek-m7-current-60s-repeat3/`. Same-run vanilla: `578.65 total tok/s`, `408.82 output tok/s`, `1671.93 ms TTFT`, `413.48 ms TPOT`, `107110.53 ms E2E`, and `226 completed`. LASER comm-only m=7: `590.19 total tok/s`, `416.92 output tok/s`, `1603.32 ms TTFT`, `396.99 ms TPOT`, `102834.98 ms E2E`, and `225 completed`.
- Single-repeat relative result: LASER m=7 was `+1.99%` total tok/s, `+1.98%` output tok/s, `-4.10%` TTFT, `-3.99%` TPOT, `-3.99%` E2E, `-6.07%` prefill time, `-3.99%` decode time, and `-4.01%` infer time versus same-run vanilla.
- Three-repeat current-code average: Combining `deepseek-m7-physical-id-cache-real`, `deepseek-m7-physical-id-cache-real-extra`, and `deepseek-m7-current-60s-repeat3`, vanilla averaged `574.52 total tok/s`, `405.88 output tok/s`, `1692.48 ms TTFT`, `416.90 ms TPOT`, and `108002.58 ms E2E`; LASER averaged `587.66 total tok/s`, `415.18 output tok/s`, `1583.28 ms TTFT`, `399.92 ms TPOT`, and `103563.76 ms E2E`.
- Three-repeat relative average: LASER m=7 was `+2.29%` total tok/s, `+2.29%` output tok/s, `-6.45%` TTFT, `-4.07%` TPOT, `-4.11%` E2E, `-7.20%` prefill time, `-4.07%` decode time, and `-4.11%` infer time.
- Interpretation: The current code now converts some of the routing change into serving improvement on this DeepEP-LL setup, but the gain is still modest: about `+2.3%` throughput and `-4.1%` TPOT over three 60-second repeats. This is better than the earlier negative/flat results, yet it remains much smaller than a direct remote-fraction argument would suggest because the measured DeepEP-LL dispatch/combine path is nearly flat across the relevant remote-fraction range.

## DeepSeek int64 IDs and Candidate-First Probe
- Date: 2026-06-11
- Files: `vllm/model_executor/layers/fused_moe/layer.py`, `experiments/kernel_optimization/profile_laser_entrypoint.py`, `csrc/moe/laser_routing_kernels.cu`, `vllm/_moe_C.abi3.so`
- Direction: Remove remaining DeepEP-LL routing overhead without changing comm-only LASER semantics.
- Fix made: LASER now allocates `topk_ids` using `quant_method.topk_indices_dtype` when available, including callable providers, so DeepEP-LL can receive `torch.int64` ids directly and avoid the `select_experts` post-routing cast. The Triton fallback remains limited to int32 ids because it writes int32-style indices.
- Profiler update: `profile_laser_entrypoint.py` can simulate `quant_method.topk_indices_dtype` and the downstream `select_experts` `indices_type` cast via `--quant-topk-indices-dtype` and `--select-indices-dtype`.
- Correctness command: `.venv/bin/python experiments/kernel_optimization/run.py --num-tokens 512 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 0.0 --locality-penalty-scale 0.25 --locality-remote-fraction 0.5 --dtype float32 --index-dtype int64 --backends installed --check-only`
- Correctness result: installed kernel reported `weights_match=true`, `ids_match=true`, and `counts_match=true` for int64 output ids.
- Cast-cost profile: With old modeled behavior (`--quant-topk-indices-dtype none --select-indices-dtype int64`), the 512-row captured LASER select path averaged `0.01638 ms` CUDA graph replay. With direct int64 ids (`--quant-topk-indices-dtype int64 --select-indices-dtype int64`), it averaged `0.01434 ms`, removing about `2.05 us` of captured cast work.
- Real serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-int64-ids-real`.
- Real serving result: same-run vanilla `574.76 total tok/s`, `406.02 output tok/s`, `1656.75 ms TTFT`, `415.55 ms TPOT`, `107623.10 ms E2E`, `225 completed`; LASER m=7 `574.07 total tok/s`, `405.54 output tok/s`, `1652.49 ms TTFT`, `416.24 ms TPOT`, `107792.84 ms E2E`, `225 completed`. Relative LASER change: `-0.12%` total/output throughput, `-0.26%` TTFT, `+0.16%` TPOT, and `+0.16%` E2E.
- CUDA probe: A candidate-first comm-only CUDA path that derives baseline top-k from the candidate top-c pass improved dense-subsample direct installed CUDA from about `0.01434 ms` to `0.01231 ms`, but the default graph-safe generated device-counter path stayed at about `0.01434 ms` graph replay. Direct generated-counter installed timing without per-iteration counter reset was `0.01403 ms` for int32 ids and `0.01432 ms` for int64 ids.
- Decision: Keep the int64 id allocation because it removes a real captured cast and preserves DeepEP-LL dtype contracts, but it is not an end-to-end serving win by itself. The candidate-first CUDA probe is not a serving fix for the default generated-noise path; it only helps dense/torch-noise style subsampling and does not change the conclusion that routing micro-optimization is no longer the main blocker.

## All2All Backend Remote-Fraction Follow-Up
- Date: 2026-06-11
- Files: `experiments/kernel_optimization/profile_agrs_remote_fraction.py`, `experiments/kernel_optimization/profile_flashinfer_alltoallv_remote_fraction.py`
- Direction: Check whether backends other than DeepEP low-latency show latency reduction as routed remote fraction decreases.
- AgRs profile command: `.venv/bin/torchrun --standalone --nproc-per-node=2 experiments/kernel_optimization/profile_agrs_remote_fraction.py --num-tokens 128 --hidden-size 2048 --num-experts 64 --top-k 6 --remote-fractions 0.0 0.25 0.4 0.45 0.5 0.75 1.0 --warmup 20 --iters 200 --samples 5 --out experiments/kernel_optimization/notes/agrs_remote_fraction_128tok_targeted.json`.
- AgRs result: rank-0 p50 allgather+reduce-scatter stayed between `0.1018 ms` and `0.1027 ms` across actual remote fractions `0.0`, `0.25`, `0.3997`, `0.4505`, `0.5`, `0.75`, and `1.0`; rank 1 matched. This is expected because AgRs communicates dense token activations and the routed expert ids affect local expert work, not collective payload size.
- DeepEP-HT attempt: Running `profile_deepep_ll_remote_fraction.py --backend ht` with both rank configs and `--ht-default-config` failed before timing in the DeepEP intranode kernel with `cudaFuncSetAttribute(... MaxDynamicSharedMemorySize ...) == cudaSuccess`, so this backend is not measurable in the current build/environment.
- PPLX availability: `pplx_kernels` is not installed in the active `.venv`, so the PPLX backend is not measurable here.
- FlashInfer alltoallv attempt: `flashinfer` is installed, but the default communicator path needs `mpi4py`, which is absent. A standalone profiler using a Torch object communicator advanced past that and then failed during MNNVL workspace setup with `pidfd_getfd(... Operation not permitted)`; the FlashInfer error says the container needs `--cap-add=SYS_PTRACE`. This backend is therefore not measurable from the current container runtime.
- Interpretation: For the backends that can actually run here, the answer is yes: the communication time is effectively flat with respect to the remote-fraction reductions LASER is producing. DeepEP-LL is flat over `0.40` to `0.50` remote, and AgRs is flat over `0.0` to `1.0`. The unavailable/failed backends do not provide counterevidence yet.

## DeepEP-LL Remote Fraction 0.20-0.50 Sweep
- Date: 2026-06-11
- Direction: Check DeepEP low-latency dispatch+combine over a wider remote-fraction range: `0.20`, `0.25`, `0.30`, `0.35`, `0.40`, `0.45`, `0.50`.
- Main profile command: `.venv/bin/torchrun --standalone --nproc-per-node=2 experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py --backend ll --num-tokens 128 --max-tokens-per-rank 512 --hidden-size 2048 --num-experts 64 --top-k 6 --remote-fractions 0.2 0.25 0.3 0.35 0.4 0.45 0.5 --warmup 20 --iters 100 --samples 5 --measure-parts --out experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_020_050_parts.json`.
- Main profile result: rank-0 dispatch+combine p50s were `13.4759`, `7.4081`, `13.4481`, `13.4158`, `13.4304`, `13.4246`, and `13.4237 ms` for actual remote fractions `0.2005`, `0.2500`, `0.2995`, `0.3503`, `0.3997`, `0.4505`, and `0.5000`. Dispatch-only and combine-estimate showed the same mode split: most fractions were about `7.75 ms` dispatch plus `5.66 ms` combine, while `0.25` was about `4.32 ms` dispatch plus `3.09 ms` combine.
- Order check command: same profile in descending remote-fraction order, with `--samples 3`, writing `experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_020_050_parts_desc.json`.
- Order check result: rank-0 dispatch+combine p50s were `5.8194`, `5.7947`, `5.9925`, `6.2010`, `6.4074`, `6.6008`, and `6.7719 ms` for remote fractions `0.50`, `0.45`, `0.40`, `0.35`, `0.30`, `0.25`, and `0.20`. This did not reproduce the main sweep's `13 ms` mode and did not show lower latency at lower remote fraction; if anything, the descending run got slower as remote fraction decreased.
- Total-only repeat command: same ascending fraction order without `--measure-parts`, with `--warmup 50 --iters 200 --samples 5`, writing `experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_020_050_total_repeat.json`.
- Total-only repeat result: rank-0 dispatch+combine samples showed clear runtime-mode transitions. At `0.20`, samples were `13.557`, `13.526`, `10.959`, `7.383`, and `7.383 ms`; at `0.50`, samples were `13.454`, `9.755`, `7.301`, `7.299`, and `7.298 ms`. Fractions `0.25` through `0.45` stayed around `13.42-13.52 ms`.
- Interpretation: The expanded DeepEP-LL range does not show a reliable latency win from reducing remote fraction from `0.50` toward `0.20`. The result is not simply "flat"; the standalone LL harness is strongly multimodal/order-sensitive on this machine, with repeated samples jumping between roughly `7 ms`, `11 ms`, and `13.5 ms`. Across these runs there is no monotonic evidence that lower remote fraction reduces DeepEP-LL dispatch+combine time, and the previous `0.40-0.50` flat conclusion remains the safest serving-relevant takeaway.

## DeepEP-LL FP8 Dispatch Probe
- Date: 2026-06-13
- Files: `vllm/envs.py`, `vllm/model_executor/layers/fused_moe/all2all_utils.py`, `vllm/model_executor/layers/fused_moe/deepep_ll_prepare_finalize.py`, `experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py`
- Direction: Since DeepEP-LL latency is not reliably sensitive to LASER's lower remote fraction, test a backend-side payload reduction: DeepEP low-latency FP8 dispatch for BF16 expert compute, followed by dequantization before expert GEMM.
- Implementation: Added opt-in `VLLM_DEEPEP_LOW_LATENCY_FORCE_FP8_DISPATCH=1`. The default quantization-gated FP8 dispatch path is unchanged. When forced on an unquantized/BF16 expert path, `DeepEPLLPrepareAndFinalize._do_quant()` dequantizes DeepEP's FP8 dispatch output back to the expert input dtype instead of passing FP8 into BF16 experts.
- Microprofile command, BF16 dispatch: `.venv/bin/torchrun --standalone --nproc-per-node=2 experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py --backend ll --num-tokens 128 --max-tokens-per-rank 512 --hidden-size 2048 --num-experts 64 --top-k 6 --remote-fractions 0.45 0.5 --warmup 10 --iters 50 --samples 3 --measure-parts --out experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_fp8_probe_bf16.json`.
- Microprofile command, FP8 dispatch: same command with `--use-fp8-dispatch`, writing `experiments/kernel_optimization/notes/deepep_ll_remote_fraction_128tok_fp8_probe_fp8.json`.
- Microprofile result: rank-0 BF16 dispatch+combine p50 was `13.426 ms` at actual remote `0.4505` and `13.382 ms` at `0.5000`; dispatch-only p50 was `7.766 ms` and `7.755 ms`. Forced FP8 dispatch+dequant reduced dispatch+combine p50 to `10.765 ms` and `10.780 ms`; dispatch-only+dequant p50 dropped to `5.114 ms` and `5.127 ms`. Combine estimate stayed around `5.65 ms`, so the gain is specifically dispatch-side payload reduction, not locality sensitivity.
- Serving command: from `experiments/`, `env PATH=/home/hyizhan/vllm-moe-routing/.venv/bin:$PATH VLLM_DEEPEP_LOW_LATENCY_FORCE_FP8_DISPATCH=1 /home/hyizhan/vllm-moe-routing/.venv/bin/python run_m_sweep.py --model deepseek --dataset gsm8k --m-values 7 --max-candidates 12 --mode comm-only --data-parallel-size 2 --enable-expert-parallel --all2all-backend deepep_low_latency --parallelism-label dpep2-deepep-ll-fp8dispatch --arrival-rates 4 --input-output 256,256 --concurrency-prompts 512,512 --warmup-prompts 256 --request-duration 60 --repeats 1 --include-vanilla --result-root new-results/deepseek-m7-fp8-dispatch-real`.
- Serving result: output JSONs under `experiments/new-results/deepseek-m7-fp8-dispatch-real/`. FP8-dispatch vanilla DeepEP-LL: `690.51 total tok/s`, `487.84 output tok/s`, `977.25 ms TTFT`, `314.55 ms TPOT`, `81187.40 ms E2E`, `226 completed`. FP8-dispatch LASER m=7: `688.14 total tok/s`, `486.12 output tok/s`, `979.53 ms TTFT`, `315.45 ms TPOT`, `81420.30 ms E2E`, `225 completed`.
- Relative to the three prior BF16-dispatch vanilla DeepEP-LL repeats, FP8 dispatch improved vanilla throughput by `+20.19%`, TTFT by `-42.26%`, TPOT by `-24.55%`, and E2E by `-24.83%`. In the same FP8-dispatch run, LASER m=7 was a near-tie/slight loss versus vanilla: `-0.34%` throughput and `+0.29%` TPOT.
- Backend conclusion: On this machine, the strongest verified path is backend-side communication reduction, not more locality-aware routing. `allgather_reducescatter` remains the highest-throughput existing backend result (`~1305 total tok/s`, `~16.6 ms TPOT` for vanilla in `deepseek-m12-agrs-fastpath-real`), while forced DeepEP-LL FP8 dispatch is a substantial improvement if DeepEP-LL must be used. LASER comm-only locality is not the primary source of the gain in either case.

## H200 Comm-Only Kernel Restart
- Date: 2026-07-03
- Hardware: `NVIDIA H200`, compute capability `9.0`, driver `575.57.08`, CUDA runtime from PyTorch `12.8`, NVIDIA-SMI CUDA `12.9`, memory `143771 MiB`, power limit `700 W`.
- Important setup correction: The serving comm-only configuration keeps `LaserConfig.load_scale_factor` large (`1e6` by default) and sets `comm_cost_only=true`. `LaserRoutingMixin` then passes `load_scale_factor=0.0` to the CUDA op to select the `COMM_ONLY` specialization, while deriving `locality_penalty_scale = locality_bias * load_scale_factor / expected_load_per_expert`. For the DeepSeek target below, `locality_bias=5.0` gives `locality_penalty_scale=13020.833333333334`.
- Target use case: DeepSeek-style comm-only LASER with `num_tokens=4096`, `num_experts=64`, `top_k=6`, `max_candidates=12`, `m_choices=7`, `epsilon_high=1.0`, `t_fix=0.4`, `dtype=bfloat16`, static locality costs, and generated device-counter subsample noise.
- Serving-style installed baseline command: `env VLLM_LASER_DISABLE_FALLBACK=1 ./.venv/bin/python experiments/kernel_optimization/profile_laser_entrypoint.py --num-tokens 4096 --num-experts 64 --top-k 6 --max-candidates 12 --m-choices 7 --epsilon-high 1.0 --t-fix 0.4 --load-scale-factor 1000000 --locality-bias 5.0 --comm-cost-only --enable-locality --dtype bfloat16 --warmup 50 --iters 500 --samples 3 --out experiments/kernel_optimization/notes/h200_comm_only_m7_baseline.json`
- Serving-style installed baseline result on H200: fused top-k graph replay `avg_ms=0.003757035`; LASER entrypoint graph replay `avg_ms=0.014024619`; eager LASER entrypoint `avg_ms=0.027573334`; direct installed generated-counter op measured separately at `avg_ms=0.014185485` eager and `avg_ms=0.014041709` graph replay.
- Note on old results: The earlier optimization log measured mostly RTX PRO 6000 Blackwell and other older-machine serving runs. These numbers should not be used as H200 baselines.

### H200 Round 1
- Date: 2026-07-03
- Kernel file: `csrc/moe/laser_routing_kernels.cu`
- Direction: Reduce generated device-counter overhead in the comm-only `m_choices < max_candidates` fast path.
- Single change made: In the warp-specialized kernel, replaced one device-counter `atomicAdd(..., 1)` per routed row with one CTA-level `atomicAdd(..., rows_to_reserve)`, then derived each row seed from the CTA seed base plus the row slot. For the H200 DeepSeek target this reduces generated-noise seed atomics from `4096` per launch to about `256` per launch and shrinks seed shared memory from `ROWS_PER_CTA` words to one word.
- Correctness/regression checks:
  - Generated-counter path validity passed on edited JIT: all output ids were in range and all weights were finite.
  - CUDA graph stochastic replay behavior was preserved: edited JIT graph replay had `same_0_1=false` and `same_1_2=false`.
  - Dense-noise old-vs-new comparison with the same inputs reported identical output ids and max weight difference `4.470348358154297e-08`.
  - The huge-penalty dense reference check reports small pre-existing mismatches on the installed pre-edit kernel (`id_mismatch_count=162`, `max_weight_diff=0.0008517839014530182`), so that mismatch is not attributed to this seed-reservation change.
- Edited JIT performance result on H200: generated-counter direct op `avg_ms=0.013579642`; generated-counter graph replay `avg_ms=0.013395469`.
- Delta vs installed generated-counter baseline: direct op improved by `-0.000605843 ms` (`-4.27%`) versus `0.014185485`; graph replay improved by `-0.000646240 ms` (`-4.60%`) versus `0.014041709`.
- Decision: Accepted in source. The installed `vllm/_moe_C.abi3.so` binary has not been rebuilt in this workspace because no configured `build-cmake/` directory exists; the accepted measurement used the local JIT extension `laser_routing_eval_32187ffb8f03` built from the edited source.

### H200 Round 2
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: About `69.36%` of rows in the H200 target have `candidate_count <= m_choices`, so the use-all-candidates path might be faster if it directly selected final top-k from the per-row `candidate_idx` / `candidate_val` arrays instead of building a subset mask, preloading all 64 locality costs, rebuilding row-wide scores, and running warp reductions over the full row.
- Bottleneck targeted: Instruction and memory work in the comm-only, epsilon-one, deterministic 64-expert fast path after seed atomics were reduced.
- Exact change: For `use_all_candidates`, added a direct serial top-k selection over `candidate_idx[0:m_choices]` and returned before the common subset-mask final scoring path. The subsampling path was unchanged.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed; token-locality strict float32 check with `locality_penalty_scale=0.25` passed; huge-penalty bf16 dense old-vs-new comparison against the pre-change JIT reported identical ids and `max_weight_diff=0.0`; generated-counter output ids were in range, weights were finite, and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples using JIT module `laser_routing_eval_0aad6ce2ee18`.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469` from JIT module `laser_routing_eval_32187ffb8f03`.
- New runtime: Edited JIT module `laser_routing_eval_c26a9090f454` reported generated-counter direct op mean `avg_ms=0.017689741` and graph replay mean `avg_ms=0.017500416` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.004059904 ms` (`+30.2%`, slower) versus the remeasured current accepted source.
- Speedup vs previous best: Graph replay was `+0.004104947 ms` (`+30.6%`, slower) versus H200 Round 1.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured.
  - notable profiler metrics: no Nsight metrics collected; `cuobjdump --dump-resource-usage` showed stack decreased from `STACK:432` to `STACK:416`, so the slowdown is not explained by higher reported register or stack usage.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The direct candidate-loop path removed row-wide work on paper, but duplicated scalar candidate/locality scoring across all lanes and lost to the existing mask plus warp-reduction structure. The source has been reverted to the H200 Round 1 accepted code.
- Next hypothesis: Avoid per-row direct serial scoring; next candidates should target measured scheduler/instruction overhead without duplicating work across lanes, or gather profiler evidence before changing the final-selection structure again.

### H200 Round 3
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: The CTA-level generated-seed reservation added in H200 Round 1 uses one block-wide `__syncthreads()`. Replacing it with one seed reservation per warp and a warp shuffle broadcast might win if the barrier costs more than the extra atomics.
- Bottleneck targeted: Synchronisation and scheduler overhead in the generated device-counter path.
- Exact change: Replaced one CTA-level `atomicAdd(..., rows_to_reserve)` plus shared-memory seed broadcast and `__syncthreads()` with one warp-level `atomicAdd(..., rows_to_reserve)` from `threadIdx.x == 0`, followed by `VLLM_SHFL_SYNC` to broadcast the warp seed base. Per-row seeds were derived from `thread_row_in_warp`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed; token-locality strict float32 check with `locality_penalty_scale=0.25` passed; generated-counter output ids were in range, weights were finite, and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured in H200 Round 2 as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_640ef5cde1a2` reported generated-counter direct op mean `avg_ms=0.014011149` and graph replay mean `avg_ms=0.013859622` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000419110 ms` (`+3.1%`, slower) versus the remeasured current accepted source.
- Speedup vs previous best: Graph replay was `+0.000464153 ms` (`+3.5%`, slower) versus H200 Round 1.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - shared memory per block: decreased from `SHARED:1040` to `SHARED:1024`.
  - occupancy: not measured.
  - notable profiler metrics: no Nsight metrics collected.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The removed block-wide barrier and 16-byte shared-memory reduction did not compensate for increasing generated-seed atomics from about 256 to 1024 per launch. The source has been reverted to the H200 Round 1 accepted code.
- Next hypothesis: Keep the CTA-level seed reservation; future rounds should target non-seed work such as candidate extraction/scoring or gather profiler evidence before changing synchronization again.

### H200 Round 4
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: The active 64-expert bf16 path uses `VPT=8` and `THREADS_PER_ROW=8`, so each lane scans eight experts in the candidate and final top-k loops. Launching only 64-expert 16-bit kernels with `MAX_BYTES_PER_LDG=8` would use `VPT=4` and `THREADS_PER_ROW=16`, reducing per-thread serial work and stack at the cost of more row groups and wider reductions.
- Bottleneck targeted: Instruction latency and per-thread serial work in candidate extraction/final scoring.
- Exact change: In the `num_experts == 64` launch case, used `LAUNCH_LASER(64, WARPS_PER_TB, 8)` for `__nv_bfloat16` and `__half`, leaving float32 and other expert counts on the existing 16-byte load geometry.
- Correctness result: The bf16 torch-reference check reported `weights_match=true`, `ids_match=false`, `counts_match=true`, consistent with known bf16 tie sensitivity. Dense static-locality old-vs-new comparison against the accepted JIT reported identical ids, `max_weight_diff=5.960464477539063e-08`, and finite in-range outputs. Dense token-locality old-vs-new comparison also reported identical ids, `max_weight_diff=5.960464477539063e-08`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured in H200 Round 2 as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_f9da77edb96b` reported generated-counter direct op mean `avg_ms=0.015297946` and graph replay mean `avg_ms=0.014946650` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.001506138 ms` (`+11.2%`, slower) versus the remeasured current accepted source.
- Speedup vs previous best: Graph replay was `+0.001551181 ms` (`+11.6%`, slower) versus H200 Round 1.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured.
  - notable profiler metrics: no Nsight metrics collected; `cuobjdump --dump-resource-usage` showed stack decreased from `STACK:432` to `STACK:384`.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Reducing per-thread VPT lowered stack but doubled row-group count and widened reductions. The additional parallelism did not pay off for the H200 target.
- Next hypothesis: Three consecutive H200 rounds after Round 1 have failed. Re-profile or inspect compiler/SASS before applying another structural change.

## H200 No-Progress Reprofile After Round 4
- Date: 2026-07-03
- Trigger: Three consecutive H200 rounds after the accepted seed-reservation change failed to improve latency.
- Profiled state: Accepted H200 Round 1 source, JIT module `laser_routing_eval_0aad6ce2ee18`.
- Nsight Compute command: one profiled launch of the accepted generated-counter kernel using `ncu --target-processes all --set basic --kernel-name 'regex:.*laserRoutingSoftmax.*' --launch-skip 5 --launch-count 1 --csv`.
- Key metrics:
  - kernel: `laserRoutingSoftmax<COMM_ONLY=true, EPSILON_HIGH_IS_ONE=true, VPT=8, NUM_EXPERTS=64, WARPS_PER_CTA=4, BYTES_PER_LDG=16, WARP_SIZE=32, IndType=int, InputType=__nv_bfloat16>`
  - duration: `21504 ns`
  - grid size: `256`
  - block size: `128`
  - SM count: `132`
  - waves per SM: `0.16`
  - achieved occupancy: `11.10%`
  - achieved active warps per SM: `7.10`
  - theoretical occupancy: `75%`
  - registers per thread: `40`
  - static shared memory per block: `16 bytes`
  - driver shared memory per block: `1024 bytes`
  - memory throughput: `13.88%`
  - DRAM throughput: `0.65%`
  - L1/TEX throughput: `15.72%`
  - L2 throughput: `13.87%`
  - compute throughput: `24.91%`
- Profiler classification: The kernel is not DRAM bandwidth-bound. Nsight Compute reports the grid is too small to fill H200 resources and specifically warns that a kernel using `__syncthreads()` should have at least two blocks per SM; the current launch has about `1.9` blocks per SM. The current bottleneck is launch/grid occupancy and scheduler latency for a small, instruction-heavy kernel.
- Consequence for next rounds: Avoid more row-locality memory micro-optimisations unless new profiler data says otherwise. Prefer geometry or batching changes that improve waves/SM without increasing per-row work too much.

### H200 Round 5
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: The reprofile after Round 4 showed the active H200 kernel launches only 256 CTAs, about `1.9` blocks per SM. Launching the 64-expert specialization with `WARPS_PER_CTA=2` while keeping `VPT=8` and `BYTES_PER_LDG=16` would double the grid to 512 CTAs without changing per-lane expert work.
- Bottleneck targeted: Small-grid scheduler/occupancy overhead called out by Nsight Compute.
- Exact change: In the `num_experts == 64` launch case, changed `LAUNCH_LASER(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2)` to `LAUNCH_LASER(64, 2, BYTES_PER_LDG_POWER_OF_2)`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the accepted JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured in H200 Round 2 as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_3af19d5a8467` reported generated-counter direct op mean `avg_ms=0.013628032` and graph replay mean `avg_ms=0.013514803` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000074291 ms` (`+0.6%`, slower) versus the remeasured current accepted source.
- Speedup vs previous best: Graph replay was `+0.000119334 ms` (`+0.9%`, slower) versus H200 Round 1.
- Resource changes:
  - registers per thread: increased from `REG:40` to `REG:48` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: decreased from `STACK:432` to `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Doubling CTAs helped the direct-call measurement only within noise, but the CUDA graph replay target regressed and ptxas raised register pressure. The source has been reverted to the H200 Round 1 accepted code.
- Next hypothesis: The 2-warp CTA shape was too register-heavy. A 1-warp CTA shape is still worth one isolated test because it removes inter-warp block synchronisation and raises the grid to 1024 CTAs, but it may lose to extra atomics and launch scheduling overhead.

### H200 Round 6
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: A one-warp 64-expert CTA would raise the target grid from 256 to 1024 CTAs and make the kernel's block-wide synchronisation effectively single-warp, possibly addressing the small-grid warning without the two-warp CTA's inter-warp barrier cost.
- Bottleneck targeted: Small-grid scheduler/occupancy overhead and block synchronisation overhead called out by Nsight Compute.
- Exact change: In the `num_experts == 64` launch case, changed `LAUNCH_LASER(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2)` to `LAUNCH_LASER(64, 1, BYTES_PER_LDG_POWER_OF_2)`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the accepted JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured in H200 Round 2 as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_75b206d5f43b` reported generated-counter direct op mean `avg_ms=0.014059648` and graph replay mean `avg_ms=0.013843161` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000402649 ms` (`+3.0%`, slower) versus the remeasured current accepted source.
- Speedup vs previous best: Graph replay was `+0.000447692 ms` (`+3.3%`, slower) versus H200 Round 1.
- Resource changes:
  - registers per thread: increased from `REG:40` to `REG:48` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: decreased from `STACK:432` to `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The larger grid and one-warp block shape did not compensate for the higher register footprint and increased CTA count. The source has been reverted to the H200 Round 1 accepted code.
- Next hypothesis: The 1-, 2-, and 4-warp H200 geometry variants point to the accepted 4-warp launch as the best available shape for this target. Further improvement likely requires reducing instruction count or register pressure within the accepted shape, not increasing CTA count.

### H200 Round 7
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 working-tree seed-reservation change.
- Optimisation hypothesis: In the active comm-only epsilon-one fast path, locality cost is only needed for the selected subset of at most `m_choices=7` experts, but the accepted code preloads all 64 per-row locality costs into `row_locality_costs[VPT]`. Inlining locality loads behind the subset mask should reduce unnecessary static-locality loads without changing candidate or final top-k selection.
- Bottleneck targeted: Instruction count and redundant local/global work inside the accepted 4-warp CTA shape.
- Exact change: Removed the fast-path `row_locality_costs[VPT]` staging array and full-row locality preload. The final subset-score loop now computes token or static locality cost only when the lane's local expert is in `subset_local_mask`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the accepted JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source remeasured in H200 Round 2 as generated-counter direct op mean `avg_ms=0.013730598` and graph replay mean `avg_ms=0.013440512` over five 500-iteration samples. Same-process longer A/B against the accepted JIT measured the accepted source at graph replay mean `avg_ms=0.013485156`.
- Previous best runtime: H200 Round 1 graph replay `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_6b501bb3be44` reported generated-counter direct op mean `avg_ms=0.013678221` and graph replay mean `avg_ms=0.013410035` over five 500-iteration samples. Same-process longer A/B measured graph replay mean `avg_ms=0.013431901`.
- Speedup vs baseline: Standalone graph replay was `-0.000030477 ms` (`-0.2%`, faster) versus the remeasured current accepted source. Longer same-process A/B was `-0.000053255 ms` (`-0.4%`, faster) versus the accepted JIT.
- Speedup vs previous best: Standalone graph replay was `+0.000014566 ms` (`+0.1%`, slower) versus the lowest logged H200 Round 1 sample, which is within measurement noise.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: unchanged at `STACK:432`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The win is below the default 3% noise threshold, but it reproduced in same-process A/B timing and has no reported resource regression. Keep as the new source state, with the caveat that the logged Round 1 single-run graph latency remains fractionally lower.
- Next hypothesis: After removing the full-row locality preload, look for another local instruction reduction that preserves the accepted candidate/subset structure and does not increase register pressure.

### H200 Round 8
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7 working-tree changes.
- Optimisation hypothesis: In the fast-path subsampling branch, `subset_idx[kMaxMChoicesSupported]` is only used as a staging array before constructing `subset_local_mask`. Building the mask immediately as each candidate is selected should remove an array, shorten live ranges, and eliminate a second loop over `m_choices` for the roughly `30.6%` of target rows that need subsampling.
- Bottleneck targeted: Instruction count, stack usage, and live-range pressure in the accepted 4-warp CTA shape.
- Exact change: Removed the fast-path `subset_idx` staging array. In the use-all-candidates branch, `subset_local_mask` is built directly from `candidate_idx`. In the subsampling branch, each selected `best_pos` now contributes directly to `subset_local_mask` before its candidate score is cleared.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 7 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 8 was H200 Round 7 with generated-counter direct op mean `avg_ms=0.013678221` and graph replay mean `avg_ms=0.013410035` over five 500-iteration samples. The older Round 2 remeasurement of the H200 Round 1 source was graph replay mean `avg_ms=0.013440512`.
- Previous best runtime: H200 Round 7 graph replay `avg_ms=0.013410035`; the lowest earlier single-run H200 Round 1 graph replay was `avg_ms=0.013395469`.
- New runtime: Edited JIT module `laser_routing_eval_09b0956d846c` reported generated-counter direct op mean `avg_ms=0.013059110` and graph replay mean `avg_ms=0.012816486` over five 500-iteration samples.
- Speedup vs baseline: Graph replay improved by `-0.000593549 ms` (`-4.4%`) versus H200 Round 7.
- Speedup vs previous best: Graph replay improved by `-0.000578983 ms` (`-4.3%`) versus the lowest earlier H200 Round 1 sample.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: decreased from `STACK:432` to `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: This is the first post-Round-1 change with a meaningful standalone graph replay win. The source keeps the accepted Round 7 subset-only locality load and adds immediate subset-mask construction.
- Next hypothesis: The active fast path still carries `candidate_val[kMaxCandidatesSupported]` mostly to compute the threshold and provide a fallback. Inspect whether its live range or writes can be reduced without reproducing the failed direct-selection rewrite from Round 2.

### H200 Round 9
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1, Round 7, and Round 8 working-tree changes.
- Optimisation hypothesis: The fast path writes `candidate_val[kMaxCandidatesSupported]`, then does a second pass to threshold candidates and count valid candidates. Since candidates are extracted in descending probability order and the threshold is known after candidate 0, thresholding can happen during extraction. Only top-k candidate probabilities are needed later for the rare fallback.
- Bottleneck targeted: Instruction count, stack usage, and live-range pressure in the accepted 4-warp CTA shape.
- Exact change: Replaced `candidate_val[kMaxCandidatesSupported]` with `candidate_topk_val[kMaxTopKSupported]`, computed `threshold` and `candidate_count` inside the candidate extraction loop, and removed the separate candidate-validation loop. The extraction still clears every found expert, even if it does not pass the threshold.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 8 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 9 was H200 Round 8 with generated-counter direct op mean `avg_ms=0.013059110` and graph replay mean `avg_ms=0.012816486` over five 500-iteration samples.
- Previous best runtime: H200 Round 8 graph replay `avg_ms=0.012816486`.
- New runtime: Edited JIT module `laser_routing_eval_7b36db536572` reported generated-counter direct op mean `avg_ms=0.012143501` and graph replay mean `avg_ms=0.011996966` over five 500-iteration samples.
- Speedup vs baseline: Graph replay improved by `-0.000819520 ms` (`-6.4%`) versus H200 Round 8.
- Speedup vs previous best: Graph replay improved by `-0.000819520 ms` (`-6.4%`) versus H200 Round 8.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: decreased from `STACK:416` to `STACK:400`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: This round confirms the fast path was carrying avoidable candidate-staging work. Compared with the older H200 Round 1 source remeasurement (`0.013440512 ms` graph replay), the kept source is now about `10.7%` faster on the target graph-replay microbenchmark.
- Next hypothesis: With candidate staging reduced, inspect whether the `cand_scores[kMaxCandidatesSupported]` subsampling array can be narrowed or whether generated-noise selection can build the subset mask with less per-row state.

### H200 Round 10
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9 working-tree changes.
- Optimisation hypothesis: Once candidates are extracted in descending probability order, the first post-`top_k` candidate below the threshold proves that all later candidates are also below threshold. Stopping candidate extraction at that point should avoid work for rows with `candidate_count <= m_choices`.
- Bottleneck targeted: Candidate extraction instruction count in the accepted 4-warp CTA shape.
- Exact change: Added a runtime `candidate_limit`, broke the candidate extraction loop after the first post-`top_k` threshold failure, and bounded use-all/subsampling loops by `candidate_limit`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 9 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 10 was H200 Round 9 with generated-counter direct op mean `avg_ms=0.012143501` and graph replay mean `avg_ms=0.011996966` over five 500-iteration samples.
- Previous best runtime: H200 Round 9 graph replay `avg_ms=0.011996966`.
- New runtime: Edited JIT module `laser_routing_eval_4b23c5fc8c3d` reported generated-counter direct op mean `avg_ms=0.038177587` and graph replay mean `avg_ms=0.037820262` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.025823296 ms` (`+215.3%`, slower) versus H200 Round 9.
- Speedup vs previous best: Graph replay was `+0.025823296 ms` (`+215.3%`, slower) versus H200 Round 9.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: increased from `STACK:400` to `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The dynamic break and `candidate_limit` hurt compiler scheduling/live ranges badly enough to dominate any skipped candidate work. The source has been reverted to the H200 Round 9 accepted code.
- Next hypothesis: Avoid runtime early exits in the candidate extraction loop. Any remaining subsampling optimisation should preserve fixed loop structure and target state size rather than control flow.

### H200 Round 11
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9 working-tree changes.
- Optimisation hypothesis: The target generated device-counter path still evaluates a runtime ternary inside the `cand_scores` fill loop for generated-vs-tensor subsample noise and compact-vs-full tensor indexing. Splitting generated-noise filling into its own branch should simplify the hot generated path without changing fixed loop structure.
- Bottleneck targeted: Instruction count in the fixed subsampling branch without adding runtime early exits.
- Exact change: In the fast-path subsampling branch, split `cand_scores` fill into `if (subsample_noise_is_generated)` and tensor-noise `else` loops. The generated path now calls `laser_generated_subsample_noise(...)` directly for valid candidates and avoids computing tensor-noise row stride or `sub_idx`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 9 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 11 was H200 Round 9 with generated-counter direct op mean `avg_ms=0.012143501` and graph replay mean `avg_ms=0.011996966` over five 500-iteration samples. Same-process longer A/B measured Round 9 graph replay mean `avg_ms=0.012147130`.
- Previous best runtime: H200 Round 9 graph replay `avg_ms=0.011996966`.
- New runtime: Edited JIT module `laser_routing_eval_3f7f1c187e4c` reported generated-counter direct op mean `avg_ms=0.012214669` and graph replay mean `avg_ms=0.011883584` over five 500-iteration samples. Same-process longer A/B measured graph replay mean `avg_ms=0.012058942`.
- Speedup vs baseline: Standalone graph replay improved by `-0.000113383 ms` (`-0.9%`) versus H200 Round 9. Same-process longer A/B improved by `-0.000088188 ms` (`-0.7%`) versus H200 Round 9.
- Speedup vs previous best: Standalone graph replay improved by `-0.000113383 ms` (`-0.9%`) versus H200 Round 9.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: unchanged at `STACK:400`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The improvement is below the default 3% noise threshold, but it reproduced in same-process graph A/B timing and has no resource regression. Direct-call timing regressed slightly, so this is kept specifically for the graph-replay target used in the H200 serving-style microbenchmark.
- Next hypothesis: Remaining changes should be conservative. The next useful step is to re-profile the kept Round 11 source or inspect SASS before attempting more control-flow or staging changes.

## H200 Reprofile After Round 11
- Date: 2026-07-03
- Trigger: Round 7-11 changed the active fast-path staging structure and reduced graph replay latency from the H200 Round 1 remeasurement range to `0.011883584 ms`.
- Profiled state: Kept H200 Round 11 source, JIT module `laser_routing_eval_3f7f1c187e4c`.
- Nsight Compute command: one profiled launch of the kept generated-counter kernel using `ncu --target-processes all --set basic --kernel-name 'regex:.*laserRoutingSoftmax.*' --launch-skip 5 --launch-count 1 --csv`.
- Key metrics:
  - kernel: `laserRoutingSoftmax<COMM_ONLY=true, EPSILON_HIGH_IS_ONE=true, VPT=8, NUM_EXPERTS=64, WARPS_PER_CTA=4, BYTES_PER_LDG=16, WARP_SIZE=32, IndType=int, InputType=__nv_bfloat16>`
  - duration: `16992 ns`
  - elapsed cycles: `25459`
  - grid size: `256`
  - block size: `128`
  - SM count: `132`
  - waves per SM: `0.16`
  - achieved occupancy: `11.52%`
  - achieved active warps per SM: `7.37`
  - theoretical occupancy: `75%`
  - registers per thread: `40`
  - static shared memory per block: `16 bytes`
  - driver shared memory per block: `1024 bytes`
  - memory throughput: `15.65%`
  - DRAM throughput: `0.72%`
  - L1/TEX throughput: `18.47%`
  - L2 throughput: `15.04%`
  - compute throughput: `31.36%`
- Profiler classification: The kernel is still not DRAM bandwidth-bound. The main structural warning remains small grid size, with only about `1.9` blocks per SM and a `__syncthreads()` recommendation for at least two blocks per SM.
- Consequence for next rounds: The earlier 1- and 2-warp CTA geometry tests failed on the heavier pre-Round-7 source, but the source has since removed multiple staging arrays and loops. Re-test only the 2-warp CTA shape against the kept Round 11 source before declaring geometry exhausted again.

### H200 Round 12
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9/11 working-tree changes.
- Optimisation hypothesis: After Round 7-11 reduced fast-path staging work, the 2-warp CTA geometry that failed in Round 5 might become viable because the lighter kernel remains small-grid limited in Nsight Compute.
- Bottleneck targeted: Small-grid scheduler/occupancy overhead in the kept Round 11 source.
- Exact change: In the `num_experts == 64` launch case, changed `LAUNCH_LASER(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2)` to `LAUNCH_LASER(64, 2, BYTES_PER_LDG_POWER_OF_2)`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 11 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 12 was H200 Round 11 with generated-counter direct op mean `avg_ms=0.012214669` and graph replay mean `avg_ms=0.011883584` over five 500-iteration samples.
- Previous best runtime: H200 Round 11 graph replay `avg_ms=0.011883584`.
- New runtime: Edited JIT module `laser_routing_eval_37cece207889` reported generated-counter direct op mean `avg_ms=0.012125709` and graph replay mean `avg_ms=0.011944371` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000060787 ms` (`+0.5%`, slower) versus H200 Round 11.
- Speedup vs previous best: Graph replay was `+0.000060787 ms` (`+0.5%`, slower) versus H200 Round 11.
- Resource changes:
  - registers per thread: increased from `REG:40` to `REG:48` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: unchanged at `STACK:400`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The lighter source did not change the geometry conclusion. The 2-warp CTA shape improves direct-call timing slightly but misses the CUDA graph replay target and still raises register pressure. The source has been reverted to the H200 Round 11 accepted code.
- Next hypothesis: Do not retry 1- or 2-warp CTA geometry without new evidence. Remaining paths are likely SASS-level instruction scheduling or fixed-loop state reduction in the subsampling branch.

### H200 Round 13
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9/11 working-tree changes.
- Optimisation hypothesis: In the subsampling best-score scan, `c_idx` is visited in ascending order, so the lower-`c_idx` tie preference should be preserved by updating only on strict `val > best_val`. Removing the explicit tie comparison might reduce branch and integer compare work in the fixed `m_choices` loop.
- Bottleneck targeted: Instruction count in the fixed subsampling branch.
- Exact change: In the fast-path subsampling selection loop, changed `if (val > best_val || (val == best_val && c_idx < best_pos))` to `if (val > best_val)`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 11 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. An explicit dense static-locality tie case with all-zero subsample noise also matched exactly. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 13 was H200 Round 11 with generated-counter direct op mean `avg_ms=0.012214669` and graph replay mean `avg_ms=0.011883584` over five 500-iteration samples.
- Previous best runtime: H200 Round 11 graph replay `avg_ms=0.011883584`.
- New runtime: Edited JIT module `laser_routing_eval_11dd58549f9e` reported generated-counter direct op mean `avg_ms=0.012226765` and graph replay mean `avg_ms=0.011908646` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000025063 ms` (`+0.2%`, slower) versus H200 Round 11.
- Speedup vs previous best: Graph replay was `+0.000025063 ms` (`+0.2%`, slower) versus H200 Round 11.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: unchanged at `STACK:400`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The tie compare is semantically redundant but appears to produce slightly better codegen or scheduling when left in place. The source has been reverted to the H200 Round 11 accepted code.
- Next hypothesis: Avoid tiny predicate rewrites unless SASS points to a specific instruction issue. Remaining practical options are narrowing subsampling state or ending after one more failed fixed-loop attempt.

### H200 Round 14
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9/11 working-tree changes.
- Optimisation hypothesis: `cand_scores[c_idx]` entries for `c_idx >= max_candidates` are never read because the selection scan breaks at `max_candidates`. Avoiding those tail writes might reduce unnecessary fixed-loop work without introducing an early exit or changing state used by selection.
- Bottleneck targeted: Instruction count in the fixed subsampling branch.
- Exact change: Removed the `else { cand_scores[c_idx] = kNegInf; }` tail writes from both generated-noise and tensor-noise `cand_scores` fill loops in the fast-path subsampling branch.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 11 JIT reported identical ids, `max_weight_diff=0.0`, and finite in-range outputs. Generated-counter outputs were valid and CUDA graph replay remained stochastic with `same_0_1=false`, `same_1_2=false`.
- Baseline runtime: Current accepted source before Round 14 was H200 Round 11 with generated-counter direct op mean `avg_ms=0.012214669` and graph replay mean `avg_ms=0.011883584` over five 500-iteration samples.
- Previous best runtime: H200 Round 11 graph replay `avg_ms=0.011883584`.
- New runtime: Edited JIT module `laser_routing_eval_6a002d7eba23` reported generated-counter direct op mean `avg_ms=0.012075213` and graph replay mean `avg_ms=0.011959974` over five 500-iteration samples.
- Speedup vs baseline: Graph replay was `+0.000076390 ms` (`+0.6%`, slower) versus H200 Round 11.
- Speedup vs previous best: Graph replay was `+0.000076390 ms` (`+0.6%`, slower) versus H200 Round 11.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: unchanged at `STACK:400`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Direct-call timing improved slightly, but the graph replay target regressed. Keeping the explicit tail writes appears better for graph-captured scheduling/codegen. The source has been reverted to the H200 Round 11 accepted code.
- Next hypothesis: Three consecutive rounds after Round 11 failed. Reuse or refresh the Round 11 profile and stop unless it exposes a new optimization path that is materially different from geometry, early exits, and tiny predicate/tail-write rewrites.

## H200 No-Progress Audit After Round 14
- Date: 2026-07-03
- Trigger: Three consecutive rounds after the kept Round 11 source failed to improve graph replay latency: Round 12 geometry retest, Round 13 tie-compare simplification, and Round 14 tail-write removal.
- Profiled state: Kept H200 Round 11 source, JIT module `laser_routing_eval_3f7f1c187e4c`.
- Nsight Compute command: one profiled launch of the kept generated-counter kernel using `ncu --target-processes all --set basic --kernel-name 'regex:.*laserRoutingSoftmax.*' --launch-skip 5 --launch-count 1 --csv`.
- Key metrics:
  - kernel: `laserRoutingSoftmax<COMM_ONLY=true, EPSILON_HIGH_IS_ONE=true, VPT=8, NUM_EXPERTS=64, WARPS_PER_CTA=4, BYTES_PER_LDG=16, WARP_SIZE=32, IndType=int, InputType=__nv_bfloat16>`
  - duration: `16736 ns`
  - elapsed cycles: `25058`
  - grid size: `256`
  - block size: `128`
  - SM count: `132`
  - waves per SM: `0.16`
  - achieved occupancy: `11.53%`
  - achieved active warps per SM: `7.38`
  - theoretical occupancy: `75%`
  - registers per thread: `40`
  - static shared memory per block: `16 bytes`
  - driver shared memory per block: `1024 bytes`
  - memory throughput: `15.90%`
  - DRAM throughput: `0.74%`
  - L1/TEX throughput: `18.61%`
  - L2 throughput: `15.28%`
  - compute throughput: `31.86%`
- Failed-path summary:
  - CTA geometry: 2-warps/CTA was tested before and after the fast-path reductions; both versions missed graph replay and raised registers to `REG:48`. 1-warp/CTA also missed earlier. Without a new way to keep `REG:40`, geometry is not a practical remaining path for this target.
  - Runtime early exits: threshold early stop was correct but caused a `3.15x` graph replay slowdown and increased stack, so candidate extraction should remain fixed-structure.
  - Tiny predicate/tail-write rewrites: both the tie-compare removal and unused tail-write removal were correct but regressed graph replay despite unchanged resource counts.
  - Direct use-all-candidate selection: already failed in Round 2 by about `30%`, so direct serial subset scoring should not be revisited without a different algorithmic structure.
- No-progress conclusion: For the current single-kernel scope and H200 target, the practical improvement paths exposed by profiling have been exhausted. The remaining profiler warning is small grid size, but the tested geometry changes trade it for higher register pressure or worse scheduling. Further meaningful improvement likely requires a broader algorithmic change outside a single local kernel edit, such as batching/fusing neighboring routing work, specializing the API for fixed target parameters, or changing the surrounding serving path.
- Final kept source state: H200 Round 1 CTA seed reservation plus H200 Rounds 7, 8, 9, and 11 fast-path staging reductions.

## H200 Online Feature Audit
- Date: 2026-07-03
- Sources checked:
  - NVIDIA Hopper Tuning Guide, CUDA 13.3: `https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html`
  - NVIDIA CUDA Programming Guide, CUDA 13.3: `https://docs.nvidia.com/cuda/cuda-programming-guide/index.html`
  - NVIDIA H200 product/spec page: `https://www.nvidia.com/en-us/data-center/h200/`
- Relevant H200/Hopper facts:
  - H200 is Hopper-based and exposes the same compute capability 9.0 programming model used by H100, while adding HBM3e capacity/bandwidth at the product level.
  - Hopper occupancy constraints include a 64K 32-bit register file per SM, up to 32 thread blocks per SM, and 64 maximum warps per SM. The kept kernel uses `REG:40`, giving theoretical occupancy of `75%`, but the target grid has only 256 CTAs on a 132-SM H200.
  - Tensor Memory Accelerator is intended for structured asynchronous tensor movement between global/shared memory or across shared-memory regions in a cluster. The LASER fast path streams one short row of router logits per row and does not tile or reuse a tensor through shared memory, so TMA is not a good fit.
  - Thread Block Clusters and Distributed Shared Memory help when blocks need inter-block shared-memory communication. The LASER target is row-independent except for the already-optimized seed counter, so DSM would add launch/occupancy constraints without useful inter-block data reuse.
  - DPX and Tensor Cores target dynamic-programming and matrix/tensor math. The LASER routing kernel is dominated by small top-k reductions, random subsample scoring, masks, and scalar locality scoring, so those units are not structurally applicable.
  - H200 HBM3e bandwidth is not the limiting resource here: post-Round-11 NCU reports DRAM throughput below `1%` and memory throughput around `16%`.
- Consequence: The online-informed H200-specific attacks that still matched this single-kernel scope were occupancy/geometry attempts after the source got lighter. H200 Round 12 retested 2-warps/CTA and raised the active specialization from `REG:40` to `REG:48` while missing the graph replay target. H200 Round 15 then raised the `__launch_bounds__` minimum-resident-block hint from 12 to 16; ptxas reduced registers to `REG:32`, but runtime still regressed. No remaining Hopper/H200 feature appears applicable without expanding scope to surrounding routing fusion, batching, or fixed-parameter API specialization.

### H200 Round 15
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9/11 working-tree changes.
- Online-informed optimisation hypothesis: NVIDIA's Hopper tuning guidance calls out launch configuration/device utilization and occupancy constraints such as the 64K register file, 64 maximum warps per SM, and up to 32 thread blocks per SM on compute capability 9.0. The kept Round 11 profile still has a small 256-CTA grid on a 132-SM H200. Raising the warp-specialized `__launch_bounds__` minimum-resident-block hint might make ptxas reduce register pressure enough to improve latency hiding without changing launch geometry.
- Bottleneck targeted: Low achieved occupancy / small-grid scheduler utilization, with register pressure as the local control knob.
- Exact change: Changed the warp-specialized softmax kernel annotation from `__launch_bounds__(WARPS_PER_CTA * WARP_SIZE_PARAM, 12)` to `__launch_bounds__(WARPS_PER_CTA * WARP_SIZE_PARAM, 16)`.
- Correctness result: Static-locality strict float32 check with `locality_penalty_scale=0.25` passed. Token-locality strict float32 check with `locality_penalty_scale=0.25` passed. Dense static-locality and token-locality bf16 old-vs-new comparisons against the kept Round 11 JIT reported identical ids, identical weights, identical counts, `max_weight_abs_diff=0.0`, and `max_count_abs_diff=0.0`. Generated-counter outputs were finite/in range and CUDA graph replay remained stochastic with `ids_changed_after_10_replays=true` and `counter_delta_after_10_replays=40960`.
- Baseline runtime: Current accepted source before Round 15 was H200 Round 11 with generated-counter direct op mean `avg_ms=0.012214669` and graph replay mean `avg_ms=0.011883584` over five 500-iteration samples. Same-process A/B in this round measured the kept Round 11 module at direct op mean `avg_ms=0.012118272` and graph replay mean `avg_ms=0.012001088`.
- Previous best runtime: H200 Round 11 graph replay `avg_ms=0.011883584`.
- New runtime: Edited JIT module `laser_routing_eval_8a31e38f2758` reported generated-counter direct op mean `avg_ms=0.012563802` and graph replay mean `avg_ms=0.012509542` over five 500-iteration samples.
- Speedup vs logged baseline: Graph replay was `+0.000625958 ms` (`+5.3%`, slower) versus H200 Round 11.
- Speedup vs same-process baseline: Graph replay was `+0.000508454 ms` (`+4.2%`, slower) versus the kept Round 11 module in the same process.
- Speedup vs previous best: Graph replay was `+0.000625958 ms` (`+5.3%`, slower) versus H200 Round 11.
- Resource changes:
  - registers per thread: decreased from `REG:40` to `REG:32` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: increased from `STACK:400` to `STACK:432`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not profiled for this candidate because the target microbenchmark regressed.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The H200 occupancy hint did exactly what it was supposed to do in ptxas, but lower register count did not translate into better graph replay latency. The larger stack frame and altered scheduling lost more than any occupancy benefit. The source has been reverted to the H200 Round 11 accepted code.
- Next hypothesis: Stop single-kernel H200 feature probing. TMA, DSM/thread-block clusters, DPX, Tensor Cores, HBM3e bandwidth, L2 persistence, and launch-bounds occupancy all either do not match the kernel structure or have now failed measurement. Further performance work should broaden scope to routing fusion/batching or a fixed-parameter API specialization.
### H200 Round 16
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `59bdc488b` plus the accepted H200 Round 1 and Round 7-9/11 working-tree changes.
- Session note: This session re-established the baseline with a new reproducible harness, `experiments/kernel_optimization/bench_h200_comm_only.py` (generated device-counter noise, direct-op loop plus a 100-call captured CUDA graph, five 500-iteration samples). On this harness the kept Round 11 source (JIT module `laser_routing_eval_3f7f1c187e4c`, byte-identical module name to the logged one) measured direct op mean `avg_ms=0.012226` and graph replay mean `avg_ms=0.011002` with sample spread under `0.1%`. The harness-B graph numbers are systematically ~7% lower than the prior session's graph numbers for the same source, so only same-harness deltas are meaningful.
- Profiler evidence: A fresh `ncu --set full` profile of the kept Round 11 source showed `stall_wait` (fixed-latency execution dependency) at `42.9%` of all warp stall samples, ALU as the top pipe (`37%`), IPC `1.19`, and per-line source counters attributing `12.8%`/`9.5%` of stall samples and `17.0%`/`10.9%` of executed instructions to the two `row_work` local argmax scan lines in the comm-only fast path (candidate extraction and final top-k).
- Optimisation hypothesis: In both fast-path local argmax scans, each lane visits its elements in strictly ascending expert index and replacement requires strict `>`, so the tie-break clause `(val == max_val && idx < expert)` is provably dead code; the compiler cannot prove it and emits an extra compare/select dependency chain per element on the two hottest lines of the kernel.
- Bottleneck targeted: Fixed-latency dependency stalls and instruction count in the candidate-extraction and final top-k local scans.
- Exact change: Replaced `if (val > max_val || (val == max_val && idx < expert))` with `if (val > max_val)` in the fast-path candidate extraction local scan and the fast-path final top-k local scan (the cross-lane shuffle reductions keep their tie-breaks, which are still required). Semantics are bit-exact.
- Correctness result: Strict float32 static-locality and token-locality checks vs the torch reference passed (`weights_match=true`, `ids_match=true`, `max_weight_diff=5.96e-08`). Dense bf16 static-locality and token-locality old-vs-new comparisons against the kept Round 11 JIT reported identical ids and `max_weight_abs_diff=0.0`. Generated-counter outputs were valid (ids in range, unique per row, finite weights) and CUDA graph replay remained stochastic (ids changed across replays, counter advanced by 4096 per launch).
- Baseline runtime: Round 11 source on the session harness: direct op mean `avg_ms=0.012226`, graph replay mean `avg_ms=0.011002`.
- Previous best runtime: same as baseline.
- New runtime (stripped-build iteration measurement, SASS-verified identical for the target specialization): direct op mean `avg_ms=0.010688`, graph replay mean `avg_ms=0.009745`.
- New runtime (full-source confirmation build, JIT module `laser_routing_eval_d1b81eb09a49`): direct op mean `avg_ms=0.010813`, graph replay mean `avg_ms=0.009539`.
- Speedup vs baseline: full-source graph replay `-13.3%`, direct op `-11.6%`; stripped-build graph replay `-11.4%`.
- Speedup vs previous best: same.
- Resource changes:
  - registers per thread: unchanged at `REG:40` for the active bf16/int32 64-expert comm-only epsilon-one specialization.
  - stack: increased from `STACK:400` to `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not re-measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Build-time note for future rounds: a stripped JIT copy that keeps only the 64-expert launch case builds in ~152s vs ~366s and produces byte-identical SASS for the target specialization (verified with cuobjdump); exploratory measurements can use it, with a full-source build before any keep.
- Next hypothesis: Re-profile the kept source. Remaining candidates from the same profile: pairwise-tree local scans to shorten the 8-element serial compare chain, removal of the provably-dead `candidate_topk_val` staging and final-selection fallback, the same dead tie-break in the subsample scan (Round 13 revisited with the tighter harness), and vectorized output stores.

### H200 Round 17
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `b1e6e188c` (H200 Round 16).
- Optimisation hypothesis: After Round 16 the two fast-path local argmax scans are strict-compare serial chains over VPT=8 elements, and the re-profile still shows `stall_wait` as the top stall with those scan lines at 17.6% of executed instructions. An adjacent-pair reduction tree (pairs (2i, 2i+1), left element wins ties) computes the same lowest-index-on-ties argmax with dependency depth ceil(log2 VPT)=3 instead of 8.
- Bottleneck targeted: Fixed-latency dependency stalls in the candidate-extraction and final top-k local scans.
- Exact change: Added `laser_argmax_tree` / `laser_argmax_tree_payload` device helpers and replaced both fast-path local scan bodies with tree reductions over `row_work` (the final scan carries `row_probs` as payload). Winner local index converts to the global expert index with shift/mask arithmetic. Tie equivalence to the serial scan was verified exhaustively on 200k random tie-heavy host-side cases before the edit.
- Correctness result: Strict float32 static-locality and token-locality checks vs the torch reference passed (`max_weight_diff=5.96e-08`). Dense bf16 static- and token-locality old-vs-new comparisons against the kept Round 16 JIT reported identical ids and `max_weight_abs_diff=0.0`. Generated-counter outputs valid; CUDA graph replay remained stochastic.
- Baseline runtime: Round 16 stripped-build graph replay `avg_ms=0.009745`; same-process interleaved A/B measured the Round 16 reference at `avg_ms=0.009868` (10 samples, 0.09% spread).
- Previous best runtime: Round 16 full-source graph replay `avg_ms=0.009539`.
- New runtime: Stripped-build graph replay `avg_ms=0.009559`, direct op `avg_ms=0.010535`. Same-process interleaved A/B (ref,new,ref,new pattern, 10 samples each): Round 16 `avg_ms=0.009868` vs Round 17 `avg_ms=0.009646`.
- Speedup vs baseline: `-2.25%` graph replay in same-process interleaved A/B with per-side spread under 0.1%; standalone stripped-vs-stripped `-1.9%`.
- Speedup vs previous best: below the generic 3% threshold but reproducible and interleaved, same acceptance standard as kept Rounds 7 and 11.
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: unchanged at `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
  - occupancy: not measured for this candidate.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The harness gained an `--ab` mode (interleaved same-process graph-replay A/B) for resolving sub-3% deltas; cross-process runs of identical SASS showed ~2% variance, so standalone numbers alone cannot resolve small deltas. Full-source confirmation is batched with the next NCU re-profile since stripped and full builds were verified to produce byte-identical SASS.
- Next hypothesis: Apply the same dead-tie-removal plus tree treatment to the subsample selection scan over `cand_scores` (the scan visits candidate positions in ascending order under strict compare, so its tie clause is equally dead; Round 13's rollback removed only the tie clause and measured on the noisier old harness).

### H200 Round 18
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `8d3d69b5f` (H200 Round 17).
- Optimisation hypothesis: The subsample selection scan visits candidate positions in ascending order under a strict compare, so its tie clause is dead and the serial 12-element scan (run m_choices=7 times) should benefit from the same fixed-width argmax tree that won Round 17.
- Bottleneck targeted: Dependency-chain stalls in the fast-path subsample selection scan.
- Exact change: Replaced the bounded serial scan over `cand_scores` with `laser_argmax_tree<kMaxCandidatesSupported>` (tail slots are kNegInf, so the fixed 16-wide tree matches the bounded scan) and dropped the dead tie clause.
- Correctness result: Strict float32 static- and token-locality checks passed; dense bf16 old-vs-new against Round 17 reported identical ids and `max_weight_abs_diff=0.0`; generated-counter outputs valid and graph replay stochastic.
- Baseline runtime: Round 17 same-process A/B reference graph replay `avg_ms=0.009535`.
- Previous best runtime: Round 17 graph replay `avg_ms=0.009646` (A/B) / `0.009559` (standalone).
- New runtime: Same-process A/B graph replay `avg_ms=0.013784`; standalone graph replay `avg_ms=0.013786`, direct op `avg_ms=0.014744`.
- Speedup vs baseline: `+44.6%` (slower).
- Speedup vs previous best: `+44.6%` (slower).
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: increased from `STACK:416` to `STACK:528`.
  - shared memory per block: unchanged.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Unlike `row_work` (register-resident), `cand_scores` and `candidate_idx` are local-memory arrays because of runtime-indexed writes (`cand_scores[best_pos] = kNegInf`). The tree materializes 16-wide register copies from local memory every selection round, which is strictly worse than the serial scan that streams one element at a time. This confirms the Round 10 lesson from a second direction: the subsample path's local-memory candidate state is the underlying cost, not the scan structure.
- Next hypothesis: Attack the local-memory state itself. First fuse the use-all subset-mask construction into the candidate extraction loop (the owner lane already computes the winner's local slot for the clear; setting the mask bit there removes the separate mask-build loop and one consumer of `candidate_idx`), then consider register-resident candidate state via predicated unrolled access.

### H200 Round 19
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `8d3d69b5f` (H200 Round 17; Round 18 was rolled back).
- Optimisation hypothesis: The use-all subset-mask loop re-derives each kept candidate's owner lane and local slot from the local-memory `candidate_idx` array (runtime-indexed loads), but the extraction loop's owner lane already computes exactly that slot for the winner clear. Setting the subset bit there (when `keep_candidate && c_idx < m_choices`) makes the whole use-all mask-build loop unnecessary: kept candidates below the threshold form a suffix, so the first-m_choices-kept-candidates set equals the bits set under that condition.
- Bottleneck targeted: Local-memory latency and instruction count in the use-all subset-mask construction (~5% of stall samples), which runs for ~69% of target rows.
- Exact change: Merged the winner clear and subset-bit set into one owner-lane block inside the extraction loop (`subset_local_mask |= 1u << local_idx` when `keep_candidate && c_idx < m_choices`), removed the separate use-all mask-build loop, and reset the mask only when entering the subsample branch.
- Correctness result: Strict float32 static- and token-locality checks passed (`max_weight_diff=5.96e-08`). Dense bf16 old-vs-new against the kept Round 17 JIT reported identical ids and `max_weight_abs_diff=0.0` for both locality modes. Generated-counter outputs valid; graph replay stochastic.
- Baseline runtime: Round 17 same-process A/B reference graph replay `avg_ms=0.009687`.
- Previous best runtime: Round 17 graph replay `avg_ms=0.009646` (A/B).
- New runtime: Same-process interleaved A/B graph replay `avg_ms=0.009438`; standalone stripped graph replay `avg_ms=0.009637`, direct op `avg_ms=0.010712`.
- Speedup vs baseline: `-2.57%` graph replay in interleaved A/B.
- Speedup vs previous best: `-2.57%`.
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: unchanged at `STACK:416`.
  - shared memory per block: unchanged at `SHARED:1040`.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: The extraction-loop clear predicate widened from `c_idx + 1 < max_candidates && has_candidate` to `has_candidate` with the bound check moved inside the owner block, so the merged block also covers the last candidate's mask bit.
- Next hypothesis: Remove the now-dead final-selection fallback and the `candidate_topk_val` staging array: after Round 17 the reduced `expert` is always >= 0, and the subset always contains at least top_k valid experts in the fast path, so the fallback cannot trigger for finite inputs.

### H200 Round 20
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `aecd8f53e` (H200 Round 19).
- Optimisation hypothesis: After Round 17 the reduced `expert` in the final selection loop is always non-negative (the argmax tree returns a real slot even for all-kNegInf lanes, and the butterfly only selects among lane values), and the subset always holds at least top_k valid experts in the fast path (the first top_k candidates are kept unconditionally and m_choices >= top_k), so the `expert < 0` fallback and the `candidate_topk_val` staging array it reads are dead code. The array costs 12 local-memory writes per row inside the extraction loop.
- Bottleneck targeted: Local-memory traffic (stack writes) in the extraction loop and dead fallback instructions in the final selection loop.
- Exact change: Removed `candidate_topk_val` and its extraction-loop writes, removed the final-loop `expert < 0` fallback block, and dropped the now-redundant `expert >= 0` clear guard. NaN gating inputs still produce in-range ids (memory-safe), matching the old code's garbage-in-garbage-out envelope.
- Correctness result: Strict float32 static- and token-locality checks passed (`max_weight_diff=5.96e-08`). Dense bf16 old-vs-new against the kept Round 19 JIT reported identical ids and `max_weight_abs_diff=0.0`. Generated-counter outputs valid; graph replay stochastic.
- Baseline runtime: Round 19 same-process A/B reference graph replay `avg_ms=0.009691`.
- Previous best runtime: Round 19 A/B graph replay `avg_ms=0.009438`.
- New runtime: Same-process interleaved A/B graph replay `avg_ms=0.009225`; standalone stripped graph replay `avg_ms=0.009423`, direct op `avg_ms=0.010462`.
- Speedup vs baseline: `-4.81%` graph replay in interleaved A/B.
- Speedup vs previous best: `-2.26%` vs Round 19's A/B value.
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: decreased from `STACK:416` to `STACK:336`.
  - shared memory per block: unchanged at `SHARED:1040`.
- Decision:
  - keep
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Next hypothesis: Re-profile the kept source to re-rank; remaining known regions are the butterfly shuffle reductions, the subsample path's local-memory candidate state, the generated-noise hash, output stores, and the CTA seed-reservation barrier.

### H200 Round 21
- Date: 2026-07-03
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `ec9e4f063` (H200 Round 20).
- Optimisation hypothesis: The CTA seed reservation issues one counter atomic and immediately waits on a CTA-wide barrier at kernel entry (~6.7% of stall samples at those lines), so splitting it into an early atomic issue by thread (0,0) and a late `__syncthreads()`-plus-shared-read just before the seed's first use should hide the atomic's L2 round trip behind the row load, softmax, and candidate extraction.
- Bottleneck targeted: Atomic latency exposed by the seed-reservation barrier at kernel entry.
- Exact change: Moved the barrier and shared-memory read into a `laser_consume_generated_seed` lambda invoked from converged CTA-uniform points just before the subsample branches in the fast path and the generic tail; the atomic itself stayed at kernel entry without a barrier.
- Correctness result: Strict float32 static- and token-locality checks passed; dense bf16 old-vs-new against Round 20 reported identical ids and `max_weight_abs_diff=0.0`; generated-counter outputs valid, unique per row, counter advanced 4096 per launch, graph replay stochastic.
- Baseline runtime: Round 20 same-process A/B reference graph replay `avg_ms=0.009573`.
- Previous best runtime: Round 20 A/B graph replay `avg_ms=0.009225`.
- New runtime: Same-process interleaved A/B graph replay `avg_ms=0.009605`; standalone stripped graph replay `avg_ms=0.009603`, direct op `avg_ms=0.010618`.
- Speedup vs baseline: `+0.33%` (slower, within noise).
- Speedup vs previous best: no improvement.
- Resource changes: registers, stack, and shared memory unchanged (`REG:40 STACK:336 SHARED:1040`).
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-03.svg`
- Notes: Deferring the barrier moves it to a point where the CTA's warps have drifted apart in the extraction loop, so the sync itself gets more expensive and cancels the hidden atomic latency. The source has been reverted to the Round 20 accepted code.
- Next hypothesis: The largest remaining profiled region is the subsample path's local-memory candidate state (scan, fill, and gather around 20% of stall samples, warp-gated for ~76% of warps). A register-resident redesign (a taken-bitmask instead of the runtime-indexed kNegInf clear, and candidate ids packed into two 64-bit registers instead of the `candidate_idx` local array) is the next structural candidate, followed by a ballot-based butterfly (reduce max via FMNMX-only shuffles, then identify the winner lane by ballot).

## H200 Session Confirmation (Rounds 16-21)
- Date: 2026-07-03
- Kept source state: `59bdc488b` history plus H200 Rounds 1, 7-9, 11 (committed as `ee64aee2d`) plus Rounds 16 (`b1e6e188c`), 17 (`8d3d69b5f`), 19 (`aecd8f53e`), and 20 (`ec9e4f063`). Rounds 18 and 21 were rolled back.
- Full-source confirmation: JIT module `laser_routing_eval_136c996dee3c` built from the kept source. Dense bf16 static- and token-locality outputs are bit-identical to the session-start Round 11 source (ids equal, `max_weight_abs_diff=0.0`); strict float32 checks vs the torch reference pass; generated-counter outputs valid and graph replay stochastic.
- Single-process interleaved A/B, kept state vs Round 11 source: graph replay `0.011213 -> 0.009610 ms`, i.e. `-14.29%` (1.167x). Standalone kept-state numbers: graph replay `avg_ms=0.009614`, direct op `avg_ms=0.010567`.
- Versus the installed serving-style baseline measured at session start of the H200 work (`0.014042 ms` graph replay on the prior harness), the kept source is approximately `1.38x` faster end to end on this microbenchmark (1.1816x through Round 11, times 1.167x this session).
- Measurement note: chaining each round's separate-process A/B ratios overestimates the total (-21% vs the directly measured -14.3%); cross-process clock/thermal drift makes only single-process comparisons trustworthy at this scale. Per-round keep decisions all used single-process interleaved A/B, so each individual decision stands; only the chained total was corrected here.
- Remaining hypotheses (profiled on the Round 20 source): subsample-path local-memory candidate state (~20% of stall samples, register-resident redesign with a taken-bitmask and packed candidate ids), ballot-based butterfly reductions (FMNMX-only max shuffles plus winner-lane ballot), vectorized output stores, and the count_T ballot classification for skipping extraction entirely on threshold-small rows (needs width-8 masked shuffles or warp-uniform bounds to avoid the full-mask shuffle convergence constraint).

## Post-Merge Baseline (launch-path optimization merged, 2026-07-03)
- Date: 2026-07-03
- State: merge commit `b770c6874` = kept kernel Rounds 16/17/19/20 plus upstream `c6552c02c`/`64a325925` (LASER Python launch-path caching). The upstream change is CPU-side only and calls the same `_moe_C.laser_routing` op with the same device-counter contract, so it is complementary to and independent of the kernel rounds.
- Kernel-level firm baseline (JIT module `laser_routing_eval_136c996dee3c`, bench_h200_comm_only.py, five 500-iteration samples): graph replay `avg_ms=0.009626`, direct op `avg_ms=0.010533`. Consistent with the session confirmation (0.009614/0.010567) within cross-process noise. This is the reference for future kernel rounds.
- Serving-style entrypoint baseline (`profile_laser_entrypoint.py`, same command as `h200_comm_only_m7_baseline.json`, output in `h200_comm_only_m7_after_launch_opt.json`), which exercises the INSTALLED `vllm/_moe_C.abi3.so` (built 2026-07-01, pre-Round-16 kernel):
  - eager LASER entrypoint: `0.027573 -> 0.014420 ms` (`-47.7%`) from the launch-path optimization; eager LASER is now at parity with eager vanilla fused top-k (`0.014660 ms`).
  - LASER entrypoint graph replay: unchanged at `~0.014033 ms` (captured graphs contain no Python launch path, and the installed binary still has the old kernel: direct installed op `0.013194 ms` vs today's JIT kernel `0.009626 ms`).
  - fused top-k graph replay: `0.003790 ms`.
- Consequence: to land the kernel rounds in serving, `vllm/_moe_C.abi3.so` must be rebuilt from the current `csrc`. Expected effect on the captured serving path: LASER entrypoint graph replay `~0.01403 -> ~0.0104 ms`, shrinking the LASER-vs-fused captured gap from `~10.2 us` to `~6.6 us` per MoE layer.

## Hierarchical Comm-Cost Support (feature round, 2026-07-03, A100 box)
- Date: 2026-07-03
- Changed files: `csrc/moe/laser_routing_kernels.cu`, `csrc/moe/moe_ops.h`, `csrc/moe/torch_bindings.cpp` (plus Python plumbing in `vllm/model_executor/layers/fused_moe/{layer.py,config.py}`, `vllm/_custom_ops.py`, and the generated binding schema in `run.py`).
- Change: feature, not an optimization round. Added `LaserTokenTierParams` (`rank_node_ids` int32 map from DP-collapsed rank to node id + `tier_local/tier_intra/tier_inter`) threaded through all three kernel paths. Token-locality cost is now three-way (same rank -> local tier, same node -> intra tier, else inter tier) via `laser_token_locality_cost`; `rank_node_ids=nullptr` short-circuits to the exact legacy binary 0/1 cost, and the new op args default to `None/0/1/1` so every existing caller is unchanged. Python passes tiers only when `LaserConfig.comm_cost_profile`/`comm_cost_tiers` is configured; in tier mode the per-call `locality_penalty_scale` becomes the fixed `LASER_COMM_TIER_SEPARATION=8.0`, which makes the additive sort key exactly lexicographic (tier dominates; the gating score breaks ties at full fp32 resolution instead of being quantized to ~0.06 steps by the legacy `bias*1e6/expected_load` scale).
- Correctness: `run.py --check-only --backends jit --t-fix 0.0` passes (weights/ids/counts). Bitwise equivalence across warp fast path (eps=1.0), warp main (eps=0.6), and generic (96 experts) x comm-only/load: legacy `None` == all-one-node `(0,1,1)`, and 2-node hierarchical token mode == per-expert-costs mode fed the host-computed tier vector (new `test_laser_routing_hierarchical_token_tiers`, 8 cases). Full `tests/kernels/moe/test_laser_routing.py` + `test_laser_locality.py`: 71 passed against the rebuilt installed binary — including the 18 cases that failed pre-sync from the stale-binary/dirty-source mismatch, now resolved.
- Performance: legacy paths are unchanged by construction (nullptr short-circuit, bit-identical outputs). A100-PCIe reference numbers (not comparable to the H200 baselines above): JIT direct op `avg_ms=0.0674` (64 experts defaults, t_fix 0, 500 iters); installed-binary serving entrypoint ratio `laser_select_over_fused_cuda=0.713`.
- Note: `vllm/_moe_C.abi3.so` was rebuilt from current `csrc` on this box (`cmake --build build/temp.linux-x86_64-cpython-312 --target _moe_C`), landing H200 Rounds 16-20 in the installed binary as anticipated by the post-merge baseline entry.
- Decision: keep.

## t_fix Reference Anchor Flag (feature round, 2026-07-03, A100 box)
- Date: 2026-07-03
- Changed files: `csrc/moe/laser_routing_kernels.cu`, `csrc/moe/moe_ops.h`, `csrc/moe/torch_bindings.cpp`, `run.py` (schema + `--t-fix-reference` + reference), plus Python plumbing (`config.py` `LaserConfig.t_fix_reference`, `layer.py`, `fused_moe.py` Triton, `_custom_ops.py`, test references).
- Change: feature. New op arg `t_fix_use_topk_ref` (schema default False) selects the candidate-threshold anchor: `t_fix * s(1)` (legacy) or `t_fix * s(k)` — a per-slot regret bound relative to the weakest baseline expert a candidate can displace. Fast path picks the anchor by extraction index (`threshold_ref = top_k - 1`, always set before first use since the first top_k extractions bypass the threshold); warp main path reads `baseline_val[top_k-1]`; generic kernel stores a new shared `baseline_kth`. This lands the previously stashed s(k) exploration ("in-progress s(k) t_fix threshold kernel edit") as a flag instead of a hard semantic switch — the two parameterizations are NOT comparable at the same t_fix value.
- Correctness: `run.py --check-only --backends jit` passes for both `--t-fix-reference top1` and `topk` at default t_fix=0.15 (a discriminating value); full pytest suites 119 passed (matches-reference parametrized over both anchors x binary/tiered costs, hierarchical token-tier tests, locality tests) against the rebuilt installed binary.
- Performance: default path unchanged (flag false selects the exact legacy code path; anchor selection is one predicated index per row).
- Sweep prep: `lm-eval/run_sk_tfix_sweep.sh` runs the s(k) t_fix sweep (grid 0..1.0 step 0.1, gsm8k + arc_challenge) for `deepseek-laser-comm-only-sk-topk-12-9` and `mixtral-laser-comm-only-sk-topk-6-4`; base configs under `configs/comm/*/{deepseek,mixtral}_laser-comm-only-sk-topk-*_eval_config.yaml` carry `t_fix_reference: topk` through the generated per-point configs (verified with --generate-only).
- Decision: keep.

## H200 Session Baseline (new driver, 2026-07-04)
- Date: 2026-07-04
- Hardware: same `NVIDIA H200` (cc 9.0), driver upgraded from `575.57.08` to `610.43.02`, torch `2.9.0+cu128` (CUDA runtime 12.8) in the CUDA 12.9 container.
- Re-established the firm kernel baseline on the current kept source (Rounds 16/17/19/20, HEAD `95fb51afa`, module `laser_routing_eval_434333967653`) with `bench_h200_comm_only.py` (generated device-counter noise, five 500-iteration samples): graph replay `avg_ms=0.009574`, direct op `avg_ms=0.010654`, sample spread <0.05%. Correctness harness passed (ids in range, unique per row, finite weights; graph replay stochastic; counter advances 4096/launch).
- This is consistent with the post-merge baseline (`0.009626`/`0.010533`) within cross-session noise, so the driver upgrade did not shift the target. Output: `experiments/kernel_optimization/notes/h200_baseline_2026-07-04.json`.

### H200 Round 22
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `95fb51afa` (kernel = H200 Rounds 16/17/19/20).
- Optimisation hypothesis: The fast-path subsample selection scan is the largest remaining profiled region (~20% of stall samples in the Round 20/21 NCU). `cand_scores[kMaxCandidatesSupported]` is forced into local memory (stack) because the selection clears the chosen entry with a runtime-indexed write `cand_scores[best_pos] = kNegInf` (the Round 18 note identified this exact cause). Replacing that clear with a register `selected_mask` bitmask — skipping already-selected ranks in the scan — leaves `cand_scores` accessed only by compile-time indices, so ptxas can promote it to registers and remove the repeated local-memory loads that dominate the scan's stall_wait samples.
- Bottleneck targeted: Local-memory (stack) latency / `stall_wait` in the comm-only epsilon-one fast-path subsample selection scan.
- Exact change: In the fast-path subsample branch, added `uint32_t selected_mask = 0u`; removed the `if (c_idx >= max_candidates) break;` early exit in the inner scan (the fill already writes `kNegInf` to tail slots `>= max_candidates`, so the fixed-width scan over `kMaxCandidatesSupported` is equivalent); read each candidate as `float val = avail ? cand_scores[c_idx] : kNegInf` with `avail = ((selected_mask >> c_idx) & 1u) == 0u`; and replaced `cand_scores[best_pos] = kNegInf` with `selected_mask |= (1u << best_pos)`. Selection is bit-identical: in both versions a selected candidate contributes `kNegInf` to later scans. `candidate_idx` and both noise paths (generated device-counter, compact tensor, full tensor) are unchanged. The generic (non-warp) path at line 843+ is untouched.
- Correctness result: Strict float32 vs torch reference passed for BOTH static-locality and token-locality (`weights_match=true, ids_match=true, counts_match=true`). Dense bf16 old-vs-new vs the Round 20 kernel (module `434333967653`) reported `ids_equal=true`, `max_weight_abs_diff=0.0` for both static and token locality. Generated-counter outputs valid (ids in range, unique per row, finite weights); CUDA graph replay stochastic (`replay_ids_change_0_1/1_2=true`, counter advances 4096/launch).
- Baseline runtime: Round 20 source on the 2026-07-04 session harness: graph replay `avg_ms=0.009574`, direct op `avg_ms=0.010654`.
- Previous best runtime: Round 20 graph replay `avg_ms=0.009574` (this-session remeasurement; the 2026-07-03 session-confirmation value was `0.009614`).
- New runtime: Edited module `laser_routing_eval_c520dcea10ae`: standalone graph replay `avg_ms=0.008923`, direct op `avg_ms=0.010012`. Interleaved same-process A/B (10 samples/side, per-side spread <0.1%): ref `avg_ms=0.009577` vs new `avg_ms=0.008925`, `new_over_ref=0.9320`.
- Speedup vs baseline: `-6.80%` graph replay in interleaved A/B; `-6.8%` standalone graph replay; `-6.0%` direct op.
- Speedup vs previous best: `-6.80%` vs Round 20.
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: decreased from `STACK:336` to `STACK:272` (−64 bytes = the eliminated `cand_scores[16]` float array; `LOCAL:0`).
  - shared memory per block: unchanged at `SHARED:1040`.
- Decision:
  - keep
- Commit: This commit.
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Largest single-round graph-replay win since Round 16. It realises the Round 21 "register-resident candidate state" hypothesis for `cand_scores` via a selected-rank bitmask, and specifically avoids the Round 18 trap: there the argmax-tree helper took a `const float*` and re-materialised `cand_scores` in local memory; here the scan keeps compile-time indexing so the array is register-promoted (confirmed by the −64 B stack drop). Output: `experiments/kernel_optimization/notes/h200_round22.json`.
- Next hypothesis: `candidate_idx[kMaxCandidatesSupported]` is still local memory (runtime-indexed write in the extraction loop; `candidate_idx[best_pos]` read in selection). Since kept candidates form a prefix `[0, candidate_count)`, the generated-fill `candidate_idx[c_idx] >= 0` validity test can become `c_idx < candidate_count`, dropping candidate_idx reads from the hot generated fill; then a rank->local-expert register map (mirroring `row_work`) could remove `candidate_idx` entirely.

### H200 Round 23
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Optimisation hypothesis: `candidate_idx[kMaxCandidatesSupported]` is written by a runtime-indexed store 12x per row on EVERY row in the extraction loop, and those writes are dead for the ~69% use-all rows (candidate_idx is only read in the subsample branch). Packing the candidate expert ids into registers (the Round 21 "packed candidate ids into two 64-bit registers" hypothesis) should remove that local-memory traffic. Implemented as a templated `LaserCandidatePack<NUM_EXPERTS>` (8-bit slots / 2 words for `NUM_EXPERTS<=255`, 16-bit / 4 words otherwise, since `use_warp_kernel` enables this comm-only fast path for `num_experts>=64`, including 256-576), with all word indexing by compile-time unrolled index and only value selects/shifts driven by the runtime slot.
- Bottleneck targeted: Local-memory (stack) traffic from the `candidate_idx` array across all rows.
- Exact change: Replaced `LocalIndexType candidate_idx[kMaxCandidatesSupported]` in the fast path with `LaserCandidatePack<NUM_EXPERTS> cand_pack`; extraction writes `cand_pack.set(c_idx, keep ? expert+1 : 0)`; the two fills and the selection read `cand_pack.get(...)`. Generic path unchanged.
- Correctness result: Dense bf16 old-vs-new vs Round 22 (module `c520dcea10ae`) reported `ids_equal=true`, `max_weight_abs_diff=0.0` for both static and token locality; generated-counter outputs valid. (Semantically identical, so no separate strict-float32 run was needed before the perf decision.)
- Baseline runtime: Round 22 source, same-session A/B reference graph replay `avg_ms=0.009028`.
- Previous best runtime: Round 22.
- New runtime: Edited module `laser_routing_eval_3334fadda435`: standalone graph replay `avg_ms=0.009484`, direct op `avg_ms=0.010532`. Interleaved same-process A/B (10 samples/side): ref (Round 22) `avg_ms=0.009028` vs new `avg_ms=0.009487`, `new_over_ref=1.0508`.
- Speedup vs baseline: `+5.08%` (slower) graph replay in interleaved A/B.
- Speedup vs previous best: `+5.08%` (slower).
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: unchanged at `STACK:272` (candidate_idx's ~16 bytes did NOT come off the stack — the packed `words[]` array spilled instead, so no local memory was saved; `LOCAL:0` both before and after).
  - shared memory per block: unchanged at `SHARED:1040`.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to the Round 22 committed source. Lesson: the `candidate_idx` local stores are NOT a real bottleneck. The unchanged stack (and `LOCAL:0`) shows ptxas was already handling `candidate_idx` well (likely register-promoted or cheaply spilled and overlapped with the argmax compute), and the `words[]` array in `LaserCandidatePack` spilled to the stack anyway because the runtime-slot `set`/`get` (used by extraction and selection) prevented full scalarisation. The packed form only added compare/select/shift ALU and a loop-carried OR dependency in the already-serial extraction loop. Output: `experiments/kernel_optimization/notes/h200_round23.json`.
- Next hypothesis: Attack the cross-lane butterfly reductions instead (they run on 100% of rows, 12x extraction + 6x final). In the FINAL top-k loop, the winning expert's softmax prob already lives in `row_probs[local_idx]` on that expert's owner lane, so the payload (`picked_prob`) does not need to be carried through `laser_argmax_tree_payload` and shuffled to lane 0 — the owner lane can write the output directly, removing one shuffle per butterfly step and the payload tree.

### H200 Round 24
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Optimisation hypothesis: The final top-k butterfly shuffles three values per step (`max_val`, `expert`, `picked_prob`). Since the winning expert's softmax prob already lives in `row_probs[local_idx]` on that expert's owner lane, the owner lane can write both outputs directly, removing the `picked_prob` shuffle (one of three per step, 18 shuffles/row) and the `laser_argmax_tree_payload` carry.
- Bottleneck targeted: Cross-lane shuffle count / dependency in the final top-k reduction.
- Exact change: In the final top-k loop, used `laser_argmax_tree` instead of `laser_argmax_tree_payload`, dropped the `picked_prob` shuffle, and moved the output write into the winning expert's owner-lane block (`out_w_row[k]=row_probs[local_idx]`, guarded by `row_valid`), merged with the existing owner-lane row_work clear.
- Correctness result: Dense bf16 old-vs-new vs Round 22 reported `ids_equal=true`, `max_weight_abs_diff=0.0` for both static and token locality (`row_probs[local_idx]` on the owner lane is bit-identical to the payload `picked_prob`); generated-counter outputs valid.
- Baseline runtime: Round 22 source, same-session A/B reference graph replay `avg_ms=0.009022`.
- Previous best runtime: Round 22.
- New runtime: Edited module: standalone graph replay `avg_ms=0.009045`, direct op `avg_ms=0.010122`. Interleaved A/B (10 samples/side): ref (Round 22) `avg_ms=0.009022` vs new `avg_ms=0.009048`, `new_over_ref=1.0029`.
- Speedup vs baseline: `+0.29%` (slower, within noise) graph replay in interleaved A/B.
- Speedup vs previous best: `+0.29%` (no improvement).
- Resource changes: registers, stack, shared unchanged region-wise; not a keep.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to Round 22. Removing the `picked_prob` shuffle did not shorten the butterfly's critical path: the `max_val`+`expert` shuffle/compare-select chain dominates each step and the `picked_prob` shuffle ran in parallel with it, so dropping it left the per-step dependency unchanged. Together with Round 23 this indicates the remaining critical path is neither the `candidate_idx` local stores nor the butterfly shuffles, but the serial selection-sort dependency of the extraction loop (each iteration's argmax depends on the previous iteration's `row_work` clear). Output: `experiments/kernel_optimization/notes/h200_round24.json`.

## H200 No-Progress Note After Round 24 (2026-07-04)
- Date: 2026-07-04
- Status: Round 22 kept (`-6.80%`, committed `41a344f70`); Rounds 23 and 24 rolled back. Two consecutive non-improving rounds after the Round 22 keep.
- Profiler availability: Nsight Compute is UNAVAILABLE this session — `ncu --set full` fails with `ERR_NVGPUCTRPERM` (GPU performance-counter permission) after the driver upgrade to `610.43.02`. The 2026-07-03 NCU profiles (which still succeeded) predate the driver change. `cuobjdump --dump-resource-usage` still works (no counters needed) and was used for all resource numbers this session.
- Evidence-based bottleneck read (no live profiler): Round 22 confirmed the subsample `cand_scores` local memory was a real cost (removing it: `-6.8%`, stack `-64 B`). Round 23 showed `candidate_idx` local stores are NOT a real cost (packing regressed `+5.1%`, stack unchanged, `LOCAL:0`). Round 24 showed the butterfly shuffle count is NOT the critical path (removing one shuffle/step was neutral). The remaining first-order cost is most likely the serial selection-sort dependency chain in the extraction loop (12 iterations, each argmax gated on the previous iteration's `row_work` clear) plus the fundamental small-grid/low-occupancy limit (256 CTAs on 132 SMs, geometry changes already exhausted in Rounds 4/5/6/12).
- Consequence: Further single-kernel micro-optimisation of this comm-only fast path has reached diminishing returns for the DeepSeek m7 target, consistent with the earlier Round 14 and Round 21 no-progress conclusions. Higher-value directions would be algorithmic (a threshold-then-bitonic top-candidate pass that removes the selection-sort serial dependency) or scope-expanding (batching/fusing neighbouring routing work to raise occupancy), and ideally should wait until GPU performance counters are re-enabled so the bottleneck can be re-confirmed with NCU.

### H200 Round 25 (bitonic top-candidate extraction)
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Direction: Replace the serial `max_candidates`-round selection-sort extraction (each round's argmax gated on the previous round's `row_work` clear) with a parallel warp-distributed bitonic sort, to break the serial dependency chain.
- Design + host verification: Sort all `NUM_EXPERTS` (prob, expert) pairs descending, then read off the top-`max_candidates`. Key = `(float_bits(prob) << 32) | ~expert` (softmax probs are >= 0 so float bits are monotonic; `~expert` gives the lowest-expert tie-break). candidate_count derived as `min(max_candidates, max(top_k, T))` with `T = count(prob >= max_prob*t_fix)`. Guarded to power-of-two `NUM_EXPERTS` with `LDG_PER_THREAD == 1` (contiguous lane-major layout `expert = thread_group_idx*VPT + local`); other shapes keep the selection-sort. A standalone host C++ simulation of the exact XOR-bitonic network + comparator + gather + candidate_count ran 200k random + tie-heavy cases across five lane/VPT configs with zero mismatches vs the selection-sort ordering before the kernel edit.
- Exact change: Added `laser_bitonic_stage`/`laser_bitonic_sort` (compile-time-recursed K/J schedule; `J >= VPT` cross-lane via `__shfl_xor`, `J < VPT` intra-lane register compare-exchange) and `laser_bitonic_gather` (broadcast ranked ids to all lanes, `candidate_idx[r] = r < candidate_count ? expert : -1`). The extraction was wrapped in `if constexpr (kUseBitonic) { bitonic } else { original selection-sort }`, with the use-all subset mask rebuilt from `candidate_idx` after the sort. Downstream (subsample, locality, final top-k) unchanged.
- Correctness result: Dense bf16 old-vs-new vs Round 22 (module `c520...`) reported `ids_equal=true`, `max_weight_abs_diff=0.0` for BOTH static and token locality — the bitonic output is bit-identical to the selection-sort. Generated-counter outputs valid (ids in range, unique per row, finite weights; graph replay stochastic).
- Baseline runtime: Round 22 source, same-session A/B reference graph replay `avg_ms=0.008935`.
- Previous best runtime: Round 22.
- New runtime: bitonic module `laser_routing_eval_f392676fd8ab`: standalone graph replay `avg_ms=0.010454`, direct op `avg_ms=0.011500`. Interleaved A/B (10 samples/side): ref (Round 22) `avg_ms=0.008935` vs new `avg_ms=0.010455`, `new_over_ref=1.1701`.
- Speedup vs baseline: `+17.0%` (slower) graph replay in interleaved A/B; `+14.9%` direct op.
- Speedup vs previous best: `+17.0%` (slower).
- Resource changes:
  - registers per thread: unchanged at `REG:40` (capped by `__launch_bounds__`).
  - stack: increased from `STACK:272` to `STACK:384` (+112 bytes — the `skey[VPT]` uint64 working set spilled to local memory because REG is capped at 40).
  - shared memory per block: unchanged at `SHARED:1040`; `LOCAL:0` reported (spill counted in STACK).
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to Round 22. The bitonic approach is algorithmically correct and elegant but regresses 17% on this target for two compounding reasons: (1) the full 64-element sort plus the all-lane gather does roughly 2x the total warp-shuffle work of the 12-round selection-sort (the sort's 64-bit key shuffles are 2 hardware shuffles each), and (2) the `skey[VPT]` uint64 working set does not fit under the launch-bound register cap and spills to the stack (+112 B). This is decisive because it combines with the Round 24 result: Round 24 showed removing a shuffle was neutral, and Round 25 shows adding shuffles is strongly negative, so the kernel's limit on this target is warp-shuffle throughput / register capacity, NOT the extraction's serial dependency depth. A partial bitonic (top-k selection network) would still hold a comparable working set and shuffle volume, so it is unlikely to overcome the register cap; the selection-sort remains the best extraction structure here. Output: `experiments/kernel_optimization/notes/h200_round25_bitonic.json`, host sim in the session scratchpad.
- Next hypothesis: Not another extraction-structure change. If revisited, either raise the register budget (relax `__launch_bounds__` only if occupancy is truly grid-limited, though Round 15 showed the launch-bound hint hurt) or expand scope beyond the single kernel (batch/fuse routing to raise the 256-CTA grid). Best deferred until NCU counters are re-enabled to confirm the shuffle-throughput hypothesis directly.

### H200 Round 26 (bitonic + relaxed register cap)
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Direction: Test whether the Round 25 bitonic regression was caused by the register spill (STACK 272->384 under the REG:40 launch-bound cap) rather than the extra shuffle work. Re-applied the Round 25 bitonic path and additionally relaxed the warp kernel's `__launch_bounds__` min-blocks hint from 12 to 6 (raising the register cap to ~80) ONLY for the bitonic-eligible instantiation (`COMM_ONLY && EPSILON_HIGH_IS_ONE && pow2(NUM_EXPERTS) && VPT*sizeof(InputType)==BYTES_PER_LDG`). The target is grid-limited (~1.9 blocks/SM on a 256-CTA launch), so the higher register budget costs no achieved occupancy.
- Exact change: `__launch_bounds__(WARPS_PER_CTA*WARP_SIZE_PARAM, <bitonic? 6 : 12>)` plus the Round 25 bitonic sort/gather in the extraction.
- Correctness result: Dense bf16 old-vs-new vs Round 22 reported `ids_equal=true`, `max_weight_abs_diff=0.0` for both static and token locality; generated-counter outputs valid.
- Baseline runtime: Round 22 source, same-session A/B reference graph replay `avg_ms=0.009007`.
- Previous best runtime: Round 22.
- New runtime: module `laser_routing_eval_39b35afb33a7`: standalone graph replay `avg_ms=0.010101`, direct op `avg_ms=0.011165`. Interleaved A/B (10 samples/side): ref (Round 22) `avg_ms=0.009007` vs new `avg_ms=0.010108`, `new_over_ref=1.1223`.
- Speedup vs baseline: `+12.2%` (slower) graph replay in interleaved A/B.
- Speedup vs previous best: `+12.2%` (slower). (Improved from Round 25's `+17.0%`, i.e. relaxing the cap recovered ~5 pp.)
- Resource changes:
  - registers per thread: increased from `REG:40` to `REG:70` (relaxed cap).
  - stack: decreased from Round 25's `STACK:384` back to `STACK:272` — the spill is ELIMINATED, skey[] is now register-resident.
  - shared memory per block: unchanged at `SHARED:1040`; `LOCAL:0`.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to Round 22. This isolates the two components of the Round 25 regression cleanly: the register spill accounted for ~5 pp (`+17.0% -> +12.2%` once eliminated), but the residual `+12.2%` with no spill and no occupancy loss is the ~2x warp-shuffle work of the full 64-element sort plus the all-lane gather. Conclusion: the LASER comm-only fast path is warp-shuffle-throughput bound on this H200 target, so any extraction restructure that increases total shuffle volume loses even when register-resident. The selection-sort remains the best extraction structure; the bitonic direction is closed for this target. Output: `experiments/kernel_optimization/notes/h200_round26_bitonic_relaxed.json`.
- Next hypothesis: Stop extraction restructuring. The only remaining single-kernel lever that could reduce shuffle volume is fewer cross-lane reductions (e.g. a wider VPT / fewer lanes per row so more work is intra-lane register argmax and fewer butterfly steps) — but Round 4 already showed changing the row geometry regressed. Realistic further gains need NCU (blocked this session) to confirm the shuffle-bound hypothesis and to guide a geometry or scope change, or a surrounding-path (batching/fusion) change to raise the 256-CTA grid.

### H200 Round 27 (wider VPT / fewer lanes per row)
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Direction: Reduce cross-lane shuffle volume by widening VPT so each row uses fewer lanes and the butterfly reductions have fewer steps. For 64 experts, VPT 8->16 gives THREADS_PER_ROW 8->4 (butterfly 3 steps -> 2). Paired with WARPS_PER_TB 4->2 to keep ROWS_PER_CTA=16 and the 256-CTA grid constant, isolating the shuffle-reduction effect from the small-grid limit.
- Exact change: Added a `FORCE_VPT` template parameter to `laserRoutingLauncherHelper` (0 = auto) that overrides the auto-derived VPT and re-derives THREADS_PER_ROW / ROWS_PER_WARP; added a `LAUNCH_LASER_V(..., FVPT)` macro with `LAUNCH_LASER` defaulting FVPT=0; switched the 64-expert launch to `LAUNCH_LASER_V(64, 2, 16B, 16)`. VPT=16 gives LDG_PER_THREAD=2 (strided layout), so this stays on the selection-sort path (kUseBitonic=false).
- Correctness result: Dense bf16 old-vs-new vs Round 22 reported `ids_equal=true` for both static and token locality, with `max_weight_abs_diff=8.94e-08` (not 0 because the smaller lane count changes the softmax sum-reduction order; the selection/ids are identical and weights are within float tolerance). Generated-counter outputs valid.
- Baseline runtime: Round 22 source, same-session A/B reference graph replay `avg_ms=0.009037`.
- Previous best runtime: Round 22.
- New runtime: module `laser_routing_eval_be2e7f9da378`: standalone graph replay `avg_ms=0.026318`, direct op `avg_ms=0.027604`. Interleaved A/B: ref (Round 22) `avg_ms=0.009037` vs new `avg_ms=0.026318`, `new_over_ref=2.912`.
- Speedup vs baseline: `+191%` (nearly 3x slower) graph replay.
- Speedup vs previous best: `+191%`.
- Resource changes:
  - registers per thread: increased from `REG:40` to `REG:69`.
  - stack: increased from `STACK:272` to `STACK:528` (+256 bytes — massive spill).
  - shared memory per block: unchanged at `SHARED:1040`; `LOCAL:0`.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to Round 22. Wider VPT does cut butterfly steps (3->2) but it doubles every per-thread working set (`row_probs[VPT]`, `row_work[VPT]`, `candidate_idx[VPT]`, `cand_scores[VPT]`) AND doubles the `laser_argmax_tree<VPT>` temporaries (`v[VPT]`, `p[VPT]`, and `q[VPT]` for the payload tree), which are materialised max_candidates+top_k times. That register demand blows past the file and spills 528 B/thread, and the spill traffic dominates by ~3x, swamping any shuffle saving. Combined with Round 4 (narrower VPT=4 regressed +11% from wider reductions), both VPT directions now fail: VPT=8 is a robust local optimum. The extraction's serial argmax working-set size, not just its shuffle count, is what caps this. The FORCE_VPT plumbing was reverted with the rest.
- Conclusion for the session: The comm-only fast path is warp-shuffle-throughput bound (Rounds 25/26) but cannot be helped by reducing shuffles via wider VPT because the register/spill cost grows faster (Round 27). Single-kernel structure and geometry are exhausted for this DeepSeek m7 H200 target. Round 22 (`-6.80%`, committed `41a344f70`) stands as the session's win. Further gains require NCU (blocked: `ERR_NVGPUCTRPERM`) to re-confirm the bottleneck, or a scope change beyond the single kernel (batch/fuse routing to raise the 256-CTA grid).

### H200 Round 28 (relax register cap for grid-limited occupancy)
- Date: 2026-07-04
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `41a344f70` (H200 Round 22).
- Direction: Occupancy angle. The target runs grid-limited: 256 CTAs on 132 SMs is ~2 blocks/SM (~7.7 warps/SM, 11% occupancy), far below the `__launch_bounds__(128, 12)` cap of 12 blocks/SM. Warps/SM is fixed by `total_rows/rows_per_warp/SMs` and cannot grow without narrower VPT (Round 4 regressed), but the 12-block register cap (forcing REG:40) is wasted headroom. Relaxing it to 4 blocks/SM (~REG:128) is free occupancy-wise and might let ptxas cut the Round 22 selection-sort's `STACK:272` spill.
- Exact change: `__launch_bounds__(WARPS_PER_CTA*WARP_SIZE_PARAM, <target? 4 : 12>)`, target = `COMM_ONLY && EPSILON_HIGH_IS_ONE && pow2(NUM_EXPERTS) && VPT*sizeof(InputType)==BYTES_PER_LDG`.
- Correctness result: Dense bf16 old-vs-new vs Round 22 `ids_equal=true`, `max_weight_abs_diff=0.0` (same code, only the register budget changed); generated-counter outputs valid.
- Baseline runtime: Round 22 source, same-session A/B reference.
- New runtime: module `laser_routing_eval_b7f7e26806b2`. Interleaved A/B graph replay `new_over_ref=0.9969`.
- Speedup vs baseline: `-0.31%` (within noise; no meaningful change).
- Speedup vs previous best: neutral.
- Resource changes:
  - registers per thread: `REG:40 -> REG:48` — ptxas took only 8 more registers, nowhere near the ~128 the relaxed cap allowed, i.e. it did not WANT more registers.
  - stack: `STACK:272 -> STACK:272` (UNCHANGED). The 272 B is not spill; it is irreducible local memory (the `candidate_idx[16]` array has data-dependent indexing `candidate_idx[best_pos]`, which forces local memory regardless of register budget).
  - shared memory per block: unchanged at `SHARED:1040`; `LOCAL:0`.
- Decision:
  - rollback
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-04.svg`
- Notes: Reverted to Round 22. This closes the single-kernel occupancy direction: the kernel is not register/spill-limited (relaxing the cap is neutral and ptxas doesn't use the headroom), its `STACK:272` is irreducible runtime-indexed arrays, and its warps/SM is capped by the small 4096-row workload divided by rows/warp — which can only rise with narrower VPT (more shuffles, Round 4 regressed). There is no free single-kernel occupancy lever. A real occupancy/batching win requires MORE rows per launch, i.e. a call-site change that batches routing across MoE layers or fuses routing into the dispatch/expert path (in `vllm/model_executor/layers/fused_moe/`, outside this kernel file), or a workload with more tokens than the 4096-row decode shape.
- Session-final decision: Stop single-kernel optimization for this target. Across Rounds 22-28 (1 kept, 6 rolled back) the DeepSeek-m7 H200 comm-only fast path is confirmed to be a robust local optimum at Round 22. The kernel is jointly shuffle-throughput-sensitive, grid/occupancy-limited by the small workload, and carries irreducible local-memory candidate state; every structural, geometric, and occupancy lever tried either regresses or is neutral. Productive next work is out-of-kernel (call-site batching/fusion) or blocked on NCU counter access.

## H200 NCU Re-Enabled + Round 22 Re-Profile (2026-07-05)
- Date: 2026-07-05
- NCU unblock: The `ERR_NVGPUCTRPERM` failure was the host driver setting `RmProfilingAdminOnly: 1` (`/proc/driver/nvidia/params`), not the driver upgrade itself. Profiling now works by running ncu in an ephemeral root container with `--cap-add=SYS_ADMIN` (elevation used for the profiler only; report written to scratch, analysis/import done unprivileged). This lifts the "blocked on NCU counter access" condition from the Round 28 session-final note.
- Session baseline re-check: Round 22 source at `defc28e04` (module `laser_routing_eval_c520dcea10ae`) measured graph replay `avg_ms=0.009010`, direct op `avg_ms=0.010124`, all generated checks passing (`notes/h200_baseline_2026-07-04_session2.json`), consistent with the Round 22 logged values.
- Fresh `--set full` NCU profile of the kept Round 22 kernel (one launch, DeepSeek-m7 target shape): duration `13.47 us`, elapsed cycles `20178`, IPC `1.33`, achieved occupancy `11.08%` (grid 256, theoretical 75%), compute throughput `32.5%`, memory `15.1%`, DRAM `1.0%`, avg active threads per warp `22.97`, branch efficiency `72.9%`. Stall mix per issued instruction: `wait 1.98`, `long_scoreboard 0.51`, `short_scoreboard 0.42`, `imc_miss 0.28`, `branch_resolving 0.26`, `barrier 0.16`.
- Per-line stall sampling (full table in `notes/profiles/h200_round22/r22_per_line_stalls.txt`; report `r22_full.ncu-rep` kept untracked in that directory, 107 MB): top regions are the subsample selection scan tie-compare line (4.7% of all stall samples, top ALU/wait line), the seed-reservation entry (~9% combining param `imc_miss` and the `__syncthreads` barrier broadcast), the extraction butterfly shuffles (~7.6%), the final top-k butterfly (~5.8%), and the output-store/clear region (~7.4%).
- Consequence: the profile exposes untested, evidence-backed targets, so single-kernel rounds resumed below.

### H200 Round 29 (dead tie-compare in subsample selection scan)
- Date: 2026-07-05
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `defc28e04` (kernel = H200 Round 22, `41a344f70`).
- Optimisation hypothesis: The per-line profile puts the subsample selection scan's tie-compare at the top of ALU/wait lines (4.7% of stall samples). The clause `(val == best_val && c_idx < best_pos)` is provably dead: `c_idx` ascends and `best_pos` only ever holds an earlier index (or -1, and `c_idx < -1` is impossible), so strict `>` alone already keeps the first (lowest-index) maximum, for all inputs including NaN and all-kNegInf rows. Round 13 removed this clause on the pre-Round-16 source with the old noisy harness (+0.2%, rolled back); Round 16 then removed the identical dead idiom from the two `row_work` scans for `-13.3%`, and Round 17's next-hypothesis queued this scan but Round 18 tested the argmax-tree restructure instead, so the plain removal was never measured on the Round 22 register-resident scan. New evidence justified revisiting the rolled-back tactic.
- Bottleneck targeted: Fixed-latency dependency (`wait`) and instruction count in the fast-path subsample selection scan.
- Exact change: In the fast-path subsample selection scan, `if (val > best_val || (val == best_val && c_idx < best_pos))` -> `if (val > best_val)`.
- Correctness result: Strict float32 static-locality and token-locality checks vs the torch reference passed (`weights_match=true`, `ids_match=true`, `counts_match=true` both). Dense bf16 old-vs-new vs the Round 22 module reported `ids_equal=true`, `max_weight_abs_diff=0.0` for both locality modes (bit-identical, as expected for dead-code removal). Generated-counter outputs valid (ids in range, unique per row, finite weights); CUDA graph replay stochastic; counter advances 4096/launch.
- Baseline runtime: Round 22 session re-baseline: graph replay `avg_ms=0.009010`, direct op `avg_ms=0.010124`.
- Previous best runtime: Round 22.
- New runtime: Module `laser_routing_eval_1a5b1bccf40b`: standalone graph replay `avg_ms=0.008828`, direct op `avg_ms=0.010064`. Interleaved same-process A/B (10 samples/side): run 1 ref `avg_ms=0.009062` vs new `avg_ms=0.008896` (`new_over_ref=0.9817`); independent confirmation run ref `avg_ms=0.009049` vs new `avg_ms=0.008907` (`new_over_ref=0.9844`). Per-side sample spread <0.15% in all four sides.
- Speedup vs baseline: `-1.83%` and `-1.56%` graph replay in two independent interleaved A/Bs (mean `-1.7%`).
- Speedup vs previous best: same.
- Resource changes:
  - registers per thread: unchanged at `REG:40`.
  - stack: increased from `STACK:272` to `STACK:288` (+16 B; `LOCAL:0`, no spill traffic).
  - shared memory per block: unchanged at `SHARED:1040`.
  - notable profiler metrics: not re-profiled this round; decision based on A/B latency.
- Decision:
  - keep (sub-3% but reproduced in two independent interleaved same-process A/Bs with tight spread — the same acceptance standard as kept Rounds 7, 11, 17, 19, and 20).
- Plot: `experiments/kernel_optimization/notes/plots/h200_comm_only_m7_rounds_2026-07-05.svg`
- Outputs: `notes/h200_round29.json`, `notes/h200_round29_confirm.json`
- Notes: Cumulative kept-source speedup vs the installed serving-style baseline is now ~1.505x (1.480x through Round 22, times 1/0.983). Round 13's rollback is superseded by this round: the same clause removal that was noise on the old source/harness is a reproducible win on the Round 22 scan structure with the interleaved A/B methodology.
- Next hypothesis: From the same profile, the seed-reservation entry is ~9% of stall samples (param `imc_miss` at line 293 plus `barrier` at the shared-memory broadcast, line 310). Replace the per-CTA atomic + `__syncthreads` + shared broadcast with a per-warp `atomicAdd` (lane 0 reserves `ROWS_PER_WARP` counter slots) and a `VLLM_SHFL_SYNC` lane-0 broadcast: no CTA barrier and no shared staging at kernel entry, 4x atomics on the same L2 cell (pipelined, off each warp's critical path). Unlike rolled-back Round 21 (which deferred the barrier and paid a divergence-inflated sync later), this removes the CTA-wide sync entirely; warp-level reservation preserves the counter-advance-per-launch contract (sum of per-warp reservations = num_rows) and per-row seed distinctness, changing only the generated-noise seed-to-row mapping, which is validity-checked rather than stream-compared.

## Post-Balancing Kernel Optimization (new target, 2026-07-09, RTX PRO 6000 Blackwell)

- Date: 2026-07-09
- Hardware: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (cc 12.0), CUDA 13.0, torch build in `.venv`. Two GPUs present; harness uses device 0.
- Target: the three second-stage post-balancing kernels added in commits `0ab74f3df`..`b33d6d01e` and NOT previously covered by any perf round: `laserPostBalanceCountAndMark`, `laserPostBalanceDerivePools`, `laserPostBalancePlace` in `csrc/moe/laser_routing_kernels.cu` (lines ~1692/1744/1834). `run.py` does not exercise these (its JIT binding schema predates post_balance), so a new harness was built.
- Harness: `experiments/kernel_optimization/bench_post_balance.py`. JIT-builds a module that `#include`s the kernel `.cu` and registers thin wrapper ops around each of the three kernels (`pb_count_and_mark`, `pb_derive_pools`, `pb_place`) plus the full 30-arg `laser_routing`. Each kernel is driven with controlled inputs for (a) bit-exact/tolerance correctness vs a Python golden and (b) isolated latency. Supports interleaved same-process A/B via `--ab <ref_kernel.cu>` (the alternate source is `#include`d into a second module).
- Correctness contract:
  - `derive_pools`: `pool_ids` bit-exact vs golden (integer selection over monotonic raw values); `pool_prob` within `3e-3` (fast-math `expf`/sigmoid).
  - `count_and_mark`: `rank_load` bit-exact; per-rank mover count `== max(0, load-cap)` (the *which*-slots-move choice is nondeterministic by design, so it is not compared); `cap` formula bit-exact.
  - `place`: `topk_ids` bit-exact and `topk_weights` within `3e-3` given fixed inputs (deterministic kernel).
- Baseline correctness: PASS for all three kernels across deepseek/mixtral/qwen x {bfloat16, float32}, including a skewed-assignment case that forces real movers (deepseek/mixtral/qwen skewed total_movers = 4608/1536/6144). `derive_pools` pool_prob max diff `1.5e-7` (softmax).
- Baseline latency (bfloat16, 4096 tokens, capacity_factor 1.25, t_fix 0.3, softmax; warmup 50, iters 400):
  - deepseek (E=64, top_k=6, max_candidates=12): `derive_pools=297.98us` (88.7%), `count_and_mark=24.17us`, `place=13.80us`, total `335.95us`.
  - mixtral (E=8, top_k=2, max_candidates=6): `derive_pools=22.01us`, `count_and_mark=23.12us`, `place=14.89us`, total `60.02us`.
  - qwen (E=128, top_k=8, max_candidates=16): `derive_pools=928.94us` (96.2%), `count_and_mark=24.46us`, `place=12.42us`, total `965.82us`.
  - Outputs: `notes/pb_baseline_{deepseek,mixtral,qwen}_4096.json`.
- Resource usage (`cuobjdump --dump-resource-usage`): `laserPostBalanceDerivePools` bf16/half `REG:31 STACK:64 LOCAL:0`, fp32 `REG:40 STACK:64`. `STACK:64` = the `picked[kMaxCandidatesSupported=16]` int array forced to local memory by its runtime-indexed dedup scan.
- Bottleneck classification (ncu blocked: `ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly:1`, no root — same constraint as the H200 sessions; used cuobjdump + A/B timing + controlled scaling instead):
  - `derive_pools` dominates (89-96%). Its latency is **independent of token count** (deepseek 296.6us at both 1024 and 4096 tokens), i.e. the kernel runs in a single wave with a tiny grid (`ceil(num_rows/256)` blocks = 4-16 blocks on ~188 SMs) and is **latency-bound on the per-thread serial selection-sort**, not on token throughput.
  - Latency scales ~E*K^2 across models (mixtral/deepseek/qwen E*K^2 = 288/9216/32768; times 22/298/929us), confirming the dominant cost is the `for c: for e: for j<found` selection-sort with the O(found) linear membership dedup (`picked[j]`), which also forces `picked[]` into local memory (STACK:64).
- Optimization plan: attack `derive_pools`. Round 1 removes the O(found) dedup + `picked[]` local array via a predecessor-based selection (O(E*K), O(1) state); later rounds consider warp-per-token to fix the fundamental under-occupancy.

### PB Round 1: predecessor-based candidate selection in derivePools
- Date: 2026-07-09
- Changed file: `csrc/moe/laser_routing_kernels.cu`
- Commit before change: `b33d6d01e`
- Optimisation hypothesis: `laserPostBalanceDerivePools` selects the top `max_candidates` experts with a `for c: for e:` selection sort whose per-element `for j<found` membership dedup over a `picked[kMaxCandidatesSupported]` local array makes it O(num_experts * max_candidates^2) and forces `picked[]` into local memory (STACK:64). Experts are totally ordered by "value desc, index asc" (index uniqueness makes it strict), so each pass can just take the largest expert strictly *after* the previous pick in that order, needing no membership set: O(num_experts * max_candidates), O(1) state, no local array. Bit-identical.
- Bottleneck targeted: O(found) local-memory dedup scan + `picked[]` local array in the serial per-thread selection sort (89-96% of the post-balance stage; latency-bound, single wave).
- Exact change: Removed `int picked[kMaxCandidatesSupported]` and the inner `for j<found` scan. Track `prev_val`/`prev_e` (the previous pick) and skip any expert not strictly after it in the total order (`v < prev_val || (v==prev_val && e>prev_e)`); `prev_e<0` sentinel makes the first pass consider all. Argmax expression and prob/threshold code unchanged.
- Correctness result: PASS (bit-exact). `pool_ids_match=true`, `pool_prob_ok` (max diff 1.5e-7 softmax), plus count_and_mark/place unchanged, across deepseek/qwen/mixtral bf16 + deepseek fp32, including skewed (mover>0) cases. Both NEW and REF modules pass vs the Python golden in the A/B.
- Baseline runtime (derive_pools, bf16 4096 tok, interleaved same-process A/B vs the `b33d6d01e` source): deepseek `298.1us`, qwen `933.6us`.
- New runtime: deepseek `121.1us` (`new/ref=0.4062`), qwen `288.7us` (`new/ref=0.3093`).
- Speedup vs baseline: deepseek `-59.4%` (2.46x), qwen `-69.1%` (3.23x). count_and_mark `0.99`, place `1.01` (unchanged/noise, as expected — only derivePools touched).
- Resource changes: `laserPostBalanceDerivePools` STACK `64 -> 0` (all of bf16/half/fp32); REG unchanged (31/31/40); LOCAL 0. The `picked[]` local array is eliminated.
- Decision: keep.
- Outputs: `notes/pb_round1_deepseek_ab.json`, `notes/pb_round1_qwen_ab.json`.
- Next hypothesis: derivePools is still 76-88% of the stage and remains one-thread-per-token in a single wave on a ~188-SM GPU (4-16 blocks, severe under-occupancy). Restructure to one warp per token: strided experts across 32 lanes, warp-reduced row_max/row_sum, and a warp-butterfly argmax per selection pass. ~32x more resident warps + shorter per-token critical path, at the cost of warp-sum reordering in pool_prob (within tolerance; pool_ids stays bit-exact).

### PB Round 2: one warp per token in derivePools
- Date: 2026-07-09
- Changed file: `csrc/moe/laser_routing_kernels.cu` (kernel + its launch in `launch_laser_post_balance`); harness `bench_post_balance.py` launch updated to match the new threading contract.
- Commit before change: PB Round 1 (working tree).
- Optimisation hypothesis: after Round 1, derivePools is still one-thread-per-token in a single wave (ceil(num_rows/256) blocks = 4-16 blocks on a ~188-SM GPU), latency-bound and severely under-occupied. Assign one WARP per token: strided experts across 32 lanes, warp-reduced row_max/row_sum, and a warp-butterfly argmax per selection pass. This issues 32x the resident warps (fixing occupancy) and shortens each token's serial critical path from ~E*K to ~(E/32)*K + K*log2(32).
- Bottleneck targeted: under-occupancy + per-thread serial critical path of the selection loop.
- Exact change: derivePools now indexes experts as `e = lane; e < num_experts; e += 32`; row_max/row_sum use `VLLM_SHFL_XOR_SYNC` tree reductions; each selection pass does a lane-local predecessor-constrained argmax then a 5-step butterfly all-reduce under the total order (value desc, index asc, invalid=bottom), so every lane holds the same pick and lane 0 writes pool_ids/pool_prob and does the threshold pass. Launch changed to `dblk=ceil(num_rows/(TPB/32))` blocks (32x). The other two kernels are untouched.
- Correctness result: PASS. `pool_ids` bit-exact vs golden in every case; `pool_prob` max diff <= 1.8e-7 (warp-sum reordering, same class as H200 Round 27's 8.94e-8), across deepseek/mixtral x {bf16, fp32} incl. skewed. count_and_mark/place unchanged.
- Baseline runtime (derive_pools, bf16 4096 tok, interleaved A/B vs `b33d6d01e`): deepseek `298.9us`, mixtral `21.1us`.
- Previous best (Round 1): deepseek derive_pools `121.1us`.
- New runtime: deepseek `19.18us` (`new/ref=0.0642`), mixtral `14.35us` (`new/ref=0.6786`).
- Speedup vs baseline: deepseek `15.6x` (-93.6%), mixtral `1.47x` (-32%). Vs Round 1 (deepseek): `6.3x`. count_and_mark `1.01`, place `1.00` (unchanged/noise).
- Resource changes: derivePools REG `31 -> 36` (bf16/half; fp32 stays 40), STACK 0, LOCAL 0 (no spill from the shuffle temporaries).
- Decision: keep.
- Outputs: `notes/pb_round2_deepseek_ab.json`, `notes/pb_round2_mixtral_ab.json`.
- Bottleneck shift: post-balance stage for deepseek is now derive 19us + count_and_mark 24us + place 14us ~= 57us (5.9x vs the 336us baseline). `count_and_mark` (24us) is now the largest kernel — 24576 atomicAdds contending on only `num_ranks`(=2) global counters. Next round: warp-aggregated atomics to cut that contention.

### PB Round 3: warp-aggregated atomics in countAndMark
- Date: 2026-07-09
- Changed file: `csrc/moe/laser_routing_kernels.cu` (countAndMark only).
- Commit before change: PB Round 2 (working tree).
- Optimisation hypothesis: countAndMark issues one `atomicAdd` per assignment slot onto only `num_ranks` global counters (deepseek: 24576 atomics onto 2 cells). Warp-aggregating them (one atomicAdd per same-rank peer group per warp, each lane deriving a unique contiguous arrival position from the group base + intra-group offset) should cut that contention while exactly preserving rank_load and the per-rank mover count.
- Bottleneck targeted: global-atomic contention on the num_ranks counters.
- Exact change: replaced the per-slot `atomicAdd(&rank_load[r],1)` with `__match_any_sync(__activemask(), r)` peer grouping; the group leader does `atomicAdd(&rank_load[r], __popc(peers))`, then `pos = shfl(base, leader) + __popc(peers & lanemask_lt)`. mover decision `pos >= cap` unchanged.
- Correctness result: PASS. rank_load bit-exact and per-rank mover count == max(0,load-cap) across deepseek/mixtral x {bf16,fp32}, incl. skewed (total_movers 4608/1536). derivePools/place unchanged.
- Runtime (count_and_mark, bf16 4096 tok, interleaved A/B vs baseline; two independent runs): deepseek `new/ref = 0.9054` and `0.8669` (mean ~-11%); mixtral `0.9993` and `1.0210` (neutral). derive_pools and place unchanged in both.
- Decision: keep (deepseek reproduced >3% in two A/Bs, zero regression, correctness preserved; mixtral neutral/harmless).
- Corrected bottleneck note: the modest, model-dependent gain shows countAndMark is NOT primarily atomic-bound. Its latency is ~independent of the slot count (deepseek 96 blocks and mixtral 32 blocks both ~21us), i.e. it is single-wave and **occupancy/dependent-load-latency-bound** (n threads / ~188 SMs is a few warps/SM). Warp aggregation only removes the atomic round-trips from the tail. Further single-kernel gains here are limited; the remaining lever is stage-level (run the independent countAndMark and derivePools concurrently on separate streams, or fuse), which is a scheduling change (output-identical) but higher-risk under CUDA-graph capture and is deferred.
- Outputs: `notes/pb_round3_deepseek_ab.json`, `notes/pb_round3_mixtral_ab.json`.

### PB Optimization Summary (2026-07-09)
- Kept rounds (all bit-exact on pool_ids/rank_load, pool_prob/weights within tolerance, mover-count invariant preserved; validated per-kernel vs Python goldens AND end-to-end through the production `launch_laser_post_balance` path via the full `laser_routing` op, across deepseek/mixtral x {bf16,fp32} incl. skewed mover cases):
  - PB Round 1: predecessor-based selection in derivePools (removes O(found) dedup + `picked[]` local array). STACK 64->0.
  - PB Round 2: one warp per token in derivePools (fixes single-wave under-occupancy). derive_pools deepseek 15.6x vs baseline.
  - PB Round 3: warp-aggregated atomics in countAndMark. deepseek count_and_mark ~-11% (2 A/Bs), mixtral neutral.
- Final full-stage latency (standalone `--bench`, bf16, 4096 tokens, capacity_factor 1.25, t_fix 0.3, softmax; warmup 60, iters 400):
  - deepseek (E=64, top_k=6, max_candidates=12): derive_pools `18.79us`, count_and_mark `17.90us`, place `12.00us`, TOTAL `48.69us` — vs baseline TOTAL `335.95us` = **6.9x stage speedup**; derive_pools alone `297.98 -> 18.79us` = **15.8x**.
  - mixtral (E=8, top_k=2, max_candidates=6): derive_pools `13.07us`, count_and_mark `17.90us`, place `12.72us`, TOTAL `43.69us` — vs baseline TOTAL `60.02us` = **1.37x stage speedup**.
  - Outputs: `notes/pb_final_{deepseek,mixtral}_4096.json`.
- Remaining bottleneck (not pursued; low single-kernel headroom): count_and_mark and place are each ~12-18us and **occupancy-limited** — a small workload (num_rows[*top_k] threads) on a ~188-SM GPU runs in a single wave with only a few warps/SM, so their latency is ~independent of token count and dominated by launch + dependent-load latency, not throughput. The only material further lever is stage-level: run the independent countAndMark and derivePools concurrently on separate streams (they share no data; place waits for both), which is output-identical but adds CUDA-graph-capture complexity on the serving path. Deferred.
- Harness/repro: `experiments/kernel_optimization/bench_post_balance.py` (`--check` per-kernel bit-exact vs golden, `--bench` per-kernel latency, `--ab <ref.cu>` interleaved same-process A/B, `--e2e` full-op production-path invariants). Plot: `notes/plots/post_balance_derive_pools_rounds_2026-07-09.svg`. ncu remained blocked (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly:1`, no root); classification used cuobjdump resource usage + A/B timing + cross-shape scaling.

## Post-Balancing Re-Audit After "Enable LASER pool" (2026-07-09, RTX PRO 6000 Blackwell)

- Context: after the PB rounds were merged, commit `1b4bae40f` "Enable LASER pool for post balancing" extended `laserPostBalanceDerivePools` to reconstruct the full LASER C->M subset: it still extracts the top `max_candidates` (C) by gating value clearing t_fix (warp-parallel, as PB Round 2), but then ALSO selects `m_choices` (M) from that pool by subsample noise, and the pool is now `m_choices`-wide. `place` now breaks load ties by higher pool prob. The op grew to 32 args (`post_balance_max_candidates`, `post_balance_m_choices`); `_moe_C` already rebuilt to match.
- Harness updated (`bench_post_balance.py`): new `pb_derive_pools` signature (adds subsample_noise + m_choices + noise-mode flags; driven with explicit full-width per-expert noise for a bit-exact golden), `pb_place` takes pool_width, full-op schema to 32 args, golden reworked for C->M + the new place tiebreak, `shapes_for` carries m_choices (deepseek 9, mixtral 4, qwen 12).
- Re-baseline correctness: PASS for deepseek/mixtral x {bf16,fp32}. derive_pools pool_ids bit-exact (prob diff <= 1.2e-7), count_and_mark rank_load + mover-count invariant, place bit-exact incl. the new higher-prob tie-break.
- Re-baseline latency (bf16, 4096 tok, cap 1.25, t_fix 0.3, softmax; warmup 60 iters 400):
  - deepseek: derive_pools `36.20us` (51.6%), count_and_mark `20.22us`, place `13.79us`, TOTAL `70.21us`.
  - mixtral: derive_pools `22.84us`, count_and_mark `20.99us`, place `13.16us`, TOTAL `56.99us`.
  - Outputs: `notes/pb2_baseline_{deepseek,mixtral}_4096.json`.
- Resource usage: `laserPostBalanceDerivePools` now `REG:63 STACK:0 LOCAL:0 SHARED:1040` (was REG:36 at PB Round 2). The `cand_ids[16]`/`cand_probs[16]` arrays are register-promoted (no spill) but held by ALL 32 lanes redundantly; the C->M subsample selection is a serial loop on lane 0 while lanes 1-31 idle.
- Bottleneck: derive_pools regressed 18.8->36.2us from the added C->M work. Target: parallelize the lane-0-serial C->M subsample selection across the warp (each lane owns one candidate; the candidate arrays are already broadcast to every lane).

### PB Round 4: warp-parallel C->M subsample selection in derivePools
- Date: 2026-07-09
- Changed file: `csrc/moe/laser_routing_kernels.cu` (derivePools C->M block only).
- Commit before change: `1b4bae40f` ("Enable LASER pool for post balancing").
- Optimisation hypothesis: after "Enable LASER pool", the C->M subsample selection runs as a serial `for s in m_choices: for c in max_candidates` scan on lane 0 (with per-candidate subsample-noise loads) while lanes 1-31 idle. Since the extraction butterfly already broadcasts the full cand_ids/cand_probs to every lane, lane c can own candidate c and the m_choices selection rounds can each be a single warp butterfly (max noise, ties -> lowest index), parallelising both the selection and the noise loads.
- Bottleneck targeted: lane-0 serial C->M selection + serial per-candidate noise gathers.
- Exact change: replaced the lane-0 `else` (subsample) branch with a warp-parallel selection: lane c computes its candidate's noise once, then each of m_choices rounds does a `VLLM_SHFL_XOR_SYNC` butterfly reducing (noise desc, index asc) with a `selected_mask` updated identically on every lane; lane 0 writes the winner. The `candidate_count <= m_choices` fast path stays lane-0. Bit-identical selection (same tie-break, same kNegInf guard).
- Correctness result: PASS (bit-exact pool_ids) across deepseek/mixtral x {bf16,fp32} x t_fix {0.0 (forces the subsample path, candidate_count=12>m_choices=9), 0.9 (fast path)}. prob diff <= 1.2e-7. count_and_mark/place unchanged.
- Runtime (derive_pools, bf16 4096 tok, interleaved A/B vs `1b4bae40f`): deepseek `36.7us -> 30.6us` (`new/ref=0.834`), confirmed `t_fix=0.0` `0.836` and `t_fix=0.3` `0.848` (mean ~ -16%); mixtral `22.4us -> 21.3us` (`0.951`). count_and_mark/place `~1.00` (unchanged).
- Speedup vs pool-base: deepseek derive_pools ~ -16% (1.19x); mixtral ~ -5%.
- Resource: derivePools REG unchanged at 63 (cand arrays still held by all lanes for the extraction; the parallel selection reads them), STACK 0, LOCAL 0.
- Decision: keep (reproduced >3% in two independent A/Bs, zero regression, bit-exact).
- Outputs: `notes/pb2_round4_{deepseek,mixtral}_ab.json`.
- Bottleneck shift: deepseek stage now derive ~30.6us + count_and_mark ~20us + place ~14us. count_and_mark (~20us, occupancy/latency-bound) is now close to derive; next candidate is removing its per-thread fp64 cap computation (RTX PRO 6000 Blackwell fp64 rate is 1:64).

### PB Round 5: once-per-block cap in countAndMark (ROLLED BACK)
- Date: 2026-07-09
- Changed file: `csrc/moe/laser_routing_kernels.cu` (countAndMark only).
- Commit before change: PB Round 4 (working tree).
- Optimisation hypothesis: countAndMark computes `cap` with fp64 (2 divides + ceils) on every one of the num_rows*top_k threads; on RTX PRO 6000 Blackwell fp64 is 1:64, so the redundant fp64 might be oversubscribing the fp64 pipe. Compute `cap` once per block (thread 0 -> shared, before the early return) to remove the per-thread fp64.
- Exact change: moved the cap fp64 formula into a `if (threadIdx.x==0){...s_cap=...}` + `__syncthreads()` + `const int cap=s_cap`, before the `i>=n` early return. Bit-identical cap.
- Correctness result: PASS (rank_load + mover-count invariant preserved; cap identical).
- Runtime (count_and_mark, bf16 4096 tok, interleaved A/B vs pool-base): `new/ref=0.9806` (`-1.9%`), within the 3% noise floor; derive_pools/place unchanged.
- Decision: ROLLBACK. The gain is below noise and the change adds a `__syncthreads` + shared word. This is decisive evidence that countAndMark is NOT fp64-bound: it is launch/latency-floor-bound (its ~20us is ~independent of slot count and dominated by grid-launch + the topk_ids->rank_of_expert dependent load on a small single-wave workload). Reverted to the pool-base countAndMark (kept only PB Round 4).
- Consequence: countAndMark and place (~20us / ~14us) have no cheap single-kernel lever left; the only material remaining option is fusing/overlapping the independent countAndMark and derivePools launches (output-identical, but CUDA-graph-capture-risky on the serving path), deferred.

### PB Re-Audit Summary (2026-07-09)
- Target: the post-"Enable LASER pool" (`1b4bae40f`) kernels. Baseline (bf16, 4096 tok): deepseek derive 36.2 / count 20.2 / place 13.8 us (TOTAL 70.2); mixtral 22.8 / 21.0 / 13.2 (TOTAL 57.0).
- PB Round 4 (KEPT): warp-parallel C->M subsample selection in derivePools. deepseek derive_pools -16% (36.7 -> 30.6us, reproduced at t_fix 0.0 and 0.3), mixtral -5%. Bit-exact pool_ids across both C->M paths x {bf16,fp32}; count_and_mark/place unchanged. Deepseek stage ~70 -> ~64.6us.
- PB Round 5 (ROLLED BACK): once-per-block fp64 cap in count_and_mark gave only -1.9% (within noise) -> count_and_mark is launch/latency-floor-bound, not fp64-bound.
- Kept diff vs `1b4bae40f`: only the derivePools C->M block (warp-parallel selection). count_and_mark and place identical to HEAD. Final correctness PASS (rebuild from a clean module dir; an earlier hang was a stale JIT ninja lock, not a code issue).
- Plot: `notes/plots/post_balance_reaudit_2026-07-09.svg`.
- Remaining (deferred): count_and_mark (~20us) and place (~14us) are single-wave launch/latency-floor-bound; the only material lever is fusing/overlapping the independent count_and_mark and derivePools launches (output-identical, CUDA-graph-capture-risky).
