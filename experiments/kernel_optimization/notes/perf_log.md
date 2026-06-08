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
- Direction: Fix DeepSeek `t_fix=0` comm-only quality collapse by preserving baseline top-k in the LASER subset.
- Sweep evidence: `lm-eval/tfix-sweeps/deepseek-laser-comm-only-e06-t03-12-7/tfix-0-eps1-results/results_all_tasks.json` was produced at commit `86d52bb5d` with `epsilon_high=1.0`, `t_fix=0.0`, `max_candidates=12`, `m_choices=7`, `comm_cost_only=true`. Completed task scores collapsed versus the local DeepSeek baseline: GSM8K flexible extract `0.0500379` versus `0.438969`, ARC-Easy accuracy `0.392677` versus `0.672559`, and ARC-Challenge accuracy `0.267918` versus `0.419795`. MMLU failed because the local API server stopped accepting connections (`ConnectionRefusedError`), which is separate from routing quality.
- Root cause: For `t_fix=0`, the threshold admits all experts, candidate selection keeps the top `C` experts by probability, and the existing subsample can randomly drop baseline top-k experts. DeepSeek uses `top_k=6` and `m_choices=7`, so one unlucky omitted baseline expert leaves only one extra slot and can heavily perturb routing.
- Single change made: When `t_fix <= 0.0f`, seed the final subset with the baseline top-k experts first, then use `subsample_noise` only to fill the remaining `m_choices - top_k` slots. The change was applied to both the warp-specialized CUDA path and the generic CUDA fallback. Positive `t_fix` paths keep the previous subset semantics.
- Correctness check: A custom DeepSeek `t_fix=0` CUDA/JIT check against the new baseline-preserving reference passed for static locality and token-locality with `weights_match=true`, `ids_match=true`, and max absolute weight difference `5.960464477539063e-08`. A non-comm-only `t_fix=0` CUDA/JIT check also passed with `weights_match=true`, `ids_match=true`, `counts_match=true`, and max absolute weight difference `4.470348358154297e-08`.
- Regression check: The unchanged DeepSeek `t_fix=0.4` strict float32 stock-reference check passed with `weights_match=true`, `ids_match=true`, `counts_match=true`.
- Target benchmark result: Fixed DeepSeek `t_fix=0` bf16 JIT timing reported `avg_ms=0.028339168`, `p50_ms=0.028000001`, and `p90_ms=0.028928000`. The stock runner's correctness flags are stale for this exact `t_fix=0` semantic change and still compare against the old unsafe subset reference.
- Decision: Accepted.
- Commit: This commit.
- Plot: Not updated; this is a correctness/quality fix for the `t_fix=0` edge rather than a performance optimization round.
