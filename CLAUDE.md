# CLAUDE.md

General repository guidelines live in [AGENTS.md](AGENTS.md) (structure, build,
style, testing, PRs). The notes below govern LASER serving-gain work
specifically.

## Commits

- **Never add Claude as a co-author.** Commit messages must not carry a
  `Co-Authored-By: Claude ...` trailer.

## LASER serving-gain work

LASER (Load- and Score-based Expert Routing) extends vLLM's fused-MoE stack.
Two variants are the focus for **serving gains**; benchmarking and tuning
should center on them:

- **LASER load = post-balancing-only** (`post_balance_only`; sweep mode
  `post-balance-only`; result folder `laser-pb-only`; label `TopK+PB`). Plain
  top-k first-stage assignment in one comm-only launch, then a hard EP-rank
  post-balancing stage sheds slots from ranks over
  `capacity = ceil(post_balance_capacity_factor * mean_rank_load)` into each
  token's accuracy-bounded LASER candidate pool. Gain source: caps the
  straggler EP rank → lower MoE step time under load imbalance. `ep_size > 1`
  only.
- **LASER comm = locality** (`comm_cost_only` + `enable_locality`). Routes
  tokens toward experts local to the token's owner rank; `minimize_fanout` trims
  all-to-all peer fan-out. **Hierarchical (local / intra_node / inter_node)
  tiers are now the default** whenever the deployment spans more than one node,
  because crossing a node boundary is the expensive hop and charging it the same
  as any remote rank leaves most of the reduction unclaimed. A single-node
  deployment silently keeps the binary local/remote cost — with one node
  `inter_node` can never apply, so the tiers would collapse to it anyway. Set
  `comm_cost_tiers` explicitly (e.g. `intra_node == inter_node`) to force flat
  costs across nodes. Gain source: less cross-GPU all-to-all traffic → lower
  dispatch/combine time.
  **EPLB integration (implemented 2026-08-31; evaluation pending):** **on by
  default** whenever EPLB runs with a comm-aware LASER arm —
  `placement_policy` defaults to `auto`, which resolves to `rank_pinned` when
  any MoE layer requests locality (comm-only / comm-tail / explicit
  `enable_locality`) and to `balanced` otherwise; set
  `--eplb-config '{"placement_policy": "balanced"}'` to opt out. Still needs
  `num_redundant_experts >= EP size`. **Replica-only:** normal experts keep
  static linear homes (vanilla EP layout) and are never rearranged; every
  spare slot is demand-pinned (`pins_per_rank` defaults to -1 = all; a
  positive value caps pins, rest greedy) with replicas of the hottest
  experts *non-local to that rank* — per-rank send-side demand from the
  existing unsynced load window, re-picked at every rearrange, judged
  against the constant homes so pins can't oscillate; inter-node demand
  weighted higher on multi-node. Localizes the frozen head that comm/comm-tail
  routing can never move, at zero accuracy cost; dispatch already prefers the
  local replica and LASER costs refresh on rearrange. Design + status:
  `experiments/writeup/eplb_pinning/eplb_pinning_design.md`.
- **LASER comm-tail = comm-aware routing of the top-k TAIL only**
  (`comm_tail_only`; sweep mode `comm-tail`; result folder `laser-comm-tail`;
  label `TopK+CommTail`). Implies `comm_cost_only` + `enable_locality` +
  `locality_stratified_pool`, and defaults `freeze_top_slots` to
  `round(0.75 * top_k)`. Where LASER comm lets any slot move and so needs a
  tight `t_fix`, comm-tail pins the slots whose reassignment costs the most
  score mass and spends the freed budget on a much wider pool, which is where
  the locality headroom is. Gain source: same as LASER comm, but several times
  more of it — measured 27.7% (deepseek) / 18.3% (qwen) inter-node reduction at
  8 nodes versus 5.8% / 4.1% for LASER comm (all MoE layers, 8 nodes × 4 GPUs).

## Tuning & evaluation conventions

- **Only tune `t_fix`; keep `epsilon_high = 1`.** With ε=1 LASER triggers on
  every token, so `t_fix` alone sets the accuracy-preserving candidate-pool
  width (larger `t_fix` = tighter pool = safer accuracy, less rebalancing
  freedom).
- For **LASER comm-tail** the pair to tune is `freeze_top_slots` (as a fraction
  of `top_k`, not a count — the same count guards 4 of deepseek's 6 slots but
  only 4 of qwen's 8) and `t_fix`. They barely interact: below `t_fix ≈ 0.05`
  the threshold stops binding because `m_choices` takes over, and above
  ≈ 0.15 the pool is too narrow for locality to choose from and the gain
  collapses toward top-k. Useful range 0.02–0.15; 0.75 × `top_k` frozen at
  `t_fix` 0.02–0.05 is the unified setting that passes on both models.
- **"Scores" / "maintaining performance" = lm-eval accuracy results.** A `t_fix`
  setting is acceptable only if lm-eval accuracy stays at parity with the
  top-k baseline.
- Serving-gain magnitude tracks baseline **EP-rank load imbalance** (drives the
  load/post-balance variant) and baseline **remote-assignment fraction** (drives
  the comm/locality variant).

## Hardware / environment

- Box: 2× RTX PRO 6000 Blackwell (96 GB each). Serving uses DP=2 + EP with
  `deepep_high_throughput`; `deepep_low_latency` is pathologically slow here.
- Models cached under `HF_HOME=~/data/huggingface`. Wired MoE models:
  `mixtral`, `deepseek`, `qwen`, `llama4` (see
  `experiments/utils/laser_common.py::MODEL_ROUTING_CONFIGS`).
- Activate `.venv` before running (`source .venv/bin/activate`).
