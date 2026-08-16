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
  tokens toward experts local to the token's owner rank (binary local/remote on
  a single node; `minimize_fanout` trims all-to-all peer fan-out). **Planned:
  extend to hierarchical (intra_node / inter_node) locality tiers for multi-node
  deployment.** Gain source: less cross-GPU all-to-all traffic → lower
  dispatch/combine time.

## Tuning & evaluation conventions

- **Only tune `t_fix`; keep `epsilon_high = 1`.** With ε=1 LASER triggers on
  every token, so `t_fix` alone sets the accuracy-preserving candidate-pool
  width (larger `t_fix` = tighter pool = safer accuracy, less rebalancing
  freedom).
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
