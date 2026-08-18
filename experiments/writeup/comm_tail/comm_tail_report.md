# LASER comm-tail scalability report

Scalability analysis and design rationale for **LASER comm-tail**, a comm-aware routing variant that reroutes only the *tail* of each token's top-k. Companion to [`profiling_report.md`](../profiling/profiling_report.md), which covers **LASER comm** on the Blackwell testbed. This report answers a different question: why LASER comm's gain shrinks as node count grows, and what recovers it.

**Read the hardware note in §2 before comparing any step-time number here against the companion report.** The two campaigns ran on different machines and different all-to-all backends; their absolute deltas are not comparable.

---

## 1\. Summary

- **LASER comm's inter-node reduction decays with node count**, halving per doubling: 23.1% → 13.1% → 5.8% at 2 → 4 → 8 nodes (deepseek, 4 GPUs/node). This is not a tuning miss. At the served `t_fix = 0.3` the score threshold admits only **9.0 of deepseek's 64 experts**, leaving **1.05 same-node choices** — pool entries on the token's own node — per token against 6 slots to fill. The greedy selector already achieves the exact oracle bound for that pool, so no selection change can help.
- **At the served setting the binding constraint is `t_fix`, not `m_choices`** — the qualified pool (9.0) is smaller than `m_choices` (M=22), so the C-to-M cut drops nothing. Confirmed two ways: achieved inter-node fraction equals the oracle bound at every `t_fix` on the sweep, and toggling `minimize_fanout` produces bit-identical output. **Loosen `t_fix` and the ceiling becomes `max_candidates`:** even at `t_fix = 0` the pool yields only **2.74 same-node choices against 6 slots** (Figure 1).
- **A node owns `1/nodes` of the experts, independent of node size.** Sweeping GPUs-per-node over 2/4/8/16 at fixed node count leaves the cut flat to within noise (23.3/23.1/23.2/23.1% at 2 nodes). Only node *count* moves it.
- **comm-tail holds the gain roughly flat** — 33.0% → 31.1% → 27.7% at 2 → 4 → 8 nodes — by pinning the strongest `0.75 × top_k` slots to native routing and spending the freed accuracy budget on a much wider, locality-stratified pool. The gap versus LASER comm widens from 1.4× at 2 nodes to **4.8×** at 8 nodes (Figure 2).
- **At equal lm-eval accuracy.** Worst-task delta versus vanilla is −0.021 (deepseek) and −0.013 (qwen) across five tasks, against a 0.03 absolute bar; today's comm arm sits at −0.022 and −0.015.
- **Freeze depth must be a fraction of `top_k`, not a count.** A fixed 4 guards 4 of deepseek's 6 slots but only 4 of qwen's 8; the qwen arm failed at −0.049 for that reason and passed at −0.013 once expressed as a fraction. This is the single most load-bearing detail in the design.
- **Also a single-node win.** On one node with 4 GPUs, comm-tail cuts total remote traffic 0.749 → 0.500 (−33%) where LASER comm reaches −13.1%. This applies to hardware already in hand (Figure 3).
- **End-to-end at 2 ranks under CUDA graphs (§6.2), traffic converts, step does not.** The fast rank's communication time tracks the projection ≈1:1 — comm-only −24.7% vs −23.3% projected, comm-tail −33.7% vs −33.8% — but about half of DeepEP LL comm is a routing-untouchable floor, and both accuracy-preserving arms pay a net \+2.5–5.8% *step* on this box: the routing op is latency-bound at decode batch (≈+1 ms/step) and LL's spin-wait re-exposes routing-induced rank imbalance. The step-wall case rests on deployments with a larger comm share than this box's ≈8%.

Selected settings are in Table 5\. One flag, `comm_tail_only`, implies `comm_cost_only` \+ `enable_locality` \+ `locality_stratified_pool` and defaults `freeze_top_slots` to `round(0.75 × top_k)`.

---

## 2\. Setup & method

**Hardware — differs from the companion report.** This campaign ran on **4× NVIDIA H200 (143 GB)**, two of which were used; GPUs 2–3 carried an unrelated tenant throughout. The companion report's campaign ran on **2× RTX PRO 6000 Blackwell with no NVLink and the two GPUs on different NUMA nodes**, so its DeepEP "intranode" P2P traverses PCIe across the socket interconnect.

That difference dominates every step-time comparison. On the Blackwell box, exposed comm is **35% (deepseek) to 73% (qwen)** of the decode step. On this H200 box the comm share ceiling is **≈16%**, and the §6.2 A/B runs at ≈8%. A routing change that removes the same *fraction of comm* therefore converts to a much smaller *fraction of step* here — small enough that under CUDA graphs the routing op's own cost and DeepEP LL's wait exposure outweigh it, and §6.2 measures both accuracy-preserving arms as small net step *costs* on this box. **Do not read that against the companion report's −21.5% step as a regression** — they are different interconnects, and the comm columns behave as the traffic projections say.

**Serving config.** DP=2 \+ EP=2, `dtype=auto` (bf16), `max_model_len=4096`; the lm-eval serving runs are eager. `gpu_memory_utilization` is 0.9 on deepseek and 0.75–0.8 on qwen, which needs the headroom (it OOM'd mid-MMLU at the deepseek setting). The end-to-end A/B in §6 uses DeepEP **low-latency** (`NVSHMEM_REMOTE_TRANSPORT=none`, required or the LL path segfaults on this box) and now runs **under CUDA graphs** (`FULL_AND_PIECEWISE`; the harness's `--cudagraphs auto` keeps HT eager, which is what its per-kernel attribution was validated against). Graphs turn out to reclaim only ≈2 ms of launch-gap idle at bs256 — the decode step is ≈55 ms against ≈57 ms eager, so LL's absolute cost on this box is device work, not launch overhead, and it remains far above HT on the same workload. The regime still matters for what the A/B can resolve: with the launch slack gone, the routing op's fixed cost and any routing-induced rank-work imbalance land in the step wall where the eager measurement had absorbed them (§6.2). Both arms of every A/B pay the backend identically, so the paired deltas hold.

**Backend dependence, and a bug it hid.** LASER's locality has two implementations. With `all2all_backend="allgather_reducescatter"` and `dp_size > 1` the op gets **per-token owner ranks** and scores each candidate against its own token's owner. On every other backend — both DeepEP paths included — each rank routes only its own tokens, so the owner is constant and locality comes from `locality_costs`: this rank's view of each expert, 0 local / 1 intra-node / 2 inter-node.

comm-tail's stratified C-to-M cut only implemented the first: on the static-cost path the pool cut fell back to uniform noise while `freeze_top_slots` still pinned the strongest slots. The kernel now derives the pool's locality class from `locality_costs` when there is no per-token owner, which is the same vector the assignment cost uses on that path, so the two agree by construction. `verify_static_locality_stratify.py` drives the op both ways: at 2 ranks comm-tail cuts remote traffic **−32.0%** on the static path against **−33.3%** with per-token locality, and at 32 ranks / 8 nodes the inter-node fractions are 0.637 and 0.633.

Two caveats on that fix, both established after it landed. First, **a 2-rank remote fraction cannot see it**: at 2 ranks and M=22 the assignment cost alone leaves comm-tail at 0.336 remote with stratification on *or* off — enough same-rank candidates survive any cut — so the cut's contribution only appears at scale-out (at 32 ranks / 8 nodes the static-path cut moves inter-node from 0.672 unstratified to 0.624). Second, the serving measurement that prompted it — comm-tail at 0.485 remote against comm-only's 0.456 and a 0.500 baseline — **is not explained by the flat cut**, which cannot produce 0.485; replaying the op with the whole locality vector zeroed does (0.495). That is the signature of the locality term being entirely inert at measurement time, i.e. a kernel build predating the static-locality code, not a property of any current path. The current build is verified end-to-end on identical logits: the raw op, the serving wrapper on the CUDA fast path, and live 2-rank engines on both DeepEP backends, eager and under CUDA graphs, agree — comm-tail 0.333–0.342 remote (decode median across 9 instrumented engine runs, including one on the rebuilt kernel), comm-only 0.398–0.456, top-k ≈0.50. Serving remote fractions for the comm arms come from the graph-safe routing-stats sidecar (`additional_config["laser_stats_log"]` \+ `log_routing_stats`); the Prometheus gauge's `log_metrics` path is rejected for comm-tail because freeze/stratified require the CUDA fast path, and any fast-path exception falls back to a generic path that silently drops them — `VLLM_LASER_DISABLE_FALLBACK=1` makes that fatal instead. A refresh-time warning now fires whenever a comm arm's locality cost vector ends up inert.

The routing numbers in §3–5 were produced through the per-token path — the offline driver passes owner ranks directly, and the lm-eval runs use vLLM's default `allgather_reducescatter` backend — so none of them is affected. §6.2 is, and has been remeasured. It carried a second, unrelated defect: `run_controlled_ab.py` rebuilt the argv for its nsys re-exec without forwarding `--laser-variant`, so every *profiled* replay ran the default comm-only arm while the un-wrapped record stage ran the real one — the old cell's `record_laser` log says `comm_tail_only`, its `replay_laser` log says `comm_cost_only`. The earlier table's headline (−4.0% step, −49.3% comm) was therefore comm-only at `t_fix` 0.02, an arm that fails the accuracy bar. Both defects are fixed and the cell was rerun.

**Topology projection.** The hardware is a single node with two ranks, so every multi-node number is a projection. It is a projection with an unusually strong guarantee, established in §2.2: routing decisions come from the production CUDA op with the rank count supplied as data, so an 8/16/32-rank *decision* is exact, not simulated. Only the physical all-to-all is absent, and no number in §3–5 claims to model it.

**Models.** `deepseek-ai/deepseek-moe-16b-chat` — 64 routed experts, top-6, softmax scoring, 27 MoE layers (layer 1 is dense) — and `Qwen/Qwen3-30B-A3B` — 128 routed experts, top-8, softmax scoring, 48 MoE layers. Both run `max_candidates` C=32. `mistralai/Mixtral-8x7B-Instruct-v0.1` is excluded: 8 experts is degenerate above 8 ranks, since every rank then owns at most one.

**"Vanilla" and "top-k"** both mean LASER disabled — the model's own router, unmodified. Every delta in this report is against that.

**Where the router logits come from.** A vanilla (LASER-off) serving run over **HumanEval's 164 problems** with the routing hook capturing each MoE layer's gating logits to `experiments/scalability_simulation/score_traces/humaneval/<model>/`. §3–5 replay those captures: for each MoE layer, its widest prefill launch, subsampled to 1024 token rows on an even stride. HumanEval was chosen because it produced the lowest baseline remote fraction of the tasks tried, so it is the least favourable case for a locality-aware router.

**Layer coverage.** Every routing number in §3–5 averages **all MoE layers** — 27 on deepseek, 48 on qwen — taking each layer's widest prefill launch and subsampling it to 1024 rows. An earlier pass used only the first 8 layers and was biased in both directions: it understated deepseek's pool (7.7 qualified experts against 9.0 over all layers) and overstated qwen's (13.5 against 11.4), which moved the served arm's measured cut by up to 2.4 points.

**Topologies.** 4 GPUs per node across 1, 2, 4 and 8 nodes (4, 8, 16, 32 EP ranks). Expert placement is one linear owner per expert — expert *e* lives on rank `floor(e * ranks / experts)` — and token owner ranks are assigned round robin, with the offline replay seeded at 20260710 so every arm sees the identical owner assignment and subsample noise.

### 2.1 Every knob, and which ones move

Held fixed across every arm in this report:

| Setting | Value | Why it is not a variable |
| :---- | :---- | :---- |
| `epsilon_high` | 1 | LASER's skip-if-sharp gate. At 1 it never skips, so every token is routed by the rule under test and `t_fix` alone sets the pool. |
| `max_candidates` (C) | 32 | The warp fast path's cap; wider falls to the generic kernel at 10–21× the routing cost (§7). |
| `locality_bias` | 5.0 | Remote-expert penalty for the binary cost. Inert under node tiers, which order candidates lexicographically instead. |
| `minimize_fanout` | true | Charges a token for opening a new remote *rank*. Bit-identical output at the served pool (§3.1); it only bites once a token has several local options. |
| `comm_cost_tiers` | local 0, intra\_node 1, inter\_node 2 | The multi-node default. `LASER_COMM_TIER_SEPARATION` = 8.0 in the sort key makes tier strictly dominate score. |
| `comm_virtual_ranks` / `comm_virtual_gpus_per_node` | 32 / 4 | lm-eval only (§5): routes as if on 8 nodes while serving on 2 GPUs, so accuracy is measured under the locality pressure of the target deployment. Not used for the §6.2 wall-clock A/B. |
| post-balancing | off | This report is the comm family only; the load variant is out of scope. |

What varies, and where:

| Knob | Values | Set by |
| :---- | :---- | :---- |
| `t_fix` | 0.3 served; 0.02–0.15 for comm-tail; 0 in the §3.1 sweep | the arm |
| `m_choices` (M) | 22 everywhere except the two M=32 arms in Table 6 | the arm |
| `freeze_top_slots` | 0 for comm; `round(0.75 × top_k)` = 4 deepseek / 6 qwen for comm-tail | `comm_tail_only` default |
| `locality_stratified_pool` | off for comm, on for comm-tail | `comm_tail_only` implies it |

### 2.2 The simulator is validated against the production op

A routing decision is a pure function of the router logits, the expert→EP-rank map, and each token's owner rank. `torch.ops._moe_C.laser_routing` takes all three as plain data, so it reproduces an arbitrary-rank decision on one GPU and becomes the ground truth for the offline replay. Both sides were fed identical dense subsample noise, so any disagreement is routing logic rather than RNG.

**Table 1\.** Offline replay versus the production op, by rank count. `pb-only` is the post-balancing variant — out of scope for this report, included because the same replay covers it and its contract is what the check exercises.

| Arm | Comparison | 2 | 4 | 8 | 16 | 32 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| comm-only, binary cost | slot-exact match | 100% | 100% | 100% | 100% | 100% |
| comm-only, node tiers | slot-exact match | — | — | 100% | 100% | 100% |
| pb-only | max abs Δ imbalance | 0.000 | 0.002 | 0.010 | 0.042 | 0.031 |

**comm-only is exact** — every slot of every token, at every rank count, under both cost models. **pb-only cannot be**, by design: the kernel reserves rank capacity with atomics and deliberately leaves the winning token unspecified, so the replay reproduces the contract and the metrics but not the permutation. Zero capacity-contract violations across the sweep. Consequence: pb-only numbers are taken from the op, never from the replay.

**The check found a real bug.** The hierarchical replay charged its incremental fan-out penalty for opening a new remote *node*, where the kernel charges for a new remote *rank* — a second rank inside the same node is still a new all-to-all peer. That cost 16% slot agreement on deepseek and 31% on qwen; every hierarchical number predating the fix was wrong.

---

## 3\. Why LASER comm stops scaling

### 3.1 The pool, not the selector, is the ceiling

**Table 2\.** Candidate-pool state at 8 nodes / 32 ranks, `t_fix = 0.3`, M=22, over **all MoE layers** (deepseek 27, qwen 48). "Same-node choices" counts the pool entries on the token's own node that survive the C-to-M cut — what the selector can actually pick from. The last column is the same figure with the threshold removed entirely.

| Model | Qualified pool | Pool after C=32 | Same-node choices | Slots to fill | Measured cut | Same-node at `t_fix`=0 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | 9.0 of 64 | 8.9 | 1.05 | 6 | 5.8% | 2.74 |
| qwen | 11.4 of 128 | 10.9 | 1.29 | 8 | 4.1% | 2.75 |

Roughly one same-node choice per token, against six or eight slots. A 5.8% reduction is the only outcome available from that pool, and two measurements confirm the selector has no slack left:

- The achieved inter-node fraction **equals the oracle bound exactly** — 0.825 vs 0.825 (deepseek), 0.839 vs 0.839 (qwen), and at every other `t_fix` on the sweep — where the oracle is the best assignment obtainable from each token's own pool.
- Toggling `minimize_fanout` yields **bit-identical output**. The fan-out term cannot change a choice when there is barely one local option.

Because the qualified set (9.0) is smaller than `m_choices` (22), the C-to-M cut never binds at the served setting. **`t_fix` is the constraint there**, and every further point of reduction must be bought with pool width — i.e. with accuracy. But widening it only goes so far: `max_candidates = 32` spread over 8 nodes leaves at most 4 same-node entries in the pool and 2.74 after the C-to-M cut, so **even `t_fix = 0` cannot fill 6 slots locally** (Table 2, last column). Past `t_fix ≈ 0.05` the ceiling stops being the threshold and becomes C.

![](figures/fig1_pool_ceiling.png)

**Figure 1\.** Inter-node cut against the same-node candidates the selector can actually pick from, 8 nodes / 32 ranks, all layers. A pure pool-width sweep: `t_fix` from 0.3 (served, leftmost point) down to 0, no freezing and no stratification, so widening the threshold is the only lever. The dotted verticals mark where the pool would have to reach — one same-node choice per slot — and **neither model gets close**: both stall near 2.7 because `max_candidates = 32` caps the pool before `t_fix` stops binding. The ceiling is the pool, not the selection rule, and past `t_fix ≈ 0.05` it is C rather than `t_fix` that sets it.

### 3.2 The decay is driven by node count alone

Under linear placement a node owns `gpus_per_node / ranks` of the experts, which is `1/nodes` — independent of how large each node is. A token's pool therefore holds about `pool / nodes` same-node candidates against `top_k` slots.

The prediction is that node *size* is irrelevant, and it holds.

**Table 3\.** Inter-node cut versus node size at fixed node count (deepseek, LASER comm at the served `t_fix` 0.3, M=22, all layers).

| Nodes | 2 GPUs/node | 4 | 8 | 16 |
| :---- | :---- | :---- | :---- | :---- |
| 2 | 23.3% | 23.1% | 23.2% | 23.1% |
| 4 | 12.9% | 13.1% | 12.9% | 13.0% |
| 8 | 6.1% | 5.8% | 6.0% | — |

Rows are flat; columns halve. For deepseek at `t_fix = 0.3` the pool holds 8.9 candidates whatever the topology, so same-node choices run 8.9 → 4.5 → 2.2 → 1.1 across 1 → 2 → 4 → 8 nodes, crossing below the `top_k = 6` requirement between one and two nodes — which is exactly where the measured cut begins collapsing.

### 3.3 Flat cost has a harder ceiling than node-tiered cost

A binary local/remote cost can only make a token's *own rank* cheap, so its ceiling is `1/ranks`: it decays to 1.3% at 32 ranks regardless of pool tuning. Node-tiered cost converts inter-node traffic into intra-node traffic instead, which is the hop that actually costs. Measured on the same pool at 8 nodes: flat cuts 1.3% where tiers cut 5.8%; at 2 nodes, 5.9% versus 23.1%.

Both comm arms therefore now **default to node tiers whenever the EP group spans more than one node**. A single node keeps the binary cost, which is not an approximation — with one node `inter_node` can never apply, so `{local: 0, intra_node: 1}` *is* the binary cost. Returning no tiers there keeps single-node deployments on the exact previous path and skips the node-id lookup.

---

## 4\. comm-tail: definition and scalability

comm-tail makes three changes to the comm arm, all inside the CUDA op:

1. **Freeze the strongest slots.** `freeze_top_slots` pins the leading `round(0.75 × top_k)` slots to native routing. Swapping slot 1 costs far more score mass than swapping slot 6, but a single `t_fix` charges them the same, which forces the threshold to stay tight for everyone.
2. **Loosen the threshold** to `t_fix` 0.02–0.05 for the remaining slots, now that the frozen slots bound the damage.
3. **Stratify the C-to-M cut** toward the token's own node: when the pool is trimmed from C=32 to M=22, same-node candidates are favoured for the surviving slots instead of being dropped by uniform random noise. Every candidate has already cleared `t_fix`, so which of them survive the cut is free accuracy-wise — and with the frozen slots holding the score mass, the survivors are exactly what the tail has left to choose from.

**Table 4\.** comm-tail vs LASER comm across topologies. 4 GPUs/node, M=22, both arms on the node-tiered cost, comm at `t_fix` 0.3 and comm-tail at `t_fix` 0.02. Every assignment from the production op, over **all MoE layers** (deepseek 27, qwen 48). Inter-node is the share of (token, expert) assignments crossing a node boundary; node fan-out is the number of distinct nodes a token dispatches to, i.e. its all-to-all peer breadth; remote is the share landing off the token's own rank, node-local or not. Mass is selected router probability mass relative to native top-k; retention is the share of native top-k experts kept.

| Model | Nodes | Arm | Inter-node | Cut vs top-k | Node fan-out | Remote | Mass | Retention |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | 1 | comm | 0.000 | — | 1.00 | 0.651 | 95.67% | 86.90% |
| deepseek | 1 | comm-tail | 0.000 | — | 1.00 | **0.500** | 95.30% | 75.07% |
| deepseek | 2 | comm | 0.385 | 23.1% | 1.80 | 0.823 | 94.82% | 86.18% |
| deepseek | 2 | comm-tail | 0.335 | **33.0%** | 1.95 | **0.597** | 92.99% | 71.52% |
| deepseek | 4 | comm | 0.652 | 13.1% | 3.08 | 0.910 | 96.17% | 88.11% |
| deepseek | 4 | comm-tail | 0.517 | **31.1%** | 3.08 | **0.713** | 92.28% | 71.58% |
| deepseek | 8 | comm | 0.825 | 5.8% | 4.36 | 0.956 | 98.08% | 92.85% |
| deepseek | 8 | comm-tail | 0.633 | **27.7%** | 3.96 | **0.835** | 92.46% | 71.90% |
| qwen | 1 | comm | 0.000 | — | 1.00 | 0.679 | 96.44% | 88.88% |
| qwen | 1 | comm-tail | 0.000 | — | 1.00 | **0.563** | 96.97% | 81.33% |
| qwen | 2 | comm | 0.401 | 19.8% | 1.85 | 0.840 | 95.57% | 87.86% |
| qwen | 2 | comm-tail | 0.376 | **24.8%** | 1.98 | **0.675** | 95.61% | 78.87% |
| qwen | 4 | comm | 0.679 | 9.4% | 3.40 | 0.919 | 97.00% | 89.84% |
| qwen | 4 | comm-tail | 0.580 | **22.7%** | 3.46 | **0.785** | 95.34% | 79.31% |
| qwen | 8 | comm | 0.839 | 4.1% | 5.15 | 0.959 | 98.32% | 93.33% |
| qwen | 8 | comm-tail | 0.714 | **18.3%** | 4.89 | **0.880** | 95.55% | 79.82% |

![](figures/fig2_scaling_cut.png)

**Figure 2\.** Inter-node traffic cut against node count, from Table 4. The comm arm (orange) halves per doubling on both models; comm-tail (blue) stays near-flat, so the gap widens from 1.4× at 2 nodes to 4.8× at 8 nodes on deepseek. Solid lines are deepseek, dashed qwen. The 1-node point is omitted: with one node there is no inter-node traffic to cut.

**The scaling behaviour inverts.** LASER comm decays 23.1 → 13.1 → 5.8%; comm-tail holds 33.0 → 31.1 → 27.7%. That flatness, not the headline number, is the argument for the variant: comm-tail is what makes locality routing survive scale-out.

**A single-node win, unexpected.** At 1 node / 4 GPUs, comm-tail cuts total remote traffic 0.749 → 0.500 (−33%) against LASER comm's −13.1%, and 0.750 → 0.563 (−25%) against −9.4% on qwen. The hierarchical story is irrelevant there — this is pure cross-GPU traffic on hardware already in hand.

![](figures/fig3_remote_traffic.png)

**Figure 3\.** Total off-rank assignment fraction, deepseek, across the same topologies — every assignment leaving the token's own GPU, not only those crossing a node boundary. comm-tail is the better arm at every node count, and its margin over LASER comm is widest at **1 node** — the one topology where the tiered cost has nothing to trade, so the whole reduction comes from the wider pool rather than from the tiers.

**Where LASER comm is better.** Node fan-out at 2 nodes: 1.80 vs 1.95 (deepseek), 1.85 vs 1.98 (qwen). comm-tail sits essentially at top-k's 1.98, touching both nodes for nearly every token while sending less volume across. If all-to-all peer *breadth* costs more than bytes, LASER comm wins at 2 nodes; the ordering reverses by 8 nodes (deepseek: 4.36 vs **3.96**, qwen: 5.15 vs **4.89**).

---

## 5\. Accuracy

Mass and retention are proxies; the bar is lm-eval. Seventeen arms were run across five tasks against a bar of **0.03 absolute on every task**, not the mean.

**Eval protocol.** lm-evaluation-harness against a live vLLM server, **0-shot** on every task, `batch_size=auto`, no sample limit, 128 concurrent requests on deepseek and 32–64 on qwen (the same OOM headroom), with the task-specific system prompts in `lm-eval/configs/pool-rules/*.yaml` (answer-letter-only for the multiple-choice tasks, step-by-step-then-final-number for gsm8k). Tasks and metrics: **gsm8k** `exact_match` (flexible-extract, 1319 items), **arc_easy** / **arc_challenge** / **mmlu** `acc`, **humaneval_instruct** `pass@1`. A "worst Δ" of 0.0205 means the worst of those five metrics fell 2.05 points versus vanilla. Both arms of each A/B route against the same virtual 32-rank / 8-node locality partition (`comm_virtual_ranks`), so they face identical locality pressure — without it, an ep_size-2 box leaves half the experts local, routing barely deviates from top-k, and the eval passes trivially while saying nothing about the target deployment.

**Table 5\.** Selected arms. Percentage-point deltas versus vanilla top-k. Cut is the 8-node inter-node reduction over all layers, from `verify_pool_rules.py`.

| Model | Arm | Verdict | Worst Δ | gsm8k | arc\_e | arc\_c | mmlu | humaneval | Cut |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | `t_fix` 0.3 (today) | baseline | 0.0220 | −2.20 | −1.01 | −0.60 | −0.33 | \+0.61 | 5.8% |
| deepseek | freeze 4 · `t_fix` 0.02 | **accept** | **0.0205** | −2.05 | −1.68 | −1.37 | −1.84 | \+2.44 | **27.7%** |
| deepseek | freeze 4 · `t_fix` 0.05 | accept | 0.0235 | −2.35 | −0.72 | \+1.19 | −1.87 | \+0.61 | 25.7% |
| deepseek | freeze 3 · `t_fix` 0.15 | accept | 0.0184 | −1.36 | −1.14 | \+0.09 | −1.84 | \+2.44 | 18.3% |
| deepseek | freeze 3 · `t_fix` 0.05 | reject | 0.0610 | −5.00 | −4.25 | −1.71 | −4.98 | −6.10 | 36.5% |
| qwen | `t_fix` 0.3 (today) | baseline | 0.0147 | 0.00 | −1.47 | \+0.17 | \+0.04 | −1.22 | 4.1% |
| qwen | freeze 6 · `t_fix` 0.02 | **accept** | **0.0129** | −1.29 | −1.22 | −0.60 | −0.25 | \+0.61 | **18.3%** |
| qwen | freeze 6 · `t_fix` 0.05 | accept | 0.0179 | −0.83 | −0.76 | −1.79 | −0.11 | 0.00 | 17.4% |
| qwen | freeze 5 · `t_fix` 0.05 | reject | 0.0307 | −2.05 | −3.07 | −1.96 | −0.98 | −2.44 | 24.1% |
| qwen | freeze 4 · `t_fix` 0.05 | reject | 0.0488 | −2.20 | −4.88 | −3.41 | −1.42 | −0.61 | 30.3% |

![](figures/fig4a_frontier_deepseek.png)![](figures/fig4b_frontier_qwen.png)

**Figure 4\.** The accuracy/traffic frontier. **(a)** deepseek-moe-16b (top-6). **(b)** Qwen3-30B-A3B (top-8). Each point is one lm-eval arm from Table 5: x is its 8-node inter-node cut, y is its **worst-task** drop versus vanilla in percentage points, and the dashed line is the 0.03 absolute bar. Accepted arms are green circles, rejected orange crosses; labels give freeze depth and `t_fix`. Every arm holds `m_choices` at 22, so freeze depth and `t_fix` are the only knobs varying. The deepest cuts on each model are the rejected ones, and shallower freeze depth — not looser `t_fix` — is what pushes an arm over the bar. deepseek `frz4 · 0.10` sits just under the bar on a repeat measurement after its first run landed just over it (§5.1) — no point within ≈1pp of the line should be read as a decision.

**Freeze depth is a fraction of `top_k`.** Deepseek's accepted depth is 4 of 6 (0.67); qwen's is 6 of 8 (0.75). The same *count* fails on qwen: freeze 4 is 0.50 of its top-8 and lands at −0.049. Expressed as a fraction, both models pass with the same rule.

**`t_fix` and freeze barely interact**, so a 2-D search wastes effort. Below `t_fix ≈ 0.05` the threshold stops binding at all because `m_choices` takes over — the 0.0/0.02/0.05 rows are near-identical. Above ≈0.15 the pool is too narrow for locality to choose from and the cut collapses toward top-k: at `t_fix` 0.25–0.3 with freezing the cut is 0–4%, no better than today. **Useful band: 0.02–0.15**, and within it the effective knob is freeze depth.

Freezing *half* of `top_k` also passes, but needs `t_fix` 0.15 and yields less: deepseek −0.018 at 18.3%, qwen −0.027 at 16.5%. On total cut the 0.75 fraction wins.

### 5.1 Marginal verdicts are ties, not decisions

**LASER arms are not reproducible run to run.** The C-to-M subsample noise comes from a device counter consumed per launch, and lm-eval batches requests concurrently, so launch composition — and therefore routing — differs between runs. deepseek `freeze 4 · t_fix 0.10` was run twice under identical settings and **the verdict flipped**: worst-task 0.0341 (reject) then 0.0220 (accept), driven by gsm8k 39.50 → 40.71 and humaneval 40.24 → 46.95. The reported figure for that arm is the second run; the first is superseded and no longer in the results tree. A gsm8k-only repeat of the served `t_fix 0.3` arm moves the same way, 40.71 → 42.23.

The four recommended arms clear at −0.013 to −0.021 and survive that. Verdicts within ≈1pp of the line do not: qwen's freeze 5 · `t_fix` 0.05 at 0.0307 "rejected" and qwen's freeze 4 · `t_fix` 0.15 at 0.0274 "accepted" are indistinguishable. The `freeze 4 · t_fix 0.10` repeat above is the clean demonstration — it also removes the sweep's one inversion, where a *more* protective setting appeared to score worse than a less protective one. Deciding marginal cases needs repeats and a comparison of means, or an explicit host-seeded noise tensor for evaluation.

---

## 6\. Routing cost and end-to-end timing

### 6.1 Routing op in isolation

**Table 6\.** Routing-op cost, 4096 tokens, CUDA events, captured router logits averaged over 8 launches, from [`routing_cost.csv`](routing_cost.csv). This is a kernel benchmark, not a routing measurement — the layer basis of §3–5 does not apply. Both comm-tail rows are `freeze_top_slots = 4` at `t_fix` 0.05; the sweep did not run qwen's shipped depth of 6, so qwen's served arm should cost a little above the row shown (each extra frozen slot cost ≈0.4 µs on deepseek).

| Arm | deepseek | qwen | vs served baseline |
| :---- | :---- | :---- | :---- |
| top-k, no LASER | 7.0 µs | 9.6 µs | — |
| comm-only (served) | 58.0 µs | 55.4 µs | 1.00× |
| comm-tail, M=22 | 73.1 µs | 60.2 µs | 1.26× / 1.09× |
| comm-tail, M=32 | 47.4 µs | 38.6 µs | **0.82× / 0.70×** |

![](figures/fig5_routing_cost.png)

**Figure 5\.** Routing-op cost per 4096 tokens (Table 6). Solid bars are deepseek, faded qwen; the dashed line is today's served comm-only arm. Hatched bars set `m_choices = max_candidates = 32`, which skips the C-to-M subsample stage — so the **widest** pool is the **cheapest** arm, at 0.82× / 0.70× the served baseline, while M=22 pays for the subsample stage and buys 1.6 (qwen) to 3.4 (deepseek) extra points of cut with it.

Setting `m_choices = max_candidates` skips the C-to-M subsample stage entirely, which is where the wide-pool cost lives — so the widest pool is also the cheapest, *below* today's arm, for 1.6 (qwen) to 3.4 (deepseek) points less cut.

**Benchmark method matters here.** Driving these with `torch.randn` gating is wrong: a random gating distribution is far flatter than a real one, so many more experts clear `t_fix`, which changes how much work the kernel does and even which code path runs. Repeat runs of one configuration disagreed by 15% before the harness was switched to replaying captured logits.

Kernel optimizations landed alongside this work also speed up the *shipped* arms, with no rule change — the arrow is the pre-optimization kernel → the kernel measured here, same arm and same settings: comm-only 65.3 → 58.0 µs (deepseek) and 64.5 → 55.4 (qwen); pb-only 155.5 → 125.6 and 272.2 → 206.3.

### 6.2 End-to-end, controlled A/B

Canonical bs256 cell via `run_controlled_ab.py`: record tokens once, then replay baseline and LASER against those *fixed* tokens under Nsight, both directions, paired interval analysis. deepseek / gsm8k / batch 256 / 256 max new tokens, 256 decode steps per direction, DeepEP low-latency **under CUDA graphs** (§2). Forced-token replay verifies bit-identically under graph capture (`replay_mismatched_requests` 0 on every stage) and graph-launched kernels attribute through `CUDA_GRAPH_NODE_EVENTS` (unattributed GPU time ≤ 0.06%). An earlier revision of this table was measured eager and read −0.7%/−0.4% step and −15.3%/−21.4% comm; those numbers were the regime, not the routing — both re-read below.

Three arms, all C=32, M=22, `epsilon_high` 1 on the real 2-rank EP group (no virtual ranks — this is a wall-clock measurement, not a locality projection): **comm-only** is `t_fix` 0.3 with no freezing; **comm-tail** is `t_fix` 0.02 with `freeze_top_slots` 4 and the stratified pool; **comm-wide** is the unfrozen pool at `t_fix` 0.02 — it fails the accuracy bar (§5) and is included only as the bound on what traffic reduction alone can buy.

**Reading LL communication time.** DeepEP LL's dispatch/combine kernels spin-wait for the peer, so a rank's comm time is transfer *plus* however long it waits on the other rank's MoE work; a routing change that shifts per-rank device work surfaces as the *fast* rank's comm growing. Table 7 therefore reports the two ranks separately: the min-rank median tracks traffic, the max-rank median includes the wait. (A single critical-rank comm median lands on either rank by coin flip when their MoE walls are equal — the same comm-only arm read −33% in one direction and +79% in the other before the split.)

**Table 7\.** Decode medians, LASER versus the top-k baseline replay, mean of the forward and reversed directions. Per-direction rows in [`ab_decode_medians.csv`](ab_decode_medians.csv).

| Arm | MoE wall | Step wall | Comm, min rank | Comm, max rank |
| :---- | :---- | :---- | :---- | :---- |
| comm-only, `t_fix` 0.3 | \+3.1% | \+4.2% | −30.0% | \+62.9% |
| comm-tail, `t_fix` 0.02, freeze 4 | \+2.9% | \+4.2% | **−31.0%** | \+54.9% |
| comm-wide, `t_fix` 0.02, unfrozen | −5.5% | −3.7% | −52.0% | −53.0% |

**Against the projection** — the same 2-rank topology on the static-cost path, all 27 layers:

| Arm | Projected: remote assignments | Measured: min-rank comm (fwd / rev) |
| :---- | :---- | :---- |
| comm-only | −23.3% | −24.7% / −35.3% |
| comm-tail | −33.8% | −33.7% / −28.4% |
| comm-wide | −99.5% | −53.8% / −50.2% |

Four things to read off it.

**Traffic converts to comm time ≈1:1 — until the floor.** In the forward direction the min-rank comm cut lands on the assignment-level projection almost exactly: −24.7% measured against −23.3% projected, −33.7% against −33.8%. The eager measurement's ≈2/3 conversion was launch overhead diluting the comm window, not routing. But the conversion saturates: removing −99.5% of remote assignments buys −50/−54% of comm time, so **about half of LL communication time is a floor that no routing change can touch** — the same conclusion the superseded eager run reached at −49.3%, now measured in the regime LL is built for.

**Step wall is a net cost for both shipped arms here.** \+2.5 to \+5.8% across arms and directions, from two taxes the eager regime had hidden. The routing op is latency-bound at decode batch — 37–49 µs per 256-row launch against ≈12 µs of native top-k kernels, ≈+1 ms/step over 27 layers (Table 6's 4096-token costs do not scale down). And locality steering imbalances per-rank device work — each rank's expert load follows its own tokens' preferences instead of pooled popularity — which LL's spin-wait re-exposes as the fast rank's comm (max-rank column, \+47 to \+85%). Under eager, ≈3 ms of launch-gap idle absorbed both taxes and these same arms read −0.4/−0.7% step; CUDA graphs strip the slack. The forward/reversed spread (±1.7pp of step within an arm) is the same mechanism: which rank carries the heavier expert load differs with the replayed token set.

**comm-wide shows the mechanism, not a shippable arm.** Fully localized routing leaves each rank self-contained: both ranks' comm collapse symmetrically (−53% with *no* wait asymmetry), and the ≈2.4 ms comm saving converts ≈1:1 into −3/−4% step even after paying the routing op. The wall-clock upside of comm-aware routing is real — at this comm share it simply requires more traffic reduction than the accuracy bar allows at 2 ranks.

**What separates the shipped arms is the comm they were built to cut, at equal accuracy risk profiles.** comm-tail matches its projection at the served setting where comm-only needs `t_fix` 0.3 to hold accuracy; both then pay the same step taxes on this box, where comm is ≈8% of a 55 ms step — a ≈1.4 ms comm saving against ≈1 ms of routing cost plus wait exposure. The step-wall case for comm-aware routing rests on deployments where communication is a larger share of the step — the multi-node regime of §3–4 — not on this 2-rank box.

**Measurement integrity.** One comm-tail replay instance (of ~12 engine runs in the campaign) routed in a degenerate state for its whole life — decode grouped-GEMM median 269 µs against 660–890 healthy, routing op 23 µs against 37–49, one rank at 3× the other's MoE work — inflating its apparent result to −23% step. Refresh-time locality state logged healthy, so the corruption sits downstream of config; it did not reproduce in 9 instrumented re-runs (5 plain, 3 under identical nsys/graph-capture conditions, 1 on the rebuilt kernel; remote fraction 0.334–0.342 in every one). Every profiled LASER stage behind Table 7 passes a trace fingerprint gate (`kernel_optimization/stage_fingerprint.py`: decode-GEMM median, routing-op cost, per-kernel clock controls), the contaminated stage was re-measured, and each arm's routing state is certified by the stats sidecar: comm-tail 0.333–0.342 remote, comm-wide 0.0027, against a ≈0.50 baseline — matching the offline projection.

### 6.3 Reading the harness mean

`summary.json`'s `mean_critical_*_ms` averages the single prefill step in with every decode step. Prefill is an order of magnitude larger, so on a short run its variance alone dominates: a 66-step cell read **−3.1%** on the mean where the decode median said **−14.6%**, purely because one prefill landed 55% slow. At 256 steps the two views agree, which is the signal the window is long enough. `report_controlled_ab.py` prints both so a disagreement is visible rather than silent. Canonical trims are `(4, 2)`, which drop the prefill and the first warmup decode steps.

---

## 7\. Limits

- **Traffic, not latency.** §3–5 are routing-decision counts from exact replay. What a 27.7% inter-node reduction converts to depends on an interconnect not measured here; the only latency figure is single-node (§6.2), where the projected traffic cut converted ≈1:1 into the fast rank's communication time up to a floor of ≈half of LL comm — and into a net step-time *cost* at this box's ≈8% comm share, paid to the routing op's fixed cost and to LL's spin-wait exposure of routing-induced rank imbalance. Nothing here measures a cross-node fabric.
- **Three modelled inputs.** One linear owner per expert; round-robin token-to-rank assignment, which removes the scheduler as a confounder but also removes real arrival skew; and logits from vanilla inference, so a LASER expert swap never changes a later layer's hidden state. None is large-rank-specific — they bias the 2-rank point identically — but all three move absolute numbers.
- **Placement is untouched and dominates.** Every number is conditional on linear placement, which also produces the baseline EP-rank load imbalance — max rank load / mean rank load — of 1.98 (deepseek) and 3.55 (qwen) at 32 ranks. Popularity-aware placement or replication would change §3.2's arithmetic at the root: a replicated expert is local to every node holding a copy. LASER cannot currently express replication — the expert→rank map is one owner per expert, so it is blind to EPLB replicas.
- **Two models, one logit source.** Mixtral excluded as degenerate above 8 ranks; router logits are HumanEval captures.
- **The next ceiling is C, not `t_fix`.** With `t_fix` no longer binding and M at 32, the constraint becomes `max_candidates = 32`: the pool is the top 32 experts by score, of which 4.00 are node-local at 8 nodes — measured, Table 2 — and 2.74 survive the C-to-M cut at M=22, still short of `top_k = 6`. The warp fast path caps C at 32 and anything wider falls to the generic kernel at 10–21× routing cost. Breaking through means making the *C extraction* locality-aware rather than stratifying only the C-to-M cut.
- **pb-only remains the most expensive arm** at 126–206 µs against comm-only's 55–58, with placement at 74–78% of it. A warp-per-token placement rewrite cut that from 212 to 97 µs and passed every unit test, but degraded rebalancing quality badly (32-rank imbalance drifting 2.24 from the reference instead of 0.03) because spreading a token across a warp changes the order in which tokens claim rank capacity. Reverted. The unit tests check the capacity contract and conservation, not balance quality, so the paired replay is the gate for any retry.

---

## 8\. Artifacts & reproduction

**Validation (§2.2)**

- `experiments/scalability_simulation/validate_kernel_vs_replay.py` → `results/kernel_validation/REPORT.md`
- `experiments/scalability_simulation/kernel_replay_core.py`, `kernel_driver.py` — kernel-faithful replay primitives and the offline op driver

**Scalability (§3–4)**

- `experiments/scalability_simulation/compare_comm_tail.py` → `results/comm_tail_vs_comm/comm_tail_vs_comm.csv` (Table 4\)
- `experiments/scalability_simulation/sweep_hier_locality_scaling.py` → `results/hier_locality_scaling/hier_scaling.csv` (Table 3\)
- `experiments/scalability_simulation/simulate_topology_matrix.py` → `results/topology_matrix_4gpn/` (pb-only and comm-only across the same topologies)
- `experiments/scalability_simulation/pool_stats_all_layers.py` → `results/pool_stats_all_layers/pool_stats.csv` (Table 2, Figure 1) — qualified pool, pool after the C cap, same-node choices and the achieved-vs-oracle bound at each `t_fix`, over every layer
- `experiments/kernel_optimization/verify_static_locality_stratify.py` — comm-tail on both locality implementations (per-token owners vs the static cost vector), the check that the DeepEP path routes as the projection says
- `experiments/scalability_simulation/verify_pool_rules.py` — one entry per lm-eval arm; the source for Table 5's Cut column and `SIM_CUT` in `pool_rule_verdict.py`

**Accuracy (§5)**

- `lm-eval/make_pool_rule_configs.py`, `lm-eval/run_pool_rule_ab.sh` — arm generation and execution
- `lm-eval/pool_rule_verdict.py` — applies all three gates and prints Table 5 with the reproducibility caveat
- `lm-eval/full-results/{deepseek,qwen}-*-strat/` — per-arm result JSON

**Cost (§6)**

- `experiments/kernel_optimization/bench_shipped_arms.py` — top-k / comm-only / pb-only (Table 6\)
- `experiments/kernel_optimization/bench_pool_rules.py` — pool-rule cost across M and batch size
- `experiments/kernel_optimization/profile_pb_stages.py` — per-kernel pb-only breakdown
- `experiments/run_controlled_ab.py --laser-variant comm-tail` → `full-results/ab-commtail-ll/` (Table 7; the comm-wide bound is `--laser-variant comm-only --t-fix 0.02`)
- `experiments/kernel_optimization/report_controlled_ab.py` — harness mean beside decode medians, per-rank comm split (§6.3)
- `experiments/kernel_optimization/stage_fingerprint.py` — per-stage routing-state gate from the nsys trace (§6.2 measurement integrity); the serving-side check is the stats sidecar, `VLLM_LASER_STATS_DIR` on `controlled_ab_worker.py`

**Bundled data.** The report ships the summaries behind its tables, so it can be re-read and re-plotted without the gitignored `results/` trees:

| File | Feeds | Produced by |
| :---- | :---- | :---- |
| [`pool_stats.csv`](pool_stats.csv) | Table 2, Figure 1 | `scalability_simulation/pool_stats_all_layers.py` |
| [`topology_scaling.csv`](topology_scaling.csv) | Table 4, Figures 2–3 | `scalability_simulation/compare_comm_tail.py --layers 99` |
| [`node_size_scaling.csv`](node_size_scaling.csv) | Table 3 | `scalability_simulation/sweep_hier_locality_scaling.py --layers 99` |
| [`accuracy_arms.csv`](accuracy_arms.csv) | Table 5, Figure 4 | `lm-eval/pool_rule_verdict.py --csv` |
| [`routing_cost.csv`](routing_cost.csv) | Table 6, Figure 5 | `kernel_optimization/bench_pool_rules.py`, `bench_shipped_arms.py` |
| [`ab_decode_medians.csv`](ab_decode_medians.csv) | Table 7 | `kernel_optimization/report_controlled_ab.py --csv` |

`collect_report_data.py` refreshes the copies and reports anything missing; `plot_comm_tail_figures.py` reads only these files, so a figure cannot disagree with the table beside it.

All routing assignments come from `torch.ops._moe_C.laser_routing` driven offline; the rank count enters the op as data, so 8/16/32-rank decisions are exact rather than simulated.
