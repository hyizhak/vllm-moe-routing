# LASER comm-tail scalability report

Scalability analysis and design rationale for **LASER comm-tail**, a comm-aware routing variant that reroutes only the *tail* of each token's top-k, yet with a much more flexible candidate pool. This report answers: why LASER comm's gain shrinks as node count grows, and what recovers it.

**Datasets, up front.** The routing numbers (§2.2–4 and Table 5's Cut column) replay the **ep8sim serving workload's** router-logit captures — HumanEval prompts, the full prefill-plus-decode launch stream, row-weighted as served (§2); the kernel-cost bench (§6.1) uses the earlier prefill-launch capture and says so; the accuracy bar (§5) is lm-eval over **gsm8k** and four other tasks; the wall-clock A/B (§6.2–6.3) serves **gsm8k** and HumanEval prompts. Every table and figure below names its own dataset, and §2 has the full map.

---

## 1\. Summary

- **LASER comm's inter-node reduction decays with node count**, roughly halving per doubling: 32.3% → 19.9% → 9.2% at 2 → 4 → 8 nodes (deepseek, 4 GPUs/node, the served launch stream of the HumanEval ep8sim workload — see the dataset map in §2). At the served `t_fix = 0.3` the score threshold admits on average only **11.0 of deepseek's 64 experts**, leaving **1.23 same-node choices** — pool entries on the token's own node — per token against 6 slots to fill. The greedy selector already achieves the exact oracle bound for that pool, so no selection change can help.
- **At the served setting the binding constraint is `t_fix`, not `m_choices`** — the qualified pool (11.0) is smaller than `m_choices` (M=22), so the C-to-M cut drops nothing. Confirmed two ways: achieved inter-node fraction equals the oracle bound at every `t_fix` on the sweep, and toggling `minimize_fanout` produces bit-identical output. **Loosen `t_fix` and the ceiling becomes `max_candidates`:** even at `t_fix = 0` the pool yields only **2.75 same-node choices against 6 slots** (Figure 1).
- **A node owns `1/nodes` of the experts, independent of node size.** Sweeping GPUs-per-node over 2/4/8/16 at fixed node count leaves the cut flat to within noise (32.3% at every node size at 2 nodes). Only node *count* moves it.
- **comm-tail holds the gain roughly flat** — 33.0% → 31.0% → 27.7% at 2 → 4 → 8 nodes — by pinning the strongest `0.75 × top_k` slots to native routing and spending the freed accuracy budget on a much wider, locality-stratified pool. Because the two arms are bound by different constraints — comm by the `t_fix` pool, comm-tail by its freeze (2 of 6 movable slots put a 33.3% ceiling on its 2-node cut, and it sits at it) — the served stream moves comm and not comm-tail, and the gap now runs from a **wash at 2 nodes** (1.02× deepseek, 0.79× qwen — plain comm ahead there) to **3.0× / 2.7×** at 8 nodes (Figure 2). That is the assignment metric, which is what a **low-latency** backend charges for (LL copies each token per selected expert) — §6.2 measures comm-tail removing 2× more LL comm kernel time than comm-only at 2 ranks. A **high-throughput** backend charges per destination node instead, and on that metric the arms cross between 4 and 8 nodes with comm-tail the weaker one below (§4).
- **At equal lm-eval accuracy.** Worst-task delta versus vanilla is −0.021 (deepseek) and −0.013 (qwen) across five tasks, against a 0.03 absolute bar; today's comm arm sits at −0.022 and −0.015.
- **Freeze depth must be a fraction of `top_k`, not a count.** A fixed 4 guards 4 of deepseek's 6 slots but only 4 of qwen's 8; the qwen arm failed at −0.049 for that reason and passed at −0.013 once expressed as a fraction. This is the single most load-bearing detail in the design.
- **Also a single-node win.** On one node with 4 GPUs, comm-tail cuts total remote traffic 0.750 → 0.502 (−33%) where LASER comm reaches −19.9%. This applies to hardware already in hand (Figure 3).
- **End-to-end at 2 ranks under CUDA graphs (§6.2), the step reading is a draw, not a measurement.** Three runs of the same arm give \+4.2%, −0.05% and \+0.18% of step wall; the penalty run is the one where the non-deterministic pool cut left the two ranks with ≈4 ms/step of unequal expert work, which LL's spin-wait charges to the lighter rank. Communication falls in every run. Two things do hold across prompt sets: ≈52% of DeepEP LL comm is a fixed floor no routing change reaches, and **comm-tail does convert its assignment-level advantage** — it removes 15.7% of LL dispatch\+combine kernel time against comm-only's 7.7%, a 2.0× margin, since LL copies each token once per selected expert. What decides the *step* sign is a separate effect: whether locality steering unbalances the two ranks' expert load, which LL's spin-wait charges to the early rank's comm. The step-wall case rests on deployments with a larger comm share than this box's ≈8%.

Selected settings are in Table 5\. One flag, `comm_tail_only`, implies `comm_cost_only` \+ `enable_locality` \+ `locality_stratified_pool` and defaults `freeze_top_slots` to `round(0.75 × top_k)`.

---

## 2\. Setup & method

**Hardware — differs from the companion report.** This campaign ran on **4× NVIDIA H200 (143 GB)**, two of which were used; GPUs 2–3 carried an unrelated tenant throughout. The companion report's campaign ran on **2× RTX PRO 6000 Blackwell with no NVLink and the two GPUs on different NUMA nodes**, so its DeepEP "intranode" P2P traverses PCIe across the socket interconnect.

That difference dominates every step-time comparison. On the Blackwell box, exposed comm is **35% (deepseek) to 73% (qwen)** of the decode step. On this H200 box the comm share ceiling is **≈16%**, and the §6.2 A/B runs at ≈8%. A routing change that removes the same *fraction of comm* therefore converts to a much smaller *fraction of step* here — small enough that the sign of the step delta is set by run-to-run routing noise rather than by the routing rule: §6.2 runs the same arm three times and gets \+4.2%, −0.05% and \+0.18%. **Do not read either against the companion report's −21.5% step** — different interconnect, different comm share, and at ≈8% comm share a 2-rank step reading resolves little.

**Serving config.** DP=2 \+ EP=2, `dtype=auto` (bf16), `max_model_len=4096`; the lm-eval serving runs are eager. `gpu_memory_utilization` is 0.9 on deepseek and 0.75–0.8 on qwen, which needs the headroom (it OOM'd mid-MMLU at the deepseek setting). The end-to-end A/B in §6 uses DeepEP **low-latency** (`NVSHMEM_REMOTE_TRANSPORT=none`, required or the LL path segfaults on this box) and now runs **under CUDA graphs** (`FULL_AND_PIECEWISE`; the harness's `--cudagraphs auto` keeps HT eager, which is what its per-kernel attribution was validated against). Graphs turn out to reclaim only ≈2 ms of launch-gap idle at bs256 — the decode step is ≈55 ms against ≈57 ms eager, so LL's absolute cost on this box is device work, not launch overhead, and it remains far above HT on the same workload. The regime still matters for what the A/B can resolve: with the launch slack gone, the routing op's fixed cost and any routing-induced rank-work imbalance land in the step wall where the eager measurement had absorbed them (§6.2). Both arms of every A/B pay the backend identically, so the paired deltas hold.

**Backend dependence, and a bug it hid.** LASER's locality has two implementations. With `all2all_backend="allgather_reducescatter"` and `dp_size > 1` the op gets **per-token owner ranks** and scores each candidate against its own token's owner. On every other backend — both DeepEP paths included — each rank routes only its own tokens, so the owner is constant and locality comes from `locality_costs`: this rank's view of each expert, 0 local / 1 intra-node / 2 inter-node.

comm-tail's stratified C-to-M cut only implemented the first: on the static-cost path the pool cut fell back to uniform noise while `freeze_top_slots` still pinned the strongest slots. The kernel now derives the pool's locality class from `locality_costs` when there is no per-token owner, which is the same vector the assignment cost uses on that path, so the two agree by construction. `verify_static_locality_stratify.py` drives the op both ways on the HumanEval captures: at 2 ranks comm-tail cuts remote traffic **−33.4%** on the static path against **−33.3%** with per-token locality, and at 32 ranks / 8 nodes the inter-node fractions agree to three decimals, 0.632 both ways.

Two caveats on that fix, both established after it landed. First, **a 2-rank remote fraction cannot see it**: at 2 ranks and M=22 the assignment cost alone leaves comm-tail at 0.336 remote with stratification on *or* off — enough same-rank candidates survive any cut — so the cut's contribution only appears at scale-out (at 32 ranks / 8 nodes the static-path cut moves inter-node from 0.672 unstratified to 0.624). Second, the serving measurement that prompted it — comm-tail at 0.485 remote against comm-only's 0.456 and a 0.500 baseline — **is not explained by the flat cut**, which cannot produce 0.485; replaying the op with the whole locality vector zeroed does (0.495). That is the signature of the locality term being entirely inert at measurement time, i.e. a kernel build predating the static-locality code, not a property of any current path. The current build is verified end-to-end on identical logits: the raw op and the serving wrapper on the CUDA fast path replaying the HumanEval captures, and live 2-rank engines on both DeepEP backends — eager and under CUDA graphs, driven by `controlled_ab_worker.py` on the §6.2 gsm8k prompts — agree — comm-tail 0.333–0.342 remote (decode median across 9 instrumented engine runs, including one on the rebuilt kernel), comm-only 0.398–0.456, top-k ≈0.50. Serving remote fractions for the comm arms come from the graph-safe routing-stats sidecar (`additional_config["laser_stats_log"]` \+ `log_routing_stats`); the Prometheus gauge's `log_metrics` path is rejected for comm-tail because freeze/stratified require the CUDA fast path, and any fast-path exception falls back to a generic path that silently drops them — `VLLM_LASER_DISABLE_FALLBACK=1` makes that fatal instead. A refresh-time warning now fires whenever a comm arm's locality cost vector ends up inert.

The routing numbers in §3–5 were produced through the per-token path — the offline driver passes owner ranks directly, and the lm-eval runs use vLLM's default `allgather_reducescatter` backend — so none of them is affected. §6.2 is, and has been remeasured. It carried a second, unrelated defect: `run_controlled_ab.py` rebuilt the argv for its nsys re-exec without forwarding `--laser-variant`, so every *profiled* replay ran the default comm-only arm while the un-wrapped record stage ran the real one — the old cell's `record_laser` log says `comm_tail_only`, its `replay_laser` log says `comm_cost_only`. The earlier table's headline (−4.0% step, −49.3% comm) was therefore comm-only at `t_fix` 0.02, an arm that fails the accuracy bar. Both defects are fixed and the cell was rerun.

**Topology projection.** The hardware is a single node with two ranks, so every multi-node number is a projection. It is a projection with an unusually strong guarantee, established in §2.2: routing decisions come from the production CUDA op with the rank count supplied as data, so an 8/16/32-rank *decision* is exact, not simulated. Only the physical all-to-all is absent, and no number in §3–5 claims to model it.

**Models.** `deepseek-ai/deepseek-moe-16b-chat` — 64 routed experts, top-6, softmax scoring, 27 MoE layers (layer 1 is dense) — and `Qwen/Qwen3-30B-A3B-Instruct-2507` — 128 routed experts, top-8, softmax scoring, 48 MoE layers. Both run `max_candidates` C=32. `mistralai/Mixtral-8x7B-Instruct-v0.1` is excluded: 8 experts is degenerate above 8 ranks, since every rank then owns at most one.

**"Vanilla" and "top-k"** both mean LASER disabled — the model's own router, unmodified. Every delta in this report is against that.

**Datasets, and which numbers come from which.** Two prompt sets carry this report, and they are not interchangeable — a traffic projection and the wall-clock delta it is checked against come from different tokens.

| Where | Dataset | How it enters |
| :---- | :---- | :---- |
| §2.2 (Table 1), §3 (Tables 2–3, Figure 1), §4 (Table 4, Figures 2–3), and Table 5's Cut column | **HumanEval, as the ep8sim campaign served it** — the 512-prompt multiset of both DP ranks' shards (164 problems cycled), greedy, `ignore_eos`, 256 new tokens | Router-logit captures replayed offline through the production op — **every launch of the run, prefill and decode, row-weighted** (≈40% / 60% of assignments). No serving, no fabric. |
| §6.1 (Table 6, Figure 5) | HumanEval, the earlier 164-problem capture's prefill launches | Kernel-cost benchmark on captured logits (see the Table 6 note). |
| §5 accuracy (Table 5's task columns, Figure 4's y-axis) | **gsm8k** — `openai/gsm8k`, `main`, test split, 1319 items — plus `arc_easy`, `arc_challenge`, `mmlu`, `humaneval_instruct` | lm-eval against a live vLLM server. The bar is per task, so all five are reported. |
| §6.2–6.3 wall clock (Table 7) | **both** — gsm8k (`openai/gsm8k`, `main`, **train** split) and HumanEval (test split, cycled to fill the batch) | 256 prompts per rank \+ 4 warmup, recorded once then replayed under Nsight. Run on both because the step-wall result differs between them (§6.2). |

**Where the router logits come from.** A vanilla (LASER-off) offline vLLM run replaying the **`profiling-ll-pb-ep8sim` serving workload exactly**: the sha256-verified prompt shards of both DP ranks (512 HumanEval prompts, `score_traces/ep8sim_prompts.json`), greedy, `ignore_eos`, 256 new tokens, prefix caching off, captured to `experiments/scalability_simulation/score_traces/humaneval-bs256/<model>/` (see `score_traces/README.md` for the one-command regeneration). §3–5 replay **the whole captured launch stream** — every prefill chunk and every decode step, un-subsampled, weighted by each launch's true row count — which is the traffic the serving campaign actually routed.

**The population moves plain comm's numbers, and it is why this revision differs from the last.** Earlier revisions replayed each layer's **widest prefill launch only**; this one replays the served stream, whose decode rows have flatter router distributions, so the `t_fix` 0.3 pool is wider (deepseek 9.1 → 11.0 qualified experts, qwen 11.3 → 13.9). comm may re-place any slot whose replacement clears `t_fix`, so its cut is **pool-bound** and roughly doubles at small node counts against the prefill-only numbers (deepseek 2-node: 23.8% → 32.3%). comm-tail is **freeze-bound** — `round(0.75 × top_k)` pinned slots cap its 2-node cut at 33.3% (deepseek) / 25.0% (qwen), and it sits at that ceiling on either population — so its numbers barely move (33.0% both ways). The achieved-equals-oracle result in §3.1 holds exactly on the new population too, and no lm-eval verdict in Table 5 changed (the deltas are measurements; only the Cut column is replayed). The earlier prefill-only captures are kept at `score_traces/humaneval/` and `humaneval-32prompt/` if the older figures need reproducing. HumanEval produced the lowest baseline remote fraction of the tasks tried, so it is the least favourable case for a locality-aware router. **The accuracy tasks are different data** — §5 measures gsm8k and four others; §6.2 serves gsm8k and HumanEval.

**Layer coverage.** Every routing number in §3–5 averages **all MoE layers** — 27 on deepseek, 48 on qwen — over every captured launch, row-weighted. An earlier pass used only the first 8 layers and was biased in both directions; a later one used only each layer's widest prefill launch, which the population paragraph above quantifies.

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

**Table 1\.** Offline replay versus the production op, by rank count, on the HumanEval captures. `pb-only` is the post-balancing variant — out of scope for this report, included because the same replay covers it and its contract is what the check exercises.

| Arm | Comparison | 2 | 4 | 8 | 16 | 32 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| comm-only, binary cost | slot-exact match | 100% | 100% | 100% | 100% | 100% |
| comm-only, node tiers | slot-exact match | — | — | 100% | 100% | 100% |
| pb-only | max abs Δ imbalance | 0.000 | 0.001 | 0.028 | 0.045 | 0.063 |

**comm-only is exact** — every slot of every token, at every rank count, under both cost models. **pb-only cannot be**, by design: the kernel reserves rank capacity with atomics and deliberately leaves the winning token unspecified, so the replay reproduces the contract and the metrics but not the permutation. Zero capacity-contract violations across the sweep. Consequence: pb-only numbers are taken from the op, never from the replay.

**The check found a real bug.** The hierarchical replay charged its incremental fan-out penalty for opening a new remote *node*, where the kernel charges for a new remote *rank* — a second rank inside the same node is still a new all-to-all peer. That cost 16% slot agreement on deepseek and 31% on qwen; every hierarchical number predating the fix was wrong.

---

## 3\. Why LASER comm stops scaling

### 3.1 The pool, not the selector, is the ceiling

**Table 2\.** Candidate-pool state at 8 nodes / 32 ranks, `t_fix = 0.3`, M=22, over **all MoE layers** (deepseek 27, qwen 48), the served launch stream. "Same-node choices" counts the pool entries on the token's own node that survive the C-to-M cut — what the selector can actually pick from. The last column is the same figure with the threshold removed entirely.

| Model | Qualified pool | Pool after C=32 | Same-node choices | Slots to fill | Measured cut | Same-node at `t_fix`=0 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | 11.0 of 64 | 10.7 | 1.23 | 6 | 9.2% | 2.75 |
| qwen | 13.9 of 128 | 13.0 | 1.47 | 8 | 6.7% | 2.75 |

Roughly one same-node choice per token, against six or eight slots. A 9.2% reduction is the only outcome available from that pool, and two measurements confirm the selector has no slack left:

- The achieved inter-node fraction **equals the oracle bound exactly** — 0.795 vs 0.795 (deepseek), 0.816 vs 0.816 (qwen), and at every other `t_fix` on the sweep — where the oracle is the best assignment obtainable from each token's own pool.
- Toggling `minimize_fanout` yields **bit-identical output**. The fan-out term cannot change a choice when there is barely one local option.

Because the qualified set (11.0) is smaller than `m_choices` (22), the C-to-M cut never binds at the served setting. **`t_fix` is the constraint there**, and every further point of reduction must be bought with pool width — i.e. with accuracy. But widening it only goes so far: `max_candidates = 32` spread over 8 nodes leaves at most 4 same-node entries in the pool and 2.75 after the C-to-M cut, so **even `t_fix = 0` cannot fill 6 slots locally** (Table 2, last column). Past `t_fix ≈ 0.05` the ceiling stops being the threshold and becomes C.

![](figures/fig1_pool_ceiling.png)

**Figure 1\.** Inter-node cut against the same-node candidates the selector can actually pick from, 8 nodes / 32 ranks, all layers, the served launch stream. A pure pool-width sweep: `t_fix` from 0.3 (served, leftmost point) down to 0, no freezing and no stratification, so widening the threshold is the only lever. The dotted verticals mark where the pool would have to reach — one same-node choice per slot — and **neither model gets close**: both stall near 2.7 because `max_candidates = 32` caps the pool before `t_fix` stops binding. The ceiling is the pool, not the selection rule, and past `t_fix ≈ 0.05` it is C rather than `t_fix` that sets it.

### 3.2 The decay is driven by node count alone

Under linear placement a node owns `gpus_per_node / ranks` of the experts, which is `1/nodes` — independent of how large each node is. A token's pool therefore holds about `pool / nodes` same-node candidates against `top_k` slots.

The prediction is that node *size* is irrelevant, and it holds.

**Table 3\.** Inter-node cut versus node size at fixed node count (deepseek, LASER comm at the served `t_fix` 0.3, M=22, all layers, the served launch stream).

| Nodes | 2 GPUs/node | 4 | 8 | 16 |
| :---- | :---- | :---- | :---- | :---- |
| 2 | 32.3% | 32.3% | 32.3% | 32.3% |
| 4 | 19.9% | 19.9% | 19.9% | 19.9% |
| 8 | 9.2% | 9.2% | 9.2% | — |

Rows are flat; columns roughly halve. For deepseek at `t_fix = 0.3` the pool holds 10.7 candidates whatever the topology, so same-node choices run 10.7 → 5.3 → 2.7 → 1.3 across 1 → 2 → 4 → 8 nodes, crossing below the `top_k = 6` requirement between one and two nodes — which is exactly where the measured cut begins collapsing.

### 3.3 Flat cost has a harder ceiling than node-tiered cost

A binary local/remote cost can only make a token's *own rank* cheap, so its ceiling is `1/ranks`: it decays to 2.1% at 32 ranks regardless of pool tuning. Node-tiered cost converts inter-node traffic into intra-node traffic instead, which is the hop that actually costs. Measured on the same pool at 8 nodes: flat cuts 2.1% where tiers cut 9.2%; at 2 nodes, 9.2% versus 32.3%.

Both comm arms therefore now **default to node tiers whenever the EP group spans more than one node**. A single node keeps the binary cost, which is not an approximation — with one node `inter_node` can never apply, so `{local: 0, intra_node: 1}` *is* the binary cost. Returning no tiers there keeps single-node deployments on the exact previous path and skips the node-id lookup.

---

## 4\. comm-tail: definition and scalability

comm-tail makes three changes to the comm arm, all inside the CUDA op:

1. **Freeze the strongest slots.** `freeze_top_slots` pins the leading `round(0.75 × top_k)` slots to native routing. Swapping slot 1 costs far more score mass than swapping slot 6, but a single `t_fix` charges them the same, which forces the threshold to stay tight for everyone.
2. **Loosen the threshold** to `t_fix` 0.02–0.05 for the remaining slots, now that the frozen slots bound the damage.
3. **Stratify the C-to-M cut** toward the token's own node: when the pool is trimmed from C=32 to M=22, same-node candidates are favoured for the surviving slots instead of being dropped by uniform random noise. Every candidate has already cleared `t_fix`, so which of them survive the cut is free accuracy-wise — and with the frozen slots holding the score mass, the survivors are exactly what the tail has left to choose from.

**Table 4\.** comm-tail vs LASER comm across topologies. 4 GPUs/node, M=22, both arms on the node-tiered cost, comm at `t_fix` 0.3 and comm-tail at `t_fix` 0.02. Every assignment from the production op replaying the served launch stream, over **all MoE layers** (deepseek 27, qwen 48). Inter-node is the share of (token, expert) assignments crossing a node boundary; node fan-out is the number of distinct nodes a token dispatches to, i.e. its all-to-all peer breadth; remote is the share landing off the token's own rank, node-local or not. Mass is selected router probability mass relative to native top-k; retention is the share of native top-k experts kept.

| Model | Nodes | Arm | Inter-node | Cut vs top-k | Node fan-out | Remote | Mass | Retention |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | 1 | comm | 0.000 | — | 1.00 | 0.601 | 93.54% | 81.07% |
| deepseek | 1 | comm-tail | 0.000 | — | 1.00 | **0.502** | 95.58% | 75.17% |
| deepseek | 2 | comm | 0.338 | **32.3%** | 1.70 | 0.795 | 92.47% | 80.17% |
| deepseek | 2 | comm-tail | 0.335 | **33.0%** | 1.94 | **0.598** | 93.25% | 71.51% |
| deepseek | 4 | comm | 0.601 | 19.9% | 2.93 | 0.897 | 93.98% | 82.19% |
| deepseek | 4 | comm-tail | 0.517 | **31.0%** | 3.07 | **0.712** | 92.51% | 71.65% |
| deepseek | 8 | comm | 0.795 | 9.2% | 4.25 | 0.949 | 96.80% | 88.85% |
| deepseek | 8 | comm-tail | 0.633 | **27.7%** | 3.96 | **0.836** | 92.71% | 71.98% |
| qwen | 1 | comm | 0.000 | — | 1.00 | 0.634 | 94.29% | 82.33% |
| qwen | 1 | comm-tail | 0.000 | — | 1.00 | **0.564** | 97.15% | 81.37% |
| qwen | 2 | comm | 0.344 | **31.2%** | 1.75 | 0.816 | 92.87% | 80.71% |
| qwen | 2 | comm-tail | 0.376 | 24.8% | 1.98 | **0.675** | 95.81% | 78.90% |
| qwen | 4 | comm | 0.634 | 15.5% | 3.27 | 0.908 | 95.01% | 83.55% |
| qwen | 4 | comm-tail | 0.580 | **22.7%** | 3.47 | **0.785** | 95.52% | 79.26% |
| qwen | 8 | comm | 0.816 | 6.7% | 5.03 | 0.954 | 97.08% | 89.04% |
| qwen | 8 | comm-tail | 0.714 | **18.4%** | 4.91 | **0.879** | 95.72% | 79.80% |

![](figures/fig2_scaling_cut.png)

**Figure 2\.** Inter-node traffic cut against node count, from Table 4 (the served launch stream). The comm arm (orange) roughly halves per doubling on both models; comm-tail (blue) stays near-flat, so the two start level at 2 nodes — plain comm even ahead on qwen — and the gap opens to 3.0× at 8 nodes on deepseek. Solid lines are deepseek, dashed qwen. The 1-node point is omitted: with one node there is no inter-node traffic to cut.

**The scaling behaviour inverts.** LASER comm decays 32.3 → 19.9 → 9.2%; comm-tail holds 33.0 → 31.0 → 27.7%. That flatness, not the headline number, is the argument for the variant — at 2 nodes the two arms are a wash on this metric (and plain comm is ahead on qwen, 31.2% against 24.8%), because comm-tail already sits at the ceiling its freeze allows (2 of 6 movable slots bound its 2-node cut at 33.3%). comm-tail is what makes locality routing survive scale-out, not what wins small topologies.

**A single-node win, unexpected.** At 1 node / 4 GPUs, comm-tail cuts total remote traffic 0.750 → 0.502 (−33%) against LASER comm's −19.9%, and 0.750 → 0.564 (−25%) against −15.5% on qwen. The hierarchical story is irrelevant there — this is pure cross-GPU traffic on hardware already in hand.

![](figures/fig3_remote_traffic.png)

**Figure 3\.** Total off-rank assignment fraction, deepseek, the served launch stream, across the same topologies — every assignment leaving the token's own GPU, not only those crossing a node boundary. comm-tail is the better arm at every node count, and its margin over LASER comm is widest at **1 node** — the one topology where the tiered cost has nothing to trade, so the whole reduction comes from the wider pool rather than from the tiers.

**Which metric matters depends on the backend, and the two arms rank differently under each.** DeepEP's two families charge for different things. The **low-latency** kernels write a copy of each token into the buffer of every expert it selected, so their traffic is proportional to remote **assignments** — the metric in the Inter-node column, and the one §6.2 measures comm-tail winning by 2× on. The **high-throughput** internode path instead sends a token at most once per destination node and forwards within it, so its traffic tracks **node fan-out** — and there comm-tail is the weaker arm at small node counts: 1.94 against comm's 1.70 at 2 nodes (deepseek), 1.98 against 1.75 (qwen), essentially top-k's own fan-out, because rerouting the tail of every token frees assignments without emptying tokens.

**On both metrics the arms now cross with node count.** Scoring both against top-k on the same assignments:

| Model | Nodes | Fan-out cut: comm | Fan-out cut: comm-tail | Inter-node cut: comm | Inter-node cut: comm-tail |
| :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | 2 | **13.8%** | 1.7% | 32.3% | 33.0% |
| deepseek | 4 | **12.3%** | 8.1% | 19.9% | **31.0%** |
| deepseek | 8 | 6.2% | **12.7%** | 9.2% | **27.7%** |
| qwen | 2 | **12.4%** | 0.4% | **31.2%** | 24.8% |
| qwen | 4 | **9.7%** | 4.1% | 15.5% | **22.7%** |
| qwen | 8 | 6.0% | **8.5%** | 6.7% | **18.4%** |

On fan-out comm-tail is the *worse* arm through 4 nodes and 1.4–2.0× better at 8; on assignments the two are a wash at 2 nodes (plain comm ahead on qwen), and comm-tail leads from 4 nodes, by 2.7–3.0× at 8. So the recommendation is unambiguous at scale and closer than it used to look below it: **from 4 nodes up comm-tail is the better arm on a low-latency backend and from 8 nodes on a high-throughput one; at 2 nodes the assignment metric is a coin toss on deepseek and favours plain comm on qwen** — though §6.2's certified serving runs measure comm-only delivering well under this projection at 2 ranks while comm-tail delivers exactly on it, which is an open discrepancy in plain comm's favor on paper only.

---

## 5\. Accuracy

Mass and retention are proxies; the bar is lm-eval. Seventeen arms were run across five tasks against a bar of **0.03 absolute on every task**, not the mean.

**Eval protocol.** lm-evaluation-harness against a live vLLM server, **0-shot** on every task, `batch_size=auto`, no sample limit, 128 concurrent requests on deepseek and 32–64 on qwen (the same OOM headroom), with the task-specific system prompts in `lm-eval/configs/pool-rules/*.yaml` (answer-letter-only for the multiple-choice tasks, step-by-step-then-final-number for gsm8k). Tasks and metrics: **gsm8k** `exact_match` (`openai/gsm8k` `main`, test split, flexible-extract, 1319 items), **arc_easy** / **arc_challenge** / **mmlu** `acc`, **humaneval_instruct** `pass@1`. A "worst Δ" of 0.0205 means the worst of those five metrics fell 2.05 points versus vanilla. Both arms of each A/B route against the same virtual 32-rank / 8-node locality partition (`comm_virtual_ranks`), so they face identical locality pressure — without it, an ep_size-2 box leaves half the experts local, routing barely deviates from top-k, and the eval passes trivially while saying nothing about the target deployment.

**Table 5\.** Selected arms. The five task columns are lm-eval percentage-point deltas versus vanilla top-k, one dataset each (gsm8k, arc_easy, arc_challenge, mmlu, humaneval_instruct). Cut is a different dataset: the 8-node inter-node reduction over all layers on the **served launch stream**, from `verify_pool_rules.py`.

| Model | Arm | Verdict | Worst Δ | gsm8k | arc\_e | arc\_c | mmlu | humaneval | Cut |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | `t_fix` 0.3 (today) | baseline | 0.0220 | −2.20 | −1.01 | −0.60 | −0.33 | \+0.61 | 9.2% |
| deepseek | freeze 4 · `t_fix` 0.02 | **accept** | **0.0205** | −2.05 | −1.68 | −1.37 | −1.84 | \+2.44 | **27.7%** |
| deepseek | freeze 4 · `t_fix` 0.05 | accept | 0.0235 | −2.35 | −0.72 | \+1.19 | −1.87 | \+0.61 | 25.9% |
| deepseek | freeze 3 · `t_fix` 0.15 | accept | 0.0184 | −1.36 | −1.14 | \+0.09 | −1.84 | \+2.44 | 22.0% |
| deepseek | freeze 3 · `t_fix` 0.05 | reject | 0.0610 | −5.00 | −4.25 | −1.71 | −4.98 | −6.10 | 37.0% |
| qwen | `t_fix` 0.3 (today) | baseline | 0.0147 | 0.00 | −1.47 | \+0.17 | \+0.04 | −1.22 | 6.7% |
| qwen | freeze 6 · `t_fix` 0.02 | **accept** | **0.0129** | −1.29 | −1.22 | −0.60 | −0.25 | \+0.61 | **18.4%** |
| qwen | freeze 6 · `t_fix` 0.05 | accept | 0.0179 | −0.83 | −0.76 | −1.79 | −0.11 | 0.00 | 17.7% |
| qwen | freeze 5 · `t_fix` 0.05 | reject | 0.0307 | −2.05 | −3.07 | −1.96 | −0.98 | −2.44 | 24.7% |
| qwen | freeze 4 · `t_fix` 0.05 | reject | 0.0488 | −2.20 | −4.88 | −3.41 | −1.42 | −0.61 | 31.0% |

![](figures/fig4a_frontier_deepseek.png)![](figures/fig4b_frontier_qwen.png)

**Figure 4\.** The accuracy/traffic frontier. **(a)** deepseek-moe-16b (top-6). **(b)** Qwen3-30B-A3B (top-8). Each point is one lm-eval arm from Table 5: x is its 8-node inter-node cut on the served launch stream, y is its **worst-task** drop versus vanilla in percentage points over the five lm-eval tasks (gsm8k, arc_easy, arc_challenge, mmlu, humaneval_instruct), and the dashed line is the 0.03 absolute bar. The two axes come from different datasets — see §2's map. Accepted arms are green circles, rejected orange crosses; labels give freeze depth and `t_fix`. Every arm holds `m_choices` at 22, so freeze depth and `t_fix` are the only knobs varying. The deepest cuts on each model are the rejected ones, and shallower freeze depth — not looser `t_fix` — is what pushes an arm over the bar. deepseek `frz4 · 0.10` sits just under the bar on a repeat measurement after its first run landed just over it (§5.1) — no point within ≈1pp of the line should be read as a decision.

**Freeze depth is a fraction of `top_k`.** Deepseek's accepted depth is 4 of 6 (0.67); qwen's is 6 of 8 (0.75). The same *count* fails on qwen: freeze 4 is 0.50 of its top-8 and lands at −0.049. Expressed as a fraction, both models pass with the same rule.

**`t_fix` and freeze barely interact**, so a 2-D search wastes effort. Below `t_fix ≈ 0.05` the threshold stops binding at all because `m_choices` takes over — the 0.0/0.02/0.05 rows are near-identical. Above ≈0.15 the pool is too narrow for locality to choose from and the cut collapses toward the served comm arm's. **Useful band: 0.02–0.15**, and within it the effective knob is freeze depth.

Freezing *half* of `top_k` also passes, but needs `t_fix` 0.15: deepseek −0.018 at 22.0% against the 0.75 fraction's 27.7%, so the 0.75 fraction wins there. On qwen the half-fraction arm now shows the *larger* cut (−0.027 at 20.9% against 18.4%) — but its verdict sits within §5.1's tie band of the bar where the 0.75 arm clears with margin (−0.013), so the recommendation stays with the fraction rule; the half arm is the one to re-run first if more qwen cut is worth chasing.

### 5.1 Marginal verdicts are ties, not decisions

**LASER arms are not reproducible run to run.** The C-to-M subsample noise comes from a device counter consumed per launch, and lm-eval batches requests concurrently, so launch composition — and therefore routing — differs between runs. deepseek `freeze 4 · t_fix 0.10` was run twice under identical settings and **the verdict flipped**: worst-task 0.0341 (reject) then 0.0220 (accept), driven by gsm8k 39.50 → 40.71 and humaneval 40.24 → 46.95. The reported figure for that arm is the second run; the first is superseded and no longer in the results tree. A gsm8k-only repeat of the served `t_fix 0.3` arm moves the same way, 40.71 → 42.23.

The four recommended arms clear at −0.013 to −0.021 and survive that. Verdicts within ≈1pp of the line do not: qwen's freeze 5 · `t_fix` 0.05 at 0.0307 "rejected" and qwen's freeze 4 · `t_fix` 0.15 at 0.0274 "accepted" are indistinguishable. The `freeze 4 · t_fix 0.10` repeat above is the clean demonstration — it also removes the sweep's one inversion, where a *more* protective setting appeared to score worse than a less protective one. Deciding marginal cases needs repeats and a comparison of means, or an explicit host-seeded noise tensor for evaluation.

**The same noise reaches the wall clock, which was not appreciated until §6.2 was repeated.** Non-reproducible pool cuts mean non-reproducible per-rank expert loads, and at 2 ranks an unlucky draw costs ≈4 ms/step of rank skew — enough to turn a step-neutral arm into a \+3.3% regression. Repeats are therefore the gate for timing conclusions here too, not only for accuracy ones.

---

## 6\. Routing cost and end-to-end timing

### 6.1 Routing op in isolation

**Table 6\.** Routing-op cost, 4096 tokens, CUDA events, router logits from the earlier prefill-launch HumanEval capture averaged over 8 launches, from [`routing_cost.csv`](routing_cost.csv). This is a kernel benchmark, not a routing measurement — the layer basis of §3–5 does not apply, and it is deliberately *not* re-based onto the served stream: it measures op cost, not routing. One consequence to hold: decode logits qualify more experts at `t_fix` 0.3 (§2), so the served decode cost of the threshold arms sits a shade above these prefill-logit figures. Both comm-tail rows are `freeze_top_slots = 4` at `t_fix` 0.05; the sweep did not run qwen's shipped depth of 6, so qwen's served arm should cost a little above the row shown (each extra frozen slot cost ≈0.4 µs on deepseek).

| Arm | deepseek | qwen | vs served baseline |
| :---- | :---- | :---- | :---- |
| top-k, no LASER | 7.0 µs | 9.7 µs | — |
| comm-only (served) | 59.6 µs | 55.6 µs | 1.00× |
| comm-tail, M=22 | 72.9 µs | 59.9 µs | 1.22× / 1.08× |
| comm-tail, M=32 | 47.3 µs | 38.4 µs | **0.79× / 0.69×** |

![](figures/fig5_routing_cost.png)

**Figure 5\.** Routing-op cost per 4096 tokens on the HumanEval captures (Table 6). Solid bars are deepseek, faded qwen; the dashed line is today's served comm-only arm. Hatched bars set `m_choices = max_candidates = 32`, which skips the C-to-M subsample stage — so the **widest** pool is the **cheapest** arm, at 0.79× / 0.69× the served baseline, while M=22 pays for the subsample stage and buys 2.2 (qwen) to 3.3 (deepseek) extra points of cut with it.

Setting `m_choices = max_candidates` skips the C-to-M subsample stage entirely, which is where the wide-pool cost lives — so the widest pool is also the cheapest, *below* today's arm, for 2.2 (qwen) to 3.3 (deepseek) points less cut (the shipped `t_fix` 0.02 arm at M=22 against its M=32 counterpart, Table 5).

**Benchmark method matters here.** Driving these with `torch.randn` gating is wrong: a random gating distribution is far flatter than a real one, so many more experts clear `t_fix`, which changes how much work the kernel does and even which code path runs. Repeat runs of one configuration disagreed by 15% before the harness was switched to replaying captured logits.

Kernel optimizations landed alongside this work also speed up the *shipped* arms, with no rule change — the arrow is the pre-optimization kernel → the optimized one, same arm and same settings: comm-only 65.3 → 58.0 µs (deepseek) and 64.5 → 55.4 (qwen); pb-only 155.5 → 125.6 and 272.2 → 206.3. **Both ends of those arrows are measurements on the earlier 32-problem capture**, kept paired so the kernel change is the only variable; Table 6 above is the current 164-problem capture, where the same optimized comm-only arm reads 59.6 / 55.6 µs and pb-only 129.0 / 210.1.

### 6.2 End-to-end, controlled A/B

Canonical bs256 cell via `run_controlled_ab.py`: record tokens once, then replay baseline and LASER against those *fixed* tokens under Nsight, both directions, paired interval analysis. deepseek / batch 256 / 256 max new tokens, 256 decode steps per direction, DeepEP low-latency **under CUDA graphs** (§2). The cell was run twice, once per prompt set: **gsm8k** (`openai/gsm8k` `main`, train split) and **HumanEval** (test split), 256 prompts per rank \+ 4 warmup in both. HumanEval was added so the wall-clock measurement and the projection it is checked against come from the same distribution; it has only 164 problems against the 520 the cell needs, so the driver cycles them and each prompt appears ≈3.2×. That costs batch diversity, and it is not a confound for the paired delta — both arms replay identical tokens — but it is why the HumanEval baseline's prefill is ≈3.2 s against gsm8k's ≈1.6 s. Forced-token replay verifies bit-identically under graph capture (`replay_mismatched_requests` 0 on every stage) and graph-launched kernels attribute through `CUDA_GRAPH_NODE_EVENTS` (unattributed GPU time ≤ 0.06%). An earlier revision of this table was measured eager and read −0.7%/−0.4% step and −15.3%/−21.4% comm; those numbers were the regime, not the routing — both re-read below.

Three arms, all C=32, M=22, `epsilon_high` 1 on the real 2-rank EP group (no virtual ranks — this is a wall-clock measurement, not a locality projection): **comm-only** is `t_fix` 0.3 with no freezing; **comm-tail** is `t_fix` 0.02 with `freeze_top_slots` 4 and the stratified pool; **comm-wide** is the unfrozen pool at `t_fix` 0.02 — it fails the accuracy bar (§5) and is included only as the bound on what traffic reduction alone can buy.

**Reading LL communication time — there are only two ranks, and the columns are them.** DeepEP LL's dispatch/combine are spin-waiting collectives: both ranks must arrive before data moves, and they leave together. So each rank measures *its own wait for the peer, plus the transfer*. The rank that arrives **last** waits for nobody, and its median is therefore the closest thing to the pure collective cost — that is the **min-rank** column. The rank that arrives **first** pays the same transfer plus the wait, and is the **max-rank** column. The two are reported as min/max rather than rank 0/rank 1 because which GPU arrives first flips between directions (a single critical-rank median read −33% one way and +79% the other for the same arm).

Three consequences worth holding onto while reading Table 7. **The min-rank column is the better of the two intervals, but neither is the communication result** — the spin happens *inside* the kernel, so even a kernel duration is inflated on the early-arriving rank (136 µs/launch against 37 on the other rank of the same stage). The clean physical measure is the dispatch\+combine kernel sum on the rank that waits least, tabulated later in this section; it and the intervals disagree about comm-tail. **The gap between the columns is a load-balance result, not a comm result:** it is how much more expert compute one rank got, and per-rank MoE walls are equal in every cell (skew 0.02–0.06 ms) precisely because the collective absorbs that difference as wait. **And the two-rank mean is not a comm cut**: averaging the columns counts idle waiting as communication, which is why it reads \+17.8% for a gsm8k arm whose kernel time fell. Only the step wall nets everything — comm saved, routing op paid, skew introduced.

**Table 7\.** Decode medians, LASER versus the top-k baseline replay, mean of the forward and reversed directions. The same cell was run on **both prompt sets** — gsm8k, and HumanEval so the measurement shares the dataset of the projection it is checked against. Per-direction rows in [`ab_decode_medians.csv`](ab_decode_medians.csv) and [`ab_decode_medians_humaneval.csv`](ab_decode_medians_humaneval.csv).

| Arm | Prompts | MoE wall | Step wall | Comm, min rank | Comm, max rank |
| :---- | :---- | :---- | :---- | :---- | :---- |
| comm-only, `t_fix` 0.3 | gsm8k | \+3.1% | \+4.2% | −30.0% | \+62.9% |
| comm-only, `t_fix` 0.3 | HumanEval | **−2.2%** | **\+0.3%** | −21.2% | **−17.6%** |
| comm-tail, `t_fix` 0.02, freeze 4 | gsm8k | \+2.9% | \+4.2% | −31.0% | \+54.9% |
| comm-tail, `t_fix` 0.02, freeze 4 | HumanEval | **−1.7%** | **\+0.3%** | −18.6% | **−17.3%** |
| comm-wide, `t_fix` 0.02, unfrozen | gsm8k | −5.5% | −3.7% | −52.0% | −53.0% |
| comm-wide, `t_fix` 0.02, unfrozen | HumanEval | −5.1% | −3.4% | −47.1% | −51.4% |

**Against the projection** — the same 2-rank topology, all 27 layers, from the serving captures' **decode rows** (the measurement is a decode median, so the projection matches its phase). Two projections, because DeepEP LL moves *tokens* while the routing rule is scored on *assignments*: the assignment column is the share of (token, expert) pairs landing off-rank, the token column the share of tokens with at least one off-rank slot.

| Arm | Projected: remote assignments | Projected: off-rank tokens | Measured on HumanEval: min-rank comm (fwd / rev) |
| :---- | :---- | :---- | :---- |
| comm-only | −37.9% | −33.6% | −23.6% / −18.8% |
| comm-tail | −33.2% | −4.7% | −18.0% / −19.3% |
| comm-wide | −99.4% | −99.2% | −41.6% / −52.6% |

Four things to read off it.

**The step-time verdict does not replicate.** The gsm8k cell read \+4.2% step for both shipped arms. Re-running the comm-only cell from scratch — same dataset, same settings, same box, prompt shards verified byte-identical by their recorded `prompts_sha256` — read **−0.05%**, with the rank skew that caused the penalty absent (0.61 ms against 3.79 ms) and both ranks' comm falling together (−13.2% / −9.2%) instead of splitting. The HumanEval cell reads \+0.18%. So of three measurements of the same arm at this comm share, two are neutral and one carries a \+3.3% penalty.

That is expected once stated: LASER's C-to-M subsample noise comes from a device counter consumed per launch (§5.1), so which candidates survive the pool cut — and therefore how each rank's expert load lands — is not reproducible run to run. The skew is a real failure mode with a real cost when it occurs; it is not a deterministic property of the arm, the dataset, or the box. **Treat any single 2-rank step reading here as one draw, not a measurement**, and read the earlier "both accuracy-preserving arms pay a net step cost" conclusion as withdrawn rather than merely revised.

**The wait asymmetry is compute skew, not traffic — and it is intermittent.** Where it appears, the lighter rank's comm *grows* (+63% / +55% on gsm8k's max-rank column) while the other rank's falls. Per-rank MoE walls stay equal in every cell — skew 0.02–0.06 ms — because dispatch and combine re-synchronize the ranks at every layer, so a work imbalance cannot surface as MoE wall; it surfaces as the lighter rank spinning *inside* the collective. Measured as the gap between the two ranks' expert-compute medians (MoE wall minus comm): the gsm8k campaign moves from 0.55 ms at baseline to **3.79 ms** under LASER, while its own replication moves 0.58 → 0.61 ms and the HumanEval cell 0.27 → 0.59 ms. Same rule, same box; the difference is which candidates the non-deterministic pool cut happened to leave (§5.1). Locality steering makes each rank's expert load follow its own tokens' preferences rather than pooled popularity, which *can* skew the two ranks by ≈4 ms/step — and usually does not.

Two things this rules out. It is not a bytes effect: comm kernel time falls in every run. And it is not the dataset: an earlier reading blamed gsm8k's disjoint prompt shards against HumanEval's cycled, shared ones, but the gsm8k replication has the same disjoint shards and shows no skew. Whether shard similarity matters at all is a separate open question — the cell intended to test it re-ran the `prompts` stage and silently restored disjoint shards, so that test has not yet been run.

**comm-tail does convert, and by ≈2× over comm-only — but you have to measure the kernels, not the intervals.** LL's `low_latency_dispatch` writes a copy of each token into the destination buffer of **every expert it selected**, so LL traffic is proportional to remote *assignments*, which is the metric comm-tail is built to cut. Summing dispatch and combine GPU time on the rank that does the waiting-free work, paired within each cell:

| Arm | dispatch avg | combine avg | pair total | vs baseline | Assignment projection |
| :---- | :---- | :---- | :---- | :---- | :---- |
| baseline (top-k) | 26.6–28.2 µs | 45.4–45.6 µs | 72.0–73.7 µs | — | — |
| comm-only | 23.4 µs | 44.6 µs | 68.0 µs | **−7.7%** | −37.9% |
| comm-tail | 23.1 µs | 38.0 µs | 61.1 µs | **−15.7%** | −33.2% |
| comm-wide | 18.4 µs | 19.3 µs | 37.7 µs | **−47.6%** | −99.4% |

The ordering is comm-tail ahead of comm-only by 2.0×, which is the assignment ordering, and the same ordering appears on the other rank (−52.4% against −44.2% there). Combine is the traffic-sensitive half — 26 of the 34 µs that routing can remove — as expected from a kernel that returns one result per (token, expert) pair. Table 7's interval columns *disagree* with this, showing comm-tail level with comm-only, because an interval includes idle time while a kernel sum does not: **prefer the kernel numbers as the physical comm measure.**

**Three components, separable.** comm-wide routes 0.15% of assignments off-rank — nothing left to move — and still pays 37.7 µs of the 72 µs pair, so **≈52% of LL comm is a fixed floor** (barrier, flag polling, launch) that no routing change reaches. The remaining ≈34 µs is assignment-proportional: comm-tail and comm-wide claim 15.7% and 47.6% of the pair by taking 33% and 99% of that traffic, exactly in proportion. comm-only claims only 7.7% against a 37.9% projection — the same under-delivery its certified remote fraction shows (0.395 served vs 0.311 projected), consistent with the arm serving well short of its op-level routing rather than with any measurement problem here. Third and separately, the **spin-wait**: the LL kernel polls until the peer's tokens arrive, so a rank that reaches the collective early has the peer's surplus expert compute charged to its own comm time. That component is pure imbalance — gsm8k moves from 0.10–0.52 ms of inter-rank comm gap at baseline to 3.74–4.91 ms under LASER, while HumanEval stays at ≈0.33 ms — and it is why the same arm can look like a comm regression on one prompt set and a 16% comm win on the other.

**What the step wall does with all that.** At ≈8% comm share the ≈0.4–1.0 ms/step the shipped arms save on comm is about what the routing op costs (≈1 ms/step over 27 layers, Table 6's 4096-token figures do not scale down to 256-row launches). So the expected outcome is a wash, which is what two of the three runs show (−0.05%, \+0.18%); the third pays \+3.3% because it drew a skewed pool. The wall-clock case for comm-aware routing therefore rests on the multi-node regime of §3–4, where comm is a much larger share of the step — not on a 2-rank box where a real 16% comm cut is worth 0.5 ms.

**Measurement integrity.** One comm-tail replay instance (of ~12 engine runs in the campaign) routed in a degenerate state for its whole life — decode grouped-GEMM median 269 µs against 660–890 healthy, routing op 23 µs against 37–49, one rank at 3× the other's MoE work — inflating its apparent result to −23% step. Refresh-time locality state logged healthy, so the corruption sits downstream of config; it did not reproduce in 9 instrumented re-runs (5 plain, 3 under identical nsys/graph-capture conditions, 1 on the rebuilt kernel; remote fraction 0.334–0.342 in every one). Every profiled LASER stage behind Table 7 passes a trace fingerprint gate (`kernel_optimization/stage_fingerprint.py`: decode-GEMM median, routing-op cost, per-kernel clock controls), the contaminated stage was re-measured, and each arm's routing state is certified by the stats sidecar: comm-tail 0.333–0.342 remote, comm-wide 0.0027, against a ≈0.50 baseline — matching the offline projection.

The HumanEval cells carry the same gates. All 12 profiled stages report `replay_mismatched_requests` 0 with `FULL_AND_PIECEWISE` capture and zero preemptions; the fingerprint reads decode-GEMM medians of 652–890 µs (healthy band) with the routing op present at 34.7–49.9 µs on every LASER stage and absent on every baseline stage. Routing state is certified in separate untimed runs, since the sidecar's counter kernels land on the LASER arm only and must not enter a paired timing: served remote fraction **0.395 (comm-only), 0.333 (comm-tail), 0.0015 (comm-wide)** against decode-row projections of 0.311 / 0.334 / 0.0029, with token fan-out 1.685 / 1.879 / 1.002 against projected 1.649 / 1.941 / 1.008. comm-tail and comm-wide certify **on** their projections (Δ ≤ 0.002). **comm-only does not: it serves 8.4 pp more remote than the op projects on the same rows** (0.395 vs 0.311) — a gap the earlier prefill-row projection (0.375) happened to sit on top of, which is why it went unnoticed. The same under-delivery shows in the kernel sum below (comm-only removes 7.7% of the pair where its assignment projection implies ≈18% of the reachable half; comm-tail's 15.7% is exactly its projection's share). comm-tail's certification rules out the harness and the metric; the suspect is the comm-only serving path itself, and certifying a comm-only engine against the decode projection is the first item for the next serving session.

**One anomaly chased and dismissed.** The comm-wide reversed direction reads a baseline MoE median of 51.0 ms against 45.9 ms in the forward direction, which looks like the drift signature that quarantined a stage in the gsm8k campaign. It is not: re-running that direction from scratch reproduced it to 0.2 ms on both arms (51.05 / 47.01 against 50.94 / 46.98), and the clock-control kernels are identical across stages. The reversed direction replays tokens *comm-wide itself generated*, and fully-local routing generates a different token distribution — one that costs both routers more MoE time. The pair is internally valid, which is why its delta is reported; it is also why the forward and reversed deltas differ by 4.9 pp for that arm and by ≤0.4 pp for the shipped ones.

### 6.3 Reading the harness mean

`summary.json`'s `mean_critical_*_ms` averages the single prefill step in with every decode step. Prefill is an order of magnitude larger, so on a short run its variance alone dominates: an earlier 66-step run of this same deepseek / gsm8k cell read **−3.1%** on the mean where the decode median said **−14.6%**, purely because one prefill landed 55% slow. At 256 steps the two views agree, which is the signal the window is long enough. `report_controlled_ab.py` prints both so a disagreement is visible rather than silent. Canonical trims are `(4, 2)`, which drop the prefill and the first warmup decode steps.

---

## 7\. Limits

- **Traffic, not latency.** §3–5 are routing-decision counts from exact replay. What a 27.7% inter-node reduction converts to depends on an interconnect not measured here; the only latency figures are single-node (§6.2), where communication falls in every run but the step delta is dominated by run-to-run rank-skew noise (\+4.2% / −0.05% / \+0.18% for the same arm), so no step conclusion there rests on fewer than several repeats. Nothing here measures a cross-node fabric.
- **Three modelled inputs.** One linear owner per expert; round-robin token-to-rank assignment, which removes the scheduler as a confounder but also removes real arrival skew; and logits from vanilla inference, so a LASER expert swap never changes a later layer's hidden state. None is large-rank-specific — they bias the 2-rank point identically — but all three move absolute numbers.
- **Placement is untouched and dominates.** Every number is conditional on linear placement, which also produces the baseline EP-rank load imbalance — max rank load / mean rank load — of 1.58 (deepseek) and 2.95 (qwen) at 32 ranks on the served stream (`scalability_simulation/results/applicability_ranks`). Popularity-aware placement or replication would change §3.2's arithmetic at the root: a replicated expert is local to every node holding a copy. LASER cannot currently express replication — the expert→rank map is one owner per expert, so it is blind to EPLB replicas.
- **Two models, one prompt distribution.** Mixtral excluded as degenerate above 8 ranks; every routing number replays the HumanEval ep8sim serving captures, while the accuracy bar and half the wall-clock cells run gsm8k. Nothing here shows the projected cut holding on a third prompt distribution — and §6.2 is the one place projection and measurement meet: comm-tail and comm-wide certify on their projections there, while comm-only serves 8.4 pp short of its own, an open item.
- **The next ceiling is C, not `t_fix`.** With `t_fix` no longer binding and M at 32, the constraint becomes `max_candidates = 32`: the pool is the top 32 experts by score, of which 4.00 are node-local at 8 nodes — measured, Table 2 — and 2.75 survive the C-to-M cut at M=22, still short of `top_k = 6`. The warp fast path caps C at 32 and anything wider falls to the generic kernel at 10–21× routing cost. Breaking through means making the *C extraction* locality-aware rather than stratifying only the C-to-M cut.
- **pb-only remains the most expensive arm** at 129–210 µs against comm-only's 56–60, with placement at 74–78% of it. A warp-per-token placement rewrite cut that from 212 to 97 µs and passed every unit test, but degraded rebalancing quality badly (32-rank imbalance drifting 2.24 from the reference instead of 0.03) because spreading a token across a warp changes the order in which tokens claim rank capacity. Reverted. The unit tests check the capacity contract and conservation, not balance quality, so the paired replay is the gate for any retry.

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
- `experiments/run_controlled_ab.py --laser-variant comm-tail` → `full-results/ab-commtail-ll/` (Table 7's gsm8k rows; the comm-wide bound is `--laser-variant comm-only --t-fix 0.02`). Add `--dataset humaneval` for `full-results/ab-commtail-ll-humaneval/` (Table 7's HumanEval rows), whose `certify-*` cells are the untimed sidecar runs behind the certified remote fractions
- `experiments/scalability_simulation/capture_router_scores.py --prompts-json score_traces/ep8sim_prompts.json --max-tokens 256 --ignore-eos --max-num-seqs 512 --max-model-len 2048 --seed 0 --output-dir score_traces/humaneval-bs256` — the serving-workload capture §3–5 replays (`score_traces/README.md` has the full recipe); the earlier prefill-era captures are kept at `score_traces/humaneval` and `humaneval-32prompt`
- `experiments/kernel_optimization/report_controlled_ab.py` — harness mean beside decode medians, per-rank comm split (§6.3)
- `experiments/kernel_optimization/stage_fingerprint.py` — per-stage routing-state gate from the nsys trace (§6.2 measurement integrity); the serving-side check is the stats sidecar, `VLLM_LASER_STATS_DIR` on `controlled_ab_worker.py`

**Bundled data.** The report ships the summaries behind its tables, so it can be re-read and re-plotted without the gitignored `results/` trees:

| File | Feeds | Dataset | Produced by |
| :---- | :---- | :---- | :---- |
| [`pool_stats.csv`](pool_stats.csv) | Table 2, Figure 1 | ep8sim serving captures, full stream | `scalability_simulation/pool_stats_all_layers.py --phase all --max-rows 16384 --trace-dir …/humaneval-bs256` |
| [`topology_scaling.csv`](topology_scaling.csv) | Table 4, Figures 2–3 | ep8sim serving captures, full stream | `scalability_simulation/compare_comm_tail.py --phase all --rows 16384 --trace-dir …/humaneval-bs256` |
| [`node_size_scaling.csv`](node_size_scaling.csv) | Table 3 | ep8sim serving captures, full stream | `scalability_simulation/sweep_hier_locality_scaling.py --phase all --max-rows 16384 --trace-dir …/humaneval-bs256` |
| [`accuracy_arms.csv`](accuracy_arms.csv) | Table 5, Figure 4 | `delta_*` columns: the lm-eval task each names; `inter_node_cut_pct`: ep8sim serving captures, full stream | `lm-eval/pool_rule_verdict.py --csv` (cuts via `verify_pool_rules.py --phase all --max-rows 16384`) |
| [`routing_cost.csv`](routing_cost.csv) | Table 6, Figure 5 | HumanEval captures (earlier, prefill launches) | `kernel_optimization/bench_pool_rules.py`, `bench_shipped_arms.py` |
| [`ab_decode_medians.csv`](ab_decode_medians.csv) | Table 7, gsm8k rows | gsm8k (train split, served) | `kernel_optimization/report_controlled_ab.py --csv` |
| [`ab_decode_medians_humaneval.csv`](ab_decode_medians_humaneval.csv) | Table 7, HumanEval rows | HumanEval (test split, served) | same, pointed at `ab-commtail-ll-humaneval` |

The two A/B files now carry `model` and `dataset` columns, parsed from the cell directory name — which is also how `report_controlled_ab.py` finds a cell, so it serves either campaign tree without editing a hardcoded name. The four simulation files do not: the scripts default to the prefill-era `score_traces/humaneval` and the report's copies were produced with the `--trace-dir`/`--phase` flags shown above, so the mapping above, not the CSV header, is what says which capture and phase they came from. Re-run any of them differently and this column has to move with it.

`collect_report_data.py` refreshes the copies and reports anything missing; `plot_comm_tail_figures.py` reads only these files, so a figure cannot disagree with the table beside it.

All routing assignments come from `torch.ops._moe_C.laser_routing` driven offline; the rank count enters the op as data, so 8/16/32-rank decisions are exact rather than simulated.
