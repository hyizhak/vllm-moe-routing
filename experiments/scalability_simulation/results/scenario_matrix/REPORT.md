# Multi-model, multi-dataset LASER routing simulation

This report covers **62 trace configurations** across **4 MoE models** and **7 datasets**. The 2-GPU communication calibration is measured from recorded routing traces; the other topologies and every post-balance value are deterministic trace-calibrated projections.

The deployment matrix is topology-aware: 2, 4, and 8 GPUs are single-node cases; the larger cases use 8 GPUs per node across two and four nodes. `Inter-node gain` is therefore shown only for the multi-node cases. `PB cross-node Δ` is post-balance minus communication-only cross-node traffic in percentage points, so a positive value is a locality cost.

`PB gain` is the percentage of LASER-Comm's excess rank imbalance `(I - 1)` removed by post-balancing. `Comm gain` is the relative reduction in remote assignments from Top-k to LASER-Comm. Positive is better for both. The post-balance capacity factor is 1.10.

## Scenario / post-balancing gain / communication gain

The table uses the widest captured candidate setting for each model/dataset pair; every captured width is retained in `scenario_gains.csv`.

| Scenario (C/M) | Topology | PB gain | Comm gain | Inter-node gain | Combined balance gain | PB cross-node Δ |
|---|---|---:|---:|---:|---:|---:|
| deepseek/arc_challenge (12/9) | 2 GPUs (1 node) | 12.4% | 6.4% | — | 0.0% | — |
| deepseek/arc_challenge (12/9) | 4 GPUs (1 node) | 44.1% | 6.0% | — | 20.9% | — |
| deepseek/arc_challenge (12/9) | 8 GPUs (1 node) | 68.3% | 4.5% | — | 60.7% | — |
| deepseek/arc_challenge (12/9) | 8 GPUs/node × 2 nodes | 79.3% | 2.8% | 2.8% | 79.6% | +1.1 pp |
| deepseek/arc_challenge (12/9) | 8 GPUs/node × 4 nodes | 89.6% | 1.6% | 1.6% | 89.8% | +1.0 pp |
| deepseek/arc_easy (12/9) | 2 GPUs (1 node) | 13.2% | 6.1% | — | 9.9% | — |
| deepseek/arc_easy (12/9) | 4 GPUs (1 node) | 41.2% | 5.7% | — | 25.6% | — |
| deepseek/arc_easy (12/9) | 8 GPUs (1 node) | 66.6% | 4.3% | — | 61.9% | — |
| deepseek/arc_easy (12/9) | 8 GPUs/node × 2 nodes | 79.4% | 2.7% | 2.7% | 79.7% | +1.0 pp |
| deepseek/arc_easy (12/9) | 8 GPUs/node × 4 nodes | 89.3% | 1.5% | 1.5% | 89.4% | +0.9 pp |
| deepseek/gsm8k (12/9) | 2 GPUs (1 node) | 15.9% | 6.4% | — | 10.4% | — |
| deepseek/gsm8k (12/9) | 4 GPUs (1 node) | 44.0% | 5.9% | — | 28.8% | — |
| deepseek/gsm8k (12/9) | 8 GPUs (1 node) | 68.2% | 4.5% | — | 66.2% | — |
| deepseek/gsm8k (12/9) | 8 GPUs/node × 2 nodes | 83.0% | 2.8% | 2.8% | 83.5% | +1.1 pp |
| deepseek/gsm8k (12/9) | 8 GPUs/node × 4 nodes | 91.5% | 1.6% | 1.6% | 91.6% | +1.0 pp |
| deepseek/humaneval (12/9) | 2 GPUs (1 node) | 16.3% | 11.4% | — | -267.8% | — |
| deepseek/humaneval (12/9) | 4 GPUs (1 node) | 68.5% | 10.6% | — | -21.3% | — |
| deepseek/humaneval (12/9) | 8 GPUs (1 node) | 82.2% | 8.0% | — | 40.1% | — |
| deepseek/humaneval (12/9) | 8 GPUs/node × 2 nodes | 86.8% | 5.0% | 5.0% | 71.8% | +2.2 pp |
| deepseek/humaneval (12/9) | 8 GPUs/node × 4 nodes | 88.7% | 2.8% | 2.8% | 86.3% | +1.9 pp |
| deepseek/mmlu (12/9) | 2 GPUs (1 node) | 21.4% | 6.4% | — | 25.8% | — |
| deepseek/mmlu (12/9) | 4 GPUs (1 node) | 43.9% | 5.9% | — | 23.0% | — |
| deepseek/mmlu (12/9) | 8 GPUs (1 node) | 68.2% | 4.5% | — | 57.3% | — |
| deepseek/mmlu (12/9) | 8 GPUs/node × 2 nodes | 78.2% | 2.8% | 2.8% | 77.6% | +1.1 pp |
| deepseek/mmlu (12/9) | 8 GPUs/node × 4 nodes | 88.1% | 1.6% | 1.6% | 88.3% | +1.0 pp |
| llama4/math500 (8/4) | 2 GPUs (1 node) | 81.9% | 79.0% | — | 60.6% | — |
| llama4/math500 (8/4) | 4 GPUs (1 node) | 93.8% | 57.6% | — | 90.6% | — |
| llama4/math500 (8/4) | 8 GPUs (1 node) | 95.6% | 34.9% | — | 96.2% | — |
| llama4/math500 (8/4) | 8 GPUs/node × 2 nodes | 98.0% | 19.2% | 19.2% | 98.3% | +9.3 pp |
| llama4/math500 (8/4) | 8 GPUs/node × 4 nodes | 98.5% | 19.2% | 19.2% | 98.7% | +33.1 pp |
| llama4/sharegpt (8/4) | 2 GPUs (1 node) | 82.5% | 83.6% | — | 48.9% | — |
| llama4/sharegpt (8/4) | 4 GPUs (1 node) | 94.2% | 61.0% | — | 85.8% | — |
| llama4/sharegpt (8/4) | 8 GPUs (1 node) | 95.8% | 36.9% | — | 92.4% | — |
| llama4/sharegpt (8/4) | 8 GPUs/node × 2 nodes | 96.7% | 20.3% | 20.3% | 96.6% | +9.8 pp |
| llama4/sharegpt (8/4) | 8 GPUs/node × 4 nodes | 97.9% | 20.3% | 20.3% | 97.1% | +32.9 pp |
| mixtral/arc_challenge (6/5) | 2 GPUs (1 node) | 31.3% | 12.6% | — | -29.3% | — |
| mixtral/arc_challenge (6/5) | 4 GPUs (1 node) | 66.4% | 9.9% | — | 40.7% | — |
| mixtral/arc_challenge (6/5) | 8 GPUs (1 node) | 77.4% | 6.4% | — | 72.4% | — |
| mixtral/arc_challenge (6/5) | 8 GPUs/node × 2 nodes | 91.7% | 6.4% | 0.0% | 91.0% | +43.6 pp |
| mixtral/arc_challenge (6/5) | 8 GPUs/node × 4 nodes | 97.8% | 6.4% | 0.0% | 97.7% | +72.4 pp |
| mixtral/arc_easy (6/5) | 2 GPUs (1 node) | 29.8% | 12.0% | — | -26.0% | — |
| mixtral/arc_easy (6/5) | 4 GPUs (1 node) | 64.6% | 9.4% | — | 38.1% | — |
| mixtral/arc_easy (6/5) | 8 GPUs (1 node) | 76.3% | 6.0% | — | 72.1% | — |
| mixtral/arc_easy (6/5) | 8 GPUs/node × 2 nodes | 91.6% | 6.0% | 0.0% | 91.0% | +43.6 pp |
| mixtral/arc_easy (6/5) | 8 GPUs/node × 4 nodes | 97.8% | 6.0% | 0.0% | 97.6% | +72.4 pp |
| mixtral/gsm8k (6/5) | 2 GPUs (1 node) | 39.7% | 15.6% | — | -7.9% | — |
| mixtral/gsm8k (6/5) | 4 GPUs (1 node) | 72.8% | 12.3% | — | 58.9% | — |
| mixtral/gsm8k (6/5) | 8 GPUs (1 node) | 81.7% | 7.8% | — | 81.7% | — |
| mixtral/gsm8k (6/5) | 8 GPUs/node × 2 nodes | 92.3% | 7.8% | 0.0% | 92.2% | +43.6 pp |
| mixtral/gsm8k (6/5) | 8 GPUs/node × 4 nodes | 98.0% | 7.8% | 0.0% | 98.0% | +72.4 pp |
| mixtral/humaneval (6/5) | 2 GPUs (1 node) | 43.6% | 16.0% | — | 9.6% | — |
| mixtral/humaneval (6/5) | 4 GPUs (1 node) | 73.5% | 12.6% | — | 59.9% | — |
| mixtral/humaneval (6/5) | 8 GPUs (1 node) | 82.2% | 8.0% | — | 81.8% | — |
| mixtral/humaneval (6/5) | 8 GPUs/node × 2 nodes | 92.3% | 8.0% | 0.0% | 92.2% | +43.6 pp |
| mixtral/humaneval (6/5) | 8 GPUs/node × 4 nodes | 98.0% | 8.0% | 0.0% | 98.0% | +72.4 pp |
| mixtral/mmlu (6/5) | 2 GPUs (1 node) | 28.1% | 13.2% | — | -78.6% | — |
| mixtral/mmlu (6/5) | 4 GPUs (1 node) | 68.0% | 10.4% | — | 24.9% | — |
| mixtral/mmlu (6/5) | 8 GPUs (1 node) | 78.5% | 6.7% | — | 62.2% | — |
| mixtral/mmlu (6/5) | 8 GPUs/node × 2 nodes | 91.9% | 6.7% | 0.0% | 89.7% | +43.6 pp |
| mixtral/mmlu (6/5) | 8 GPUs/node × 4 nodes | 97.8% | 6.7% | 0.0% | 97.4% | +72.4 pp |
| qwen/arc_challenge (16/14) | 2 GPUs (1 node) | 50.3% | 20.1% | — | -68.8% | — |
| qwen/arc_challenge (16/14) | 4 GPUs (1 node) | 83.1% | 19.8% | — | 39.0% | — |
| qwen/arc_challenge (16/14) | 8 GPUs (1 node) | 91.6% | 17.0% | — | 73.0% | — |
| qwen/arc_challenge (16/14) | 8 GPUs/node × 2 nodes | 94.4% | 12.0% | 12.0% | 87.1% | +5.7 pp |
| qwen/arc_challenge (16/14) | 8 GPUs/node × 4 nodes | 95.5% | 7.2% | 7.2% | 93.7% | +5.2 pp |
| qwen/arc_easy (16/14) | 2 GPUs (1 node) | 48.0% | 19.2% | — | -40.7% | — |
| qwen/arc_easy (16/14) | 4 GPUs (1 node) | 82.3% | 18.9% | — | 42.9% | — |
| qwen/arc_easy (16/14) | 8 GPUs (1 node) | 91.2% | 16.3% | — | 74.8% | — |
| qwen/arc_easy (16/14) | 8 GPUs/node × 2 nodes | 94.2% | 11.4% | 11.4% | 87.9% | +5.4 pp |
| qwen/arc_easy (16/14) | 8 GPUs/node × 4 nodes | 95.3% | 6.9% | 6.9% | 93.9% | +4.9 pp |
| qwen/gsm8k (16/14) | 2 GPUs (1 node) | 65.8% | 29.2% | — | 11.3% | — |
| qwen/gsm8k (16/14) | 4 GPUs (1 node) | 88.4% | 28.7% | — | 56.3% | — |
| qwen/gsm8k (16/14) | 8 GPUs (1 node) | 94.2% | 24.7% | — | 79.1% | — |
| qwen/gsm8k (16/14) | 8 GPUs/node × 2 nodes | 96.2% | 17.4% | 17.4% | 89.1% | +8.4 pp |
| qwen/gsm8k (16/14) | 8 GPUs/node × 4 nodes | 96.9% | 10.5% | 10.5% | 94.6% | +7.6 pp |
| qwen/humaneval (16/14) | 2 GPUs (1 node) | 59.7% | 24.8% | — | 1.7% | — |
| qwen/humaneval (16/14) | 4 GPUs (1 node) | 86.3% | 24.3% | — | 64.0% | — |
| qwen/humaneval (16/14) | 8 GPUs (1 node) | 93.2% | 21.0% | — | 84.1% | — |
| qwen/humaneval (16/14) | 8 GPUs/node × 2 nodes | 95.5% | 14.7% | 14.7% | 92.2% | +7.0 pp |
| qwen/humaneval (16/14) | 8 GPUs/node × 4 nodes | 96.4% | 8.9% | 8.9% | 96.2% | +6.4 pp |
| qwen/mmlu (16/14) | 2 GPUs (1 node) | 47.5% | 19.1% | — | -63.9% | — |
| qwen/mmlu (16/14) | 4 GPUs (1 node) | 82.2% | 18.7% | — | 30.3% | — |
| qwen/mmlu (16/14) | 8 GPUs (1 node) | 91.1% | 16.1% | — | 65.3% | — |
| qwen/mmlu (16/14) | 8 GPUs/node × 2 nodes | 94.1% | 11.3% | 11.3% | 82.9% | +5.3 pp |
| qwen/mmlu (16/14) | 8 GPUs/node × 4 nodes | 95.3% | 6.8% | 6.8% | 91.5% | +4.9 pp |

## Where the gains are most pronounced

### Post-balancing (pure expert ownership only)

- llama4/math500 C/M 8/4 at 16 GPUs: 98.0% of the communication stage's excess rank imbalance removed.
- qwen/gsm8k C/M 16/14 at 32 GPUs: 96.9% of the communication stage's excess rank imbalance removed.
- llama4/sharegpt C/M 8/4 at 16 GPUs: 96.7% of the communication stage's excess rank imbalance removed.
- qwen/humaneval C/M 16/14 at 32 GPUs: 96.4% of the communication stage's excess rank imbalance removed.
- qwen/arc_challenge C/M 16/14 at 32 GPUs: 95.5% of the communication stage's excess rank imbalance removed.

### Communication (measured 2-GPU traces)

- llama4/sharegpt C/M 8/4: 83.6% fewer remote assignments (0.482 → 0.079).
- llama4/math500 C/M 8/4: 79.0% fewer remote assignments (0.485 → 0.102).
- qwen/gsm8k C/M 16/14: 29.2% fewer remote assignments (0.489 → 0.346).
- qwen/humaneval C/M 16/14: 24.8% fewer remote assignments (0.507 → 0.381).
- qwen/arc_challenge C/M 16/14: 20.1% fewer remote assignments (0.496 → 0.396).

### Cross-node communication (multi-node)

- llama4/sharegpt C/M 8/4 on 8 GPUs/node × 2 nodes: 20.3% less cross-node assignment traffic in the communication stage; post-balance cross-node Δ is +9.8 pp, leaving a combined 0.6% reduction.
- llama4/math500 C/M 8/4 on 8 GPUs/node × 2 nodes: 19.2% less cross-node assignment traffic in the communication stage; post-balance cross-node Δ is +9.3 pp, leaving a combined 0.6% reduction.
- qwen/gsm8k C/M 16/14 on 8 GPUs/node × 2 nodes: 17.4% less cross-node assignment traffic in the communication stage; post-balance cross-node Δ is +8.4 pp, leaving a combined 0.6% reduction.
- qwen/humaneval C/M 16/14 on 8 GPUs/node × 2 nodes: 14.7% less cross-node assignment traffic in the communication stage; post-balance cross-node Δ is +7.0 pp, leaving a combined 0.7% reduction.
- qwen/arc_challenge C/M 16/14 on 8 GPUs/node × 2 nodes: 12.0% less cross-node assignment traffic in the communication stage; post-balance cross-node Δ is +5.7 pp, leaving a combined 0.7% reduction.

### Strong on both mechanisms at 8 GPUs (one node)

- llama4/sharegpt C/M 8/4: PB 95.8%, comm 36.9%.
- llama4/math500 C/M 8/4: PB 95.6%, comm 34.9%.
- qwen/gsm8k C/M 16/14: PB 94.2%, comm 24.7%.
- qwen/humaneval C/M 16/14: PB 93.2%, comm 21.0%.
- qwen/arc_challenge C/M 16/14: PB 91.6%, comm 17.0%.

## Recorded trace calibration

| Model | Dataset | C/M | Clean Top-k records | Clean comm records | Top-k remote | Comm remote | Measured comm gain |
|---|---|---:|---:|---:|---:|---:|---:|
| deepseek | arc_challenge | 12/9 | 9126 | 9126 | 0.500 | 0.468 | 6.4% |
| deepseek | arc_easy | 12/9 | 9126 | 9126 | 0.500 | 0.469 | 6.1% |
| deepseek | gsm8k | 12/9 | 9072 | 9072 | 0.500 | 0.468 | 6.4% |
| deepseek | humaneval | 12/9 | 9126 | 9126 | 0.500 | 0.443 | 11.4% |
| deepseek | mmlu | 12/9 | 9126 | 9126 | 0.501 | 0.469 | 6.4% |
| llama4 | math500 | 8/4 | 2544 | 5088 | 0.485 | 0.102 | 79.0% |
| llama4 | sharegpt | 8/4 | 3120 | 4320 | 0.482 | 0.079 | 83.6% |
| mixtral | arc_challenge | 6/5 | 10816 | 10816 | 0.500 | 0.437 | 12.6% |
| mixtral | arc_easy | 6/5 | 10816 | 10816 | 0.501 | 0.441 | 12.0% |
| mixtral | gsm8k | 6/5 | 10816 | 10816 | 0.500 | 0.422 | 15.6% |
| mixtral | humaneval | 6/5 | 10816 | 10816 | 0.500 | 0.420 | 16.0% |
| mixtral | mmlu | 6/5 | 10816 | 10816 | 0.501 | 0.434 | 13.2% |
| qwen | arc_challenge | 16/14 | 8112 | 10464 | 0.496 | 0.396 | 20.1% |
| qwen | arc_easy | 16/14 | 9216 | 8160 | 0.494 | 0.399 | 19.2% |
| qwen | gsm8k | 16/14 | 12000 | 10128 | 0.489 | 0.346 | 29.2% |
| qwen | humaneval | 16/14 | 9120 | 11712 | 0.507 | 0.381 | 24.8% |
| qwen | mmlu | 16/14 | 8160 | 9792 | 0.495 | 0.401 | 19.1% |

## Interpretation limits

- The recorded traces are real 2-GPU inference routing logs. The post-balance stage and all other topology points are offline projections, not end-to-end serving measurements.
- Multi-node projections group contiguous expert-parallel ranks into 8-GPU nodes. Inter-node metrics count assignment traffic crossing a node boundary; they do not assume a particular fabric bandwidth or latency ratio.
- Replicated experts are spread across nodes and routing prefers a node-local replica. The post-balance transport is capacity-driven, not topology-aware, so its cross-node delta exposes the balance/locality tradeoff instead of hiding it.
- Each scenario uses the same Top-k trace for every candidate width. The communication redirect rate is fitted from that scenario's matched LASER-Comm trace.
- GPU counts above a model's expert count use even expert replication; they are reported but excluded from the strongest-gain ranking.
- The old routing logs retain the maximum expert load and two-rank mass, not every expert count. Per-expert mass is therefore the conservative maximum-entropy reconstruction documented in the HumanEval study.
- A fixed-width candidate pool loses local-candidate coverage as GPU count grows. Communication gains should therefore be expected to taper with scale, while post-balancing gains can strengthen.

## Requested scenarios without a complete trace pair

- mixtral/math500 C/M 6/3: missing mixtral-math500-topk_moe_chunked_log.jsonl, mixtral-math500-laser-comm-only-6-3_moe_chunked_log.jsonl
- mixtral/math500 C/M 6/4: missing mixtral-math500-topk_moe_chunked_log.jsonl, mixtral-math500-laser-comm-only-6-4_moe_chunked_log.jsonl
- mixtral/math500 C/M 6/5: missing mixtral-math500-topk_moe_chunked_log.jsonl, mixtral-math500-laser-comm-only-6-5_moe_chunked_log.jsonl
- mixtral/sharegpt C/M 6/3: missing mixtral-sharegpt-topk_moe_chunked_log.jsonl, mixtral-sharegpt-laser-comm-only-6-3_moe_chunked_log.jsonl
- mixtral/sharegpt C/M 6/4: missing mixtral-sharegpt-topk_moe_chunked_log.jsonl, mixtral-sharegpt-laser-comm-only-6-4_moe_chunked_log.jsonl
- mixtral/sharegpt C/M 6/5: missing mixtral-sharegpt-topk_moe_chunked_log.jsonl, mixtral-sharegpt-laser-comm-only-6-5_moe_chunked_log.jsonl
- deepseek/math500 C/M 12/7: missing deepseek-math500-topk_moe_chunked_log.jsonl, deepseek-math500-laser-comm-only-12-7_moe_chunked_log.jsonl
- deepseek/math500 C/M 12/8: missing deepseek-math500-topk_moe_chunked_log.jsonl, deepseek-math500-laser-comm-only-12-8_moe_chunked_log.jsonl
- deepseek/math500 C/M 12/9: missing deepseek-math500-topk_moe_chunked_log.jsonl, deepseek-math500-laser-comm-only-12-9_moe_chunked_log.jsonl
- deepseek/sharegpt C/M 12/7: missing deepseek-sharegpt-topk_moe_chunked_log.jsonl, deepseek-sharegpt-laser-comm-only-12-7_moe_chunked_log.jsonl
- deepseek/sharegpt C/M 12/8: missing deepseek-sharegpt-topk_moe_chunked_log.jsonl, deepseek-sharegpt-laser-comm-only-12-8_moe_chunked_log.jsonl
- deepseek/sharegpt C/M 12/9: missing deepseek-sharegpt-topk_moe_chunked_log.jsonl, deepseek-sharegpt-laser-comm-only-12-9_moe_chunked_log.jsonl
- qwen/math500 C/M 16/9: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-9_moe_chunked_log.jsonl
- qwen/math500 C/M 16/10: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-10_moe_chunked_log.jsonl
- qwen/math500 C/M 16/11: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-11_moe_chunked_log.jsonl
- qwen/math500 C/M 16/12: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-12_moe_chunked_log.jsonl
- qwen/math500 C/M 16/13: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-13_moe_chunked_log.jsonl
- qwen/math500 C/M 16/14: missing qwen-math500-topk_moe_chunked_log.jsonl, qwen-math500-laser-comm-only-16-14_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/9: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-9_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/10: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-10_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/11: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-11_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/12: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-12_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/13: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-13_moe_chunked_log.jsonl
- qwen/sharegpt C/M 16/14: missing qwen-sharegpt-topk_moe_chunked_log.jsonl, qwen-sharegpt-laser-comm-only-16-14_moe_chunked_log.jsonl
- llama4/gsm8k C/M 8/2: missing llama4-gsm8k-topk_moe_chunked_log.jsonl, llama4-gsm8k-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/gsm8k C/M 8/3: missing llama4-gsm8k-topk_moe_chunked_log.jsonl, llama4-gsm8k-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/gsm8k C/M 8/4: missing llama4-gsm8k-topk_moe_chunked_log.jsonl, llama4-gsm8k-laser-comm-only-8-4_moe_chunked_log.jsonl
- llama4/arc_easy C/M 8/2: missing llama4-arc_easy-topk_moe_chunked_log.jsonl, llama4-arc_easy-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/arc_easy C/M 8/3: missing llama4-arc_easy-topk_moe_chunked_log.jsonl, llama4-arc_easy-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/arc_easy C/M 8/4: missing llama4-arc_easy-topk_moe_chunked_log.jsonl, llama4-arc_easy-laser-comm-only-8-4_moe_chunked_log.jsonl
- llama4/arc_challenge C/M 8/2: missing llama4-arc_challenge-topk_moe_chunked_log.jsonl, llama4-arc_challenge-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/arc_challenge C/M 8/3: missing llama4-arc_challenge-topk_moe_chunked_log.jsonl, llama4-arc_challenge-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/arc_challenge C/M 8/4: missing llama4-arc_challenge-topk_moe_chunked_log.jsonl, llama4-arc_challenge-laser-comm-only-8-4_moe_chunked_log.jsonl
- llama4/mmlu C/M 8/2: missing llama4-mmlu-topk_moe_chunked_log.jsonl, llama4-mmlu-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/mmlu C/M 8/3: missing llama4-mmlu-topk_moe_chunked_log.jsonl, llama4-mmlu-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/mmlu C/M 8/4: missing llama4-mmlu-topk_moe_chunked_log.jsonl, llama4-mmlu-laser-comm-only-8-4_moe_chunked_log.jsonl
- llama4/humaneval C/M 8/2: missing llama4-humaneval-topk_moe_chunked_log.jsonl, llama4-humaneval-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/humaneval C/M 8/3: missing llama4-humaneval-topk_moe_chunked_log.jsonl, llama4-humaneval-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/humaneval C/M 8/4: missing llama4-humaneval-topk_moe_chunked_log.jsonl, llama4-humaneval-laser-comm-only-8-4_moe_chunked_log.jsonl
- llama4/math500 C/M 8/2: missing llama4-math500-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/math500 C/M 8/3: missing llama4-math500-laser-comm-only-8-3_moe_chunked_log.jsonl
- llama4/sharegpt C/M 8/2: missing llama4-sharegpt-laser-comm-only-8-2_moe_chunked_log.jsonl
- llama4/sharegpt C/M 8/3: missing llama4-sharegpt-laser-comm-only-8-3_moe_chunked_log.jsonl
