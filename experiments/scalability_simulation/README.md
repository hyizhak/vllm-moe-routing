# Routing scalability studies

This directory contains router-score capture, deterministic LASER replay, the
older trace-calibrated aggregate simulator, a multi-model/multi-dataset
scenario matrix, and a CUDA microbenchmark for routing scalability studies.

## Multi-model, multi-dataset topology matrix

The expanded matrix combines the existing Mixtral, DeepSeek, and Qwen traces
on GSM8K, ARC-Easy, ARC-Challenge, MMLU, and HumanEval with new Llama-4 traces
on MATH-500 and ShareGPT. The deployment points are topology-specific:

- 2, 4, and 8 GPUs are one-node deployments.
- 16 GPUs means 8 GPUs per node across 2 nodes.
- 32 GPUs means 8 GPUs per node across 4 nodes.

The 2-GPU communication calibration is measured from inference traces. Other
topologies and all post-balance values are deterministic offline projections.
Multi-node rows separately retain accelerator-remote and node-crossing traffic.
Replicated experts are spread across nodes, with a node-local replica preferred
when available.

The additional bounded Llama-4 traces were captured with:

```bash
.venv/bin/python experiments/log_laser.py \
  --model llama4 --dataset math500 --comm-cost-only --m-values 4 \
  --max-num-prompts 32 --max-tokens 64 --no-moe-timing \
  --log-dir experiments/scalability_simulation/expanded_traces
.venv/bin/python experiments/log_laser.py \
  --model llama4 --dataset sharegpt --comm-cost-only --m-values 4 \
  --max-num-prompts 32 --max-tokens 64 --no-moe-timing \
  --log-dir experiments/scalability_simulation/expanded_traces
```

Regenerate and validate the full matrix with:

```bash
.venv/bin/python \
  experiments/scalability_simulation/simulate_scenario_matrix.py
.venv/bin/python \
  experiments/scalability_simulation/validate_scenario_matrix.py
```

The generated artifacts are:

- [`results/scenario_matrix/REPORT.md`](results/scenario_matrix/REPORT.md):
  the readable scenario/post-balance/communication table and strongest cases.
- [`scenario_gains.csv`](results/scenario_matrix/scenario_gains.csv): every
  model/dataset/C/M/topology gain row, including cross-node deltas.
- [`method_summary.csv`](results/scenario_matrix/method_summary.csv): p05/p50/p95
  summaries for Top-k, communication-only, and communication + post-balance.
- [`trace_inventory.csv`](results/scenario_matrix/trace_inventory.csv): exact
  source paths, sizes, clean record counts, and SHA-256 hashes.
- [`metadata.json`](results/scenario_matrix/metadata.json) and
  [`calibration.json`](results/scenario_matrix/calibration.json): the topology,
  reconstruction assumptions, skipped trace pairs, and per-scenario fits.
- [`expanded_traces/`](expanded_traces/): the matched Llama-4 Top-k and
  communication-aware MATH-500/ShareGPT routing traces.

`PB gain` is the fraction of the communication stage's excess rank imbalance
removed by post-balancing. `Comm gain` is the Top-k-to-communication-only
reduction in accelerator-remote assignments. For multi-node rows, `Inter-node
gain` applies the same comparison only to node-crossing assignments, while `PB
cross-node Δ` reports traffic added or removed by the post-balance stage.

## Llama-4 t_fix sweep

The focused Llama-4 sweep holds C/M at 8/4 and `epsilon_high` at 1.0 while
varying `t_fix` over `0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55,
0.6, 0.7`. It uses the same bounded MATH-500 and ShareGPT capture setup as the
topology matrix. Capture the threshold-tagged communication traces with:

```bash
.venv/bin/python experiments/log_laser.py \
  --model llama4 --dataset math500 --comm-cost-only --m-values 4 \
  --t-fix-values 0,0.1,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7 \
  --max-num-prompts 32 --max-tokens 64 --no-moe-timing --skip-topk \
  --log-dir experiments/scalability_simulation/tfix_traces
.venv/bin/python experiments/log_laser.py \
  --model llama4 --dataset sharegpt --comm-cost-only --m-values 4 \
  --t-fix-values 0,0.1,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7 \
  --max-num-prompts 32 --max-tokens 64 --no-moe-timing --skip-topk \
  --log-dir experiments/scalability_simulation/tfix_traces
```

The matched Top-k traces are reused from `expanded_traces/`. Regenerate and
validate the sweep report with:

```bash
.venv/bin/python \
  experiments/scalability_simulation/simulate_llama4_tfix_sweep.py
.venv/bin/python \
  experiments/scalability_simulation/validate_llama4_tfix_sweep.py
```

The generated artifacts are:

- [`results/llama4_tfix_sweep/REPORT.md`](results/llama4_tfix_sweep/REPORT.md):
  measured 2-GPU calibration, a direct 0.3-versus-0.4 comparison, the full
  topology projection, and routing-only optima.
- [`tfix_gains.csv`](results/llama4_tfix_sweep/tfix_gains.csv): post-balance,
  communication, and cross-node gains for every dataset/threshold/topology.
- [`tfix_method_summary.csv`](results/llama4_tfix_sweep/tfix_method_summary.csv):
  p05/p50/p95 metrics for Top-k, communication-only, and communication plus
  post-balancing.
- [`trace_inventory.csv`](results/llama4_tfix_sweep/trace_inventory.csv): exact
  trace paths, sizes, record counts, and SHA-256 hashes.
- [`tfix_traces/`](tfix_traces/): the threshold-tagged Llama-4 routing traces.

This is a routing study: the capture does not retain or score generated
answers. In addition, the aggregate trace format does not retain the number of
candidates surviving each threshold, so the projected post-balancer uses the
configured M=4 and cannot separately model high-threshold candidate starvation.

## Router-score replay (primary routing study)

The primary study uses router logits captured from actual vanilla HumanEval
inference for Mixtral, DeepSeek, and Qwen. It deterministically reconstructs
native Top-k, the seeded C-to-M candidate choice, communication-aware LASER,
and post-balance routing at each GPU count. Every expert has one linear owner;
Mixtral therefore has empty ranks at 16 and 32 GPUs instead of fabricated
expert replicas.

The replay reads the live serving defaults from
`experiments/utils/laser_common.py` and sweeps every configured M. The current
DeepSeek and Qwen points are C=32 with M=22, 26, and 30; Mixtral remains C=6
with M=3, 4, and 5. Generated C-to-M selection uses the production kernel's
row/candidate diffusion and SplitMix64 finalizer, with separate deterministic
routing and post-balance counter ranges. The plots select the widest M for
each model by default; the CSVs retain every setting.

Capture a checkpoint on an idle GPU with, for example:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  experiments/scalability_simulation/capture_router_scores.py \
  --model mixtral --overwrite
```

Use `--model deepseek` and `--model qwen` for the other checkpoints. Then run,
validate, and plot the full deterministic replay:

```bash
.venv/bin/python \
  experiments/scalability_simulation/simulate_from_scores.py
.venv/bin/python \
  experiments/scalability_simulation/validate_score_replay.py
.venv/bin/python \
  experiments/scalability_simulation/plot_score_replay.py
.venv/bin/python \
  experiments/scalability_simulation/plot_score_replay_overhead.py
```

The score-replay artifacts are:

- [Score-replay report](results/humaneval_score_replay/REPORT.md):
  token-weighted results and the exact replay contract.
- Per-model `*_score_replay_{max_violation,remote_fraction,token_fanout}`
  PDFs under `results/humaneval_score_replay/figures/`: one metric per
  figure, showing Top-k, LASER-Comm, LASER-Load (PB only), and LASER-Combined
  (comm + PB).
- Matching `*_delta` PDFs in the same directory: one signed
  `Top-k - method` comparison per metric. Negative values mean the method made
  that metric higher; the underlying quantities remain non-negative. Mixtral
  figures stop at 8 GPUs because it has eight experts.
- A per-model `*_score_replay_overview.pdf` retains a compact two-panel view of
  max violation and remote fraction. Max violation is `(max - mean) / mean`,
  equivalently the previous global-imbalance value minus one. Fan-out remains
  standalone only.
- A matching `*_score_replay_delta_overview.pdf` contains only signed changes
  in max violation (`Δ MV`) and remote fraction (`Δ Remote fraction`).
- `score_replay_legend.pdf` is the shared standalone legend. Scalability plots
  contain no embedded title, legend, or explanatory footer.
- `{mixtral,deepseek,qwen}_routing_overhead.pdf` and
  `routing_overhead_overview.pdf` show measured, Top-k-relative latency for
  LASER-Comm, LASER-Load, and LASER-Combined. These are PDF-only CUDA-event
  median figures derived from the retained overhead matrix.
- `routing_overhead_legend.pdf` is the separate overhead legend; the overhead
  plots likewise contain no embedded titles, legends, or footers.
- `results/humaneval_score_replay/{launch_samples,summary,comparisons}.csv`:
  per-launch data, distribution summaries, and signed comparisons.
- `score_traces/humaneval/`: float32 router-score streams, JSONL indexes,
  manifests, and generated model outputs.

The replay uses real model scores but remains counterfactual and offline:
LASER-selected expert outputs are not fed back into later hidden states, and
virtual source ranks replace an unavailable multi-rank request schedule. It is
a routing study, not a multi-GPU latency measurement. The score traces contain
the full router logits, so changing C/M or the generated-noise replay does not
require recapturing them.

## Aggregate projection and overhead study

The simulator is calibrated from the committed 2-GPU HumanEval routing logs for
Mixtral, DeepSeek, and Qwen. It projects top-k, comm-cost alone, and comm-cost +
post-balance while preserving the observed launch-size and skew distribution.
The report labels 4–32 GPUs as projections and treats Mixtral 16/32 GPU points
as replicated-expert configurations because Mixtral has only eight experts.

Run the simulation and regenerate its tables/figures with:

```bash
.venv/bin/python \
  experiments/scalability_simulation/simulate_scalability.py
```

On an idle CUDA host, regenerate the matched overhead matrix with:

```bash
.venv/bin/python \
  experiments/scalability_simulation/benchmark_overhead_matrix.py --device 0
```

Use `--summarize-only` to rebuild the overhead CSV/Markdown from existing raw
JSON without touching a GPU.

The overhead benchmark uses the widest live M as its representative serving
point (currently C=32/M=30 for DeepSeek and Qwen). Existing raw overhead JSON
keeps the C/M with which it was measured and must be rebenchmarked, not edited,
before publishing numbers for a new default.

Render the publication-ready combined figures from the generated CSVs with:

```bash
.venv/bin/python \
  experiments/scalability_simulation/plot_results.py
```

The aggregate-projection and overhead artifacts are:

- [`results/humaneval/REPORT.md`](results/humaneval/REPORT.md): central
  scalability projection, calibration evidence, and interpretation limits.
- `results/humaneval/{mixtral,deepseek,qwen}_scalability.{png,pdf}`: p50 curves
  with p05–p95 HumanEval launch variability.
- `results/humaneval/figures/scalability_overview.{png,pdf}`: combined
  scalability panel for imbalance, remote traffic, and token fan-out.
- `results/humaneval/figures/mitigation_tradeoffs.{png,pdf}`: mitigation and
  trade-off summary relative to top-k routing.
- `results/humaneval/figures/routing_overhead.{png,pdf}`: measured component
  overhead, full-forward critical path, and launch-scale cluster cost.
- [`Scalability summary`](results/humaneval/scalability_summary.csv):
  all three methods and metrics at every GPU count.
- [`Mitigation summary`](results/humaneval/mitigation_summary.csv):
  paired mitigation percentages.
- [`results/humaneval/overhead/OVERHEAD.md`](results/humaneval/overhead/OVERHEAD.md):
  measured 64/128/256/512-token overhead and launch-scale accounting.
- `results/humaneval/overhead/raw/`: all 24 raw measurement JSON files,
  including sample distributions and correctness results.
- `results/humaneval/overhead/e2e_correctness.json`: passing production-op
  conservation, load-reduction, ID-range, uniqueness, and finite-weight checks.

The simulation outputs record SHA-256 hashes of every source trace in
`metadata.json`. The overhead report uses medians and retains all raw samples;
its post-balance measurements force the active/skewed path, making the reported
component sum a conservative upper bound for already-balanced launches.

The older aggregate and scenario simulators are intentionally pinned to the
C/M encoded in their recorded LASER trace filenames. Their Top-k traces remain
reusable, but changing those projected LASER settings requires collecting new
aggregate LASER traces; renaming an old trace would invalidate calibration.

Mitigation values are signed improvements relative to top-k. Positive values
mean LASER reduced the metric; negative values mean it increased the metric.
For excess imbalance the denominator is `I_topk - 1`, so percentages become
very sensitive when the top-k launch is already close to the ideal `I = 1`.
