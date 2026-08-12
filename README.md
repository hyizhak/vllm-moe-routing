<!-- markdownlint-disable MD001 MD041 -->

# LASER (Load- and Score-based Expert Routing)

<p align="center">
  <img src="assets/comparison_overview.png" width="80%">
  <br>
  <em>Comparison of Vanilla Top-k and LASER Routing</em>
</p>

This is the official repository for the **LASER** (Load- and Score-based Expert Routing).

We build on top of **vLLM** and extend its fused MoE stack with **LASER**, a plug-and-play, inference-time router that balances expert load while preserving accuracy. LASER adapts to the gate score distribution: when scores are sharp it behaves like standard Top‑K; when scores are flatter it broadens the candidate set and routes to the least‑loaded experts among them.

## Installation

Activate the uv virtual environment, compile and install the repo, then add plotting/eval dependencies:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install -e .
uv pip install matplotlib datasets lm-eval
```

## Quickstart: Mixtral + GSM8K

**1) lm-eval run (recommended for accuracy comparisons)**

```bash
cd lm-eval
python run_lm_eval.py configs/mixtral-gsm8k/mixtral_laser-6-3_eval_config.yaml
```

Results are written to `lm-eval/mixtral-laser-6-3-gsm8k-results/results_all_tasks.json`.

**2) Balance logging (routing behavior diagnostics)**

```bash
cd experiments
python log_laser.py --model mixtral --dataset gsm8k
python plot_balance_score.py --model mixtral --c 6 --dataset gsm8k 
```

Logs are written to `experiments/balancing_log/`, and plots to `experiments/plots/`.

**3) Candidate-pool diagnostics**

When `enable_laser_logging` is on and the Python router runs, logs include
per‑expert candidate inclusion counts and pair co‑occurrence counts. Plot them with:

```bash
cd experiments
python plot_candidate_pool.py --model mixtral --dataset gsm8k --mode laser --c 6 --m 3
python plot_candidate_pool.py --model mixtral --dataset gsm8k --mode topk
```

This writes inclusion histograms + pair co‑occurrence histograms under `experiments/plots/`
and prints relevant statistics.

## Server Usage (vLLM OpenAI-Compatible API)

Start a vLLM server with LASER enabled by passing `--additional-config` as JSON. Example (Mixtral + LASER):

```bash
vllm serve neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8 \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --additional-config '{
    "laser_configs": {
      "early": {"epsilon_high": 0.6, "t_fix": 0.1},
      "middle": {"epsilon_high": 0.55, "t_fix": 0.05},
      "final": {"epsilon_high": 0.55, "t_fix": 0.2},
      "max_candidates": 6,
      "m_choices": 3
    }
  }'
```

The server listens on `http://localhost:8000` by default.

## Benchmarking Scripts

The benchmarking workflow lives in `experiments/` and assumes a running vLLM server.

**1) Configure workloads**

Edit `experiments/combos.yaml`:
- `model`: served model name (must match your server)
- `base_url`: server URL (default `http://localhost:8000`)
- `tokenizer`: tokenizer path or HF id
- `datasets`, `input_output`, `concurrency_prompts`, `arrival_rate`
- `warmup_prompts`: warmup requests to exclude from stats
- `request_duration`: seconds to send requests for each finite fixed-QPS run

**2) Run the sweep**

```bash
cd experiments
python run_sweep.py --result-dir results/mixtral-ep-results
```

This calls `experiments/utils/benchmark_serving.py` for each combo and saves JSON outputs under the result directory.

**3) Aggregate + plot**

```bash
python analyze_raw_result.py --model mixtral --p ep --results-root results
```

This generates `all_results_combined.csv` plus subplot figures in `results/mixtral-ep-analysis/`.

**4) Throughput plots (optional)**

If you ran both baseline and LASER variants using consistent folder naming (see `experiments/analyze_raw_result.py`), you can plot throughput curves:

```bash
python plot_throughput.py --model mixtral --p ep --dataset gsm8k --results-root results --outdir plots
```

## LASER Configuration

LASER is enabled via `additional_config.laser_configs`. You can set stage-specific values for `early`, `middle`, `final` layers, and shared values at the top level.

| Parameter | Meaning |
| --- | --- |
| `epsilon_high` | If the Top‑K probability mass is **>= this value**, routing falls back to standard Top‑K (distribution is considered sharp). |
| `t_fix` | Candidate threshold factor. Experts with score `>= t_fix * max_score` are eligible candidates. |
| `max_candidates` (`c`) | Max number of candidates per token. |
| `m_choices` (`d`) | Number of candidates subsampled before selecting final Top‑K by load. |
| `chunk_size` | Tokens per routing chunk (affects how quickly load is updated within a batch). |
| `mode` | `top` (default) or `random` for candidate selection. |
| `load_granularity` | `ep_rank` (default) charges each expert its owner EP rank's total load (the step-time straggler is the slowest rank); `expert` is the legacy per-expert count. Behaves as `expert` when EP is off. |
| `comm_cost_only` | Drop the dynamic within-batch load term and route each batch in a single kernel launch — no chunking, CUDA-graph-friendly. This is the switch for all batch-preserving-only routing (comm and/or EMA terms). |
| `load_ema_only` | **Pure EMA load balancing in one flag**: no comm term, no chunking, load balanced only via the cross-step EMA. Implies `comm_cost_only` + continuous mode; `load_ema_weight` defaults to 1.0. Rejects `enable_locality: true` and comm tiers/profile. |
| `enable_locality` | Comm-locality penalty for DP+EP all-to-all kernels. Unset = auto (on when `comm_cost_only` is set); an explicit `false` always wins, which combined with `comm_cost_only` + `load_ema_weight` gives pure EMA load balancing with no comm term. |
| `locality_bias` | Remote-expert penalty scale when locality is enabled. `1.0` treats a remote expert as roughly one routed token of load pressure. |
| `comm_cost_continuous` | Rank candidates by an integrated system cost built from batch-preserving metrics (`comm + load_ema_weight × load-EMA`), quantized to `cost_quantum` buckets that dominate the sort key lexicographically. The gating score never trades against system cost — it only breaks ties within a bucket. Profile-derived comm costs use the measured pairwise p2p matrix (this rank's row of the normalized round-trip costs), falling back to measured tier magnitudes. |
| `comm_cost_profile` | Path to a comm-cost profile JSON produced by the **manual** profiling step below. Not required: without it, costs come from `comm_cost_tiers` or the binary local/remote default. |
| `comm_cost_tiers` | Inline cost tiers, e.g. `{"local": 0, "intra_node": 1, "inter_node": 2}`. Takes precedence over `comm_cost_profile`. |
| `load_ema_weight` | Weight of the cross-step load-EMA congestion term inside the integrated cost, in units of the normalized comm cost (0 disables it). The EMA decays with `load_decay`, is updated once per routing call from finalized assignments, and stays frozen while a batch routes. |
| `cost_quantum` | Bucket width for quantizing the integrated cost (default 1/16). Cost differences below it are resolved by score; above it, cost always wins. |

### Comm-cost profiling (manual step — NOT automatic)

**The server never profiles the hardware itself.** Communication costs are measured by a
standalone script that you run **once per hardware topology, before serving**; the server only
reads the resulting JSON at startup when `comm_cost_profile` is set:

```bash
# 1) Profile (run once per cluster/GPU layout; same layout you will serve on)
torchrun --standalone --nproc-per-node=<EP_SIZE> \
    experiments/kernel_optimization/profile_comm_cost.py --output comm_cost_profile.json

# 2) Serve, pointing LASER at the profile
vllm serve <model> ... --additional-config '{
  "laser_configs": {
    "comm_cost_continuous": true,
    "comm_cost_profile": "/abs/path/comm_cost_profile.json",
    ...
  }
}'
```

If `comm_cost_profile` is not set (or the profile is unusable), the server still starts normally:
continuous mode falls back to inline `comm_cost_tiers`, then to automatically detected node
topology. Node *membership* (which EP ranks share a physical node) is always detected at startup
without configuration — only the cost *magnitudes* require profiling. So the no-profile,
no-tiers continuous default is: `local 0 / intra_node 0.5 / inter_node 1.0` when EP spans
multiple nodes, and binary `local 0 / remote 1` on a single node (where binary is exact). No
profiling happens implicitly at any point.

Caveats when using a profile:

- **Rank correspondence.** The pairwise matrix is indexed by the *profiling run's* ranks. It is
  only valid if the serving EP ranks map to the same GPUs in the same order (same hosts, same
  `CUDA_VISIBLE_DEVICES` ordering, same world size). A world-size mismatch is detected and falls
  back to tier magnitudes with a warning; a same-size run with a *different GPU ordering* cannot
  be detected — re-profile after any topology change.
- **Shared filesystem.** The profile path must be readable on **every** EP rank; a rank that
  fails to read it can hang the others during startup collectives.
- **Reproducibility.** Pin one profile per experiment series — re-profiling yields slightly
  different measurements run to run.

**Example (Mixtral + GSM8K)**  
This is the exact structure used in `lm-eval/configs/mixtral-gsm8k/mixtral_laser-6-3_eval_config.yaml`:

```yaml
additional_config:
  laser_configs:
    early:
      epsilon_high: 0.6
      t_fix: 0.1
    middle:
      epsilon_high: 0.55
      t_fix: 0.05
    final:
      epsilon_high: 0.55
      t_fix: 0.2
    max_candidates: 6
    m_choices: 3
```

### Online tuner (experimental)

An optional bandit tuner adjusts `load_ema_weight` **between engine steps, under CUDA graph
mode**: the lambda lives in a device-side buffer that captured graphs read at replay, so arm
switches take effect on the next step with no re-capture. Enable it by adding a `laser_tuner`
block next to `laser_configs` inside `additional_config`:

```json
{
  "laser_configs": { "comm_cost_continuous": true, "...": "..." },
  "laser_tuner": {
    "arms": [0.0, 0.5, 1.0, 2.0, 4.0],
    "interval_steps": 64,
    "warmup_steps": 128,
    "log_file": "experiments/balancing_log/laser_tuner.jsonl"
  }
}
```

How it works: every engine step, the model runner hook times the step (host clock) and records
the negated per-token time as reward — normalized by a running median for the same (context,
batch-size-bucket) regime, so samples are load-independent relative slowdowns (-1.0 = par)
rather than raw latencies that confound arm quality with concurrency drift. Rewards are
bucketed into decode/prefill contexts (`decode_query_len_threshold` per request,
`decode_token_threshold` as fallback) with idle-gap outliers dropped (`outlier_factor`). Each
`interval_steps` epoch, the tuner picks the next arm — round-robin over all arms first
(`round_robin_rounds`, default 2 passes), then discounted Gaussian Thompson sampling
(`discount`, default 0.98) — and writes it into every LASER layer's lambda buffer.

Scope and safety:

- Requires `comm_cost_continuous`; the arms only reorder candidates **within** the stage-1
  accuracy-preserving pool (score is never traded), so no online accuracy signal is needed.
- Under **TP > 1**, epoch decisions are broadcast from the first TP rank (`sync_tp`, default
  true) so replicated routing stays rank-consistent. Setting `sync_tp: false` at TP > 1
  deactivates the tuner instead of silently diverging top-k across ranks.
- Under **allgather_reducescatter DP+EP** the tuner deactivates itself: those ranks must route
  the union batch identically and DP ranks cannot be kept in lockstep. DeepEP-style paths route
  rank-locally pre-dispatch, where per-rank lambda is safe for correctness — though rewards
  remain coupled through the MoE all-to-all, so ranks converge to a joint compromise rather
  than per-rank optima.
- If the tuner deactivates at runtime (e.g. a failed TP broadcast), registered layers are
  restored to the config baseline (config `load_ema_weight`; post-balance capacity +inf where
  the tuner was driving it) — no arm stays frozen in the device buffers.
- During `warmup_steps` the config's own `load_ema_weight` runs untouched; baseline windows
  build but no rewards are recorded.

**Example (continuous integrated system cost, DP+EP with DeepEP)**  
All routing knobs added for the batch-preserving integrated cost, with their defaults spelled
out. Requires the manual profiling step above for `comm_cost_profile`; drop that key to use
`comm_cost_tiers` or the binary local/remote fallback instead.

```yaml
additional_config:
  laser_configs:
    epsilon_high: 0.6
    t_fix: 0.1
    max_candidates: 6
    m_choices: 3
    # System-aware stage
    comm_cost_only: true                # skip the dynamic within-batch load term
    enable_locality: true
    comm_cost_continuous: true          # integrated cost: comm + load_ema_weight x load-EMA,
                                        # quantized buckets dominate; score only breaks ties
    comm_cost_profile: /abs/path/comm_cost_profile.json  # pairwise p2p matrix (manual step)
    load_ema_weight: 1.0                # cross-step load-EMA term; 0.0 disables (default 0.0)
    load_decay: 0.9                     # EMA decay (default)
    cost_quantum: 0.0625                # bucket width for cost quantization (default 1/16)
    load_granularity: ep_rank           # load measured per EP rank (default; "expert" = legacy)
```

**Example (pure EMA load balancing — one flag, no comm term, no chunking)**

```yaml
additional_config:
  laser_configs:
    epsilon_high: 0.6
    t_fix: 0.1
    max_candidates: 6
    m_choices: 3
    load_ema_only: true   # balances load purely via the cross-step EMA in a
                          # single launch per batch; load_ema_weight defaults
                          # to 1.0, tune load_decay (default 0.9) for memory
```

**Python API example**

```python
from vllm import LLM

llm = LLM(
    model="neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
    additional_config={
        "laser_configs": {
            "early": {"epsilon_high": 0.6, "t_fix": 0.1},
            "middle": {"epsilon_high": 0.55, "t_fix": 0.05},
            "final": {"epsilon_high": 0.55, "t_fix": 0.2},
            "max_candidates": 6,
            "m_choices": 3,
        }
    },
)
```

**Optional logging**

Add these keys alongside `laser_configs` inside `additional_config`.

```json
{
  "enable_laser_logging": true,
  "laser_log_file": "experiments/balancing_log/mixtral-gsm8k-laser-6-3_moe_chunked_log.jsonl"
}
```

### Monitored tuner runs (timestamped routing stats + timeline figure)

`experiments/run_tuner_monitored.py` launches a tuner-mode server and captures the whole
run as time-aligned JSONL streams, then renders a stacked timeline figure
(`experiments/plot_tuner_timeline.py`): applied arm per DP rank, throughput, TTFT /
inter-token latency, queue depth, EP-rank load imbalance, remote-assignment fraction,
and mean token fan-out, with arm switches shaded behind every panel.

```bash
python experiments/run_tuner_monitored.py --model deepseek \
    --data-parallel-size 8 --arrival-rates 40 80 40 --request-duration 120
# -> experiments/tuner_monitor_runs/<stamp>-deepseek/tuner_timeline.png
```

The routing stats come from `laser_configs.log_routing_stats` +
`additional_config.laser_stats_log` — cumulative float64 device counters derived from
the FINAL routed `topk_ids` (graph-safe tensor ops), sampled between engine steps with
wall-clock timestamps. Unlike `log_metrics`, this does **not** disable the comm-only
single-launch fast path (which post-balancing and the tuner's arms require), so the
monitored run exercises exactly the production routing path. Load phases run
back-to-back against one server, so tuner posteriors persist across load shifts.

## Notes

- This repository is based on vLLM; LASER integrates directly into the fused MoE execution path (CUDA/Triton with Python fallback).
- Mixtral, DeepSeek‑V2, and Qwen3 MoE implementations in this repo are wired to consume LASER configs via `additional_config`.

## Citation

If you use this codebase in your research, please cite the paper:

<!-- ```bibtex
@article{laser2026,
  title={From Score Distributions to Balance: Plug-and-Play Mixture-of-Experts Routing},
  author={...},
  journal={...},
  year={2026}
}
``` -->
