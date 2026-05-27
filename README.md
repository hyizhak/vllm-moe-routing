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
| `enable_locality` | Opt-in locality-aware LASER scoring. Only active for DP+EP all-to-all MoE kernels; TP-only EP keeps standard rank-consistent routing. |
| `locality_bias` | Remote-expert penalty scale when locality is enabled. `1.0` treats a remote expert as roughly one routed token of load pressure. |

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
