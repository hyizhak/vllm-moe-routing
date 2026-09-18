# Captured router score traces

Per-layer router scores recorded by `capture_router_scores.py` from vanilla
eager inference (model-native routing, no LASER). These are the ground-truth
inputs for the `simulate_*_from_scores.py` family and the applicability /
comm-tail sweeps.

**The capture directories are local-only** — the float32 payload is GBs, so
nothing under them is tracked. What is tracked here: this README and
`ep8sim_prompts.json`, the sha256-verified prompt shards that make the
serving-matched capture exactly reproducible (both DP ranks' prompt lists of
the profiling-ll-pb-ep8sim runs, rebuilt from the deterministic builder in
run_controlled_ab.py and verified against the hashes recorded in their
`worker_meta.rank*.json`).

**`humaneval-bs256` is the simulator default** (`simulate_from_scores.DEFAULT_TRACES`,
which every sweep's `--trace-dir` now defaults to). It is the serving-matched
population: routing statistics are properties of the row population, and this is
the population the serving-side figures are measured against. `humaneval` is
still available as `PREFILL_TRACES` and via `--trace-dir` — reports whose numbers
were published on it say so. The `kernel_optimization/` benchmarks are
deliberately *not* repointed: their microsecond figures are only comparable
against the capture they were measured on.

Each capture directory holds:

- `manifest.json` — model, dataset, prompt count, seed, capture scope.
- `outputs.json` — the generated completions (sanity check for the replay).
- `rank0-pid*.jsonl` — index: one record per MoE layer chunk with
  `byte_offset`/`byte_length` into the score binary, `rows x experts` shape,
  and the routing config (`top_k`, `scoring_func`, `renormalize`, ...).
- `rank0-pid*.f32` — the raw float32 score matrix the index addresses.

Regenerate a capture on a CUDA box with the models cached (one command per
model, `--model qwen` / `--model deepseek`):

```
# humaneval/ — 164 prompts, 64 max tokens, seed 20260710
capture_router_scores.py --model qwen --num-prompts 164

# humaneval-32prompt/ — 32-prompt smoke variant (all defaults)
capture_router_scores.py --model qwen --output-dir score_traces/humaneval-32prompt

# humaneval-bs256/ — the profiling-ll-pb-ep8sim serving workload, exactly:
# 512 prompts (both DP ranks' shards), greedy, ignore_eos, 256 new tokens,
# prefix caching off; ~251 synchronized 512-row decode launches per layer.
# Input for the serving-matched Iagg sweep
# (sweep_applicability.py --launch-set decode-steps --physical-sources 2).
capture_router_scores.py --model qwen \
    --output-dir score_traces/humaneval-bs256 \
    --prompts-json score_traces/ep8sim_prompts.json \
    --max-tokens 256 --ignore-eos --max-num-seqs 512 \
    --max-model-len 2048 --seed 0
```

Generation is greedy with a fixed seed, so a recapture reproduces the same
token stream up to kernel numerics; the simulator results derived from a
recapture match at the population level (the committed samples.csv record
the runs' exact numbers).
