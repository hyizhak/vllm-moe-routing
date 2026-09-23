# Ada-K lm-eval templates

Copies of the vanilla per-model lm-eval configs with the Ada-K baseline
enabled through `additional_config.ada_k`. Fill in `allocator_path` with a
checkpoint directory produced by `python -m baselines.ada_k.train` (paths are
resolved from the `lm-eval/` working directory, hence the `../` prefix)
(`.../ppo` for the paper recipe, `.../warm_start` for the P-Warm-only arm),
and set `max_k` from the `fraction_above_cap` table that
`python -m baselines.ada_k.evaluate` prints (the smallest cap that clips a
negligible share of tokens keeps the fused-MoE work buffers small).

Run exactly like the LASER configs:

```bash
cd lm-eval
python run_lm_eval.py configs/ada-k/qwen_ada_k_eval_config.yaml
```

`decision: fixed` with `fixed_k` equal to the model's default top-k is a
parity arm: it runs the Ada-K machinery but must reproduce the vanilla
scores, which isolates the cost of the allocator itself.
