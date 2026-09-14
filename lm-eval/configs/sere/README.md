# SERE lm-eval configs

`mixtral_sere_top1_rho*_5task_seed1.yaml` are the vanilla seed-1 repeat with
`additional_config.sere` added (paper Table 1 settings: top-1 primary experts,
`threshold` 0.0 or 0.3), so they compare directly against the vanilla noise
floor. The `*_sere_eval_config.yaml` files are templates for the other wired
models with the paper's closest settings (Qwen3: top-2, rho 0.5; DeepSeek:
top-2, rho 0.3). Calibrate similarity matrices first:

```bash
python -m baselines.sere.calibrate --config baselines/ada_k/configs/<model>.yaml \
    --out baselines/sere/runs/<model>/fineweb_frobenius
cd lm-eval && python run_lm_eval.py configs/sere/mixtral_sere_top1_rho0p3_5task_seed1.yaml
```

`select_top_k` equal to the model's top-k is a parity arm (bit-identical to
vanilla). Compare results with
`python -m baselines.ada_k.compare_lm_eval <results dir>` (the metric
convention is shared).
