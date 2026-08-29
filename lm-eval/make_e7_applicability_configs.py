#!/usr/bin/env python3
"""Generate E7 applicability-campaign lm-eval configs (experiment_plan.md E7).

Two corrections over the historical 5task pb configs:

1. pb arms run in SERVER mode with VLLM_ALL2ALL_BACKEND=deepep_high_throughput.
   The default allgather_reducescatter path is a union-batch backend on which
   post-balancing self-disables (layer.py union_batch guard, 2026-07-09), so
   the historical *-pb-only-* accuracy results measured plain top-k. Each pb
   arm here gets a matched vanilla-HT control on the same backend.
2. mixtral comm-tail accuracy cells (frz auto -> 1 of top_k=2, t_fix
   0.02/0.05) run on the DEFAULT backend, matching how the deepseek/qwen frz*
   results were produced, and reuse the existing mixtral-vanilla control.

3-task suite (gsm8k, arc_challenge, humaneval_instruct): the 0.03 worst-task
acceptance rule's minimum. Prompts/settings inherited verbatim from the
laser-5task templates so deltas against existing results stay valid.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

LM_EVAL_DIR = Path(__file__).resolve().parent
OUT_CONFIG_DIR = LM_EVAL_DIR / "configs" / "generated" / "e7-applicability"
RESULTS_ROOT = LM_EVAL_DIR / "full-results"

TASKS = ["gsm8k", "arc_challenge", "humaneval_instruct"]
PORT = 8377

TEMPLATES = {
    "deepseek": "configs/laser-5task/deepseek_laser-pb-only-ep2-cf1p0-32-22_5task.yaml",
    "qwen": "configs/laser-5task/qwen_laser-pb-only-ep2-cf1p0-32-22_5task.yaml",
    "mixtral": "configs/laser-5task/mixtral_laser-pb-only-ep2-cf1p0-6-5_5task.yaml",
}

HT_ENV = {"VLLM_ALL2ALL_BACKEND": "deepep_high_throughput"}
LASER_GUARD_ENV = {"VLLM_LASER_DISABLE_FALLBACK": "1"}


def _base(model: str) -> dict:
    cfg = yaml.safe_load((LM_EVAL_DIR / TEMPLATES[model]).read_text())
    cfg["evaluation"]["tasks"] = list(TASKS)
    keep = {t: p for t, p in cfg["evaluation"].get("task_system_prompts", {}).items()}
    cfg["evaluation"]["task_system_prompts"] = keep
    return cfg


def _finalize(cfg: dict, name: str, env: dict) -> tuple[str, dict]:
    out_dir = RESULTS_ROOT / name
    cfg["evaluation"]["output_path"] = str(out_dir)
    cfg["vllm_server"] = {
        "enabled": True,
        "port": PORT,
        "log_file": str(out_dir / "vllm_serve.log"),
        "env": {k: str(v) for k, v in env.items()},
    }
    return name, cfg


def build_all() -> dict[str, dict]:
    configs: dict[str, dict] = {}

    for model in ("deepseek", "mixtral", "qwen"):
        # 1. vanilla control on the HT backend (matched numerics for pb arms).
        cfg = _base(model)
        cfg["vllm_args"].pop("additional_config", None)
        name, cfg = _finalize(cfg, f"e7-{model}-vanilla-ht", HT_ENV)
        configs[name] = cfg

        # 2. pb-only cf 1.0, real EP2, HT backend (pb genuinely active).
        cfg = _base(model)
        name, cfg = _finalize(
            cfg, f"e7-{model}-pb-cf1p0-ht", {**HT_ENV, **LASER_GUARD_ENV}
        )
        configs[name] = cfg

        # 3. pb-only cf 1.0 under 8 virtual ranks (the EP>=8 stress arm).
        cfg = _base(model)
        name, cfg = _finalize(
            cfg,
            f"e7-{model}-pb-cf1p0-ep8sim-ht",
            {**HT_ENV, **LASER_GUARD_ENV, "VLLM_LASER_PB_VIRTUAL_RANKS": "8"},
        )
        configs[name] = cfg

    # 4. mixtral comm-tail cells on the default backend (comparable with the
    # existing deepseek/qwen frz* results and the mixtral-vanilla control).
    for t_fix, tag in ((0.02, "t0p02"), (0.05, "t0p05")):
        cfg = _base("mixtral")
        laser = cfg["vllm_args"]["additional_config"]["laser_configs"]
        for stage in ("early", "middle", "final"):
            laser[stage] = {"epsilon_high": 1, "t_fix": t_fix}
        for key in (
            "post_balance_only",
            "post_balance_capacity_factor",
        ):
            laser.pop(key, None)
        laser["comm_tail_only"] = True
        name, cfg = _finalize(
            cfg, f"e7-mixtral-commtail-frz1-{tag}", LASER_GUARD_ENV
        )
        configs[name] = cfg

    return configs


def main() -> None:
    OUT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in build_all().items():
        path = OUT_CONFIG_DIR / f"{name}.yaml"
        path.write_text(yaml.dump(cfg, sort_keys=False, width=100))
        print(path)


if __name__ == "__main__":
    main()
