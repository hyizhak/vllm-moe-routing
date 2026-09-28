from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

LASER_STAGE_KEYS = ("early", "middle", "final")

DATASET_CHOICES = ["gsm8k", "arc_easy", "arc_challenge", "mmlu", "humaneval"]

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "name": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "kind": "gsm8k",
    },
    "arc_easy": {
        "name": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "split": "test",
        "kind": "mcq",
    },
    "arc_challenge": {
        "name": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
        "kind": "mcq",
    },
    "mmlu": {
        "name": "cais/mmlu",
        "config": "all",
        "split": "test",
        "kind": "mcq",
    },
    "humaneval": {
        "name": "openai/openai_humaneval",
        "config": None,
        "split": "test",
        "kind": "code",
    },
}

BENCHMARK_DATASET_ALIASES = {
    "gsm8k": ["hf", "openai/gsm8k"],
    "gsm8k-4shot": ["hf", "openai/gsm8k"],
    "gsm8k-8shot": ["hf", "openai/gsm8k"],
    "humaneval": ["hf", "openai/openai_humaneval"],
    "random": ["random", ""],
}

# Aliases that are the same HF dataset as their base, differing only in how
# many solved CoT exemplars get prepended to each prompt. The point is a
# PREFILL-HEAVY workload on REAL text: every prefill-heavy cell in the campaign
# so far used --dataset random, so dataset content and input length are
# confounded there, and these aliases are the arm that separates them.
#
# Measured prompt lengths, Mixtral tokenizer over 200 gsm8k test questions:
#   0-shot  mean 115 tokens  (what every io0x256 cell in the corpus runs)
#   4-shot  mean 431 tokens  (length-matched to the random io512x128 cell)
#   8-shot  mean 807 tokens  (p5-p95 774-864; 2 chunked-prefill steps at
#                             trio 512, so >=1 full 512-token MoE step/request)
BENCHMARK_DATASET_FEW_SHOT = {
    "gsm8k-4shot": 4,
    "gsm8k-8shot": 8,
}

SCORE_METRIC_KEY = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "mmlu": "acc,none",
    "humaneval": "pass@1,create_test",
    "humaneval_instruct": "pass@1,create_test",
    "minerva_math500": "math_verify,none",
}

TASK_DISPLAY_LABELS = {
    "gsm8k": "GSM",
    "mmlu": "MMLU",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "humaneval": "HumanEval",
    "humaneval_instruct": "HumanEval",
    "minerva_math500": "MATH-500",
    "macro_average": "Macro Average",
}

TASK_DISPLAY_ORDER = {
    "gsm8k": 0,
    "mmlu": 1,
    "arc_easy": 2,
    "arc_challenge": 3,
    "humaneval": 4,
    "humaneval_instruct": 4,
    "minerva_math500": 5,
    "macro_average": 6,
}

MODEL_ROUTING_CONFIGS = {
    "mixtral": {
        "model_path": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 6,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [3, 4, 5],
        "num_layers": 32,
        "warmup_steps": 5,
        "I_max": 1.7,
    },
    "deepseek": {
        "model_path": "deepseek-ai/deepseek-moe-16b-chat",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 32,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        # RF saturates at m~16 (pooled over 5 datasets: m10 -15.6%, m16 -20.5%,
        # m22 -20.8%, m30 -20.8%); the old [22, 26, 30] grid sampled three
        # points on the plateau. This brackets the knee instead.
        "candidate_m_values": [10, 16, 22],
        "num_layers": 28,
        "warmup_steps": 5,
        "I_max": 12,
    },
    "deepseek-v2-lite": {
        "model_path": "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 12,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [6, 7, 8],
        "num_layers": 27,
        "warmup_steps": 5,
        "I_max": 12,
    },
    "qwen": {
        "model_path": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 32,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        # RF saturates at m~22 (pooled: m10 -9.1%, m16 -21.4%, m22 -23.4%,
        # m30 -23.6%). Steeper low-m curve than deepseek -- 10 of 128 experts
        # rarely contains a local one -- so the knee sits higher.
        "candidate_m_values": [10, 16, 22],
        "num_layers": 48,
        "warmup_steps": 5,
        "I_max": 12.2,
    },
    "qwen235b": {
        # Qwen3-235B-A22B-Instruct-2507. Verified from the downloaded
        # config.json: 94 layers, hidden 4096, moe_intermediate 1536,
        # 128 experts, top-8, bf16.
        #
        # Registered to be run at TP4 x DP2 (not DP8): per-DP-rank decode
        # batch is decoding_total / DP, so halving DP from 8 to 2 is a 4x
        # multiplier on the MoE batch, and 22B active (vs 3B for qwen)
        # slows each decode step so more sequences sit in flight. Together
        # those are the two levers that move this model into the batch
        # regime where LASER wins.
        #
        # WARNING -- the batched Triton kernel is UNTUNED for this model.
        # At EP8 the shape is E=16, N=1536; configs/ has E=16,N=768 (which
        # is Qwen3-30B) and nothing at N=1536, so lookup falls back to the
        # contiguous config. Both arms are equally untuned so the A/B stays
        # fair, but absolute numbers are not comparable to the tuned models
        # and a bad config can swamp a ~5% routing effect. Tune it the way
        # 77deb53d0 tuned the others before treating results as final.
        "model_path": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 32,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        # Same router geometry as "qwen" (128 experts, top-8), so its m grid
        # transfers rather than needing a fresh sweep. Inherited, not measured
        # on this model -- re-check if the RF curve is ever run here.
        "candidate_m_values": [10, 16, 22],
        "num_layers": 94,
        "warmup_steps": 5,
        "I_max": 12.2,
    },
    "llama4": {
        "model_path": "nvidia/Llama-4-Scout-17B-16E-Instruct-FP8",
        "laser_stage_params": {
            "early": {"epsilon_high": 1, "t_fix": 0.3},
            "middle": {"epsilon_high": 1, "t_fix": 0.3},
            "final": {"epsilon_high": 1, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 8,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [2, 3, 4],
        "num_layers": 48,
        "warmup_steps": 5,
        "I_max": 16.2,
    },
}

PLOT_MODEL_CONFIGS = {
    name: {
        "values": list(cfg["candidate_m_values"]),
        "num_layers": cfg["num_layers"],
        "warmup_steps": cfg["warmup_steps"],
        "I_max": cfg["I_max"],
    }
    for name, cfg in MODEL_ROUTING_CONFIGS.items()
}

MODEL_NUM_LAYERS = {
    name: cfg["num_layers"] for name, cfg in MODEL_ROUTING_CONFIGS.items()
}

# Default throughput/analyze layouts used by the plotting scripts.
THROUGHPUT_MODEL_LASER_CM = {
    "mixtral": {"c": 6, "m_list": [3, 4, 5]},
    "deepseek": {"c": 32, "m_list": [10, 16, 22]},
    "qwen": {"c": 32, "m_list": [10, 16, 22]},
    "qwen235b": {"c": 32, "m_list": [10, 16, 22]},
    "llama4": {"c": 8, "m_list": [2, 3, 4]},
}

ANALYZE_MODEL_VARIANTS = {
    "mixtral": [
        "topk",
        "laser-6-3",
        "laser-6-4",
        "laser-6-5",
    ],
    "deepseek": [
        "",
        "laser-32-10",
        "laser-32-16",
        "laser-32-22",
    ],
    "qwen": [
        "",
        "laser-32-10",
        "laser-32-16",
        "laser-32-22",
    ],
    "qwen235b": [
        "",
        "laser-32-10",
        "laser-32-16",
        "laser-32-22",
    ],
    "llama4": [
        "",
        "laser-8-2",
        "laser-8-3",
        "laser-8-4",
    ],
}

LASER_MODE_CONFIG = {
    "laser": {
        "folder_prefix": "laser",
        "label_prefix": "LASER",
        "filename_tag": "",
    },
    "comm": {
        "folder_prefix": "laser-comm",
        "label_prefix": "LASER",
        "filename_tag": "_comm",
    },
    "comm-only": {
        "folder_prefix": "laser-comm-only",
        "label_prefix": "LASER",
        "filename_tag": "_comm_only",
    },
    "ema-load": {
        "folder_prefix": "laser-ema-load",
        "label_prefix": "EMA Load",
        "filename_tag": "_ema_load",
    },
    # Comm-only assignment followed by the hard EP-rank post-balancing stage
    # (LaserConfig.post_balance).
    "post-balance": {
        "folder_prefix": "laser-comm-pb",
        "label_prefix": "LASER+PB",
        "filename_tag": "_comm_pb",
    },
    # Plain top-k assignment, then post-balancing (LaserConfig.post_balance_only).
    "post-balance-only": {
        "folder_prefix": "laser-pb-only",
        # Older sweeps used the unabbreviated mode name. Plotting and summary
        # tools should be able to consume both result layouts.
        "folder_prefix_aliases": ["laser-post-balance-only"],
        "label_prefix": "TopK+PB",
        "filename_tag": "_pb_only",
    },
    # LASER comm-tail: comm-aware routing that only reroutes the top-k tail
    # (LaserConfig.comm_tail_only). Implies comm_cost_only + enable_locality +
    # locality_stratified_pool, with freeze_top_slots defaulting to
    # round(0.75 * top_k).
    "comm-tail": {
        "folder_prefix": "laser-comm-tail",
        "label_prefix": "TopK+CommTail",
        "filename_tag": "_comm_tail",
    },
    # comm-tail assignment plus the hard EP-rank post-balancing stage — the
    # combined arm (experiment_plan.md E6): bytes via comm-tail, skew via pb.
    "comm-tail-pb": {
        "folder_prefix": "laser-comm-tail-pb",
        "label_prefix": "CommTail+PB",
        "filename_tag": "_comm_tail_pb",
    },
    # Comm-only base with the online tuner (additional_config["laser_tuner"])
    # picking post-balance on/off per decode/prefill context.
    "tuner": {
        "folder_prefix": "laser-tuner",
        "label_prefix": "LASER-Tuner",
        "filename_tag": "_tuner",
    },
}


def dataset_choices(include_all: bool = False) -> list[str]:
    choices = list(DATASET_CHOICES)
    if include_all:
        choices.append("all")
    return choices


def select_model_config(model_name: str, dataset_key: str) -> dict[str, Any]:
    cfg = MODEL_ROUTING_CONFIGS[model_name]
    if "model_path" in cfg:
        return cfg
    if dataset_key.startswith("arc_"):
        return cfg["arc"]
    return cfg[dataset_key]


def routing_model_defaults(model_name: str) -> dict[str, Any] | None:
    return MODEL_ROUTING_CONFIGS.get(model_name)


def max_candidates_for_model(model_name: str) -> int:
    return MODEL_ROUTING_CONFIGS[model_name]["laser_common_params"]["max_candidates"]


def m_values_for_model(model_name: str) -> list[int]:
    return list(MODEL_ROUTING_CONFIGS[model_name]["candidate_m_values"])


def build_generation_laser_config(
    model_cfg: dict[str, Any],
    m_choices: int,
    pure_topk: bool = False,
    enable_comm: bool = False,
    comm_cost_only: bool = False,
    locality_bias: float = 5.0,
    ema_load: bool = False,
    load_decay: float | None = None,
) -> dict[str, Any]:
    stage_params = deepcopy(model_cfg["laser_stage_params"])
    common_params = model_cfg["laser_common_params"]

    if pure_topk:
        for phase in stage_params:
            stage_params[phase]["epsilon_high"] = 0.0

    config = {
        "early": stage_params["early"],
        "middle": stage_params["middle"],
        "final": stage_params["final"],
        "max_candidates": common_params["max_candidates"],
        "m_choices": m_choices,
        "noise_multiplier": common_params["noise_multiplier"],
        "chunk_size": common_params["chunk_size"],
    }

    if enable_comm or comm_cost_only:
        config.update({
            "enable_locality": True,
            "locality_bias": locality_bias,
            "comm_cost_only": comm_cost_only,
        })

    if ema_load:
        config["load_ema_only"] = True
    if load_decay is not None:
        config["load_decay"] = load_decay

    return config


def build_server_laser_config(
    max_candidates: int,
    m_choices: int,
    epsilon_high: float = 1.0,
    t_fix: float = 0.3,
    mode: str = "comm-only",
    locality_bias: float = 5.0,
    chunk_size: int | None = None,
    load_decay: float | None = None,
    post_balance: bool = False,
    post_balance_only: bool = False,
    post_balance_capacity_factor: float | None = None,
    comm_cost_tiers: dict[str, float] | None = None,
    freeze_top_slots: int | None = None,
    select_mode: str = "top",
) -> dict[str, Any]:
    laser_config: dict[str, Any] = {
        stage: {"epsilon_high": epsilon_high, "t_fix": t_fix}
        for stage in LASER_STAGE_KEYS
    }
    laser_config.update({
        "max_candidates": max_candidates,
        "m_choices": m_choices,
    })
    # LaserConfig.mode (LaserMode): how the m_choices experts are picked out
    # of the candidate pool -- "top" by score, or "random" (uniform subsample,
    # driven by per-token select noise). Distinct from this function's `mode`
    # argument, which selects the LASER assignment strategy. Emitted before
    # the post_balance_only early return so it is never silently dropped.
    if select_mode != "top":
        laser_config["mode"] = select_mode
    if chunk_size is not None:
        laser_config["chunk_size"] = chunk_size

    # "Plain top-k, then rebalance" is a self-contained flag: it implies
    # comm_cost_only + post_balance and forces the candidate pool to top_k,
    # so it must NOT carry a comm term (enable_locality) — the server rejects
    # that combination. Emit only post_balance_only (+ capacity) and let the
    # LaserConfig derive the rest.
    if post_balance_only:
        laser_config["post_balance_only"] = True
        if post_balance_capacity_factor is not None:
            laser_config["post_balance_capacity_factor"] = (
                post_balance_capacity_factor
            )
        return laser_config

    if mode in {"comm", "comm-only", "comm-tail"}:
        laser_config["enable_locality"] = True
        laser_config["locality_bias"] = locality_bias
        # Hierarchical (node-aware) comm cost: replaces the default binary
        # local(0)/remote(1) cost with a 3-tier local<intra-node<inter-node
        # cost so routing avoids the expensive cross-node RDMA hop, not just
        # any remote hop. Applies to comm-only AND post-balance (both use the
        # comm term); post-balance-only returns earlier and rejects tiers.
        # comm_cost_tiers is a dict-valued LaserConfig FIELD, so it must live
        # inside each per-stage config: the server's laser_configs parser
        # treats any dict at the top level of laser_configs as a *named phase
        # config* (LaserConfig(**value)) and would crash on the tier keys.
        # Passing tiers is now only needed to OVERRIDE the default: the server
        # goes node-aware on its own whenever the deployment spans more than one
        # node, and keeps the binary cost on a single node.
        if comm_cost_tiers is not None:
            for stage in LASER_STAGE_KEYS:
                laser_config[stage]["comm_cost_tiers"] = comm_cost_tiers
    if mode == "comm-only":
        laser_config["comm_cost_only"] = True
    if mode == "comm-tail":
        # One flag; the server expands it to comm_cost_only + enable_locality +
        # locality_stratified_pool and resolves the frozen depth from top_k.
        laser_config["comm_tail_only"] = True
        if freeze_top_slots is not None:
            laser_config["freeze_top_slots"] = int(freeze_top_slots)
    if mode == "ema-load":
        laser_config["load_ema_only"] = True
    if load_decay is not None:
        laser_config["load_decay"] = load_decay

    # Post-balancing only runs on the single-launch comm-only CUDA fast path
    # (comm_cost_only), so callers pair post_balance with mode="comm-only".
    if post_balance:
        laser_config["post_balance"] = True
        if post_balance_capacity_factor is not None:
            laser_config["post_balance_capacity_factor"] = (
                post_balance_capacity_factor
            )

    return laser_config


def build_laser_tuner_config(
    post_balance_factor: float = 1.1,
    ema_lambda: float = 0.0,
    interval_steps: int = 64,
    warmup_steps: int = 128,
    strategy_arms: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the additional_config["laser_tuner"] block for the online tuner.

    Sits alongside additional_config["laser_configs"] and is parsed by
    LaserTunerConfig.from_dict. By default the tuner arbitrates between the
    two post-balancing strategies on a comm-only base — post-balance OFF vs.
    post-balance ON at post_balance_factor — per decode/prefill context.
    Pass strategy_arms to override the arm set explicitly (a list of
    {"ema_lambda": float, "post_balance_factor"?: float} dicts).
    """
    if strategy_arms is None:
        strategy_arms = [
            {"ema_lambda": ema_lambda},
            {"ema_lambda": ema_lambda, "post_balance_factor": post_balance_factor},
        ]
    return {
        "strategy_arms": strategy_arms,
        "interval_steps": interval_steps,
        "warmup_steps": warmup_steps,
    }


def resolve_benchmark_dataset(
    dataset: str, dataset_path: str | None = None
) -> list[str]:
    if dataset in BENCHMARK_DATASET_ALIASES and dataset_path is None:
        return BENCHMARK_DATASET_ALIASES[dataset]
    if dataset == "hf":
        if not dataset_path:
            raise ValueError("--dataset-path is required when --dataset hf")
        return ["hf", dataset_path]
    if "/" in dataset and dataset_path is None:
        return ["hf", dataset]
    if dataset in {"sharegpt", "burstgpt", "sonnet"}:
        if not dataset_path:
            raise ValueError(f"--dataset-path is required when --dataset {dataset}")
        return [dataset, dataset_path]
    return [dataset, dataset_path or ""]


def resolve_dataset_few_shot(dataset: str) -> int:
    """Exemplar count implied by a dataset alias (0 for the plain aliases)."""
    return BENCHMARK_DATASET_FEW_SHOT.get(dataset, 0)


def sanitize_tag(text: str) -> str:
    cleaned = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch.lower())
        elif ch in ("/", "\\", " ", "."):
            cleaned.append("-")
    tag = "".join(cleaned).strip("-")
    while "--" in tag:
        tag = tag.replace("--", "-")
    return tag or "model"


def threshold_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def normalize_task_key(dataset_key: str) -> str:
    # A few-shot alias scores against the same lm-eval task as its base: the
    # exemplars change the prefill, not what is being measured.
    dataset_key = re.sub(r"-\d+shot$", "", dataset_key)
    if dataset_key == "humaneval" or dataset_key.startswith("humaneval"):
        return "humaneval_instruct"
    return dataset_key


def numeric_metric_value(value: Any) -> float | None:
    if isinstance(value, dict) and "value" in value:
        value = value["value"]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_score_from_json(
    path: str | os.PathLike[str], dataset_key: str
) -> float | None:
    dataset_key = normalize_task_key(dataset_key)
    if not os.path.exists(path):
        return None

    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None

    metric = SCORE_METRIC_KEY.get(dataset_key)
    if metric is None:
        return None

    try:
        node = obj.get(dataset_key, obj)
        return numeric_metric_value(node["results"][dataset_key][metric])
    except Exception:
        return None


def first_existing_path(paths: list[str]) -> str | None:
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def oracle_score_json_path(
    model: str,
    oracle_mode: str,
    score_dir: str = "../lm-eval/",
) -> str | None:
    """Find the newest all-expert oracle result for a model and mode."""
    result_mode = {"local": "local", "load": "balanced"}.get(oracle_mode)
    if result_mode is None:
        raise ValueError(
            f"Unknown oracle mode '{oracle_mode}'; expected 'local' or 'load'"
        )

    for result_root in sorted(
        Path(score_dir).glob("oracle-runs-*"),
        reverse=True,
    ):
        result_path = (
            result_root
            / f"{model}-{result_mode}-all-expert-results"
            / "results_all_tasks.json"
        )
        if result_path.exists():
            return str(result_path)
    return None


def load_oracle_scores(
    model: str,
    dataset_key: str,
    score_dir: str = "../lm-eval/",
) -> dict[str, float | None]:
    """Load local and load-oracle scores for one model/task pair."""
    scores: dict[str, float | None] = {}
    for oracle_mode in ("local", "load"):
        result_path = oracle_score_json_path(model, oracle_mode, score_dir)
        scores[oracle_mode] = (
            load_score_from_json(result_path, dataset_key)
            if result_path is not None
            else None
        )
    return scores


def score_json_path_for_setting(
    model: str,
    dataset_key: str,
    c_value: int,
    m_value: int | None,
    score_dir: str = "../lm-eval/",
) -> str:
    if m_value is None:
        sub_dir = f"{model}-results"
        path = os.path.join(score_dir, sub_dir, "results_all_tasks.json")
        if os.path.exists(path):
            return path

        return os.path.join(score_dir, "results", sub_dir, "results_all_tasks.json")

    combined_sub_dir = f"{model}-laser-{c_value}-{m_value}-results"
    if dataset_key.startswith("arc_"):
        sub_dir = f"{model}-laser-{c_value}-{m_value}-arc-results"
    elif dataset_key == "mmlu":
        sub_dir = f"{model}-laser-{c_value}-{m_value}-mmlu-results"
    elif dataset_key.startswith("humaneval"):
        sub_dir = f"{model}-laser-{c_value}-{m_value}-humaneval-results"
    else:
        sub_dir = f"{model}-laser-{c_value}-{m_value}-gsm8k-results"

    for candidate in (
        os.path.join(score_dir, sub_dir, "results_all_tasks.json"),
        os.path.join(score_dir, "results", sub_dir, "results_all_tasks.json"),
        os.path.join(score_dir, combined_sub_dir, "results_all_tasks.json"),
        os.path.join(score_dir, "results", combined_sub_dir, "results_all_tasks.json"),
    ):
        if os.path.exists(candidate):
            return candidate

    return os.path.join(score_dir, sub_dir, "results_all_tasks.json")


def infer_step_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        return []

    step_counter = 0
    prev_layer = float("inf")
    out = []
    for record in records:
        layer = record.get("layer")
        if layer is None:
            continue
        if layer < prev_layer:
            step_counter += 1
        record = dict(record)
        record["step"] = step_counter
        out.append(record)
        prev_layer = layer
    return out


def parse_benchmark_filename(fname: str) -> dict[str, Any] | None:
    # Dataset tags can contain decimal-valued workload metadata, e.g.
    # ``imbalanced-random_imb1.0_both_hot16756``. Match the complete suffix
    # up to the final extension instead of treating an internal dot as the
    # start of the extension.
    pattern = (
        r"bench_io(\d+)x(\d+)_mc(\d+)_np(\d+)_ar(\d+(?:\.\d+)?)_(.+)\.json$"
    )
    match = re.match(pattern, fname)
    if not match:
        return None
    input_len, output_len, conc, nprompts, ar, dataset = match.groups()
    arrival_rate = float(ar)
    if arrival_rate.is_integer():
        arrival_rate = int(arrival_rate)
    return {
        "input_len": int(input_len) if input_len != "0" else "dataset_defined",
        "output_len": int(output_len) if output_len != "0" else "dataset_defined",
        "concurrency": int(conc),
        "num_prompts": int(nprompts),
        "arrival_rate": arrival_rate,
        "dataset": dataset,
    }


def load_benchmark_records_from_dir(
    result_dir: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    records = []
    for fname in os.listdir(result_dir):
        if not fname.endswith(".json"):
            continue
        # Health-gate quarantine: contaminated measurement windows stay on
        # disk as *.contaminatedN.json beside their clean rerun. The
        # filename parser would otherwise fold the suffix into the dataset
        # tag (dotted tags are legal) and the rows would enter analyses as
        # repeats.
        if re.search(r"\.contaminated\d*\.json$", fname):
            continue
        info = parse_benchmark_filename(fname)
        if not info:
            continue

        path = Path(result_dir).joinpath(fname)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # The health gate re-ran this window and the node was STILL degraded,
        # so run_sweep kept the retry under the plain name and flagged it in
        # the payload. Same verdict as a quarantined *.contaminatedN.json:
        # it must not enter an aggregate. summarize_serving_metrics.py drops
        # these too, so tables and figures agree.
        if data.get("health_contaminated"):
            continue

        record = {**info}
        for key, value in data.items():
            new_key = key
            if new_key.startswith("mean_"):
                new_key = new_key[5:]
            if new_key.endswith("_ms"):
                new_key = new_key[:-3]
            record[new_key] = value
        records.append(record)

    return records


GOODPUT_SLO_KEYS = ("ttft", "tpot", "e2el")

# Maps SLO key -> per-request list saved by benchmark_serving.py (seconds).
_GOODPUT_METRIC_FIELDS = {"ttft": "ttfts", "tpot": "tpots", "e2el": "e2els"}


def compute_goodput_from_record(
    record: dict[str, Any], slo_ms: dict[str, float]
) -> dict[str, Any] | None:
    """Recompute goodput for an arbitrary SLO from a saved benchmark record.

    Mirrors calculate_metrics in benchmark_serving.py exactly: only
    successful requests count, a request is good iff it meets ALL given
    SLOs, per-request TPOT is 0.0 when <= 1 output token was produced, and
    goodput = good_requests / benchmark duration (req/s).

    slo_ms uses the --goodput key names with millisecond values, e.g.
    {"ttft": 200, "tpot": 100, "e2el": 30000}. Returns None when the record
    predates per-request persistence (old result jsons) or no SLO is given.
    """
    if not slo_ms:
        return None
    unknown = set(slo_ms) - set(GOODPUT_SLO_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown SLO keys {sorted(unknown)}; "
            f"expected a subset of {GOODPUT_SLO_KEYS}"
        )

    duration = record.get("duration")
    if not duration:
        return None

    # Old-format records lack the per-request lists; when they flow through
    # a pandas DataFrame the missing cells arrive as float NaN, not None,
    # so gate on the value being an actual list.
    needed_fields = [_GOODPUT_METRIC_FIELDS[key] for key in slo_ms]
    metric_lists = [record.get(field) for field in needed_fields]
    if any(not isinstance(values, list) for values in metric_lists):
        return None

    num_requests = len(metric_lists[0])
    if any(len(values) != num_requests for values in metric_lists):
        return None

    # Records with metric lists but no successes predate the current
    # persistence format (old --save-detailed runs); without success flags
    # failed requests (ttft=0.0 defaults) would count as good, inflating
    # goodput — refuse rather than mis-measure.
    successes = record.get("successes")
    if not isinstance(successes, list) or len(successes) != num_requests:
        return None

    slo_seconds = [slo_ms[key] / 1000.0 for key in slo_ms]
    good_completed = 0
    completed = 0
    for i, success in enumerate(successes):
        if not success:
            continue
        completed += 1
        if all(
            values[i] <= slo
            for values, slo in zip(metric_lists, slo_seconds)
        ):
            good_completed += 1

    return {
        "good_completed": good_completed,
        "completed": completed,
        "request_goodput": good_completed / duration,
        "slo_attainment": (
            good_completed / completed if completed else 0.0
        ),
    }
