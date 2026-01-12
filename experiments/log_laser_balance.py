import argparse
import json
import os
import multiprocessing
import time
from copy import deepcopy

from vllm import LLM, SamplingParams
from datasets import load_dataset
from utils.dataset_utils import format_gsm8k_prompt

# ================= Global Configuration =================

# Maximum number of prompts to evaluate
MAX_NUM_PROMPTS = 1000

# Dataset configuration (currently GSM8K only)
DATASET_NAME = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_SPLIT = "test"

# Tensor parallelism
TENSOR_PARALLEL_SIZE = 1

# Per-model configuration registry.
# You can tune each model's path and LASER parameters here.
MODEL_CONFIGS = {
    "mixtral": {
        "model_path": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
        "laser_stage_params": {
            "early":  {"epsilon_high": 1.0, "t_fix": 0.0},
            "middle": {"epsilon_high": 1.0, "t_fix": 0.0},
            "final":  {"epsilon_high": 1.0, "t_fix": 0.0},
        },
        # Shared LASER parameters across stages
        "laser_common_params": {
            "max_candidates": 6,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [3, 4, 5],
    },
    "deepseek": {
        "model_path": "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "laser_stage_params": {
            "early":  {"epsilon_high": 0.6, "t_fix": 0.0},
            "middle": {"epsilon_high": 0.6, "t_fix": 0.0},
            "final":  {"epsilon_high": 0.6, "t_fix": 0.0},
        },
        "laser_common_params": {
            "max_candidates": 24,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [9, 12, 15],
    },
    "qwen": {
        "model_path": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "laser_stage_params": {
            "early":  {"epsilon_high": 0.6, "t_fix": 0.3},
            "middle": {"epsilon_high": 0.6, "t_fix": 0.3},
            "final":  {"epsilon_high": 0.6, "t_fix": 0.3},
        },
        "laser_common_params": {
            "max_candidates": 16,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [9, 10, 11, 12, 13, 14],
    },
}


# ================= Data Loading =================

def load_gsm8k_data(dataset_name: str,
                    dataset_config: str,
                    dataset_split: str,
                    limit: int | None = None) -> list[str]:
    """
    Load GSM8K dataset from HuggingFace and format prompts.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset on HuggingFace (e.g. "openai/gsm8k").
    dataset_config : str
        Dataset configuration (e.g. "main").
    dataset_split : str
        Split to use (e.g. "test").
    limit : int or None
        Optional maximum number of prompts to load.

    Returns
    -------
    prompts : list of str
        List of formatted prompts.
    """
    print(f"Loading GSM8K dataset '{dataset_name}' (config='{dataset_config}', split='{dataset_split}')...")

    dataset = load_dataset(dataset_name, dataset_config, split=dataset_split)

    prompts: list[str] = []
    for entry in dataset:
        if limit is not None and len(prompts) >= limit:
            break

        question = entry["question"]
        prompt_text = format_gsm8k_prompt(question)
        prompts.append(prompt_text)

    print(f"Loaded {len(prompts)} prompts from GSM8K.")
    return prompts


# ================= Core Experiment Logic =================

def build_laser_config(model_cfg: dict,
                       m_choices: int,
                       pure_topk: bool = False) -> dict:
    """
    Build the LASER configuration dictionary for a given model and m_choices.

    If pure_topk is True, epsilon_high is forced to 0.0 for all stages,
    which effectively disables LASER and yields pure Top-K routing.

    Parameters
    ----------
    model_cfg : dict
        Configuration entry from MODEL_CONFIGS for the selected model.
    m_choices : int
        The value of m_choices to use in this run (ignored logically for pure Top-K).
    pure_topk : bool
        If True, set epsilon_high <= 0 so LASER never triggers.

    Returns
    -------
    laser_config : dict
        The final LASER configuration to be passed via additional_config.
    """
    # Make a shallow copy of stage params to avoid mutating the global registry
    stage_params = deepcopy(model_cfg["laser_stage_params"])
    common_params = model_cfg["laser_common_params"]

    if pure_topk:
        # Force epsilon_high to 0.0 so that:
        #   topk_mass < epsilon_high
        # is never true, and LASER is never used.
        for phase in stage_params:
            stage_params[phase]["epsilon_high"] = 0.0

    laser_config = {
        "early": stage_params["early"],
        "middle": stage_params["middle"],
        "final": stage_params["final"],
        # Shared LASER keys
        "max_candidates": common_params["max_candidates"],
        "m_choices": m_choices,
        "noise_multiplier": common_params["noise_multiplier"],
        "chunk_size": common_params["chunk_size"],
    }
    return laser_config


def run_single_experiment(model_name: str,
                          model_cfg: dict,
                          m_choices: int,
                          pure_topk: bool = False) -> None:
    """
    Run a single inference experiment for a specific model and m_choices.

    This function is intended to be run in a separate process so that
    GPU memory is cleaned up after each sweep.

    Parameters
    ----------
    model_name : str
        Key of the model in MODEL_CONFIGS ("mixtral", "deepseek", "qwen", ...).
    model_cfg : dict
        The configuration entry for the given model.
    m_choices : int
        Value of m_choices to sweep (used in LASER). Ignored logically if pure_topk=True.
    pure_topk : bool
        If True, epsilon_high is forced to 0.0, giving pure Top-K routing.
    """
    mode_str = "TOPK (epsilon_high=0)" if pure_topk else f"LASER (m_choices={m_choices})"

    print("\n" + "=" * 60)
    print(f"Starting experiment for model='{model_name}' in mode: {mode_str}")
    print("=" * 60)

    # 1. Prepare data inside the process
    prompts = load_gsm8k_data(
        dataset_name=DATASET_NAME,
        dataset_config=DATASET_CONFIG,
        dataset_split=DATASET_SPLIT,
        limit=MAX_NUM_PROMPTS,
    )

    # 2. Build LASER configuration and additional_config
    log_dir = "balancing_log"
    os.makedirs(log_dir, exist_ok=True)

    laser_config = build_laser_config(model_cfg, m_choices, pure_topk=pure_topk)

    additional_config = dict(model_cfg.get("additional_config_base", {}))

    if pure_topk:
        log_filename = f"{model_name}-topk_moe_chunked_log.jsonl"
    else:
        log_filename = (
            f"{model_name}-laser-"
            f"{laser_config['max_candidates']}-{m_choices}_moe_chunked_log.jsonl"
        )

    additional_config.update({
        "laser_configs": laser_config,
        "enable_laser_logging": True,
        "laser_log_file": os.path.join(log_dir, log_filename),
    })

    # Remove previous log file if exists
    log_file = additional_config["laser_log_file"]
    if os.path.exists(log_file):
        os.remove(log_file)

    # 3. Initialize vLLM and run generation
    try:
        llm = LLM(
            model=model_cfg["model_path"],
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            trust_remote_code=True,
            enforce_eager=True,
            additional_config=additional_config,
            max_model_len=8192,
            # Example: adjust if you want to cap packed tokens
            # max_num_batched_tokens=32,
            # Example: control GPU memory utilization
            # gpu_memory_utilization=0.90,
        )

        sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            max_tokens=256,
        )

        print(f"Running generation for model='{model_name}' in mode: {mode_str} ...")
        outputs = llm.generate(prompts, sampling_params)
        print(f"Experiment for model='{model_name}' in mode: {mode_str} finished.")
        print(f"Processed {len(outputs)} requests.")

    except Exception as e:
        print(f"[ERROR] Experiment failed for model='{model_name}' in mode: {mode_str}: {e}")
        raise e


# ================= CLI / Main =================

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    args : argparse.Namespace
        Parsed arguments with fields:
          - model: which model configuration to use.
    """
    parser = argparse.ArgumentParser(
        description="Sweep LASER m_choices for different MoE LLMs, plus a pure Top-K baseline."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Which model configuration to use "
             "(e.g. 'mixtral', 'deepseek', 'qwen').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_name = args.model

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Available: {list(MODEL_CONFIGS.keys())}")

    model_cfg = MODEL_CONFIGS[model_name]
    m_candidates = model_cfg["candidate_m_values"]

    # 1) Sweep LASER configurations with different m_choices
    # for m in m_candidates:
    #     p = multiprocessing.Process(
    #         target=run_single_experiment,
    #         args=(model_name, model_cfg, m, False),
    #     )
    #     p.start()
    #     p.join()

    #     if p.exitcode != 0:
    #         print(f"[WARN] Process for model='{model_name}', m_choices={m} "
    #               f"exited with code {p.exitcode}")

    #     time.sleep(2)

    # 2) Run one additional baseline experiment: pure Top-K (epsilon_high=0)
    #    m_choices is irrelevant logically here, so we can just pass the first candidate.
    base_m = m_candidates[0] if m_candidates else 1
    p = multiprocessing.Process(
        target=run_single_experiment,
        args=(model_name, model_cfg, base_m, True),
    )
    p.start()
    p.join()

    if p.exitcode != 0:
        print(f"[WARN] Process for model='{model_name}', pure Top-K baseline "
              f"exited with code {p.exitcode}")

    time.sleep(2)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
