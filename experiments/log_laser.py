import argparse
import json
import os
import multiprocessing
import time
from copy import deepcopy
from queue import Empty
from typing import Any

from vllm import LLM, SamplingParams
from vllm.utils.network_utils import get_open_port
from datasets import load_dataset
from utils.dataset_utils import format_gsm8k_prompt, format_mcq_prompt, format_humaneval_prompt, maybe_oversample_requests

# ================= Global Configuration =================

MAX_NUM_PROMPTS = 1000
TENSOR_PARALLEL_SIZE = 1

MODEL_CONFIGS = {
    "mixtral": {
        "model_path": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
        "laser_stage_params": {
            "early":  {"epsilon_high": 1, "t_fix": 0.4},
            "middle": {"epsilon_high": 1, "t_fix": 0.4},
            "final":  {"epsilon_high": 1, "t_fix": 0.4},
        },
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
            "early":  {"epsilon_high": 1, "t_fix": 0.4},
            "middle": {"epsilon_high": 1, "t_fix": 0.4},
            "final":  {"epsilon_high": 1, "t_fix": 0.4},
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
            "early":  {"epsilon_high": 1, "t_fix": 0.4},
            "middle": {"epsilon_high": 1, "t_fix": 0.4},
            "final":  {"epsilon_high": 1, "t_fix": 0.4},
        },
        "laser_common_params": {
            "max_candidates": 16,
            "noise_multiplier": 0.0,
            "chunk_size": 32,
        },
        "candidate_m_values": [9, 10, 11, 12, 13, 14],
    },
}

# ================= Dataset Registry =================
# dataset_key -> (hf_name, hf_config, hf_split, kind)
# kind: "gsm8k" or "mcq"
DATASET_SPECS: dict[str, dict[str, str]] = {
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
    }
}

# ================= Prompt Formatting Helpers =================

def _format_choices_as_lines(choices: Any) -> list[str]:
    """
    Robustly convert HF 'choices' structures to lines like:
      A. xxx
      B. yyy
      C. zzz
      D. www
    Supports common shapes:
      - dict: {"label": [...], "text": [...]}
      - list[dict]: [{"label": "A", "text": "..."}, ...]
      - list[str]: ["...", "...", "...", "..."] (assume A/B/C/D)
    """
    lines: list[str] = []

    if isinstance(choices, dict):
        labels = choices.get("label") or choices.get("labels")
        texts = choices.get("text") or choices.get("texts")
        if labels is not None and texts is not None:
            for lb, tx in zip(labels, texts):
                lines.append(f"{lb}. {tx}")
            return lines

    if isinstance(choices, list):
        if len(choices) == 0:
            return lines

        if all(isinstance(x, dict) for x in choices):
            for x in choices:
                lb = x.get("label") or x.get("key") or ""
                tx = x.get("text") or x.get("value") or ""
                if lb and tx:
                    lines.append(f"{lb}. {tx}")
            return lines

        if all(isinstance(x, str) for x in choices):
            labels = ["A", "B", "C", "D", "E", "F"]
            for i, tx in enumerate(choices):
                lb = labels[i] if i < len(labels) else chr(ord("A") + i)
                lines.append(f"{lb}. {tx}")
            return lines

    return lines


def format_hf_mcq_prompt(entry: dict[str, Any]) -> str:
    q = entry.get("question", "")
    choice_lines = _format_choices_as_lines(entry.get("choices"))
    if choice_lines:
        q = q.rstrip() + "\n" + "\n".join(choice_lines)
    return format_mcq_prompt(q)


# ================= Data Loading =================

def load_prompts(dataset_key: str, limit: int | None = None) -> list[str]:
    spec = DATASET_SPECS[dataset_key]
    name, cfg, split, kind = spec["name"], spec["config"], spec["split"], spec["kind"]

    print(f"Loading dataset '{name}' (config='{cfg}', split='{split}') ...")
    ds = load_dataset(name, cfg, split=split)

    prompts: list[str] = []
    for entry in ds:
        if limit is not None and len(prompts) >= limit:
            break

        if kind == "gsm8k":
            question = entry["question"]
            prompts.append(format_gsm8k_prompt(question))
        elif kind == "code":
            prompt = entry["prompt"]
            prompts.append(format_humaneval_prompt(prompt))
        else:
            # MCQ family
            if dataset_key.startswith("arc_") or dataset_key == "mmlu":
                prompts.append(format_hf_mcq_prompt(entry))
            else:
                # fallback: try "question" only
                prompts.append(format_mcq_prompt(entry.get("question", "")))

    prompts = maybe_oversample_requests(prompts, limit) if limit is not None else prompts
    print(f"Loaded {len(prompts)} prompts from dataset '{dataset_key}'.")

    return prompts


# ================= Core Experiment Logic =================

def build_laser_config(model_cfg: dict,
                       m_choices: int,
                       pure_topk: bool = False,
                       enable_comm: bool = False,
                       comm_cost_only: bool = False,
                       locality_bias: float = 5.0) -> dict:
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

    return config


def select_model_cfg(model_name: str, dataset_key: str) -> dict:
    """
    Resolve MODEL_CONFIGS entry.
    Note: arc_easy / arc_challenge both map to "arc".
    """
    cfg = MODEL_CONFIGS[model_name]

    if "model_path" in cfg:
        return cfg

    if dataset_key.startswith("arc_"):
        return cfg["arc"]
    return cfg[dataset_key]


def split_prompts_for_dp_rank(prompts: list[str],
                              dp_rank: int,
                              dp_size: int) -> list[str]:
    floor = len(prompts) // dp_size
    remainder = len(prompts) % dp_size

    def start(rank: int) -> int:
        return rank * floor + min(rank, remainder)

    rank_prompts = prompts[start(dp_rank):start(dp_rank + 1)]
    if rank_prompts:
        return rank_prompts

    # Every DP rank must join the vLLM collectives, even if the dataset is
    # smaller than the DP size.
    return ["Placeholder"]


def build_llm_kwargs(model_cfg: dict,
                     additional_config: dict,
                     enable_expert_parallel: bool = False,
                     all2all_backend: str | None = None) -> dict:
    llm_kwargs = {
        "model": model_cfg["model_path"],
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "trust_remote_code": True,
        "enforce_eager": True,
        "additional_config": additional_config,
        "max_model_len": 8192,
    }
    if enable_expert_parallel:
        llm_kwargs["enable_expert_parallel"] = True
    if all2all_backend:
        llm_kwargs["all2all_backend"] = all2all_backend
    return llm_kwargs


def run_generation_worker(prompts: list[str],
                          llm_kwargs: dict,
                          mode_str: str,
                          model_name: str,
                          dataset_key: str,
                          result_queue: Any = None,
                          dp_size: int = 1,
                          dp_rank: int = 0,
                          dp_master_ip: str = "127.0.0.1",
                          dp_master_port: int | None = None) -> tuple[int, int]:
    if dp_size > 1:
        if dp_master_port is None:
            raise ValueError("dp_master_port is required when dp_size > 1")
        os.environ["VLLM_DP_RANK"] = str(dp_rank)
        os.environ["VLLM_DP_RANK_LOCAL"] = str(dp_rank)
        os.environ["VLLM_DP_SIZE"] = str(dp_size)
        os.environ["VLLM_DP_MASTER_IP"] = dp_master_ip
        os.environ["VLLM_DP_MASTER_PORT"] = str(dp_master_port)

    rank_prompts = (
        split_prompts_for_dp_rank(prompts, dp_rank, dp_size)
        if dp_size > 1
        else prompts
    )
    print(
        f"DP rank {dp_rank}/{dp_size} processing {len(rank_prompts)} prompts "
        f"for model='{model_name}', dataset='{dataset_key}', mode: {mode_str}"
    )

    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=256,
    )

    outputs = llm.generate(rank_prompts, sampling_params)
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    if result_queue is not None:
        result_queue.put({
            "dp_rank": dp_rank,
            "num_outputs": len(outputs),
            "total_tokens": total_tokens,
        })

    print(
        f"DP rank {dp_rank}/{dp_size} finished. "
        f"Processed {len(outputs)} requests."
    )
    return len(outputs), total_tokens


def run_data_parallel_generation(prompts: list[str],
                                 llm_kwargs: dict,
                                 mode_str: str,
                                 model_name: str,
                                 dataset_key: str,
                                 data_parallel_size: int) -> tuple[int, int]:
    dp_master_ip = "127.0.0.1"
    dp_master_port = get_open_port()
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()

    procs = []
    for dp_rank in range(data_parallel_size):
        proc = ctx.Process(
            target=run_generation_worker,
            args=(
                prompts,
                llm_kwargs,
                mode_str,
                model_name,
                dataset_key,
                result_queue,
                data_parallel_size,
                dp_rank,
                dp_master_ip,
                dp_master_port,
            ),
        )
        proc.start()
        procs.append(proc)

    exit_code = 0
    for proc in procs:
        proc.join()
        if proc.exitcode:
            exit_code = proc.exitcode

    if exit_code:
        raise RuntimeError(
            f"At least one DP worker failed for model='{model_name}', "
            f"dataset='{dataset_key}', mode: {mode_str}; exit_code={exit_code}"
        )

    results = []
    for _ in range(data_parallel_size):
        try:
            results.append(result_queue.get(timeout=30))
        except Empty as exc:
            raise RuntimeError(
                f"Timed out waiting for a DP worker result for "
                f"model='{model_name}', dataset='{dataset_key}', "
                f"mode: {mode_str}"
            ) from exc

    total_outputs = sum(int(r["num_outputs"]) for r in results)
    total_tokens = sum(int(r["total_tokens"]) for r in results)
    return total_outputs, total_tokens


def run_single_experiment(model_name: str,
                          dataset_key: str,
                          model_cfg: dict,
                          m_choices: int,
                          pure_topk: bool = False,
                          enable_comm: bool = False,
                          comm_cost_only: bool = False,
                          locality_bias: float = 5.0,
                          data_parallel_size: int = 1,
                          enable_expert_parallel: bool = False,
                          all2all_backend: str | None = None) -> None:
    if pure_topk:
        mode_str = "TOPK (epsilon_high=0)"
    elif comm_cost_only:
        mode_str = f"LASER-COMM-ONLY (m_choices={m_choices})"
    elif enable_comm:
        mode_str = f"LASER-COMM (m_choices={m_choices})"
    else:
        mode_str = f"LASER (m_choices={m_choices})"

    print("\n" + "=" * 60)
    print(f"Starting experiment: model='{model_name}', dataset='{dataset_key}', mode: {mode_str}")
    print("=" * 60)
    if enable_comm and (data_parallel_size <= 1 or not enable_expert_parallel):
        print(
            "[WARN] Comm-aware LASER needs data_parallel_size > 1 and "
            "expert parallelism for all-to-all locality to affect routing."
        )

    # 1) Prepare data inside the process
    prompts = load_prompts(dataset_key=dataset_key, limit=MAX_NUM_PROMPTS)

    # 2) Build LASER configuration and additional_config
    log_dir = "balancing_log"
    os.makedirs(log_dir, exist_ok=True)

    laser_config = build_laser_config(
        model_cfg,
        m_choices,
        pure_topk=pure_topk,
        enable_comm=enable_comm,
        comm_cost_only=comm_cost_only,
        locality_bias=locality_bias,
    )
    additional_config = dict(model_cfg.get("additional_config_base", {}))

    if pure_topk:
        log_filename = f"{model_name}-{dataset_key}-topk_moe_chunked_log.jsonl"
    elif comm_cost_only:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-comm-only-"
            f"{laser_config['max_candidates']}-{m_choices}_moe_chunked_log.jsonl"
        )
    elif enable_comm:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-comm-"
            f"{laser_config['max_candidates']}-{m_choices}_moe_chunked_log.jsonl"
        )
    else:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-"
            f"{laser_config['max_candidates']}-{m_choices}_moe_chunked_log.jsonl"
        )

    additional_config.update({
        "laser_configs": laser_config,
        "enable_laser_logging": True,
        "laser_log_file": os.path.join(log_dir, log_filename),
    })

    log_file = additional_config["laser_log_file"]
    if os.path.exists(log_file):
        os.remove(log_file)

    # 3) Initialize vLLM and run generation
    try:
        llm_kwargs = build_llm_kwargs(
            model_cfg,
            additional_config,
            enable_expert_parallel=enable_expert_parallel,
            all2all_backend=all2all_backend,
        )

        print(f"Running generation: model='{model_name}', dataset='{dataset_key}', mode: {mode_str} ...")
        if data_parallel_size > 1:
            total_outputs, total_tokens = run_data_parallel_generation(
                prompts,
                llm_kwargs,
                mode_str,
                model_name,
                dataset_key,
                data_parallel_size,
            )
        else:
            total_outputs, total_tokens = run_generation_worker(
                prompts,
                llm_kwargs,
                mode_str,
                model_name,
                dataset_key,
            )

        print(f"Finished. Processed {total_outputs} requests.")
        print(f"DEBUG: Configuration m={m_choices}, Mode={mode_str}")
        print(f"DEBUG: Total generated tokens: {total_tokens}")
        print(f"DEBUG: Average tokens per prompt: {total_tokens / total_outputs:.2f}")

    except Exception as e:
        print(f"[ERROR] Failed: model='{model_name}', dataset='{dataset_key}', mode: {mode_str}: {e}")
        raise


# ================= CLI / Main =================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep LASER m_choices for different MoE LLMs, plus a pure Top-K baseline."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Which model configuration to use (e.g. 'mixtral', 'deepseek', 'qwen').",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_SPECS.keys()) + ["all"],
        help="Which dataset to run: gsm8k, arc_easy, arc_challenge, mmlu, humaneval.",
    )
    parser.add_argument(
        "--comm",
        action="store_true",
        help="Enable communication-aware LASER locality cost.",
    )
    parser.add_argument(
        "--comm-cost-only",
        action="store_true",
        help="Ignore dynamic load cost and use communication locality cost only.",
    )
    parser.add_argument(
        "--locality-bias",
        type=float,
        default=5.0,
        help="Remote-expert communication penalty used by comm-aware LASER.",
    )
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        default=None,
        help=(
            "vLLM data parallel size. Defaults to 2 for comm-aware logging "
            "and 1 otherwise."
        ),
    )
    parser.add_argument(
        "--enable-expert-parallel",
        action="store_true",
        help="Enable expert parallelism in vLLM.",
    )
    parser.add_argument(
        "--all2all-backend",
        type=str,
        default=None,
        help="vLLM MoE all-to-all backend, e.g. deepep_low_latency.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_name = args.model
    enable_comm = args.comm or args.comm_cost_only
    data_parallel_size = args.data_parallel_size
    enable_expert_parallel = args.enable_expert_parallel
    if enable_comm:
        if data_parallel_size is None:
            data_parallel_size = 2
        if data_parallel_size < 2:
            raise ValueError(
                "Comm-aware LASER logging requires data_parallel_size >= 2 "
                "so DP+EP all-to-all locality is active."
            )
        enable_expert_parallel = True
    elif data_parallel_size is None:
        data_parallel_size = 1

    effective_ep_size = (
        TENSOR_PARALLEL_SIZE * data_parallel_size
        if enable_expert_parallel
        else 1
    )
    print(
        "Resolved parallelism: "
        f"tp={TENSOR_PARALLEL_SIZE}, dp={data_parallel_size}, "
        f"ep={'enabled' if enable_expert_parallel else 'disabled'} "
        f"(effective ep_size={effective_ep_size}), "
        f"all2all_backend={args.all2all_backend or 'vLLM default'}"
    )

    if args.dataset == "all":
        target_datasets = list(DATASET_SPECS.keys())
    else:
        target_datasets = [args.dataset]

    for dataset_key in target_datasets:

        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_CONFIGS.keys())}")
        if dataset_key not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset '{dataset_key}'. Available: {list(DATASET_SPECS.keys())}")

        model_cfg = select_model_cfg(model_name, dataset_key)
        m_candidates = model_cfg["candidate_m_values"]

        # 1) Sweep LASER configurations
        for m in m_candidates:
            p = multiprocessing.Process(
                target=run_single_experiment,
                args=(
                    model_name,
                    dataset_key,
                    model_cfg,
                    m,
                    False,
                    enable_comm,
                    args.comm_cost_only,
                    args.locality_bias,
                    data_parallel_size,
                    enable_expert_parallel,
                    args.all2all_backend,
                ),
            )
            p.start()
            p.join()

            if p.exitcode != 0:
                print(f"[WARN] Process exited non-zero: model='{model_name}', dataset='{dataset_key}', m_choices={m}, code={p.exitcode}")

            time.sleep(2)

        # 2) Baseline experiment: pure Top-K
        base_m = m_candidates[0] if m_candidates else 1
        p = multiprocessing.Process(
            target=run_single_experiment,
            args=(
                model_name,
                dataset_key,
                model_cfg,
                base_m,
                True,
                enable_comm,
                args.comm_cost_only,
                args.locality_bias,
                data_parallel_size,
                enable_expert_parallel,
                args.all2all_backend,
            ),
        )
        p.start()
        p.join()

        if p.exitcode != 0:
            print(f"[WARN] Baseline process exited non-zero: model='{model_name}', dataset='{dataset_key}', code={p.exitcode}")

        time.sleep(2)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
