import argparse
import gc
import json
import os
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path
from queue import Empty
from typing import Any

from vllm import LLM, SamplingParams
from vllm.utils.network_utils import get_open_port
from datasets import load_dataset
from utils.dataset_utils import format_gsm8k_prompt, format_mcq_prompt, format_humaneval_prompt, maybe_oversample_requests
from utils.laser_common import (
    DATASET_SPECS,
    MODEL_ROUTING_CONFIGS as MODEL_CONFIGS,
    build_generation_laser_config as build_laser_config,
    select_model_config,
    threshold_tag,
)

# ================= Global Configuration =================

MAX_NUM_PROMPTS = int(os.environ.get("VLLM_LASER_MAX_NUM_PROMPTS", "1000"))
MAX_OUTPUT_TOKENS = int(
    os.environ.get("VLLM_LASER_MAX_OUTPUT_TOKENS", "256")
)
TENSOR_PARALLEL_SIZE = 1
DEFAULT_ALL2ALL_BACKEND = "allgather_reducescatter"

# Keep exploratory trace-only workloads local to this driver.  The shared
# DATASET_CHOICES list is also consumed by paper plotting scripts that expect a
# complete result matrix for every entry, which is not true while these newer
# workloads are being captured.
TRACE_DATASET_SPECS = {
    **DATASET_SPECS,
    "math500": {
        "name": "HuggingFaceH4/MATH-500",
        "config": None,
        "split": "test",
        "kind": "math",
    },
    "sharegpt": {
        "name": "liyucheng/sharegpt-500",
        "config": None,
        "split": "train",
        "kind": "sharegpt",
    },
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
    spec = TRACE_DATASET_SPECS[dataset_key]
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
        elif kind == "math":
            prompts.append(format_gsm8k_prompt(entry["problem"]))
        elif kind == "code":
            prompt = entry["prompt"]
            prompts.append(format_humaneval_prompt(prompt))
        elif kind == "sharegpt":
            turns = []
            for turn in entry.get("chat", []):
                if isinstance(turn, dict):
                    role = turn.get("from") or turn.get("role") or "user"
                    text = turn.get("value") or turn.get("content") or ""
                elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
                    role, text = turn[0], turn[1]
                else:
                    continue
                role = (
                    "User"
                    if str(role).lower() in {"human", "user"}
                    else "Assistant"
                )
                text = str(text).strip()
                if text:
                    turns.append(f"{role}: {text}")
            if turns:
                prompts.append("\n\n".join(turns) + "\n\nAssistant:")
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
        "max_model_len": 4096,
    }
    if "Llama-4" in model_cfg["model_path"]:
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
    if "deepseek" in model_cfg["model_path"]:
        llm_kwargs["trust_remote_code"] = True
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
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    profile_generation = os.environ.get("VLLM_MOE_NSYS_PROFILE") == "1"
    if profile_generation:
        profile_start = time.perf_counter()
        llm.start_profile()
        print(
            f"DP rank {dp_rank}/{dp_size} profiler start API: "
            f"{(time.perf_counter() - profile_start) * 1000:.3f} ms"
        )
    try:
        outputs = llm.generate(rank_prompts, sampling_params)
    finally:
        if profile_generation:
            profile_stop = time.perf_counter()
            llm.stop_profile()
            print(
                f"DP rank {dp_rank}/{dp_size} profiler stop API: "
                f"{(time.perf_counter() - profile_stop) * 1000:.3f} ms"
            )
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    # Shut the engine down promptly before the next isolated experiment.
    del llm
    gc.collect()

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
                          ema_load: bool = False,
                          locality_bias: float = 5.0,
                          load_decay: float | None = None,
                          data_parallel_size: int = 1,
                          enable_expert_parallel: bool = False,
                          all2all_backend: str | None = None,
                          nsys_profile: bool = True,
                          legacy_padded_logging: bool = False,
                          log_dir: str = "balancing_log",
                          t_fix: float | None = None) -> None:
    if pure_topk:
        mode_str = "TOPK (epsilon_high=0)"
    elif ema_load:
        mode_str = f"LASER-EMA-LOAD (m_choices={m_choices})"
    elif comm_cost_only:
        mode_str = f"LASER-COMM-ONLY (m_choices={m_choices})"
    elif enable_comm:
        mode_str = f"LASER-COMM (m_choices={m_choices})"
    else:
        mode_str = f"LASER (m_choices={m_choices})"
    if t_fix is not None and not pure_topk:
        mode_str += f", t_fix={t_fix:g}"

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
    os.makedirs(log_dir, exist_ok=True)

    if legacy_padded_logging:
        os.environ["VLLM_LASER_LEGACY_PADDED_LOGGING"] = "1"
    else:
        os.environ.pop("VLLM_LASER_LEGACY_PADDED_LOGGING", None)

    laser_config = build_laser_config(
        model_cfg,
        m_choices,
        pure_topk=pure_topk,
        enable_comm=enable_comm,
        comm_cost_only=comm_cost_only,
        locality_bias=locality_bias,
        ema_load=ema_load,
        load_decay=load_decay,
    )
    if t_fix is not None:
        for stage in ("early", "middle", "final"):
            laser_config[stage]["t_fix"] = t_fix
    additional_config = dict(model_cfg.get("additional_config_base", {}))
    t_fix_suffix = (
        f"-tfix-{threshold_tag(t_fix)}"
        if t_fix is not None and not pure_topk
        else ""
    )

    if pure_topk:
        log_filename = f"{model_name}-{dataset_key}-topk_moe_chunked_log.jsonl"
    elif ema_load:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-ema-load-"
            f"{laser_config['max_candidates']}-{m_choices}{t_fix_suffix}"
            "_moe_chunked_log.jsonl"
        )
    elif comm_cost_only:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-comm-only-"
            f"{laser_config['max_candidates']}-{m_choices}{t_fix_suffix}"
            "_moe_chunked_log.jsonl"
        )
    elif enable_comm:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-comm-"
            f"{laser_config['max_candidates']}-{m_choices}{t_fix_suffix}"
            "_moe_chunked_log.jsonl"
        )
    else:
        log_filename = (
            f"{model_name}-{dataset_key}-laser-"
            f"{laser_config['max_candidates']}-{m_choices}{t_fix_suffix}"
            "_moe_chunked_log.jsonl"
        )

    additional_config.update({
        "laser_configs": laser_config,
        "enable_laser_logging": True,
        "laser_log_file": os.path.join(log_dir, log_filename),
    })

    log_file = additional_config["laser_log_file"]
    if os.path.exists(log_file):
        os.remove(log_file)

    if nsys_profile:
        # These are inherited by spawned engine/DP processes. Nsight capture
        # itself is gated tightly around llm.generate in each worker.
        os.environ["VLLM_TORCH_CUDA_PROFILE"] = "1"
        os.environ["VLLM_MOE_NSYS_PROFILE"] = "1"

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


def _nsys_output_stem(args: argparse.Namespace) -> Path:
    if args.nsys_output is None:
        stem = Path(args.log_dir) / (
            f"{args.model}-{args.dataset}_moe_time_breakdown"
        )
    else:
        output = str(args.nsys_output)
        for suffix in (".nsys-rep", ".sqlite"):
            if output.endswith(suffix):
                output = output[: -len(suffix)]
                break
        stem = Path(output)
    stem.parent.mkdir(parents=True, exist_ok=True)
    return stem.resolve()


def run_under_nsys(args: argparse.Namespace) -> int:
    """Relaunch this driver under a low-overhead, capture-windowed trace."""
    stem = _nsys_output_stem(args)
    command = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--backtrace=none",
        "--cuda-event-trace=false",
        "--cuda-flush-interval=0",
        "--trace-fork-before-exec=true",
        "--cuda-graph-trace=node:host-only",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=repeat",
        "--wait=all",
        "--export=sqlite",
        "--force-overwrite=true",
        f"--output={stem}",
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--nsys-child",
    ]
    env = dict(os.environ)
    env["VLLM_TORCH_CUDA_PROFILE"] = "1"
    env["VLLM_MOE_NSYS_PROFILE"] = "1"
    env["VLLM_MOE_NSYS_CAPTURE_GRAPHS"] = "1"
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    print(f"[nsys] capturing: {' '.join(command)}", flush=True)
    capture_start_wall = time.time()
    capture_start = time.perf_counter()
    result = subprocess.run(command, env=env, check=False)
    capture_process_seconds = time.perf_counter() - capture_start
    if result.returncode != 0:
        print(f"[nsys] capture failed with exit code {result.returncode}")
        return result.returncode

    report_candidates: list[tuple[int, Path]] = []
    base_report = Path(f"{stem}.nsys-rep")
    if base_report.exists():
        report_candidates.append((0, base_report))
    prefix = f"{stem.name}."
    suffix = ".nsys-rep"
    for path in stem.parent.glob(f"{stem.name}.*.nsys-rep"):
        index = path.name[len(prefix) : -len(suffix)]
        if index.isdigit():
            report_candidates.append((int(index), path))
    report_paths = [
        path
        for _, path in sorted(report_candidates)
        if path.stat().st_mtime >= capture_start_wall - 1.0
    ]
    if not report_paths:
        print(f"[nsys] no reports were created for output stem: {stem}")
        return 1

    summary_path = Path(f"{stem}_summary.txt")
    summary_json_path = Path(f"{stem}_summary.json")
    analyzer = Path(__file__).resolve().with_name("analyze_time_breakdown.py")
    analyze_command = [
        sys.executable,
        str(analyzer),
        *(str(path) for path in report_paths),
        "--per-layer",
        "--output",
        str(summary_path),
        "--json-output",
        str(summary_json_path),
    ]
    print(f"[nsys] analyzing: {' '.join(analyze_command)}", flush=True)
    analysis_result = subprocess.run(analyze_command, check=False)

    metadata_path = Path(f"{stem}_capture_metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "reports": [str(path) for path in report_paths],
                "summary": str(summary_path),
                "summary_json": str(summary_json_path),
                "nsys_process_and_export_seconds": capture_process_seconds,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[nsys] reports: {len(report_paths)}; process/export wall time "
        f"{capture_process_seconds:.3f}s"
    )
    return analysis_result.returncode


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
        help=(
            "Which model configuration to use "
            "(e.g. 'mixtral', 'deepseek', 'qwen', 'llama4')."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[*TRACE_DATASET_SPECS, "all"],
        help=(
            "Which dataset to run: gsm8k, arc_easy, arc_challenge, mmlu, "
            "humaneval, math500, or sharegpt."
        ),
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
        "--ema-load",
        action="store_true",
        help=(
            "Use pure cross-step EMA load balancing: load_ema_only=true, "
            "single-launch routing, no comm term, no chunked dynamic load."
        ),
    )
    parser.add_argument(
        "--locality-bias",
        type=float,
        default=5.0,
        help="Remote-expert communication penalty used by comm-aware LASER.",
    )
    parser.add_argument(
        "--load-decay",
        type=float,
        default=None,
        help="Optional load_decay override for EMA-load logging.",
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
        help=(
            "vLLM MoE all-to-all backend. Defaults to "
            f"{DEFAULT_ALL2ALL_BACKEND} when expert parallelism is enabled."
        ),
    )
    parser.add_argument(
        "--no-nsys-profile",
        "--no-moe-timing",
        dest="no_nsys_profile",
        action="store_true",
        help=(
            "Disable the default capture-windowed Nsight Systems MoE time "
            "breakdown. --no-moe-timing is retained as a compatibility alias."
        ),
    )
    parser.add_argument(
        "--nsys-output",
        type=Path,
        default=None,
        help=(
            "Nsight output stem. Defaults to "
            "LOG_DIR/<model>-<dataset>_moe_time_breakdown."
        ),
    )
    parser.add_argument(
        "--nsys-child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--legacy-padded-logging",
        action="store_true",
        help=(
            "Reproduce the older RF measurement by logging the full padded "
            "routing tensor instead of scheduled active rows."
        ),
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="balancing_log",
        help="Directory for routing and optional MoE timing logs.",
    )
    parser.add_argument(
        "--skip-topk",
        action="store_true",
        help=(
            "Only run the LASER m_choices sweep. This avoids overwriting the "
            "shared top-k log file when rerunning one LASER mode."
        ),
    )
    parser.add_argument(
        "--m-values",
        type=str,
        default=None,
        help=(
            "Comma-separated m_choices values to run. Defaults to the model's "
            "configured candidate_m_values."
        ),
    )
    parser.add_argument(
        "--t-fix-values",
        type=str,
        default=None,
        help=(
            "Comma-separated t_fix values to sweep. Each value is applied to "
            "all LASER stages and included in the trace filename."
        ),
    )
    parser.add_argument(
        "--max-num-prompts",
        type=int,
        default=MAX_NUM_PROMPTS,
        help="Maximum prompts to capture (default: 1000).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_OUTPUT_TOKENS,
        help="Maximum generated tokens per prompt (default: 256).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.nsys_child and not args.no_nsys_profile:
        raise SystemExit(run_under_nsys(args))
    if args.max_num_prompts <= 0:
        raise ValueError("--max-num-prompts must be positive")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")
    # multiprocessing uses spawn below, so publish the bounded exploratory
    # capture settings before creating any child process.
    global MAX_NUM_PROMPTS, MAX_OUTPUT_TOKENS
    MAX_NUM_PROMPTS = args.max_num_prompts
    MAX_OUTPUT_TOKENS = args.max_tokens
    os.environ["VLLM_LASER_MAX_NUM_PROMPTS"] = str(MAX_NUM_PROMPTS)
    os.environ["VLLM_LASER_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
    model_name = args.model
    if args.ema_load and (args.comm or args.comm_cost_only):
        raise ValueError("--ema-load cannot be combined with --comm or --comm-cost-only")
    if args.load_decay is not None and not 0.0 <= args.load_decay < 1.0:
        raise ValueError("--load-decay must be in [0, 1)")
    t_fix_values: list[float | None] = [None]
    if args.t_fix_values is not None:
        try:
            parsed_t_fix_values = [
                float(value.strip())
                for value in args.t_fix_values.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            raise ValueError("--t-fix-values must contain numbers") from exc
        if not parsed_t_fix_values:
            raise ValueError("--t-fix-values cannot be empty")
        if any(not 0.0 <= value <= 1.0 for value in parsed_t_fix_values):
            raise ValueError("--t-fix-values entries must be in [0, 1]")
        t_fix_values = list(dict.fromkeys(parsed_t_fix_values))
    enable_comm = args.comm or args.comm_cost_only
    data_parallel_size = args.data_parallel_size
    enable_expert_parallel = args.enable_expert_parallel
    if enable_comm or args.ema_load:
        if data_parallel_size is None:
            data_parallel_size = 2
        if enable_comm and data_parallel_size < 2:
            raise ValueError(
                "Comm-aware LASER logging requires data_parallel_size >= 2 "
                "so DP+EP all-to-all locality is active."
            )
        enable_expert_parallel = True
    elif data_parallel_size is None:
        data_parallel_size = 1
    if enable_expert_parallel and args.all2all_backend is None:
        args.all2all_backend = DEFAULT_ALL2ALL_BACKEND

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
        target_datasets = list(TRACE_DATASET_SPECS.keys())
    else:
        target_datasets = [args.dataset]

    for dataset_key in target_datasets:

        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_CONFIGS.keys())}")
        if dataset_key not in TRACE_DATASET_SPECS:
            raise ValueError(
                f"Unknown dataset '{dataset_key}'. Available: "
                f"{list(TRACE_DATASET_SPECS.keys())}"
            )

        model_cfg = select_model_config(model_name, dataset_key)
        m_candidates = model_cfg["candidate_m_values"]
        if args.m_values is not None:
            m_candidates = [
                int(value.strip())
                for value in args.m_values.split(",")
                if value.strip()
            ]

        # 1) Sweep LASER configurations
        for t_fix in t_fix_values:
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
                        args.ema_load,
                        args.locality_bias,
                        args.load_decay,
                        data_parallel_size,
                        enable_expert_parallel,
                        args.all2all_backend,
                        args.nsys_child and not args.no_nsys_profile,
                        args.legacy_padded_logging,
                        args.log_dir,
                        t_fix,
                    ),
                )
                p.start()
                p.join()

                if p.exitcode != 0:
                    print(
                        "[WARN] Process exited non-zero: "
                        f"model='{model_name}', dataset='{dataset_key}', "
                        f"m_choices={m}, t_fix={t_fix}, code={p.exitcode}"
                    )

                time.sleep(2)

        # 2) Baseline experiment: pure Top-K
        if args.skip_topk:
            continue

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
                False,
                args.locality_bias,
                args.load_decay,
                data_parallel_size,
                enable_expert_parallel,
                args.all2all_backend,
                args.nsys_child and not args.no_nsys_profile,
                args.legacy_padded_logging,
                args.log_dir,
                None,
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
