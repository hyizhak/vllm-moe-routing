import argparse
import json
import os
import signal
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from utils.laser_common import (
    MODEL_ROUTING_CONFIGS,
    build_server_laser_config,
    resolve_benchmark_dataset,
    sanitize_tag,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RUN_SWEEP_SCRIPT = SCRIPT_DIR / "run_sweep.py"
SUMMARY_SCRIPT = SCRIPT_DIR / "summarize_laser_wins.py"
DEFAULT_CONFIG_TEMPLATE = SCRIPT_DIR / "combos.yaml"

DEFAULT_WORKLOAD = {
    "input_output": [[256, 256]],
    "concurrency_prompts": [[512, 512]],
    "arrival_rate": [32, 64, 128, 256, 512],
    "warmup_prompts": 256,
    "request_duration": 120,
}

ALL2ALL_BACKEND_CHOICES = (
    "naive",
    "pplx",
    "deepep_high_throughput",
    "deepep_low_latency",
    "allgather_reducescatter",
    "flashinfer_all2allv",
)

ALL2ALL_BACKEND_LABELS = {
    "allgather_reducescatter": "agrs",
    "deepep_high_throughput": "deepep-ht",
    "deepep_low_latency": "deepep-ll",
    "flashinfer_all2allv": "flashinfer-a2av",
}

CUDAGRAPH_MODE_CHOICES = (
    "none",
    "piecewise",
    "full",
    "full_decode_only",
    "full_and_piecewise",
)

# Total expert counts (not the LASER-shortlisted max_candidates) for models
# covered by the all-expert local-routing oracle, i.e.
# oracle_laser_config("local", num_experts) in
# experiments/run_oracle_moe_experiments.py. Verified against each model's
# HF config.json (num_local_experts / n_routed_experts / num_experts).
ORACLE_NUM_EXPERTS = {
    "mixtral": 8,
    "deepseek": 64,
    "qwen": 128,
}


def parse_int_pair(text: str) -> list[int]:
    for sep in ("x", ",", ":"):
        if sep in text:
            left, right = text.split(sep, 1)
            return [int(left), int(right)]
    raise argparse.ArgumentTypeError(
        f"Expected a pair like 256x256, 512,512, or 512:512; got {text!r}"
    )


def parse_int_items(items: list[str] | None) -> list[int] | None:
    if items is None:
        return None
    values: list[int] = []
    for item in items:
        for part in item.split(","):
            part = part.strip()
            if part:
                values.append(int(part))
    return values


def parse_float_items(items: list[str] | None) -> list[float] | None:
    if items is None:
        return None
    values: list[float] = []
    for item in items:
        for part in item.split(","):
            part = part.strip()
            if part:
                values.append(float(part))
    return values


def apply_oracle_overrides(args: argparse.Namespace) -> None:
    """Force args onto the all-expert local-routing oracle upper bound.

    Mirrors oracle_laser_config("local", num_experts) in
    experiments/run_oracle_moe_experiments.py: every expert is a candidate
    and every candidate is chosen, so the kernel always routes each token to
    its single most-local expert.
    """
    if not args.local:
        return
    if args.model not in ORACLE_NUM_EXPERTS:
        raise ValueError(
            "--local requires --model to be one of: "
            f"{', '.join(sorted(ORACLE_NUM_EXPERTS))} (the models defined in "
            f"experiments/run_oracle_moe_experiments.py); got {args.model!r}."
        )

    conflicting = [
        flag
        for flag, is_overridden in (
            ("--mode", args.mode != "comm-only"),
            ("--epsilon-high", args.epsilon_high != 1.0),
            ("--t-fix", args.t_fix != 0.3),
            ("--locality-bias", args.locality_bias != 5.0),
            ("--max-candidates", args.max_candidates is not None),
            ("--m-values", args.m_values is not None),
        )
        if is_overridden
    ]
    if conflicting:
        raise ValueError(
            "--local already sets " + ", ".join(conflicting) + " to "
            "reproduce the all-expert local oracle; remove them or drop "
            "--local."
        )

    num_experts = ORACLE_NUM_EXPERTS[args.model]
    args.mode = "comm-only"
    args.epsilon_high = 1.0
    args.t_fix = 0.0
    args.locality_bias = 5.0
    args.max_candidates = num_experts
    args.m_values = [num_experts]
    print(
        f"[local] all-expert oracle upper bound for {args.model}: "
        f"max_candidates=m_choices={num_experts}, mode=comm-only, "
        "epsilon_high=1.0, t_fix=0.0, locality_bias=5.0",
        flush=True,
    )


def load_template(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Config template does not exist: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_model(args: argparse.Namespace) -> tuple[str, str, int, list[int], str]:
    model_cfg = MODEL_ROUTING_CONFIGS.get(args.model)

    if model_cfg is None:
        model_path = args.model_path or args.model
        model_tag = sanitize_tag(args.model_tag or Path(args.model).name)
        if args.max_candidates is None:
            raise ValueError(
                "--max-candidates is required when --model is not one of: "
                f"{', '.join(sorted(MODEL_ROUTING_CONFIGS))}"
            )
        if not args.m_values:
            raise ValueError(
                "--m-values is required when --model is not one of: "
                f"{', '.join(sorted(MODEL_ROUTING_CONFIGS))}"
            )
        max_candidates = args.max_candidates
        m_values = args.m_values
    else:
        model_path = args.model_path or model_cfg["model_path"]
        model_tag = sanitize_tag(args.model_tag or args.model)
        max_candidates = (
            args.max_candidates
            or model_cfg["laser_common_params"]["max_candidates"]
        )
        m_values = args.m_values or model_cfg["candidate_m_values"]

    served_model_name = args.served_model_name or model_path
    return model_path, served_model_name, max_candidates, m_values, model_tag


def resolve_dataset(args: argparse.Namespace) -> list[str]:
    dataset_entry = resolve_benchmark_dataset(args.dataset, args.dataset_path)
    if args.dataset == "imbalanced-random" and args.imbalance is not None:
        dataset_entry = [dataset_entry[0], dataset_entry[1], args.imbalance]
    return dataset_entry


def parallelism_label(args: argparse.Namespace) -> str:
    if args.parallelism_label:
        return args.parallelism_label
    if args.enable_expert_parallel and args.data_parallel_size > 1:
        label = f"dpep{args.data_parallel_size}"
        all2all_backend = selected_all2all_backend(args)
        if all2all_backend:
            backend_label = ALL2ALL_BACKEND_LABELS.get(
                all2all_backend,
                sanitize_tag(all2all_backend),
            )
            label = f"{label}-{backend_label}"
        return label
    if args.tensor_parallel_size > 1:
        return f"tp{args.tensor_parallel_size}"
    return "single"


def serve_extra_all2all_backend(args: argparse.Namespace) -> str | None:
    extra_args = args.serve_extra_args or []
    for idx, arg in enumerate(extra_args):
        if arg == "--all2all-backend":
            return extra_args[idx + 1] if idx + 1 < len(extra_args) else ""
        if arg.startswith("--all2all-backend="):
            return arg.split("=", 1)[1]
    return None


def selected_all2all_backend(args: argparse.Namespace) -> str | None:
    return serve_extra_all2all_backend(args) or args.all2all_backend


def serve_extra_has_cudagraph_mode(args: argparse.Namespace) -> bool:
    extra_args = args.serve_extra_args or []
    return any(arg.startswith("-O.cudagraph_mode") for arg in extra_args)


def variant_tag(args: argparse.Namespace, max_candidates: int, m_choices: int) -> str:
    if args.mode == "comm-only":
        return f"laser-comm-only-{max_candidates}-{m_choices}"
    if args.mode == "comm":
        return f"laser-comm-{max_candidates}-{m_choices}"
    if args.mode == "ema-load":
        return f"laser-ema-load-{max_candidates}-{m_choices}"
    if args.mode == "post-balance-only":
        return f"laser-post-balance-only-{max_candidates}-{m_choices}"
    return f"laser-{max_candidates}-{m_choices}"


def make_run_sweep_config(
    template: dict[str, Any],
    served_model_name: str,
    tokenizer: str,
    base_url: str,
    dataset_entry: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    cfg = dict(template)
    cfg["model"] = served_model_name
    cfg["base_url"] = base_url.rstrip("/")
    cfg["tokenizer"] = tokenizer
    cfg["datasets"] = [dataset_entry]

    for key, value in DEFAULT_WORKLOAD.items():
        cfg.setdefault(key, value)

    if args.input_output:
        cfg["input_output"] = args.input_output
    if args.concurrency_prompts:
        cfg["concurrency_prompts"] = args.concurrency_prompts
    if args.arrival_rates:
        cfg["arrival_rate"] = args.arrival_rates
    if args.warmup_prompts is not None:
        cfg["warmup_prompts"] = args.warmup_prompts
    if args.request_duration is not None:
        cfg["request_duration"] = args.request_duration
    if args.dataset == "imbalanced-random":
        benchmark_extra_args = [
            "--imbalance-skew-phase",
            args.imbalance_skew_phase,
        ]
        benchmark_extra_args.append(
            "--imbalance-direct-token-ids"
            if args.imbalance_direct_token_ids
            else "--no-imbalance-direct-token-ids"
        )
        if args.imbalance_hot_token_id is not None:
            benchmark_extra_args += [
                "--imbalance-hot-token-id",
                str(args.imbalance_hot_token_id),
            ]
        cfg["benchmark_extra_args"] = benchmark_extra_args

    return cfg


def build_server_cmd(
    args: argparse.Namespace,
    model_path: str,
    served_model_name: str,
    laser_config: dict[str, Any] | None,
) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        str(args.port),
        "--data-parallel-size",
        str(args.data_parallel_size),
    ]
    if laser_config is not None:
        additional_config = json.dumps({"laser_configs": laser_config})
        cmd += ["--additional-config", additional_config]

    if args.host:
        cmd += ["--host", args.host]
    if args.tensor_parallel_size != 1:
        cmd += ["--tensor-parallel-size", str(args.tensor_parallel_size)]
    if args.disable_prefix_caching:
        cmd.append("--no-enable-prefix-caching")
    if args.enable_expert_parallel:
        cmd.append("--enable-expert-parallel")
        if args.all2all_backend and serve_extra_all2all_backend(args) is None:
            cmd += ["--all2all-backend", args.all2all_backend]
    if args.cudagraph_mode and not serve_extra_has_cudagraph_mode(args):
        cmd.append(f"-O.cudagraph_mode={args.cudagraph_mode.upper()}")
    if args.served_model_name:
        cmd += ["--served-model-name", served_model_name]
    if args.model == "deepseek" or "deepseek-moe" in model_path:
        cmd.append("--trust-remote-code")
    if args.model == "llama4" or "Llama-4" in model_path:
        cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0})]
    if args.serve_extra_args:
        cmd += args.serve_extra_args

    return cmd


def wait_for_server(
    base_url: str,
    proc: subprocess.Popen,
    timeout_s: int,
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    models_url = f"{base_url.rstrip('/')}/v1/models"

    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited early with code {proc.returncode}. "
                f"See {log_path}"
            )

        for url in (health_url, models_url):
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    if 200 <= response.status < 500:
                        return
            except (urllib.error.URLError, TimeoutError):
                pass

        time.sleep(5)

    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for vLLM server at {base_url}. "
        f"See {log_path}"
    )


def start_server(
    args: argparse.Namespace,
    model_path: str,
    served_model_name: str,
    laser_config: dict[str, Any] | None,
    log_path: Path,
) -> tuple[subprocess.Popen, Any]:
    cmd = build_server_cmd(args, model_path, served_model_name, laser_config)
    log_f = log_path.open("w", encoding="utf-8")
    print(f"Starting server: {shlex.join(cmd)}")
    print(f"Server log: {log_path}")
    env = None
    if args.moe_timing_file:
        env = dict(os.environ)
        env["VLLM_MOE_PHASE_TIMING"] = "1"
        # One stem per server launch (derived from its log name), or a
        # multi-setting sweep would overwrite the previous run's jsonl.
        timing_stem = f"{args.moe_timing_file}.{log_path.stem}"
        env["VLLM_MOE_PHASE_TIMING_FILE"] = timing_stem
        print(f"MoE phase timing enabled: {timing_stem}.rank*.jsonl")
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=env,
    )
    return proc, log_f


def stop_server(proc: subprocess.Popen, log_f: Any, timeout_s: int = 60) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    log_f.close()


def run_sweep(config_path: Path, result_dir: Path) -> None:
    cmd = [
        sys.executable,
        RUN_SWEEP_SCRIPT.name,
        "--config",
        str(config_path),
        "--result-dir",
        str(result_dir),
    ]
    print(f"Running sweep: {shlex.join(cmd)}")
    subprocess.run(cmd, cwd=SCRIPT_DIR, check=True)


def run_win_summary(
    args: argparse.Namespace,
    *,
    model_tag: str,
    max_candidates: int,
    m_values: list[int],
) -> None:
    if not args.include_vanilla:
        print("Skipping LASER win summary because --include-vanilla is disabled.")
        return

    summary_mode = "laser" if args.mode == "load" else args.mode
    cmd = [
        sys.executable,
        SUMMARY_SCRIPT.name,
        "--model",
        args.model,
        "--model-tag",
        model_tag,
        "--result-root",
        str(args.result_root),
        "--parallelism-label",
        parallelism_label(args),
        "--mode",
        summary_mode,
        "--max-candidates",
        str(max_candidates),
        "--m-values",
        ",".join(str(value) for value in m_values),
        "--dataset",
        args.dataset,
        "--output-dir",
        str(args.result_root / "summaries"),
        "--output-prefix",
        (
            f"{model_tag}_{parallelism_label(args)}_"
            f"{summary_mode}_{args.dataset}_median"
        ),
    ]
    print(f"Summarizing LASER wins: {shlex.join(cmd)}")
    subprocess.run(cmd, cwd=SCRIPT_DIR, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Start vLLM for a vanilla baseline and each LASER m_choices value, "
            "then run experiments/run_sweep.py against the requested model and dataset."
        )
    )
    parser.add_argument("--model", required=True, help="Model alias or HF model id.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Override the HF/local model path used by vllm serve.",
    )
    parser.add_argument(
        "--model-tag",
        default=None,
        help="Short tag used in result directory names. Defaults to the model alias.",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional OpenAI served model name. Also passed to vllm serve.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help=(
            "Dataset alias/name. Known aliases: gsm8k, humaneval, random. "
            "HF ids like openai/gsm8k are treated as --dataset hf."
        ),
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument(
        "--imbalance",
        type=float,
        default=None,
        help=(
            "Token hotness fraction for --dataset imbalanced-random. "
            "Defaults to run_sweep.py's imbalanced-random default when omitted."
        ),
    )
    parser.add_argument(
        "--imbalance-hot-token-id",
        type=int,
        default=None,
        help="Model-calibrated token id used by the imbalanced serving workload.",
    )
    parser.add_argument(
        "--imbalance-skew-phase",
        choices=["prefill", "decode", "both"],
        default="prefill",
        help="Apply imbalanced-random skew during prefill, decode, or both.",
    )
    parser.add_argument(
        "--imbalance-direct-token-ids",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send exact token-id prompts instead of round-tripped text.",
    )
    parser.add_argument("--m-values", nargs="+", default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument(
        "--mode",
        choices=[
            "load",
            "comm",
            "comm-only",
            "ema-load",
            "post-balance-only",
            "post-balancing-only",
        ],
        default="comm-only",
        help=(
            "LASER routing mode for additional_config. Use ema-load for "
            "pure cross-step EMA load balancing with no chunked dynamic load, "
            "or post-balance-only for plain top-k assignment followed by "
            "post-balancing within the LASER candidate pool."
        ),
    )
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--locality-bias", type=float, default=5.0)
    parser.add_argument(
        "--laser-chunk-size",
        type=int,
        default=None,
        help=(
            "Optional LASER chunk_size override for serving additional_config. "
            "Defaults to the router/model default when omitted."
        ),
    )
    parser.add_argument(
        "--load-decay",
        type=float,
        default=None,
        help=(
            "Optional LASER load_decay override. Applies to ema-load and "
            "other EMA-enabled modes; default comes from LaserConfig."
        ),
    )
    parser.add_argument(
        "--post-balance-capacity-factor",
        type=float,
        default=None,
        help=(
            "Optional post-balance capacity factor override. Applies only to "
            "post-balance-only mode; default comes from LaserConfig."
        ),
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help=(
            "Force the all-expert local-routing oracle upper bound: "
            "mode=comm-only, epsilon-high=1.0, t-fix=0.0, locality-bias=5.0, "
            "max-candidates=m-values=the model's total expert count (every "
            "expert is a candidate and every candidate is chosen, so the "
            "kernel always routes to the single most-local expert). Mirrors "
            "oracle_laser_config('local', ...) in "
            "experiments/run_oracle_moe_experiments.py. Requires --model in "
            f"{{{', '.join(sorted(ORACLE_NUM_EXPERTS))}}}; cannot be combined "
            "with explicit --mode/--epsilon-high/--t-fix/--locality-bias/"
            "--max-candidates/--m-values."
        ),
    )
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--all2all-backend",
        choices=ALL2ALL_BACKEND_CHOICES,
        default="deepep_low_latency",
        help=(
            "MoE all-to-all backend passed to vLLM serve when expert "
            "parallelism is enabled. Defaults to deepep_low_latency for "
            "LASER sweeps."
        ),
    )
    parser.add_argument(
        "--enable-expert-parallel",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--disable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--cudagraph-mode",
        choices=CUDAGRAPH_MODE_CHOICES,
        default=None,
        help=(
            "Override vLLM compilation_config.cudagraph_mode, for example "
            "'piecewise' to skip full decode CUDA graph capture."
        ),
    )
    parser.add_argument(
        "--moe-timing-file",
        default=None,
        help=(
            "Enable MoE phase timing (VLLM_MOE_PHASE_TIMING=1) and write "
            "per-rank jsonl logs to this path stem. Full dispatch/compute/"
            "combine coverage needs --cudagraph-mode none; analyze with "
            "experiments/analyze_time_breakdown.py."
        ),
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer used by run_sweep/benchmark_serving. Defaults to the served model path.",
    )
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--sleep-after-stop", type=int, default=15)
    parser.add_argument(
        "--config-template",
        type=Path,
        default=DEFAULT_CONFIG_TEMPLATE,
        help="Template for run_sweep workload settings. Use --no-config-template to ignore it.",
    )
    parser.add_argument(
        "--no-config-template",
        action="store_true",
        help="Use built-in default workload instead of reading experiments/combos.yaml.",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=SCRIPT_DIR / "new-results",
        help="Root directory for per-m result directories.",
    )
    parser.add_argument("--parallelism-label", default=None)
    parser.add_argument("--input-output", type=parse_int_pair, action="append")
    parser.add_argument("--concurrency-prompts", type=parse_int_pair, action="append")
    parser.add_argument("--arrival-rates", nargs="+", default=None)
    parser.add_argument(
        "--warmup-prompts",
        type=int,
        default=None,
        help="Warmup requests before each measured run. Defaults to the template or 256.",
    )
    parser.add_argument(
        "--request-duration",
        type=float,
        default=None,
        help="Measured duration in seconds for each finite-QPS run. Defaults to the template or 120.",
    )
    parser.add_argument(
        "--include-vanilla",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Also run a vanilla/top-k baseline with no LASER additional_config. "
            "Enabled by default."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help=(
            "Number of measured sweep repetitions per server setting. "
            "When greater than 1, results are written to repeat-N "
            "subdirectories under each variant result directory."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print generated commands/configs without starting servers.",
    )
    parser.add_argument(
        "--summarize-wins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After measured runs, write relative LASER-vs-vanilla "
            "serving summaries under RESULT_ROOT/summaries. Enabled by default."
        ),
    )
    parser.add_argument(
        "--serve-extra-args",
        nargs=argparse.REMAINDER,
        help="Extra args appended to vllm serve. Put this option last.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "post-balancing-only":
        args.mode = "post-balance-only"
    args.m_values = parse_int_items(args.m_values)
    args.arrival_rates = parse_float_items(args.arrival_rates)
    apply_oracle_overrides(args)
    if args.cudagraph_mode and serve_extra_has_cudagraph_mode(args):
        raise ValueError(
            "Set CUDA graph mode with either --cudagraph-mode or "
            "--serve-extra-args -O.cudagraph_mode=..., not both."
        )
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.laser_chunk_size is not None and args.laser_chunk_size <= 0:
        raise ValueError("--laser-chunk-size must be positive")
    if args.load_decay is not None and not 0.0 <= args.load_decay < 1.0:
        raise ValueError("--load-decay must be in [0, 1)")
    if args.imbalance is not None and not 0.0 <= args.imbalance <= 1.0:
        raise ValueError("--imbalance must be in [0, 1]")
    if args.warmup_prompts is not None and args.warmup_prompts < 0:
        raise ValueError("--warmup-prompts must be non-negative")
    if args.request_duration is not None and args.request_duration <= 0:
        args.request_duration = None
    if args.base_url is None:
        args.base_url = f"http://localhost:{args.port}"

    model_path, served_model_name, max_candidates, m_values, model_tag = resolve_model(args)
    dataset_entry = resolve_dataset(args)
    tokenizer = args.tokenizer or model_path
    template_path = None if args.no_config_template else args.config_template
    template = load_template(template_path)
    result_root = args.result_root.resolve()
    args.result_root = result_root
    result_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="run-m-sweep-") as tmpdir:
        tmpdir_path = Path(tmpdir)

        def run_setting(
            setting_label: str,
            result_dir: Path,
            cfg_stem: str,
            laser_config: dict[str, Any] | None,
        ) -> None:
            result_dir.mkdir(parents=True, exist_ok=True)

            cfg = make_run_sweep_config(
                template,
                served_model_name,
                tokenizer,
                args.base_url,
                dataset_entry,
                args,
            )
            cfg_path = tmpdir_path / f"{cfg_stem}.yaml"
            with cfg_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            server_log = result_dir / "server.log"

            if args.dry_run:
                print(f"\n[{setting_label}] result_dir={result_dir}")
                print(
                    "server_cmd: "
                    + shlex.join(
                        build_server_cmd(
                            args,
                            model_path,
                            served_model_name,
                            laser_config,
                        )
                    )
                )
                print(yaml.safe_dump(cfg, sort_keys=False).strip())
                if laser_config is None:
                    print("additional_config: <none>")
                else:
                    print(json.dumps({"laser_configs": laser_config}, indent=2))
                if args.repeats > 1:
                    for repeat_idx in range(1, args.repeats + 1):
                        print(f"repeat_result_dir: {result_dir / f'repeat-{repeat_idx}'}")
                return

            proc, log_f = start_server(
                args,
                model_path,
                served_model_name,
                laser_config,
                server_log,
            )
            try:
                wait_for_server(args.base_url, proc, args.startup_timeout, server_log)
                for repeat_idx in range(1, args.repeats + 1):
                    repeat_result_dir = (
                        result_dir
                        if args.repeats == 1
                        else result_dir / f"repeat-{repeat_idx}"
                    )
                    print(
                        f"[{setting_label}] repeat {repeat_idx}/{args.repeats}: "
                        f"{repeat_result_dir}"
                    )
                    run_sweep(cfg_path, repeat_result_dir)
            finally:
                stop_server(proc, log_f)
                time.sleep(args.sleep_after_stop)

        if args.include_vanilla:
            vanilla_result_dir = result_root / (
                f"{model_tag}-{parallelism_label(args)}-results"
            )
            run_setting(
                setting_label="vanilla",
                result_dir=vanilla_result_dir,
                cfg_stem="combos_vanilla",
                laser_config=None,
            )

        for m_choices in m_values:
            run_tag = variant_tag(args, max_candidates, m_choices)
            result_dir = result_root / (
                f"{model_tag}-{run_tag}-{parallelism_label(args)}-results"
            )
            laser_config = build_server_laser_config(
                max_candidates=max_candidates,
                m_choices=m_choices,
                epsilon_high=args.epsilon_high,
                t_fix=args.t_fix,
                mode=args.mode,
                locality_bias=args.locality_bias,
                chunk_size=args.laser_chunk_size,
                load_decay=args.load_decay,
                post_balance_capacity_factor=args.post_balance_capacity_factor,
            )
            run_setting(
                setting_label=f"m={m_choices}",
                result_dir=result_dir,
                cfg_stem=f"combos_m{m_choices}",
                laser_config=laser_config,
            )

        if args.summarize_wins and not args.dry_run:
            run_win_summary(
                args,
                model_tag=model_tag,
                max_candidates=max_candidates,
                m_values=m_values,
            )


if __name__ == "__main__":
    main()
