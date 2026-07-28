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
    LASER_MODE_CONFIG,
    MODEL_ROUTING_CONFIGS,
    build_laser_tuner_config,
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

# LASER routing modes selectable via --mode. "comm"/"comm-only"/"load" are the
# original assignment modes; the post-balance/tuner modes layer the
# post-balancing stage (LaserConfig.post_balance/post_balance_only) or the
# online tuner on top of the comm-only single-launch fast path.
MODE_CHOICES = (
    "load",
    "comm",
    "comm-only",
    "ema-load",
    "post-balance",
    "post-balance-only",
    "post-balancing-only",
    "tuner",
)

# Modes that require the comm-only single-launch CUDA fast path (and real EP)
# for post-balancing to take effect.
POST_BALANCE_MODES = frozenset({"post-balance", "post-balance-only", "tuner"})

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


def resolve_dataset(args: argparse.Namespace) -> list:
    entry = resolve_benchmark_dataset(args.dataset, args.dataset_path)
    if entry and entry[0] == "imbalanced-random":
        # run_sweep.py reads an optional 3rd field as the imbalance fraction:
        # the share of tokens routed to a fixed hot expert set (drives MoE
        # expert-load skew). Default 1.0 when not overridden via --imbalance.
        imbalance = args.imbalance if args.imbalance is not None else 1.0
        entry = [entry[0], entry[1] if len(entry) > 1 else "", imbalance]
    return entry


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


def summary_mode(mode: str) -> str:
    """Map a --mode value to its LASER_MODE_CONFIG key (used by the win
    summary and plots). Only "load" is renamed; every other mode is its own
    key."""
    return "laser" if mode == "load" else mode


def variant_tag(args: argparse.Namespace, max_candidates: int, m_choices: int) -> str:
    folder_prefix = LASER_MODE_CONFIG[summary_mode(args.mode)]["folder_prefix"]
    return f"{folder_prefix}-{max_candidates}-{m_choices}"


def base_assignment_mode(mode: str) -> str:
    """Assignment mode handed to build_server_laser_config. Post-balancing and
    the online tuner run on the comm-only single-launch fast path, so those
    modes assemble a comm-only base (post_balance_only builds its own plain
    top-k assignment and ignores this)."""
    if mode in ("post-balance", "post-balance-only", "tuner"):
        return "comm-only"
    return mode


def build_tuner_config(args: argparse.Namespace) -> dict[str, Any]:
    """additional_config["laser_tuner"] block for --mode tuner. By default the
    tuner picks between the two post-balancing strategies (post-balance off vs.
    on at the capacity factor) on the comm-only base; --tuner-arms-json fully
    overrides the arm set."""
    strategy_arms = None
    if args.tuner_arms_json:
        strategy_arms = json.loads(args.tuner_arms_json)
        if not isinstance(strategy_arms, list) or not strategy_arms:
            raise ValueError(
                "--tuner-arms-json must be a non-empty JSON list of arm dicts"
            )
    factor = (
        args.tuner_post_balance_factor
        if args.tuner_post_balance_factor is not None
        else args.post_balance_capacity_factor
    )
    return build_laser_tuner_config(
        post_balance_factor=factor,
        interval_steps=args.tuner_interval_steps,
        warmup_steps=args.tuner_warmup_steps,
        strategy_arms=strategy_arms,
    )


def topk_m_choices(args: argparse.Namespace, m_values: list[int]) -> int:
    return args.topk_m_value if args.topk_m_value is not None else m_values[0]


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
    # Health gating (see run_sweep.HealthGate): written into the generated
    # config so the run_sweep subprocess inherits it without CLI plumbing.
    cfg["health_probe"] = bool(args.health_probe)
    cfg["health_ratio"] = args.health_ratio
    cfg["health_cooldown_s"] = args.health_cooldown
    cfg["health_max_waits"] = args.health_max_waits
    cfg["bench_retries"] = args.bench_retries

    if args.dataset == "imbalanced-random":
        benchmark_extra_args = [
            "--imbalance-skew-phase",
            args.imbalance_skew_phase,
            (
                "--imbalance-direct-token-ids"
                if args.imbalance_direct_token_ids
                else "--no-imbalance-direct-token-ids"
            ),
        ]
        if args.imbalance_hot_token_id is not None:
            benchmark_extra_args += [
                "--imbalance-hot-token-id", str(args.imbalance_hot_token_id)
            ]
        cfg["benchmark_extra_args"] = benchmark_extra_args

    return cfg


def _dp_worker_prefixes(args: argparse.Namespace) -> list[str]:
    """Launch-command prefixes, one per ADDITIONAL (headless worker) node.

    Empty for a single-node run. Each entry is a shell-quoted string (e.g. an
    ``srun`` invocation pinned to that node) that gets prepended to a headless
    ``vllm serve``.
    """
    return list(getattr(args, "dp_worker_launch_prefix", None) or [])


def multinode_dp_active(args: argparse.Namespace) -> bool:
    """True when at least one headless worker node is configured, i.e. this is
    a multi-node ``mp``-backend data-parallel launch."""
    return len(_dp_worker_prefixes(args)) > 0


def _serve_common_args(
    args: argparse.Namespace,
    model_path: str,
    served_model_name: str,
    laser_config: dict[str, Any] | None,
    tuner_config: dict[str, Any] | None,
) -> list[str]:
    """``vllm serve`` args shared by the head and every headless worker.

    Covers the model, routing/additional config, DP world size, TP, the EP /
    all2all backend, and model-specific tweaks. Node-role-specific flags
    (``--port``/``--host`` for the head vs ``--headless`` /
    ``--data-parallel-start-rank`` for a worker) are appended by the callers so
    that every rank agrees on the model and routing configuration.
    """
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--data-parallel-size",
        str(args.data_parallel_size),
    ]
    if laser_config is not None:
        additional: dict[str, Any] = {"laser_configs": laser_config}
        if tuner_config is not None:
            additional["laser_tuner"] = tuner_config
        cmd += ["--additional-config", json.dumps(additional)]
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
    return cmd


def _dp_rendezvous_args(args: argparse.Namespace) -> list[str]:
    """``--data-parallel-address`` / ``--data-parallel-rpc-port`` shared by all
    nodes in a multi-node DP launch."""
    return [
        "--data-parallel-address",
        str(args.data_parallel_address),
        "--data-parallel-rpc-port",
        str(args.data_parallel_rpc_port),
    ]


def build_server_cmd(
    args: argparse.Namespace,
    model_path: str,
    served_model_name: str,
    laser_config: dict[str, Any] | None,
    tuner_config: dict[str, Any] | None = None,
) -> list[str]:
    """Head-node ``vllm serve`` command (the process that hosts the API server).

    Single-node behaviour is unchanged. In a multi-node launch this node also
    hosts ``--data-parallel-size-local`` ranks locally and rendezvouses with
    the headless worker node(s) over ``--data-parallel-address``/rpc-port.
    """
    cmd = _serve_common_args(
        args, model_path, served_model_name, laser_config, tuner_config
    )
    cmd += ["--port", str(args.port)]
    if args.host:
        cmd += ["--host", args.host]
    if multinode_dp_active(args):
        cmd += ["--data-parallel-size-local", str(args.data_parallel_size_local)]
        cmd += _dp_rendezvous_args(args)
    if args.serve_extra_args:
        cmd += args.serve_extra_args
    return cmd


def build_worker_cmd(
    args: argparse.Namespace,
    worker_index: int,
    model_path: str,
    served_model_name: str,
    laser_config: dict[str, Any] | None,
    tuner_config: dict[str, Any] | None = None,
) -> list[str]:
    """Headless ``vllm serve`` command for one additional node.

    Prepended by that node's launcher prefix (e.g. an ``srun`` pinned to the
    node). It carries the same model / routing / EP config as the head and
    differs only in ``--headless`` and its data-parallel rank offset: worker
    ``worker_index`` (0-indexed) starts at rank
    ``(worker_index + 1) * data_parallel_size_local``.
    """
    prefix = shlex.split(_dp_worker_prefixes(args)[worker_index])
    cmd = _serve_common_args(
        args, model_path, served_model_name, laser_config, tuner_config
    )
    start_rank = (worker_index + 1) * args.data_parallel_size_local
    cmd.append("--headless")
    cmd += ["--data-parallel-size-local", str(args.data_parallel_size_local)]
    cmd += ["--data-parallel-start-rank", str(start_rank)]
    cmd += _dp_rendezvous_args(args)
    if args.serve_extra_args:
        cmd += args.serve_extra_args
    return prefix + cmd


def wait_for_server(
    base_url: str,
    proc: subprocess.Popen,
    timeout_s: int,
    log_path: Path,
    workers: list[tuple[subprocess.Popen, Any]] | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    models_url = f"{base_url.rstrip('/')}/v1/models"
    workers = workers or []

    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited early with code {proc.returncode}. "
                f"See {log_path}"
            )
        for worker_index, (worker_proc, worker_log_f) in enumerate(workers):
            if worker_proc.poll() is not None:
                worker_log = getattr(worker_log_f, "name", "<worker log>")
                raise RuntimeError(
                    f"vLLM DP worker {worker_index} exited early with code "
                    f"{worker_proc.returncode}. See {worker_log}"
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
    tuner_config: dict[str, Any] | None = None,
) -> tuple[subprocess.Popen, Any, list[tuple[subprocess.Popen, Any]]]:
    cmd = build_server_cmd(
        args, model_path, served_model_name, laser_config, tuner_config
    )
    log_f = log_path.open("w", encoding="utf-8")
    print(f"Starting server: {shlex.join(cmd)}")
    print(f"Server log: {log_path}")
    env = None
    if args.moe_timing_file:
        env = dict(os.environ)
        env["VLLM_MOE_PHASE_TIMING"] = "1"
        # One stem per server launch: use the (unique) result-dir name, not the
        # log filename -- every setting's log is named "server.log", so keying
        # on log_path.stem would collide and a multi-setting run (e.g. vanilla +
        # post-balance) would overwrite the previous setting's jsonl.
        timing_stem = f"{args.moe_timing_file}.{log_path.parent.name}"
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
    # Multi-node DP: co-launch a headless `vllm serve` on each additional node
    # (via its launch prefix, e.g. an srun step). These must be (re)started in
    # lockstep with the head because they rendezvous with this head's DP
    # coordinator; a per-M restart of the head requires a matching worker.
    workers: list[tuple[subprocess.Popen, Any]] = []
    for worker_index in range(len(_dp_worker_prefixes(args))):
        worker_cmd = build_worker_cmd(
            args,
            worker_index,
            model_path,
            served_model_name,
            laser_config,
            tuner_config,
        )
        worker_log_path = log_path.with_suffix(
            f".worker{worker_index}{log_path.suffix}"
        )
        worker_log_f = worker_log_path.open("w", encoding="utf-8")
        print(f"Starting DP worker {worker_index}: {shlex.join(worker_cmd)}")
        print(f"DP worker {worker_index} log: {worker_log_path}")
        worker_proc = subprocess.Popen(
            worker_cmd,
            cwd=REPO_ROOT,
            stdout=worker_log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=env,
        )
        workers.append((worker_proc, worker_log_f))
    return proc, log_f, workers


def stop_server(
    proc: subprocess.Popen,
    log_f: Any,
    workers: list[tuple[subprocess.Popen, Any]] | None = None,
    timeout_s: int = 60,
) -> None:
    # Signal the head first: when its DP coordinator goes away the headless
    # workers exit on their own, so this cleans up even if an srun step's own
    # teardown is slow. We still SIGTERM each worker launcher to be tidy.
    handles = [(proc, log_f)] + list(workers or [])
    for p, _ in handles:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for p, _ in handles:
        if p.poll() is None:
            try:
                p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
    for _, f in handles:
        try:
            f.close()
        except Exception:
            pass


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
    if not args.include_vanilla and not args.include_topk:
        print(
            "Skipping LASER win summary because neither --include-vanilla "
            "nor --include-topk is enabled."
        )
        return

    baseline_kind = "topk" if args.include_topk else "vanilla"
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
        "--baseline-kind",
        baseline_kind,
        "--mode",
        summary_mode(args.mode),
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
            f"{summary_mode(args.mode)}_{args.dataset}_median"
        ),
    ]
    print(f"Summarizing LASER wins: {shlex.join(cmd)}")
    subprocess.run(cmd, cwd=SCRIPT_DIR, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Start vLLM for optional vanilla/TOPK baselines and each LASER "
            "m_choices value, then run experiments/run_sweep.py against the "
            "requested model and dataset."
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
            "Dataset alias/name. Known aliases: gsm8k, humaneval, random, "
            "imbalanced-random. HF ids like openai/gsm8k are treated as "
            "--dataset hf."
        ),
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument(
        "--imbalance",
        type=float,
        default=1.0,
        help=(
            "Imbalance fraction in [0, 1] for --dataset imbalanced-random: "
            "share of tokens routed to a fixed hot expert set. Ignored for "
            "other datasets. Default: 0.95."
        ),
    )
    parser.add_argument(
        "--imbalance-hot-token-id",
        type=int,
        default=16756,
        help="Model-calibrated token id used by the imbalanced serving workload.",
    )
    parser.add_argument(
        "--imbalance-skew-phase",
        choices=["prefill", "decode", "both"],
        default="both",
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
        choices=list(MODE_CHOICES),
        default="comm-only",
        help=(
            "LASER routing mode for additional_config. load/comm/comm-only are "
            "the assignment modes; post-balance adds the hard EP-rank rebalance "
            "on the comm-only fast path; post-balance-only is plain top-k then "
            "rebalance; ema-load uses cross-step EMA load balancing; tuner runs "
            "the online tuner over post-balance on/off on "
            "a comm-only base. Default matches comm-only runs."
        ),
    )
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--locality-bias", type=float, default=5.0)
    parser.add_argument(
        "--comm-hierarchical",
        action="store_true",
        help=(
            "Use a node-aware 3-tier comm cost "
            "(local<intra-node<inter-node) instead of the default binary "
            "local/remote cost, so routing avoids the cross-node RDMA hop. "
            "Applies to comm-only and post-balance (not post-balance-only)."
        ),
    )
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
        help="Optional LASER load_decay override for EMA-enabled modes.",
    )
    parser.add_argument(
        "--post-balance-capacity-factor",
        type=float,
        default=1.1,
        help=(
            "Capacity multiple of mean per-rank load above which a rank sheds "
            "excess tokens. Used by --mode post-balance/post-balance-only and "
            "as the default post-balance-on capacity for --mode tuner. "
            "Must be >= 1.0."
        ),
    )
    parser.add_argument(
        "--tuner-post-balance-factor",
        type=float,
        default=None,
        help=(
            "Capacity factor for the tuner's post-balance-ON arm (--mode "
            "tuner). Defaults to --post-balance-capacity-factor. Must be >= 1.0."
        ),
    )
    parser.add_argument(
        "--tuner-interval-steps",
        type=int,
        default=64,
        help="Engine steps the online tuner holds each arm fixed (--mode tuner).",
    )
    parser.add_argument(
        "--tuner-warmup-steps",
        type=int,
        default=128,
        help=(
            "Engine steps before the online tuner starts recording rewards "
            "(--mode tuner)."
        ),
    )
    parser.add_argument(
        "--tuner-arms-json",
        type=str,
        default=None,
        help=(
            "Optional JSON list of strategy arms overriding the default "
            "post-balance off/on pair for --mode tuner, e.g. "
            '\'[{"ema_lambda": 0.0}, {"ema_lambda": 0.0, '
            '"post_balance_factor": 1.25}]\'.'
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
        "--data-parallel-size-local",
        type=int,
        default=None,
        help=(
            "Data-parallel ranks to run on the head (API-server) node in a "
            "multi-node mp DP launch. Requires --dp-worker-launch-prefix; "
            "leave unset for single-node runs."
        ),
    )
    parser.add_argument(
        "--data-parallel-address",
        default=None,
        help=(
            "Head-node IP used as the multi-node DP rendezvous address "
            "(--data-parallel-address on every node)."
        ),
    )
    parser.add_argument(
        "--data-parallel-rpc-port",
        type=int,
        default=None,
        help="RPC port for the multi-node DP rendezvous (reachable by all nodes).",
    )
    parser.add_argument(
        "--dp-worker-launch-prefix",
        action="append",
        default=None,
        metavar="PREFIX",
        help=(
            "One per ADDITIONAL (headless) node: a shell-quoted command prefix "
            "(e.g. an `srun` invocation pinned to that node) prepended to a "
            "headless `vllm serve` for that node's DP ranks. Repeat for >2 "
            "nodes. Presence enables multi-node mp data parallel; worker N "
            "(0-indexed) gets data-parallel-start-rank "
            "(N+1)*data_parallel_size_local."
        ),
    )
    parser.add_argument(
        "--all2all-backend",
        choices=ALL2ALL_BACKEND_CHOICES,
        default="deepep_high_throughput",
        help=(
            "MoE all-to-all backend passed to vLLM serve when expert "
            "parallelism is enabled. Defaults to deepep_high_throughput for "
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
    parser.add_argument(
        "--health-probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Have run_sweep probe single-request decode TPOT before/after "
            "each benchmark to detect intermittent node slowdowns (delays "
            "benches while degraded; flags + retries contaminated results)."
        ),
    )
    parser.add_argument(
        "--health-ratio",
        type=float,
        default=1.5,
        help="Probe TPOT above ratio * best-seen counts as degraded.",
    )
    parser.add_argument(
        "--health-cooldown",
        type=float,
        default=45.0,
        help="Seconds between probes while the node is degraded.",
    )
    parser.add_argument(
        "--health-max-waits",
        type=int,
        default=8,
        help="Max cooldown waits before benchmarking anyway (still flagged).",
    )
    parser.add_argument(
        "--bench-retries",
        type=int,
        default=1,
        help="Re-run a contaminated benchmark up to N times.",
    )
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument(
        "--server-launch-retries",
        type=int,
        default=1,
        help=(
            "Relaunch the vLLM server this many times if it exits before "
            "becoming healthy. DP+EP deepep_low_latency startups can crash "
            "on a cold torch-compile cache (DeepEP LL kernel race during "
            "cudagraph capture warmups); the retry runs with a warm cache."
        ),
    )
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
        help="Measured duration in seconds for each finite-QPS run. Defaults to the template or 60.",
    )
    parser.add_argument(
        "--include-vanilla",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Also run a vanilla baseline with no LASER additional_config. "
            "Enabled by default."
        ),
    )
    parser.add_argument(
        "--include-topk",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Also run one TOPK baseline through the LASER config path with "
            "--topk-epsilon-high, while preserving the current mode, t_fix, "
            "locality, max_candidates, chunk_size, and all serving settings. "
            "Disabled by default."
        ),
    )
    parser.add_argument(
        "--topk-epsilon-high",
        type=float,
        default=0.0,
        help="epsilon_high used for --include-topk. Defaults to 0.0.",
    )
    parser.add_argument(
        "--topk-m-value",
        type=int,
        default=None,
        help=(
            "m_choices used for the single --include-topk run. Defaults to "
            "the first selected/default m value."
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
    args.m_values = parse_int_items(args.m_values)
    args.arrival_rates = parse_float_items(args.arrival_rates)
    apply_oracle_overrides(args)
    # Ordinal 3-tier node-aware comm cost (local<intra-node<inter-node),
    # or None to keep the default binary local/remote cost.
    comm_cost_tiers = (
        {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0}
        if args.comm_hierarchical
        else None
    )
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
    if args.topk_m_value is not None and args.topk_m_value <= 0:
        raise ValueError("--topk-m-value must be positive")
    if args.warmup_prompts is not None and args.warmup_prompts < 0:
        raise ValueError("--warmup-prompts must be non-negative")
    if args.request_duration is not None and args.request_duration <= 0:
        args.request_duration = None
    if args.post_balance_capacity_factor < 1.0:
        raise ValueError("--post-balance-capacity-factor must be >= 1.0")
    if (
        args.tuner_post_balance_factor is not None
        and args.tuner_post_balance_factor < 1.0
    ):
        raise ValueError("--tuner-post-balance-factor must be >= 1.0")
    if args.tuner_interval_steps < 1:
        raise ValueError("--tuner-interval-steps must be >= 1")
    if args.tuner_warmup_steps < 0:
        raise ValueError("--tuner-warmup-steps must be >= 0")
    if args.mode in POST_BALANCE_MODES and not args.enable_expert_parallel:
        print(
            f"[warning] --mode {args.mode} needs expert parallelism "
            "(ep_size > 1) for post-balancing to take effect; it is a no-op "
            "without --enable-expert-parallel.",
            flush=True,
        )
    if args.dp_worker_launch_prefix:
        missing = [
            name
            for name, value in (
                ("--data-parallel-size-local", args.data_parallel_size_local),
                ("--data-parallel-address", args.data_parallel_address),
                ("--data-parallel-rpc-port", args.data_parallel_rpc_port),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "Multi-node DP (--dp-worker-launch-prefix) also requires "
                + ", ".join(missing)
            )
        n_nodes = 1 + len(args.dp_worker_launch_prefix)
        expected = args.data_parallel_size_local * n_nodes
        if expected != args.data_parallel_size:
            raise ValueError(
                f"--data-parallel-size ({args.data_parallel_size}) must equal "
                f"data-parallel-size-local ({args.data_parallel_size_local}) x "
                f"nodes ({n_nodes}) = {expected} for a homogeneous multi-node "
                "DP launch."
            )
        if not args.enable_expert_parallel:
            print(
                "[warning] multi-node DP without --enable-expert-parallel "
                "replicates the full model on every node with no expert "
                "sharding across nodes.",
                flush=True,
            )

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
            tuner_config: dict[str, Any] | None = None,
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
                            tuner_config,
                        )
                    )
                )
                for worker_index in range(len(_dp_worker_prefixes(args))):
                    print(
                        f"worker_cmd[{worker_index}]: "
                        + shlex.join(
                            build_worker_cmd(
                                args,
                                worker_index,
                                model_path,
                                served_model_name,
                                laser_config,
                                tuner_config,
                            )
                        )
                    )
                print(yaml.safe_dump(cfg, sort_keys=False).strip())
                if laser_config is None:
                    print("additional_config: <none>")
                else:
                    additional: dict[str, Any] = {"laser_configs": laser_config}
                    if tuner_config is not None:
                        additional["laser_tuner"] = tuner_config
                    print(json.dumps(additional, indent=2))
                if args.repeats > 1:
                    for repeat_idx in range(1, args.repeats + 1):
                        print(f"repeat_result_dir: {result_dir / f'repeat-{repeat_idx}'}")
                return

            for launch_attempt in range(args.server_launch_retries + 1):
                proc, log_f, workers = start_server(
                    args,
                    model_path,
                    served_model_name,
                    laser_config,
                    server_log,
                    tuner_config,
                )
                try:
                    wait_for_server(
                        args.base_url,
                        proc,
                        args.startup_timeout,
                        server_log,
                        workers,
                    )
                    break
                except (RuntimeError, TimeoutError) as exc:
                    stop_server(proc, log_f, workers)
                    if (
                        isinstance(exc, TimeoutError)
                        or launch_attempt >= args.server_launch_retries
                    ):
                        raise
                    crash_log = server_log.with_suffix(
                        f".crash-{launch_attempt + 1}{server_log.suffix}"
                    )
                    server_log.rename(crash_log)
                    print(
                        f"[{setting_label}] server exited before healthy "
                        f"(crash log: {crash_log}); retrying launch "
                        f"{launch_attempt + 2}/{args.server_launch_retries + 1}"
                    )
                    time.sleep(args.sleep_after_stop)
            try:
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
                stop_server(proc, log_f, workers)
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

        if args.include_topk:
            m_choices = topk_m_choices(args, m_values)
            topk_result_dir = result_root / (
                f"{model_tag}-topk-{parallelism_label(args)}-results"
            )
            # The top-k baseline is a plain-top-k reference (epsilon_high ~ 0)
            # on the same assignment path, without post-balancing or the tuner.
            topk_config = build_server_laser_config(
                max_candidates=max_candidates,
                m_choices=m_choices,
                epsilon_high=args.topk_epsilon_high,
                t_fix=args.t_fix,
                mode=base_assignment_mode(args.mode),
                locality_bias=args.locality_bias,
                chunk_size=args.laser_chunk_size,
                comm_cost_tiers=comm_cost_tiers,
            )
            run_setting(
                setting_label="topk",
                result_dir=topk_result_dir,
                cfg_stem="combos_topk",
                laser_config=topk_config,
            )

        tuner_config = build_tuner_config(args) if args.mode == "tuner" else None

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
                mode=base_assignment_mode(args.mode),
                locality_bias=args.locality_bias,
                chunk_size=args.laser_chunk_size,
                load_decay=args.load_decay,
                post_balance=(args.mode == "post-balance"),
                post_balance_only=(args.mode == "post-balance-only"),
                post_balance_capacity_factor=(
                    args.post_balance_capacity_factor
                    if args.mode in ("post-balance", "post-balance-only")
                    else None
                ),
                comm_cost_tiers=comm_cost_tiers,
            )
            run_setting(
                setting_label=f"m={m_choices}",
                result_dir=result_dir,
                cfg_stem=f"combos_m{m_choices}",
                laser_config=laser_config,
                tuner_config=tuner_config,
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
