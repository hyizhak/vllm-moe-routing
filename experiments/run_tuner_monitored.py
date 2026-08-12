"""Monitored LASER online-tuner serving run.

Launches a vLLM server in tuner mode and watches it end to end: every
signal is written as timestamped JSONL so the whole run can be joined on
wall-clock time and rendered as one timeline figure.

Captured streams (all wall-clock timestamped):
  routing_stats.jsonl[.rankN]   per-worker interval routing stats sampled
                                between engine steps: per-EP-rank load
                                (-> load imbalance), remote-assignment
                                fraction, mean token fan-out, per-expert
                                counts, active tuner arm
                                (additional_config["laser_stats_log"]).
  tuner_epochs.jsonl[.rankN]    tuner epoch decisions + posteriors
                                (laser_tuner.log_file).
  metrics_poll.jsonl            /metrics samples at --poll-interval:
                                token counters (-> throughput), TTFT /
                                inter-token / e2e latency histograms,
                                running/waiting queue depths.
  bench_phase*.json             benchmark client aggregates per load
                                phase (experiments/utils/
                                benchmark_serving.py --save-result).
  run_meta.json                 run configuration + phase boundaries.
  server.log                    full server output.

The load is driven through one or more --arrival-rates phases WITHOUT
restarting the server, so the tuner's posteriors persist and the figure
shows it adapting across load regimes.

The routing stats come from LaserConfig.log_routing_stats, which derives
them from the final routed topk_ids with graph-safe tensor ops — unlike
log_metrics it does NOT knock routing off the single-launch fast path,
so the monitored run exercises exactly the production tuner path.

Examples:
  # 2-GPU DeepSeek smoke run, random workload, 3 load phases
  python experiments/run_tuner_monitored.py --model deepseek \
      --data-parallel-size 2 --arrival-rates 8 16 24 \
      --request-duration 120

  # gsm8k workload, explicit arm set
  python experiments/run_tuner_monitored.py --model deepseek \
      --dataset gsm8k --arrival-rates 16 \
      --tuner-arms-json '[{"ema_lambda": 0.0},
                          {"ema_lambda": 0.0, "post_balance_factor": 1.1},
                          {"ema_lambda": 1.0}]'
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.laser_common import (  # noqa: E402
    MODEL_ROUTING_CONFIGS,
    build_laser_tuner_config,
    build_server_laser_config,
    resolve_benchmark_dataset,
)

BENCHMARK_SCRIPT = SCRIPT_DIR / "utils" / "benchmark_serving.py"
PLOT_SCRIPT = SCRIPT_DIR / "plot_tuner_timeline.py"

# /metrics families worth keeping. Histograms keep sum/count/buckets so
# the plotter can derive interval means and quantiles.
POLL_COUNTERS = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:num_preemptions_total",
)
POLL_GAUGES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
)
POLL_HISTOGRAMS = (
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:time_per_output_token_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:request_queue_time_seconds",
)


# ----------------------------------------------------------------------
# /metrics poller
# ----------------------------------------------------------------------


def parse_prometheus_text(text: str) -> dict[str, Any]:
    """Reduce a Prometheus exposition payload to the families above,
    summing across label sets (DP engines export per-engine labels)."""
    counters: dict[str, float] = {}
    gauges: dict[str, float] = {}
    hists: dict[str, dict[str, Any]] = {}

    def hist_entry(name: str) -> dict[str, Any]:
        return hists.setdefault(name, {"sum": 0.0, "count": 0.0, "buckets": {}})

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            metric, value_str = line.rsplit(" ", 1)
            value = float(value_str)
        except ValueError:
            continue
        brace = metric.find("{")
        name = metric[:brace] if brace != -1 else metric
        labels = metric[brace:] if brace != -1 else ""

        if name in POLL_COUNTERS:
            counters[name] = counters.get(name, 0.0) + value
        elif name in POLL_GAUGES:
            gauges[name] = gauges.get(name, 0.0) + value
        elif name.endswith("_sum") and name[:-4] in POLL_HISTOGRAMS:
            hist_entry(name[:-4])["sum"] += value
        elif name.endswith("_count") and name[:-6] in POLL_HISTOGRAMS:
            hist_entry(name[:-6])["count"] += value
        elif name.endswith("_bucket") and name[:-7] in POLL_HISTOGRAMS:
            le = None
            for part in labels.strip("{}").split(","):
                if part.startswith("le="):
                    le = part[3:].strip('"')
                    break
            if le is not None:
                buckets = hist_entry(name[:-7])["buckets"]
                buckets[le] = buckets.get(le, 0.0) + value
    return {"counters": counters, "gauges": gauges, "hist": hists}


class MetricsPoller(threading.Thread):
    def __init__(self, base_url: str, out_path: Path, interval_s: float):
        super().__init__(daemon=True)
        self._url = f"{base_url.rstrip('/')}/metrics"
        self._out_path = out_path
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self.samples = 0
        self.errors = 0

    def run(self) -> None:
        with self._out_path.open("a", encoding="utf-8") as f:
            while not self._stop_event.is_set():
                started = time.time()
                try:
                    with urllib.request.urlopen(self._url, timeout=10) as resp:
                        text = resp.read().decode("utf-8", errors="replace")
                    record = {"t": time.time()}
                    record.update(parse_prometheus_text(text))
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    self.samples += 1
                except Exception:
                    self.errors += 1
                self._stop_event.wait(
                    max(0.0, self._interval_s - (time.time() - started))
                )

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=15)


# ----------------------------------------------------------------------
# Server lifecycle
# ----------------------------------------------------------------------


def vllm_cli() -> list[str]:
    """Resolve the vllm entrypoint without relying on an activated venv."""
    candidate = Path(sys.executable).parent / "vllm"
    if candidate.exists():
        return [str(candidate)]
    return [sys.executable, "-m", "vllm.entrypoints.cli.main"]


def build_server_cmd(args: argparse.Namespace, additional: dict) -> list[str]:
    cmd = [
        *vllm_cli(),
        "serve",
        args.model_path,
        "--port",
        str(args.port),
        "--data-parallel-size",
        str(args.data_parallel_size),
        "--served-model-name",
        args.served_model_name,
        "--additional-config",
        json.dumps(additional),
    ]
    if args.tensor_parallel_size != 1:
        cmd += ["--tensor-parallel-size", str(args.tensor_parallel_size)]
    if not args.no_enable_expert_parallel:
        cmd.append("--enable-expert-parallel")
        cmd += ["--all2all-backend", args.all2all_backend]
    if args.disable_prefix_caching:
        cmd.append("--no-enable-prefix-caching")
    if args.max_model_len is not None:
        cmd += ["--max-model-len", str(args.max_model_len)]
    if args.cudagraph_mode:
        cmd.append(f"-O.cudagraph_mode={args.cudagraph_mode.upper()}")
    if args.model_key == "deepseek" or "deepseek" in args.model_path.lower():
        cmd.append("--trust-remote-code")
    if "Llama-4" in args.model_path:
        cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0})]
    if args.serve_extra_args:
        cmd += args.serve_extra_args
    return cmd


def server_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    if args.all2all_backend.startswith("deepep"):
        # Same defaults the committed sweeps use for deepep DP chunking.
        env.setdefault("VLLM_MOE_DP_CHUNK_SIZE", "512")
        env.setdefault("NVSHMEM_QP_DEPTH", "2048")
    return env


def wait_for_server(
    base_url: str,
    proc: subprocess.Popen,
    timeout_s: int,
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout_s
    urls = (f"{base_url}/health", f"{base_url}/v1/models")
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited early with code {proc.returncode}. See {log_path}"
            )
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    if 200 <= response.status < 500:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
        time.sleep(5)
    raise TimeoutError(
        f"Timed out after {timeout_s}s waiting for {base_url}. See {log_path}"
    )


def stop_server(proc: subprocess.Popen, timeout_s: int = 60) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


# ----------------------------------------------------------------------
# Benchmark client phases
# ----------------------------------------------------------------------


def benchmark_cmd(
    args: argparse.Namespace,
    rate: float,
    phase_idx: int,
    result_path: Path,
) -> list[str]:
    dataset, dataset_path = resolve_benchmark_dataset(args.dataset)[:2]
    cmd = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--backend",
        "vllm",
        "--model",
        args.served_model_name,
        "--base-url",
        f"http://127.0.0.1:{args.port}",
        "--tokenizer",
        args.model_path,
        "--trust-remote-code",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--dataset-name",
        dataset,
        "--num-prompts",
        str(args.num_prompts),
        "--request-rate",
        str(rate),
        "--request-duration",
        str(args.request_duration),
        "--max-concurrency",
        str(args.max_concurrency),
        "--seed",
        str(args.seed + phase_idx),
        "--save-result",
        "--result-filename",
        str(result_path),
        "--metadata",
        f"phase={phase_idx}",
        f"arrival_rate={rate}",
    ]
    if dataset_path:
        cmd += ["--dataset-path", dataset_path]
    if dataset == "hf":
        cmd += ["--hf-output-len", str(args.output_len)]
    elif dataset == "random":
        cmd += [
            "--random-input-len",
            str(args.input_len),
            "--random-output-len",
            str(args.output_len),
        ]
    warmup = args.warmup_prompts if phase_idx == 0 else 0
    if warmup > 0:
        cmd += ["--warmup-prompts", str(warmup)]
    return cmd


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        dest="model_key",
        default="deepseek",
        choices=sorted(MODEL_ROUTING_CONFIGS.keys()),
        help="Model preset from experiments/utils/laser_common.py.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Override the preset's model path/HF id.",
    )
    parser.add_argument(
        "--dataset", default="random", help="random | gsm8k | humaneval | hf id."
    )
    parser.add_argument(
        "--input-len", type=int, default=256, help="random dataset input length."
    )
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--data-parallel-size", "--dp", type=int, default=2)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    parser.add_argument(
        "--no-enable-expert-parallel",
        action="store_true",
        help="Disable EP (default on: the tuner's post-balance arms need "
        "EP ranks to balance across).",
    )
    parser.add_argument("--all2all-backend", default="deepep_low_latency")
    parser.add_argument("--disable-prefix-caching", action="store_true", default=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--cudagraph-mode", default=None)
    parser.add_argument(
        "--serve-extra-args",
        nargs=argparse.REMAINDER,
        default=None,
        help="Everything after this flag is appended to `vllm serve`.",
    )
    # LASER assignment (comm-only base, mirroring run_m_sweep --mode tuner).
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--m-choices", type=int, default=None)
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--locality-bias", type=float, default=5.0)
    # Tuner.
    parser.add_argument("--post-balance-capacity-factor", type=float, default=1.1)
    parser.add_argument("--tuner-interval-steps", type=int, default=64)
    parser.add_argument("--tuner-warmup-steps", type=int, default=128)
    parser.add_argument(
        "--tuner-arms-json",
        default=None,
        help="JSON list of strategy arms; overrides --tuner-arm-set.",
    )
    parser.add_argument(
        "--tuner-arm-set",
        choices=("pb", "rich"),
        default="pb",
        help="pb: post-balance off vs on (default). rich: 7 arms spanning "
        "post-balance, lambda (load-EMA weight), locality_scale (comm-term "
        "multiplier) and load_decay; implies --continuous-cost and one "
        "round-robin seeding pass.",
    )
    parser.add_argument(
        "--continuous-cost",
        action="store_true",
        help="comm_cost_continuous: integrated comm + lambda x load-EMA "
        "cost. Required for lambda / locality_scale arms to bite.",
    )
    parser.add_argument(
        "--no-tuner",
        action="store_true",
        help="Monitor a plain comm-only run instead (no "
        "laser_tuner block; stats/poller still logged).",
    )
    # Monitoring.
    parser.add_argument(
        "--stats-interval-steps",
        type=int,
        default=10,
        help="Engine steps between routing-stat samples.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between /metrics samples.",
    )
    # Load phases.
    parser.add_argument(
        "--arrival-rates",
        type=float,
        nargs="+",
        default=[8.0, 16.0, 8.0],
        help="One benchmark phase per rate (QPS), run "
        "back-to-back against the same server.",
    )
    parser.add_argument(
        "--request-duration", type=float, default=120.0, help="Seconds per load phase."
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=20000,
        help="Prompt pool cap per phase (duration governs).",
    )
    parser.add_argument("--max-concurrency", type=int, default=512)
    parser.add_argument(
        "--warmup-prompts",
        type=int,
        default=256,
        help="Warmup prompts before phase 0 only.",
    )
    parser.add_argument("--seed", type=int, default=0)
    # Infra.
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Default: experiments/tuner_monitor_runs/<stamp>-<model>.",
    )
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    # Progress prints must be visible live when stdout is a file/pipe
    # (unattended runs are watched by tailing the log).
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    model_cfg = MODEL_ROUTING_CONFIGS[args.model_key]
    args.model_path = args.model_path or model_cfg["model_path"]
    args.served_model_name = args.model_key
    common = model_cfg["laser_common_params"]
    max_candidates = args.max_candidates or int(common["max_candidates"])
    m_choices = args.m_choices or int(max(model_cfg["candidate_m_values"]))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(
        args.out_dir or SCRIPT_DIR / "tuner_monitor_runs" / f"{stamp}-{args.model_key}"
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Rich arm set: post-balance x lambda x locality_scale x load_decay.
    # lambda / locality_scale arms only bite under comm_cost_continuous
    # (the comm term is summed with the load term before quantization).
    rich = args.tuner_arm_set == "rich" and not args.tuner_arms_json
    if rich:
        args.continuous_cost = True

    laser_config = build_server_laser_config(
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=args.epsilon_high,
        t_fix=args.t_fix,
        mode="comm-only",
        locality_bias=args.locality_bias,
    )
    if args.continuous_cost:
        laser_config["comm_cost_continuous"] = True
    # Fast-path-safe routing stats (NOT log_metrics; see module docstring).
    laser_config["log_routing_stats"] = True

    additional: dict[str, Any] = {
        "laser_configs": laser_config,
        "laser_stats_log": {
            "path": str(out_dir / "routing_stats.jsonl"),
            "interval_steps": args.stats_interval_steps,
        },
    }
    if not args.no_tuner:
        strategy_arms = (
            json.loads(args.tuner_arms_json) if args.tuner_arms_json else None
        )
        if rich:
            pb = args.post_balance_capacity_factor
            strategy_arms = [
                {"ema_lambda": 0},  # comm-only base
                {"ema_lambda": 0, "post_balance_factor": pb},
                {"ema_lambda": 1},  # EMA load
                {"ema_lambda": 2},
                {"ema_lambda": 0, "locality_scale": 0},  # comm term off
                {"ema_lambda": 0, "locality_scale": 2},  # comm term x2
                {"ema_lambda": 1, "load_decay": 0.5},  # reactive EMA
            ]
        tuner_config = build_laser_tuner_config(
            post_balance_factor=args.post_balance_capacity_factor,
            interval_steps=args.tuner_interval_steps,
            warmup_steps=args.tuner_warmup_steps,
            strategy_arms=strategy_arms,
        )
        if rich:
            # 7 arms need 448+ seeding steps at two passes; one pass keeps
            # forced exploration inside the first load phases.
            tuner_config["round_robin_rounds"] = 1
        tuner_config["log_file"] = str(out_dir / "tuner_epochs.jsonl")
        additional["laser_tuner"] = tuner_config

    base_url = f"http://127.0.0.1:{args.port}"
    server_cmd = build_server_cmd(args, additional)
    phases = [
        {"phase": i, "arrival_rate": rate} for i, rate in enumerate(args.arrival_rates)
    ]

    meta: dict[str, Any] = {
        "created": stamp,
        "model": args.model_key,
        "model_path": args.model_path,
        "dataset": args.dataset,
        "dp": args.data_parallel_size,
        "tp": args.tensor_parallel_size,
        "ep": not args.no_enable_expert_parallel,
        "all2all_backend": args.all2all_backend,
        "max_candidates": max_candidates,
        "m_choices": m_choices,
        "additional_config": additional,
        "tuner_enabled": not args.no_tuner,
        "tuner_arm_set": (
            "json"
            if args.tuner_arms_json
            else args.tuner_arm_set
            if not args.no_tuner
            else None
        ),
        "continuous_cost": bool(args.continuous_cost),
        "request_duration": args.request_duration,
        "poll_interval": args.poll_interval,
        "stats_interval_steps": args.stats_interval_steps,
        "server_cmd": server_cmd,
        "phases": phases,
        "files": {
            "routing_stats": "routing_stats.jsonl",
            "tuner_epochs": "tuner_epochs.jsonl",
            "metrics_poll": "metrics_poll.jsonl",
            "server_log": "server.log",
        },
    }

    print(f"Output dir: {out_dir}")
    print(f"Server cmd: {shlex.join(server_cmd)}")
    if args.dry_run:
        for i, rate in enumerate(args.arrival_rates):
            cmd = benchmark_cmd(
                args, rate, i, out_dir / f"bench_phase{i}_ar{rate:g}.json"
            )
            print(f"Phase {i} cmd: {shlex.join(cmd)}")
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
        return

    server_log = out_dir / "server.log"
    log_f = server_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        server_cmd,
        cwd=REPO_ROOT,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=server_env(args),
    )
    poller = None
    try:
        print(f"Waiting for server (timeout {args.startup_timeout}s) ...")
        t0 = time.time()
        wait_for_server(base_url, proc, args.startup_timeout, server_log)
        meta["server_ready_t"] = time.time()
        print(f"Server ready in {time.time() - t0:.0f}s. Starting poller.")

        poller = MetricsPoller(
            base_url, out_dir / "metrics_poll.jsonl", args.poll_interval
        )
        poller.start()

        for i, rate in enumerate(args.arrival_rates):
            result_path = out_dir / f"bench_phase{i}_ar{rate:g}.json"
            cmd = benchmark_cmd(args, rate, i, result_path)
            phases[i]["t_start"] = time.time()
            print(
                f"\n=== Phase {i}: arrival_rate={rate:g} QPS for "
                f"{args.request_duration:.0f}s ==="
            )
            print(shlex.join(cmd))
            bench = subprocess.run(
                cmd,
                cwd=SCRIPT_DIR,
                capture_output=True,
                text=True,
            )
            phases[i]["t_end"] = time.time()
            phases[i]["returncode"] = bench.returncode
            phases[i]["result_file"] = result_path.name
            (out_dir / f"bench_phase{i}.log").write_text(
                bench.stdout + "\n[stderr]\n" + bench.stderr
            )
            if bench.returncode != 0:
                print(
                    f"WARNING: phase {i} benchmark exited "
                    f"{bench.returncode}; see bench_phase{i}.log"
                )
            else:
                for line in bench.stdout.splitlines():
                    if any(
                        key in line
                        for key in (
                            "Request throughput",
                            "Output token throughput",
                            "Mean TTFT",
                            "Mean ITL",
                        )
                    ):
                        print(f"  {line.strip()}")
            # Write meta incrementally so a crashed run still has context.
            (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    finally:
        if poller is not None:
            poller.stop()
            meta["poll_samples"] = poller.samples
            meta["poll_errors"] = poller.errors
        print("\nStopping server ...")
        stop_server(proc)
        log_f.close()
        meta["server_stopped_t"] = time.time()
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    stats_files = sorted(out_dir.glob("routing_stats.jsonl*"))
    tuner_files = sorted(out_dir.glob("tuner_epochs.jsonl*"))
    print(f"\nRun complete: {out_dir}")
    print(f"  routing stats files : {[f.name for f in stats_files]}")
    print(f"  tuner epoch files   : {[f.name for f in tuner_files]}")
    print(f"  /metrics samples    : {poller.samples if poller else 0}")

    if not args.no_plot:
        plot_cmd = [
            sys.executable,
            str(PLOT_SCRIPT),
            "--run-dir",
            str(out_dir),
        ]
        print(f"Rendering figure: {shlex.join(plot_cmd)}")
        render = subprocess.run(plot_cmd, cwd=SCRIPT_DIR)
        if render.returncode != 0:
            print(
                "WARNING: plotting failed; rerun manually with the "
                "command above once the issue is fixed."
            )


if __name__ == "__main__":
    main()
