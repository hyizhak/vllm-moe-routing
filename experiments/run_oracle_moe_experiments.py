"""Run all-expert LASER oracle experiments.

This orchestrates two experiment families:

* lm-eval accuracy for all-expert local and all-expert balanced routing.
* Serving throughput/latency for all-expert local routing only.

The script is intentionally resumable. lm-eval jobs are skipped when
``results_all_tasks.json`` already contains all requested tasks. Serving jobs are
skipped when every expected JSON for the model/dataset/repeat/arrival-rate
exists for both vanilla and the local-oracle variant.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
LM_EVAL_DIR = REPO_ROOT / "lm-eval"
PARALLELISM_LABEL = "dpep2-deepep-ht-oracle-local"
BALANCED_NUM_CONCURRENT = 64
BALANCED_MAX_BATCHED_TOKENS = 2048
BALANCED_REQUEST_TIMEOUT = 14400
BALANCED_MAX_RETRIES = 10
LOCAL_NUM_CONCURRENT = 128
LOCAL_REQUEST_TIMEOUT = 300
LOCAL_MAX_RETRIES = 3
SERVING_REQUEST_DURATION = 60

TASKS = [
    "gsm8k",
    "arc_easy",
    "arc_challenge",
    "mmlu",
    "humaneval_instruct",
]

SCORE_METRICS = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "mmlu": "acc,none",
    "humaneval_instruct": "pass@1,create_test",
}

MODEL_SPECS = {
    "mixtral": {
        "model_path": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
        "num_experts": 8,
        "arrival_rates": [2, 4, 6, 8, 10],
    },
    # "qwen": {
    #     "model_path": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    #     "num_experts": 128,
    #     "arrival_rates": [2, 4, 6, 8, 10],
    # },
    "deepseek": {
        "model_path": "deepseek-ai/deepseek-moe-16b-chat",
        "num_experts": 64,
        "arrival_rates": [2, 4, 8, 12, 16, 20],
    },
}

SERVING_DATASETS = ["gsm8k", "humaneval"]
DATASET_TAG = {
    "gsm8k": "openai_gsm8k",
    "humaneval": "openai_openai_humaneval",
}

SYSTEM_PROMPT = (
    "You are a highly knowledgeable assistant. When answering multiple-choice "
    "questions, only output the final answer as a single capital letter "
    "(A, B, C, or D).\nFor math word problems, output only the final numeric "
    "answer.\n"
)

TASK_SYSTEM_PROMPTS = {
    "gsm8k": (
        "You are a helpful assistant. Solve the following problem step-by-step "
        "and you must provide the final answer in the end.\n"
        "Reminder: only include the final numeric answer on the last line\n"
    ),
    "arc_easy": (
        "You are a highly knowledgeable assistant. Please choose the best answer "
        "to the following question.\nRespond only with the letter corresponding "
        "to the correct choice: A, B, C, or D.\n"
    ),
    "arc_challenge": (
        "You are a highly knowledgeable assistant. Please choose the best answer "
        "to the following question.\nRespond only with the letter corresponding "
        "to the correct choice: A, B, C, or D.\n"
    ),
    "mmlu": (
        "You are a highly knowledgeable assistant. Please choose the best answer "
        "to the following question.\nRespond only with the letter corresponding "
        "to the correct choice: A, B, C, or D.\n"
    ),
    "humaneval_instruct": (
        "You are an intelligent programming assistant. Complete the python "
        "function provided. Return only the code logic inside the function. "
        "Do not include any explanations.\n"
    ),
}

SERVING_METRICS = [
    "output_throughput",
    "total_token_throughput",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
    "mean_tpot_ms",
    "p99_tpot_ms",
]


def today_tag() -> str:
    return datetime.now().strftime("%Y%m%d")


def port_open(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        # Sandboxed dry runs may not be allowed to create sockets.
        return False


def run(cmd: list[str], *, cwd: Path, dry_run: bool = False) -> None:
    print(" ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, check=True)


def oracle_laser_config(mode: str, num_experts: int) -> dict[str, Any]:
    config: dict[str, Any] = {
        "early": {"epsilon_high": 1.0, "t_fix": 0.0},
        "middle": {"epsilon_high": 1.0, "t_fix": 0.0},
        "final": {"epsilon_high": 1.0, "t_fix": 0.0},
        "max_candidates": num_experts,
        "m_choices": num_experts,
    }
    if mode == "local":
        config.update(
            {
                "enable_locality": True,
                "locality_bias": 5.0,
                "comm_cost_only": True,
            }
        )
    elif mode == "balanced":
        config["chunk_size"] = 1
    else:
        raise ValueError(f"unknown oracle mode: {mode}")
    return config


def lm_eval_config(
    *,
    model: str,
    mode: str,
    output_dir: Path,
    log_file: Path,
    port: int,
    limit: int | None,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    request_timeout = (
        BALANCED_REQUEST_TIMEOUT if mode == "balanced" else LOCAL_REQUEST_TIMEOUT
    )
    max_retries = BALANCED_MAX_RETRIES if mode == "balanced" else LOCAL_MAX_RETRIES
    num_concurrent = (
        BALANCED_NUM_CONCURRENT if mode == "balanced" else LOCAL_NUM_CONCURRENT
    )
    vllm_args = {
        "pretrained": spec["model_path"],
        "tensor_parallel_size": 1,
        "data_parallel_size": 2,
        "enable_expert_parallel": True,
        "all2all_backend": "deepep_high_throughput",
        "dtype": "auto",
        "gpu_memory_utilization": 0.9,
        "trust_remote_code": True,
        "max_model_len": 4096,
        "additional_config": {
            "laser_configs": oracle_laser_config(
                mode,
                int(spec["num_experts"]),
            ),
        },
    }
    if mode == "balanced":
        vllm_args.update(
            {
                "max_num_seqs": num_concurrent,
                "max_num_batched_tokens": BALANCED_MAX_BATCHED_TOKENS,
            }
        )
    return {
        "evaluation": {
            "model": "vllm",
            "tasks": TASKS,
            "batch_size": "auto",
            "limit": limit,
            "num_fewshot": 0,
            "system_prompt": SYSTEM_PROMPT,
            "task_system_prompts": TASK_SYSTEM_PROMPTS,
            "output_path": str(output_dir),
            "allow_code_eval": True,
            "confirm_run_unsafe_code": True,
        },
        "vllm_args": vllm_args,
        "vllm_server": {
            "enabled": True,
            "host": "0.0.0.0",
            "client_host": "127.0.0.1",
            "port": port,
            "cwd": str(REPO_ROOT),
            "wait_timeout": 1800,
            "poll_interval": 5,
            "request_timeout": request_timeout,
            "max_retries": max_retries,
            "num_concurrent": num_concurrent,
            "log_file": str(log_file),
        },
    }


def write_lm_eval_configs(
    args: argparse.Namespace,
) -> list[tuple[str, str, Path, Path]]:
    jobs = []
    args.lm_eval_config_root.mkdir(parents=True, exist_ok=True)
    args.lm_eval_result_root.mkdir(parents=True, exist_ok=True)

    for model in MODEL_SPECS:
        for mode in ("local", "balanced"):
            output_dir = args.lm_eval_result_root / f"{model}-{mode}-all-expert-results"
            log_file = (
                args.lm_eval_result_root / f"{model}-{mode}-all-expert-server.log"
            )
            cfg_path = (
                args.lm_eval_config_root / f"{model}_{mode}_all_expert_eval_config.yaml"
            )
            cfg = lm_eval_config(
                model=model,
                mode=mode,
                output_dir=output_dir,
                log_file=log_file,
                port=args.port,
                limit=args.lm_eval_limit,
            )
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            jobs.append((model, mode, cfg_path, output_dir))

    manifest = {
        "lm_eval_config_root": str(args.lm_eval_config_root),
        "lm_eval_result_root": str(args.lm_eval_result_root),
        "tasks": TASKS,
        "models": list(MODEL_SPECS),
        "modes": ["local", "balanced"],
        "limit": args.lm_eval_limit,
        "oracle_definitions": {
            model: {
                mode: oracle_laser_config(mode, int(spec["num_experts"]))
                for mode in ("local", "balanced")
            }
            for model, spec in MODEL_SPECS.items()
        },
        "model_num_experts": {
            model: spec["num_experts"] for model, spec in MODEL_SPECS.items()
        },
    }
    (args.lm_eval_result_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return jobs


def lm_eval_complete(output_dir: Path) -> bool:
    result_file = output_dir / "results_all_tasks.json"
    if not result_file.exists():
        return False
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return all(task in data for task in TASKS)


def run_lm_eval_jobs(
    jobs: list[tuple[str, str, Path, Path]],
    *,
    port: int,
    dry_run: bool,
) -> None:
    for index, (model, mode, cfg_path, output_dir) in enumerate(jobs, start=1):
        if lm_eval_complete(output_dir):
            print(f"[skip] complete lm-eval output: {output_dir}", flush=True)
            continue
        if port_open("127.0.0.1", port):
            raise RuntimeError(f"port {port} is already open before {model}/{mode}")
        print(f"\n=== lm-eval {index}/{len(jobs)}: {model} {mode} ===", flush=True)
        run(
            [sys.executable, "run_lm_eval.py", str(cfg_path)],
            cwd=LM_EVAL_DIR,
            dry_run=dry_run,
        )
        if not dry_run and not lm_eval_complete(output_dir):
            raise RuntimeError(
                f"lm-eval job did not produce complete output: {model}/{mode}"
            )


def extract_score(task_result: dict[str, Any], task: str) -> float | None:
    results = task_result.get("results")
    if not isinstance(results, dict):
        return None
    candidates = [task]
    if task == "humaneval_instruct":
        candidates.append("humaneval")
    metric_key = SCORE_METRICS[task]
    for name in candidates:
        values = results.get(name)
        if isinstance(values, dict) and isinstance(
            values.get(metric_key), (int, float)
        ):
            return float(values[metric_key])
    for values in results.values():
        if isinstance(values, dict) and isinstance(
            values.get(metric_key), (int, float)
        ):
            return float(values[metric_key])
    return None


def write_lm_eval_summary(
    jobs: list[tuple[str, str, Path, Path]],
    result_root: Path,
) -> None:
    csv_path = result_root / "oracle_lm_eval_summary.csv"
    report = {"jobs": []}
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "mode", "task", "metric", "score", "status"])
        for model, mode, _cfg_path, output_dir in jobs:
            result_file = output_dir / "results_all_tasks.json"
            job_report = {
                "model": model,
                "mode": mode,
                "output_dir": str(output_dir),
                "result_file": str(result_file),
                "complete": False,
                "missing_tasks": list(TASKS),
            }
            if not result_file.exists():
                for task in TASKS:
                    writer.writerow(
                        [model, mode, task, SCORE_METRICS[task], "", "missing"]
                    )
                report["jobs"].append(job_report)
                continue

            data = json.loads(result_file.read_text(encoding="utf-8"))
            missing = []
            for task in TASKS:
                task_result = data.get(task)
                if not isinstance(task_result, dict):
                    missing.append(task)
                    writer.writerow(
                        [model, mode, task, SCORE_METRICS[task], "", "missing"]
                    )
                    continue
                score = extract_score(task_result, task)
                writer.writerow(
                    [
                        model,
                        mode,
                        task,
                        SCORE_METRICS[task],
                        "" if score is None else score,
                        "ok" if score is not None else "metric_missing",
                    ]
                )
            job_report["complete"] = not missing
            job_report["missing_tasks"] = missing
            report["jobs"].append(job_report)

    (result_root / "oracle_lm_eval_coverage.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"lm-eval summary: {csv_path}", flush=True)


def serving_variant_dirs(model: str) -> tuple[str, str]:
    num_experts = int(MODEL_SPECS[model]["num_experts"])
    vanilla = f"{model}-{PARALLELISM_LABEL}-results"
    local = (
        f"{model}-laser-comm-only-{num_experts}-{num_experts}-"
        f"{PARALLELISM_LABEL}-results"
    )
    return vanilla, local


def expected_serving_file(
    result_root: Path,
    variant: str,
    repeat: int,
    arrival_rate: int,
    dataset: str,
) -> Path:
    return (
        result_root
        / variant
        / f"repeat-{repeat}"
        / (
            "bench_io0x256_mc512_np512_"
            f"ar{float(arrival_rate):.1f}_{DATASET_TAG[dataset]}.json"
        )
    )


def serving_job_complete(
    result_root: Path,
    model: str,
    dataset: str,
    repeats: int,
) -> bool:
    vanilla, local = serving_variant_dirs(model)
    for variant in (vanilla, local):
        for repeat in range(1, repeats + 1):
            for arrival_rate in MODEL_SPECS[model]["arrival_rates"]:
                if not expected_serving_file(
                    result_root,
                    variant,
                    repeat,
                    int(arrival_rate),
                    dataset,
                ).exists():
                    return False
    return True


def run_serving_sweeps(args: argparse.Namespace) -> None:
    args.serving_result_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "serving_result_root": str(args.serving_result_root),
        "parallelism_label": PARALLELISM_LABEL,
        "data_parallel_size": 2,
        "enable_expert_parallel": True,
        "all2all_backend": "deepep_high_throughput",
        "mode": "local",
        "datasets": SERVING_DATASETS,
        "models": list(MODEL_SPECS),
        "repeats": args.repeats,
        "request_duration": SERVING_REQUEST_DURATION,
        "warmup_prompts": 256,
        "input_output": [256, 256],
        "concurrency_prompts": [512, 512],
        "model_num_experts": {
            model: spec["num_experts"] for model, spec in MODEL_SPECS.items()
        },
    }
    (args.serving_result_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    jobs = [(model, dataset) for model in MODEL_SPECS for dataset in SERVING_DATASETS]
    for index, (model, dataset) in enumerate(jobs, start=1):
        if serving_job_complete(args.serving_result_root, model, dataset, args.repeats):
            print(f"[skip] complete serving output: {model}/{dataset}", flush=True)
            continue
        if port_open("127.0.0.1", args.port):
            raise RuntimeError(
                f"port {args.port} is already open before {model}/{dataset}"
            )
        num_experts = int(MODEL_SPECS[model]["num_experts"])
        arrival_rates = [str(value) for value in MODEL_SPECS[model]["arrival_rates"]]
        print(
            f"\n=== serving {index}/{len(jobs)}: {model} {dataset} "
            f"local all-expert ===",
            flush=True,
        )
        run(
            [
                sys.executable,
                str(EXPERIMENTS_DIR / "run_m_sweep.py"),
                "--model",
                model,
                "--dataset",
                dataset,
                "--mode",
                "comm-only",
                "--max-candidates",
                str(num_experts),
                "--m-values",
                str(num_experts),
                "--epsilon-high",
                "1.0",
                "--t-fix",
                "0.0",
                "--data-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--all2all-backend",
                "deepep_high_throughput",
                "--parallelism-label",
                PARALLELISM_LABEL,
                "--arrival-rates",
                *arrival_rates,
                "--input-output",
                "256,256",
                "--concurrency-prompts",
                "512,512",
                "--warmup-prompts",
                "256",
                "--request-duration",
                str(SERVING_REQUEST_DURATION),
                "--repeats",
                str(args.repeats),
                "--include-vanilla",
                "--result-root",
                str(args.serving_result_root),
                "--sleep-after-stop",
                "20",
            ],
            cwd=REPO_ROOT,
            dry_run=args.dry_run,
        )


def draw_serving_figures(args: argparse.Namespace) -> None:
    for model in MODEL_SPECS:
        num_experts = int(MODEL_SPECS[model]["num_experts"])
        for dataset in SERVING_DATASETS:
            outdir = args.serving_result_root / "figures" / model
            outdir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== plotting {model} {dataset} local oracle ===", flush=True)
            run(
                [
                    sys.executable,
                    str(EXPERIMENTS_DIR / "plot_throughput.py"),
                    "--model",
                    model,
                    "--p",
                    PARALLELISM_LABEL,
                    "--dataset",
                    dataset,
                    "--mode",
                    "comm-only",
                    "--results-root",
                    str(args.serving_result_root),
                    "--outdir",
                    str(outdir),
                    "--metrics",
                    "all",
                    "--error-stat",
                    "ci95",
                    "--max-candidates",
                    str(num_experts),
                    "--m-values",
                    str(num_experts),
                ],
                cwd=REPO_ROOT,
                dry_run=args.dry_run,
            )


def load_json_metric(path: Path, metric: str) -> float | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    value = data.get(metric)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def mean_var(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.variance(values)


def pct_diff(metric: str, vanilla: float | None, local: float | None) -> float | None:
    if vanilla is None or local is None or vanilla == 0:
        return None
    if "throughput" in metric:
        return (local / vanilla - 1.0) * 100.0
    return (1.0 - local / vanilla) * 100.0


def write_serving_summary(args: argparse.Namespace) -> None:
    csv_path = args.serving_result_root / "oracle_local_serving_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "dataset",
                "arrival_rate",
                "metric",
                "vanilla_mean",
                "vanilla_var",
                "local_mean",
                "local_var",
                "diff_pct_from_means",
                "paired_diff_mean",
                "paired_diff_var",
                "n_pairs",
            ]
        )
        for model in MODEL_SPECS:
            vanilla, local = serving_variant_dirs(model)
            for dataset in SERVING_DATASETS:
                for arrival_rate in MODEL_SPECS[model]["arrival_rates"]:
                    for metric in SERVING_METRICS:
                        vanilla_values = []
                        local_values = []
                        paired_diffs = []
                        for repeat in range(1, args.repeats + 1):
                            v_path = expected_serving_file(
                                args.serving_result_root,
                                vanilla,
                                repeat,
                                int(arrival_rate),
                                dataset,
                            )
                            l_path = expected_serving_file(
                                args.serving_result_root,
                                local,
                                repeat,
                                int(arrival_rate),
                                dataset,
                            )
                            v_value = load_json_metric(v_path, metric)
                            l_value = load_json_metric(l_path, metric)
                            if v_value is not None:
                                vanilla_values.append(v_value)
                            if l_value is not None:
                                local_values.append(l_value)
                            diff = pct_diff(metric, v_value, l_value)
                            if diff is not None:
                                paired_diffs.append(diff)

                        v_mean, v_var = mean_var(vanilla_values)
                        l_mean, l_var = mean_var(local_values)
                        d_mean, d_var = mean_var(paired_diffs)
                        writer.writerow(
                            [
                                model,
                                dataset,
                                arrival_rate,
                                metric,
                                "" if v_mean is None else v_mean,
                                "" if v_var is None else v_var,
                                "" if l_mean is None else l_mean,
                                "" if l_var is None else l_var,
                                ""
                                if pct_diff(metric, v_mean, l_mean) is None
                                else pct_diff(metric, v_mean, l_mean),
                                "" if d_mean is None else d_mean,
                                "" if d_var is None else d_var,
                                len(paired_diffs),
                            ]
                        )
    print(f"serving summary: {csv_path}", flush=True)


def write_serving_coverage(args: argparse.Namespace) -> None:
    missing = []
    present = 0
    expected = 0
    for model in MODEL_SPECS:
        for variant in serving_variant_dirs(model):
            for dataset in SERVING_DATASETS:
                for repeat in range(1, args.repeats + 1):
                    for arrival_rate in MODEL_SPECS[model]["arrival_rates"]:
                        expected += 1
                        path = expected_serving_file(
                            args.serving_result_root,
                            variant,
                            repeat,
                            int(arrival_rate),
                            dataset,
                        )
                        if path.exists():
                            present += 1
                        else:
                            missing.append(str(path))
    figures = sorted(
        str(path) for path in (args.serving_result_root / "figures").rglob("*.pdf")
    )
    report = {
        "expected_json": expected,
        "present_json": present,
        "missing_json": missing,
        "figure_count": len(figures),
        "figures": figures,
    }
    (args.serving_result_root / "coverage_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"serving coverage: {present}/{expected} JSONs, {len(figures)} PDF figures",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    tag = today_tag()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lm-eval-config-root",
        type=Path,
        default=LM_EVAL_DIR / "configs" / "generated" / f"oracle-{tag}",
    )
    parser.add_argument(
        "--lm-eval-result-root",
        type=Path,
        default=LM_EVAL_DIR / f"oracle-runs-{tag}",
    )
    parser.add_argument(
        "--serving-result-root",
        type=Path,
        default=(
            EXPERIMENTS_DIR / "new-results" / f"oracle-local-{tag}-dpep2-deepep-ht-r4"
        ),
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lm-eval-limit", type=int, default=None)
    parser.add_argument("--skip-lm-eval", action="store_true")
    parser.add_argument("--skip-serving", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Only generate lm-eval configs and manifests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")

    args.lm_eval_config_root = args.lm_eval_config_root.resolve()
    args.lm_eval_result_root = args.lm_eval_result_root.resolve()
    args.serving_result_root = args.serving_result_root.resolve()

    lm_eval_jobs = write_lm_eval_configs(args)
    if args.generate_only:
        print(f"generated lm-eval configs under {args.lm_eval_config_root}")
        return

    if not args.skip_lm_eval:
        run_lm_eval_jobs(lm_eval_jobs, port=args.port, dry_run=args.dry_run)
    write_lm_eval_summary(lm_eval_jobs, args.lm_eval_result_root)

    if not args.skip_serving:
        run_serving_sweeps(args)
    if not args.skip_plots and args.serving_result_root.exists():
        draw_serving_figures(args)
    if args.serving_result_root.exists():
        write_serving_summary(args)
        write_serving_coverage(args)


if __name__ == "__main__":
    main()
