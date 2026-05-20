#!/usr/bin/env python3
"""Sweep LASER t_fix values, run lm-eval, and plot accuracy vs threshold."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml


DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LASER_STAGE_KEYS = ("early", "middle", "final")

DEFAULT_TASK_METRICS = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "mmlu": "acc,none",
    "humaneval": "pass@1,create_test",
    "humaneval_instruct": "pass@1,create_test",
}


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (base_dir or Path.cwd()).joinpath(path).resolve()


def _threshold_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _base_run_name(base_config: dict, base_config_path: Path) -> str:
    output_path = base_config.get("evaluation", {}).get("output_path")
    if output_path:
        name = Path(str(output_path)).name
        if name.endswith("-results"):
            return name[: -len("-results")]
        return name

    stem = base_config_path.stem
    if stem.endswith("_eval_config"):
        return stem[: -len("_eval_config")]
    return stem


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def _write_yaml(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def _set_tfix(config: dict, t_fix: float) -> None:
    try:
        laser_configs = config["vllm_args"]["additional_config"]["laser_configs"]
    except KeyError as exc:
        raise KeyError(
            "Base config must define vllm_args.additional_config.laser_configs"
        ) from exc

    if not isinstance(laser_configs, dict):
        raise ValueError("laser_configs must be a mapping")

    for stage in LASER_STAGE_KEYS:
        stage_config = laser_configs.setdefault(stage, {})
        if not isinstance(stage_config, dict):
            raise ValueError(f"laser_configs.{stage} must be a mapping")
        stage_config["epsilon_high"] = 1.0
        stage_config["t_fix"] = float(t_fix)


def _make_eval_config(
    base_config: dict,
    run_name: str,
    results_root: str,
    t_fix: float,
) -> dict:
    config = copy.deepcopy(base_config)
    _set_tfix(config, t_fix)

    tag = _threshold_tag(t_fix)
    output_path = Path(results_root).joinpath(f"tfix-{tag}-eps1-results")
    config.setdefault("evaluation", {})["output_path"] = str(output_path)
    config["evaluation"]["t_fix_sweep"] = {
        "base_run_name": run_name,
        "epsilon_high": 1.0,
        "t_fix": float(t_fix),
    }
    return config


def _config_stem(base_config_path: Path) -> str:
    stem = base_config_path.stem
    if stem.endswith("_eval_config"):
        stem = stem[: -len("_eval_config")]
    return stem


def _generate_configs(
    base_config: dict,
    base_config_path: Path,
    config_dir: Path,
    results_root: str,
    thresholds: list[float],
    overwrite: bool,
) -> list[dict]:
    run_name = _base_run_name(base_config, base_config_path)
    stem = _config_stem(base_config_path)
    jobs = []

    for t_fix in thresholds:
        tag = _threshold_tag(t_fix)
        config_path = config_dir.joinpath(f"{stem}-tfix-{tag}-eps1_eval_config.yaml")
        config = _make_eval_config(base_config, run_name, results_root, t_fix)

        if overwrite or not config_path.exists():
            _write_yaml(config_path, config)

        output_path = Path(str(config["evaluation"]["output_path"]))
        result_path = _script_dir().joinpath(output_path, "results_all_tasks.json")
        jobs.append(
            {
                "t_fix": float(t_fix),
                "tag": tag,
                "config_path": config_path,
                "output_path": output_path,
                "result_path": result_path,
            }
        )

    return jobs


def _run_eval(config_path: Path, continue_on_error: bool) -> None:
    cmd = [sys.executable, "run_lm_eval.py", str(config_path)]
    print(f"\nRunning: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=_script_dir())
    if result.returncode != 0 and not continue_on_error:
        raise subprocess.CalledProcessError(result.returncode, cmd)
    if result.returncode != 0:
        print(f"[warn] lm-eval failed for {config_path} with exit code {result.returncode}")


def _task_metric(task_name: str, metric_overrides: dict[str, str]) -> str | None:
    return metric_overrides.get(task_name) or DEFAULT_TASK_METRICS.get(task_name)


def _numeric_metric_value(value) -> float | None:
    if isinstance(value, dict) and "value" in value:
        value = value["value"]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_task_score(
    all_results: dict,
    task_name: str,
    metric_overrides: dict[str, str],
) -> tuple[str | None, float | None]:
    result_key = "humaneval_instruct" if task_name == "humaneval" else task_name
    task_block = all_results.get(result_key)
    if not isinstance(task_block, dict):
        return None, None

    metric = _task_metric(result_key, metric_overrides)
    results = task_block.get("results", {})
    if not isinstance(results, dict):
        return metric, None

    preferred_nodes = [result_key]
    if result_key == "mmlu":
        preferred_nodes = ["mmlu", *preferred_nodes]

    if metric:
        for node_key in preferred_nodes:
            node = results.get(node_key)
            if isinstance(node, dict) and metric in node:
                return metric, _numeric_metric_value(node[metric])

        for node in results.values():
            if isinstance(node, dict) and metric in node:
                return metric, _numeric_metric_value(node[metric])

    fallback_metrics = (
        "exact_match,flexible-extract",
        "acc_norm,none",
        "acc,none",
        "pass@1,create_test",
    )
    for fallback_metric in fallback_metrics:
        for node_key in preferred_nodes:
            node = results.get(node_key)
            if isinstance(node, dict) and fallback_metric in node:
                return fallback_metric, _numeric_metric_value(node[fallback_metric])

    return metric, None


def _load_result_scores(
    result_path: Path,
    tasks: list[str],
    metric_overrides: dict[str, str],
) -> list[dict]:
    if not result_path.exists():
        return [
            {"task": task_name, "metric": _task_metric(task_name, metric_overrides), "score": None}
            for task_name in tasks
        ]

    with result_path.open("r", encoding="utf-8") as handle:
        all_results = json.load(handle)

    rows = []
    for task_name in tasks:
        metric, score = _extract_task_score(all_results, task_name, metric_overrides)
        rows.append({"task": task_name, "metric": metric, "score": score})
    return rows


def _write_summary_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["t_fix", "task", "metric", "score", "config_path", "result_path"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_summary(path: Path, rows: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib is not installed; skipped plot generation.")
        return

    by_task: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        if row["score"] in (None, ""):
            continue
        by_task.setdefault(row["task"], []).append((float(row["t_fix"]), float(row["score"])))

    if not by_task:
        print("[warn] no completed scores found; skipped plot generation.")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for task_name in sorted(by_task):
        points = sorted(by_task[task_name])
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        linewidth = 2.4 if task_name == "macro_average" else 1.6
        marker = "o" if task_name == "macro_average" else "s"
        ax.plot(xs, ys, marker=marker, linewidth=linewidth, label=task_name)

    ax.set_xlabel("t_fix")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def _summarize_results(
    jobs: list[dict],
    tasks: list[str],
    metric_overrides: dict[str, str],
    summary_csv: Path,
    plot_path: Path,
) -> None:
    rows = []
    for job in jobs:
        score_rows = _load_result_scores(job["result_path"], tasks, metric_overrides)
        completed_scores = []
        for score_row in score_rows:
            score = score_row["score"]
            if score is not None:
                completed_scores.append(score)
            rows.append(
                {
                    "t_fix": job["t_fix"],
                    "task": score_row["task"],
                    "metric": score_row["metric"],
                    "score": score,
                    "config_path": job["config_path"],
                    "result_path": job["result_path"],
                }
            )

        if completed_scores:
            rows.append(
                {
                    "t_fix": job["t_fix"],
                    "task": "macro_average",
                    "metric": "mean",
                    "score": sum(completed_scores) / len(completed_scores),
                    "config_path": job["config_path"],
                    "result_path": job["result_path"],
                }
            )

    _write_summary_csv(summary_csv, rows)
    print(f"Saved summary CSV: {summary_csv}")
    _plot_summary(plot_path, rows)


def _parse_metric_override(values: list[str]) -> dict[str, str]:
    overrides = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Metric override must be TASK=METRIC, got: {item}")
        task_name, metric = item.split("=", 1)
        overrides[task_name.strip()] = metric.strip()
    return overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate lm-eval configs for a LASER t_fix sweep, force "
            "epsilon_high=1.0, run each config, and plot accuracy vs t_fix."
        )
    )
    parser.add_argument(
        "base_config",
        help="Base eval config to copy, for example configs/comm/mixtral-e06-t03/...",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
        help=f"t_fix values to sweep. Default: {DEFAULT_THRESHOLDS}",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Directory for generated eval configs. Default: configs/generated/tfix/<base-run-name>",
    )
    parser.add_argument(
        "--results-root",
        default=None,
        help="Directory, relative to lm-eval unless absolute, for result folders. Default: ./tfix-sweeps/<base-run-name>",
    )
    parser.add_argument(
        "--overwrite-configs",
        action="store_true",
        help="Overwrite generated YAML configs if they already exist.",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Only write configs and summary paths; do not run lm-eval.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the summary CSV and plot from existing results.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue the sweep if one lm-eval run fails.",
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=[],
        metavar="TASK=METRIC",
        help="Override score metric for a task. Can be passed multiple times.",
    )
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Summary CSV path. Default: <results-root>/accuracy_vs_tfix.csv",
    )
    parser.add_argument(
        "--plot",
        default=None,
        help="Plot path. Default: <results-root>/accuracy_vs_tfix.pdf",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    lm_eval_dir = _script_dir()
    base_config_path = _resolve_path(args.base_config)
    base_config = _load_yaml(base_config_path)
    run_name = _base_run_name(base_config, base_config_path)

    config_dir = (
        _resolve_path(args.config_dir, lm_eval_dir)
        if args.config_dir
        else lm_eval_dir.joinpath("configs", "generated", "tfix", run_name)
    )
    results_root = args.results_root or f"./tfix-sweeps/{run_name}"
    results_root_path = _resolve_path(results_root, lm_eval_dir)
    summary_csv = _resolve_path(args.summary_csv, lm_eval_dir) if args.summary_csv else results_root_path.joinpath("accuracy_vs_tfix.csv")
    plot_path = _resolve_path(args.plot, lm_eval_dir) if args.plot else results_root_path.joinpath("accuracy_vs_tfix.pdf")

    tasks = base_config.get("evaluation", {}).get("tasks", [])
    if isinstance(tasks, str):
        tasks = [task.strip() for task in tasks.split(",") if task.strip()]
    if not tasks:
        raise ValueError("Base config must define evaluation.tasks")

    metric_overrides = _parse_metric_override(args.metric)
    thresholds = sorted(dict.fromkeys(float(value) for value in args.thresholds))

    jobs = _generate_configs(
        base_config=base_config,
        base_config_path=base_config_path,
        config_dir=config_dir,
        results_root=results_root,
        thresholds=thresholds,
        overwrite=args.overwrite_configs,
    )

    print(f"Generated {len(jobs)} configs in {config_dir}")
    print("Sweep settings: epsilon_high=1.0 for early/middle/final")

    if not args.generate_only and not args.plot_only:
        for job in jobs:
            if job["result_path"].exists():
                print(f"[skip] existing result: {job['result_path']}")
                continue

            output_dir = lm_eval_dir.joinpath(job["output_path"])
            if output_dir.exists():
                print(
                    "[skip] output directory exists without results_all_tasks.json: "
                    f"{output_dir}"
                )
                print("       remove or rename it before rerunning this threshold.")
                continue

            _run_eval(job["config_path"], args.continue_on_error)

    _summarize_results(
        jobs=jobs,
        tasks=tasks,
        metric_overrides=metric_overrides,
        summary_csv=summary_csv,
        plot_path=plot_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
