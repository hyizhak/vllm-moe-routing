#!/usr/bin/env python3
"""Summarize relative LASER serving wins from run_m_sweep outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from utils.laser_common import (
    DATASET_CHOICES,
    LASER_MODE_CONFIG,
    MODEL_ROUTING_CONFIGS,
    THROUGHPUT_MODEL_LASER_CM,
    infer_step_records,
    load_benchmark_records_from_dir,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_ROOT = SCRIPT_DIR / "new-results"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "analysis"
DEFAULT_COMM_LOG_DIR = SCRIPT_DIR / "balancing_log"

GROUP_KEYS = (
    "dataset",
    "input_len",
    "output_len",
    "concurrency",
    "num_prompts",
    "arrival_rate",
    "request_duration",
    "warmup_prompts",
)

HIGHER_IS_BETTER = (
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "completed",
    "request_goodput",
    "slo_attainment",
)

LOWER_IS_BETTER = (
    "ttft",
    "tpot",
    "e2el",
    "p99_ttft",
    "p99_tpot",
    "p99_e2el",
    "prefill_time",
    "decode_time",
    "infer_time",
)

# Keep the public summary column names stable while using the per-request
# median latency statistics stored in each benchmark record. ``--stat`` then
# controls how repeated runs are aggregated; it must not silently select the
# per-run mean latency fields.
LOWER_METRIC_SOURCES = {
    "ttft": "median_ttft",
    "tpot": "median_tpot",
    "e2el": "median_e2el",
}

BASE_COLUMNS = [
    "model",
    "variant",
    "m_choices",
    "dataset",
    "input_len",
    "output_len",
    "concurrency",
    "num_prompts",
    "arrival_rate",
    "request_duration",
    "warmup_prompts",
    "stat",
    "baseline_variant",
    "baseline_repeats",
    "laser_repeats",
]


def parse_int_items(values: list[str] | None) -> list[int] | None:
    if values is None:
        return None
    out: list[int] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.append(int(part))
    return out


def parse_labeled_dir(value: str) -> tuple[str | None, Path]:
    if "=" not in value:
        return None, Path(value)
    label, path = value.split("=", 1)
    label = label.strip() or None
    return label, Path(path)


def parallelism_candidates(label: str) -> list[str]:
    candidates = [label]
    deepep_ll_suffix = "-deepep-ll"
    if label.endswith(deepep_ll_suffix):
        candidates.append(label[: -len(deepep_ll_suffix)])
    elif label.startswith("dpep"):
        candidates.append(f"{label}{deepep_ll_suffix}")
    return list(dict.fromkeys(candidates))


def first_existing_dir(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_dir():
            return path
    return None


def discover_default_dirs(
    *,
    result_root: Path,
    model: str,
    model_tag: str,
    parallelism_label: str,
    baseline_kind: str,
    mode: str,
    max_candidates: int | None,
    m_values: list[int] | None,
) -> tuple[Path, list[tuple[str, int | None, Path]]]:
    p_candidates = parallelism_candidates(parallelism_label)
    vanilla_baseline_dirs = [
        result_root / f"{model_tag}-{p}-results"
        for p in p_candidates
    ]
    topk_baseline_dirs = [
        result_root / f"{model_tag}-topk-{p}-results"
        for p in p_candidates
    ]
    if baseline_kind == "vanilla":
        baseline_candidates = vanilla_baseline_dirs
    elif baseline_kind == "topk":
        baseline_candidates = topk_baseline_dirs
    else:
        raise ValueError(f"Unsupported baseline kind: {baseline_kind}")

    baseline_dir = first_existing_dir(baseline_candidates)
    if baseline_dir is None:
        tried = ", ".join(str(path) for path in baseline_candidates)
        raise FileNotFoundError(
            f"No {baseline_kind} baseline result directory found. Tried: {tried}"
        )

    if max_candidates is None:
        max_candidates = THROUGHPUT_MODEL_LASER_CM.get(
            model,
            {},
        ).get("c")
    if max_candidates is None:
        max_candidates = MODEL_ROUTING_CONFIGS[model]["laser_common_params"][
            "max_candidates"
        ]

    if m_values is None:
        m_values = THROUGHPUT_MODEL_LASER_CM.get(model, {}).get("m_list")
    if m_values is None:
        m_values = MODEL_ROUTING_CONFIGS[model]["candidate_m_values"]

    folder_prefix = LASER_MODE_CONFIG[mode]["folder_prefix"]
    laser_dirs: list[tuple[str, int | None, Path]] = []
    for m_value in m_values:
        run_dir = first_existing_dir(
            [
                result_root
                / f"{model_tag}-{folder_prefix}-{max_candidates}-{m_value}-{p}-results"
                for p in p_candidates
            ]
        )
        if run_dir is None:
            continue
        label = f"{folder_prefix}-{max_candidates}-{m_value}"
        laser_dirs.append((label, m_value, run_dir))

    if not laser_dirs:
        raise FileNotFoundError(
            f"No LASER result directories found for {model_tag}/{mode} in {result_root}"
        )
    return baseline_dir, laser_dirs


def repeat_sort_key(path: Path) -> tuple[int, int | str]:
    suffix = path.name.removeprefix("repeat-")
    try:
        return (0, int(suffix))
    except ValueError:
        return (1, suffix)


def load_records_from_tree(
    result_dir: Path,
    *,
    include_root_with_repeats: bool,
) -> list[dict[str, Any]]:
    repeat_dirs = sorted(
        [
            path for path in result_dir.iterdir()
            if path.is_dir() and path.name.startswith("repeat-")
        ],
        key=repeat_sort_key,
    )
    records: list[dict[str, Any]] = []

    def add_records(path: Path, repeat: str) -> None:
        for record in load_benchmark_records_from_dir(path):
            record = dict(record)
            record["repeat"] = repeat
            record["source_dir"] = str(path)
            records.append(record)

    if include_root_with_repeats or not repeat_dirs:
        add_records(result_dir, "root")
    for repeat_dir in repeat_dirs:
        add_records(repeat_dir, repeat_dir.name.removeprefix("repeat-"))
    return records


def normalize_filter(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    return text.replace("/", "_")


def filter_records(
    records: list[dict[str, Any]],
    dataset_filter: str | None,
) -> list[dict[str, Any]]:
    dataset_filter = normalize_filter(dataset_filter)
    if dataset_filter is None:
        return records
    return [
        record for record in records
        if dataset_filter in str(record.get("dataset", ""))
    ]


def group_key(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(record.get(key) for key in GROUP_KEYS)


def finite_number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def aggregate_values(
    records: list[dict[str, Any]],
    metric: str,
    stat: str,
) -> float | None:
    values = [
        value for value in (finite_number(record.get(metric)) for record in records)
        if value is not None
    ]
    if not values:
        return None
    if stat == "mean":
        return mean(values)
    return median(values)


def pct_change(new: float | None, base: float | None) -> float | None:
    if new is None or base is None or base == 0:
        return None
    return (new / base - 1.0) * 100.0


def pct_reduction(new: float | None, base: float | None) -> float | None:
    if new is None or base is None or base == 0:
        return None
    return (1.0 - new / base) * 100.0


def format_float(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def summarize_serving(
    *,
    model: str,
    baseline_variant: str,
    baseline_records: list[dict[str, Any]],
    laser_runs: list[tuple[str, int | None, list[dict[str, Any]]]],
    stat: str,
) -> list[dict[str, Any]]:
    baseline_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in baseline_records:
        baseline_by_key[group_key(record)].append(record)

    rows: list[dict[str, Any]] = []
    for variant, m_value, records in laser_runs:
        laser_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            laser_by_key[group_key(record)].append(record)

        for key, base_rows in sorted(baseline_by_key.items(), key=lambda item: item[0]):
            laser_rows = laser_by_key.get(key)
            if not laser_rows:
                continue

            key_values = dict(zip(GROUP_KEYS, key))
            row: dict[str, Any] = {
                "model": model,
                "variant": variant,
                "m_choices": m_value,
                **key_values,
                "stat": stat,
                "baseline_variant": baseline_variant,
                "baseline_repeats": len(base_rows),
                "laser_repeats": len(laser_rows),
                # Benches flagged by run_sweep's health gate (intermittent
                # node slowdown episodes); a nonzero count means this cell's
                # numbers compare a degraded server against a healthy one.
                "baseline_contaminated": sum(
                    1 for r in base_rows if r.get("health_contaminated")
                ),
                "laser_contaminated": sum(
                    1 for r in laser_rows if r.get("health_contaminated")
                ),
            }

            for metric in HIGHER_IS_BETTER:
                base_value = aggregate_values(base_rows, metric, stat)
                laser_value = aggregate_values(laser_rows, metric, stat)
                row[f"baseline_{metric}"] = base_value
                row[f"laser_{metric}"] = laser_value
                row[f"{metric}_gain_pct"] = pct_change(laser_value, base_value)

            for metric in LOWER_IS_BETTER:
                source_metric = LOWER_METRIC_SOURCES.get(metric, metric)
                base_value = aggregate_values(base_rows, source_metric, stat)
                laser_value = aggregate_values(laser_rows, source_metric, stat)
                row[f"baseline_{metric}"] = base_value
                row[f"laser_{metric}"] = laser_value
                row[f"{metric}_reduction_pct"] = pct_reduction(laser_value, base_value)

            rows.append(row)

    return rows


def serving_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    metric_cols: list[str] = []
    for metric in HIGHER_IS_BETTER:
        metric_cols.extend([
            f"baseline_{metric}",
            f"laser_{metric}",
            f"{metric}_gain_pct",
        ])
    for metric in LOWER_IS_BETTER:
        metric_cols.extend([
            f"baseline_{metric}",
            f"laser_{metric}",
            f"{metric}_reduction_pct",
        ])
    extras = sorted(
        set().union(*(row.keys() for row in rows))
        - set(BASE_COLUMNS)
        - set(metric_cols)
    )
    return [*BASE_COLUMNS, *metric_cols, *extras]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_float(row.get(key)) for key in fieldnames})


def best_rows(
    rows: list[dict[str, Any]], metric: str, limit: int
) -> list[dict[str, Any]]:
    valid = [
        row for row in rows
        if finite_number(row.get(metric)) is not None
    ]
    return sorted(valid, key=lambda row: float(row[metric]), reverse=True)[:limit]


def row_label(row: dict[str, Any]) -> str:
    label = (
        f"{row['variant']} @ ar={row['arrival_rate']} "
        f"({row['dataset']}, {row['stat']}, n={row['baseline_repeats']}/"
        f"{row['laser_repeats']})"
    )
    if row.get("baseline_contaminated") or row.get("laser_contaminated"):
        label += " [CONTAMINATED]"
    return label


def summarize_remote_logs(
    *,
    model: str,
    mode: str,
    max_candidates: int | None,
    m_values: list[int] | None,
    comm_log_dir: Path,
    max_step_frac: float,
) -> list[dict[str, Any]]:
    if not comm_log_dir.is_dir() or model not in MODEL_ROUTING_CONFIGS:
        return []

    if max_candidates is None:
        max_candidates = MODEL_ROUTING_CONFIGS[model]["laser_common_params"][
            "max_candidates"
        ]
    if m_values is None:
        m_values = MODEL_ROUTING_CONFIGS[model]["candidate_m_values"]

    warmup_steps = int(MODEL_ROUTING_CONFIGS[model].get("warmup_steps", 0))
    folder_prefix = LASER_MODE_CONFIG[mode]["folder_prefix"]
    rows: list[dict[str, Any]] = []

    def remote_fraction_for(path: Path) -> tuple[float, int] | None:
        if not path.exists():
            return None
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        records = infer_step_records(records)
        if not records:
            return None
        max_step = max(int(record.get("step", 0)) for record in records)
        step_cutoff = int(max_step * max_step_frac)
        records = [
            record for record in records
            if int(record.get("step", 0)) > warmup_steps
            and int(record.get("step", 0)) <= step_cutoff
        ]
        remote = sum(float(record.get("laser_remote_assignments", 0.0))
                     for record in records)
        total = sum(float(record.get("laser_total_assignments", 0.0))
                    for record in records)
        if total <= 0:
            return None
        return remote / total, len(records)

    for dataset in DATASET_CHOICES:
        topk_path = comm_log_dir / f"{model}-{dataset}-topk_moe_chunked_log.jsonl"
        topk = remote_fraction_for(topk_path)
        if topk is None:
            continue
        topk_fraction, topk_records = topk
        rows.append({
            "model": model,
            "dataset": dataset,
            "variant": "topk",
            "m_choices": "",
            "remote_fraction": topk_fraction,
            "remote_reduction_vs_topk_pct": 0.0,
            "records": topk_records,
        })
        for m_value in m_values:
            laser_path = (
                comm_log_dir
                / f"{model}-{dataset}-{folder_prefix}-{max_candidates}-{m_value}"
                "_moe_chunked_log.jsonl"
            )
            laser = remote_fraction_for(laser_path)
            if laser is None:
                continue
            laser_fraction, laser_records = laser
            rows.append({
                "model": model,
                "dataset": dataset,
                "variant": f"{folder_prefix}-{max_candidates}-{m_value}",
                "m_choices": m_value,
                "remote_fraction": laser_fraction,
                "remote_reduction_vs_topk_pct": (
                    1.0 - laser_fraction / topk_fraction
                ) * 100.0 if topk_fraction else None,
                "records": laser_records,
            })
    return rows


def write_markdown(
    path: Path,
    *,
    serving_rows: list[dict[str, Any]],
    serving_csv: Path,
    remote_rows: list[dict[str, Any]],
    remote_csv: Path | None,
    limit: int,
) -> None:
    lines = [
        "# LASER Win Summary",
        "",
        f"Serving CSV: `{serving_csv}`",
        "",
    ]

    if not serving_rows:
        lines.extend(["No matched serving rows found.", ""])
    else:
        sections = [
            ("Best Output Throughput Gain", "output_throughput_gain_pct", "%"),
            (
                "Best Total Token Throughput Gain",
                "total_token_throughput_gain_pct",
                "%",
            ),
            ("Best TPOT Reduction", "tpot_reduction_pct", "%"),
            ("Best E2E Reduction", "e2el_reduction_pct", "%"),
            ("Best TTFT Reduction", "ttft_reduction_pct", "%"),
        ]
        for title, metric, suffix in sections:
            lines.extend([f"## {title}", ""])
            rows = best_rows(serving_rows, metric, limit)
            if not rows:
                lines.extend(["No finite rows.", ""])
                continue
            lines.append("| Setting | Delta | Baseline | LASER |")
            lines.append("| --- | ---: | ---: | ---: |")
            base_metric = (
                metric.removesuffix("_gain_pct")
                if metric.endswith("_gain_pct")
                else metric.removesuffix("_reduction_pct")
            )
            for row in rows:
                lines.append(
                    "| "
                    f"{row_label(row)} | "
                    f"{float(row[metric]):.2f}{suffix} | "
                    f"{format_float(row.get('baseline_' + base_metric))} | "
                    f"{format_float(row.get('laser_' + base_metric))} |"
                )
            lines.append("")

    if remote_rows and remote_csv is not None:
        lines.extend([
            "## Remote Fraction",
            "",
            f"Remote CSV: `{remote_csv}`",
            "",
            "| Dataset | Variant | Remote Fraction | Reduction vs Top-k |",
            "| --- | --- | ---: | ---: |",
        ])
        for row in sorted(
            remote_rows,
            key=lambda item: (
                str(item["dataset"]),
                0 if item["variant"] == "topk" else 1,
                str(item["variant"]),
            ),
        ):
            reduction = row.get("remote_reduction_vs_topk_pct")
            lines.append(
                "| "
                f"{row['dataset']} | {row['variant']} | "
                f"{float(row['remote_fraction']):.4f} | "
                f"{'' if reduction is None else f'{float(reduction):.2f}%'} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare LASER run_m_sweep result directories against the matching "
            "vanilla/top-k baseline and write relative win tables."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--parallelism-label", default="dpep2-deepep-ll")
    parser.add_argument(
        "--baseline-kind",
        choices=("vanilla", "topk"),
        default="vanilla",
        help=(
            "Default baseline directory family to compare against. "
            "Use topk for {model}-topk-{parallelism}-results."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=tuple(LASER_MODE_CONFIG),
        default="comm-only",
    )
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--m-values", nargs="+", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument(
        "--laser-dir",
        action="append",
        default=None,
        help="LASER result dir, optionally LABEL=PATH. May be repeated.",
    )
    parser.add_argument(
        "--include-root-with-repeats",
        action="store_true",
        help="Include root JSON files even when repeat-N directories exist.",
    )
    parser.add_argument("--stat", choices=("median", "mean"), default="median")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument(
        "--comm-log-dir",
        type=Path,
        default=DEFAULT_COMM_LOG_DIR,
        help="Directory with *_moe_chunked_log.jsonl files for remote fraction.",
    )
    parser.add_argument(
        "--no-remote-logs",
        action="store_true",
        help="Skip remote-fraction summaries from balancing logs.",
    )
    parser.add_argument("--max-step-frac", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    m_values = parse_int_items(args.m_values)
    model_tag = args.model_tag or args.model

    if args.baseline_dir is not None:
        baseline_dir = args.baseline_dir
        laser_dirs: list[tuple[str, int | None, Path]] = []
        if not args.laser_dir:
            raise ValueError("--laser-dir is required with --baseline-dir")
        for raw_dir in args.laser_dir:
            label, path = parse_labeled_dir(raw_dir)
            label = label or path.name.removesuffix("-results")
            m_match = None
            for part in label.split("-"):
                if part.isdigit():
                    m_match = int(part)
            laser_dirs.append((label, m_match, path))
        baseline_variant = "custom"
    else:
        baseline_dir, laser_dirs = discover_default_dirs(
            result_root=args.result_root,
            model=args.model,
            model_tag=model_tag,
            parallelism_label=args.parallelism_label,
            baseline_kind=args.baseline_kind,
            mode=args.mode,
            max_candidates=args.max_candidates,
            m_values=m_values,
        )
        baseline_variant = args.baseline_kind

    baseline_records = filter_records(
        load_records_from_tree(
            baseline_dir,
            include_root_with_repeats=args.include_root_with_repeats,
        ),
        args.dataset,
    )
    laser_runs = [
        (
            label,
            m_value,
            filter_records(
                load_records_from_tree(
                    path,
                    include_root_with_repeats=args.include_root_with_repeats,
                ),
                args.dataset,
            ),
        )
        for label, m_value, path in laser_dirs
    ]

    serving_rows = summarize_serving(
        model=args.model,
        baseline_variant=baseline_variant,
        baseline_records=baseline_records,
        laser_runs=laser_runs,
        stat=args.stat,
    )
    if not serving_rows:
        raise SystemExit("No matched baseline/LASER serving rows found.")

    if args.output_prefix:
        prefix = args.output_prefix
    elif baseline_variant == "vanilla":
        prefix = f"{model_tag}_{args.parallelism_label}_{args.mode}_{args.stat}"
    else:
        prefix = (
            f"{model_tag}_{args.parallelism_label}_{args.mode}_"
            f"vs_{baseline_variant}_{args.stat}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    serving_csv = args.output_dir / f"{prefix}_serving_wins.csv"
    write_csv(serving_csv, serving_rows, serving_fieldnames(serving_rows))

    remote_rows: list[dict[str, Any]] = []
    remote_csv: Path | None = None
    if not args.no_remote_logs:
        remote_rows = summarize_remote_logs(
            model=args.model,
            mode=args.mode,
            max_candidates=args.max_candidates,
            m_values=m_values,
            comm_log_dir=args.comm_log_dir,
            max_step_frac=args.max_step_frac,
        )
        if remote_rows:
            remote_csv = args.output_dir / f"{prefix}_remote_fraction.csv"
            write_csv(
                remote_csv,
                remote_rows,
                [
                    "model",
                    "dataset",
                    "variant",
                    "m_choices",
                    "remote_fraction",
                    "remote_reduction_vs_topk_pct",
                    "records",
                ],
            )

    markdown_path = args.output_dir / f"{prefix}_summary.md"
    write_markdown(
        markdown_path,
        serving_rows=serving_rows,
        serving_csv=serving_csv,
        remote_rows=remote_rows,
        remote_csv=remote_csv,
        limit=args.top_k,
    )

    print(f"Wrote serving summary: {serving_csv}")
    if remote_csv is not None:
        print(f"Wrote remote summary: {remote_csv}")
    print(f"Wrote markdown summary: {markdown_path}")


if __name__ == "__main__":
    main()
