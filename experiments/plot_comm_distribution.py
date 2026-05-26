import argparse
import glob
import itertools
import json
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm


LOG_DIR = "balancing_log"
PLOT_DIR = "plots"
SCORE_DIR = "../lm-eval"

DATASET_CHOICES = ["gsm8k", "arc_easy", "arc_challenge", "mmlu", "humaneval"]

MODEL_NUM_LAYERS = {
    "mixtral": 32,
    "deepseek": 27,
    "qwen": 48,
}

SCORE_METRIC_KEY = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "mmlu": "acc,none",
    "humaneval_instruct": "pass@1,create_test",
}

BASELINE_COLOR = "navy"
LASER_COLOR = "orangered"
PLOT_FIGSIZE = (6, 6)
MV_MARKERS = ["s", "^", "v", "D", "P", "X"]
MV_LINESTYLES = ["--", "-.", ":"]
MV_MARKERSIZE = 5.5
MV_LINEWIDTH = 1.3
IAGG_MARKERSIZE = 10
IAGG_LINEWIDTH = 2.5
SCORE_MARKERSIZE = 6.5
SCORE_LINEWIDTH = 1.5
LEGEND_MARKERSIZE = 10
LEGEND_LINEWIDTH = 2.5
MARKER_EDGEWIDTH = 0.8
MARKER_EDGECOLOR = "gray"
LEGEND_COLUMNSPACING = 1.2
LEGEND_HANDLELENGTH = 2.0
LEGEND_HANDLETEXTPAD = 0.5
LEGEND_BORDERAXESPAD = 0.0


def _set_plot_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    fm.fontManager.addfont("utils/times-new-roman/times.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesbd.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesbi.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesi.ttf")

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "xtick.labelsize": 32,
        "ytick.labelsize": 32,
        "axes.labelsize": 36,
    })


def _set_mv_layer_plot_style():
    _set_plot_style()


def _infer_step_from_layer_reset(records: list[dict]) -> list[dict]:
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


def _load_records(
    path: str,
    warmup_steps: int,
    max_step_frac: float,
    layer: Optional[int],
) -> list[dict]:
    if not os.path.exists(path):
        return []

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    step_records = _infer_step_from_layer_reset(records)
    if step_records:
        max_step = max(record.get("step", 0) for record in step_records)
        step_cutoff = int(max_step * max_step_frac)
        records = [
            record
            for record in step_records
            if record.get("step", 0) > warmup_steps
            and record.get("step", 0) <= step_cutoff
        ]

    if layer is not None:
        records = [record for record in records if record.get("layer") == layer]

    return records


def _mode_prefix(model: str, dataset: str, mode: str) -> str:
    if mode == "topk":
        return f"{model}-{dataset}-topk"
    if mode == "comm-only":
        return f"{model}-{dataset}-laser-comm-only-"
    if mode == "comm":
        return f"{model}-{dataset}-laser-comm-"
    return f"{model}-{dataset}-laser-"


def _spec_tag(spec: dict) -> str:
    mode_tag = spec["mode"].replace("-", "_")
    if spec["mode"] == "topk":
        return mode_tag
    return f"{mode_tag}_c{spec['c']}_m{spec['m']}"


def _default_prefix(spec: dict) -> str:
    return f"{spec['model']}_{spec['dataset']}_{_spec_tag(spec)}"


def _spec_label(spec: dict, include_mode: bool) -> str:
    if spec["mode"] == "topk":
        return "Top-k baseline"

    prefix = "LASER"
    if include_mode and spec["mode"] == "comm-only":
        prefix = "LASER comm-only"
    elif include_mode and spec["mode"] == "comm":
        prefix = "LASER comm"

    return f"{prefix} (c={spec['c']}, m={spec['m']})"


def _tfix_tag(value: float) -> str:
    return ("%g" % value).replace(".", "p")


def _load_score_from_json(path: str, dataset_key: str) -> float | None:
    if dataset_key == "humaneval":
        dataset_key = "humaneval_instruct"

    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None

    metric = SCORE_METRIC_KEY.get(dataset_key)
    if metric is None:
        return None

    try:
        node = obj[dataset_key] if dataset_key in obj else obj
        val = node["results"][dataset_key][metric]
        if isinstance(val, dict) and "value" in val:
            val = val["value"]
        return float(val)
    except Exception:
        return None


def _first_existing_path(paths: list[str]) -> str | None:
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def _baseline_score_path(model: str) -> str | None:
    return _first_existing_path([
        os.path.join(SCORE_DIR, f"{model}-results", "results_all_tasks.json"),
        os.path.join(SCORE_DIR, "results", f"{model}-results", "results_all_tasks.json"),
    ])


def _tfix_score_path(spec: dict, tfix: float = 0.4) -> str | None:
    if spec["mode"] == "topk" or spec["c"] is None or spec["m"] is None:
        return None

    run_name = (
        f"{spec['model']}-laser-comm-only-e06-t03-"
        f"{spec['c']}-{spec['m']}"
    )
    result_name = f"tfix-{_tfix_tag(tfix)}-eps1-results"
    return _first_existing_path([
        os.path.join(
            SCORE_DIR,
            "tfix-sweeps",
            run_name,
            result_name,
            "results_all_tasks.json",
        ),
        os.path.join(
            SCORE_DIR,
            f"{run_name}-results",
            "results_all_tasks.json",
        ),
    ])


def _spec_from_path(
    path: str,
    model: str,
    dataset: str,
    mode: str,
) -> Optional[dict]:
    basename = os.path.basename(path)
    suffix = "_moe_chunked_log.jsonl"

    if mode == "topk":
        expected = f"{model}-{dataset}-topk{suffix}"
        if basename != expected:
            return None
        return {
            "path": path,
            "model": model,
            "dataset": dataset,
            "mode": mode,
            "c": None,
            "m": None,
        }

    prefix = _mode_prefix(model, dataset, mode)
    if not basename.startswith(prefix) or not basename.endswith(suffix):
        return None

    tail = basename[len(prefix):-len(suffix)]
    parts = tail.split("-")
    if len(parts) != 2:
        return None
    try:
        c_val = int(parts[0])
        m_val = int(parts[1])
    except ValueError:
        return None

    return {
        "path": path,
        "model": model,
        "dataset": dataset,
        "mode": mode,
        "c": c_val,
        "m": m_val,
    }


def _discover_log_specs(args: argparse.Namespace) -> list[dict]:
    if args.log_file:
        return [{
            "path": args.log_file,
            "model": args.model,
            "dataset": args.dataset,
            "mode": args.mode,
            "c": None,
            "m": None,
        }]

    if not args.model or not args.dataset:
        raise ValueError("--model and --dataset are required when --log-file is not set")

    modes = ["topk", "laser", "comm", "comm-only"] if args.mode == "all" else [
        "topk",
        args.mode,
    ]
    specs = []
    seen_paths = set()
    for mode in modes:
        if mode == "topk":
            candidates = [os.path.join(
                LOG_DIR,
                f"{args.model}-{args.dataset}-topk_moe_chunked_log.jsonl",
            )]
        else:
            candidates = glob.glob(
                os.path.join(
                    LOG_DIR,
                    f"{_mode_prefix(args.model, args.dataset, mode)}*"
                    "_moe_chunked_log.jsonl",
                )
            )

        for path in candidates:
            if not os.path.exists(path):
                continue
            if path in seen_paths:
                continue
            spec = _spec_from_path(path, args.model, args.dataset, mode)
            if spec is None:
                continue
            specs.append(spec)
            seen_paths.add(path)

    mode_order = {"topk": 0, "laser": 1, "comm": 2, "comm-only": 3}
    return sorted(
        specs,
        key=lambda spec: (
            mode_order.get(spec["mode"], 99),
            -1 if spec["c"] is None else spec["c"],
            -1 if spec["m"] is None else spec["m"],
            spec["path"],
        ),
    )


def _gini(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=np.float64).flatten()
    vals = vals[vals >= 0]
    if vals.size == 0:
        return 0.0
    mean = float(vals.mean())
    if mean == 0.0:
        return 0.0
    sorted_vals = np.sort(vals)
    n = sorted_vals.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float(
        (2.0 * np.sum(index * sorted_vals) / (n * np.sum(sorted_vals)))
        - (n + 1.0) / n
    )


def _records_to_distribution_df(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        counts = record.get("gpu_node_assignment_counts")
        if counts is None:
            counts = record.get("laser_gpu_node_assignment_counts")
        if counts is None:
            continue

        counts = [float(value) for value in counts]
        total = sum(counts)
        node_count = int(record.get("gpu_node_count", len(counts)))
        for node_idx, count in enumerate(counts):
            rows.append({
                "step": int(record.get("step", 0)),
                "layer": int(record.get("layer", -1)),
                "logger_gpu_node": int(record.get("gpu_node_rank", -1)),
                "gpu_node": node_idx,
                "gpu_node_count": node_count,
                "assignments": count,
                "fraction": count / max(total, 1.0),
                "laser_remote_fraction": record.get("laser_remote_fraction"),
                "laser_comm_cost_only": bool(
                    record.get("laser_comm_cost_only", False)
                ),
                "laser_enable_locality": bool(
                    record.get("laser_enable_locality", False)
                ),
                "expert_placement_strategy": record.get(
                    "expert_placement_strategy",
                    "linear",
                ),
            })

    return pd.DataFrame(rows)


def _records_to_layer_comm_df(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        counts = record.get("gpu_node_assignment_counts")
        if counts is None:
            counts = record.get("laser_gpu_node_assignment_counts")
        counts = [float(value) for value in counts] if counts is not None else []

        src_rank = int(record.get("gpu_node_rank", -1))
        remote_assignments = record.get("laser_remote_assignments")
        if remote_assignments is None:
            if counts and 0 <= src_rank < len(counts):
                remote_assignments = sum(counts) - counts[src_rank]
            elif counts:
                remote_assignments = sum(counts)
            else:
                continue

        total_assignments = record.get("laser_total_assignments")
        if total_assignments is None:
            total_assignments = sum(counts)

        rows.append({
            "step": int(record.get("step", 0)),
            "layer": int(record.get("layer", -1)),
            "src_rank": src_rank,
            "tokens_sent": float(remote_assignments),
            "total_assignments": float(total_assignments),
        })

    if not rows:
        return pd.DataFrame(
            columns=[
                "step",
                "layer",
                "tokens_sent",
                "total_assignments",
                "remote_fraction",
            ]
        )

    per_src = (
        pd.DataFrame(rows)
        .groupby(["step", "layer", "src_rank"], as_index=False)
        .mean(numeric_only=True)
    )
    layer_comm = (
        per_src.groupby(["step", "layer"], as_index=False)[
            ["tokens_sent", "total_assignments"]
        ]
        .sum()
        .sort_values(["step", "layer"])
    )
    layer_comm["remote_fraction"] = (
        layer_comm["tokens_sent"] / layer_comm["total_assignments"].clip(lower=1.0)
    )
    return layer_comm


def _layer_comm_mean_df(layer_comm_df: pd.DataFrame) -> pd.DataFrame:
    if layer_comm_df.empty:
        return pd.DataFrame()
    return (
        layer_comm_df.groupby("layer", as_index=False)[
            ["tokens_sent", "total_assignments", "remote_fraction"]
        ]
        .mean()
        .sort_values("layer")
    )


def _infer_num_layers(df: pd.DataFrame, model: Optional[str]) -> int:
    if model in MODEL_NUM_LAYERS:
        return MODEL_NUM_LAYERS[model]
    if df.empty or "layer" not in df:
        return 0
    return int(df["layer"].max()) + 1


def _save_layer_metric_legend_only(
    legend_specs: list[dict],
    out_path: str,
) -> None:
    if not legend_specs:
        return

    _set_mv_layer_plot_style()

    ncol = len(legend_specs) if len(legend_specs) <= 6 else 6
    nrow = (len(legend_specs) + ncol - 1) // ncol
    fig_width = max(10.5, 1.9 * ncol)
    fig_height = max(1.0, 0.65 * nrow)

    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111)

    handles = []
    labels = []
    for spec in legend_specs:
        handle, = ax.plot(
            [],
            [],
            marker=spec["marker"],
            linestyle=spec["linestyle"],
            color=spec["color"],
            linewidth=LEGEND_LINEWIDTH,
            markersize=LEGEND_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=spec["label"],
        )
        handles.append(handle)
        labels.append(spec["label"])

    ax.axis("off")
    ax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=False,
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
    )

    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def _plot_layer_remote_fraction_vs_layer(
    layer_comm_df: pd.DataFrame,
    out_path: str,
    legend_path: str,
    num_layers: int,
    title: Optional[str],
) -> bool:
    series = _layer_remote_fraction_series(layer_comm_df)
    if series.empty:
        return False

    _set_mv_layer_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")
    style = {
        "color": "navy",
        "marker": "o",
        "linestyle": "-",
        "label": "Remote fraction",
    }
    ax.plot(
        series.index,
        series.values,
        c=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        markersize=MV_MARKERSIZE,
        linewidth=MV_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label=style["label"],
        zorder=10,
    )

    ax.set_xlabel("Layer")
    ax.set_ylabel("Remote fraction")
    if num_layers > 0:
        ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))
    ax.set_ylim(0.3, 0.55)
    if title:
        ax.set_title(title)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    _save_layer_metric_legend_only([style], legend_path)
    return True


def _layer_remote_fraction_series(layer_comm_df: pd.DataFrame) -> pd.Series:
    if layer_comm_df.empty:
        return pd.Series(dtype=np.float64)

    return layer_comm_df.groupby("layer")["remote_fraction"].mean().sort_index()


def _set_padded_y_limits(ax, values: list[np.ndarray]) -> None:
    finite_values = []
    for value_array in values:
        arr = np.asarray(value_array, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            finite_values.append(arr)
    if not finite_values:
        return

    all_values = np.concatenate(finite_values)
    ymin = float(all_values.min())
    ymax = float(all_values.max())
    if ymin == ymax:
        pad = max(abs(ymax) * 0.05, 1.0)
    else:
        pad = (ymax - ymin) * 0.12
    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)


def _plot_remote_fraction_summary_vs_layer(
    run_summaries: list[dict],
    out_path: str,
    legend_path: str,
    num_layers: int,
) -> bool:
    series_by_run = []
    for summary in run_summaries:
        series = _layer_remote_fraction_series(summary["layer_comm_df"])
        if not series.empty:
            series_by_run.append((summary["spec"], series))

    if not series_by_run:
        return False

    _set_mv_layer_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)
    include_mode = len({spec["mode"] for spec, _ in series_by_run}) > 1
    legend_specs = []
    laser_idx = 0

    for spec, series in series_by_run:
        label = _spec_label(spec, include_mode)
        if spec["mode"] == "topk":
            style = {
                "color": "navy",
                "marker": "o",
                "linestyle": "-",
            }
            ax.plot(
                series.index,
                series.values,
                c=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                markersize=MV_MARKERSIZE,
                linewidth=MV_LINEWIDTH,
                markeredgewidth=MARKER_EDGEWIDTH,
                markeredgecolor=MARKER_EDGECOLOR,
                label=label,
                zorder=10,
            )
        else:
            style = {
                "color": colors[laser_idx % len(colors)],
                "marker": next(markers),
                "linestyle": next(linestyles),
            }
            laser_idx += 1
            ax.plot(
                series.index,
                series.values,
                marker=style["marker"],
                linestyle=style["linestyle"],
                color=style["color"],
                linewidth=MV_LINEWIDTH,
                markersize=MV_MARKERSIZE,
                markeredgewidth=MARKER_EDGEWIDTH,
                markeredgecolor=MARKER_EDGECOLOR,
                alpha=0.9,
                label=label,
            )
        legend_specs.append({**style, "label": label})

    ax.set_xlabel("Layer")
    ax.set_ylabel("Remote fraction")
    if num_layers > 0:
        ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))
    ax.set_ylim(0.3, 0.55)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    _save_layer_metric_legend_only(legend_specs, legend_path)
    return True


def _d_axis_summaries(
    run_summaries: list[dict],
) -> tuple[Optional[dict], list[dict]]:
    topk_summary = next(
        (
            summary
            for summary in run_summaries
            if summary["spec"]["mode"] == "topk"
        ),
        None,
    )
    d_summaries = [
        summary
        for summary in run_summaries
        if summary["spec"]["mode"] == "comm-only"
        and summary["spec"]["c"] is not None
        and summary["spec"]["m"] is not None
    ]
    if not d_summaries:
        d_summaries = [
            summary
            for summary in run_summaries
            if summary["spec"]["mode"] != "topk"
            and summary["spec"]["c"] is not None
            and summary["spec"]["m"] is not None
        ]
    d_summaries.sort(
        key=lambda summary: (
            summary["spec"]["c"],
            summary["spec"]["m"],
            summary["spec"]["mode"],
        )
    )
    return topk_summary, d_summaries


def _build_d_axis(d_summaries: list[dict]) -> tuple[list[int], list[str]]:
    x_pos = list(range(len(d_summaries) + 1))
    x_labels = ["topk"] + [str(summary["spec"]["m"]) for summary in d_summaries]
    return x_pos, x_labels


def _values_for_vanilla_across_ticks(
    topk_val: float | None,
    n_d: int,
) -> list[float] | None:
    if topk_val is None:
        return None
    return [topk_val] * (n_d + 1)


def _values_for_laser_starting_at_topk(
    topk_val: float | None,
    laser_vals: list[float | None],
) -> list[float]:
    start_val = np.nan if topk_val is None else topk_val
    return [
        start_val,
        *[np.nan if value is None else value for value in laser_vals],
    ]


def _has_finite_value(values: list[float] | None) -> bool:
    if values is None:
        return False
    arr = np.asarray(values, dtype=np.float64)
    return bool(np.isfinite(arr).any())


def _summary_mean_remote_fraction(summary: dict | None) -> float | None:
    if summary is None:
        return None
    remote_fraction = summary.get("remote_fraction")
    if remote_fraction is None or remote_fraction.empty:
        return None
    return float(remote_fraction.mean())


def _plot_remote_fraction_vs_d(
    run_summaries: list[dict],
    out_path: str,
) -> bool:
    topk_summary, d_summaries = _d_axis_summaries(run_summaries)
    if not d_summaries:
        return False

    x_pos, x_labels = _build_d_axis(d_summaries)
    topk_remote = _summary_mean_remote_fraction(topk_summary)
    laser_remote = [
        _summary_mean_remote_fraction(summary)
        for summary in d_summaries
    ]
    van_remote = _values_for_vanilla_across_ticks(topk_remote, len(d_summaries))
    las_remote = _values_for_laser_starting_at_topk(topk_remote, laser_remote)

    if not _has_finite_value(van_remote) and not _has_finite_value(las_remote):
        return False

    _set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    if _has_finite_value(van_remote):
        ax.plot(
            x_pos,
            van_remote,
            c=BASELINE_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="Vanilla",
        )

    if _has_finite_value(las_remote):
        ax.plot(
            x_pos,
            las_remote,
            c=LASER_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="LASER",
        )

    ax.set_ylabel("Remote fraction")
    ax.set_xlabel(r"$d$")
    ax.set_ylim(0.3, 0.55)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    print("Remote fraction vs d values:")
    if van_remote is not None:
        print("Vanilla:", van_remote)
    print("LASER:", las_remote)
    return True


def _plot_score_vs_d(
    run_summaries: list[dict],
    dataset_key: str,
    out_path: str,
    *,
    tfix: float = 0.4,
) -> bool:
    topk_summary, d_summaries = _d_axis_summaries(run_summaries)
    if not d_summaries:
        return False

    model = d_summaries[0]["spec"]["model"]
    x_pos, x_labels = _build_d_axis(d_summaries)

    baseline_path = _baseline_score_path(model)
    topk_score = (
        _load_score_from_json(baseline_path, dataset_key)
        if baseline_path is not None
        else None
    )
    laser_scores = []
    for summary in d_summaries:
        score_path = _tfix_score_path(summary["spec"], tfix=tfix)
        score = (
            _load_score_from_json(score_path, dataset_key)
            if score_path is not None
            else None
        )
        laser_scores.append(score)

    van_score = _values_for_vanilla_across_ticks(topk_score, len(d_summaries))
    las_score = _values_for_laser_starting_at_topk(topk_score, laser_scores)

    if not _has_finite_value(van_score) and not _has_finite_value(las_score):
        return False

    _set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    if _has_finite_value(van_score):
        ax.plot(
            x_pos,
            van_score,
            c=BASELINE_COLOR,
            marker="o",
            markersize=SCORE_MARKERSIZE,
            linewidth=SCORE_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="Vanilla",
        )

    if _has_finite_value(las_score):
        ax.plot(
            x_pos,
            las_score,
            c=LASER_COLOR,
            marker="o",
            markersize=SCORE_MARKERSIZE,
            linewidth=SCORE_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="LASER",
        )

    ax.set_ylabel("Score")
    ax.set_xlabel(r"$d$")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    print(f"Score vs d values (t={tfix:g}):")
    if van_score is not None:
        print("Vanilla:", van_score)
    print("LASER:", las_score)
    return True


def _save_d_axis_legend_only(out_path: str) -> None:
    _set_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 1.0))
    ax.axis("off")

    h_base, = ax.plot(
        [],
        [],
        c=BASELINE_COLOR,
        marker="o",
        markersize=IAGG_MARKERSIZE,
        linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="Vanilla",
    )
    h_laser, = ax.plot(
        [],
        [],
        c=LASER_COLOR,
        marker="o",
        markersize=IAGG_MARKERSIZE,
        linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="LASER",
    )

    ax.legend(
        [h_base, h_laser],
        ["Vanilla", "LASER"],
        loc="center",
        ncol=2,
        frameon=False,
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
    )

    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def _plot_overall_bar(df: pd.DataFrame, out_path: str, title: Optional[str]):
    total_by_node = df.groupby("gpu_node", as_index=False)["assignments"].sum()
    total_assignments = total_by_node["assignments"].sum()
    total_by_node["fraction"] = total_by_node["assignments"] / max(
        total_assignments,
        1.0,
    )

    fig, ax = plt.subplots(1, 1, figsize=(8, 5), layout="tight")
    sns.barplot(
        data=total_by_node,
        x="gpu_node",
        y="fraction",
        color="#2E86AB",
        edgecolor="white",
        ax=ax,
    )
    ax.set_xlabel("GPU node")
    ax.set_ylabel("Assignment fraction")
    ax.set_ylim(0.0, max(1.0, total_by_node["fraction"].max() * 1.15))
    if title:
        ax.set_title(title)
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _plot_layer_heatmap(df: pd.DataFrame, out_path: str, title: Optional[str]):
    layer_node = (
        df.groupby(["layer", "gpu_node"], as_index=False)["assignments"].sum()
    )
    layer_totals = layer_node.groupby("layer")["assignments"].transform("sum")
    layer_node["fraction"] = layer_node["assignments"] / layer_totals.clip(lower=1.0)
    matrix = layer_node.pivot(
        index="layer",
        columns="gpu_node",
        values="fraction",
    ).fillna(0.0)

    fig_width = max(7, matrix.shape[1] * 0.9)
    fig_height = max(5, matrix.shape[0] * 0.22)
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height), layout="tight")
    sns.heatmap(
        matrix,
        cmap="viridis",
        vmin=0.0,
        vmax=max(float(matrix.max().max()), 1.0 / max(matrix.shape[1], 1)),
        cbar_kws={"label": "Assignment fraction"},
        linewidths=0.2,
        linecolor="#E0E0E0",
        ax=ax,
    )
    ax.set_xlabel("GPU node")
    ax.set_ylabel("Layer")
    if title:
        ax.set_title(title)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _process_log_spec(
    spec: dict,
    args: argparse.Namespace,
) -> Optional[dict]:
    log_path = spec["path"]
    records = _load_records(
        log_path,
        warmup_steps=args.warmup_steps,
        max_step_frac=args.max_step_frac,
        layer=args.layer,
    )
    if not records:
        print(f"Skipping {log_path}: no records found after filtering.")
        return None

    df = _records_to_distribution_df(records)
    if df.empty:
        print(
            f"Skipping {log_path}: no GPU-node distribution fields found. "
            "Re-run logging with the updated comm-aware LASER code."
        )
        return None

    layer_comm_df = _records_to_layer_comm_df(records)

    total_by_node = df.groupby("gpu_node")["assignments"].sum().sort_index()
    total_assignments = float(total_by_node.sum())
    fractions = total_by_node / max(total_assignments, 1.0)
    remote_fraction = pd.to_numeric(
        layer_comm_df["remote_fraction"],
        errors="coerce",
    ).dropna()
    remote_tokens = layer_comm_df["tokens_sent"].sum()

    summary = {
        "spec": spec,
        "df": df,
        "layer_comm_df": layer_comm_df,
        "total_by_node": total_by_node,
        "total_assignments": total_assignments,
        "fractions": fractions,
        "remote_fraction": remote_fraction,
        "remote_tokens": float(remote_tokens),
    }
    return summary


def _print_run_summary(summary: dict) -> None:
    spec = summary["spec"]
    print("=== Comm distribution summary ===")
    print(f"Run: {_spec_label(spec, include_mode=True)}")
    print(f"Log file: {spec['path']}")
    print(f"Total assignments: {summary['total_assignments']:.0f}")
    print(f"GPU nodes: {len(summary['total_by_node'])}")
    print(f"Distribution gini: {_gini(summary['fractions'].to_numpy()):.4f}")
    remote_fraction = summary["remote_fraction"]
    if not remote_fraction.empty:
        print(f"Remote fraction: {remote_fraction.mean():.4f}")
    print(f"Total inter-rank tokens: {summary['remote_tokens']:.0f}")
    print("Assignment fractions by GPU node:")
    for node_idx, frac in summary["fractions"].items():
        print(f"  {int(node_idx)}: {frac:.4f}")
    print()


def _combined_output_prefix(args: argparse.Namespace, run_summaries: list[dict]) -> str:
    if args.output_prefix is not None:
        return args.output_prefix

    if args.log_file and len(run_summaries) == 1:
        return os.path.splitext(os.path.basename(run_summaries[0]["spec"]["path"]))[0]

    mode_tag = args.mode.replace("-", "_")
    return f"{args.model}_{args.dataset}_{mode_tag}"


def _process_dataset(args: argparse.Namespace, allow_missing: bool = False) -> bool:
    log_specs = _discover_log_specs(args)
    if not log_specs:
        message = (
            f"No matching communication logs found for "
            f"{args.model}/{args.dataset}. Pass --log-file for a single file, "
            "or use --model/--dataset with optional --mode."
        )
        if allow_missing:
            print(f"Skipping {args.dataset}: {message}")
            return False
        raise SystemExit(message)

    run_summaries = []
    for spec in log_specs:
        summary = _process_log_spec(spec, args)
        if summary is None:
            continue
        run_summaries.append(summary)
        _print_run_summary(summary)

    if not run_summaries:
        message = f"No plots were generated for {args.model}/{args.dataset}."
        if allow_missing:
            print(f"Skipping {args.dataset}: {message}")
            return False
        raise SystemExit(message)

    combined_prefix = _combined_output_prefix(args, run_summaries)
    combined_path = os.path.join(
        PLOT_DIR,
        f"{combined_prefix}_mean_remote_fraction_vs_layer.pdf",
    )
    combined_legend_path = os.path.join(
        PLOT_DIR,
        f"{combined_prefix}_mean_remote_fraction_legend.pdf",
    )
    combined_saved = _plot_remote_fraction_summary_vs_layer(
        run_summaries,
        combined_path,
        combined_legend_path,
        _infer_num_layers(run_summaries[0]["df"], args.model),
    )
    if combined_saved:
        print("=== Combined multi-m remote-fraction layer plot ===")
        print(f"Dataset: {args.dataset}")
        print(f"  {combined_path}")
        print(f"  {combined_legend_path}")
    else:
        print(
            f"Combined multi-m remote-fraction layer plot skipped for "
            f"{args.dataset}: no communication records found."
        )

    remote_d_path = os.path.join(
        PLOT_DIR,
        f"{combined_prefix}_mean_remote_fraction_vs_d.pdf",
    )
    score_d_path = os.path.join(
        PLOT_DIR,
        f"{combined_prefix}_score_vs_d.pdf",
    )
    d_legend_path = os.path.join(
        PLOT_DIR,
        f"{combined_prefix}_score_remote_fraction_vs_d_legend.pdf",
    )

    remote_d_saved = _plot_remote_fraction_vs_d(run_summaries, remote_d_path)
    score_d_saved = _plot_score_vs_d(run_summaries, args.dataset, score_d_path)
    if remote_d_saved or score_d_saved:
        _save_d_axis_legend_only(d_legend_path)
        print("=== Score / remote-fraction d-axis plots ===")
        print(f"Dataset: {args.dataset}")
        if remote_d_saved:
            print(f"  {remote_d_path}")
        else:
            print("  Remote-fraction vs d plot skipped.")
        if score_d_saved:
            print(f"  {score_d_path}")
        else:
            print("  Score vs d plot skipped.")
        print(f"  {d_legend_path}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process LASER communication-aware GPU-node distribution logs."
    )
    parser.add_argument("--log-file", type=str, default=None, help="Path to JSONL log file.")
    parser.add_argument("--model", type=str, default=None, help="Model name.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset key, or 'all' to process every standard dataset.",
    )
    parser.add_argument(
        "--mode",
        choices=["laser", "comm", "comm-only", "topk", "all"],
        default="comm-only",
        help=(
            "LASER log family to plot alongside the Top-k baseline. "
            "All matching m values are plotted."
        ),
    )
    parser.add_argument("--layer", type=int, default=None, help="Filter to a layer.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Drop warmup steps.")
    parser.add_argument(
        "--max-step-frac",
        type=float,
        default=0.6,
        help="Use only the first fraction of steps.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for saved plot and CSV filenames.",
    )
    parser.add_argument(
        "--include-local-rank-traffic",
        action="store_true",
        help=(
            "Deprecated; ignored because this script now plots mean remote "
            "fraction instead of token counts."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(PLOT_DIR, exist_ok=True)
    _set_plot_style()

    if args.dataset == "all":
        if args.log_file:
            raise SystemExit("--dataset all cannot be used with --log-file.")

        generated = 0
        for dataset in DATASET_CHOICES:
            dataset_args = argparse.Namespace(**vars(args))
            dataset_args.dataset = dataset
            if args.output_prefix is not None:
                dataset_args.output_prefix = f"{args.output_prefix}_{dataset}"

            print(f"--- Processing {dataset} ---")
            if _process_dataset(dataset_args, allow_missing=True):
                generated += 1

        if generated == 0:
            raise SystemExit("No plots were generated for any dataset.")
        return

    _process_dataset(args)


if __name__ == "__main__":
    main()
