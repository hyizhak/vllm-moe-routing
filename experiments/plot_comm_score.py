"""Comm-only (LASER-Comm) figures: remote fraction and comm-arm scores.

Owns, for one (model, dataset, batch) cell:
  *_mean_remote_fraction_vs_d.pdf      RF vs m, p50 and p95
  *_mean_remote_fraction_vs_layer.pdf  RF per layer
  *_score_vs_d.pdf                     lm-eval score vs m, comm-only runs

Reads the comm-only profiling root (default full-results/profiling-ll) and the
comm-only eval results. The post-balance arm is plot_balance_score.py -- keep
the two separate; pointing either at the other's root silently mixes arms.
"""
import argparse
import itertools
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils.laser_common import (
    DATASET_CHOICES,
    MODEL_NUM_LAYERS,
    MODEL_ROUTING_CONFIGS,
    THROUGHPUT_MODEL_LASER_CM,
    first_existing_path as _first_existing_path,
    load_oracle_scores,
    load_score_from_json as _load_score_from_json,
    threshold_tag as _tfix_tag,
)
from utils.ht_sidecar_source import ProfilingSidecarSource
from utils.metrics_csv_source import MetricsCsvSource
from utils.plot_style import (
    BASELINE_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LARGE_RCPARAMS,
    LASER_COMM_COLOR,
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    LEGEND_PLOT_FIGSIZE,
    LOADONLY_COLOR,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    MV_LINESTYLES,
    MV_LINEWIDTH,
    MV_MARKERS,
    MV_MARKERSIZE,
    PLOT_FIGSIZE,
    SCORE_LINEWIDTH,
    SCORE_MARKERSIZE,
    routing_variant_colors,
    set_plot_style,
)


# Data source: DeepEP HT profiling sidecars (the balancing-log model
# instrumentation was removed). PLOT_DIR is overridden from the CLI.
PLOT_DIR = "plots"
SCORE_DIR = "../lm-eval"

RF_EXCLUDED_D_VALUES = {
    "mixtral": frozenset({8}),
    "deepseek": frozenset({64}),
}

# Historical per-model subset for the RF-vs-layer figure. qwen used to carry a
# wider m grid than the others and needed thinning; it is now [10, 16, 22] like
# deepseek, and any stale entry here silently drops curves (a {22,26,30} filter
# against that grid left a single m22 line).
RF_LAYER_D_VALUES: dict[str, frozenset] = {}


def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=LARGE_RCPARAMS)


def _set_mv_layer_plot_style():
    _set_plot_style()


def _spec_tag(spec: dict) -> str:
    mode_tag = spec["mode"].replace("-", "_")
    if spec["mode"] == "topk":
        return mode_tag
    return f"{mode_tag}_c{spec['c']}_m{spec['m']}"


def _default_prefix(spec: dict) -> str:
    return f"{spec['model']}_{spec['dataset']}_{_spec_tag(spec)}"


def _spec_label(spec: dict) -> str:
    if spec["mode"] == "topk":
        return "Top-k baseline"

    prefix = (
        "LASER-Comm"
        if spec["mode"] in ("comm", "comm-only")
        else "LASER-Load"
    )

    return f"{prefix} (d={spec['m']})"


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
        # Standard layout written by score_json_path_for_setting: the 5-task
        # runs are eps1/t_fix 0.3, so they do not carry the e06-t03 tfix-sweep
        # naming above.
        os.path.join(
            SCORE_DIR,
            f"{spec['model']}-laser-{spec['c']}-{spec['m']}-results",
            "results_all_tasks.json",
        ),
    ])


def _discover_run_specs(
    args: argparse.Namespace,
) -> tuple[ProfilingSidecarSource, list[dict]]:
    """topk + per-m comm-only specs for one profiling cell.

    The profiling LASER replays are comm-only runs at the model's serving
    candidate count, so the spec's mode is fixed; c labels the run and
    drives the lm-eval score lookup.
    """
    m_grid = MODEL_ROUTING_CONFIGS[args.model]["candidate_m_values"]
    if getattr(args, "from_csv", None):
        source = MetricsCsvSource(
            args.profiling_root,
            args.model,
            args.dataset,
            args.batch,
            args.from_csv,
            phase=args.phase,
            m_values=m_grid,
        )
    else:
        source = ProfilingSidecarSource(
            args.profiling_root,
            args.model,
            args.dataset,
            args.batch,
            args.direction,
            m_values=m_grid,
            phase=args.phase,
        )
    specs: list[dict] = []
    if not source.m_values:
        return source, specs

    base_stage = f"replay_base{source.suffix}"
    specs.append({
        "source": source,
        "path": str(source.m_dirs[source.m_values[0]] / base_stage
                    / "ht_sidecar"),
        "model": args.model,
        "dataset": args.dataset,
        "mode": "topk",
        "c": None,
        "m": None,
    })
    excluded = RF_EXCLUDED_D_VALUES.get(args.model, ())
    laser_stage = f"replay_laser{source.suffix}"
    for m in source.m_values:
        if m in excluded:
            continue
        specs.append({
            "source": source,
            "path": str(source.m_dirs[m] / laser_stage / "ht_sidecar"),
            "model": args.model,
            "dataset": args.dataset,
            "mode": "comm-only",
            "c": args.c,
            "m": m,
        })
    return source, specs


def _infer_num_layers(df: pd.DataFrame, model: Optional[str]) -> int:
    if model in MODEL_NUM_LAYERS:
        return MODEL_NUM_LAYERS[model]
    if df.empty or "layer_idx" not in df:
        return 0
    return int(df["layer_idx"].max()) + 1


def _plot_layer_remote_fraction_vs_layer(
    layer_comm_df: pd.DataFrame,
    out_path: str,
    num_layers: int,
    title: Optional[str],
) -> bool:
    series = _layer_remote_fraction_series(layer_comm_df)
    if series.empty:
        return False

    _set_mv_layer_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")
    style = {
        "color": BASELINE_COLOR,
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
    ax.set_ylim(0.2, 0.6)
    if title:
        ax.set_title(title)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    return True


def _layer_remote_fraction_series(layer_comm_df: pd.DataFrame) -> pd.Series:
    if layer_comm_df.empty:
        return pd.Series(dtype=np.float64)

    return (layer_comm_df.groupby("layer_idx")["remote_fraction"]
            .mean().sort_index())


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
    laser_specs = [
        spec for spec, _ in series_by_run if spec["mode"] != "topk"
    ]
    colors = routing_variant_colors(
        series_by_run[0][0]["model"],
        [spec["m"] for spec in laser_specs],
    )
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)
    laser_idx = 0

    for spec, series in series_by_run:
        label = _spec_label(spec)
        if spec["mode"] == "topk":
            style = {
                "color": BASELINE_COLOR,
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
                "color": colors[laser_idx],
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

    ax.set_xlabel("Layer")
    ax.set_ylabel("Remote fraction")
    if num_layers > 0:
        ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))
    ax.set_ylim(0.2, 0.6)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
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


def _summary_remote_fraction_quantile(summary: dict | None, q: float) -> float | None:
    """RF quantile over the flat (step, layer) distribution.

    Sidecar frames carry every observation, so the quantile is computed here.
    CSV-backed frames cannot -- averaging layers within a step first would
    erase the cross-layer spread and pull p95 down by ~0.06 -- so
    export_metrics.py exports the flat-basis quantiles and MetricsCsvSource
    republishes them in ``DataFrame.attrs`` under ``rf_flat_p{50,95}``.
    """
    if summary is None:
        return None
    frame = summary.get("frame")
    if frame is not None:
        exported = frame.attrs.get(f"rf_flat_p{int(q * 100)}")
        if exported is not None:
            return float(exported)
    remote_fraction = summary.get("remote_fraction")
    if remote_fraction is None or remote_fraction.empty:
        return None
    return float(remote_fraction.quantile(q))


def _summary_p50_remote_fraction(summary: dict | None) -> float | None:
    return _summary_remote_fraction_quantile(summary, 0.50)


def _summary_p95_remote_fraction(summary: dict | None) -> float | None:
    return _summary_remote_fraction_quantile(summary, 0.95)


def _plot_remote_fraction_vs_d(
    run_summaries: list[dict],
    out_path: str,
) -> bool:
    topk_summary, d_summaries = _d_axis_summaries(run_summaries)
    if not d_summaries:
        return False

    x_pos, x_labels = _build_d_axis(d_summaries)
    topk_remote = _summary_p50_remote_fraction(topk_summary)
    laser_remote = [
        _summary_p50_remote_fraction(summary)
        for summary in d_summaries
    ]
    topk_remote_p95 = _summary_p95_remote_fraction(topk_summary)
    laser_remote_p95 = [
        _summary_p95_remote_fraction(summary)
        for summary in d_summaries
    ]
    van_remote = _values_for_vanilla_across_ticks(topk_remote, len(d_summaries))
    las_remote = _values_for_laser_starting_at_topk(topk_remote, laser_remote)
    van_remote_p95 = _values_for_vanilla_across_ticks(
        topk_remote_p95,
        len(d_summaries),
    )
    las_remote_p95 = _values_for_laser_starting_at_topk(
        topk_remote_p95,
        laser_remote_p95,
    )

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
            label="Vanilla P50",
        )

    if _has_finite_value(van_remote_p95):
        ax.plot(
            x_pos,
            van_remote_p95,
            c=BASELINE_COLOR,
            marker="D",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            linestyle="--",
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="Vanilla P95",
        )

    if _has_finite_value(las_remote):
        ax.plot(
            x_pos,
            las_remote,
            c=LASER_COMM_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="LASER-Comm P50",
        )

    if _has_finite_value(las_remote_p95):
        ax.plot(
            x_pos,
            las_remote_p95,
            c=LASER_COMM_COLOR,
            marker="D",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            linestyle="--",
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="LASER-Comm P95",
        )

    ax.set_ylabel("Remote fraction")
    ax.set_xlabel(r"$d$")
    ax.set_ylim(0.2, 0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    print("Remote fraction vs d values:")
    if van_remote is not None:
        print("Vanilla:", van_remote)
    print("LASER-Comm:", las_remote)
    print("P95 remote fraction vs d values:")
    if van_remote_p95 is not None:
        print("Vanilla P95:", van_remote_p95)
    print("LASER-Comm P95:", las_remote_p95)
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
            c=LASER_COMM_COLOR,
            marker="o",
            markersize=SCORE_MARKERSIZE,
            linewidth=SCORE_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="LASER-Comm",
        )

    local_oracle_score = load_oracle_scores(
        model,
        dataset_key,
        score_dir=SCORE_DIR,
    )["local"]
    if local_oracle_score is not None:
        ax.axhline(
            local_oracle_score,
            color=LOADONLY_COLOR,
            linestyle=":",
            linewidth=IAGG_LINEWIDTH,
            label="Local-only",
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
    print("LASER-Comm:", las_score)
    if local_oracle_score is not None:
        print(f"Local-only score: {local_oracle_score:.6f}")
    return True


def _save_global_legend_only() -> str:
    """
    Save one global legend for remote-fraction and score d-axis plots.
    """
    _set_plot_style()

    ncol = 6
    fig, ax = plt.subplots(1, 1, figsize=(1.9 * ncol, LEGEND_PLOT_FIGSIZE[1]))
    ax.axis("off")

    handles = []
    labels = []

    h_remote_van, = ax.plot(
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
    handles.append(h_remote_van)
    labels.append("Vanilla")

    h_remote_van_p95, = ax.plot(
        [],
        [],
        c=BASELINE_COLOR,
        marker="D",
        markersize=IAGG_MARKERSIZE,
        linewidth=IAGG_LINEWIDTH,
        linestyle="--",
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="Vanilla P95",
    )
    handles.append(h_remote_van_p95)
    labels.append("Vanilla P95")

    h_remote_laser, = ax.plot(
        [],
        [],
        c=LASER_COMM_COLOR,
        marker="o",
        markersize=IAGG_MARKERSIZE,
        linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="LASER-Comm",
    )
    handles.append(h_remote_laser)
    labels.append("LASER-Comm")

    h_remote_laser_p95, = ax.plot(
        [],
        [],
        c=LASER_COMM_COLOR,
        marker="D",
        markersize=IAGG_MARKERSIZE,
        linewidth=IAGG_LINEWIDTH,
        linestyle="--",
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="LASER-Comm P95",
    )
    handles.append(h_remote_laser_p95)
    labels.append("LASER-Comm P95")

    h_score_van, = ax.plot(
        [],
        [],
        c=BASELINE_COLOR,
        marker="o",
        markersize=SCORE_MARKERSIZE,
        linewidth=SCORE_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="Score: Vanilla",
    )
    handles.append(h_score_van)
    labels.append("Score: Vanilla")

    h_score_laser, = ax.plot(
        [],
        [],
        c=LASER_COMM_COLOR,
        marker="o",
        markersize=SCORE_MARKERSIZE,
        linewidth=SCORE_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label="Score: LASER-Comm",
    )
    handles.append(h_score_laser)
    labels.append("Score: LASER-Comm")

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

    out_path = os.path.join(PLOT_DIR, "comm_legend_global.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print(f"Saved global legend-only plot: {out_path}")
    return out_path


def _process_log_spec(
    spec: dict,
    args: argparse.Namespace,
) -> Optional[dict]:
    source: ProfilingSidecarSource = spec["source"]
    frame = (
        source.topk_frame()
        if spec["mode"] == "topk"
        else source.laser_frame(spec["m"])
    )
    if args.layer is not None and not frame.empty:
        frame = frame[frame["layer"] == args.layer]
    if frame.empty:
        print(f"Skipping {spec['path']}: no usable sidecar rows.")
        return None

    layer_comm_df = (
        frame[[
            "step",
            "layer",
            "layer_idx",
            "tokens_sent",
            "total_assignments",
            "remote_fraction",
        ]]
        .sort_values(["step", "layer_idx"])
        .reset_index(drop=True)
    )
    remote_fraction = pd.to_numeric(
        layer_comm_df["remote_fraction"],
        errors="coerce",
    ).dropna()

    summary = {
        "spec": spec,
        "frame": frame,
        "layer_comm_df": layer_comm_df,
        "total_assignments": float(frame["total_assignments"].sum()),
        "remote_fraction": remote_fraction,
        "remote_tokens": float(frame["tokens_sent"].sum()),
        "rf_kind": "/".join(sorted(frame["rf_kind"].unique())),
    }
    return summary


def _print_run_summary(summary: dict) -> None:
    spec = summary["spec"]
    print("=== Comm distribution summary ===")
    print(f"Run: {_spec_label(spec)}")
    print(f"Sidecar: {spec['path']}")
    print(f"(step, layer) samples: {len(summary['layer_comm_df'])}")
    print(f"RF kind: {summary['rf_kind']} "
          "(assignment = exact; copy = deduplicated cross-rank token copies)")
    print(f"Total assignments: {summary['total_assignments']:.0f}")
    remote_fraction = summary["remote_fraction"]
    if not remote_fraction.empty:
        # Go through the accessor rather than quantiling the series directly:
        # on a CSV-backed frame the series holds one per-layer mean per row,
        # whose p95 is a p95 over LAYERS, not over (step, layer) observations.
        # The accessor returns the exported flat-basis value in that case, so
        # this line reports the same number the figure plots either way.
        p95 = _summary_p95_remote_fraction(summary)
        p95_text = f"{p95:.4f}" if p95 is not None else "n/a"
        print(
            "Remote fraction: "
            f"mean={remote_fraction.mean():.4f}, p95={p95_text}"
        )
    print(f"Total inter-rank tokens: {summary['remote_tokens']:.0f}")
    print()


def _combined_output_prefix(args: argparse.Namespace, run_summaries: list[dict]) -> str:
    if args.output_prefix is not None:
        return args.output_prefix

    return f"{args.model}_{args.dataset}_bs{args.batch}_comm_only"


def _process_dataset(args: argparse.Namespace, allow_missing: bool = False) -> bool:
    source, log_specs = _discover_run_specs(args)
    if not log_specs:
        message = (
            f"No profiling sidecars found for {source.describe()} — expected "
            f"run dirs {args.model}-{args.dataset}-bs{args.batch}-m* under "
            f"{args.profiling_root}."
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
    layer_d_values = RF_LAYER_D_VALUES.get(args.model)
    layer_summaries = (
        [
            summary
            for summary in run_summaries
            if summary["spec"]["mode"] == "topk"
            or summary["spec"]["m"] in layer_d_values
        ]
        if layer_d_values is not None
        else run_summaries
    )
    combined_saved = _plot_remote_fraction_summary_vs_layer(
        layer_summaries,
        combined_path,
        _infer_num_layers(run_summaries[0]["frame"], args.model),
    )
    if combined_saved:
        print("=== Combined multi-m remote-fraction layer plot ===")
        print(f"Dataset: {args.dataset}")
        print(f"  {combined_path}")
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
    remote_d_saved = _plot_remote_fraction_vs_d(run_summaries, remote_d_path)
    score_d_saved = _plot_score_vs_d(run_summaries, args.dataset, score_d_path)
    if remote_d_saved or score_d_saved:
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
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot remote-fraction / score figures from the DeepEP HT "
            "profiling sidecars (topk replay_base vs comm-only "
            "replay_laser per m)."
        )
    )
    parser.add_argument("--model", type=str, required=True, help="Model name.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset key, or 'all' to process every standard dataset.",
    )
    parser.add_argument(
        "--profiling-root",
        type=str,
        default="full-results/profiling-ll",
        help="Controlled-A/B profiling root holding the HT sidecars.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=256,
        help="Per-rank replay batch size selecting the profiling cell "
        "(and its decode steps). Default 256: il is inflated by "
        "small-count noise at low batch, and large batch is the "
        "bandwidth-bound serving regime.",
    )
    parser.add_argument(
        "--direction",
        choices=("fwd", "rev"),
        default="fwd",
        help="Replay direction: forward (replay_base/replay_laser) or "
        "reversed (_r) runs.",
    )
    parser.add_argument(
        "--c",
        type=int,
        default=None,
        help="C value for labels and lm-eval score lookups "
        "(default: the model's serving candidate count).",
    )
    parser.add_argument("--layer", type=int, default=None, help="Filter to a layer.")
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for saved plot filenames.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Figure output dir (default: experiments/new-figures).",
    )
    parser.add_argument(
        "--phase",
        choices=["all", "decode"],
        default="all",
        help="Replay phase to measure: 'all' pools prefill and decode (the "
             "default, matching the reported numbers), 'decode' keeps only "
             "autoregressive steps. These differ by up to 0.034 RF.",
    )
    parser.add_argument(
        "--from-csv",
        nargs="?",
        const="comm-only",
        default=None,
        metavar="VARIANT",
        help="Read full-results/metrics_per_{config,layer}.csv instead of the "
             "profiling sidecars, which are not tracked in git. VARIANT is the "
             "arm label used by export_metrics.py (default: comm-only).",
    )
    return parser.parse_args()


def main() -> None:
    global PLOT_DIR

    args = parse_args()
    if args.c is None:
        args.c = THROUGHPUT_MODEL_LASER_CM[args.model]["c"]
    PLOT_DIR = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "new-figures")
    os.makedirs(PLOT_DIR, exist_ok=True)
    _set_plot_style()

    if args.dataset == "all":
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
        _save_global_legend_only()
        return

    _process_dataset(args)
    _save_global_legend_only()


if __name__ == "__main__":
    main()
