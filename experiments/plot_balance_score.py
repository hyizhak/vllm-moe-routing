import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import itertools
import numpy as np

from utils.laser_common import (
    DATASET_CHOICES,
    PLOT_MODEL_CONFIGS as MODEL_CONFIGS,
    first_existing_path as _first_existing_path,
    infer_step_records,
    load_score_from_json as _load_score_from_json,
    score_json_path_for_setting as common_score_json_path_for_setting,
    threshold_tag as _tfix_tag,
)
from utils.plot_style import (
    BASELINE_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LARGE_RCPARAMS,
    LASER_COLOR,
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    LEGEND_LINEWIDTH,
    LEGEND_MARKERSIZE,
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
    create_legend_canvas,
    legend_fontsize_for_model,
    save_legend_pdf,
    set_plot_style,
)

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

SCORE_DIR = "../lm-eval/"

MODE_LABELS = {
    "laser": "LASER",
    "comm": "LASER",
    "comm-only": "LASER",
}

MODE_FILENAME_TAGS = {
    "laser": "",
    "comm": "_comm",
    "comm-only": "_comm_only",
}

IAGG_YLIMS = {
    ("deepseek", "laser"): (0.8, 4.4),
}


def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=LARGE_RCPARAMS)


def _infer_step_from_layer_reset(records: list[dict]) -> pd.DataFrame | None:
    """Shared helper: add 'step' by detecting layer index wrap-around."""
    records = infer_step_records(records)
    return pd.DataFrame(records) if records else None


def _mode_filename_tag(mode: str) -> str:
    return MODE_FILENAME_TAGS.get(mode, f"_{mode.replace('-', '_')}")


def _mode_label(mode: str) -> str:
    return MODE_LABELS.get(mode, "LASER")


def _local_only_label(mode: str) -> str:
    return "Comm-only" if mode == "comm-only" else "Load-only (I=1)"


def _baseline_label(mode: str) -> str:
    return "Top-k baseline"


def _baseline_stat_label(mode: str, stat: str | None = None) -> str:
    label = "Vanilla"
    return f"{label} {stat}" if stat else label


def _score_baseline_label(mode: str) -> str:
    return "Score: Vanilla"


def _iagg_ylim(model: str, mode: str, i_max: float):
    return IAGG_YLIMS.get((model, mode), ((20 - i_max) / 19, i_max))


def _laser_log_path(model: str, dataset_key: str, c_val: int, m_value: int, mode: str):
    mode_part = {
        "laser": "laser",
        "comm": "laser-comm",
        "comm-only": "laser-comm-only",
    }[mode]
    filename = f"{model}-{dataset_key}-{mode_part}-{c_val}-{m_value}_moe_chunked_log.jsonl"
    return os.path.join(LOG_DIR, filename)


def load_single_log(
    model: str,
    dataset_key: str,
    c_val: int,
    m_value: int,
    warmup_steps: int,
    mode: str,
):
    file_path = _laser_log_path(model, dataset_key, c_val, m_value, mode)

    if not os.path.exists(file_path):
        return None

    records = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = _infer_step_from_layer_reset(records)
    if df is None or df.empty:
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        return None

    return df_clean


def load_topk_log(model: str, dataset_key: str, warmup_steps: int):
    filename = f"{model}-{dataset_key}-topk_moe_chunked_log.jsonl"
    path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(path):
        return None

    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = _infer_step_from_layer_reset(records)
    if df is None or df.empty:
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        return None

    return df_clean


def score_json_path_for_setting(
    model: str,
    dataset_key: str,
    c_value: int,
    m_value: int | None,
    mode: str,
    tfix: float,
) -> str | None:
    common_path = common_score_json_path_for_setting(
        model, dataset_key, c_value, m_value, score_dir=SCORE_DIR
    )
    if m_value is None or mode == "laser":
        return common_path

    if mode != "comm-only":
        return common_path

    run_name = f"{model}-laser-comm-only-e06-t03-{c_value}-{m_value}"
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
        os.path.join(
            SCORE_DIR,
            "results",
            f"{run_name}-results",
            "results_all_tasks.json",
        ),
        common_path,
    ]) or common_path


# ---------------- Data Collection Helpers ----------------

def _collect_stats_for_dataset(
    model: str,
    dataset_key: str,
    c_value: int,
    mode: str,
    tfix: float,
):
    cfg = MODEL_CONFIGS[model]
    m_values = list(cfg["values"])
    warmup_steps = cfg["warmup_steps"]

    # ---- topk once ----
    topk_p50 = topk_p95 = None
    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None and "il" in df_topk.columns:
        step_iagg = df_topk.groupby("step")["il"].mean()
        topk_p50 = float(step_iagg.quantile(0.50))
        topk_p95 = float(step_iagg.quantile(0.95))

    topk_score_path = score_json_path_for_setting(
        model, dataset_key, c_value, m_value=None, mode=mode, tfix=tfix
    )
    topk_score = (
        _load_score_from_json(topk_score_path, dataset_key)
        if topk_score_path is not None
        else None
    )

    topk = {"p50": topk_p50, "p95": topk_p95, "score": topk_score}

    # ---- LASER per m ----
    rows = []
    for m in m_values:
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps, mode)

        p50 = p95 = None
        if df is not None and "il" in df.columns:
            step_iagg = df.groupby("step")["il"].mean()
            p50 = float(step_iagg.quantile(0.50))
            p95 = float(step_iagg.quantile(0.95))

        score_path = score_json_path_for_setting(
            model, dataset_key, c_value, m_value=m, mode=mode, tfix=tfix
        )
        score = (
            _load_score_from_json(score_path, dataset_key)
            if score_path is not None
            else None
        )

        rows.append({"m": int(m), "p50": p50, "p95": p95, "score": score})

    laser_df = pd.DataFrame(rows).sort_values("m").reset_index(drop=True)
    return m_values, laser_df, topk


def _build_x_axis(m_values: list[int]):
    """Returns x_pos list and x_labels (TopK, m1, m2...)"""
    n = len(m_values)
    x_pos = list(range(n + 1))
    x_labels = ["topk"] + [str(m) for m in m_values]
    return x_pos, x_labels


def _values_for_vanilla_across_ticks(topk_val, n_m: int):
    if topk_val is None:
        return None
    return [topk_val] + [topk_val] * n_m


def _values_for_laser_starting_at_topk(topk_val, laser_vals: list[float | None]):
    if topk_val is None:
        return None
    return [topk_val] + laser_vals


# ---------------- INDIVIDUAL PLOT FUNCTIONS ----------------

def save_mv_plot(model: str, dataset_key: str, c_value: int, mode: str):
    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    num_layers = cfg["num_layers"]
    warmup_steps = cfg["warmup_steps"]

    _set_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)

    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None and "mv" in df_topk.columns:
        layer_mv_topk = df_topk.groupby("layer")["mv"].mean()
        baseline_label = _baseline_label(mode)
        ax.plot(
            layer_mv_topk.index,
            layer_mv_topk.values,
            c=BASELINE_COLOR,
            marker="o",
            markersize=MV_MARKERSIZE,
            linewidth=MV_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=baseline_label,
            zorder=10,
        )

    for i, m in enumerate(values):
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps, mode)
        if df is None or "mv" not in df.columns:
            continue

        layer_mv = df.groupby("layer")["mv"].mean()
        ax.plot(
            layer_mv.index,
            layer_mv.values,
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i % len(colors)],
            linewidth=MV_LINEWIDTH,
            markersize=MV_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            alpha=0.9,
            label=f"{_mode_label(mode)} (c={c_value}, d={m})",
        )

    ax.set_xlabel("Layer")
    ax.set_ylabel("MV")
    ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))

    plt.tight_layout()
    out_path = os.path.join(
        PLOT_DIR,
        f"{model}_{dataset_key}{_mode_filename_tag(mode)}_mv.pdf",
    )
    sns.despine(fig)
    plt.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)
    print(f"Saved MV plot: {out_path}")


def save_mv_legend_only(model: str, c_value: int, mode: str):
    """
    Legend-only image for MV plots.
    """
    _set_plot_style()

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]

    ncol = 1 + len(values)
    fig, ax = create_legend_canvas(plt, font_size=legend_fontsize_for_model(model))

    handles = []
    labels = []
    baseline_label = _baseline_label(mode)

    # Baseline handle (matches MV baseline style)
    h_base, = ax.plot(
        [],
        [],
        marker="o",
        linestyle="-",
        color=BASELINE_COLOR,
        linewidth=LEGEND_LINEWIDTH,
        markersize=LEGEND_MARKERSIZE,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label=baseline_label,
    )
    handles.append(h_base)
    labels.append(baseline_label)

    # LASER handles (match MV LASER style)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)

    for i, m in enumerate(values):
        h, = ax.plot(
            [],
            [],
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i % len(colors)],
            linewidth=LEGEND_LINEWIDTH,
            markersize=LEGEND_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=f"{_mode_label(mode)} (d={m})",
        )
        handles.append(h)
        labels.append(f"{_mode_label(mode)} (d={m})")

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

    out_path = os.path.join(
        PLOT_DIR,
        f"{model}{_mode_filename_tag(mode)}_mv_legend.pdf",
    )
    sns.despine(fig)
    save_legend_pdf(plt, out_path)
    plt.close(fig)
    print(f"Saved MV legend-only plot: {out_path}")


def save_iagg_plot(model: str, dataset_key: str, c_value: int, mode: str, tfix: float):
    # Collect Data
    cfg = MODEL_CONFIGS[model]
    I_max = cfg["I_max"]
    m_values, laser_df, topk = _collect_stats_for_dataset(
        model, dataset_key, c_value, mode, tfix
    )
    
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    _set_plot_style()
    # 6x6 Square
    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    ax.axhline(
        1.0,
        linestyle=":",
        linewidth=IAGG_LINEWIDTH,
        color=LOADONLY_COLOR,
        label=_local_only_label(mode),
    )

    # Vanilla (Baseline) - plotted across all ticks
    van_p50 = _values_for_vanilla_across_ticks(topk["p50"], n_m)
    van_p95 = _values_for_vanilla_across_ticks(topk["p95"], n_m)

    if van_p50 is not None:
        ax.plot(
            x_pos, van_p50,
            c=BASELINE_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=_baseline_stat_label(mode, "P50"),
        )
    if van_p95 is not None:
        ax.plot(
            x_pos, van_p95,
            c=BASELINE_COLOR,
            marker="D",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            linestyle="--",
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=_baseline_stat_label(mode, "P95"),
        )

    # LASER
    las_p50 = _values_for_laser_starting_at_topk(topk["p50"], laser_df["p50"].tolist())
    las_p95 = _values_for_laser_starting_at_topk(topk["p95"], laser_df["p95"].tolist())

    if las_p50 is not None:
        ax.plot(
            x_pos, las_p50,
            c=LASER_COLOR, marker="o",
            markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
            label=f"{_mode_label(mode)} P50",
        )
    if las_p95 is not None:
        ax.plot(
            x_pos, las_p95,
            c=LASER_COLOR, marker="D",
            markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
            linestyle="--",
            markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
            label=f"{_mode_label(mode)} P95",
        )

    # Italics for Iagg
    ax.set_ylabel(r"$I_{\mathrm{agg}}$")  
    ax.set_xlabel(r"$d$")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(*_iagg_ylim(model, mode, I_max))
    
    # Legend
    # ax.legend(frameon=False, ncol=1)

    # print the Iagg
    print("Iagg values:")
    if van_p50 is not None:
        print("Vanilla P50:", van_p50)
    if van_p95 is not None:
        print("Vanilla P95:", van_p95)
    if las_p50 is not None:
        print("LASER P50:", las_p50)
    if las_p95 is not None:
        print("LASER P95:", las_p95)

    plt.tight_layout()
    out_path = os.path.join(
        PLOT_DIR,
        f"{model}_{dataset_key}{_mode_filename_tag(mode)}_iagg.pdf",
    )
    sns.despine(fig)
    plt.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)
    print(f"Saved Iagg plot: {out_path}")


def save_score_plot(model: str, dataset_key: str, c_value: int, mode: str, tfix: float):
    # Collect Data
    m_values, laser_df, topk = _collect_stats_for_dataset(
        model, dataset_key, c_value, mode, tfix
    )
    
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    _set_plot_style()
    # 6x6 Square
    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    # Vanilla Score
    van_score = _values_for_vanilla_across_ticks(topk["score"], n_m)
    if van_score is not None:
        ax.plot(
            x_pos, van_score,
            c=BASELINE_COLOR,
            marker="o",
            markersize=SCORE_MARKERSIZE,
            linewidth=SCORE_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=_baseline_stat_label(mode),
        )

    # LASER Score
    has_laser_scores = laser_df["score"].notna().any()
    las_score = (
        _values_for_laser_starting_at_topk(topk["score"], laser_df["score"].tolist())
        if has_laser_scores
        else None
    )
    if las_score is not None:
        ax.plot(
            x_pos, las_score,
            c=LASER_COLOR, marker="o",
            markersize=SCORE_MARKERSIZE, linewidth=SCORE_LINEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=_mode_label(mode),
        )

    ax.set_ylabel("Score")
    ax.set_xlabel(r"$d$")  # Italic d
    ax.set_ylim(0, 1)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    
    # ax.legend(frameon=False)

    plt.tight_layout()
    out_path = os.path.join(
        PLOT_DIR,
        f"{model}_{dataset_key}{_mode_filename_tag(mode)}_score.pdf",
    )
    sns.despine(fig)
    plt.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)
    print(f"Saved Score plot: {out_path}")


def save_global_legend_only(mode: str):
    """
    Save a single global legend for Iagg + Score plots.
    Dataset-independent. Generated once per run.
    """
    _set_plot_style()

    ncol = 7
    fig, ax = create_legend_canvas(plt)

    handles = []
    labels = []

    # ---------- Iagg ----------
    h_loadonly, = ax.plot(
        [], [],
        linestyle=":",
        linewidth=IAGG_LINEWIDTH,
        color=LOADONLY_COLOR,
        label=_local_only_label(mode),
    )
    handles.append(h_loadonly)
    labels.append(_local_only_label(mode))

    baseline_p50_label = _baseline_stat_label(mode, "P50")
    h_van_p50, = ax.plot(
        [], [],
        c=BASELINE_COLOR, marker="o",
        markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
        label=baseline_p50_label,
    )
    handles.append(h_van_p50)
    labels.append(baseline_p50_label)

    baseline_p95_label = _baseline_stat_label(mode, "P95")
    h_van_p95, = ax.plot(
        [], [],
        c=BASELINE_COLOR, marker="D",
        markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
        linestyle="--",
        markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
        label=baseline_p95_label,
    )
    handles.append(h_van_p95)
    labels.append(baseline_p95_label)

    h_las_p50, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="o",
        markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
        label=f"{_mode_label(mode)} P50",
    )
    handles.append(h_las_p50)
    labels.append(f"{_mode_label(mode)} P50")

    h_las_p95, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="D",
        markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
        linestyle="--",
        markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
        label=f"{_mode_label(mode)} P95",
    )
    handles.append(h_las_p95)
    labels.append(f"{_mode_label(mode)} P95")

    # ---------- Score ----------
    score_baseline_label = _score_baseline_label(mode)
    h_score_van, = ax.plot(
        [], [],
        c=BASELINE_COLOR,
        marker="o",
        markersize=SCORE_MARKERSIZE,
        linewidth=SCORE_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        label=score_baseline_label,
    )
    handles.append(h_score_van)
    labels.append(score_baseline_label)

    h_score_las, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="o",
        markersize=SCORE_MARKERSIZE, linewidth=SCORE_LINEWIDTH,
        markeredgecolor=MARKER_EDGECOLOR,
        markeredgewidth=MARKER_EDGEWIDTH,
        label=f"Score: {_mode_label(mode)}",
    )
    handles.append(h_score_las)
    labels.append(f"Score: {_mode_label(mode)}")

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

    out_path = os.path.join(
        PLOT_DIR,
        f"balance_legend_global{_mode_filename_tag(mode)}.pdf",
    )
    sns.despine(fig)
    save_legend_pdf(plt, out_path)
    plt.close(fig)
    print(f"Saved global legend-only plot: {out_path}")

# ---------------- MAIN ----------------

def process_datasets(model: str, datasets: list[str], c_value: int, mode: str, tfix: float):
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    for dataset in datasets:

        print(f"--- Processing {dataset} ---")

        # 1. MV Plot
        save_mv_plot(model, dataset, c_value, mode)
        
        # 2. Iagg Plot
        save_iagg_plot(model, dataset, c_value, mode, tfix)
        
        # 3. Score Plot
        save_score_plot(model, dataset, c_value, mode, tfix)

    save_global_legend_only(mode)
    save_mv_legend_only(model, c_value, mode)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Balance Analysis (Individual 6x6 Plots)")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model name",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=DATASET_CHOICES + ["all"],
        help="Dataset key or 'all'",
    )
    parser.add_argument(
        "--c",
        type=int,
        required=True,
        help="C value",
    )
    parser.add_argument(
        "--mode",
        choices=["laser", "comm", "comm-only"],
        default="laser",
        help="LASER log family to plot.",
    )
    parser.add_argument(
        "--tfix",
        type=float,
        default=0.4,
        help="t_fix score sweep value for comm-only score plots.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    if args.dataset == "all":
        target_datasets = DATASET_CHOICES
    else:
        target_datasets = [args.dataset]
        
    process_datasets(args.model, target_datasets, args.c, args.mode, args.tfix)
