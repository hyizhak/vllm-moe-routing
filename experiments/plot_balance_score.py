"""Post-balance (LASER-Load) figures: rank-level balance and pb-arm scores.

Owns, for one (model, dataset, batch) cell:
  *_pb_only_iagg.pdf   rank-level I_agg vs m
  *_pb_only_mv.pdf     rank-level MV per layer
  *_pb_only_score.pdf  lm-eval score vs m, post-balance runs

Reads the pb-only profiling root (default
full-results/profiling-ll-pb-ep8sim-cf1p0) and the pb-only eval results via the
{model}-laser-pb-{c}-{m}-results symlinks. Balance is reported at RANK level:
step time is set by the slowest rank, so per-expert skew inside a rank cannot
affect latency. The comm arm is plot_comm_score.py.
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import itertools

from utils.laser_common import (
    DATASET_CHOICES,
    PLOT_MODEL_CONFIGS as MODEL_CONFIGS,
    THROUGHPUT_MODEL_LASER_CM,
    first_existing_path as _first_existing_path,
    load_oracle_scores,
    load_score_from_json as _load_score_from_json,
    score_json_path_for_setting as common_score_json_path_for_setting,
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
    LASER_LOAD_COLOR,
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
    routing_variant_colors,
    save_legend_pdf,
    set_plot_style,
)

# ================= Configuration =================

# Data source: DeepEP HT profiling sidecars (the balancing-log model
# instrumentation was removed). Set from the CLI in main().
RUNTIME = {
    "root": "full-results/profiling",
    "batch": None,
    "direction": "fwd",
    # --from-csv: read the tracked metric tables instead of the untracked
    # sidecars. Holds the CSV variant label (see export_metrics.py) or None.
    "csv_variant": None,
    # Pooled (prefill+decode) by default, matching the reported RF/I_agg
    # numbers. Mixing bases across figures and text describes two different
    # quantities as one -- pooled RF runs up to 0.034 above decode-only.
    "phase": "all",
}
PLOT_DIR = "plots"

SCORE_DIR = "../lm-eval/"

MODE_LABELS = {
    "laser": "LASER-Load",
    "comm": "LASER-Comm",
    "comm-only": "LASER-Comm",
    "ema-load": "LASER-Load",
    # post_balance_only: plain top-k assignment, then the hard rank rebalance.
    "pb-only": "LASER-Load",
}

MODE_FILENAME_TAGS = {
    "laser": "",
    "comm": "_comm",
    "comm-only": "_comm_only",
    "ema-load": "_ema_load",
    "pb-only": "_pb_only",
}

IAGG_YLIMS = {
    ("deepseek", "laser"): (0.8, 4.4),
}

# Historical per-model overrides for the MV-vs-layer series. qwen used to
# carry a wider m grid than the other models; it is now [10, 16, 22] like
# deepseek, so no override is needed and its legend matches the others.
MV_LAYER_D_VALUES: dict[str, list[int]] = {}

def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=LARGE_RCPARAMS)


_SOURCE_CACHE: dict[tuple, object] = {}


def _sidecar_source(model: str, dataset_key: str):
    key = (model, dataset_key)
    if key not in _SOURCE_CACHE:
        if RUNTIME["csv_variant"]:
            _SOURCE_CACHE[key] = MetricsCsvSource(
                RUNTIME["root"],
                model,
                dataset_key,
                RUNTIME["batch"],
                RUNTIME["csv_variant"],
                phase=RUNTIME["phase"],
                m_values=MODEL_CONFIGS[model]["values"],
            )
        else:
            _SOURCE_CACHE[key] = ProfilingSidecarSource(
                RUNTIME["root"],
                model,
                dataset_key,
                RUNTIME["batch"],
                RUNTIME["direction"],
                m_values=MODEL_CONFIGS[model]["values"],
                phase=RUNTIME["phase"],
            )
    return _SOURCE_CACHE[key]


def _stat(df, name: str, fallback):
    """Exported statistic from a CSV-backed frame, else recomputed.

    Per-m figures need quantiles over a distribution the metric CSV does not
    carry, so :class:`MetricsCsvSource` publishes the exported quantiles in
    ``DataFrame.attrs``. Sidecar frames carry no attrs and fall through to
    ``fallback``, which computes the same statistic from the raw rows.
    """
    value = df.attrs.get(name) if df is not None else None
    return float(value) if value is not None else fallback()


def _plot_m_values(model: str, dataset_key: str) -> list[int]:
    """m values with profiling data, falling back to the configured list."""
    discovered = _sidecar_source(model, dataset_key).m_values
    return discovered or list(MODEL_CONFIGS[model]["values"])


def _mode_filename_tag(mode: str) -> str:
    return MODE_FILENAME_TAGS.get(mode, f"_{mode.replace('-', '_')}")


def _mode_label(mode: str) -> str:
    return MODE_LABELS.get(mode, "LASER-Load")


def _mode_color(mode: str) -> str:
    if mode in ("comm", "comm-only"):
        return LASER_COMM_COLOR
    return LASER_LOAD_COLOR


def _local_only_label(mode: str) -> str:
    if mode == "comm-only":
        return "Local-only"
    if mode == "pb-only":
        return "Balanced (cap)"
    return "Load-only (I=1)"


def _baseline_label(mode: str) -> str:
    return "Top-k baseline"


def _baseline_stat_label(mode: str, stat: str | None = None) -> str:
    label = "Vanilla"
    return f"{label} {stat}" if stat else label


def _score_baseline_label(mode: str) -> str:
    return "Score: Vanilla"


def _iagg_ylim(model: str, mode: str, i_max: float):
    # I_agg is max/mean, so 1.0 is a hard floor (perfect balance) and anything
    # below it is unreachable -- a 0-2 axis wastes half its height. Measured
    # rank-level values span 1.002 (deepseek-humaneval, converged) to 1.884
    # (mixtral-humaneval, starved), so 1-2 uses 88% of the axis versus 44% for
    # 0-2 while staying fixed across models, which is what makes "how close to
    # 1.0 did it get" comparable between cells. It also lines up with the MV
    # figure's 0-1 window, since MV = I_agg - 1.
    return IAGG_YLIMS.get((model, mode), (1.0, 2.0))


def load_single_log(
    model: str,
    dataset_key: str,
    c_val: int,
    m_value: int,
    mode: str,
):
    """Per-(decode step, layer) il/mv frame from the LASER replay sidecar.

    The sidecar loader already filters to full decode steps (send_rows
    within ±10% of the replay batch), so the old warmup/step-fraction
    trimming is unnecessary. c_val/mode only label the run: profiling
    replays are comm-only with the model-default candidate count.
    """
    df = _sidecar_source(model, dataset_key).laser_frame(m_value)
    return None if df.empty else df


def load_topk_log(model: str, dataset_key: str):
    df = _sidecar_source(model, dataset_key).topk_frame()
    return None if df.empty else df


def score_json_path_for_setting(
    model: str,
    dataset_key: str,
    c_value: int,
    m_value: int | None,
    mode: str,
    tfix: float,
) -> str | None:
    # pb-only must not fall back to the shared {model}-laser-{c}-{m}-results
    # tree: that points at the comm-only evals, so the balance figures would
    # plot comm-only accuracy against pb-only balance.
    if mode == "pb-only" and m_value is not None:
        pb_name = f"{model}-laser-pb-{c_value}-{m_value}-results"
        return _first_existing_path([
            os.path.join(SCORE_DIR, pb_name, "results_all_tasks.json"),
        ])

    common_path = common_score_json_path_for_setting(
        model, dataset_key, c_value, m_value, score_dir=SCORE_DIR
    )
    if m_value is None:
        return common_path

    if mode != "comm-only":
        combined_name = f"{model}-laser-{c_value}-{m_value}-results"
        previous_name = f"{model}-laser-{c_value}-{m_value}-0.3-results"
        previous_comm_name = (
            f"{model}-laser-comm-only-e06-t03-{c_value}-{m_value}-results"
        )
        candidates = [
            os.path.join(SCORE_DIR, combined_name, "results_all_tasks.json"),
            os.path.join(
                SCORE_DIR,
                "results",
                combined_name,
                "results_all_tasks.json",
            ),
            os.path.join(
                SCORE_DIR,
                "results",
                previous_name,
                "results_all_tasks.json",
            ),
            os.path.join(
                SCORE_DIR,
                "results_misc",
                previous_name,
                "results_all_tasks.json",
            ),
            common_path,
            os.path.join(
                SCORE_DIR,
                previous_comm_name,
                "results_all_tasks.json",
            ),
            os.path.join(
                SCORE_DIR,
                "results",
                previous_comm_name,
                "results_all_tasks.json",
            ),
        ]
        return next(
            (
                path
                for path in candidates
                if _load_score_from_json(path, dataset_key) is not None
            ),
            _first_existing_path(candidates) or common_path,
        )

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
    m_values = _plot_m_values(model, dataset_key)

    # ---- topk once ----
    topk_p50 = topk_p95 = None
    df_topk = load_topk_log(model, dataset_key)
    if df_topk is not None and "il_rank8" in df_topk.columns:
        step_iagg = df_topk.groupby("step")["il_rank8"].mean()
        topk_p50 = _stat(df_topk, "il_rank8_p50", lambda: float(step_iagg.quantile(0.50)))
        topk_p95 = _stat(df_topk, "il_rank8_p95", lambda: float(step_iagg.quantile(0.95)))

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
        df = load_single_log(model, dataset_key, c_value, m, mode)

        p50 = p95 = None
        if df is not None and "il_rank8" in df.columns:
            step_iagg = df.groupby("step")["il_rank8"].mean()
            p50 = _stat(df, "il_rank8_p50", lambda: float(step_iagg.quantile(0.50)))
            p95 = _stat(df, "il_rank8_p95", lambda: float(step_iagg.quantile(0.95)))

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
    values = MV_LAYER_D_VALUES.get(model, _plot_m_values(model, dataset_key))
    num_layers = cfg["num_layers"]

    _set_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    colors = routing_variant_colors(model, values)
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)

    df_topk = load_topk_log(model, dataset_key)
    if df_topk is not None and "mv" in df_topk.columns:
        layer_mv_topk = df_topk.groupby("layer_idx")["mv_rank8"].mean().sort_index()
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
        df = load_single_log(model, dataset_key, c_value, m, mode)
        if df is None or "mv" not in df.columns:
            continue

        layer_mv = df.groupby("layer_idx")["mv_rank8"].mean().sort_index()
        ax.plot(
            layer_mv.index,
            layer_mv.values,
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i],
            linewidth=MV_LINEWIDTH,
            markersize=MV_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            alpha=0.9,
            label=f"{_mode_label(mode)} (c={c_value}, d={m})",
        )

    ax.set_xlabel("Layer")
    ax.set_ylabel("MV")
    # Rank-level MV is I_agg - 1, so it sits near 0 when balanced and stays
    # well under 1 on every measured cell.
    ax.set_ylim(0, 1)
    ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))

    plt.tight_layout()
    out_path = os.path.join(
        PLOT_DIR,
        f"{model}_{dataset_key}_bs{RUNTIME['batch']}"
        f"{_mode_filename_tag(mode)}_mv.pdf",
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
    values = MV_LAYER_D_VALUES.get(model, cfg["values"])

    ncol = 1 + len(values)
    fig, ax = create_legend_canvas(
        plt,
        font_size=legend_fontsize_for_model(model),
    )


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
    colors = routing_variant_colors(model, values)
    markers = itertools.cycle(MV_MARKERS)
    linestyles = itertools.cycle(MV_LINESTYLES)

    for i, m in enumerate(values):
        h, = ax.plot(
            [],
            [],
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i],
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
            c=_mode_color(mode), marker="o",
            markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
            label=f"{_mode_label(mode)} P50",
        )
    if las_p95 is not None:
        ax.plot(
            x_pos, las_p95,
            c=_mode_color(mode), marker="D",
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
        print(f"{_mode_label(mode)} P50:", las_p50)
    if las_p95 is not None:
        print(f"{_mode_label(mode)} P95:", las_p95)

    plt.tight_layout()
    out_path = os.path.join(
        PLOT_DIR,
        f"{model}_{dataset_key}_bs{RUNTIME['batch']}"
        f"{_mode_filename_tag(mode)}_iagg.pdf",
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
            c=_mode_color(mode), marker="o",
            markersize=SCORE_MARKERSIZE, linewidth=SCORE_LINEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=_mode_label(mode),
        )

    oracle_mode = "local" if mode == "comm-only" else "load"
    oracle_score = load_oracle_scores(
        model,
        dataset_key,
        score_dir=SCORE_DIR,
    )[oracle_mode]
    if oracle_score is not None:
        ax.axhline(
            oracle_score,
            color=LOADONLY_COLOR,
            linestyle=":",
            linewidth=IAGG_LINEWIDTH,
            label=_local_only_label(mode),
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
        f"{model}_{dataset_key}_bs{RUNTIME['batch']}"
        f"{_mode_filename_tag(mode)}_score.pdf",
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
    if oracle_score is not None:
        print(f"{_local_only_label(mode)} score: {oracle_score:.6f}")


def save_global_legend_only(mode: str):
    """
    Save a single global legend for Iagg + Score plots.
    Dataset-independent. Generated once per run.
    """
    _set_plot_style()

    ncol = 7
    fig, ax = create_legend_canvas(plt)
    fig.set_size_inches(2.25 * ncol, 1.0, forward=True)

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
        c=_mode_color(mode), marker="o",
        markersize=IAGG_MARKERSIZE, linewidth=IAGG_LINEWIDTH,
        markeredgewidth=MARKER_EDGEWIDTH, markeredgecolor=MARKER_EDGECOLOR,
        label=f"{_mode_label(mode)} P50",
    )
    handles.append(h_las_p50)
    labels.append(f"{_mode_label(mode)} P50")

    h_las_p95, = ax.plot(
        [], [],
        c=_mode_color(mode), marker="D",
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
        c=_mode_color(mode), marker="o",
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
        default=None,
        help="C value (default: the model's serving candidate count)",
    )
    parser.add_argument(
        "--profiling-root",
        type=str,
        default="full-results/profiling-ll-pb-ep8sim-cf1p0",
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
        "--outdir",
        type=str,
        default=None,
        help="Figure output dir (default: experiments/new-figures).",
    )
    parser.add_argument(
        "--mode",
        choices=["laser", "comm", "comm-only", "ema-load", "pb-only"],
        default="pb-only",
        help="LASER log family to plot. This script is the post-balance arm; "
             "the comm-only arm lives in plot_comm_score.py, which owns the "
             "RF and comm-score figures.",
    )
    parser.add_argument(
        "--tfix",
        type=float,
        default=0.4,
        help="t_fix score sweep value for comm-only score plots.",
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
        const="pb-only-ep8sim-cf1p0",
        default=None,
        metavar="VARIANT",
        help="Read full-results/metrics_per_{config,layer}.csv instead of the "
             "profiling sidecars, which are not tracked in git. VARIANT is the "
             "arm label used by export_metrics.py "
             "(default: pb-only-ep8sim-cf1p0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    RUNTIME["root"] = args.profiling_root
    RUNTIME["batch"] = args.batch
    RUNTIME["direction"] = args.direction
    RUNTIME["csv_variant"] = args.from_csv
    RUNTIME["phase"] = args.phase
    PLOT_DIR = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "new-figures")

    c_value = args.c
    if c_value is None:
        c_value = THROUGHPUT_MODEL_LASER_CM[args.model]["c"]

    if args.dataset == "all":
        target_datasets = DATASET_CHOICES
    else:
        target_datasets = [args.dataset]

    process_datasets(args.model, target_datasets, c_value, args.mode, args.tfix)
