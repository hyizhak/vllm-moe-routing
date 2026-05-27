import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import itertools

from utils.laser_common import (
    LASER_MODE_CONFIG,
    THROUGHPUT_MODEL_LASER_CM as MODEL_LASER_CM,
    load_benchmark_records_from_dir as load_records_from_dir,
)
from utils.plot_style import (
    BASELINE_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    LEGEND_LINEWIDTH,
    LEGEND_MARKERSIZE,
    LEGEND_PLOT_FIGSIZE,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    MV_LINESTYLES,
    MV_LINEWIDTH,
    MV_MARKERS,
    PLOT_FIGSIZE,
    THROUGHPUT_RCPARAMS,
    set_plot_style,
)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=THROUGHPUT_RCPARAMS)

# ------------------------------------------------------------
# Path construction
# ------------------------------------------------------------
def build_source(results_root: str, folder_stem: str):
    return {
        "analysis_csv": os.path.join(
            results_root, f"{folder_stem}-analysis", "all_results_combined.csv"
        ),
        "raw_dir": os.path.join(results_root, f"{folder_stem}-results"),
    }


def build_paths(model: str, p: str, results_root: str, mode: str):
    if model not in MODEL_LASER_CM:
        raise ValueError(f"Unknown model '{model}'")
    if mode not in LASER_MODE_CONFIG:
        raise ValueError(f"Unknown LASER mode '{mode}'")

    baseline_sources = [
        build_source(results_root, f"{model}-topk-{p}"),
        build_source(results_root, f"{model}-{p}"),
    ]

    c = MODEL_LASER_CM[model]["c"]
    m_list = MODEL_LASER_CM[model]["m_list"]
    mode_config = LASER_MODE_CONFIG[mode]

    laser_sources = [
        build_source(
            results_root,
            f"{model}-{mode_config['folder_prefix']}-{c}-{m}-{p}",
        )
        for m in m_list
    ]

    laser_legends = [
        f"{mode_config['label_prefix']} (d={m})" for m in m_list
    ]

    return baseline_sources, laser_sources, laser_legends


def load_result_table(source):
    analysis_csv = source["analysis_csv"]
    raw_dir = source["raw_dir"]

    if os.path.exists(analysis_csv):
        return pd.read_csv(analysis_csv), analysis_csv

    if os.path.isdir(raw_dir):
        records = load_records_from_dir(raw_dir)
        if records:
            return pd.DataFrame(records), raw_dir

    raise FileNotFoundError(
        "No result table found. Tried "
        f"{analysis_csv} and raw JSON directory {raw_dir}"
    )


def load_first_available_result_table(sources, label: str):
    errors = []
    for source in sources:
        try:
            return load_result_table(source)
        except FileNotFoundError as exc:
            errors.append(str(exc))

    tried = "\n".join(f"  - {err}" for err in errors)
    raise FileNotFoundError(f"{label} data not found. Tried:\n{tried}")


def filter_result_table(df: pd.DataFrame, dataset: str):
    if "arrival_rate" not in df.columns:
        raise KeyError("Required column 'arrival_rate' not found")
    if "dataset" not in df.columns:
        raise KeyError("Required column 'dataset' not found")

    return (
        df[df["arrival_rate"] > 0]
        .loc[lambda x: x["dataset"].astype(str).str.contains(dataset, na=False)]
        .sort_values("arrival_rate")
    )

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_LASER_CM.keys()))
    parser.add_argument(
        "--p",
        required=True,
        help="Parallelism suffix, e.g. tp2 / ep2 / dpep2 / pp2",
    )
    parser.add_argument(
        "--dataset", 
        default="gsm8k", 
        help="Dataset name"
    )
    parser.add_argument(
        "--mode",
        choices=list(LASER_MODE_CONFIG.keys()),
        default="laser",
        help="LASER variant folder prefix to plot",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--outdir", default="plots")
    # Removed outfile since we now generate two distinct files
    args = parser.parse_args()

    baseline_sources, laser_sources, laser_legends = build_paths(
        args.model, args.p, args.results_root, args.mode
    )

    # ------------------------------------------------------------
    # Data loading + FILTER arrival_rate == 0
    # ------------------------------------------------------------
    baseline_data, baseline_origin = load_first_available_result_table(
        baseline_sources, "Baseline"
    )
    print(f"Loaded baseline data: {baseline_origin}")
    df_baseline = filter_result_table(baseline_data, args.dataset)
    if df_baseline.empty:
        raise ValueError(f"No baseline rows matched dataset '{args.dataset}'")

    dfs_laser = []
    for source in laser_sources:
        try:
            df, origin = load_result_table(source)
            print(f"Loaded LASER data: {origin}")
            dfs_laser.append(filter_result_table(df, args.dataset))
        except FileNotFoundError as exc:
            print(f"Warning: {exc}")
            dfs_laser.append(None)

    # Collect arrival rates for ticks
    all_rates = sorted(
        set(df_baseline["arrival_rate"]).union(
            *[set(df["arrival_rate"]) for df in dfs_laser if df is not None]
        )
    )

    # Throughput column resolution
    def get_throughput_key(df):
        if "total_token_throughput" in df.columns:
            return "total_token_throughput"
        if "output_throughput" in df.columns:
            return "output_throughput"
        return None

    tkey_base = get_throughput_key(df_baseline)
    if tkey_base is None:
        raise KeyError("No throughput column found in baseline data")

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------
    # Generic Plotting Function
    # ------------------------------------------------------------
    def plot_metric(metric_col, ylabel, title_suffix, filename_suffix):
        _set_plot_style()
        # Create a square figure (6x6 inches)
        fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

        # Reset cycle iterators so both plots have same colors for same models
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        markers = itertools.cycle(MV_MARKERS)
        linestyles = itertools.cycle(MV_LINESTYLES)

        # 1. Plot Baseline
        ax.plot(
            df_baseline["arrival_rate"],
            df_baseline[metric_col],
            c=BASELINE_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="Top-k baseline",
            zorder=10,
        )

        # 2. Plot LASER variants
        for i, df in enumerate(dfs_laser):
            if df is None:
                continue

            color = colors[i % len(colors)]
            marker = next(markers)
            style = next(linestyles)
            label = laser_legends[i]
            
            # Determine column name for this specific dataframe
            # (Mainly needed for throughput which might vary, Latency is usually consistent)
            current_col = metric_col
            if metric_col == tkey_base: # If we are plotting throughput
                current_col = get_throughput_key(df)
            
            if current_col and current_col in df.columns:
                ax.plot(
                    df["arrival_rate"],
                    df[current_col],
                    marker=marker,
                    linestyle=style,
                    color=color,
                    linewidth=IAGG_LINEWIDTH,
                    markersize=IAGG_MARKERSIZE,
                    markeredgewidth=MARKER_EDGEWIDTH,
                    markeredgecolor=MARKER_EDGECOLOR,
                    label=label,
                )

        # 3. Formatting
        # plt.title(f"{args.model} {args.p} {title_suffix}", fontsize=16, fontweight="bold")
        
        plt.xlabel("Request Rate (req/s)")
        plt.ylabel(ylabel)
        
        plt.xticks(all_rates)
        # plt.legend(loc="best")
        
        # Save
        filename_tag = LASER_MODE_CONFIG[args.mode]["filename_tag"]
        outname = (
            f"{args.model}_{args.p}_{args.dataset}"
            f"{filename_tag}_{filename_suffix}.pdf"
        )
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        print(f"Saved: {output_path}")
        plt.close(fig)

    def save_legend_only():
        # Create a dummy figure
        ncol = len(laser_legends) + 1
        fig = plt.figure(figsize=(1.9 * ncol, LEGEND_PLOT_FIGSIZE[1]))
        ax = fig.add_subplot(111)

        handles = []
        labels = []

        # ---- Baseline (must match plot style) ----
        h_base, = ax.plot(
            [],
            [],
            marker="o",
            linestyle="-",
            color=BASELINE_COLOR,
            linewidth=MV_LINEWIDTH,
            markersize=LEGEND_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label="Top-k baseline",
        )
        handles.append(h_base)
        labels.append("Top-k baseline")

        # ---- LASER variants ----
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        markers = itertools.cycle(MV_MARKERS)
        linestyles = itertools.cycle(MV_LINESTYLES)

        for i, label in enumerate(laser_legends):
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
                label=label,
            )
            handles.append(h)
            labels.append(label)

        # Remove axes
        ax.axis("off")

        # Single-row legend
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

        filename_tag = LASER_MODE_CONFIG[args.mode]["filename_tag"]
        outname = f"{args.model}{filename_tag}_throughput_legend.pdf"
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

        print(f"Saved legend: {output_path}")


    # ------------------------------------------------------------
    # Generate Plots
    # ------------------------------------------------------------
    
    # 1. End-to-End Latency
    plot_metric(
        metric_col="e2el", 
        ylabel="Latency (ms)", 
        title_suffix="E2E Latency", 
        filename_suffix="latency"
    )

    # 2. Throughput
    plot_metric(
        metric_col=tkey_base, 
        ylabel="Tokens / Second", 
        title_suffix="Throughput", 
        filename_suffix="throughput"
    )

    save_legend_only()

if __name__ == "__main__":
    main()
