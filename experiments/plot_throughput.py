import os
import json
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import numpy as np
import itertools

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
# Set global font family to Times New Roman

def _set_plot_style():
    """
    - seaborn whitegrid, paper context
    - Times New Roman (via explicit TTF addfont)
    - no top/right spines
    - light grid
    - vector-friendly font embedding for PDF/PS
    """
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
        "xtick.labelsize": 22,
        "ytick.labelsize": 24,
        "axes.labelsize": 28,
    })

BASELINE_COLOR = "navy"

# ------------------------------------------------------------
# Fixed experiment layout 
# ------------------------------------------------------------
MODEL_LASER_CM = {
    "mixtral": {"c": 6, "m_list": [3, 4, 5]},
    "deepseek": {"c": 10, "m_list": [7, 8, 9]},
    "qwen": {"c": 16, "m_list": [9, 10, 11, 12, 13, 14]},
}

LASER_MODE_CONFIG = {
    "laser": {
        "folder_prefix": "laser",
        "label_prefix": "LASER",
        "filename_tag": "",
    },
    "comm": {
        "folder_prefix": "laser-comm",
        "label_prefix": "LASER-Comm",
        "filename_tag": "_comm",
    },
    "comm-only": {
        "folder_prefix": "laser-comm-only",
        "label_prefix": "LASER Comm-Only",
        "filename_tag": "_comm_only",
    },
}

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
        f"{mode_config['label_prefix']} (c={c}, d={m})" for m in m_list
    ]

    return baseline_sources, laser_sources, laser_legends


def parse_filename(fname: str):
    pattern = r"bench_io(\d+)x(\d+)_mc(\d+)_np(\d+)_ar(\d+)_([^.]+)\.json"
    match = re.match(pattern, fname)
    if not match:
        return None
    input_len, output_len, conc, nprompts, ar, dataset = match.groups()
    return {
        "input_len": int(input_len) if input_len != "0" else "dataset_defined",
        "output_len": int(output_len) if output_len != "0" else "dataset_defined",
        "concurrency": int(conc),
        "num_prompts": int(nprompts),
        "arrival_rate": int(ar),
        "dataset": dataset,
    }


def load_records_from_dir(result_dir: str):
    records = []
    for fname in os.listdir(result_dir):
        if not fname.endswith(".json"):
            continue
        info = parse_filename(fname)
        if not info:
            continue

        path = os.path.join(result_dir, fname)
        with open(path, "r") as f:
            data = json.load(f)

        record = {**info}
        for key, value in data.items():
            new_key = key
            if new_key.startswith("mean_"):
                new_key = new_key[5:]
            if new_key.endswith("_ms"):
                new_key = new_key[:-3]
            record[new_key] = value
        records.append(record)

    return records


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
        fig, ax = plt.subplots(1, 1, figsize=(6, 6), layout="tight")

        # Reset cycle iterators so both plots have same colors for same models
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
        linestyles = itertools.cycle(["--", "-.", ":"])

        # 1. Plot Baseline
        ax.plot(
            df_baseline["arrival_rate"],
            df_baseline[metric_col],
            c=BASELINE_COLOR,
            marker="o",
            markersize=10,
            linewidth=2.5,
            markeredgewidth=0.8,
            markeredgecolor="gray",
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
                    linewidth=2.5,
                    markersize=10,
                    markeredgewidth=0.8,
                    markeredgecolor="gray",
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
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Saved: {output_path}")
        plt.close(fig)

    def save_legend_only():
        # Create a dummy figure
        fig_width = max(10.5, 2.3 * (len(laser_legends) + 1))
        fig = plt.figure(figsize=(fig_width, 1.0))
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
            linewidth=1.3,
            markersize=10,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label="Top-k baseline",
        )
        handles.append(h_base)
        labels.append("Top-k baseline")

        # ---- LASER variants ----
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
        linestyles = itertools.cycle(["--", "-.", ":"])

        for i, label in enumerate(laser_legends):
            h, = ax.plot(
                [],
                [],
                marker=next(markers),
                linestyle=next(linestyles),
                color=colors[i % len(colors)],
                linewidth=1.3,
                markersize=7.5,
                markeredgewidth=0.8,
                markeredgecolor="gray",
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
            ncol=len(handles),
            frameon=False,
            columnspacing=1.2,
            handlelength=2.0,
            handletextpad=0.5,
            borderaxespad=0.0,
        )

        filename_tag = LASER_MODE_CONFIG[args.mode]["filename_tag"]
        outname = f"{args.model}{filename_tag}_throughput_legend.pdf"
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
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
