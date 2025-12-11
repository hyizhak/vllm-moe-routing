import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ----------------------------------------------------
# Config
# ----------------------------------------------------
OUTPUT_DIRS = [
    "llama-1b_tp1_analysis",
    "llama-1b_tp2_analysis",
    "llama-8b_tp4_analysis",
    "llama-8b_tp8_analysis",
]
CSV_NAME = "all_results_combined.csv"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ----------------------------------------------------
# Load all CSVs and annotate
# ----------------------------------------------------
records = []
for d in OUTPUT_DIRS:
    csv_path = os.path.join(d, CSV_NAME)
    if not os.path.exists(csv_path):
        print(f"Missing file: {csv_path}")
        continue
    df = pd.read_csv(csv_path)
    # Parse model info from directory name
    model = "1B" if "1b" in d.lower() else "8B"
    if "tp1" in d.lower():
        tp = "TP1"
    elif "tp2" in d.lower():
        tp = "TP2"
    elif "tp4" in d.lower():
        tp = "TP4"
    elif "tp8" in d.lower():
        tp = "TP8"
    else:
        tp = "Unknown"
    df["model"] = model
    df["tp"] = tp
    records.append(df)

if not records:
    raise RuntimeError("No CSV files found under specified OUTPUT_DIRS")

df = pd.concat(records, ignore_index=True)

# ----------------------------------------------------
# Filter for sharegpt only
# ----------------------------------------------------
df = df[df["dataset"].str.contains("sharegpt", case=False, na=False)]

metrics = ["e2el", "ttft", "tpot", "prefill", "decode", "infer", "queue", "request_throughput"]
titles = {
    "e2el": "End-to-End Latency (ms)",
    "ttft": "Time to First Token (ms)",
    "tpot": "Time per Output Token (ms)",
    "prefill": "Prefill Time (ms)",
    "decode": "Decode Time (ms)",
    "infer": "Inference Time (ms)",
    "queue": "Queue Time (ms)",
    "request_throughput": "Throughput (req/s)"
}

# ----------------------------------------------------
# Compute y-limits for global consistency
# ----------------------------------------------------
# y_limits = {}
# for m in metrics:
#     vals = df[m].dropna()
#     if len(vals) == 0:
#         continue
#     ymin, ymax = vals.min(), vals.max()
#     pad = (ymax - ymin) * 0.1
#     y_limits[m] = (ymin - pad, ymax + pad)

# ----------------------------------------------------
# Draw barplots separately for 1B and 8B
# ----------------------------------------------------
palette = {"TP1": "#1f77b4", "TP2": "#ff7f0e", "TP4": "#2ca02c", "TP8": "#d62728"}
models = ["1B", "8B"]

for model in models:
    model_df = df[df["model"] == model]
    if model_df.empty:
        continue

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])

    axes = [
        fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1:3])  # queue + throughput wide
    ]

    for i, m in enumerate(metrics):
        ax = axes[i]
        sns.barplot(
            data=model_df,
            x="arrival_rate",
            y=m,
            hue="tp",
            ax=ax,
            palette=palette,
            errorbar=None,
            width=0.75
        )
        ax.set_title(titles[m], weight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlabel("Arrival Rate (req/s)" if i >= len(metrics) - 4 else "")
        ax.set_ylabel("Value")
        # ax.set_ylim(*y_limits.get(m, (None, None)))

    # Handle layout and legend
    handles, labels = axes[0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.suptitle(f"ShareGPT Performance — {model} Model", fontsize=14, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    out_path = os.path.join(PLOT_DIR, f"sharegpt_{model}_barplots.png")
    plt.savefig(out_path, dpi=250)
    plt.close()
    print(f"Saved: {out_path}")

print("Finished — Two separate barplot figures created (1B, 8B).")

# ----------------------------------------------------
# Additional Plots: Throughput–Latency & Queue Breakdown
# ----------------------------------------------------

print("\nGenerating Throughput–Latency and Queueing Breakdown plots...")


def plot_throughput_latency_subplots(df):
    """Plot Throughput–Latency Tradeoff for 1B and 8B models with identical subplot sizes."""

    models = ["1B", "8B"]
    palette = {"TP1": "#1f77b4", "TP2": "#ff7f0e", "TP4": "#2ca02c", "TP8": "#d62728"}

    # Create fixed-size subplots (no auto layout)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plt.subplots_adjust(wspace=0.28, left=0.08, right=0.97, top=0.88, bottom=0.15)

    for ax, model in zip(axes, models):
        model_df = df[df["model"] == model]
        if model_df.empty:
            continue

        for tp, subdf in model_df.groupby("tp"):
            subdf = subdf.sort_values("request_throughput")
            ax.plot(
                subdf["request_throughput"],
                subdf["e2el"],
                marker="o",
                linewidth=1.8,
                label=tp,
                color=palette.get(tp, None),
            )

        ax.set_title(f"{model} Model", fontsize=12, weight="bold")
        ax.set_xlabel("Throughput (req/s)", fontsize=11)
        ax.set_ylabel("End-to-End Latency (ms)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Draw legend outside of the plotting area (prevents size distortion)
        box = ax.get_position()
        ax.set_position([box.x0, box.y0, box.width * 0.85, box.height])  # shrink plot slightly
        ax.legend(
            title="TP",
            fontsize=9,
            title_fontsize=10,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5)  # place legend outside
        )

    # Add common title manually
    fig.text(0.5, 0.95, "Throughput–Latency Tradeoff Across Model Scales",
             ha="center", va="center", fontsize=13, weight="bold")

    out_path = os.path.join(PLOT_DIR, "throughput_latency_subplots.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


import matplotlib.colors as mcolors

def plot_queueing_breakdown(df, model_name):
    """Plot stacked queueing delay breakdown for each tensor parallel (TP) configuration."""

    plt.figure(figsize=(9, 5))

    # Unique arrival rates (sorted for consistent x-axis ordering)
    arrival_rates = sorted(df["arrival_rate"].unique())
    x = np.arange(len(arrival_rates))
    bar_width = 0.35

    # Define base colors for different GPU configurations
    tp_colors = {
        "TP1": "#9467bd",  # purple
        "TP2": "#2ca02c",  # green
        "TP4": "#1f77b4",  # blue
        "TP8": "#ff7f0e",  # orange
    }

    # Determine TP order and relative x-axis offsets
    tp_list = sorted(df["tp"].unique())
    offsets = np.linspace(-bar_width/2, bar_width/2, len(tp_list))

    for offset, tp in zip(offsets, tp_list):
        subdf = df[df["tp"] == tp].sort_values("arrival_rate")
        if subdf.empty:
            continue

        base_color = mcolors.to_rgb(tp_colors.get(tp, "#333333"))
        # Derive lighter and darker shades for different latency stages
        prefill_color = base_color
        decode_color = tuple(min(1.0, c + 0.25) for c in base_color)  # lighter
        queue_color  = tuple(c * 0.6 for c in base_color)             # darker

        xpos = np.arange(len(subdf["arrival_rate"])) + offset

        # Prefill stage
        plt.bar(
            xpos,
            subdf["prefill"],
            width=bar_width/1.15,
            color=prefill_color,
            alpha=0.8,
            label=f"{tp} Prefill"
        )
        # Decode stage
        plt.bar(
            xpos,
            subdf["decode"],
            width=bar_width/1.15,
            bottom=subdf["prefill"],
            color=decode_color,
            alpha=0.8,
            label=f"{tp} Decode"
        )
        # Queue stage
        plt.bar(
            xpos,
            subdf["queue"],
            width=bar_width/1.15,
            bottom=subdf["prefill"] + subdf["decode"],
            color=queue_color,
            alpha=0.8,
            label=f"{tp} Queue"
        )

    # Format x-axis with real arrival rates
    plt.xticks(x, [str(ar) for ar in arrival_rates])
    plt.xlabel("Arrival Rate (req/s)", fontsize=11)
    plt.ylabel("Latency Breakdown (ms)", fontsize=11)
    plt.title(f"Queueing Delay Breakdown — {model_name}", fontsize=12, weight="bold")

    # Remove duplicate legend entries and display clean layout
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(
        list(by_label.values())[::-1],
        list(by_label.keys())[::-1],
        loc="upper left",
        fontsize=8,
        ncol=2,
        frameon=False
    )

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    out_path = os.path.join(PLOT_DIR, f"queue_breakdown_{model_name}.png")
    plt.savefig(out_path, dpi=250)
    plt.close()
    print(f"Saved: {out_path}")


# Generate throughput–latency tradeoff
plot_throughput_latency_subplots(df)

for model in ["1B", "8B"]:
    model_df = df[df["model"] == model]
    if model_df.empty:
        continue

    # Generate queueing delay breakdown
    plot_queueing_breakdown(model_df, model)

print("Finished: Throughput–Latency and Queueing Breakdown plots generated.")

