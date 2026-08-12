import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
from utils.laser_common import (
    ANALYZE_MODEL_VARIANTS as MODEL_VARIANTS,
)
from utils.laser_common import (
    load_benchmark_records_from_dir as load_records_from_dir,
)

# -----------------------------
# Fixed experiment layout 
# -----------------------------


# -----------------------------
# Helpers
# -----------------------------
def build_dirs(model: str, p: str, results_root: str):
    """
    baseline: results/{model}-{p}-results
    variant:  results/{model}-{variant}-{p}-results
    """
    if model not in MODEL_VARIANTS:
        expected = list(MODEL_VARIANTS)
        raise ValueError(f"Unknown model '{model}'. Expected one of: {expected}")

    suffix = p
    result_dirs = []
    output_dirs = []

    for variant in MODEL_VARIANTS[model]:
        if variant == "":
            r = os.path.join(results_root, f"{model}-{suffix}-results")
            o = os.path.join(results_root, f"{model}-{suffix}-analysis")
        else:
            r = os.path.join(results_root, f"{model}-{variant}-{suffix}-results")
            o = os.path.join(results_root, f"{model}-{variant}-{suffix}-analysis")
        result_dirs.append(r)
        output_dirs.append(o)

    return result_dirs, output_dirs


def plot_grouped_subplots(df: pd.DataFrame, output_dir: str, label: str):
    metrics_to_plot = [
        "median_e2el",
        "median_ttft",
        "median_tpot",
        "prefill_time",
        "decode_time",
        "infer_time",
        "queue_time",
        "request_throughput",
    ]

    titles = {
        "median_e2el": "End-to-End Latency (Median)",
        "median_ttft": "Time to First Token (Median)",
        "median_tpot": "Time per Output Token (Median)",
        "prefill_time": "Prefill Time (Mean)",
        "decode_time": "Decode Time (Mean)",
        "infer_time": "Inference Time (Mean)",
        "queue_time": "Queue Time (Mean)",
        "request_throughput": "Throughput (req/s)",
    }
    p99_metrics = {
        "median_e2el": "p99_e2el",
        "median_ttft": "p99_ttft",
        "median_tpot": "p99_tpot",
    }

    groups = df.groupby(["dataset", "input_len", "output_len"])
    for (dataset, input_len, output_len), gdf in groups:
        gdf = gdf.sort_values("arrival_rate")

        fig = plt.figure(figsize=(14, 9))
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])

        axes = [
            fig.add_subplot(gs[0, 0]),
            fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1]),
            fig.add_subplot(gs[1, 2]),
            fig.add_subplot(gs[2, 0]),
            fig.add_subplot(gs[2, 1:3]),
        ]

        for i, metric in enumerate(metrics_to_plot):
            if i >= len(axes):
                break
            ax = axes[i]

            if metric in gdf.columns:
                central_label = (
                    "Median" if metric.startswith("median_") else "Mean"
                )
                ax.plot(
                    gdf["arrival_rate"],
                    gdf[metric],
                    marker="o",
                    label=central_label,
                )

                p99_metric = p99_metrics.get(metric, f"p99_{metric}")
                if p99_metric in gdf.columns:
                    ax.plot(
                        gdf["arrival_rate"],
                        gdf[p99_metric],
                        marker="x",
                        linestyle="--",
                        alpha=0.7,
                        label="P99",
                    )
                    ax.legend(fontsize=8)

                ax.set_title(titles.get(metric, metric), fontsize=10)
                ax.set_xlabel("Arrival Rate (req/s)")
                ax.set_ylabel("Value")
                ax.grid(True, linestyle="--", alpha=0.4)
            else:
                ax.text(0.5, 0.5, f"{metric} not found", ha="center", va="center")

        fig.suptitle(
            f"{label} | {dataset} | IO = {input_len}x{output_len}",
            fontsize=14,
            weight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        filename = f"{dataset}_io{input_len}x{output_len}_subplots.png"
        out_png = os.path.join(output_dir, filename)
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"Saved subplot figure: {out_png}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--p", required=True, help="Folder suffix will be {p}")
    parser.add_argument(
        "--results-root",
        default="results",
        help="Root dir containing result folders",
    )
    args = parser.parse_args()

    result_dirs, output_dirs = build_dirs(args.model, args.p, args.results_root)

    for result_dir, output_dir in zip(result_dirs, output_dirs):
        if not os.path.exists(result_dir):
            print(f"Warning: Result directory {result_dir} not found, skipping.")
            continue

        os.makedirs(output_dir, exist_ok=True)

        # Label for plots: derive from folder name
        label = os.path.basename(result_dir).replace("-results", "")

        records = load_records_from_dir(result_dir)
        if not records:
            print(f"No result JSON files found in {result_dir}")
            continue

        df = pd.DataFrame(records)

        # Per-request lists would be stringified into huge CSV cells;
        # goodput analysis reads them from the raw jsons instead.
        per_request_columns = [
            "ttfts", "tpots", "e2els", "itls", "successes",
            "input_lens", "output_lens", "generated_texts", "errors",
        ]
        df = df.drop(
            columns=[c for c in per_request_columns if c in df.columns]
        )

        # Combined unified table
        combined_csv = os.path.join(output_dir, "all_results_combined.csv")
        cols = list(df.columns)
        first_cols = ["dataset", "input_len", "output_len", "arrival_rate"]
        for c in first_cols:
            if c in cols:
                cols.remove(c)
        df = df[first_cols + cols]
        df.to_csv(combined_csv, index=False)
        print(f"Combined table saved: {combined_csv}")

        # Plot subgraphs
        plot_grouped_subplots(df, output_dir, label)

        print(f"All dataset/io figures generated for {result_dir}.\n")


if __name__ == "__main__":
    main()
