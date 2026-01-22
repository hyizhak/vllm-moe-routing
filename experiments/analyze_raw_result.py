import os
import json
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Fixed experiment layout 
# -----------------------------
MODEL_VARIANTS = {
    # baseline + laser-6-{3,4,5}
    "mixtral": [
        "",  # baseline
        "laser-6-3",
        "laser-6-4",
        "laser-6-5",
    ],
    # baseline + laser-10-{7,8,9}
    "deepseek": [
        "",
        "laser-10-7",
        "laser-10-8",
        "laser-10-9",
    ],
    # baseline + laser-16-{9..14}
    "qwen": [
        "",
        "laser-16-9",
        "laser-16-10",
        "laser-16-11",
        "laser-16-12",
        "laser-16-13",
        "laser-16-14",
    ],
}


# -----------------------------
# Helpers
# -----------------------------
def parse_filename(fname: str):
    pattern = r"bench_io(\d+)x(\d+)_mc(\d+)_np(\d+)_ar(\d+)_([^.]+)\.json"
    m = re.match(pattern, fname)
    if not m:
        return None
    input_len, output_len, conc, nprompts, ar, dataset = m.groups()
    return {
        "input_len": int(input_len) if input_len != "0" else "dataset_defined",
        "output_len": int(output_len) if output_len != "0" else "dataset_defined",
        "concurrency": int(conc),
        "num_prompts": int(nprompts),
        "arrival_rate": int(ar),
        "dataset": dataset,
    }


def build_dirs(model: str, p: str, results_root: str):
    """
    Degree is fixed to 2:
      baseline: results/{model}-{p}2-results
      variant:  results/{model}-{variant}-{p}2-results
    """
    if model not in MODEL_VARIANTS:
        raise ValueError(f"Unknown model '{model}'. Expected one of: {list(MODEL_VARIANTS.keys())}")

    suffix = f"{p}2"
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

        rec = {**info}

        # Dynamically extract all fields in the JSON
        for k, v in data.items():
            new_key = k
            if new_key.startswith("mean_"):
                new_key = new_key[5:]  # remove 'mean_'
            if new_key.endswith("_ms"):
                new_key = new_key[:-3]  # remove '_ms'
            rec[new_key] = v

        records.append(rec)

    return records


def plot_grouped_subplots(df: pd.DataFrame, output_dir: str, label: str):
    metrics_to_plot = [
        "e2el",
        "ttft",
        "tpot",
        "prefill_time",
        "decode_time",
        "infer_time",
        "queue_time",
        "request_throughput",
    ]

    titles = {
        "e2el": "End-to-End Latency (Mean)",
        "ttft": "Time to First Token (Mean)",
        "tpot": "Time per Output Token (Mean)",
        "prefill_time": "Prefill Time (Mean)",
        "decode_time": "Decode Time (Mean)",
        "infer_time": "Inference Time (Mean)",
        "queue_time": "Queue Time (Mean)",
        "request_throughput": "Throughput (req/s)",
    }

    for (dataset, input_len, output_len), gdf in df.groupby(["dataset", "input_len", "output_len"]):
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
                ax.plot(gdf["arrival_rate"], gdf[metric], marker="o", label="Mean")

                p99_metric = f"p99_{metric}"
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

        fig.suptitle(f"{label} | {dataset} | IO = {input_len}x{output_len}", fontsize=14, weight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        out_png = os.path.join(output_dir, f"{dataset}_io{input_len}x{output_len}_subplots.png")
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"Saved subplot figure: {out_png}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--p", required=True, choices=["tp", "pp", "ep"], help="Folder suffix will be {p}2")
    parser.add_argument("--results-root", default="results", help="Root dir containing result folders")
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
