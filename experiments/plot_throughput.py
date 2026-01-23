import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import itertools


# ------------------------------------------------------------
# Fixed experiment layout (unchanged)
# ------------------------------------------------------------
MODEL_LASER_CM = {
    "mixtral": {"c": 6, "m_list": [3, 4, 5]},
    "deepseek": {"c": 10, "m_list": [7, 8, 9]},
    "qwen": {"c": 16, "m_list": [9, 10, 11, 12, 13, 14]},
}


# ------------------------------------------------------------
# Path construction
# ------------------------------------------------------------
def build_paths(model: str, p: str, results_root: str):
    """
    p is directly tp2 / ep2 / pp2
    """
    if model not in MODEL_LASER_CM:
        raise ValueError(f"Unknown model '{model}'")

    baseline_csv = os.path.join(
        results_root, f"{model}-{p}-analysis", "all_results_combined.csv"
    )

    c = MODEL_LASER_CM[model]["c"]
    m_list = MODEL_LASER_CM[model]["m_list"]

    laser_csvs = [
        os.path.join(
            results_root,
            f"{model}-laser-{c}-{m}-{p}-analysis",
            "all_results_combined.csv",
        )
        for m in m_list
    ]

    laser_legends = [f"LASER (c={c}, m={m})" for m in m_list]

    return baseline_csv, laser_csvs, laser_legends


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_LASER_CM.keys()))
    parser.add_argument(
        "--p",
        required=True,
        help="Parallelism suffix, e.g. tp2 / ep2 / pp2",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--outdir", default="plots")
    parser.add_argument("--outfile", default="")
    args = parser.parse_args()

    baseline_data, laser_files, laser_legends = build_paths(
        args.model, args.p, args.results_root
    )

    # ------------------------------------------------------------
    # Data loading + FILTER arrival_rate == 0
    # ------------------------------------------------------------
    if not os.path.exists(baseline_data):
        raise FileNotFoundError(f"Baseline CSV not found: {baseline_data}")

    df_baseline = (
        pd.read_csv(baseline_data)
        .query("arrival_rate > 0")
        .sort_values("arrival_rate")
    )

    dfs_laser = []
    for fpath in laser_files:
        if os.path.exists(fpath):
            df = (
                pd.read_csv(fpath)
                .query("arrival_rate > 0")
                .sort_values("arrival_rate")
            )
            dfs_laser.append(df)
        else:
            print(f"Warning: File not found {fpath}")
            dfs_laser.append(None)

    # Collect arrival rates
    all_rates = sorted(
        set(df_baseline["arrival_rate"]).union(
            *[set(df["arrival_rate"]) for df in dfs_laser if df is not None]
        )
    )

    # ------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
    linestyles = itertools.cycle(["--", "-.", ":"])

    # Throughput column resolution
    def get_throughput_key(df):
        if "total_token_throughput" in df.columns:
            return "total_token_throughput"
        if "output_throughput" in df.columns:
            return "output_throughput"
        return None

    tkey_base = get_throughput_key(df_baseline)
    if tkey_base is None:
        raise KeyError("No throughput column found in baseline CSV")

    # Baseline
    ax1.plot(
        df_baseline["arrival_rate"],
        df_baseline["e2el"],
        marker="o",
        linestyle="-",
        color="black",
        linewidth=2.5,
        label="Baseline",
        zorder=10,
    )
    ax2.plot(
        df_baseline["arrival_rate"],
        df_baseline[tkey_base],
        marker="o",
        linestyle="-",
        color="black",
        linewidth=2.5,
        label="Baseline",
        zorder=10,
    )

    # LASER variants
    for i, df in enumerate(dfs_laser):
        if df is None:
            continue

        color = colors[i % len(colors)]
        marker = next(markers)
        style = next(linestyles)
        label = laser_legends[i]

        ax1.plot(
            df["arrival_rate"],
            df["e2el"],
            marker=marker,
            linestyle=style,
            color=color,
            linewidth=2,
            alpha=0.8,
            label=label,
        )

        tkey = get_throughput_key(df)
        if tkey is not None:
            ax2.plot(
                df["arrival_rate"],
                df[tkey],
                marker=marker,
                linestyle=style,
                color=color,
                linewidth=2,
                alpha=0.8,
                label=label,
            )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------
    ax1.set_title("Mean End-to-End Latency (E2EL)", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Request Rate (req/s)")
    ax1.set_ylabel("ms")
    ax1.set_xticks(all_rates)
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax1.legend(fontsize=10, loc="best")

    ax2.set_title("Token Throughput", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Request Rate (req/s)")
    ax2.set_ylabel("tokens / second")
    ax2.set_xticks(all_rates)
    ax2.grid(True, linestyle="--", alpha=0.7)
    ax2.legend(fontsize=10, loc="best")

    fig.suptitle(f"{args.model} | {args.p[:3]}", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(args.outdir, exist_ok=True)
    outname = (
        args.outfile
        if args.outfile
        else f"{args.model}_{args.p}_laser_comparison.png"
    )
    output_path = os.path.join(args.outdir, outname)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
