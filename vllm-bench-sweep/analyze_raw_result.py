import os
import json
import re
import pandas as pd
import matplotlib.pyplot as plt

RESULT_DIRS = ["mixtral-laser-results", "mixtral-fp8-results"]
OUTPUT_DIRS = ["mixtral-laser-analysis", "mixtral-fp8-analysis"]

for RESULT_DIR, OUTPUT_DIR in zip(RESULT_DIRS, OUTPUT_DIRS):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = RESULT_DIR.rsplit("_", 1)[0]  # e.g., "llama-1b_tp1"

    # ----------------------------------------------------
    # Helper: parse filename
    # ----------------------------------------------------
    def parse_filename(fname):
        pattern = r"bench_io(\d+)x(\d+)_mc(\d+)_np(\d+)_ar(\d+)_([^.]+)\.json"
        m = re.match(pattern, fname)
        if not m:
            return None
        input_len, output_len, conc, nprompts, ar, dataset = m.groups()
        return {
            "input_len": int(input_len) if input_len != "0" else "_dataset_defined",
            "output_len": int(output_len) if output_len != "0" else "dataset_defined",
            "concurrency": int(conc),
            "num_prompts": int(nprompts),
            "arrival_rate": int(ar),
            "dataset": dataset
        }

    # ----------------------------------------------------
    # Load all JSON files
    # ----------------------------------------------------
    records = []
    for fname in os.listdir(RESULT_DIR):
        if not fname.endswith(".json"):
            continue
        info = parse_filename(fname)
        if not info:
            continue
        path = os.path.join(RESULT_DIR, fname)
        with open(path, "r") as f:
            data = json.load(f)
        rec = {
            **info,
            "e2el": data.get("mean_e2el_ms"),
            "ttft": data.get("mean_ttft_ms"),
            "tpot": data.get("mean_tpot_ms"),
            "prefill": data.get("mean_prefill_time_ms"),
            "decode": data.get("mean_decode_time_ms"),
            "infer": data.get("mean_infer_time_ms"),
            "queue": data.get("mean_queue_time_ms"),
            "request_throughput": data.get("request_throughput"),
        }
        records.append(rec)

    if not records:
        raise RuntimeError("No result JSON files found in results/")

    df = pd.DataFrame(records)
    metrics = [
        "e2el", "ttft", "tpot", "prefill",
        "decode", "infer", "queue", "request_throughput"
    ]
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
    # Combined unified table
    # ----------------------------------------------------
    combined_csv = os.path.join(OUTPUT_DIR, "all_results_combined.csv")
    df.to_csv(combined_csv, index=False)
    print(f"Combined table saved: {combined_csv}")

    # ----------------------------------------------------
    # Plot subgraphs for each dataset/io pair
    # ----------------------------------------------------
    for (dataset, input_len, output_len), gdf in df.groupby(["dataset", "input_len", "output_len"]):
        gdf = gdf.sort_values("arrival_rate")

        fig = plt.figure(figsize=(14, 9))
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])

        axes = [
            fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]),
            fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1:3])  # queue + throughput wide
        ]

        for i, metric in enumerate(metrics):
            ax = axes[i]
            ax.plot(gdf["arrival_rate"], gdf[metric], marker="o", color="tab:blue")
            ax.set_title(titles[metric], fontsize=10)
            ax.set_xlabel("Arrival Rate (req/s)")
            ax.set_ylabel("Value")
            ax.grid(True, linestyle="--", alpha=0.4)

        fig.suptitle(f"{model} | {dataset} | IO = {input_len}x{output_len}", fontsize=14, weight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        out_png = os.path.join(OUTPUT_DIR, f"{dataset}_io{input_len}x{output_len}_subplots.png")
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"Saved subplot figure: {out_png}")

    print("All dataset/io figures generated successfully.")
