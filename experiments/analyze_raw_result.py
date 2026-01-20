import os
import json
import re
import pandas as pd
import matplotlib.pyplot as plt

# RESULT_DIRS = [
#     "mixtral-fp8-tp2-results",
#     "mixtral-laser-6-4-results",
#     "mixtral-laser-6-5-results",
#     "mixtral-laser-6-3-results"
# ]
# OUTPUT_DIRS = [
#     "mixtral-fp8-tp2-analysis",
#     "mixtral-laser-6-4-analysis",
#     "mixtral-laser-6-5-analysis",
#     "mixtral-laser-6-3-analysis"
# ]

# RESULT_DIRS = [
#     "deepseek-tp2-results",
#     "deepseek-laser-10-7-tp2-results",
#     "deepseek-laser-10-8-tp2-results",
#     "deepseek-laser-10-9-tp2-results"
# ]
# OUTPUT_DIRS = [
#     "deepseek-tp2-analysis",
#     "deepseek-laser-10-7-tp2-analysis",
#     "deepseek-laser-10-8-tp2-analysis",
#     "deepseek-laser-10-9-tp2-analysis"
# ]

RESULT_DIRS = [
    "qwen-results",
    "qwen-laser-topk-results",
    "qwen-laser-16-9-results",
    "qwen-laser-16-10-results",
    "qwen-laser-16-11-results",
    "qwen-laser-16-12-results",
    "qwen-laser-16-13-results",
    "qwen-laser-16-14-results",
]
OUTPUT_DIRS = [
    "qwen-analysis",
    "qwen-laser-topk-analysis",
    "qwen-laser-16-9-analysis",
    "qwen-laser-16-10-analysis",
    "qwen-laser-16-11-analysis",
    "qwen-laser-16-12-analysis",
    "qwen-laser-16-13-analysis",
    "qwen-laser-16-14-analysis",
]

for RESULT_DIR, OUTPUT_DIR in zip(RESULT_DIRS, OUTPUT_DIRS):
    if not os.path.exists(RESULT_DIR):
        print(f"Warning: Result directory {RESULT_DIR} not found, skipping.")
        continue
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = RESULT_DIR.rsplit("_", 1)[0]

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
    # Load all JSON files and extract ALL metrics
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
        
        # Start with the parsed filename info
        rec = {**info}
        
        # Dynamically extract and rename all fields in the JSON
        for k, v in data.items():
            new_key = k

            if new_key.startswith("mean_"):
                new_key = new_key[5:] # remove 'mean_'
            
            # Remove '_ms' suffix for cleaner column names
            if new_key.endswith("_ms"):
                new_key = new_key[:-3]

            rec[new_key] = v
            
        records.append(rec)

    if not records:
        print(f"No result JSON files found in {RESULT_DIR}")
        continue

    df = pd.DataFrame(records)

    # ----------------------------------------------------
    # Combined unified table
    # ----------------------------------------------------
    combined_csv = os.path.join(OUTPUT_DIR, "all_results_combined.csv")
    # Move key identifiers to the front
    cols = list(df.columns)
    first_cols = ["dataset", "input_len", "output_len", "arrival_rate"]
    for c in first_cols:
        if c in cols:
            cols.remove(c)
    df = df[first_cols + cols]
    
    df.to_csv(combined_csv, index=False)
    print(f"Combined table saved: {combined_csv}")

    # ----------------------------------------------------
    # Plot subgraphs 
    # ----------------------------------------------------
    
    metrics_to_plot = [
        "e2el", "ttft", "tpot", 
        "prefill_time", "decode_time", "infer_time", 
        "queue_time", "request_throughput"
    ]
    
    titles = {
        "e2el": "End-to-End Latency (Mean)",
        "ttft": "Time to First Token (Mean)",
        "tpot": "Time per Output Token (Mean)",
        "prefill_time": "Prefill Time (Mean)",
        "decode_time": "Decode Time (Mean)",
        "infer_time": "Inference Time (Mean)",
        "queue_time": "Queue Time (Mean)",
        "request_throughput": "Throughput (req/s)"
    }

    for (dataset, input_len, output_len), gdf in df.groupby(["dataset", "input_len", "output_len"]):
        gdf = gdf.sort_values("arrival_rate")

        fig = plt.figure(figsize=(14, 9))
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])

        axes = [
            fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]),
            fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1:3])
        ]

        for i, metric in enumerate(metrics_to_plot):
            if i >= len(axes): break
            ax = axes[i]
            
            if metric in gdf.columns:
                # Plot Mean
                ax.plot(gdf["arrival_rate"], gdf[metric], marker="o", color="tab:blue", label="Mean")
                
                # Optional: If you want to see P99 on the same plot for Latency metrics
                p99_metric = f"p99_{metric}"
                if p99_metric in gdf.columns:
                    ax.plot(gdf["arrival_rate"], gdf[p99_metric], marker="x", linestyle="--", color="tab:orange", alpha=0.7, label="P99")
                    ax.legend(fontsize=8)

                ax.set_title(titles.get(metric, metric), fontsize=10)
                ax.set_xlabel("Arrival Rate (req/s)")
                ax.set_ylabel("Value")
                ax.grid(True, linestyle="--", alpha=0.4)
            else:
                ax.text(0.5, 0.5, f"{metric} not found", ha='center', va='center')

        fig.suptitle(f"{model} | {dataset} | IO = {input_len}x{output_len}", fontsize=14, weight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        out_png = os.path.join(OUTPUT_DIR, f"{dataset}_io{input_len}x{output_len}_subplots.png")
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"Saved subplot figure: {out_png}")

    print(f"All dataset/io figures generated for {RESULT_DIR}.\n")