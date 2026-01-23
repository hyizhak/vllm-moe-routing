# File: experiments/run_sweep.py
# Requires: pip install pyyaml

import yaml
import subprocess
import os
import argparse

# Path to benchmark_serving.py
BENCHMARK_SCRIPT = "utils/benchmark_serving.py"
CONFIG_FILE = "combos.yaml"


def run_benchmark(common_args, result_dir, dataset, dataset_path,
                  input_len, output_len, concurrency, num_prompts, arrival_rate=0):
    """Run benchmark for a single combination of parameters."""
    args = common_args.copy()
    args += ["--dataset-name", dataset]

    if dataset_path:
        args += ["--dataset-path", dataset_path]

    if dataset == "random":
        args += ["--random-input-len", str(input_len), "--random-output-len", str(output_len)]
    elif dataset == "sharegpt":
        input_len, output_len = 0, 0  # ShareGPT dataset defines its own lengths
    elif dataset == "hf":
        args += ["--hf-output-len", str(output_len)]
        input_len = 0  # HF dataset defines its own input lengths

    args += ["--num-prompts", str(num_prompts)]
    if arrival_rate > 0:
        args += ["--request-rate", str(arrival_rate)]

    os.makedirs(result_dir, exist_ok=True)

    dataset_tag = dataset_path if dataset == "hf" else dataset
    dataset_tag = dataset_tag.replace("/", "_").replace("\\", "_").replace(" ", "_")
    args += ["--metadata", f"dataset={dataset_tag}"]

    outfile = os.path.join(
        result_dir,
        f"bench_io{input_len}x{output_len}_mc{concurrency}_np{num_prompts}_ar{arrival_rate}_{dataset_tag}.json"
    )
    args += ["--save-result", "--result-filename", outfile]

    if outfile and os.path.exists(outfile):
        print(f"Skipping existing result: {outfile}")
        return

    print(f"Running: {' '.join(args)}")
    ret = subprocess.run(args, capture_output=True, text=True)

    if ret.returncode != 0:
        print(
            f"Error for io=({input_len},{output_len}), mc={concurrency}, np={num_prompts}, "
            f"ar={arrival_rate}, {dataset_tag}: {ret.stderr}"
        )
    else:
        print(
            f"Finished io=({input_len},{output_len}), mc={concurrency}, np={num_prompts}, "
            f"ar={arrival_rate}, {dataset_tag}, saved: {outfile}"
        )

    subprocess.run(["sleep", "5"])


def main():
    # -----------------------------
    # CLI: force result_dir
    # -----------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=str,
        required=True,
        help="Result directory to write JSON outputs (required).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_FILE,
        help="Path to YAML config (default: combos.yaml)",
    )
    args = parser.parse_args()

    # -----------------------------
    # Load YAML (no result_dir here)
    # -----------------------------
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    result_dir = args.result_dir
    model = cfg["model"]
    base_url = cfg["base_url"]
    tokenizer = cfg["tokenizer"]
    datasets = cfg.get("datasets", ["random", ""])
    io_pairs = cfg.get("input_output", [])
    cp_pairs = cfg.get("concurrency_prompts", [])
    arrival_rates = cfg.get("arrival_rate", [0])

    common_args = [
        "python", BENCHMARK_SCRIPT,
        "--backend", "vllm",
        "--model", model,
        "--base-url", base_url,
        "--tokenizer", tokenizer,
        "--percentile-metrics", "ttft,tpot,itl,e2el"
    ]

    for dataset, dataset_path in datasets:
        for input_len, output_len in io_pairs:
            for concurrency, num_prompts in cp_pairs:
                for arrival_rate in arrival_rates:
                    run_benchmark(
                        common_args, result_dir,
                        dataset, dataset_path,
                        input_len, output_len,
                        concurrency, num_prompts,
                        arrival_rate
                    )


if __name__ == "__main__":
    main()
