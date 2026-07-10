import argparse
import os
import subprocess
import sys

import yaml

# Path to benchmark_serving.py
BENCHMARK_SCRIPT = "utils/benchmark_serving.py"
CONFIG_FILE = "combos.yaml"


def run_benchmark(common_args, result_dir, dataset, dataset_path,
                  input_len, output_len, concurrency, num_prompts, arrival_rate=0,
                  warmup_prompts=0, request_duration=None, imbalance=None):
    """Run benchmark for a single combination of parameters."""
    args = common_args.copy()
    args += ["--dataset-name", dataset]

    if dataset_path:
        args += ["--dataset-path", dataset_path]

    if dataset in ("random", "imbalanced-random"):
        args += ["--random-input-len", str(input_len), "--random-output-len", str(output_len)]
        if dataset == "imbalanced-random":
            # Token-distribution skew; calibrated hot ids can make the
            # resulting MoE rank-load skew reproducible.
            args += ["--imbalance", str(imbalance)]
    elif dataset == "sharegpt":
        input_len, output_len = 0, 0  # ShareGPT dataset defines its own lengths
    elif dataset == "hf":
        args += ["--hf-output-len", str(output_len)]
        input_len = 0  # HF dataset defines its own input lengths

    args += ["--num-prompts", str(num_prompts)]
    if arrival_rate > 0:
        args += ["--request-rate", str(arrival_rate)]
        if request_duration is not None:
            args += ["--request-duration", str(request_duration)]
    elif request_duration is not None:
        print(
            "Ignoring request_duration for arrival_rate=0; "
            "using --num-prompts as the stop condition."
        )
    if warmup_prompts > 0:
        args += ["--warmup-prompts", str(warmup_prompts)]

    os.makedirs(result_dir, exist_ok=True)

    dataset_tag = dataset_path if dataset == "hf" else dataset
    dataset_tag = dataset_tag.replace("/", "_").replace("\\", "_").replace(" ", "_")
    if dataset == "imbalanced-random":
        # Keep runs at different imbalance levels in separate files.
        dataset_tag = f"{dataset_tag}_imb{imbalance}"
        if "--imbalance-skew-phase" in args:
            phase_idx = args.index("--imbalance-skew-phase") + 1
            dataset_tag += f"_{args[phase_idx]}"
        if "--imbalance-hot-token-id" in args:
            hot_idx = args.index("--imbalance-hot-token-id") + 1
            dataset_tag += f"_hot{args[hot_idx]}"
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
    parser.add_argument(
        "--warmup-prompts",
        type=int,
        default=None,
        help=(
            "Override warmup requests sent before each benchmark. "
            f"Default: config warmup_prompts or 0."
        ),
    )
    parser.add_argument(
        "--request-duration",
        type=float,
        default=None,
        help=(
            "Override measured request duration in seconds for finite-QPS runs. "
            f"Default: config request_duration or None."
        ),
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
    warmup_prompts = cfg.get("warmup_prompts", 0)
    request_duration = cfg.get("request_duration", None)
    slo = cfg.get("slo") or {}
    save_detailed = bool(cfg.get("save_detailed", False))
    benchmark_extra_args = cfg.get("benchmark_extra_args", [])
    if not isinstance(benchmark_extra_args, list) or not all(
        isinstance(value, str) for value in benchmark_extra_args
    ):
        raise ValueError("benchmark_extra_args must be a list of strings")

    valid_slo_keys = {"ttft_ms", "tpot_ms", "e2el_ms"}
    unknown_slo_keys = set(slo) - valid_slo_keys
    if unknown_slo_keys:
        raise ValueError(
            f"Unknown slo keys {sorted(unknown_slo_keys)}; "
            f"expected a subset of {sorted(valid_slo_keys)}"
        )
    for key, value in slo.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"slo.{key} must be a number, got {value!r}")
        if value <= 0:
            raise ValueError(f"slo.{key} must be positive, got {value}")
        slo[key] = value

    if args.warmup_prompts is not None:
        warmup_prompts = args.warmup_prompts
    if args.request_duration is not None:
        request_duration = args.request_duration

    warmup_prompts = int(warmup_prompts or 0)
    if warmup_prompts < 0:
        raise ValueError("warmup_prompts must be non-negative")
    if request_duration is not None:
        request_duration = float(request_duration)
        if request_duration <= 0:
            request_duration = None

    common_args = [
        sys.executable, BENCHMARK_SCRIPT,
        "--backend", "vllm",
        "--model", model,
        "--base-url", base_url,
        "--tokenizer", tokenizer,
        "--percentile-metrics", "ttft,tpot,itl,e2el"
    ]
    common_args += benchmark_extra_args

    if slo:
        # benchmark_serving.py expects "KEY:VALUE" pairs in milliseconds,
        # e.g. --goodput ttft:200 tpot:100 e2el:30000.
        common_args += ["--goodput"] + [
            f"{key[:-3]}:{value}" for key, value in sorted(slo.items())
        ]
    if save_detailed:
        common_args += ["--save-detailed"]

    for entry in datasets:
        # Dataset entries are [name, path] or, for imbalanced-random, an
        # optional 3rd field [name, path, imbalance] where imbalance is a
        # float in [0, 1] or a list of floats to sweep.
        dataset, dataset_path = entry[0], entry[1]
        imbalance_values = entry[2] if len(entry) > 2 else 1.0
        if not isinstance(imbalance_values, (list, tuple)):
            imbalance_values = [imbalance_values]
        # Non-imbalanced datasets ignore imbalance; run them exactly once.
        if dataset != "imbalanced-random":
            imbalance_values = [None]

        for imbalance in imbalance_values:
            for input_len, output_len in io_pairs:
                for concurrency, num_prompts in cp_pairs:
                    for arrival_rate in arrival_rates:
                        run_benchmark(
                            common_args, result_dir,
                            dataset, dataset_path,
                            input_len, output_len,
                            concurrency, num_prompts,
                            arrival_rate,
                            warmup_prompts,
                            request_duration,
                            imbalance,
                        )


if __name__ == "__main__":
    main()
