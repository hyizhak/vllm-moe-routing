import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_ROOT = (
    REPO_ROOT
    / "experiments/new-results/ht-paper-rerun-20260623-dpep2-deepep-ht-r3"
)
PARALLELISM_LABEL = "dpep2-deepep-ht-paper"

MODEL_JOBS = [
    ("mixtral", "gsm8k", [2, 4, 6, 8, 10]),
    ("mixtral", "humaneval", [2, 4, 6, 8, 10]),
    ("qwen", "gsm8k", [2, 4, 6, 8, 10]),
    ("qwen", "humaneval", [2, 4, 6, 8, 10]),
    ("deepseek", "gsm8k", [2, 4, 8, 12, 16, 20]),
    ("deepseek", "humaneval", [2, 4, 8, 12, 16, 20]),
]

MODEL_VARIANTS = {
    "mixtral": [
        "mixtral-dpep2-deepep-ht-paper-results",
        "mixtral-laser-comm-only-6-3-dpep2-deepep-ht-paper-results",
        "mixtral-laser-comm-only-6-4-dpep2-deepep-ht-paper-results",
        "mixtral-laser-comm-only-6-5-dpep2-deepep-ht-paper-results",
    ],
    "qwen": [
        "qwen-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-9-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-10-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-11-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-12-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-13-dpep2-deepep-ht-paper-results",
        "qwen-laser-comm-only-16-14-dpep2-deepep-ht-paper-results",
    ],
    "deepseek": [
        "deepseek-dpep2-deepep-ht-paper-results",
        "deepseek-laser-comm-only-12-7-dpep2-deepep-ht-paper-results",
        "deepseek-laser-comm-only-12-8-dpep2-deepep-ht-paper-results",
        "deepseek-laser-comm-only-12-9-dpep2-deepep-ht-paper-results",
    ],
}

DATASET_TAG = {
    "gsm8k": "openai_gsm8k",
    "humaneval": "openai_openai_humaneval",
}


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def run(cmd: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def write_manifest(result_root: Path, repeats: int) -> None:
    manifest = {
        "result_root": str(result_root),
        "parallelism_label": PARALLELISM_LABEL,
        "data_parallel_size": 2,
        "enable_expert_parallel": True,
        "all2all_backend": "deepep_high_throughput",
        "datasets": ["gsm8k", "humaneval"],
        "models": ["mixtral", "qwen", "deepseek"],
        "repeats": repeats,
        "request_duration": 120,
        "warmup_prompts": 256,
        "input_output": [256, 256],
        "concurrency_prompts": [512, 512],
        "jobs": [
            {
                "model": model,
                "dataset": dataset,
                "arrival_rates": arrival_rates,
            }
            for model, dataset, arrival_rates in MODEL_JOBS
        ],
    }
    result_root.mkdir(parents=True, exist_ok=True)
    (result_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def run_sweeps(result_root: Path, repeats: int, port: int) -> None:
    for index, (model, dataset, arrival_rates) in enumerate(MODEL_JOBS, start=1):
        if port_open("127.0.0.1", port):
            raise RuntimeError(f"port {port} is already open before {model}/{dataset}")
        print(
            f"\n=== job {index}/{len(MODEL_JOBS)}: "
            f"{model} {dataset} ar={arrival_rates} ===",
            flush=True,
        )
        run(
            [
                sys.executable,
                str(REPO_ROOT / "experiments/run_m_sweep.py"),
                "--model",
                model,
                "--dataset",
                dataset,
                "--mode",
                "comm-only",
                "--data-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--all2all-backend",
                "deepep_high_throughput",
                "--parallelism-label",
                PARALLELISM_LABEL,
                "--arrival-rates",
                *[str(value) for value in arrival_rates],
                "--input-output",
                "256,256",
                "--concurrency-prompts",
                "512,512",
                "--warmup-prompts",
                "256",
                "--request-duration",
                "120",
                "--repeats",
                str(repeats),
                "--include-vanilla",
                "--result-root",
                str(result_root),
                "--sleep-after-stop",
                "20",
            ]
        )
        print(f"=== completed job {index}/{len(MODEL_JOBS)} ===", flush=True)


def draw_figures(result_root: Path) -> None:
    for model, dataset, _arrival_rates in MODEL_JOBS:
        outdir = result_root / "figures" / model
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== plotting {model} {dataset} ===", flush=True)
        run(
            [
                sys.executable,
                str(REPO_ROOT / "experiments/plot_throughput.py"),
                "--model",
                model,
                "--p",
                PARALLELISM_LABEL,
                "--dataset",
                dataset,
                "--mode",
                "comm-only",
                "--results-root",
                str(result_root),
                "--outdir",
                str(outdir),
                "--metrics",
                "all",
                "--error-stat",
                "ci95",
            ]
        )


def expected_file(
    result_root: Path,
    variant: str,
    repeat: int,
    arrival_rate: int,
    dataset: str,
) -> Path:
    return (
        result_root
        / variant
        / f"repeat-{repeat}"
        / (
            "bench_io0x256_mc512_np512_"
            f"ar{float(arrival_rate):.1f}_{DATASET_TAG[dataset]}.json"
        )
    )


def write_coverage_report(result_root: Path, repeats: int) -> None:
    missing = []
    present = 0
    expected = 0
    for model, dataset, arrival_rates in MODEL_JOBS:
        for variant in MODEL_VARIANTS[model]:
            for repeat in range(1, repeats + 1):
                for arrival_rate in arrival_rates:
                    expected += 1
                    path = expected_file(
                        result_root,
                        variant,
                        repeat,
                        arrival_rate,
                        dataset,
                    )
                    if path.exists():
                        present += 1
                    else:
                        missing.append(str(path))

    figures = sorted(str(path) for path in (result_root / "figures").rglob("*.pdf"))
    report = {
        "expected_json": expected,
        "present_json": present,
        "missing_json": missing,
        "figure_count": len(figures),
        "figures": figures,
    }
    (result_root / "coverage_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"coverage: {present}/{expected} JSONs, "
        f"{len(figures)} PDF figures",
        flush=True,
    )
    if missing:
        raise RuntimeError(f"missing {len(missing)} expected JSON files")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_root = args.result_root.resolve()
    write_manifest(result_root, args.repeats)
    if not args.skip_sweeps:
        run_sweeps(result_root, args.repeats, args.port)
    if not args.skip_plots:
        draw_figures(result_root)
    write_coverage_report(result_root, args.repeats)


if __name__ == "__main__":
    main()
