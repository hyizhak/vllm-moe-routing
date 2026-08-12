from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from plot_balance_score import _collect_stats_for_dataset
from plot_comm_score import (
    _discover_log_specs,
    _process_log_spec,
    _summary_p50_remote_fraction,
    _summary_p95_remote_fraction,
)
from utils.laser_common import DATASET_CHOICES, PLOT_MODEL_CONFIGS

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = (
    EXPERIMENTS_DIR / "plots" / "all_models_load_iagg_comm_rf_reductions.csv"
)
MODEL_CONFIGS = {
    "mixtral": {"c": 6, "d_values": [3, 4, 5]},
    "deepseek": {"c": 32, "d_values": [22, 26, 30]},
    "qwen": {"c": 32, "d_values": [22, 26, 30]},
}


def _reduction_pct(
    baseline: float | None,
    value: float | None,
) -> float | None:
    if baseline is None or value is None or pd.isna(value) or baseline == 0:
        return None
    return (baseline - value) / baseline * 100.0


def _comm_summaries(model: str, dataset: str) -> list[dict]:
    args = argparse.Namespace(
        log_file=None,
        model=model,
        dataset=dataset,
        mode="comm-only",
        layer=None,
        warmup_steps=PLOT_MODEL_CONFIGS[model]["warmup_steps"],
        max_step_frac=0.6,
        output_prefix=None,
        include_local_rank_traffic=False,
    )
    return [
        summary
        for spec in _discover_log_specs(args)
        if (summary := _process_log_spec(spec, args)) is not None
    ]


def calculate_reductions() -> pd.DataFrame:
    rows = []
    for model, config in MODEL_CONFIGS.items():
        c_value = config["c"]
        d_values = config["d_values"]
        for dataset in DATASET_CHOICES:
            _, iagg_df, iagg_topk = _collect_stats_for_dataset(
                model,
                dataset,
                c_value,
                "laser",
                0.4,
            )
            iagg_by_d = {
                int(record["m"]): record for record in iagg_df.to_dict("records")
            }

            summaries = _comm_summaries(model, dataset)
            topk_rf = next(
                summary for summary in summaries if summary["spec"]["mode"] == "topk"
            )
            rf_by_d = {
                int(summary["spec"]["m"]): summary
                for summary in summaries
                if summary["spec"]["mode"] == "comm-only"
                and summary["spec"]["c"] == c_value
                and summary["spec"]["m"] in d_values
            }
            rf_topk_p50 = _summary_p50_remote_fraction(topk_rf)
            rf_topk_p95 = _summary_p95_remote_fraction(topk_rf)

            for d_value in d_values:
                iagg = iagg_by_d[d_value]
                rf = rf_by_d.get(d_value)
                rf_p50 = _summary_p50_remote_fraction(rf)
                rf_p95 = _summary_p95_remote_fraction(rf)
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "c": c_value,
                        "d": d_value,
                        "iagg_variant": "LASER-Load",
                        "iagg_topk_p50": iagg_topk["p50"],
                        "iagg_laser_p50": iagg["p50"],
                        "iagg_p50_reduction_pct": _reduction_pct(
                            iagg_topk["p50"],
                            iagg["p50"],
                        ),
                        "iagg_topk_p95": iagg_topk["p95"],
                        "iagg_laser_p95": iagg["p95"],
                        "iagg_p95_reduction_pct": _reduction_pct(
                            iagg_topk["p95"],
                            iagg["p95"],
                        ),
                        "rf_variant": "LASER-Comm",
                        "rf_topk_p50": rf_topk_p50,
                        "rf_laser_p50": rf_p50,
                        "rf_p50_reduction_pct": _reduction_pct(
                            rf_topk_p50,
                            rf_p50,
                        ),
                        "rf_topk_p95": rf_topk_p95,
                        "rf_laser_p95": rf_p95,
                        "rf_p95_reduction_pct": _reduction_pct(
                            rf_topk_p95,
                            rf_p95,
                        ),
                        "rf_available": rf is not None,
                    }
                )

    return pd.DataFrame(rows).sort_values(["model", "dataset", "d"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate Top-k reductions for LASER-Load Iagg and "
            "LASER-Comm remote fraction."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(EXPERIMENTS_DIR)
    reductions = calculate_reductions()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reductions.to_csv(args.output, index=False, float_format="%.8f")

    missing = reductions.loc[
        ~reductions["rf_available"],
        ["model", "dataset", "d"],
    ]
    print(f"Saved {len(reductions)} rows: {args.output}")
    if not missing.empty:
        print("Missing LASER-Comm RF runs:")
        print(missing.to_string(index=False))


if __name__ == "__main__":
    main()
