#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect the 5-task lm-eval headline metrics from result trees.

Each run writes results_all_tasks.json as {task: {"results": {...}}}, with a
different headline metric per task. Usage:

    .venv/bin/python lm-eval/summarize_5task.py RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Task -> (metric key, pretty name). gsm8k's strict-match filter expects the
# "#### <n>" training format, which an instruct model does not emit, so the
# flexible extractor is the meaningful one here.
# arc_* use acc_norm to match experiments/utils/laser_common.py::SCORE_METRIC_KEY,
# which is what every score figure plots. These two were out of sync until
# 2026-09-12 (this file said acc), so a verdict and a figure about the same arm
# could disagree -- mixtral comm arms flipped PASS/FAIL between them.
HEADLINE = {
    "gsm8k": ("exact_match,flexible-extract", "gsm8k"),
    "arc_easy": ("acc_norm,none", "arc_easy"),
    "arc_challenge": ("acc_norm,none", "arc_chal"),
    "mmlu": ("acc,none", "mmlu"),
    "humaneval_instruct": ("pass@1,create_test", "humaneval"),
}


def scores(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for task, (metric, label) in HEADLINE.items():
        block = payload.get(task)
        if not isinstance(block, dict):
            continue
        results = block.get("results", {}).get(task)
        if results is None:
            # mmlu reports under its aggregate group name.
            results = block.get("results", {}).get(f"{task}_group") or next(
                (v for k, v in block.get("results", {}).items() if k == task),
                None,
            )
        if isinstance(results, dict) and metric in results:
            out[label] = float(results[metric])
    return out


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    labels = [label for _, label in HEADLINE.values()]
    header = f"{'run':44}" + "".join(f"{lbl:>11}" for lbl in labels) + f"{'mean':>9}"
    print(header)
    print("-" * len(header))
    for run in runs:
        path = run / "results_all_tasks.json" if run.is_dir() else run
        if not path.exists():
            print(f"{run.name:44}{'(missing)':>11}")
            continue
        values = scores(path)
        cells = "".join(
            f"{values[lbl] * 100:>10.2f}%" if lbl in values else f"{'—':>11}"
            for lbl in labels
        )
        mean = (
            f"{sum(values.values()) / len(values) * 100:>8.2f}%" if values else f"{'—':>9}"
        )
        print(f"{run.name:44}{cells}{mean}")


if __name__ == "__main__":
    main()
