"""Compare an Ada-K lm-eval run against the vanilla Top-K repeats.

    python -m baselines.ada_k.compare_lm_eval \
        lm-eval/full-results/ada-k/mixtral-ada-k-ppo-seed1 --model mixtral

Prints, per headline task, the vanilla mean and run-to-run sd over the seeded
repeats, the Ada-K score, and the gap in percentage points and in units of
that sd (the parity noise floor the repo uses for LASER claims).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.utils.laser_common import SCORE_METRIC_KEY  # noqa: E402

# Headline metric per task, following the LASER comm reports: normalised
# accuracy for the ARC multiple-choice tasks, plain accuracy for MMLU,
# flexible-extract exact match for gsm8k, pass@1 for HumanEval.
HEADLINE = {
    "gsm8k": (SCORE_METRIC_KEY["gsm8k"], "gsm8k"),
    "arc_easy": (SCORE_METRIC_KEY["arc_easy"], "arc_easy"),
    "arc_challenge": (SCORE_METRIC_KEY["arc_challenge"], "arc_chal"),
    "mmlu": (SCORE_METRIC_KEY["mmlu"], "mmlu"),
    "humaneval_instruct": (SCORE_METRIC_KEY["humaneval_instruct"], "humaneval"),
}


def scores(path: Path) -> dict[str, float]:
    """Headline metric per task from a ``results_all_tasks.json``."""
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for task, (metric, label) in HEADLINE.items():
        block = payload.get(task)
        if not isinstance(block, dict):
            continue
        results = block.get("results", {})
        entry = results.get(task) or results.get(f"{task}_group")
        if isinstance(entry, dict) and metric in entry:
            out[label] = float(entry[metric])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model", default="mixtral")
    parser.add_argument(
        "--vanilla-root",
        type=Path,
        default=REPO / "lm-eval/full-results/vanilla-repeats",
    )
    parser.add_argument("--label", default="ada_k")
    args = parser.parse_args()

    run = args.run_dir / "results_all_tasks.json"
    if not run.exists():
        raise SystemExit(f"no results yet at {run}")
    ada = scores(run)
    vanilla: dict[str, list[float]] = {}
    for path in sorted(
        args.vanilla_root.glob(f"{args.model}-vanilla-seed*/results_all_tasks.json")
    ):
        for label, value in scores(path).items():
            vanilla.setdefault(label, []).append(value)

    labels = [label for _, label in HEADLINE.values()]
    print(
        f"{'task':10} {'vanilla mean':>13} {'sd':>7} {'n':>2} {args.label:>9} "
        f"{'delta pp':>9} {'delta/sd':>9}"
    )
    means, adas = [], []
    for label in labels:
        vals = vanilla.get(label, [])
        if label not in ada or not vals:
            print(f"{label:10} {'(missing)':>13}")
            continue
        mean = statistics.mean(vals)
        sd = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
        delta = ada[label] - mean
        z = delta / sd if sd and sd > 0 else float("nan")
        means.append(mean)
        adas.append(ada[label])
        print(
            f"{label:10} {mean:>13.4f} {sd:>7.4f} {len(vals):>2} {ada[label]:>9.4f} "
            f"{100 * delta:>+9.2f} {z:>+9.1f}"
        )
    if means:
        print(
            f"{'macro avg':10} {statistics.mean(means):>13.4f} {'':>7} {'':>2} "
            f"{statistics.mean(adas):>9.4f} "
            f"{100 * (statistics.mean(adas) - statistics.mean(means)):>+9.2f}"
        )


if __name__ == "__main__":
    main()
