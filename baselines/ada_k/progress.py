"""Summarise an Ada-K training run from its ``train_log.jsonl``.

    python -m baselines.ada_k.progress baselines/ada_k/runs/mixtral_8x7b \
        [--total-samples 10000]

Prints the current stage, batches done, recent throughput and an ETA per
stage, plus the latest PPO statistics (advantage, sampled/expected k).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--total-samples", type=int, default=None)
    parser.add_argument("--tail", type=int, default=3)
    args = parser.parse_args()

    cfg_path = os.path.join(args.run_dir, "resolved_config.yaml")
    batch_sizes = {"warm-start": 64, "ppo": 64}
    total = args.total_samples
    if os.path.exists(cfg_path):
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        batch_sizes["warm-start"] = cfg["warm_start"]["batch_size"]
        batch_sizes["ppo"] = cfg["ppo"]["batch_size"]
        total = total or cfg["data"]["num_samples"]
    examples = os.path.join(args.run_dir, "train_examples.jsonl")
    if os.path.exists(examples):
        with open(examples, encoding="utf-8") as f:
            total = sum(1 for _ in f)

    log_path = os.path.join(args.run_dir, "train_log.jsonl")
    if not os.path.exists(log_path):
        print("no train_log.jsonl yet")
        return
    with open(log_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    by_stage: dict[str, list[dict]] = {}
    for r in records:
        by_stage.setdefault(r["stage"], []).append(r)

    now = time.time()
    for stage, rows in by_stage.items():
        last = rows[-1]
        if stage == "select-p":
            mean_at_p = last["mean_count_at_p_star"]
            print(f"[select-p] p*={last['p_star']:.2f} mean n(p*)={mean_at_p:.3f}")
            continue
        key = "step" if stage == "warm-start" else "batch"
        done = last[key]
        planned = math.ceil(total / batch_sizes[stage]) if total else None
        recent = rows[-min(len(rows), 10) :]
        rate = (recent[-1]["time"] - recent[0]["time"]) / max(len(recent) - 1, 1)
        eta = (planned - done) * rate / 3600 if planned and rate > 0 else float("nan")
        age = (now - last["time"]) / 60
        print(
            f"[{stage}] {done}/{planned or '?'} batches, {rate:.1f} s/batch, "
            f"ETA {eta:.2f} h, last update {age:.1f} min ago"
        )
        for r in rows[-args.tail :]:
            skip = {"stage", "time", "mean_counts"}
            print(
                "   "
                + " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in r.items()
                    if k not in skip
                )
            )


if __name__ == "__main__":
    main()
