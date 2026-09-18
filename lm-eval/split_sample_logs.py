#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Move lm-eval's per-sample records out of results_all_tasks.json.

run_lm_eval.py writes samples inline, under results_all_tasks.json's
[task]["samples"]. For gsm8k that is ~8 MB per run -- 350 MB across the s5
suite, 25x the aggregate results themselves -- so keeping them in the same
file means either committing the prompts and generations or dropping the
scores that every seeded mean is built from.

This splits the two apart: the samples go to <task>_samples.json beside the
results file, which .gitignore excludes, and the aggregates stay tracked and
small. Idempotent, so it can run after any eval that logs samples; a re-run
that regenerates the inline form is split again with no loss.

    .venv/bin/python lm-eval/split_sample_logs.py               # whole tree
    .venv/bin/python lm-eval/split_sample_logs.py DIR [DIR ...] # these runs
    .venv/bin/python lm-eval/split_sample_logs.py --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "full-results"
RESULTS = "results_all_tasks.json"


def split_run(path: Path, dry_run: bool) -> tuple[int, int]:
    """Returns (tasks split, bytes reclaimed) for one results file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  skip {path}: {exc}")
        return 0, 0
    if not isinstance(payload, dict):
        return 0, 0

    moved = 0
    before = path.stat().st_size
    for task, block in payload.items():
        if not isinstance(block, dict) or "samples" not in block:
            continue
        samples = block.pop("samples")
        moved += 1
        if dry_run:
            continue
        sidecar = path.parent / f"{task}_samples.json"
        # The sidecar is the sole copy once the results file is rewritten, so
        # it lands first and completely; only then is the inline copy dropped.
        sidecar.write_text(json.dumps(samples), encoding="utf-8")
    if not moved or dry_run:
        return moved, 0
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return moved, before - path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", type=Path,
                    help=f"run directories (default: every {RESULTS} under {ROOT})")
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    args = ap.parse_args()

    if args.dirs:
        paths = [d / RESULTS if d.is_dir() else d for d in args.dirs]
    else:
        paths = sorted(ROOT.rglob(RESULTS))

    runs = tasks = reclaimed = 0
    for path in paths:
        if not path.exists():
            print(f"  skip {path}: missing")
            continue
        moved, freed = split_run(path, args.dry_run)
        if moved:
            runs += 1
            tasks += moved
            reclaimed += freed
            print(f"  {path.parent.name}: {moved} task(s), "
                  f"{freed / 1e6:.1f} MB out of the results file")
    verb = "would split" if args.dry_run else "split"
    print(f"\n{verb} {tasks} task(s) across {runs} run(s); "
          f"{reclaimed / 1e6:.0f} MB moved to sidecars")


if __name__ == "__main__":
    main()
