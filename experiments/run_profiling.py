#!/usr/bin/env python3
"""Full controlled-A/B sweep: models x m-values x datasets x batch sizes.

Cells: {deepseek, mixtral, qwen} x their candidate_m_values x
{gsm8k, humaneval} x {bs 32, bs 256} seqs
per rank, every cell run SYMMETRICALLY (forward + reversed replay
directions) via run_controlled_ab.py.

Within a cell (model, dataset, batch), the baseline recording and the
profiled baseline replay do not depend on m: they run once in the first
m-directory and are shared into the other m-directories (token files
copied, replay_base symlinked), cutting ~25 % of the engine runs.

Disk lifecycle (root filesystem is nearly full): every trace.nsys-rep is
deleted right after its sqlite export exists; each sqlite is deleted as
soon as the analyses that read it have completed (the shared baseline
sqlite at cell end); sidecar JSONLs are gzipped after analysis. All
analysis outputs (paired JSON, per-step CSV, kernel maps, summaries,
run_meta, recorded tokens) are kept. Raw traces are reproducible via the
deterministic harness. The sweep aborts gracefully if free space drops
below --min-free-gb.

Resumable: each stage is skipped when its completion marker exists, so
re-running the sweep continues where it stopped.

Usage:
  python run_profiling.py [--only deepseek]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DRIVER = SCRIPT_DIR / "run_controlled_ab.py"

MODEL_MS = {
    "deepseek": [10, 16, 22],
    "mixtral": [3, 4, 5],
    "qwen": [10, 16, 22],
}
DATASET_BATCHES = {
    "gsm8k": [32, 256],
    "humaneval": [32, 256],
}
# Racy chunked-prefill flight: the first steps' prefill split depends on the
# add-request race and can differ between runs at ANY batch size (observed at
# bs512 gsm8k and bs32 mixtral); the tail drain can differ by capture edge.
# Trim the same steps from both runs before gating (see FOLLOWUP.md).
TRIMS = (4, 2)


def log(message: str) -> None:
    print(f"[sweep {time.strftime('%H:%M:%S')}] {message}", flush=True)


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / 1e9


def run_driver(
    args,
    run_dir: Path,
    stage: str,
    model: str,
    dataset: str,
    batch: int,
    m: int,
    trims: tuple[int, int],
) -> bool:
    command = [
        sys.executable,
        str(DRIVER),
        "--stage",
        stage,
        "--run-dir",
        str(run_dir),
        "--model",
        model,
        "--dataset",
        dataset,
        "--prompts-per-rank",
        str(batch),
        "--max-num-seqs",
        str(batch),
        "--laser-m-choices",
        str(m),
        "--analyze-trim-head",
        str(trims[0]),
        "--analyze-trim-tail",
        str(trims[1]),
        "--all2all-backend",
        args.all2all_backend,
    ]
    log_path = run_dir / f"sweep_stage_{stage}.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        log(
            f"STAGE-FAIL {run_dir.name}/{stage} rc={result.returncode} "
            f"(log: {log_path})"
        )
        return False
    return True


def drop_nsys_rep(run_dir: Path) -> None:
    """Keep only the sqlite once the export exists."""
    for stage_dir in run_dir.glob("replay_*"):
        for rep in stage_dir.glob("trace*.nsys-rep"):
            sqlite = rep.with_name(rep.name.replace(".nsys-rep", ".sqlite"))
            if sqlite.exists():
                rep.unlink()


def drop_sqlite(stage_dir: Path) -> None:
    if stage_dir.is_symlink():
        return  # shared dir: owner cell handles it
    for sqlite in stage_dir.glob("trace*.sqlite"):
        sqlite.unlink()
    for rep in stage_dir.glob("trace*.nsys-rep"):
        rep.unlink()


def gzip_sidecars(run_dir: Path) -> None:
    for stage_dir in run_dir.glob("replay_*"):
        if stage_dir.is_symlink():
            continue
        side = stage_dir / "ht_sidecar"
        for jsonl in side.glob("*.jsonl") if side.is_dir() else []:
            with (
                jsonl.open("rb") as src,
                gzip.open(str(jsonl) + ".gz", "wb", compresslevel=6) as dst,
            ):
                shutil.copyfileobj(src, dst)
            jsonl.unlink()


def marker(run_dir: Path, stage: str) -> bool:
    checks = {
        "prompts": run_dir / "prompts.rank0.json",
        "record": run_dir / "recorded_tokens.rank0.json",
        "record-laser": run_dir / "recorded_tokens_laser.rank0.json",
        "replay-base": run_dir / "replay_base" / "run_meta.json",
        "replay-laser": run_dir / "replay_laser" / "run_meta.json",
        "replay-base-r": run_dir / "replay_base_r" / "run_meta.json",
        "replay-laser-r": run_dir / "replay_laser_r" / "run_meta.json",
        "analyze": run_dir / "analysis" / "paired.json",
        "analyze-r": run_dir / "analysis_reversed" / "paired.json",
    }
    return checks[stage].exists()


def stage_needs_trace(run_dir: Path, stage: str) -> bool:
    """analyze(-r) needs its input sqlite; if the analysis marker is absent
    but traces were already deleted, we cannot redo it."""
    if stage == "analyze":
        dirs = ("replay_base", "replay_laser")
    elif stage == "analyze-r":
        dirs = ("replay_base_r", "replay_laser_r")
    else:
        return True
    return all(list((run_dir / d).glob("trace*.sqlite")) for d in dirs)


def share_baseline(primary: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in (
        "prompts.rank0.json",
        "prompts.rank1.json",
        "recorded_tokens.rank0.json",
        "recorded_tokens.rank1.json",
    ):
        src, dst = primary / name, target / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    link = target / "replay_base"
    if not link.exists():
        link.symlink_to(os.path.relpath(primary / "replay_base", target))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("full-results/profiling"))
    parser.add_argument(
        "--only", nargs="*", default=None, help="Restrict to these model keys."
    )
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument(
        "--all2all-backend",
        default="deepep_high_throughput",
        choices=("deepep_high_throughput", "deepep_low_latency"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    models = args.only or list(MODEL_MS)
    cells = [
        (model, dataset, batch)
        for model in models
        for dataset in DATASET_BATCHES
        for batch in DATASET_BATCHES[dataset]
    ]
    log(
        f"{len(cells)} cells x {'/'.join(str(len(MODEL_MS[m])) for m in models)} "
        f"m-values; root={root}; free={free_gb(root):.1f} GB"
    )

    failures: list[str] = []
    for model, dataset, batch in cells:
        trims = TRIMS
        m_values = MODEL_MS[model]
        cell = f"{model}-{dataset}-bs{batch}"
        m_dirs = {m: root / f"{cell}-m{m}" for m in m_values}
        primary = m_dirs[m_values[0]]
        log(f"=== CELL {cell} (batch {batch}/rank, m {m_values}) ===")

        def stage(
            run_dir: Path,
            name: str,
            m: int,
            current_model: str = model,
            current_dataset: str = dataset,
            current_batch: int = batch,
            current_trims: tuple[int, int] = trims,
        ) -> bool:
            if marker(run_dir, name):
                return True
            if name.startswith("analyze") and not stage_needs_trace(run_dir, name):
                log(f"SKIP {run_dir.name}/{name}: traces already reclaimed")
                return False
            if free_gb(root) < args.min_free_gb:
                raise SystemExit(
                    f"DISK-LOW: {free_gb(root):.1f} GB free — aborting sweep"
                )
            ok = run_driver(
                args,
                run_dir,
                name,
                current_model,
                current_dataset,
                current_batch,
                m,
                current_trims,
            )
            drop_nsys_rep(run_dir)
            return ok

        cell_ok = True
        # Shared stages in the primary m-dir.
        for name in ("prompts", "record", "replay-base"):
            if not stage(primary, name, m_values[0]):
                failures.append(f"{cell}: {name}")
                cell_ok = False
                break
        if not cell_ok:
            continue

        cell_all_ok = True
        for m in m_values:
            run_dir = m_dirs[m]
            if run_dir != primary:
                share_baseline(primary, run_dir)
            ok = True
            for name in (
                "replay-laser",
                "analyze",
                "record-laser",
                "replay-base-r",
                "replay-laser-r",
                "analyze-r",
            ):
                if not stage(run_dir, name, m):
                    failures.append(f"{cell}-m{m}: {name}")
                    ok = False
                    break
            if ok:
                verdict = "?"
                try:
                    paired = json.loads(
                        (run_dir / "analysis" / "paired.json").read_text()
                    )
                    reversed_paired = json.loads(
                        (run_dir / "analysis_reversed" / "paired.json").read_text()
                    )
                    wall = sum(
                        p["delta_stats_decode"]["wall"]["mean"]
                        for p in paired["rank_pairs"].values()
                    ) / max(len(paired["rank_pairs"]), 1)
                    verdict = (
                        f"dwall {wall:+.2f} ms "
                        f"valid={paired['valid']}/{reversed_paired['valid']}"
                    )
                except Exception as exc:  # reporting only
                    verdict = f"report-error {exc!r}"
                log(f"M-DONE {cell}-m{m}: {verdict}")
                # Reclaim this m's private traces only when the stages ran
                # AND the validity gates passed in both directions; anything
                # else keeps its traces so it can be re-analysed after a fix
                # (disk guard still applies).
                if "valid=True/True" in verdict:
                    for d in ("replay_laser", "replay_base_r", "replay_laser_r"):
                        drop_sqlite(run_dir / d)
                    gzip_sidecars(run_dir)
                else:
                    log(f"KEEP-TRACES {cell}-m{m}: gates not clean")
                    cell_all_ok = False
            else:
                cell_all_ok = False
        # Reclaim the shared baseline trace once every m is done with it.
        if cell_all_ok:
            drop_sqlite(primary / "replay_base")
            gzip_sidecars(primary)
        log(f"CELL-DONE {cell} all_ok={cell_all_ok} (free {free_gb(root):.1f} GB)")

    log(f"SWEEP-COMPLETE failures={len(failures)}")
    for failure in failures:
        log(f"  FAILED: {failure}")
    (root / "sweep_failures.json").write_text(
        json.dumps(failures, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
