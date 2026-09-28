#!/usr/bin/env python3
"""Full controlled-A/B sweep: LASER variants x models x datasets x batches.

Cells: LASER {load, comm} variants x
{deepseek, mixtral, qwen} x their candidate_m_values x
{gsm8k, humaneval} x {bs 64, bs 512} seqs
per rank, every cell run SYMMETRICALLY (forward + reversed replay
directions) via run_controlled_ab.py.

LASER load uses post-balance-only with capacity factor 1.1 by default
(--post-balance-capacity-factor overrides it, e.g. to match a serving sweep).
LASER comm uses comm-only with hierarchical local<intra-node<inter-node
communication cost.

Within a workload cell (model, dataset, batch), the baseline recording and
profiled baseline replay depend on neither LASER variant nor m. They run once
in the first variant/m directory and are shared into every other directory.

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

Two-node / four-GPU-per-node example (shared filesystem):

  python run_profiling.py --only deepseek \\
    --variants post-balance-only comm-only \\
    --data-parallel-address 10.0.0.10 \\
    --dp-worker-launch-prefix 'srun -N1 -n1 -w gpu-node-1 --overlap'
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from utils.controlled_profile_common import (
    ProfileTopology,
    backend_slug,
    node_label,
    prompt_path,
    resolve_topology,
    router_mode_slug,
    tokens_path,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DRIVER = SCRIPT_DIR / "run_controlled_ab.py"

MODEL_MS = {
    "deepseek": [10, 16, 22],
    "mixtral": [3, 4, 5],
    "qwen": [10, 16, 22],
    # Qwen3-235B-A22B. Same router geometry as qwen (128 experts, top-8), so it
    # inherits qwen's candidate grid -- inherited, not measured for this model.
    #
    # DO NOT PROFILE THIS MODEL WITH THIS HARNESS YET. It must run TP4 x DP2,
    # and the profiling stack has NO tensor-parallel plumbing at all: there is
    # not one occurrence of tensor_parallel_size in run_profiling.py,
    # run_controlled_ab.py or controlled_ab_worker.py. Passing it to --only
    # silently profiles it at DP8, which is the wrong topology and not
    # comparable with the TP4xDP2 serving numbers. Registered here only so the
    # key resolves once that plumbing exists.
    "qwen235b": [10, 16, 22],
}
DATASET_BATCHES = {
    "gsm8k": [64, 512],
    "humaneval": [64, 512],
}
# Racy chunked-prefill flight: the first steps' prefill split depends on the
# add-request race and can differ between runs at ANY batch size (observed at
# bs512 gsm8k and smaller-batch mixtral); the tail drain can differ by capture
# edge.
# Trim the same steps from both runs before gating (see FOLLOWUP.md).
#
# tail=3, not 2: the batch drains over three steps, and the FIRST drain step
# is already ragged -- a sequence can hit EOS one step apart between the A and
# B arms, so that step's token count (511 vs 510) and non-MoE CRC differ. With
# tail=2 that step stays in the window and trips per_step_tokens_identical and
# non_moe_kernel_signature_identical together. Measured over all 48 bpr512
# node-analyses of job 39501108: tail=2 leaves 4 mismatched rank pairs (all
# gsm8k), tail=3 leaves 0, and 4/5/6 are no better -- 3 is exactly sufficient.
TRIMS = (4, 3)


def select_model_ms(
    models: list[str], overrides: list[str] | None
) -> dict[str, list[int]]:
    """Resolve optional ``MODEL=M`` filters without changing defaults."""
    selected = {model: list(MODEL_MS[model]) for model in models}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"expected MODEL=M for --model-m, got {item!r}")
        model, raw_m = item.split("=", 1)
        model = model.strip()
        try:
            m = int(raw_m)
        except ValueError as exc:
            raise ValueError(f"invalid m in --model-m {item!r}") from exc
        if model not in selected:
            raise ValueError(
                f"--model-m names unselected/unknown model {model!r}"
            )
        if m not in MODEL_MS[model]:
            raise ValueError(
                f"--model-m {item!r} is outside the standard candidates "
                f"{MODEL_MS[model]}"
            )
        selected[model] = [m]
    return selected


def topology(args: argparse.Namespace) -> ProfileTopology:
    cached = getattr(args, "_profile_topology", None)
    if cached is not None:
        return cached
    try:
        resolved = resolve_topology(
            dp_size=args.dp_size,
            ranks_per_node=args.data_parallel_size_local,
            master_address=args.data_parallel_address,
            worker_launch_prefixes=args.dp_worker_launch_prefix,
            single_node_default=4,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.dp_size = resolved.dp_size
    args.data_parallel_size_local = resolved.ranks_per_node
    args.data_parallel_address = resolved.master_address
    args._profile_topology = resolved
    return resolved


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
    laser_mode: str,
    trims: tuple[int, int],
) -> bool:
    topo = topology(args)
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
        "--laser-mode",
        laser_mode,
        "--analyze-trim-head",
        str(trims[0]),
        "--analyze-trim-tail",
        str(trims[1]),
        "--all2all-backend",
        args.all2all_backend,
        "--dp-size",
        str(topo.dp_size),
        "--data-parallel-size-local",
        str(topo.ranks_per_node),
        "--data-parallel-address",
        topo.master_address,
        "--master-port-base",
        str(args.master_port_base),
        "--profile-barrier-timeout-seconds",
        str(args.profile_barrier_timeout_seconds),
        "--trace-finalize-timeout-seconds",
        str(args.trace_finalize_timeout_seconds),
    ]
    if (
        laser_mode == "post-balance-only"
        and args.post_balance_capacity_factor is not None
    ):
        command += [
            "--post-balance-capacity-factor",
            str(args.post_balance_capacity_factor),
        ]
    if args.t_fix is not None:
        command += ["--t-fix", str(args.t_fix)]
    if args.cudagraphs is not None:
        command += ["--cudagraphs", args.cudagraphs]
    for prefix in topo.worker_launch_prefixes:
        command += ["--dp-worker-launch-prefix", prefix]
    log_path = run_dir / f"stage.{stage}.log"
    if args.dry_run:
        log(f"DRY-RUN {shlex.join(command)}")
        return True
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
        for jsonl in side.rglob("*.jsonl") if side.is_dir() else []:
            with (
                jsonl.open("rb") as src,
                gzip.open(str(jsonl) + ".gz", "wb", compresslevel=6) as dst,
            ):
                shutil.copyfileobj(src, dst)
            jsonl.unlink()


def marker(run_dir: Path, stage: str, dp_size: int) -> bool:
    if stage == "prompts":
        return all(prompt_path(run_dir, rank).exists() for rank in range(dp_size))
    if stage == "record":
        return all(
            tokens_path(run_dir, "baseline", rank).exists()
            for rank in range(dp_size)
        )
    if stage == "record-laser":
        return all(
            tokens_path(run_dir, "laser", rank).exists()
            for rank in range(dp_size)
        )
    checks = {
        "replay-base": run_dir / "replay_base" / "run_meta.json",
        "replay-laser": run_dir / "replay_laser" / "run_meta.json",
        "replay-base-r": run_dir / "replay_base_r" / "run_meta.json",
        "replay-laser-r": run_dir / "replay_laser_r" / "run_meta.json",
        "analyze": run_dir / "analysis" / "paired.json",
        "analyze-r": run_dir / "analysis_reversed" / "paired.json",
    }
    return checks[stage].exists()


def stage_needs_trace(
    run_dir: Path, stage: str, topo: ProfileTopology
) -> bool:
    """analyze(-r) needs its input sqlite; if the analysis marker is absent
    but traces were already deleted, we cannot redo it."""
    if stage == "analyze":
        dirs = ("replay_base", "replay_laser")
    elif stage == "analyze-r":
        dirs = ("replay_base_r", "replay_laser_r")
    else:
        return True
    return all(
        any(
            (run_dir / directory).glob(
                f"trace.{node_label(node_index, topo.node_range(node_index))}"
                "*.sqlite"
            )
        )
        for directory in dirs
        for node_index in range(topo.node_count)
    )


def share_baseline(primary: Path, target: Path, dp_size: int) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for rank in range(dp_size):
        for src, dst in (
            (prompt_path(primary, rank), prompt_path(target, rank)),
            (
                tokens_path(primary, "baseline", rank),
                tokens_path(target, "baseline", rank),
            ),
        ):
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
    link = target / "replay_base"
    if not link.exists():
        link.symlink_to(os.path.relpath(primary / "replay_base", target))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path("full-results/profiling"))
    parser.add_argument(
        "--only", nargs="*", default=None, help="Restrict to these model keys."
    )
    parser.add_argument(
        "--model-m",
        action="append",
        default=None,
        metavar="MODEL=M",
        help=(
            "Restrict a model to one standard m value. Repeat per model, "
            "for example deepseek=22, mixtral=5, qwen=22."
        ),
    )
    parser.add_argument(
        "--variants",
        "--laser-modes",
        dest="variants",
        nargs="+",
        choices=("post-balance-only", "comm-only"),
        default=("comm-only",),
        help=(
            "Modes behind LASER load and LASER comm. Pass "
            "'post-balance-only comm-only' for the complete matrix; "
            "default: comm-only."
        ),
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Per-DP-rank batch sizes to profile (default: the DATASET_BATCHES "
            "table, 64 and 512). Serving runs at a per-rank in-flight count "
            "set by offered load -- job 40228591 measured 35-394 -- so a "
            "profiling batch matching that regime is what makes the two "
            "comparable; 64 and 512 bracket it without matching it."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=(
            "Restrict to these dataset keys (default: every key in "
            "DATASET_BATCHES)."
        ),
    )
    parser.add_argument(
        "--keep-traces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep raw traces (.nsys-rep and .sqlite) instead of reclaiming "
            "them. DEFAULT CHANGED TO True on 2026-08-25. Reclaiming was the "
            "old default and it cost this campaign real work: deleting the "
            "sqlite once an analysis passes its gates makes re-analysis under "
            "a fixed analyzer impossible, so when 746137ee5 invalidated "
            "d_other_moe the affected cells could not simply be re-read. Of "
            "job 40652983's 12 LL+graph cells exactly ONE .nsys-rep survives, "
            "and only because that cell's analysis failed and so never "
            "triggered reclamation. Traces are cheap relative to the node "
            "hours that produce them. Pass --no-keep-traces to restore the "
            "old reclaiming behaviour on a disk-constrained filesystem."
        ),
    )
    parser.add_argument(
        "--skip-analyze",
        action="store_true",
        help=(
            "Capture only: run every prompts/record/replay stage but omit "
            "analyze and analyze-r. Implies --keep-traces, since the traces "
            "are the deliverable. Re-run later (a CPU-only job is enough) "
            "without this flag to analyse in place -- the completion markers "
            "make the replay stages no-ops."
        ),
    )
    # Raised from 8.0 alongside the --keep-traces default flip: with traces
    # retained a single replay stage can write several GB, so an 8 GB floor
    # could be crossed mid-write rather than caught before it.
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    parser.add_argument(
        "--post-balance-capacity-factor",
        type=float,
        default=None,
        help=(
            "Capacity factor for the LASER load (post-balance-only) arm, "
            "forwarded to the controlled driver. Default: the driver's 1.1. "
            "Set it to whatever the companion serving sweep uses so the "
            "profiled mechanism matches the served one."
        ),
    )
    parser.add_argument(
        "--t-fix",
        type=float,
        default=None,
        help=(
            "Accuracy gate, forwarded to the controlled driver. Omitted, the "
            "driver falls back to each model's MODEL_ROUTING_CONFIGS value, "
            "which is 0.3 for all three -- pass it explicitly to PIN it into "
            "the cell's run_manifest.json so the campaign records what it "
            "measured instead of inheriting a default that can move."
        ),
    )
    parser.add_argument(
        "--cudagraphs",
        choices=("auto", "on", "off"),
        default=None,
        help=(
            "Graph-capture mode, forwarded to the controlled driver. The "
            "driver's own default is 'auto', which resolves to graphs ON for "
            "any low_latency backend and eager otherwise -- so every "
            "deepep_low_latency cell profiled so far ran WITH graphs. Pass "
            "'off' for an eager cell."
        ),
    )
    parser.add_argument(
        "--all2all-backend",
        default="deepep_low_latency",
        choices=("deepep_high_throughput", "deepep_low_latency"),
        help="DeepEP family (default: deepep_low_latency).",
    )
    parser.add_argument(
        "--dp-size",
        type=int,
        default=None,
        help="Global DP size; defaults to nodes x local ranks.",
    )
    parser.add_argument(
        "--data-parallel-size-local",
        "--dp-size-local",
        dest="data_parallel_size_local",
        type=int,
        default=4,
        help="DP/GPU ranks per node (default: 4).",
    )
    parser.add_argument(
        "--data-parallel-address",
        "--master-ip",
        dest="data_parallel_address",
        default=None,
        help="Reachable address of the head node for DP rendezvous.",
    )
    parser.add_argument(
        "--dp-worker-launch-prefix",
        action="append",
        default=None,
        metavar="PREFIX",
        help=(
            "One shell-quoted launcher prefix per additional node. For the "
            "2x4 setting, pass one prefix pinned to the second node."
        ),
    )
    parser.add_argument("--master-port-base", type=int, default=13245)
    parser.add_argument(
        "--profile-barrier-timeout-seconds", type=float, default=7200.0
    )
    parser.add_argument(
        "--trace-finalize-timeout-seconds", type=float, default=300.0
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate topology and print every controlled-driver command.",
    )
    args = parser.parse_args()
    if args.profile_barrier_timeout_seconds <= 0:
        raise SystemExit("--profile-barrier-timeout-seconds must be positive")
    if args.trace_finalize_timeout_seconds <= 0:
        raise SystemExit("--trace-finalize-timeout-seconds must be positive")
    topo = topology(args)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    models = args.only or list(MODEL_MS)
    unknown_models = sorted(set(models) - set(MODEL_MS))
    if unknown_models:
        raise SystemExit(
            f"Unknown --only model(s): {unknown_models}; choose from "
            f"{sorted(MODEL_MS)}"
        )
    try:
        model_ms = select_model_ms(models, args.model_m)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    variants = list(dict.fromkeys(args.variants))
    batches_override = list(dict.fromkeys(args.batches)) if args.batches else None
    datasets = list(dict.fromkeys(args.datasets)) if args.datasets else list(DATASET_BATCHES)
    unknown = [d for d in datasets if d not in DATASET_BATCHES]
    if unknown:
        raise SystemExit(
            f"unknown --datasets {unknown}; known: {sorted(DATASET_BATCHES)}"
        )
    cells = [
        (model, dataset, batch)
        for model in models
        for dataset in datasets
        for batch in (batches_override or DATASET_BATCHES[dataset])
    ]
    log(
        f"{len(cells)} workload cells x {len(variants)} LASER variants "
        f"({','.join(router_mode_slug(mode) for mode in variants)}) x "
        f"m-values={model_ms}; "
        f"backend={backend_slug(args.all2all_backend)}; "
        f"topology={topo.slug}; root={root}; free={free_gb(root):.1f} GB"
    )

    failures: list[str] = []
    for model, dataset, batch in cells:
        trims = TRIMS
        m_values = model_ms[model]
        workload_cell = (
            f"{model}-{dataset}-{backend_slug(args.all2all_backend)}-"
            f"{topo.slug}-bpr{batch}"
        )
        m_dirs = {
            (laser_mode, m): (
                root
                / f"laser-{router_mode_slug(laser_mode)}"
                / f"{workload_cell}-m{m}"
            )
            for laser_mode in variants
            for m in m_values
        }
        primary = m_dirs[(variants[0], m_values[0])]
        log(
            f"=== WORKLOAD {workload_cell} (batch {batch}/rank, "
            f"variants={variants}, m={m_values}) ==="
        )

        def stage(
            run_dir: Path,
            name: str,
            m: int,
            laser_mode: str,
            current_model: str = model,
            current_dataset: str = dataset,
            current_batch: int = batch,
            current_trims: tuple[int, int] = trims,
        ) -> bool:
            if marker(run_dir, name, topo.dp_size):
                return True
            if not args.dry_run and name.startswith("analyze") and not stage_needs_trace(
                run_dir, name, topo
            ):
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
                laser_mode,
                current_trims,
            )
            if not args.dry_run and not args.keep_traces and not args.skip_analyze:
                drop_nsys_rep(run_dir)
            return ok

        cell_ok = True
        # Baseline stages are shared across every router variant and m value.
        for name in ("prompts", "record", "replay-base"):
            if not stage(primary, name, m_values[0], variants[0]):
                failures.append(f"{workload_cell}: {name}")
                cell_ok = False
                break
        if not cell_ok:
            continue

        cell_all_ok = True
        for laser_mode in variants:
            variant = f"laser-{router_mode_slug(laser_mode)}"
            variant_all_ok = True
            for m in m_values:
                run_dir = m_dirs[(laser_mode, m)]
                if run_dir != primary and not args.dry_run:
                    share_baseline(primary, run_dir, topo.dp_size)
                ok = True
                stage_names = (
                    "replay-laser",
                    "analyze",
                    "record-laser",
                    "replay-base-r",
                    "replay-laser-r",
                    "analyze-r",
                )
                if args.skip_analyze:
                    stage_names = tuple(
                        n for n in stage_names if not n.startswith("analyze")
                    )
                for name in stage_names:
                    if not stage(run_dir, name, m, laser_mode):
                        failures.append(
                            f"{variant}/{workload_cell}-m{m}: {name}"
                        )
                        ok = False
                        break
                if ok:
                    if args.dry_run:
                        log(
                            f"M-DONE {variant}/{workload_cell}-m{m}: "
                            "dry-run"
                        )
                        continue
                    if args.skip_analyze:
                        # No paired.json exists by construction; reading it
                        # would raise and mark a healthy capture as failed.
                        log(
                            f"M-DONE {variant}/{workload_cell}-m{m}: "
                            "captured, analysis deferred (--skip-analyze)"
                        )
                        continue
                    verdict = "?"
                    gates_valid = False
                    try:
                        paired = json.loads(
                            (run_dir / "analysis" / "paired.json").read_text()
                        )
                        reversed_paired = json.loads(
                            (
                                run_dir
                                / "analysis_reversed"
                                / "paired.json"
                            ).read_text()
                        )
                        walls = [
                            p["delta_stats_decode"]["wall"]["mean"]
                            for p in paired["rank_pairs"].values()
                        ]
                        reverse_walls = [
                            p["delta_stats_decode"]["wall"]["mean"]
                            for p in reversed_paired["rank_pairs"].values()
                        ]
                        wall = sum(walls) / max(len(walls), 1)
                        reverse_wall = sum(reverse_walls) / max(
                            len(reverse_walls), 1
                        )
                        gates_valid = bool(
                            paired.get("valid")
                            and reversed_paired.get("valid")
                        )
                        verdict = (
                            f"dwall={wall:+.2f}/{reverse_wall:+.2f}ms(fwd/rev) "
                            f"valid={paired['valid']}/{reversed_paired['valid']}"
                        )
                    except Exception as exc:  # reporting only
                        verdict = f"report-error {exc!r}"
                    log(
                        f"M-DONE {variant}/{workload_cell}-m{m}: {verdict}"
                    )
                    # Reclaim this m's private traces only when both replay
                    # directions pass every validity gate.
                    if gates_valid:
                        if not args.keep_traces:
                            for directory in (
                                "replay_laser",
                                "replay_base_r",
                                "replay_laser_r",
                            ):
                                drop_sqlite(run_dir / directory)
                        gzip_sidecars(run_dir)
                    else:
                        failures.append(
                            f"{variant}/{workload_cell}-m{m}: "
                            f"invalid profiling result ({verdict})"
                        )
                        log(
                            f"KEEP-TRACES {variant}/{workload_cell}-m{m}: "
                            "gates not clean"
                        )
                        variant_all_ok = False
                else:
                    variant_all_ok = False
            cell_all_ok = cell_all_ok and variant_all_ok
            log(
                f"VARIANT-DONE {variant}/{workload_cell} "
                f"all_ok={variant_all_ok}"
            )
        # Reclaim the one baseline trace after all variants and m values.
        if cell_all_ok and not args.dry_run:
            if not args.keep_traces:
                drop_sqlite(primary / "replay_base")
            gzip_sidecars(primary)
        log(
            f"WORKLOAD-DONE {workload_cell} all_ok={cell_all_ok} "
            f"(free {free_gb(root):.1f} GB)"
        )

    log(f"SWEEP-COMPLETE failures={len(failures)}")
    for failure in failures:
        log(f"  FAILED: {failure}")
    if not args.dry_run:
        (root / "sweep_failures.json").write_text(
            json.dumps(failures, indent=1), encoding="utf-8"
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
