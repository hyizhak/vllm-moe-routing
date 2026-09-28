#!/usr/bin/env python3
"""Workload-controlled MoE communication/compute A/B profiler.

The driver records deterministic token streams, replays the same streams for
the baseline and LASER routers, captures one Nsight Systems report per node,
and runs paired validity-gated analysis.  Multi-node runs use a shared run
directory: the head node runs locally and every additional node is started by
a repeatable ``--dp-worker-launch-prefix`` such as an ``srun`` pinned to that
node.

Example (two nodes, four GPUs/ranks per node):

  python run_controlled_ab.py --stage all --run-dir controlled-ab/deepseek \\
      --data-parallel-size-local 4 --data-parallel-address 10.0.0.10 \\
      --dp-worker-launch-prefix 'srun -N1 -n1 -w gpu-node-1 --overlap' \\
      --all2all-backend deepep_low_latency

The shared DeepEP stats logger is enabled through both its generic environment
variable and the legacy HT-sidecar variable.  Thus low-latency and
high-throughput runs have the same token/byte schema without adding another
instrumentation path.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.controlled_profile_common import (  # noqa: E402
    ProfileTopology,
    node_label,
    prompt_path,
    rank_label,
    resolve_topology,
    tokens_path,
    worker_log_path,
    worker_meta_path,
)
from utils.laser_common import (  # noqa: E402
    DATASET_CHOICES,
    DATASET_SPECS,
    MODEL_ROUTING_CONFIGS,
    build_server_laser_config,
)
from utils.dataset_utils import format_mcq_prompt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
WORKER = SCRIPT_DIR / "controlled_ab_worker.py"
ANALYZER = SCRIPT_DIR / "analyze_time_breakdown.py"

# Match run_m_sweep.wrap_with_nsys so controlled and serving traces use the
# same Nsight settings.  There is one profiler process per physical node.
NSYS_ARGS = [
    "nsys",
    "profile",
    "--trace=cuda,nvtx",
    "--sample=none",
    "--cpuctxsw=none",
    "--backtrace=none",
    "--cuda-event-trace=false",
    "--cuda-flush-interval=0",
    "--flush-on-cudaprofilerstop=false",
    "--cuda-graph-trace=node:host-only",
    "--capture-range=cudaProfilerApi",
    # One shared-filesystem-coordinated range per node; do not split it into
    # the per-caller report series produced by capture-range-end=repeat.
    "--capture-range-end=stop",
    "--wait=all",
    "--export=sqlite",
    "--force-overwrite=true",
]

STAGE_DIRS = {
    "record": "record",
    "replay-base": "replay_base",
    "replay-laser": "replay_laser",
    "record-laser": "record_laser",
    "replay-base-r": "replay_base_r",
    "replay-laser-r": "replay_laser_r",
}
RECORD_STAGES = {"record": "baseline", "record-laser": "laser"}
REPLAY_TOKENS = {
    "replay-base": "baseline",
    "replay-laser": "baseline",
    "replay-base-r": "laser",
    "replay-laser-r": "laser",
}
LASER_STAGES = {"record-laser", "replay-laser", "replay-laser-r"}
STAGE_PORT_OFFSET = {
    "record": 0,
    "replay-base": 1,
    "replay-laser": 2,
    "record-laser": 3,
    "replay-base-r": 4,
    "replay-laser-r": 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=(
            "prompts",
            "record",
            "replay-base",
            "replay-laser",
            "analyze",
            "record-laser",
            "replay-base-r",
            "replay-laser-r",
            "analyze-r",
            "forward",
            "reverse",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek",
                        help="Key into MODEL_ROUTING_CONFIGS.")
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_CHOICES),
        default="gsm8k",
        help=(
            "Prompt source. gsm8k/humaneval are the original profiling "
            "datasets; arc_easy/arc_challenge/mmlu use the shared MCQ "
            "formatter."
        ),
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
        default=None,
        help="GPU/DP ranks on each homogeneous node.",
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
            "One shell-quoted launcher prefix per additional node. The head "
            "node is local; worker node i receives global ranks "
            "i*data-parallel-size-local onward."
        ),
    )
    parser.add_argument("--prompts-per-rank", type=int, default=32)
    parser.add_argument("--warmup-per-rank", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--laser-max-candidates", type=int, default=None)
    parser.add_argument(
        "--laser-m-choices",
        type=int,
        default=None,
        help=(
            "Default: last candidate_m_values entry for the model "
            "(deepseek/qwen -> 22; mixtral -> 5)."
        ),
    )
    parser.add_argument(
        "--laser-mode",
        "--router-variant",
        dest="laser_mode",
        choices=("post-balance-only", "comm-only", "comm-tail", "grouped-topk"),
        default="comm-only",
        help=(
            "LASER load (post-balance-only, capacity factor 1.1), "
            "LASER comm (comm-only with hierarchical cost), or LASER "
            "comm-tail (comm_tail_only -- comm-aware routing of the top-k "
            "tail only: pins the strongest slots, widens the pool)."
        ),
    )
    parser.add_argument(
        "--grouped-topk-groups",
        default=None,
        help=(
            "n_group,topk_group for --laser-mode grouped-topk "
            "(default '<dp_size>,1': one group per EP rank)."
        ),
    )
    parser.add_argument("--t-fix", type=float, default=None)
    parser.add_argument(
        "--all2all-backend",
        default="deepep_low_latency",
        choices=("deepep_high_throughput", "deepep_low_latency"),
        help="DeepEP family; both reuse the same stats sidecar.",
    )
    parser.add_argument(
        "--enable-eplb", action="store_true",
        help="Enable vLLM EPLB (LPT placement + hottest-expert replication).",
    )
    parser.add_argument(
        "--num-redundant-experts", type=int, default=0,
        help="EPLB redundant physical experts. top-1/8: deepseek 8, qwen 16, "
             "mixtral 2.",
    )
    parser.add_argument("--eplb-window-size", type=int, default=1000)
    parser.add_argument(
        "--eplb-step-interval", type=int, default=1_000_000_000,
        help="Huge default = freeze placement (keeps replay step-identical).",
    )
    parser.add_argument(
        "--cudagraphs", choices=("auto", "on", "off"), default="auto",
        help="auto: graphs on the low-latency backend, eager elsewhere. "
             "LL is a graph-capture decode path, so measuring it eager "
             "inflates step wall; HT keeps eager, which is what its "
             "per-kernel attribution was validated against.",
    )
    parser.add_argument("--master-port-base", type=int, default=13245)
    parser.add_argument(
        "--no-nsys",
        action="store_true",
        help="Run replay stages without Nsight Systems (debug only).",
    )
    parser.add_argument(
        "--post-balance-capacity-factor",
        type=float,
        default=None,
        help=(
            "Capacity multiple of mean rank load for LASER load; defaults "
            "to 1.1 for controlled profiling and must be >= 1.0."
        ),
    )
    parser.add_argument(
        "--analyze-trim-head",
        type=int,
        default=0,
        help="Symmetric leading-step trim passed to paired analysis.",
    )
    parser.add_argument(
        "--analyze-trim-tail",
        type=int,
        default=0,
        help="Symmetric trailing-step trim passed to paired analysis.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate topology and print node launch commands only.",
    )
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--node-index", type=int, default=None, help=argparse.SUPPRESS
    )
    # Resolved by the head driver (usable_master_port) and threaded to node
    # drivers so every node hands vLLM the same rendezvous port.
    parser.add_argument(
        "--master-port", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--profile-attempt", default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--profile-barrier-timeout-seconds",
        type=float,
        default=7200.0,
        help=(
            "Timeout for shared-filesystem warmup/start/done barriers "
            "(default: 7200)."
        ),
    )
    parser.add_argument(
        "--trace-finalize-timeout-seconds",
        type=float,
        default=300.0,
        help="Wait for each node's exported SQLite after nsys exits.",
    )
    return parser.parse_args()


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
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.dp_size = resolved.dp_size
    args.data_parallel_size_local = resolved.ranks_per_node
    args.data_parallel_address = resolved.master_address
    args._profile_topology = resolved
    if args.inner and args.node_index is None:
        raise SystemExit("--inner requires --node-index")
    if args.node_index is not None and not (
        0 <= args.node_index < resolved.node_count
    ):
        raise SystemExit(
            f"--node-index must be in [0, {resolved.node_count - 1}]"
        )
    return resolved


def model_config(args: argparse.Namespace) -> dict:
    cfg = MODEL_ROUTING_CONFIGS.get(args.model)
    if cfg is None:
        raise SystemExit(
            f"Unknown model key {args.model!r}; choose from "
            f"{sorted(MODEL_ROUTING_CONFIGS)}"
        )
    return cfg


def grouped_topk_groups(args: argparse.Namespace) -> str:
    """Group shape handed to the grouped-topk variant arm."""
    if args.grouped_topk_groups:
        return args.grouped_topk_groups
    return f"{topology(args).dp_size},1"


def laser_config_json(args: argparse.Namespace) -> str:
    cfg = model_config(args)
    common = cfg["laser_common_params"]
    stage_params = cfg["laser_stage_params"]["early"]
    post_balance_only = args.laser_mode == "post-balance-only"
    requested_capacity_factor = getattr(
        args, "post_balance_capacity_factor", None
    )
    comm_cost_tiers = (
        {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0}
        if args.laser_mode in ("comm-only", "comm-tail")
        else None
    )
    laser = build_server_laser_config(
        max_candidates=args.laser_max_candidates or common["max_candidates"],
        m_choices=args.laser_m_choices or cfg["candidate_m_values"][-1],
        epsilon_high=stage_params.get("epsilon_high", 1.0),
        t_fix=(
            args.t_fix
            if args.t_fix is not None
            else stage_params.get("t_fix", 0.3)
        ),
        mode=args.laser_mode,
        chunk_size=common.get("chunk_size"),
        post_balance_only=post_balance_only,
        post_balance_capacity_factor=(
            requested_capacity_factor
            if post_balance_only
            and requested_capacity_factor is not None
            else (1.1 if post_balance_only else None)
        ),
        comm_cost_tiers=comm_cost_tiers,
    )
    return json.dumps(laser)


def topology_payload(args: argparse.Namespace) -> dict:
    topo = topology(args)
    return {
        "label": topo.slug,
        "node_count": topo.node_count,
        "ranks_per_node": topo.ranks_per_node,
        "dp_size": topo.dp_size,
        "master_address": topo.master_address,
        "node_clock_scope": "node-local",
        "cross_node_timebase_shared": topo.node_count == 1,
        "rank_placement": [
            {
                "global_rank": rank,
                "node_index": node_index,
                "local_rank": local_rank,
            }
            for node_index in range(topo.node_count)
            for local_rank, rank in enumerate(topo.node_range(node_index))
        ],
    }


def write_manifest(args: argparse.Namespace) -> None:
    if args.dry_run:
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    requested_capacity_factor = getattr(
        args, "post_balance_capacity_factor", None
    )
    payload = {
        "schema_version": 3,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": args.dataset,
        "all2all_backend": args.all2all_backend,
        "workload": {
            "prompts_per_rank": args.prompts_per_rank,
            "warmup_per_rank": args.warmup_per_rank,
            "max_tokens": args.max_tokens,
            "max_num_seqs": args.max_num_seqs,
        },
        "laser": {
            "mode": args.laser_mode,
            "grouped_topk_groups": (
                grouped_topk_groups(args)
                if args.laser_mode == "grouped-topk"
                else None
            ),
            "max_candidates": (
                args.laser_max_candidates
                or model_config(args)["laser_common_params"]["max_candidates"]
            ),
            "m_choices": (
                args.laser_m_choices
                or model_config(args)["candidate_m_values"][-1]
            ),
            "post_balance_capacity_factor": (
                requested_capacity_factor
                if args.laser_mode == "post-balance-only"
                and requested_capacity_factor is not None
                else (
                    1.1
                    if args.laser_mode == "post-balance-only"
                    else None
                )
            ),
            # t_fix is the ACCURACY gate, so a cell whose manifest does not
            # carry it cannot be priced after the fact. Record the EFFECTIVE
            # value -- the explicit flag when given, else the model's stage
            # default -- not args.t_fix, which is None whenever it was left
            # to the default.
            "t_fix": (
                args.t_fix
                if args.t_fix is not None
                else model_config(args)["laser_stage_params"]["early"].get(
                    "t_fix", 0.3
                )
            ),
            "t_fix_source": "flag" if args.t_fix is not None else "model_default",
        },
        # Graph capture changes the step wall enough to reverse an A/B, and
        # "auto" means different things per backend, so record what it
        # RESOLVED to rather than the string that was passed.
        "cudagraphs": {
            "requested": args.cudagraphs,
            "enabled": graphs_enabled(args),
        },
        "topology": topology_payload(args),
        "trim_head": args.analyze_trim_head,
        "trim_tail": args.analyze_trim_tail,
        "artifact_conventions": {
            "prompts": "prompts.rankNNN.json",
            "recordings": "tokens.{baseline|laser}.rankNNN.json",
            "worker": "worker.rankNNN.nodeNN.localNN.{log|meta.json}",
            "trace": (
                "trace.nodeNN-ranksNNN-NNN.{stage.timestamp.pid}."
                "{nsys-rep|sqlite}"
            ),
            "sidecar": (
                "ht_sidecar/nodeNN-ranksNNN-NNN/"
                "{stage.timestamp.pid}/rank{DP}-pid{PID}.jsonl"
            ),
            "capture_barriers": (
                ".profile_barriers/{stage.timestamp.pid}/"
                "{warmup-ready|capture-started|main-done|capture-stopped}.*.json"
            ),
        },
        "sidecar": {
            "implementation": "shared DeepEPStatsLogger (HT and LL)",
            "directory": (
                "ht_sidecar/nodeNN-ranksNNN-NNN/{stage.timestamp.pid}"
            ),
            "environment": [
                "VLLM_DEEPEP_STATS_DIR",
                "VLLM_DEEPEP_HT_STATS_DIR",
            ],
        },
        "capture_coordination": {
            "capture_ranges_per_node": 1,
            "leaders": "local rank 0 on each node",
            "barrier_scope": "all global DP ranks via the shared filesystem",
            "timeout_seconds": args.profile_barrier_timeout_seconds,
        },
    }
    path = args.run_dir / "run_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_prompts(args: argparse.Namespace) -> None:
    """Build deterministic, globally ranked prompt shards."""
    from datasets import load_dataset

    topo = topology(args)
    per_rank = args.warmup_per_rank + args.prompts_per_rank
    needed = per_rank * topo.dp_size
    if args.dataset == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main", split="train")
        texts = [f"Question: {row['question']}\nAnswer:" for row in dataset]
    elif args.dataset == "humaneval":
        dataset = load_dataset("openai/openai_humaneval", split="test")
        texts = [row["prompt"] for row in dataset]
    else:
        # arc_easy / arc_challenge / mmlu: multiple-choice, loaded from the
        # shared DATASET_SPECS so the profiling prompts match the rest of the
        # pipeline. The answer text is irrelevant here -- the replay forces
        # recorded tokens, so only the routing the prompt induces matters.
        spec = DATASET_SPECS[args.dataset]
        dataset = load_dataset(spec["name"], spec["config"], split=spec["split"])
        question_key = "question"
        texts = [format_mcq_prompt(row[question_key]) for row in dataset]
    if needed > len(texts):
        print(f"[driver] dataset has {len(texts)} prompts < {needed}; cycling")
        texts = [texts[i % len(texts)] for i in range(needed)]
    else:
        texts = texts[:needed]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for rank in range(topo.dp_size):
        shard = texts[rank * per_rank:(rank + 1) * per_rank]
        payload = {
            "warmup": shard[:args.warmup_per_rank],
            "main": shard[args.warmup_per_rank:],
        }
        path = prompt_path(args.run_dir, rank)
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(
            f"[driver] wrote {path} ({len(payload['warmup'])} warmup, "
            f"{len(payload['main'])} main)"
        )


def _tail(path: Path, lines: int = 25) -> str:
    if not path.exists():
        return "<log was not created>"
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    )


def _wait_workers(stage: str, processes: list[tuple]) -> None:
    """Wait for local rank processes and stop siblings after the first error."""
    failed: list[tuple] = []
    while True:
        active = False
        for entry in processes:
            _, process, _, _ = entry
            rc = process.poll()
            if rc is None:
                active = True
            elif rc != 0 and entry not in failed:
                failed.append(entry)
        if failed or not active:
            break
        time.sleep(1)
    if failed:
        for _, process, _, _ in processes:
            if process.poll() is None:
                process.terminate()
        for _, process, _, _ in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    else:
        for _, process, _, _ in processes:
            process.wait()
    for _, _, handle, _ in processes:
        handle.close()
    if failed:
        for rank, process, _, log_path in failed:
            print(
                f"[driver] {rank_label(rank)} exited rc={process.returncode}; "
                f"tail of {log_path}:\n{_tail(log_path)}"
            )
        raise SystemExit(f"{stage}: {len(failed)} worker(s) failed")


def wait_for_idle_gpus(
    timeout: float = 420.0, settle: float = 8.0, max_used_mib: int = 4096
) -> None:
    """Block until the GPUs this run owns report almost no memory in use.

    Engine teardown is asynchronous. Under CUDA graphs the stages are quick
    enough that the next one can start while the previous engine is still
    releasing, and vLLM then refuses to start at all: "Free memory on device
    (17.26/139.79 GiB) on startup is less than desired GPU memory utilization".
    Polling beats a fixed sleep, and only our own devices are consulted --
    other tenants on this box hold their GPUs indefinitely.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    wanted = [d.strip() for d in visible.split(",") if d.strip()]
    deadline = time.time() + timeout
    while True:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return  # no nvidia-smi: nothing to wait on
        used = {}
        for line in out.strip().splitlines():
            index, mib = (part.strip() for part in line.split(","))
            used[index] = int(mib)
        ours = [used[d] for d in wanted if d in used] or list(used.values())
        worst = max(ours)
        if worst <= max_used_mib:
            time.sleep(settle)
            return
        if time.time() >= deadline:
            print(f"[driver] GPUs still hold {worst} MiB after {timeout:.0f}s; "
                  "starting anyway")
            return
        print(f"[driver] waiting for GPU teardown ({worst} MiB in use)")
        time.sleep(10.0)


def usable_master_port(port: int, span: int = 100, tries: int = 20) -> int:
    """First port >= `port` this host will let us bind, stepping by `span`.

    When a stage's port is still in TIME_WAIT from the previous stage, vLLM's
    own recovery ("Address already in use. Retrying with a new port",
    vllm/config/parallel.py) picks a replacement *independently per rank*, so
    rank 0 and rank 1 end up on different ports and the stateless rendezvous
    dies 601 s later with "1/2 clients joined". The driver hands both ranks the
    same port, so probing here keeps them in agreement.
    """
    for attempt in range(tries):
        candidate = port + attempt * span
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
        if attempt:
            print(f"[driver] master port {port} busy; using {candidate}")
        return candidate
    raise SystemExit(f"no free master port near {port}")


def graphs_enabled(args) -> bool:
    """CUDA graphs on the low-latency backend, eager everywhere else.

    LL is built for graph-captured decode: run eager it pays a host launch per
    kernel per step, which inflates step wall and shrinks comm's share of it.
    High-throughput keeps eager, which is the configuration its per-kernel
    attribution was validated against and what the companion report used.
    """
    if args.cudagraphs == "on":
        return True
    if args.cudagraphs == "off":
        return False
    return "low_latency" in args.all2all_backend


def spawn_workers(
    args: argparse.Namespace,
    stage: str,
    *,
    node_index: int,
    laser: bool,
    profile: bool,
    forced: bool,
    port_offset: int,
) -> list[Path]:
    """Spawn only the ranks assigned to one physical node."""
    topo = topology(args)
    out_dir = args.run_dir / STAGE_DIRS[stage]
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = model_config(args)
    worker_stage = "record" if stage in RECORD_STAGES else "replay"
    # The head driver probes the port once (usable_master_port) and threads
    # the result through --master-port so every node hands vLLM the SAME
    # rendezvous port; probing per node could disagree across nodes.
    master_port = args.master_port or (args.master_port_base + port_offset)

    processes: list[tuple] = []
    log_paths: list[Path] = []
    for local_rank, rank in enumerate(topo.node_range(node_index)):
        env = dict(os.environ)
        # Preserve the launcher's CUDA_VISIBLE_DEVICES allocation. vLLM maps
        # local DP rank 0..3 onto those visible devices.
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if profile:
            env["VLLM_MOE_NSYS_PROFILE"] = "1"
            env["VLLM_TORCH_CUDA_PROFILE"] = "1"
            if graphs_enabled(args):
                # Kernels launched from a captured graph carry no enclosing
                # phase NVTX, so the analyzer links CUDA_GRAPH_NODE_EVENTS to
                # the NVTX ranges active when each node was *created*. That
                # join only exists if nsys is capturing during graph capture.
                # Without it every MoE interval reads 0.00 ms.
                env["VLLM_MOE_NSYS_CAPTURE_GRAPHS"] = "1"
                # ...but the worker STOPS the cuda profiler once capture_model()
                # returns unless this is set, and nsys runs with
                # --capture-range-end=stop, so that first stop ends the whole
                # session -- before the measured batch has run. The trace then
                # holds only the graph-capture window: phase NVTX (emitted from
                # the MoE layers during _dummy_run) but no
                # `vllm_moe_step|tokens=` (emitted in _model_forward, which only
                # execute_model calls), and the analyzer aborts with "No
                # 'vllm_moe_step|tokens=' GPU-projected NVTX ranges found".
                # run_m_sweep.py already pairs the two flags; this path did not,
                # which cost job 40535707 its first profiling cells.
                env["VLLM_MOE_NSYS_CONTINUOUS_CAPTURE"] = "1"
                # The DeepEP stats sidecar polls its staging events from the
                # host (cudaEventQuery), which is illegal while a stream is
                # capturing and invalidates the capture outright -- the engine
                # then dies with cudaErrorStreamCaptureInvalidated. Its output
                # is per-step dispatch/combine counts; every timing the paired
                # analysis reports comes from the nsys trace, so dropping it
                # under capture costs counts, not milliseconds.
                print("[driver] cudagraphs: DeepEP stats sidecar disabled "
                      "(cudaEventQuery cannot run during capture)")
            else:
                # PIDs are only node-local and can collide on a shared
                # filesystem, so each node gets its own sidecar directory.
                sidecar = str(
                    _sidecar_dir(
                        out_dir, topo, node_index, args.profile_attempt
                    )
                )
                env["VLLM_DEEPEP_STATS_DIR"] = sidecar
                env["VLLM_DEEPEP_HT_STATS_DIR"] = sidecar
        if forced:
            env["VLLM_FORCED_TOKENS_PATH"] = str(
                tokens_path(args.run_dir, REPLAY_TOKENS[stage], rank)
            )
        command = [
            sys.executable,
            str(WORKER),
            "--rank",
            str(rank),
            "--local-rank",
            str(local_rank),
            "--node-index",
            str(node_index),
            "--dp-size",
            str(topo.dp_size),
            "--ranks-per-node",
            str(topo.ranks_per_node),
            "--master-ip",
            topo.master_address,
            "--master-port",
            str(master_port),
            "--stage",
            worker_stage,
            "--run-dir",
            str(args.run_dir),
            "--out-dir",
            str(out_dir),
            "--model-path",
            cfg["model_path"],
            "--max-tokens",
            str(args.max_tokens),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--all2all-backend",
            args.all2all_backend,
        ]
        if getattr(args, "enable_eplb", False):
            command += [
                "--enable-eplb",
                "--num-redundant-experts", str(args.num_redundant_experts),
                "--eplb-window-size", str(args.eplb_window_size),
                "--eplb-step-interval", str(args.eplb_step_interval),
            ]
        if graphs_enabled(args):
            command.append("--cudagraphs")
        if stage in RECORD_STAGES:
            command += ["--recording-label", RECORD_STAGES[stage]]
        if laser:
            if args.laser_mode == "grouped-topk":
                command += ["--grouped-topk", grouped_topk_groups(args)]
            else:
                command += ["--laser-config-json", laser_config_json(args)]
        if profile:
            command += [
                "--profile",
                "--profile-attempt",
                str(args.profile_attempt),
                "--profile-barrier-timeout-seconds",
                str(args.profile_barrier_timeout_seconds),
            ]
        log_path = worker_log_path(out_dir, rank, node_index, local_rank)
        log_paths.append(log_path)
        print(
            f"[driver] {rank_label(rank)} node{node_index:02d}/"
            f"local{local_rank:02d}: {shlex.join(command)} -> {log_path}"
        )
        if args.dry_run:
            continue
        log = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        processes.append((rank, process, log, log_path))
    if processes:
        _wait_workers(stage, processes)
    return log_paths


def _node_driver_command(
    args: argparse.Namespace, stage: str, node_index: int
) -> list[str]:
    topo = topology(args)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--run-dir",
        str(args.run_dir),
        "--model",
        args.model,
        "--dataset",
        args.dataset,
        "--dp-size",
        str(topo.dp_size),
        "--data-parallel-size-local",
        str(topo.ranks_per_node),
        "--data-parallel-address",
        topo.master_address,
        "--prompts-per-rank",
        str(args.prompts_per_rank),
        "--warmup-per-rank",
        str(args.warmup_per_rank),
        "--max-tokens",
        str(args.max_tokens),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--master-port-base",
        str(args.master_port_base),
        "--all2all-backend",
        args.all2all_backend,
        # Anything that changes the routing rule or engine mode has to
        # survive the node re-exec, or profiled replays silently run the
        # defaults while the record stage ran the real configuration.
        "--laser-mode",
        args.laser_mode,
        "--cudagraphs",
        args.cudagraphs,
        "--analyze-trim-head",
        str(args.analyze_trim_head),
        "--analyze-trim-tail",
        str(args.analyze_trim_tail),
        "--profile-barrier-timeout-seconds",
        str(args.profile_barrier_timeout_seconds),
        "--trace-finalize-timeout-seconds",
        str(args.trace_finalize_timeout_seconds),
        "--inner",
        "--node-index",
        str(node_index),
    ]
    for prefix in topo.worker_launch_prefixes:
        command += ["--dp-worker-launch-prefix", prefix]
    if args.master_port:
        command += ["--master-port", str(args.master_port)]
    if args.laser_max_candidates is not None:
        command += ["--laser-max-candidates", str(args.laser_max_candidates)]
    if args.laser_m_choices is not None:
        command += ["--laser-m-choices", str(args.laser_m_choices)]
    if args.grouped_topk_groups is not None:
        command += ["--grouped-topk-groups", args.grouped_topk_groups]
    if args.t_fix is not None:
        command += ["--t-fix", str(args.t_fix)]
    if args.post_balance_capacity_factor is not None:
        command += [
            "--post-balance-capacity-factor",
            str(args.post_balance_capacity_factor),
        ]
    if args.no_nsys:
        command.append("--no-nsys")
    if args.profile_attempt:
        command += ["--profile-attempt", args.profile_attempt]
    if args.enable_eplb:
        command += [
            "--enable-eplb",
            "--num-redundant-experts", str(args.num_redundant_experts),
            "--eplb-window-size", str(args.eplb_window_size),
            "--eplb-step-interval", str(args.eplb_step_interval),
        ]
    return command


def _trace_stem(
    out_dir: Path,
    topo: ProfileTopology,
    node_index: int,
    profile_attempt: str | None = None,
) -> Path:
    label = node_label(node_index, topo.node_range(node_index))
    name = f"trace.{label}"
    if profile_attempt:
        name = f"{name}.{profile_attempt}"
    return out_dir / name


def _sidecar_dir(
    out_dir: Path,
    topo: ProfileTopology,
    node_index: int,
    profile_attempt: str | None = None,
) -> Path:
    label = node_label(node_index, topo.node_range(node_index))
    path = out_dir / "ht_sidecar" / label
    return path / profile_attempt if profile_attempt else path


def _profile_attempt_from_meta(stage_dir: Path) -> str | None:
    meta_path = stage_dir / "run_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    attempt = meta.get("profile_attempt")
    return str(attempt) if attempt else None


def _stop_node_launches(launches: list[tuple]) -> None:
    for _, process, _, _ in launches:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for _, process, _, _ in launches:
        if process.poll() is None:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def _wait_node_launches(stage: str, launches: list[tuple]) -> None:
    failed: list[tuple] = []
    while True:
        active = False
        for entry in launches:
            _, process, _, _ = entry
            rc = process.poll()
            if rc is None:
                active = True
            elif rc != 0 and entry not in failed:
                failed.append(entry)
        if failed or not active:
            break
        time.sleep(1)
    if failed:
        _stop_node_launches(launches)
    else:
        for _, process, _, _ in launches:
            process.wait()
    for _, _, handle, _ in launches:
        handle.close()
    if failed:
        for node_index, process, _, log_path in failed:
            print(
                f"[driver] node{node_index:02d} launcher exited "
                f"rc={process.returncode}; tail of {log_path}:\n"
                f"{_tail(log_path)}"
            )
        raise SystemExit(f"{stage}: {len(failed)} node launcher(s) failed")


def _new_capture_files(stem: Path, since: float) -> list[Path]:
    candidates = [
        *stem.parent.glob(f"{stem.name}*.nsys-rep"),
        *stem.parent.glob(f"{stem.name}*.sqlite"),
    ]
    return sorted(
        (
            path
            for path in candidates
            if path.stat().st_mtime >= since - 1.0
        ),
        key=lambda path: path.name,
    )


class TraceFinalizeError(SystemExit):
    """Nsight wrote no finalized trace for a stage (flaky agent drop)."""


def wait_for_trace_exports(
    args: argparse.Namespace, stage: str, launched_at: float
) -> None:
    """Require one complete capture series and SQLite export per node."""
    topo = topology(args)
    out_dir = args.run_dir / STAGE_DIRS[stage]
    deadline = time.monotonic() + args.trace_finalize_timeout_seconds
    stable_snapshot: tuple[tuple[str, int], ...] | None = None
    stable_polls = 0
    while time.monotonic() < deadline:
        snapshots: list[tuple[str, int]] = []
        all_ready = True
        for node_index in range(topo.node_count):
            stem = _trace_stem(
                out_dir, topo, node_index, args.profile_attempt
            )
            files = _new_capture_files(stem, launched_at)
            capture_roots = {
                path.name[: -len(suffix)]
                for path in files
                for suffix in (".nsys-rep", ".sqlite")
                if path.name.endswith(suffix)
            }
            if len(capture_roots) > 1:
                raise SystemExit(
                    f"{stage}: {stem.name} produced multiple capture ranges "
                    f"({sorted(capture_roots)}); refusing to select one and "
                    "silently drop ranks"
                )
            sqlites = [path for path in files if path.suffix == ".sqlite"]
            if len(sqlites) != 1 or sqlites[0].stat().st_size == 0:
                all_ready = False
                break
            snapshots.append((str(sqlites[0]), sqlites[0].stat().st_size))
        snapshot = tuple(snapshots)
        if all_ready and len(snapshot) == topo.node_count:
            if snapshot == stable_snapshot:
                stable_polls += 1
            else:
                stable_snapshot = snapshot
                stable_polls = 1
            if stable_polls >= 3:
                print(
                    f"[driver] {stage}: finalized one SQLite capture on each "
                    f"of {topo.node_count} nodes"
                )
                return
        else:
            stable_snapshot = None
            stable_polls = 0
        time.sleep(1)
    found = {
        node_label(node_index, topo.node_range(node_index)): [
            str(path)
            for path in _new_capture_files(
                _trace_stem(
                    out_dir, topo, node_index, args.profile_attempt
                ),
                launched_at,
            )
        ]
        for node_index in range(topo.node_count)
    }
    raise TraceFinalizeError(
        f"{stage}: Nsight SQLite export did not finalize within "
        f"{args.trace_finalize_timeout_seconds:.0f}s; found={found}"
    )


def launch_nodes(
    args: argparse.Namespace, stage: str, *, profile: bool
) -> list[Path]:
    """Launch one node-local worker group (and profiler) per physical node."""
    topo = topology(args)
    out_dir = args.run_dir / STAGE_DIRS[stage]
    out_dir.mkdir(parents=True, exist_ok=True)
    launched_at = time.time()
    launches: list[tuple] = []
    worker_logs: list[Path] = []
    for node_index in range(topo.node_count):
        ranks = topo.node_range(node_index)
        label = node_label(node_index, ranks)
        prefix = (
            []
            if node_index == 0
            else shlex.split(topo.worker_launch_prefixes[node_index - 1])
        )
        command = list(prefix)
        if profile and not args.no_nsys:
            trace_stem = _trace_stem(
                out_dir, topo, node_index, args.profile_attempt
            )
            command += [
                *NSYS_ARGS,
                f"--output={trace_stem}",
            ]
        command += _node_driver_command(args, stage, node_index)
        launcher_log = out_dir / f"launcher.{label}.log"
        print(f"[driver] launch {label}: {shlex.join(command)} -> {launcher_log}")
        for local_rank, rank in enumerate(ranks):
            worker_logs.append(
                worker_log_path(out_dir, rank, node_index, local_rank)
            )
        if args.dry_run:
            continue
        handle = launcher_log.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=SCRIPT_DIR,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        launches.append((node_index, process, handle, launcher_log))
    if launches:
        try:
            _wait_node_launches(stage, launches)
        except BaseException:
            _stop_node_launches(launches)
            raise
    if profile and not args.no_nsys and not args.dry_run:
        wait_for_trace_exports(args, stage, launched_at)
    return worker_logs


def write_run_meta(args: argparse.Namespace, stage: str) -> None:
    """Aggregate all shared-filesystem worker metadata and log checks."""
    topo = topology(args)
    out_dir = args.run_dir / STAGE_DIRS[stage]
    preemptions = 0
    cudagraph_lines: list[str] = []
    workers: dict[str, dict] = {}
    missing: list[str] = []
    for node_index in range(topo.node_count):
        for local_rank, rank in enumerate(topo.node_range(node_index)):
            log_path = worker_log_path(out_dir, rank, node_index, local_rank)
            text = log_path.read_text(
                encoding="utf-8", errors="replace"
            ) if log_path.exists() else ""
            preemptions += len(re.findall(r"[Pp]reempt", text))
            cudagraph_lines += re.findall(r"cudagraph_mode[^,\n]*", text)[:2]
            meta_path = worker_meta_path(
                out_dir, rank, node_index, local_rank
            )
            if not meta_path.exists():
                missing.append(str(meta_path))
                continue
            workers[rank_label(rank)] = json.loads(
                meta_path.read_text(encoding="utf-8")
            )
    if missing:
        raise SystemExit(
            f"{stage}: missing {len(missing)} worker metadata files: "
            + ", ".join(missing)
        )
    replay_mismatches = sum(
        worker.get("replay_check", {}).get("mismatched_requests", 0)
        for worker in workers.values()
    )
    meta = {
        "schema_version": 2,
        "stage": stage,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "all2all_backend": args.all2all_backend,
        "laser_mode": args.laser_mode,
        "topology": topology_payload(args),
        "sidecar": {
            "implementation": "shared DeepEPStatsLogger (HT and LL)",
            "root": str(out_dir / "ht_sidecar"),
            "node_directories": {
                node_label(node_index, topo.node_range(node_index)): str(
                    _sidecar_dir(
                        out_dir, topo, node_index, args.profile_attempt
                    )
                )
                for node_index in range(topo.node_count)
            },
        },
        "profile_attempt": args.profile_attempt,
        "preemptions": preemptions,
        "replay_mismatched_requests": replay_mismatches,
        "cudagraph_mode_log_lines": cudagraph_lines[:8],
        "workers": workers,
    }
    path = out_dir / "run_meta.json"
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[driver] {stage}: workers={len(workers)}, "
        f"preemption log hits={preemptions}, replay mismatches="
        f"{replay_mismatches} -> {path}"
    )


def run_stage(args: argparse.Namespace, stage: str) -> None:
    topo = topology(args)
    laser = stage in LASER_STAGES
    profile = stage in REPLAY_TOKENS
    forced = stage in REPLAY_TOKENS
    port_offset = STAGE_PORT_OFFSET[stage]
    if not profile and not args.inner:
        args.profile_attempt = None
    if profile and args.inner and not args.profile_attempt:
        raise SystemExit("profiled --inner stages require --profile-attempt")
    if args.inner:
        spawn_workers(
            args,
            stage,
            node_index=args.node_index,
            laser=laser,
            profile=profile,
            forced=forced,
            port_offset=port_offset,
        )
        return

    # Before nsys, never inside it: polling for teardown under an open
    # capture session left nsys profiling an idle process for minutes and it
    # dropped its agent ("Connection to Agent lost"), writing no report.
    if not args.dry_run:
        wait_for_idle_gpus()
    # nsys is flaky under back-to-back sessions: the first profiled stage of
    # a cell sometimes drops its agent ("Connection to Agent lost ... 'End of
    # file'") and finalizes no report, which would otherwise only surface two
    # stages later when the analysis cannot find a trace.
    # wait_for_trace_exports turns that into a TraceFinalizeError; rerun the
    # stage under a fresh attempt id rather than losing the whole cell to it.
    for attempt in range(1, 7):
        if profile:
            timestamp = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y%m%dT%H%M%S.%fZ"
            )
            args.profile_attempt = (
                f"dry-run-{stage}"
                if args.dry_run
                else f"{stage}.{timestamp}.pid{os.getpid()}"
            )
        if not args.dry_run:
            # Probe once on the head (= master) host and hand every node the
            # SAME resolved port; per-node probing could disagree and vLLM's
            # own per-rank port recovery deadlocks the stateless rendezvous.
            args.master_port = usable_master_port(
                args.master_port_base + port_offset
            )
        try:
            if topo.node_count > 1 or (profile and not args.no_nsys):
                launch_nodes(args, stage, profile=profile)
            else:
                spawn_workers(
                    args,
                    stage,
                    node_index=0,
                    laser=laser,
                    profile=profile,
                    forced=forced,
                    port_offset=port_offset,
                )
            break
        except TraceFinalizeError:
            if attempt == 6:
                raise
            print(f"[driver] {stage}: nsys finalized no trace "
                  f"(attempt {attempt}/6); retrying")
            if not args.dry_run:
                wait_for_idle_gpus()
    if not args.dry_run:
        write_run_meta(args, stage)


def find_trace(
    out_dir: Path,
    topo: ProfileTopology,
    node_index: int,
    *,
    allow_missing: bool = False,
) -> Path:
    profile_attempt = _profile_attempt_from_meta(out_dir)
    if allow_missing and profile_attempt is None:
        profile_attempt = f"dry-run-{out_dir.name.replace('_', '-')}"
    stem = _trace_stem(
        out_dir,
        topo,
        node_index,
        profile_attempt,
    )
    sqlite_candidates = sorted(
        stem.parent.glob(f"{stem.name}*.sqlite"),
        key=lambda path: path.stat().st_mtime,
    )
    report_candidates = sorted(
        stem.parent.glob(f"{stem.name}*.nsys-rep"),
        key=lambda path: path.stat().st_mtime,
    )
    candidates = sqlite_candidates or report_candidates
    if not candidates:
        if allow_missing:
            return Path(f"{stem}.sqlite")
        raise SystemExit(f"No Nsight trace found for {stem.name} under {out_dir}")
    if len(candidates) > 1:
        print(
            f"[driver] {stem.name}: found {len(candidates)} reports; "
            f"using newest {candidates[-1].name}"
        )
    return candidates[-1]


def aggregate_paired_results(
    args: argparse.Namespace, node_results: dict[str, dict]
) -> dict:
    """Merge node-local gates/rank pairs without inventing a global clock."""
    topo = topology(args)
    result: dict = {
        "schema_version": 2,
        "analysis_scope": "node-local traces, globally merged rank pairs",
        "topology": topology_payload(args),
        "trim_head": args.analyze_trim_head,
        "trim_tail": args.analyze_trim_tail,
        "cross_node_timebase_shared": topo.node_count == 1,
        "cross_node_timing_note": (
            "Nsight timestamps are comparable within a node only; no "
            "cross-node skew or globally time-aligned critical rank is "
            "reported."
            if topo.node_count > 1
            else "Single node; all ranks share the profiler timebase."
        ),
        "nodes": node_results,
        "gates": {},
        "rank_pairs": {},
    }
    valid = True
    observed_dp_ranks: set[int] = set()
    pairs_with_identity = 0
    node_pair_counts: dict[str, int] = {}
    for label, paired in node_results.items():
        valid = valid and bool(paired.get("valid", False))
        node_pair_counts[label] = len(paired.get("rank_pairs", {}))
        for gate_name, gate in paired.get("gates", {}).items():
            result["gates"][f"{label}/{gate_name}"] = gate
        for pair_name, pair in paired.get("rank_pairs", {}).items():
            merged_pair = dict(pair)
            merged_pair["node"] = label
            merged_pair["a_rank"] = f"{label}/{pair['a_rank']}"
            merged_pair["b_rank"] = f"{label}/{pair['b_rank']}"
            a_dp_rank = pair.get("a_dp_rank")
            b_dp_rank = pair.get("b_dp_rank")
            if a_dp_rank is not None or b_dp_rank is not None:
                pairs_with_identity += 1
            if a_dp_rank is not None and a_dp_rank == b_dp_rank:
                global_rank = int(a_dp_rank)
                observed_dp_ranks.add(global_rank)
                rank_name = rank_label(global_rank)
            else:
                rank_name = pair_name
            result["rank_pairs"][f"{label}/{rank_name}"] = merged_pair
    pair_count_ok = (
        len(result["rank_pairs"]) == topo.dp_size
        and all(
            count == topo.ranks_per_node
            for count in node_pair_counts.values()
        )
        and len(node_pair_counts) == topo.node_count
    )
    result["gates"]["global/rank_pair_count"] = {
        "pass": pair_count_ok,
        "detail": (
            f"expected {topo.ranks_per_node} pairs/node and {topo.dp_size} "
            f"total; observed {node_pair_counts}"
        ),
    }
    if pairs_with_identity == 0 and result["rank_pairs"]:
        # The DeepEP stats sidecar is the only dp-rank identity source, and
        # it is disabled under graph capture (cudaEventQuery would invalidate
        # the capture). Pairing correctness is still enforced positionally by
        # the per-node per_step_tokens_identical and
        # non_moe_kernel_signature_identical gates -- each dp rank replays its
        # own token shard, so a crossed pair cannot match step-by-step. Only
        # the global rank LABELS are unavailable, so this gate turns
        # informational instead of failing every graph-mode cell.
        result["gates"]["global/dp_rank_identity"] = {
            "pass": None,
            "detail": (
                "no sidecar dp-rank info (sidecar disabled under graph "
                "capture); positional pairing verified by the per-node "
                "token-sequence and kernel-signature gates"
            ),
        }
        result["valid"] = valid and pair_count_ok
    else:
        rank_identity_ok = observed_dp_ranks == set(range(topo.dp_size))
        result["gates"]["global/dp_rank_identity"] = {
            "pass": rank_identity_ok,
            "detail": (
                f"expected global DP ranks 0..{topo.dp_size - 1}; observed "
                f"{sorted(observed_dp_ranks)}"
            ),
        }
        result["valid"] = valid and pair_count_ok and rank_identity_ok
    return result


def analysis_sidecar_dir(
    stage_dir: Path,
    topo: ProfileTopology,
    node_index: int,
    *,
    dry_run: bool = False,
) -> Path:
    """Resolve the successful attempt's node sidecar, with legacy fallbacks."""
    attempt = _profile_attempt_from_meta(stage_dir)
    if dry_run and attempt is None:
        attempt = f"dry-run-{stage_dir.name.replace('_', '-')}"
    if attempt:
        candidate = _sidecar_dir(stage_dir, topo, node_index, str(attempt))
        if dry_run or candidate.exists():
            return candidate
    node_dir = _sidecar_dir(stage_dir, topo, node_index)
    if node_dir.exists() and any(node_dir.glob("*.jsonl*")):
        return node_dir
    return stage_dir / "ht_sidecar"


def _merge_step_tables(out_dir: Path, node_labels: list[str]) -> None:
    for arm in ("A", "B"):
        rows: list[dict[str, str]] = []
        fieldnames: list[str] | None = None
        for label in node_labels:
            path = out_dir / label / f"{arm}.steps.csv"
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if fieldnames is None:
                    fieldnames = list(reader.fieldnames or [])
                for row in reader:
                    row["rank"] = f"{label}/{row['rank']}"
                    rows.append(row)
        if not fieldnames:
            raise SystemExit(f"No {arm} per-step columns found under {out_dir}")
        path = out_dir / f"{arm}.steps.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _merge_kernel_maps(out_dir: Path, node_labels: list[str]) -> None:
    for arm in ("A", "B"):
        rules = None
        diagnostics: dict[str, dict] = {}
        observed: dict[tuple, dict] = {}
        for label in node_labels:
            path = out_dir / label / f"{arm}.kernel_map.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            if rules is None:
                rules = payload.get("rules", [])
            diagnostics[label] = payload.get("diagnostics", {})
            for row in payload.get("observed", []):
                key = (
                    row.get("location"),
                    row.get("name"),
                    row.get("coarse"),
                    row.get("group"),
                    row.get("rule_index"),
                )
                if key not in observed:
                    observed[key] = dict(row)
                else:
                    merged = observed[key]
                    merged["count"] = int(merged.get("count", 0)) + int(
                        row.get("count", 0)
                    )
                    merged["total_ms"] = float(
                        merged.get("total_ms", 0.0)
                    ) + float(row.get("total_ms", 0.0))
        rows = sorted(
            observed.values(),
            key=lambda row: -float(row.get("total_ms", 0.0)),
        )
        payload = {
            "rules": rules or [],
            "observed": rows,
            "diagnostics": {"by_node": diagnostics},
            "diagnostics_by_node": diagnostics,
        }
        (out_dir / f"{arm}.kernel_map.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


def merge_node_summaries(
    out_dir: Path, node_labels: list[str], paired: dict
) -> dict:
    reports: list[dict] = []
    ranks: dict[str, dict] = {}
    node_summaries: dict[str, str] = {}
    for label in node_labels:
        path = out_dir / label / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        node_summaries[label] = str(path)
        for report in summary.get("reports", []):
            namespaced = dict(report)
            namespaced["node"] = label
            reports.append(namespaced)
        for rank_tag, classes in summary.get("ranks", {}).items():
            arm, separator, raw_rank = rank_tag.partition("/")
            namespaced_tag = (
                f"{arm}/{label}/{raw_rank}"
                if separator
                else f"{label}/{rank_tag}"
            )
            ranks[namespaced_tag] = classes
    return {
        "schema_version": 2,
        "reports": reports,
        "ranks": ranks,
        "paired": paired,
        "node_summaries": node_summaries,
    }


def run_analysis(args: argparse.Namespace, reverse: bool = False) -> None:
    topo = topology(args)
    suffix = "-r" if reverse else ""
    base_dir = args.run_dir / STAGE_DIRS["replay-base" + suffix]
    laser_dir = args.run_dir / STAGE_DIRS["replay-laser" + suffix]
    out_dir = args.run_dir / (
        "analysis_reversed" if reverse else "analysis"
    )
    node_results: dict[str, dict] = {}
    for node_index in range(topo.node_count):
        ranks = topo.node_range(node_index)
        label = node_label(node_index, ranks)
        node_out = out_dir / label
        base_sidecar = analysis_sidecar_dir(
            base_dir, topo, node_index, dry_run=args.dry_run
        )
        laser_sidecar = analysis_sidecar_dir(
            laser_dir, topo, node_index, dry_run=args.dry_run
        )
        command = [
            sys.executable,
            str(ANALYZER),
            f"A={find_trace(base_dir, topo, node_index, allow_missing=args.dry_run)}",
            f"B={find_trace(laser_dir, topo, node_index, allow_missing=args.dry_run)}",
            "--paired",
            "--skip-legacy",
            "--paired-trim-head",
            str(args.analyze_trim_head),
            "--paired-trim-tail",
            str(args.analyze_trim_tail),
            "--paired-json",
            str(node_out / "paired.json"),
        ]
        # The sidecar is absent under graph capture (disabled while a stream
        # is capturing); the analyzer treats it as optional.
        for arm, sidecar in (("A", base_sidecar), ("B", laser_sidecar)):
            if args.dry_run or sidecar.is_dir():
                command += ["--sidecar", f"{arm}={sidecar}"]
        command += [
            "--run-meta",
            f"A={base_dir / 'run_meta.json'}",
            "--run-meta",
            f"B={laser_dir / 'run_meta.json'}",
            "--intervals-outdir",
            str(node_out),
            "--json-output",
            str(node_out / "summary.json"),
            "--output",
            str(node_out / "summary.txt"),
        ]
        print(f"[driver] analyze {label}: {shlex.join(command)}")
        if args.dry_run:
            continue
        subprocess.run(command, check=True)
        paired_path = node_out / "paired.json"
        node_results[label] = json.loads(
            paired_path.read_text(encoding="utf-8")
        )
    if args.dry_run:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    paired = aggregate_paired_results(args, node_results)
    (out_dir / "paired.json").write_text(
        json.dumps(paired, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    node_labels = list(node_results)
    _merge_step_tables(out_dir, node_labels)
    _merge_kernel_maps(out_dir, node_labels)
    summary = merge_node_summaries(out_dir, node_labels, paired)
    summary["topology"] = topology_payload(args)
    summary["valid"] = paired["valid"]
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"Controlled paired analysis: valid={paired['valid']}",
        f"Topology: {topo.slug}",
        paired["cross_node_timing_note"],
    ]
    for label, node_result in node_results.items():
        lines.append(
            f"{label}: valid={node_result.get('valid', False)}, "
            f"rank_pairs={len(node_result.get('rank_pairs', {}))}"
        )
    (out_dir / "summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"[driver] merged {len(paired['rank_pairs'])} rank pairs across "
        f"{len(node_results)} nodes -> {out_dir / 'paired.json'}"
    )


def main() -> None:
    args = parse_args()
    if args.profile_barrier_timeout_seconds <= 0:
        raise SystemExit("--profile-barrier-timeout-seconds must be positive")
    if args.trace_finalize_timeout_seconds <= 0:
        raise SystemExit("--trace-finalize-timeout-seconds must be positive")
    if (
        args.post_balance_capacity_factor is not None
        and args.post_balance_capacity_factor < 1.0
    ):
        raise SystemExit("--post-balance-capacity-factor must be >= 1.0")
    if args.profile_attempt and not re.fullmatch(
        r"[A-Za-z0-9_.-]+", args.profile_attempt
    ):
        raise SystemExit("--profile-attempt contains unsafe path characters")
    args.run_dir = args.run_dir.resolve()
    topology(args)
    model_config(args)
    if not args.inner:
        write_manifest(args)
    forward = ["record", "replay-base", "replay-laser", "analyze"]
    reverse = [
        "record-laser",
        "replay-base-r",
        "replay-laser-r",
        "analyze-r",
    ]
    if args.stage == "all":
        stages = ["prompts", *forward, *reverse]
    elif args.stage == "forward":
        stages = ["prompts", *forward]
    elif args.stage == "reverse":
        stages = ["prompts", *reverse]
    else:
        stages = [args.stage]
    for stage in stages:
        print(f"\n[driver] ===== stage: {stage} =====")
        if stage == "prompts":
            if args.dry_run:
                print(
                    f"[driver] would write {topology(args).dp_size} prompt "
                    f"shards under {args.run_dir}"
                )
            else:
                build_prompts(args)
        elif stage == "analyze":
            run_analysis(args)
        elif stage == "analyze-r":
            run_analysis(args, reverse=True)
        else:
            run_stage(args, stage)


if __name__ == "__main__":
    main()
