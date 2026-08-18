#!/usr/bin/env python3
"""Workload-controlled MoE comm/compute A/B experiment driver.

Produces step-identical nsys traces — baseline top-k router vs. LASER
comm-only router — under forced-token replay (VLLM_FORCED_TOKENS_PATH), then
runs the paired interval analysis. By default (--stage all) the experiment
is SYMMETRIC: it is run in both directions, once replaying tokens recorded
by the baseline router and once replaying tokens recorded by LASER, so no
conclusion rests on whose token distribution was replayed. Stages:

  prompts        build deterministic per-rank prompt shards (--dataset)
  record         baseline free-running run; records emitted token ids
  replay-base    baseline under baseline tokens, nsys-profiled  (A)
  replay-laser   LASER under baseline tokens, nsys-profiled     (B)
  analyze        paired interval analysis with validity gates -> analysis/
  record-laser   LASER free-running run; records its token ids
  replay-base-r  baseline under LASER tokens, nsys-profiled     (A, reversed)
  replay-laser-r LASER under LASER tokens, nsys-profiled        (B, reversed)
  analyze-r      paired analysis of the reversed pair -> analysis_reversed/
  forward / reverse  one direction only
  all            both directions (the default; keep it symmetric)

Both measurement runs replay the SAME recorded tokens with identical engine
config, so per-step inputs, batch composition, and sequence lengths are
identical; only expert routing differs. Both pay identical replay overhead.

Design notes (rejected alternatives, for the record): a synthetic decode
driver with arbitrary token ids would give the same control but unrealistic
routing input distributions — acceptable fallback only if the replay hook
proved intrusive (it adds one masked GPU gather per step). Replaying
recorded *routing decisions* would control the wrong variable: each router
must make its own choices — that IS the treatment.

Example:
  python run_controlled_ab.py --run-dir controlled-ab/deepseek-gsm8k --stage all
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import socket
import time
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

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

# Match the sweep harness (run_m_sweep.wrap_with_nsys) so traces are
# comparable with the existing pipeline.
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
    "--capture-range-end=repeat",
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
# Which router records / which recording each stage replays.
RECORD_STAGES = {"record": "recorded_tokens", "record-laser": "recorded_tokens_laser"}
REPLAY_TOKENS = {
    "replay-base": "recorded_tokens",
    "replay-laser": "recorded_tokens",
    "replay-base-r": "recorded_tokens_laser",
    "replay-laser-r": "recorded_tokens_laser",
}
LASER_STAGES = {"record-laser", "replay-laser", "replay-laser-r"}
STAGE_PORT_OFFSET = {
    "record": 0, "replay-base": 1, "replay-laser": 2,
    "record-laser": 3, "replay-base-r": 4, "replay-laser-r": 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("prompts", "record", "replay-base", "replay-laser",
                 "analyze", "record-laser", "replay-base-r", "replay-laser-r",
                 "analyze-r", "forward", "reverse", "all"),
        default="all",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek",
                        help="Key into MODEL_ROUTING_CONFIGS.")
    parser.add_argument("--dataset", choices=tuple(DATASET_CHOICES),
                        default="gsm8k",
                        help="Prompt source. gsm8k/humaneval are the original "
                        "profiling datasets; arc_easy/arc_challenge/mmlu are "
                        "multiple-choice and use the shared MCQ formatter.")
    parser.add_argument("--dp-size", type=int, default=2)
    parser.add_argument("--prompts-per-rank", type=int, default=32)
    parser.add_argument("--warmup-per-rank", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--laser-max-candidates", type=int, default=None)
    parser.add_argument("--laser-m-choices", type=int, default=None,
                        help="Default: LAST entry of the model's "
                        "candidate_m_values -- the widest/saturated pool "
                        "(deepseek, qwen -> 22; mixtral -> 5).")
    parser.add_argument("--t-fix", type=float, default=None)
    parser.add_argument("--all2all-backend",
                        default="deepep_high_throughput",
                        choices=("deepep_high_throughput",
                                 "deepep_low_latency"),
                        help="DeepEP all2all kernel family (LL for the "
                        "low-latency machines; both emit the sidecar).")
    parser.add_argument(
        "--cudagraphs", choices=("auto", "on", "off"), default="auto",
        help="auto: graphs on the low-latency backend, eager elsewhere. "
             "LL is a graph-capture decode path, so measuring it eager "
             "inflates step wall; HT keeps eager, which is what its "
             "per-kernel attribution was validated against.",
    )
    parser.add_argument("--master-port-base", type=int, default=13245)
    parser.add_argument("--no-nsys", action="store_true",
                        help="Run measurement stages without nsys (debug).")
    parser.add_argument("--post-balance-capacity-factor", type=float, default=None,
                        help="Capacity multiple of mean rank load above which "
                        "a rank sheds (default 1.1 in LaserConfig; must be "
                        ">= 1.0). Lower = more aggressive rebalancing, at the "
                        "cost of displacing more tokens off their top-scoring "
                        "expert. Only meaningful with --laser-variant pb-only.")
    parser.add_argument("--laser-variant", default="comm-only",
                        choices=("comm-only", "comm-tail", "pb-only"),
                        help="LASER arm for the replay_laser stages: the "
                        "comm/locality-aware assignment (default), comm-tail "
                        "(comm_tail_only -- comm-aware routing that only "
                        "reroutes the top-k tail, pinning the strongest slots "
                        "and widening the pool), or post_balance_only ('plain "
                        "top-k, then rebalance'). pb-only carries no comm "
                        "term, so the server rejects enable_locality for it; "
                        "build_server_laser_config omits it.")
    parser.add_argument("--analyze-trim-head", type=int, default=0,
                        help="--paired-trim-head passed to the analyzer "
                        "(racy chunked-prefill flight at large batch).")
    parser.add_argument("--analyze-trim-tail", type=int, default=0,
                        help="--paired-trim-tail passed to the analyzer.")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def model_config(args: argparse.Namespace) -> dict:
    cfg = MODEL_ROUTING_CONFIGS.get(args.model)
    if cfg is None:
        raise SystemExit(f"Unknown model key {args.model!r}; choose from "
                         f"{sorted(MODEL_ROUTING_CONFIGS)}")
    return cfg


def laser_config_json(args: argparse.Namespace) -> str:
    cfg = model_config(args)
    common = cfg["laser_common_params"]
    stage_params = cfg["laser_stage_params"]["early"]
    variant = getattr(args, "laser_variant", "comm-only")
    pb_only = variant == "pb-only"
    laser = build_server_laser_config(
        max_candidates=args.laser_max_candidates or common["max_candidates"],
        m_choices=args.laser_m_choices or cfg["candidate_m_values"][-1],
        epsilon_high=stage_params.get("epsilon_high", 1.0),
        t_fix=args.t_fix if args.t_fix is not None
        else stage_params.get("t_fix", 0.3),
        mode="comm-tail" if variant == "comm-tail" else "comm-only",
        chunk_size=common.get("chunk_size"),
        post_balance_only=pb_only,
        post_balance_capacity_factor=getattr(
            args, "post_balance_capacity_factor", None),
    )
    return json.dumps(laser)


def build_prompts(args: argparse.Namespace) -> None:
    """Deterministic per-rank prompt shards from a cached dataset."""
    from datasets import load_dataset

    per_rank = args.warmup_per_rank + args.prompts_per_rank
    needed = per_rank * args.dp_size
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
        # HumanEval has only 164 prompts; cycle deterministically for large
        # batches (prefix caching is off, so repeats still do full work).
        print(f"[driver] dataset has {len(texts)} prompts < {needed}; cycling")
        texts = [texts[i % len(texts)] for i in range(needed)]
    else:
        texts = texts[:needed]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for rank in range(args.dp_size):
        shard = texts[rank * per_rank:(rank + 1) * per_rank]
        payload = {
            "warmup": shard[:args.warmup_per_rank],
            "main": shard[args.warmup_per_rank:],
        }
        path = args.run_dir / f"prompts.rank{rank}.json"
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"[driver] wrote {path} "
              f"({len(payload['warmup'])} warmup, {len(payload['main'])} main)")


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
    laser: bool,
    profile: bool,
    forced: bool,
    port_offset: int,
) -> list[Path]:
    out_dir = args.run_dir / STAGE_DIRS[stage]
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = model_config(args)
    worker_stage = "record" if stage in RECORD_STAGES else "replay"
    master_port = usable_master_port(args.master_port_base + port_offset)

    processes = []
    log_paths = []
    for rank in range(args.dp_size):
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        # EngineCore must be spawned (fork+exec), not forked: nsys does not
        # trace fork-without-exec children, so a forked EngineCore renders
        # the whole capture empty. (vllm serve gets spawn implicitly because
        # its API server initializes CUDA first.)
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
                env["VLLM_DEEPEP_HT_STATS_DIR"] = str(out_dir / "ht_sidecar")
        if forced:
            env["VLLM_FORCED_TOKENS_PATH"] = str(
                args.run_dir / f"{REPLAY_TOKENS[stage]}.rank{rank}.json"
            )
        command = [
            sys.executable, str(WORKER),
            "--rank", str(rank),
            "--dp-size", str(args.dp_size),
            "--master-port", str(master_port),
            "--stage", worker_stage,
            "--run-dir", str(args.run_dir),
            "--out-dir", str(out_dir),
            "--model-path", cfg["model_path"],
            "--max-tokens", str(args.max_tokens),
            "--max-num-seqs", str(args.max_num_seqs),
            "--all2all-backend", args.all2all_backend,
        ]
        if graphs_enabled(args):
            command.append("--cudagraphs")
        if stage in RECORD_STAGES:
            command += ["--tokens-name", RECORD_STAGES[stage]]
        if laser:
            command += ["--laser-config-json", laser_config_json(args)]
        if profile:
            command.append("--profile")
        log_path = out_dir / f"worker{rank}.log"
        log_paths.append(log_path)
        log = log_path.open("w", encoding="utf-8")
        print(f"[driver] rank {rank}: {shlex.join(command[:6])} ... "
              f"-> {log_path}")
        processes.append((subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        ), log))

    failures = 0
    for rank, (process, log) in enumerate(processes):
        rc = process.wait()
        log.close()
        if rc != 0:
            failures += 1
            print(f"[driver] rank {rank} exited rc={rc}; tail of log:")
            print("\n".join(
                log_paths[rank].read_text(encoding="utf-8").splitlines()[-25:]
            ))
    if failures:
        raise SystemExit(f"{stage}: {failures} worker(s) failed")
    return log_paths


def write_run_meta(args: argparse.Namespace, stage: str,
                   log_paths: list[Path]) -> None:
    """Determinism checklist: aggregate worker metadata + log scans."""
    out_dir = args.run_dir / STAGE_DIRS[stage]
    preemptions = 0
    cudagraph_lines: list[str] = []
    for path in log_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        preemptions += len(re.findall(r"[Pp]reempt", text))
        cudagraph_lines += re.findall(r"cudagraph_mode[^,\n]*", text)[:2]
    workers = {}
    for rank in range(args.dp_size):
        meta_path = out_dir / f"worker_meta.rank{rank}.json"
        if meta_path.exists():
            workers[rank] = json.loads(meta_path.read_text(encoding="utf-8"))
    replay_mismatches = sum(
        w.get("replay_check", {}).get("mismatched_requests", 0)
        for w in workers.values()
    )
    meta = {
        "stage": stage,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "preemptions": preemptions,
        "replay_mismatched_requests": replay_mismatches,
        "cudagraph_mode_log_lines": cudagraph_lines[:4],
        "workers": workers,
    }
    path = out_dir / "run_meta.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[driver] {stage}: preemption log hits={preemptions}, "
          f"replay mismatches={replay_mismatches} -> {path}")


def run_stage(args: argparse.Namespace, stage: str) -> None:
    laser = stage in LASER_STAGES
    profile = stage in REPLAY_TOKENS
    forced = stage in REPLAY_TOKENS
    # Before nsys, never inside it: polling for teardown under an open
    # capture session left nsys profiling an idle process for minutes and it
    # dropped its agent ("Connection to Agent lost"), writing no report.
    if not args.inner:
        wait_for_idle_gpus()
    if profile and not args.no_nsys and not args.inner:
        # Re-exec this stage under one nsys session so both DP worker
        # processes share a timebase (required for cross-rank skew).
        out_dir = args.run_dir / STAGE_DIRS[stage]
        out_dir.mkdir(parents=True, exist_ok=True)
        command = [
            *NSYS_ARGS,
            f"--output={out_dir / 'trace'}",
            sys.executable, str(Path(__file__).resolve()),
            "--stage", stage,
            "--run-dir", str(args.run_dir),
            "--model", args.model,
            "--dataset", args.dataset,
            "--dp-size", str(args.dp_size),
            "--prompts-per-rank", str(args.prompts_per_rank),
            "--warmup-per-rank", str(args.warmup_per_rank),
            "--max-tokens", str(args.max_tokens),
            "--max-num-seqs", str(args.max_num_seqs),
            "--master-port-base", str(args.master_port_base),
            "--all2all-backend", args.all2all_backend,
            "--inner",
        ]
        if args.laser_max_candidates:
            command += ["--laser-max-candidates", str(args.laser_max_candidates)]
        if args.laser_m_choices:
            command += ["--laser-m-choices", str(args.laser_m_choices)]
        if args.t_fix is not None:
            command += ["--t-fix", str(args.t_fix)]
        # Anything that changes the routing rule has to survive the re-exec.
        # --laser-variant did not, so profiled replays silently ran the default
        # comm-only arm while the un-wrapped record stage ran the real one.
        command += ["--laser-variant", args.laser_variant,
                    "--cudagraphs", args.cudagraphs]
        if args.post_balance_capacity_factor is not None:
            command += ["--post-balance-capacity-factor",
                        str(args.post_balance_capacity_factor)]
        print(f"[driver] nsys wrap: {shlex.join(command[:3])} ...")
        # nsys is flaky under back-to-back sessions here: the first profiled
        # stage of a cell sometimes drops its agent ("Connection to Agent lost
        # ... 'End of file'") and writes no report at all, which only surfaces
        # two stages later when the analysis cannot find a trace. Verify the
        # stage produced one rather than losing the whole cell to it.
        for attempt in range(1, 7):
            subprocess.run(command, check=True)
            try:
                find_trace(out_dir)
                return
            except SystemExit:
                if attempt == 6:
                    raise
                print(f"[driver] {stage}: nsys wrote no trace "
                      f"(attempt {attempt}/6); retrying")
                wait_for_idle_gpus()
        return
    port_offset = STAGE_PORT_OFFSET[stage]
    logs = spawn_workers(
        args, stage, laser=laser, profile=profile, forced=forced,
        port_offset=port_offset,
    )
    write_run_meta(args, stage, logs)


def find_trace(out_dir: Path) -> Path:
    candidates = sorted(out_dir.glob("trace*.sqlite")) or sorted(
        out_dir.glob("trace*.nsys-rep")
    )
    if not candidates:
        raise SystemExit(f"No nsys trace found under {out_dir}")
    return candidates[-1]


def run_analysis(args: argparse.Namespace, reverse: bool = False) -> None:
    suffix = "-r" if reverse else ""
    base_dir = args.run_dir / STAGE_DIRS["replay-base" + suffix]
    laser_dir = args.run_dir / STAGE_DIRS["replay-laser" + suffix]
    out_dir = args.run_dir / ("analysis_reversed" if reverse else "analysis")
    command = [
        sys.executable, str(ANALYZER),
        f"A={find_trace(base_dir)}",
        f"B={find_trace(laser_dir)}",
        "--paired",
        # Interval engine only: legacy span parity vs nsys-stats is
        # established (bit-exact) and the legacy pass costs minutes per
        # analysis at sweep scale.
        "--skip-legacy",
        "--paired-trim-head", str(args.analyze_trim_head),
        "--paired-trim-tail", str(args.analyze_trim_tail),
        "--paired-json", str(out_dir / "paired.json"),
    ]
    # Absent under graph capture; the analyzer treats it as optional.
    for label, d in (("A", base_dir), ("B", laser_dir)):
        if (d / "ht_sidecar").is_dir():
            command += ["--sidecar", f"{label}={d / 'ht_sidecar'}"]
    command += [
        "--run-meta", f"A={base_dir / 'run_meta.json'}",
        "--run-meta", f"B={laser_dir / 'run_meta.json'}",
        "--intervals-outdir", str(out_dir),
        "--json-output", str(out_dir / "summary.json"),
        "--output", str(out_dir / "summary.txt"),
    ]
    print(f"[driver] analyze: {shlex.join(command)}")
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    args.run_dir = args.run_dir.resolve()
    forward = ["record", "replay-base", "replay-laser", "analyze"]
    reverse = ["record-laser", "replay-base-r", "replay-laser-r", "analyze-r"]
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
            build_prompts(args)
        elif stage == "analyze":
            run_analysis(args)
        elif stage == "analyze-r":
            run_analysis(args, reverse=True)
        else:
            run_stage(args, stage)


if __name__ == "__main__":
    main()
