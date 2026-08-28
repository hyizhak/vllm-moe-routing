#!/usr/bin/env python3
"""Per-DP-rank worker for the workload-controlled MoE A/B experiment.

Launched (one process per DP rank) by run_controlled_ab.py, following the
external-DP pattern of examples/offline_inference/data_parallel.py: DP group
membership comes from VLLM_DP_* environment variables set by the driver, and
each rank owns a fixed prompt shard read from the run directory — so the
request -> rank assignment is deterministic by construction.

Stages:
  record  — free-running router; writes every request's emitted token ids to
            tokens.{baseline|laser}.rank{R:03d}.json.
  replay  — the driver sets VLLM_FORCED_TOKENS_PATH to the recording; the
            replay hook in vllm forces emitted tokens, so both routers see
            identical inputs at every step. Verifies emitted == recorded.

The measured window (main batch) is bracketed with torch.cuda.profiler
start/stop so nsys (--capture-range=cudaProfilerApi) captures exactly the
warm, steady phase; warmup requests run before the window.

Determinism knobs (enforced here, logged to worker_meta):
  temperature=0, fixed seed, ignore_eos=True with fixed max_tokens,
  prefix caching off, fixed max_num_seqs, all prompts submitted upfront in
  file order. Graph capture is a flag (--cudagraphs): eager keeps every kernel
  host-launched, which is what per-kernel nsys attribution was built around,
  but DeepEP low-latency is a graph-capture decode path and measuring it eager
  charges it a host launch per kernel per step -- inflating step wall and
  shrinking comm's share of it. The driver picks per backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.controlled_profile_common import (  # noqa: E402
    prompt_path,
    rank_label,
    tokens_path,
    uses_batched_dp_moe,
    worker_meta_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--local-rank", type=int, required=True)
    parser.add_argument("--node-index", type=int, required=True)
    parser.add_argument("--dp-size", type=int, default=2)
    parser.add_argument("--ranks-per-node", type=int, required=True)
    parser.add_argument("--master-ip", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--stage", choices=("record", "replay"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Stage directory for this run's outputs.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--recording-label",
        "--tokens-name",
        dest="recording_label",
        default="baseline",
        help="Stable label used in tokens.{label}.rankNNN.json.",
    )
    parser.add_argument("--laser-config-json", default=None,
                        help="JSON for additional_config['laser_configs']; "
                        "absent = baseline top-k router.")
    parser.add_argument("--grouped-topk", default=None,
                        help="Impose grouped top-k on this arm via "
                             "VLLM_DEEPSEEK_GROUPED_TOPK "
                             "('<n_group>,<topk_group>').")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--warmup-max-tokens", type=int, default=8)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=32,
        help=(
            "Batch size. Under a batched-all2all backend this one flag also "
            "sets max_num_batched_tokens and VLLM_MOE_DP_CHUNK_SIZE, which "
            "vllm#39107 makes the same number."
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cudagraphs", action="store_true",
                        help="capture CUDA graphs instead of running eager")
    parser.add_argument("--profile", action="store_true",
                        help="Bracket the main batch with cudaProfiler "
                        "start/stop for the nsys capture range.")
    parser.add_argument("--profile-attempt", default=None)
    parser.add_argument(
        "--profile-barrier-timeout-seconds", type=float, default=7200.0
    )
    parser.add_argument("--all2all-backend",
                        default="deepep_low_latency",
                        choices=("deepep_high_throughput",
                                 "deepep_low_latency"),
                        help="DeepEP all2all kernel family. Both emit the "
                        "same stats sidecar.")
    parser.add_argument("--enable-eplb", action="store_true",
                        help="Enable vLLM EPLB: LPT placement + hottest-expert "
                        "replication (num_redundant_experts).")
    parser.add_argument("--num-redundant-experts", type=int, default=0,
                        help="EPLB redundant physical experts (the hottest get "
                        "replicated). top-1/8: deepseek 8, qwen 16, mixtral 2.")
    parser.add_argument("--eplb-window-size", type=int, default=1000,
                        help="EPLB load-measurement sliding window (steps).")
    parser.add_argument("--eplb-step-interval", type=int, default=1_000_000_000,
                        help="Steps between EPLB rearranges. Huge default = "
                        "freeze after the initial placement, required so the "
                        "forced-token replay stays step-identical.")
    return parser.parse_args()


def _write_barrier(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    temporary.replace(path)


def _wait_for_barrier(
    directory: Path,
    pattern: str,
    expected: int,
    timeout_seconds: float,
    description: str,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        count = len(list(directory.glob(pattern)))
        if count >= expected:
            return
        time.sleep(0.2)
    count = len(list(directory.glob(pattern)))
    raise TimeoutError(
        f"Timed out waiting for {description}: {count}/{expected} markers "
        f"matching {directory / pattern}"
    )


def main() -> int:
    args = parse_args()

    # vllm-project/vllm#39107's design: under a batched-all2all backend the MoE
    # dispatch quantum *is* the scheduler's per-step token budget. Upstream got
    # that by deleting VLLM_MOE_DP_CHUNK_SIZE and sourcing the size from
    # max_num_batched_tokens. This tree still carries the env var, so the three
    # numbers can drift apart -- and they did: the scheduler default added in
    # 67f93cab pins max_num_batched_tokens to 256 while the sweep varies
    # max_num_seqs per cell. Drive all three from --max-num-seqs, the one flag
    # the sweep already sets (bs256 / bs512 / bs1024).
    ll_token_budget: int | None = None
    if uses_batched_dp_moe(args.all2all_backend, args.dp_size):
        ll_token_budget = args.max_num_seqs
        # Must precede the vllm import: envs.VLLM_MOE_DP_CHUNK_SIZE is read at
        # class-definition time by FusedMoEConfig.max_num_tokens.
        os.environ["VLLM_MOE_DP_CHUNK_SIZE"] = str(ll_token_budget)
        # The NVSHMEM queue has to hold the whole dispatch, and gpu_worker.py
        # asserts it outright:
        #   assert nvshmem_qp_depth >= (num_max_dispatch_tokens_per_rank+1)*2
        # NVSHMEM_QP_DEPTH defaults to 1024, so a 512-token quantum needs 1026
        # and dies during determine_available_memory() -- the first batch size
        # large enough to break, since 256 only needs 514. Derive it from the
        # same budget rather than leaving it to the caller's environment, and
        # never lower a larger value someone set deliberately.
        required_qp_depth = (ll_token_budget + 1) * 2
        os.environ["NVSHMEM_QP_DEPTH"] = str(
            max(required_qp_depth, int(os.environ.get("NVSHMEM_QP_DEPTH", 0)))
        )

    # DP group membership must be in the environment before vllm is imported.
    os.environ["VLLM_DP_RANK"] = str(args.rank)
    os.environ["VLLM_DP_RANK_LOCAL"] = str(args.local_rank)
    os.environ["VLLM_DP_SIZE"] = str(args.dp_size)
    os.environ["VLLM_DP_MASTER_IP"] = args.master_ip
    os.environ["VLLM_DP_MASTER_PORT"] = str(args.master_port)
    if args.grouped_topk:
        # Variant-arm routing rule; must be set before the engine builds
        # the model.
        os.environ["VLLM_DEEPSEEK_GROUPED_TOPK"] = args.grouped_topk

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    prompts_path = prompt_path(args.run_dir, args.rank)
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    warmup_prompts: list[str] = prompts["warmup"]
    main_prompts: list[str] = prompts["main"]
    prompts_sha = hashlib.sha256(
        prompts_path.read_bytes()
    ).hexdigest()

    engine_kwargs: dict = dict(
        model=args.model_path,
        trust_remote_code=True,
        enable_expert_parallel=True,
        all2all_backend=args.all2all_backend,
        enforce_eager=not args.cudagraphs,
        enable_prefix_caching=False,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    if args.enable_eplb:
        # Pass the FLAT EngineArgs fields, not eplb_config={...}. The deprecated
        # flat fields default to 0/values (not None) and are unconditionally
        # forwarded onto eplb_config at arg_utils.py:1616-1623, so an
        # eplb_config dict is silently clobbered back to num_redundant=0. A huge
        # step_interval freezes placement after the initial arrangement so the
        # forced-token replay stays step-identical; small values let it
        # rearrange from measured load (validation only).
        engine_kwargs["enable_eplb"] = True
        engine_kwargs["num_redundant_experts"] = args.num_redundant_experts
        engine_kwargs["eplb_window_size"] = args.eplb_window_size
        engine_kwargs["eplb_step_interval"] = args.eplb_step_interval
        engine_kwargs["eplb_log_balancedness"] = True
    if ll_token_budget is not None:
        engine_kwargs["max_num_batched_tokens"] = ll_token_budget
    if args.laser_config_json:
        laser_configs = json.loads(args.laser_config_json)
        engine_kwargs["additional_config"] = {"laser_configs": laser_configs}
        # Routing-stats sidecar (graph-safe, from the FINAL topk_ids): the
        # per-interval remote fraction is the ground truth for whether the
        # comm arm actually routed with locality. Off by default -- it adds
        # small per-call counter kernels to the LASER arm only, which the
        # paired timing must not carry; enable for verification runs.
        stats_dir = os.environ.get("VLLM_LASER_STATS_DIR")
        if stats_dir:
            laser_configs["log_routing_stats"] = True
            engine_kwargs["additional_config"]["laser_stats_log"] = {
                "path": str(Path(stats_dir) / "stats.jsonl"),
                "interval_steps": 1,
            }

    llm = LLM(**engine_kwargs)

    greedy = dict(temperature=0.0, ignore_eos=True)
    warmup_params = SamplingParams(max_tokens=args.warmup_max_tokens, **greedy)
    main_params = SamplingParams(max_tokens=args.max_tokens, **greedy)

    worker_tag = (
        f"{rank_label(args.rank)}/node{args.node_index:02d}/"
        f"local{args.local_rank:02d}"
    )
    print(f"[worker {worker_tag}] warmup: {len(warmup_prompts)} prompts",
          flush=True)
    warmup_outputs = llm.generate(warmup_prompts, warmup_params)

    print(f"[worker {worker_tag}] main: {len(main_prompts)} prompts "
          f"(profile={args.profile})", flush=True)
    if args.profile:
        if not args.profile_attempt:
            raise ValueError("--profile requires --profile-attempt")
        if args.dp_size % args.ranks_per_node != 0:
            raise ValueError("dp-size must be divisible by ranks-per-node")
        node_count = args.dp_size // args.ranks_per_node
        barrier_dir = (
            args.out_dir / ".profile_barriers" / args.profile_attempt
        )
        barrier_payload = {
            "rank": args.rank,
            "local_rank": args.local_rank,
            "node_index": args.node_index,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "time": time.time(),
        }
        _write_barrier(
            barrier_dir / f"warmup-ready.{rank_label(args.rank)}.json",
            barrier_payload,
        )
        _wait_for_barrier(
            barrier_dir,
            "warmup-ready.rank*.json",
            args.dp_size,
            args.profile_barrier_timeout_seconds,
            "all global ranks to finish warmup",
        )
        if args.local_rank == 0:
            # Exactly one CUDA-profiler range controls each node-local nsys
            # process. The nsys root traces this worker and all sibling
            # descendants launched by the same node wrapper.
            llm.start_profile()
            _write_barrier(
                barrier_dir / f"capture-started.node{args.node_index:02d}.json",
                barrier_payload,
            )
        _wait_for_barrier(
            barrier_dir,
            "capture-started.node*.json",
            node_count,
            args.profile_barrier_timeout_seconds,
            "one active capture on every node",
        )
    main_outputs = llm.generate(main_prompts, main_params)
    if args.profile:
        _write_barrier(
            barrier_dir / f"main-done.{rank_label(args.rank)}.json",
            barrier_payload,
        )
        _wait_for_barrier(
            barrier_dir,
            "main-done.rank*.json",
            args.dp_size,
            args.profile_barrier_timeout_seconds,
            "all global ranks to finish the measured batch",
        )
        if args.local_rank == 0:
            llm.stop_profile()
            _write_barrier(
                barrier_dir / f"capture-stopped.node{args.node_index:02d}.json",
                barrier_payload,
            )
        _wait_for_barrier(
            barrier_dir,
            "capture-stopped.node*.json",
            node_count,
            args.profile_barrier_timeout_seconds,
            "every node-local capture to stop",
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    recorded: dict[str, list[int]] = {}
    for output in (*warmup_outputs, *main_outputs):
        recorded[output.request_id] = list(output.outputs[0].token_ids)

    if args.stage == "record":
        payload = {
            "version": 2,
            "model": args.model_path,
            "dp_rank": args.rank,
            "local_dp_rank": args.local_rank,
            "node_index": args.node_index,
            "prompts_sha256": prompts_sha,
            "requests": recorded,
        }
        out = tokens_path(args.run_dir, args.recording_label, args.rank)
        out.write_text(json.dumps(payload), encoding="utf-8")
        print(f"[worker {worker_tag}] recorded {len(recorded)} requests -> {out}",
              flush=True)
        check = {"stage": "record", "mismatched_requests": 0}
    else:
        reference_path = Path(os.environ["VLLM_FORCED_TOKENS_PATH"])
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if reference.get("prompts_sha256") not in (None, prompts_sha):
            print(f"[worker {worker_tag}] FATAL: prompt file hash differs from "
                  "the recording run", flush=True)
            return 2
        mismatches = 0
        lengths = 0
        for request_id, tokens in reference["requests"].items():
            got = recorded.get(request_id)
            if got is None or list(map(int, got)) != list(map(int, tokens)):
                mismatches += 1
                if got is not None and len(got) != len(tokens):
                    lengths += 1
        check = {
            "stage": "replay",
            "reference": str(reference_path),
            "reference_requests": len(reference["requests"]),
            "mismatched_requests": mismatches,
            "length_mismatches": lengths,
        }
        print(f"[worker {worker_tag}] replay fidelity: "
              f"{mismatches} mismatched requests "
              f"of {len(reference['requests'])}", flush=True)

    # Engine/config snapshot for the determinism checklist.
    meta: dict = {
        "rank": args.rank,
        "local_rank": args.local_rank,
        "node_index": args.node_index,
        "hostname": socket.gethostname(),
        "stage": args.stage,
        "vllm_version": getattr(vllm, "__version__", "?"),
        "torch_version": torch.__version__,
        "model": args.model_path,
        "laser": bool(args.laser_config_json),
        "laser_config": (
            json.loads(args.laser_config_json)
            if args.laser_config_json
            else None
        ),
        "prompts_sha256": prompts_sha,
        "sampling": {
            "temperature": 0.0,
            "ignore_eos": True,
            "max_tokens": args.max_tokens,
            "warmup_max_tokens": args.warmup_max_tokens,
            "seed": args.seed,
        },
        "engine": {
            "enforce_eager": not args.cudagraphs,
            "enable_prefix_caching": False,
            "max_num_seqs": args.max_num_seqs,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "all2all_backend": args.all2all_backend,
            "dp_size": args.dp_size,
            # None under a non-batched backend, where the scheduler keeps its
            # usage-context default and the env var is irrelevant.
            "max_num_batched_tokens": ll_token_budget,
            "nvshmem_qp_depth": (
                int(os.environ["NVSHMEM_QP_DEPTH"])
                if ll_token_budget is not None
                else None
            ),
            "moe_dp_chunk_size": (
                int(os.environ["VLLM_MOE_DP_CHUNK_SIZE"])
                if ll_token_budget is not None
                else None
            ),
        },
        "replay_check": check,
        "profile_coordination": {
            "enabled": args.profile,
            "attempt": args.profile_attempt,
            "leader": args.profile and args.local_rank == 0,
            "barrier_timeout_seconds": args.profile_barrier_timeout_seconds,
        },
        "n_warmup": len(warmup_prompts),
        "n_main": len(main_prompts),
    }
    try:
        vcfg = llm.llm_engine.vllm_config
        meta["resolved"] = {
            "cudagraph_mode": str(vcfg.compilation_config.cudagraph_mode),
            "data_parallel_size": vcfg.parallel_config.data_parallel_size,
            "enable_expert_parallel": (
                vcfg.parallel_config.enable_expert_parallel
            ),
            "all2all_backend": str(
                getattr(vcfg.parallel_config, "all2all_backend", "?")
            ),
            "max_num_batched_tokens": (
                vcfg.scheduler_config.max_num_batched_tokens
            ),
        }
    except Exception as exc:  # engine internals moved; not fatal
        meta["resolved"] = {"error": repr(exc)}

    meta_path = worker_meta_path(
        args.out_dir, args.rank, args.node_index, args.local_rank
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[worker {worker_tag}] meta -> {meta_path}", flush=True)

    # Let the EngineCore children exit before this process does. Tearing the
    # interpreter down immediately can kill them mid-flush, and under nsys a
    # process dying without the agent handshake drops the whole session
    # ("Connection to Agent lost ... 'End of file'") -- the workers verify
    # clean but no trace is ever finalized.
    import gc
    del llm
    gc.collect()
    time.sleep(8.0)
    return 0 if check["mismatched_requests"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
