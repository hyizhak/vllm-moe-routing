"""Naming and topology helpers for controlled multi-node profiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ProfileTopology:
    """Homogeneous data-parallel placement across profiling nodes."""

    node_count: int
    ranks_per_node: int
    dp_size: int
    master_address: str
    worker_launch_prefixes: tuple[str, ...]

    def node_range(self, node_index: int) -> range:
        start = node_index * self.ranks_per_node
        return range(start, start + self.ranks_per_node)

    @property
    def slug(self) -> str:
        return (
            f"n{self.node_count}x{self.ranks_per_node}-dp{self.dp_size}"
        )


def resolve_topology(
    *,
    dp_size: int | None,
    ranks_per_node: int | None,
    master_address: str | None,
    worker_launch_prefixes: Sequence[str] | None,
    single_node_default: int = 2,
) -> ProfileTopology:
    """Validate and resolve a homogeneous local-head + remote-worker layout."""
    prefixes = tuple(worker_launch_prefixes or ())
    node_count = 1 + len(prefixes)
    if ranks_per_node is None:
        if node_count > 1:
            raise ValueError(
                "--data-parallel-size-local is required when "
                "--dp-worker-launch-prefix is used"
            )
        ranks_per_node = dp_size or single_node_default
    if ranks_per_node < 1:
        raise ValueError("--data-parallel-size-local must be positive")

    expected_dp_size = node_count * ranks_per_node
    if dp_size is None:
        dp_size = expected_dp_size
    elif dp_size != expected_dp_size:
        raise ValueError(
            f"--dp-size ({dp_size}) must equal nodes ({node_count}) x "
            f"--data-parallel-size-local ({ranks_per_node}) = "
            f"{expected_dp_size}"
        )
    if node_count > 1 and not master_address:
        raise ValueError(
            "--data-parallel-address is required for a multi-node profile"
        )
    return ProfileTopology(
        node_count=node_count,
        ranks_per_node=ranks_per_node,
        dp_size=dp_size,
        master_address=master_address or "127.0.0.1",
        worker_launch_prefixes=prefixes,
    )


def rank_label(rank: int) -> str:
    return f"rank{rank:03d}"


def node_label(node_index: int, ranks: range) -> str:
    return (
        f"node{node_index:02d}-"
        f"ranks{ranks.start:03d}-{ranks.stop - 1:03d}"
    )


def prompt_path(run_dir: Path, rank: int) -> Path:
    return run_dir / f"prompts.{rank_label(rank)}.json"


def tokens_path(run_dir: Path, recording: str, rank: int) -> Path:
    return run_dir / f"tokens.{recording}.{rank_label(rank)}.json"


def worker_stem(rank: int, node_index: int, local_rank: int) -> str:
    return (
        f"worker.{rank_label(rank)}.node{node_index:02d}."
        f"local{local_rank:02d}"
    )


def worker_log_path(
    out_dir: Path, rank: int, node_index: int, local_rank: int
) -> Path:
    return out_dir / f"{worker_stem(rank, node_index, local_rank)}.log"


def worker_meta_path(
    out_dir: Path, rank: int, node_index: int, local_rank: int
) -> Path:
    return out_dir / f"{worker_stem(rank, node_index, local_rank)}.meta.json"


def backend_slug(all2all_backend: str) -> str:
    names = {
        "deepep_high_throughput": "deepep-ht",
        "deepep_low_latency": "deepep-ll",
    }
    return names.get(all2all_backend, all2all_backend.replace("_", "-"))


def router_mode_slug(laser_mode: str) -> str:
    """Stable artifact-name component for a controlled LASER objective."""
    names = {
        "post-balance-only": "load",
        "comm-only": "comm",
    }
    try:
        return names[laser_mode]
    except KeyError as exc:
        raise ValueError(
            f"unsupported controlled profiling mode {laser_mode!r}; "
            f"choose from {sorted(names)}"
        ) from exc


# Backends whose MoE dispatch/combine move a fixed quantum of tokens per launch
# rather than the whole batch. This MUST mirror
# ``vllm.config.parallel.ParallelConfig.BATCHED_DP_MOE_BACKENDS``; it is
# duplicated rather than imported because the worker has to decide before vllm
# is imported (VLLM_MOE_DP_CHUNK_SIZE is read at class-definition time). The
# mirror is enforced by
# tests/test_controlled_profile.py::test_batched_dp_backends_mirror_vllm.
BATCHED_DP_MOE_BACKENDS: tuple[str, ...] = ("deepep_low_latency",)


def uses_batched_dp_moe(all2all_backend: str, dp_size: int) -> bool:
    """``ParallelConfig.use_batched_dp_moe`` for the controlled-profile worker.

    The worker always enables expert parallelism, so only the backend and the
    DP size are left to check.
    """
    return all2all_backend in BATCHED_DP_MOE_BACKENDS and dp_size > 1
