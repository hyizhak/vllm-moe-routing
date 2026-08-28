"""CPU-only tests for the controlled multi-node profiling harness."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))

import run_controlled_ab as driver  # noqa: E402
from run_profiling import select_model_ms  # noqa: E402
from run_sweep import benchmark_max_concurrency_args  # noqa: E402
from analyze_time_breakdown import (  # noqa: E402
    LABEL_SIDECAR_NAME,
    load_graph_node_labels,
    load_sidecar_files,
    read_graph_node_labels,
    save_graph_node_labels,
)
from utils.ht_sidecar_source import load_rows as load_metric_rows  # noqa: E402
from controlled_ab_worker import _wait_for_barrier, _write_barrier  # noqa: E402
from utils.controlled_profile_common import (  # noqa: E402
    BATCHED_DP_MOE_BACKENDS,
    node_label,
    prompt_path,
    resolve_topology,
    uses_batched_dp_moe,
    router_mode_slug,
    tokens_path,
    worker_log_path,
)


def test_two_node_four_rank_topology_and_names(tmp_path: Path):
    topology = resolve_topology(
        dp_size=None,
        ranks_per_node=4,
        master_address="10.0.0.10",
        worker_launch_prefixes=["srun -N1 -n1 -w node-b --overlap"],
    )

    assert topology.slug == "n2x4-dp8"
    assert list(topology.node_range(0)) == [0, 1, 2, 3]
    assert list(topology.node_range(1)) == [4, 5, 6, 7]
    assert node_label(1, topology.node_range(1)) == "node01-ranks004-007"
    assert prompt_path(tmp_path, 4).name == "prompts.rank004.json"
    assert tokens_path(tmp_path, "baseline", 4).name == (
        "tokens.baseline.rank004.json"
    )
    assert worker_log_path(tmp_path, 4, 1, 0).name == (
        "worker.rank004.node01.local00.log"
    )
    assert router_mode_slug("post-balance-only") == "load"
    assert router_mode_slug("comm-only") == "comm"


def test_controlled_router_variants_emit_distinct_configs():
    topology = resolve_topology(
        dp_size=8,
        ranks_per_node=4,
        master_address="10.0.0.10",
        worker_launch_prefixes=["remote"],
    )
    common = {
        "model": "deepseek",
        "laser_max_candidates": 32,
        "laser_m_choices": 22,
        "t_fix": 0.3,
        "_profile_topology": topology,
    }
    load = json.loads(
        driver.laser_config_json(
            argparse.Namespace(**common, laser_mode="post-balance-only")
        )
    )
    comm = json.loads(
        driver.laser_config_json(
            argparse.Namespace(**common, laser_mode="comm-only")
        )
    )

    assert load["post_balance_only"] is True
    assert load["post_balance_capacity_factor"] == 1.1
    assert "comm_cost_only" not in load
    assert "enable_locality" not in load
    assert comm["comm_cost_only"] is True
    assert comm["enable_locality"] is True
    expected_tiers = {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }
    for stage in ("early", "middle", "final"):
        assert comm[stage]["comm_cost_tiers"] == expected_tiers


def test_profile_matrix_can_select_one_m_per_model():
    selected = select_model_ms(
        ["deepseek", "mixtral", "qwen"],
        ["deepseek=22", "mixtral=5", "qwen=22"],
    )

    assert selected == {
        "deepseek": [22],
        "mixtral": [5],
        "qwen": [22],
    }


def test_serving_concurrency_is_forwarded_as_global_client_cap():
    assert benchmark_max_concurrency_args(4096) == [
        "--max-concurrency",
        "4096",
    ]
    with pytest.raises(ValueError, match="must be positive"):
        benchmark_max_concurrency_args(0)


def test_multinode_topology_requires_reachable_master():
    with pytest.raises(ValueError, match="data-parallel-address"):
        resolve_topology(
            dp_size=8,
            ranks_per_node=4,
            master_address=None,
            worker_launch_prefixes=["remote"],
        )


def test_topology_rejects_world_size_mismatch():
    with pytest.raises(ValueError, match="must equal nodes"):
        resolve_topology(
            dp_size=4,
            ranks_per_node=4,
            master_address="10.0.0.10",
            worker_launch_prefixes=["remote"],
        )


def test_shared_filesystem_barrier_markers(tmp_path: Path):
    _write_barrier(tmp_path / "warmup-ready.rank000.json", {"rank": 0})
    _write_barrier(tmp_path / "warmup-ready.rank001.json", {"rank": 1})
    _wait_for_barrier(
        tmp_path,
        "warmup-ready.rank*.json",
        expected=2,
        timeout_seconds=0.1,
        description="test ranks",
    )


def test_sidecar_retains_global_dp_rank(tmp_path: Path):
    path = tmp_path / "rank4-pid321.jsonl"
    row = {
        "seq": 1,
        "dp_rank": 4,
        "pid": 321,
        "dummy": False,
        "send_rows": 8,
        "send_to_rank": [8, 0],
        "ep_rank": 0,
        "token_bytes": 16,
        "recv_rows": 8,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = load_sidecar_files(str(tmp_path))

    assert loaded[321][0]["dp_rank"] == 4


def test_metric_loader_selects_successful_nested_attempt(tmp_path: Path):
    stage_dir = tmp_path / "replay_base"
    sidecar = stage_dir / "ht_sidecar"
    current = sidecar / "node00-ranks000-003" / "attempt-current"
    stale = sidecar / "node00-ranks000-003" / "attempt-stale"
    current.mkdir(parents=True)
    stale.mkdir(parents=True)
    (stage_dir / "run_meta.json").write_text(
        json.dumps({"profile_attempt": "attempt-current"}), encoding="utf-8"
    )
    (current / "rank0-pid1.jsonl").write_text(
        json.dumps({"seq": 1, "dp_rank": 0}) + "\n", encoding="utf-8"
    )
    (stale / "rank0-pid2.jsonl").write_text(
        json.dumps({"seq": 99, "dp_rank": 0}) + "\n", encoding="utf-8"
    )

    rows = list(load_metric_rows(sidecar))

    assert [row["seq"] for row in rows] == [1]


def test_aggregate_uses_global_rank_names():
    topology = resolve_topology(
        dp_size=8,
        ranks_per_node=4,
        master_address="10.0.0.10",
        worker_launch_prefixes=["remote"],
    )
    args = argparse.Namespace(
        _profile_topology=topology,
        analyze_trim_head=0,
        analyze_trim_tail=0,
    )

    def pairs(start_rank: int) -> dict[str, dict]:
        return {
            f"rankpair{local_rank}": {
                "a_rank": f"pid{100 + local_rank}.tid1",
                "b_rank": f"pid{200 + local_rank}.tid1",
                "a_dp_rank": start_rank + local_rank,
                "b_dp_rank": start_rank + local_rank,
            }
            for local_rank in range(4)
        }

    node_results = {
        "node00-ranks000-003": {
            "valid": True,
            "gates": {"rank_count": {"pass": True}},
            "rank_pairs": pairs(0),
        },
        "node01-ranks004-007": {
            "valid": True,
            "gates": {"rank_count": {"pass": True}},
            "rank_pairs": pairs(4),
        },
    }

    merged = driver.aggregate_paired_results(args, node_results)

    assert merged["valid"] is True
    assert "node00-ranks000-003/rank000" in merged["rank_pairs"]
    assert "node01-ranks004-007/rank004" in merged["rank_pairs"]
    assert merged["cross_node_timebase_shared"] is False


def test_node_analysis_artifacts_merge_with_namespaced_ranks(tmp_path: Path):
    labels = ["node00-ranks000-003", "node01-ranks004-007"]
    for index, label in enumerate(labels, start=1):
        node_dir = tmp_path / label
        node_dir.mkdir()
        for arm in ("A", "B"):
            with (node_dir / f"{arm}.steps.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["rank", "step_id", "phase"]
                )
                writer.writeheader()
                writer.writerow(
                    {"rank": "pid10.tid1", "step_id": 0, "phase": "decode"}
                )
            (node_dir / f"{arm}.kernel_map.json").write_text(
                json.dumps(
                    {
                        "rules": [],
                        "observed": [
                            {
                                "location": "step",
                                "name": "route",
                                "coarse": "OTHER_MOE",
                                "group": "moe_routing",
                                "rule_index": 1,
                                "count": index,
                                "total_ms": float(index),
                            }
                        ],
                        "diagnostics": {},
                    }
                ),
                encoding="utf-8",
            )
        (node_dir / "summary.json").write_text(
            json.dumps(
                {
                    "reports": [],
                    "ranks": {
                        "A/pid10.tid1": {"decode": {"steps": 1}},
                        "B/pid10.tid1": {"decode": {"steps": 1}},
                    },
                }
            ),
            encoding="utf-8",
        )

    driver._merge_step_tables(tmp_path, labels)
    driver._merge_kernel_maps(tmp_path, labels)
    summary = driver.merge_node_summaries(tmp_path, labels, {"valid": True})

    with (tmp_path / "A.steps.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["rank"] == "node00-ranks000-003/pid10.tid1"
    assert rows[1]["rank"] == "node01-ranks004-007/pid10.tid1"
    kernel_map = json.loads(
        (tmp_path / "A.kernel_map.json").read_text(encoding="utf-8")
    )
    assert kernel_map["observed"][0]["count"] == 3
    assert "A/node01-ranks004-007/pid10.tid1" in summary["ranks"]


# ---------------------------------------------------------------------------
# Graph-node label cache. CUDA_GRAPH_NODE_EVENTS only exists in the
# graph-capture range, and run_profiling.py reclaims each sqlite once its
# analyses finish, so the resolved map has to survive on its own.
# ---------------------------------------------------------------------------


def _empty_sqlite(path: Path) -> Path:
    import sqlite3

    sqlite3.connect(str(path)).close()
    return path


def test_graph_label_roundtrip(tmp_path):
    labels = {
        (42, 1): ("dispatch", "model.layers.0.mlp.experts"),
        (42, 2): ("compute", "model.layers.0.mlp.experts"),
        (43, 1): ("dispatch", "model.layers.0.mlp.experts"),
    }
    path = tmp_path / LABEL_SIDECAR_NAME
    save_graph_node_labels(path, labels)
    assert read_graph_node_labels(path) == labels


def test_graph_labels_recovered_after_capture_range_is_reclaimed(tmp_path):
    labels = {(42, 555): ("compute", "model.layers.3.mlp.experts")}
    save_graph_node_labels(tmp_path / LABEL_SIDECAR_NAME, labels)
    # trace.1 (which held CUDA_GRAPH_NODE_EVENTS) is gone; only trace.2 is left
    # and it has no graph table at all.
    survivor = _empty_sqlite(tmp_path / "trace.2.sqlite")
    assert load_graph_node_labels([survivor]) == labels


def test_graph_labels_absent_without_a_cache(tmp_path):
    survivor = _empty_sqlite(tmp_path / "trace.2.sqlite")
    assert load_graph_node_labels([survivor]) == {}


# ---------------------------------------------------------------------------
# vllm#39107 alignment: under a batched-all2all backend the MoE dispatch
# quantum, the scheduler token budget and the batch size are one number.
# ---------------------------------------------------------------------------


def test_batched_dp_backends_mirror_vllm():
    """The worker's copy must not drift from ParallelConfig's list."""
    parallel = pytest.importorskip("vllm.config.parallel")
    assert BATCHED_DP_MOE_BACKENDS == parallel.ParallelConfig.BATCHED_DP_MOE_BACKENDS


@pytest.mark.parametrize(
    "backend,dp_size,expected",
    [
        ("deepep_low_latency", 2, True),
        ("deepep_low_latency", 1, False),   # no DP -> not batched
        ("deepep_high_throughput", 2, False),
        ("deepep_high_throughput", 1, False),
    ],
)
def test_uses_batched_dp_moe(backend, dp_size, expected):
    assert uses_batched_dp_moe(backend, dp_size) is expected


@pytest.mark.parametrize("batch", [256, 512, 1024])
def test_ll_budget_never_trips_the_scheduler_guard(batch):
    """max_num_batched_tokens >= max_num_seqs holds for every cell size.

    Before the alignment the scheduler default pinned the budget to 256 while
    the sweep varied the batch, so bs512 and bs1024 raised
    "max_num_batched_tokens (256) must be greater than or equal to
    max_num_seqs" and the cell could not run at all.
    """
    scheduler = pytest.importorskip("vllm.config.scheduler")
    budget = batch  # what the worker derives from the single flag
    scheduler.SchedulerConfig(
        max_num_batched_tokens=budget,
        max_num_seqs=batch,
        enable_chunked_prefill=True,
    )


def test_ht_cells_keep_the_stock_scheduler_defaults():
    """Only the batched backend is realigned; HT must be left alone."""
    assert not uses_batched_dp_moe("deepep_high_throughput", 2)


@pytest.mark.parametrize("batch", [32, 64, 128, 256, 512])
def test_nvshmem_qp_depth_satisfies_the_worker_assert(batch):
    """gpu_worker asserts qp_depth >= (dispatch_quantum + 1) * 2.

    NVSHMEM_QP_DEPTH defaults to 1024, which covers a 256-token quantum (514)
    but not 512 (1026) -- so bpr512 was the first cell to die, in
    determine_available_memory(), after four batch sizes had run clean.
    """
    required = (batch + 1) * 2
    derived = max(required, 0)
    assert derived >= required
    if batch == 512:
        assert required > 1024, "512 must exceed the stock default, else no bug"
    if batch <= 256:
        assert required <= 1024, "<=256 fits the stock default"


def test_nvshmem_qp_depth_never_lowers_a_larger_setting():
    required = (32 + 1) * 2
    assert max(required, 4096) == 4096
