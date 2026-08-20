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
from analyze_time_breakdown import load_sidecar_files  # noqa: E402
from utils.ht_sidecar_source import load_rows as load_metric_rows  # noqa: E402
from controlled_ab_worker import _wait_for_barrier, _write_barrier  # noqa: E402
from utils.controlled_profile_common import (  # noqa: E402
    node_label,
    prompt_path,
    resolve_topology,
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
