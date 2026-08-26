import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "experiments" / "analyze_time_breakdown.py"
SPEC = importlib.util.spec_from_file_location("analyze_time_breakdown", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
analyzer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analyzer
SPEC.loader.exec_module(analyzer)


def test_projection_csv_builds_matched_step_rows():
    projection = (
        "Name,Projected Start (ns),Projected Duration (ns),Orig Start (ns),"
        "Orig Duration (ns),Style,PID,TID,NumGPUOps,Lvl,NumChild,RangeId,"
        "ParentId,RangeStack\n"
        ":vllm_moe_step|tokens=64,10000,1000000,1000,1000,PushPop,42,7,"
        "10,0,3,10,,:10\n"
        ":vllm_moe_phase|dispatch|model.layers.0.mlp,10000,100000,1100,"
        "100,PushPop,42,7,2,1,0,11,10,:10:11\n"
        ":vllm_moe_phase|compute|model.layers.0.mlp,10100,700000,1200,400,"
        "PushPop,42,7,6,1,0,12,10,:10:12\n"
        ":vllm_moe_phase|combine|model.layers.0.mlp,10800,200000,1700,100,"
        "PushPop,42,7,2,1,0,13,10,:10:13\n"
    )

    ranges = analyzer.parse_projection_csv(projection)
    per_rank, windows = analyzer.projection_to_rows(ranges)

    assert windows == {"pid42.tid7": (1000, 2000)}
    rows = per_rank["pid42.tid7"]
    classes = analyzer.collect_step_classes(rows, decode_token_threshold=128)
    assert len(classes["decode"]) == 1
    step = classes["decode"][0]
    assert step["total"] == pytest.approx(1.0)
    assert step["phases"] == {
        "dispatch": pytest.approx(0.1),
        "compute": pytest.approx(0.7),
        "combine": pytest.approx(0.2),
    }


def test_profiler_overhead_is_unioned_and_clipped(tmp_path):
    sqlite_path = tmp_path / "trace.sqlite"
    global_tid = (42 << 24) | 99
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute(
            "CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE PROFILER_OVERHEAD ("
            "start INTEGER NOT NULL, end INTEGER NOT NULL, globalTid INTEGER, "
            "nameId INTEGER NOT NULL, returnValue INTEGER NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO StringIds VALUES (?, ?)", [(1, "A"), (2, "B")]
        )
        connection.executemany(
            "INSERT INTO PROFILER_OVERHEAD VALUES (?, ?, ?, ?, 0)",
            [
                (900, 1100, global_tid, 1),
                (1050, 1200, global_tid, 2),
                (1800, 2100, global_tid, 1),
            ],
        )

    result = analyzer.load_profiler_overhead(sqlite_path, {"pid42.tid7": (1000, 2000)})[
        "pid42.tid7"
    ]

    assert result.event_count == 3
    assert result.trace_span_ms == pytest.approx(0.001)
    assert result.in_trace_ms == pytest.approx(0.0004)
    assert result.in_trace_fraction == pytest.approx(0.4)
    assert result.recorded_total_ms == pytest.approx(0.0006)
    assert result.by_name_ms == {
        "A": pytest.approx(0.0003),
        "B": pytest.approx(0.00015),
    }


def test_graph_nodes_join_metadata_capture_to_measured_replay(tmp_path):
    metadata_path = tmp_path / "trace.1.sqlite"
    measured_path = tmp_path / "trace.2.sqlite"
    global_tid = (42 << 24) | 7
    global_pid = 42 << 24

    with sqlite3.connect(metadata_path) as connection:
        connection.execute(
            "CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)"
        )
        connection.execute(
            "CREATE TABLE NVTX_EVENTS ("
            "start INTEGER, end INTEGER, text TEXT, textId INTEGER, "
            "globalTid INTEGER)"
        )
        connection.execute(
            "CREATE TABLE CUDA_GRAPH_NODE_EVENTS ("
            "start INTEGER, globalTid INTEGER, graphNodeId INTEGER, "
            "originalGraphNodeId INTEGER)"
        )
        connection.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL, ?)",
            (
                100,
                200,
                "vllm_moe_phase|dispatch|model.layers.0.mlp",
                global_tid,
            ),
        )
        connection.executemany(
            "INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (?, ?, ?, ?)",
            [
                (150, global_tid, 1, None),
                (250, global_tid, 2, 1),
            ],
        )

    with sqlite3.connect(measured_path) as connection:
        connection.execute(
            "CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)"
        )
        connection.execute("INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch_v10000')")
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME ("
            "start INTEGER, end INTEGER, globalTid INTEGER, "
            "correlationId INTEGER, nameId INTEGER)"
        )
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1200, 1300, ?, 99, 1)",
            (global_tid,),
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("
            "start INTEGER, end INTEGER, globalPid INTEGER, "
            "correlationId INTEGER, graphNodeId INTEGER)"
        )
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10000, 11000, ?, 99, 2)",
            (global_pid,),
        )

    projection = (
        "Name,Projected Start (ns),Projected Duration (ns),Orig Start (ns),"
        "Orig Duration (ns),Style,PID,TID,NumGPUOps,Lvl,NumChild,RangeId,"
        "ParentId,RangeStack\n"
        ":vllm_moe_step|tokens=64,9000,3000,1000,1000,PushPop,42,7,1,0,"
        "0,10,,:10\n"
    )
    ranges = analyzer.parse_projection_csv(projection)
    (
        rows,
        labeled_nodes,
        graph_ops,
        labeled_ops,
        graph_diagnostics,
    ) = analyzer.load_graph_phase_rows(
        measured_path,
        ranges,
        [metadata_path],
    )

    # This projection carries a real GPU-projected step, so nothing is
    # recovered from CPU-side NVTX and the ops associate via correlationId.
    assert graph_diagnostics["cpu_steps"] == 0
    assert graph_diagnostics["phase_ops_unassigned"] == 0
    assert graph_diagnostics["phase_ops_multiply_assignable"] == 0
    assert graph_diagnostics["steps_with_recovered_phases"] == 1

    assert labeled_nodes == 2
    assert graph_ops == labeled_ops == 1
    assert rows["pid42.tid7"] == [
        {
            "kind": "moe_phase",
            "layer": "model.layers.0.mlp",
            "phase": "dispatch",
            "ms": pytest.approx(0.001),
            "num_tokens": None,
            "seq": 1,
            "gpu_ops": 1,
            "gpu_start_ns": 10000,
            "gpu_end_ns": 11000,
            "source": "cuda_graph_node",
        }
    ]
