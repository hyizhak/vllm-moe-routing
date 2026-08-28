"""Analyze Nsight Systems MoE phase profiles.

The server must run under ``nsys profile`` with CUDA and NVTX tracing while
``VLLM_MOE_NSYS_PROFILE=1`` is set.  The lightweight in-process annotations
identify whole model forwards and each MoE dispatch/compute/combine range;
Nsight Systems supplies the GPU timestamps.  This analyzer uses NVIDIA's
``nvtx_gpu_proj_trace`` report to project those CPU-side NVTX ranges onto the
CUDA operations launched inside them. For CUDA graph replays it additionally
joins phase NVTX from graph construction, ``CUDA_GRAPH_NODE_EVENTS``, and
node-level replay operations by ``graphNodeId``; CUDA graphs remain enabled.

Both ``.nsys-rep`` and exported ``.sqlite`` inputs are accepted.  In addition
to the phase breakdown, the report includes the instrumentation intervals
recorded by Nsight's ``PROFILER_OVERHEAD`` table.  Those intervals quantify
tracer work, but are not a substitute for an unprofiled A/B run when an exact
end-to-end slowdown is required.

Beyond the legacy span summary, the analyzer builds an interval-correct
decomposition (see utils/nsys_intervals.py): per decode step and rank it
classifies every GPU op into COMM / EXPERT_COMPUTE / OTHER_MOE / NON_MOE,
takes multi-stream interval unions (comm_active, comm_only, comm-compute
overlap, MoE bubble, ...), emits per-step tables and the kernel-name ->
category mapping, and — with two step-identical runs — computes per-step
paired deltas behind validity gates (--paired). Legacy fields keep their
historical span semantics; interval fields are strictly additive.

Example:
    python analyze_time_breakdown.py results/moe_time_breakdown.nsys-rep \
        --traffic-reduction 0.3 --per-layer \
        --output results/moe_time_breakdown_summary.txt \
        --json-output results/moe_time_breakdown_summary.json

Controlled A/B comparison (A = reference/baseline, B = treatment):
    python analyze_time_breakdown.py A=base.sqlite B=laser.sqlite \
        --paired --paired-json paired.json \
        --sidecar A=base_run/ht_sidecar --sidecar B=laser_run/ht_sidecar \
        --run-meta A=base_run/run_meta.json --run-meta B=laser_run/run_meta.json \
        --intervals-outdir out/
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

NSYS_STEP_PREFIX = "vllm_moe_step|tokens="
NSYS_PHASE_PREFIX = "vllm_moe_phase|"
MOE_PHASES = ("dispatch", "compute", "combine")


@dataclass(frozen=True)
class ProjectedRange:
    name: str
    kind: str
    phase: str | None
    layer: str | None
    num_tokens: int | None
    gpu_ms: float
    gpu_start_ns: int
    gpu_end_ns: int
    orig_start_ns: int
    orig_end_ns: int
    pid: int
    tid: int
    gpu_ops: int
    range_id: int
    range_stack: tuple[int, ...]
    # True when this range came from CPU-side NVTX_EVENTS rather than the
    # nvtx_gpu_proj_trace report, i.e. it has NO GPU projection.  Such a range
    # is usable ONLY for logical step identity and NVTX hierarchy; its
    # timestamps must never be treated as GPU execution-time boundaries.
    cpu_only: bool = False


@dataclass
class ProfilerOverhead:
    event_count: int = 0
    trace_span_ms: float = 0.0
    in_trace_ms: float = 0.0
    in_trace_fraction: float = 0.0
    recorded_total_ms: float = 0.0
    by_name_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class TraceData:
    report: str
    sqlite_path: str
    per_rank: dict[str, list[dict[str, Any]]]
    overhead: dict[str, ProfilerOverhead]
    projected_ranges: int
    graph_phase_rows: int
    labeled_graph_nodes: int
    graph_gpu_ops: int
    labeled_graph_gpu_ops: int


def _find_header(fieldnames: Iterable[str], prefix: str) -> str:
    for name in fieldnames:
        if name == prefix or name.startswith(prefix + " "):
            return name
    raise ValueError(f"Nsight projection CSV is missing the {prefix!r} column")


def _parse_marker(name: str) -> tuple[str, str | None, str | None, int | None] | None:
    step_index = name.find(NSYS_STEP_PREFIX)
    if step_index >= 0:
        value = name[step_index + len(NSYS_STEP_PREFIX) :].split("|", 1)[0]
        try:
            return "step", None, None, int(value)
        except ValueError as exc:
            raise ValueError(f"Invalid MoE step NVTX marker: {name!r}") from exc

    phase_index = name.find(NSYS_PHASE_PREFIX)
    if phase_index < 0:
        return None
    payload = name[phase_index + len(NSYS_PHASE_PREFIX) :]
    phase, separator, layer = payload.partition("|")
    if not separator or phase not in MOE_PHASES:
        raise ValueError(f"Invalid MoE phase NVTX marker: {name!r}")
    return "phase", phase, layer or "?", None


def parse_projection_csv(output: str) -> list[ProjectedRange]:
    """Parse ``nsys stats --report nvtx_gpu_proj_trace --format csv``."""
    lines = output.splitlines()
    try:
        header_index = next(
            i for i, line in enumerate(lines) if line.startswith("Name,")
        )
    except StopIteration:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    assert reader.fieldnames is not None
    projected_start = _find_header(reader.fieldnames, "Projected Start")
    projected_duration = _find_header(reader.fieldnames, "Projected Duration")
    orig_start = _find_header(reader.fieldnames, "Orig Start")
    orig_duration = _find_header(reader.fieldnames, "Orig Duration")

    ranges: list[ProjectedRange] = []
    for row in reader:
        name = row.get("Name", "")
        marker = _parse_marker(name)
        if marker is None:
            continue
        kind, phase, layer, num_tokens = marker
        try:
            range_stack = tuple(
                int(value) for value in row.get("RangeStack", "").split(":") if value
            )
            start_ns = int(row[orig_start])
            duration_ns = int(row[orig_duration])
            gpu_start_ns = int(row[projected_start])
            gpu_duration_ns = int(row[projected_duration])
            ranges.append(
                ProjectedRange(
                    name=name,
                    kind=kind,
                    phase=phase,
                    layer=layer,
                    num_tokens=num_tokens,
                    gpu_ms=gpu_duration_ns / 1_000_000.0,
                    gpu_start_ns=gpu_start_ns,
                    gpu_end_ns=gpu_start_ns + gpu_duration_ns,
                    orig_start_ns=start_ns,
                    orig_end_ns=start_ns + duration_ns,
                    pid=int(row["PID"]),
                    tid=int(row["TID"]),
                    gpu_ops=int(row["NumGPUOps"]),
                    range_id=int(row["RangeId"]),
                    range_stack=range_stack,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Nsight projection row: {row}") from exc
    return ranges


def _indexed_steps(
    ranges: Iterable[ProjectedRange],
) -> list[tuple[str, int, ProjectedRange]]:
    steps = sorted(
        (item for item in ranges if item.kind == "step"),
        key=lambda item: (item.pid, item.tid, item.orig_start_ns),
    )
    indexed: list[tuple[str, int, ProjectedRange]] = []
    seq_by_tag: dict[str, int] = defaultdict(int)
    for step in steps:
        tag = f"pid{step.pid}.tid{step.tid}"
        seq_by_tag[tag] += 1
        indexed.append((tag, seq_by_tag[tag], step))
    return indexed


def load_cpu_step_ranges(sqlite_path: Path) -> list[ProjectedRange]:
    """Read ``vllm_moe_step`` NVTX ranges straight from ``NVTX_EVENTS``.

    Under CUDA graph replay the step range wraps only a ``cudaGraphLaunch``.
    With ``--cuda-graph-trace=node`` Nsight does not trace graphs as a whole,
    so that range encloses no projectable GPU operation and is absent from the
    ``nvtx_gpu_proj_trace`` report entirely -- while the *phase* ranges survive,
    because they are additionally bound to replayed work through
    ``CUDA_GRAPH_NODE_EVENTS``/``graphNodeId``.  The result is a report holding
    hundreds of thousands of phases and zero steps, which strands every phase
    as "without a containing model-forward range".

    These recovered ranges carry CPU timestamps, so they are marked
    ``cpu_only`` and are used ONLY for logical step identity and NVTX
    hierarchy.  Their GPU columns are left at zero and are never read; the
    forward's GPU extent is derived from its own phases instead.
    """
    ranges: list[ProjectedRange] = []
    uri = sqlite_path.as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "NVTX_EVENTS" not in tables:
            return ranges
        has_strings = "StringIds" in tables
        text_expr = "COALESCE(n.text, s.value)" if has_strings else "n.text"
        join = "LEFT JOIN StringIds AS s ON s.id = n.textId " if has_strings else ""
        query = (
            f"SELECT n.start, n.end, n.globalTid, {text_expr} "
            f"FROM NVTX_EVENTS AS n {join}"
            "WHERE n.end IS NOT NULL AND n.globalTid IS NOT NULL"
        )
        for synthetic_id, (start, end, global_tid, text_value) in enumerate(
            connection.execute(query)
        ):
            name = str(text_value or "")
            marker = _parse_marker(name)
            if marker is None or marker[0] != "step":
                continue
            _, _, _, num_tokens = marker
            ranges.append(
                ProjectedRange(
                    name=name,
                    kind="step",
                    phase=None,
                    layer=None,
                    num_tokens=num_tokens,
                    gpu_ms=0.0,
                    gpu_start_ns=0,
                    gpu_end_ns=0,
                    orig_start_ns=int(start),
                    orig_end_ns=int(end),
                    pid=_serialized_pid(int(global_tid)),
                    tid=_serialized_tid(int(global_tid)),
                    gpu_ops=0,
                    range_id=-1 - synthetic_id,
                    range_stack=(),
                    cpu_only=True,
                )
            )
    return ranges


def projection_to_rows(
    ranges: Iterable[ProjectedRange],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[int, int]]]:
    """Convert projected NVTX ranges to the analyzer's matched-step rows."""
    ranges = list(ranges)
    indexed_steps = _indexed_steps(ranges)
    per_rank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    windows: dict[str, tuple[int, int]] = {}
    step_by_range_id: dict[tuple[int, int], tuple[str, int, ProjectedRange]] = {}
    steps_by_thread: dict[tuple[int, int], list[tuple[str, int, ProjectedRange]]] = (
        defaultdict(list)
    )

    # GPU extent of each step's own phases, used only for cpu_only steps.
    phase_gpu_extent: dict[tuple[str, int], tuple[int, int, int]] = {}

    for tag, seq, step in indexed_steps:
        assert step.num_tokens is not None
        step_info = (tag, seq, step)
        step_by_range_id[(step.pid, step.range_id)] = step_info
        steps_by_thread[(step.pid, step.tid)].append(step_info)
        if tag in windows:
            start, end = windows[tag]
            windows[tag] = (
                min(start, step.orig_start_ns),
                max(end, step.orig_end_ns),
            )
        else:
            windows[tag] = (step.orig_start_ns, step.orig_end_ns)

    unmatched = 0
    for phase_range in (item for item in ranges if item.kind == "phase"):
        parent = None
        for range_id in reversed(phase_range.range_stack):
            parent = step_by_range_id.get((phase_range.pid, range_id))
            if parent is not None:
                break
        if parent is None:
            # Older Nsight exports may omit the parent stack.  Exact CPU-range
            # containment on the same thread is a safe fallback.
            candidates = steps_by_thread[(phase_range.pid, phase_range.tid)]
            containing = [
                item
                for item in candidates
                if item[2].orig_start_ns <= phase_range.orig_start_ns
                and item[2].orig_end_ns >= phase_range.orig_end_ns
            ]
            if containing:
                parent = min(
                    containing,
                    key=lambda item: item[2].orig_end_ns - item[2].orig_start_ns,
                )
        if parent is None:
            unmatched += 1
            continue
        tag, seq, step = parent
        if step.cpu_only and phase_range.gpu_ops:
            key = (tag, seq)
            previous = phase_gpu_extent.get(key)
            if previous is None:
                phase_gpu_extent[key] = (
                    phase_range.gpu_start_ns,
                    phase_range.gpu_end_ns,
                    phase_range.gpu_ops,
                )
            else:
                phase_gpu_extent[key] = (
                    min(previous[0], phase_range.gpu_start_ns),
                    max(previous[1], phase_range.gpu_end_ns),
                    previous[2] + phase_range.gpu_ops,
                )
        per_rank[tag].append(
            {
                "kind": "moe_phase",
                "layer": phase_range.layer,
                "phase": phase_range.phase,
                "ms": phase_range.gpu_ms,
                "num_tokens": step.num_tokens,
                "seq": seq,
                "gpu_ops": phase_range.gpu_ops,
            }
        )

    for tag, seq, step in indexed_steps:
        # A cpu_only step has NO model-forward GPU projection.  Report that as
        # null rather than substituting the MoE phase envelope: the envelope
        # excludes every non-MoE kernel in the forward, so using it as "total"
        # would silently redefine the metric.  The envelope is exposed
        # alongside, clearly named, for callers that want it.
        envelope = phase_gpu_extent.get((tag, seq))
        envelope_ms = (
            (envelope[1] - envelope[0]) / 1_000_000.0 if envelope else None
        )
        per_rank[tag].append(
            {
                "kind": "model_forward",
                "layer": None,
                "phase": "total",
                "ms": None if step.cpu_only else step.gpu_ms,
                "model_forward_gpu_ms": None if step.cpu_only else step.gpu_ms,
                "moe_envelope_gpu_ms": envelope_ms,
                "num_tokens": step.num_tokens,
                "seq": seq,
                "gpu_ops": (envelope[2] if envelope else 0)
                if step.cpu_only
                else step.gpu_ops,
                "gpu_projection": not step.cpu_only,
            }
        )
    if unmatched:
        print(
            f"[warn] ignored {unmatched} MoE phase ranges without a containing "
            "model-forward range",
            file=sys.stderr,
        )
    for rows in per_rank.values():
        rows.sort(key=lambda row: (row["seq"], row["kind"], row["phase"]))
    return dict(per_rank), windows


def _serialized_pid(global_id: int) -> int:
    return (int(global_id) >> 24) & 0x00FFFFFF


def _serialized_tid(global_id: int) -> int:
    return int(global_id) & 0x00FFFFFF


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    quoted = table.replace('"', '""')
    return {str(row[1]) for row in connection.execute(f'PRAGMA table_info("{quoted}")')}


# Graph-node labels live in CUDA_GRAPH_NODE_EVENTS, which is only present in
# the *graph-capture* capture range (``trace.1``), while the replayed steps
# that get analysed are in a later range (``trace.2``). The disk lifecycle in
# run_profiling.py deletes each sqlite once its analyses complete, so a later
# re-analysis can silently lose the labels: every graph op then falls back to
# LOC_STEP and its expert kernels are demoted to moe_glue_step. Persisting the
# resolved map next to the trace makes trace.1 disposable without that loss.
LABEL_SIDECAR_NAME = "graph_node_labels.json.gz"

# Above this share of *MoE* graph ops stranded without a phase label the
# breakdown is reported as degraded rather than quietly published. Overall
# label coverage is not the test: attention/norm/dense graph nodes sit in no
# vllm_moe_phase range and are legitimately unlabelled, and at small batch they
# outnumber the MoE ones several to one.
GRAPH_MOE_STRANDED_MAX = 0.01


def _label_sidecar_path(sqlite_paths: tuple[Path, ...]) -> Path | None:
    if not sqlite_paths:
        return None
    return sqlite_paths[0].parent / LABEL_SIDECAR_NAME


def _encode_labels(
    labels: dict[tuple[int, int], tuple[str, str]],
) -> dict[str, Any]:
    """Intern the (phase, layer) pairs; they repeat across ~all node ids."""
    table: dict[tuple[str, str], int] = {}
    per_pid: dict[str, dict[str, int]] = defaultdict(dict)
    for (pid, node_id), pair in labels.items():
        index = table.setdefault(pair, len(table))
        per_pid[str(pid)][str(node_id)] = index
    pairs = [list(pair) for pair, _ in sorted(table.items(), key=lambda kv: kv[1])]
    return {"version": 1, "pairs": pairs, "labels": per_pid}


def _decode_labels(payload: dict[str, Any]) -> dict[tuple[int, int], tuple[str, str]]:
    pairs = [tuple(item) for item in payload.get("pairs", [])]
    out: dict[tuple[int, int], tuple[str, str]] = {}
    for pid, nodes in payload.get("labels", {}).items():
        for node_id, index in nodes.items():
            out[(int(pid), int(node_id))] = pairs[index]  # type: ignore[assignment]
    return out


def save_graph_node_labels(
    path: Path, labels: dict[tuple[int, int], tuple[str, str]]
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(_encode_labels(labels), handle, separators=(",", ":"))
    tmp.replace(path)


def read_graph_node_labels(path: Path) -> dict[tuple[int, int], tuple[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return _decode_labels(json.load(handle))


def load_graph_node_labels(
    sqlite_paths: Iterable[Path],
) -> dict[tuple[int, int], tuple[str, str]]:
    """Map ``(pid, graphNodeId)`` to an MoE phase from graph construction.

    Reads CUDA_GRAPH_NODE_EVENTS when it is still on disk and caches the
    resolved map beside the trace; falls back to that cache once the
    capture-range sqlite holding the table has been reclaimed.
    """
    normalized = tuple(dict.fromkeys(path.resolve() for path in sqlite_paths))
    labels = _load_graph_node_labels_cached(normalized)
    sidecar = _label_sidecar_path(normalized)
    if sidecar is None:
        return labels
    if labels:
        if not sidecar.exists():
            try:
                save_graph_node_labels(sidecar, labels)
            except OSError as exc:  # pragma: no cover - best-effort cache
                print(f"[warn] could not cache graph labels: {exc}", file=sys.stderr)
        return labels
    if sidecar.exists():
        try:
            recovered = read_graph_node_labels(sidecar)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            print(f"[warn] unreadable {sidecar}: {exc}", file=sys.stderr)
            return labels
        print(
            f"[info] graph node labels recovered from {sidecar.name} "
            f"({len(recovered)} nodes); the capture-range sqlite holding "
            "CUDA_GRAPH_NODE_EVENTS is gone",
            file=sys.stderr,
        )
        return recovered
    return labels


@lru_cache(maxsize=32)
def _load_graph_node_labels_cached(
    sqlite_paths: tuple[Path, ...],
) -> dict[tuple[int, int], tuple[str, str]]:
    direct_labels: dict[tuple[int, int], tuple[str, str]] = {}
    clone_parents: dict[tuple[int, int], tuple[int, int]] = {}

    for sqlite_path in dict.fromkeys(sqlite_paths):
        sqlite_uri = sqlite_path.as_uri() + "?mode=ro"
        with sqlite3.connect(sqlite_uri, uri=True) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            required = {"NVTX_EVENTS", "CUDA_GRAPH_NODE_EVENTS", "StringIds"}
            if not required.issubset(tables):
                continue

            phase_ranges_by_thread: dict[int, list[tuple[int, int, str, str]]] = (
                defaultdict(list)
            )
            for start, end, global_tid, text_value in connection.execute(
                "SELECT n.start, n.end, n.globalTid, "
                "COALESCE(n.text, s.value) "
                "FROM NVTX_EVENTS AS n "
                "LEFT JOIN StringIds AS s ON s.id = n.textId "
                "WHERE n.end IS NOT NULL AND n.globalTid IS NOT NULL"
            ):
                marker = _parse_marker(str(text_value or ""))
                if marker is None or marker[0] != "phase":
                    continue
                _, phase, layer, _ = marker
                assert phase is not None and layer is not None
                phase_ranges_by_thread[int(global_tid)].append(
                    (int(start), int(end), phase, layer)
                )

            for (
                start,
                global_tid,
                graph_node_id,
                original_graph_node_id,
            ) in connection.execute(
                "SELECT start, globalTid, graphNodeId, originalGraphNodeId "
                "FROM CUDA_GRAPH_NODE_EVENTS WHERE globalTid IS NOT NULL"
            ):
                pid = _serialized_pid(int(global_tid))
                key = (pid, int(graph_node_id))
                if original_graph_node_id is not None:
                    clone_parents[key] = (pid, int(original_graph_node_id))
                    continue
                containing = [
                    item
                    for item in phase_ranges_by_thread[int(global_tid)]
                    if item[0] <= int(start) <= item[1]
                ]
                if containing:
                    _, _, phase, layer = min(
                        containing, key=lambda item: item[1] - item[0]
                    )
                    direct_labels[key] = (phase, layer)

    def resolve_label(key: tuple[int, int]) -> tuple[str, str] | None:
        seen: set[tuple[int, int]] = set()
        while key not in seen:
            seen.add(key)
            label = direct_labels.get(key)
            if label is not None:
                return label
            parent = clone_parents.get(key)
            if parent is None:
                return None
            key = parent
        return None

    return {
        key: label
        for key in set(direct_labels) | set(clone_parents)
        if (label := resolve_label(key)) is not None
    }


def load_graph_phase_rows(
    sqlite_path: Path,
    ranges: Iterable[ProjectedRange],
    metadata_sqlite_paths: Iterable[Path] = (),
) -> tuple[dict[str, list[dict[str, Any]]], int, int, int]:
    """Project graph-node executions using NVTX recorded at graph creation.

    Nsight's regular NVTX projection associates a range with CUDA launch APIs
    inside that range. During a CUDA graph replay, the per-layer Python ranges
    do not execute. Node-level tracing supplies a stable ``graphNodeId`` on
    each replayed operation, while ``CUDA_GRAPH_NODE_EVENTS`` links that ID to
    the node-creation API that ran inside our phase NVTX range. Joining those
    records recovers the phase breakdown without disabling CUDA graphs.
    """
    indexed_steps = _indexed_steps(ranges)
    if not indexed_steps:
        return {}, 0, 0, 0

    steps_by_thread: dict[tuple[int, int], list[tuple[str, int, ProjectedRange]]] = (
        defaultdict(list)
    )
    steps_by_pid: dict[int, list[tuple[str, int, ProjectedRange]]] = defaultdict(list)
    for step_info in indexed_steps:
        tag, _, step = step_info
        steps_by_thread[(step.pid, step.tid)].append(step_info)
        steps_by_pid[step.pid].append(step_info)

    label_sources = list(metadata_sqlite_paths)
    if sqlite_path not in label_sources:
        label_sources.append(sqlite_path)
    node_labels = load_graph_node_labels(label_sources)
    sqlite_uri = sqlite_path.as_uri() + "?mode=ro"
    with sqlite3.connect(sqlite_uri, uri=True) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "StringIds" not in tables:
            return {}, 0, 0, 0

        correlation_to_step: dict[tuple[int, int], tuple[str, int, ProjectedRange]] = {}
        for api_table in (
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "CUPTI_ACTIVITY_KIND_DRIVER",
        ):
            if api_table not in tables:
                continue
            columns = _table_columns(connection, api_table)
            needed = {"start", "end", "globalTid", "correlationId", "nameId"}
            if not needed.issubset(columns):
                continue
            quoted = api_table.replace('"', '""')
            query = (
                f"SELECT a.start, a.end, a.globalTid, a.correlationId, s.value "
                f'FROM "{quoted}" AS a '
                "JOIN StringIds AS s ON s.id = a.nameId "
                "WHERE a.globalTid IS NOT NULL "
                "AND a.correlationId IS NOT NULL"
            )
            for start, end, global_tid, correlation_id, name in connection.execute(
                query
            ):
                if "GraphLaunch" not in str(name):
                    continue
                pid = _serialized_pid(int(global_tid))
                tid = _serialized_tid(int(global_tid))
                containing = [
                    item
                    for item in steps_by_thread[(pid, tid)]
                    if item[2].orig_start_ns <= int(start)
                    and item[2].orig_end_ns >= int(end)
                ]
                if containing:
                    correlation_to_step[(pid, int(correlation_id))] = min(
                        containing,
                        key=lambda item: item[2].orig_end_ns - item[2].orig_start_ns,
                    )

        intervals: dict[tuple[str, int, str, str], list[tuple[int, int]]] = defaultdict(
            list
        )
        op_counts: dict[tuple[str, int, str, str], int] = defaultdict(int)
        graph_gpu_ops = 0
        labeled_graph_gpu_ops = 0
        unassigned_ops = 0
        ambiguous_ops = 0
        via_correlation = 0
        for table in tables:
            if not table.startswith("CUPTI_ACTIVITY_KIND_"):
                continue
            columns = _table_columns(connection, table)
            needed = {
                "start",
                "end",
                "globalPid",
                "correlationId",
                "graphNodeId",
            }
            if not needed.issubset(columns):
                continue
            quoted = table.replace('"', '""')
            query = (
                f"SELECT start, end, globalPid, correlationId, graphNodeId "
                f'FROM "{quoted}" WHERE graphNodeId IS NOT NULL '
                "AND globalPid IS NOT NULL"
            )
            for (
                start,
                end,
                global_pid,
                correlation_id,
                graph_node_id,
            ) in connection.execute(query):
                graph_gpu_ops += 1
                pid = _serialized_pid(int(global_pid))
                label = node_labels.get((pid, int(graph_node_id)))
                if label is None:
                    continue
                labeled_graph_gpu_ops += 1
                step_info = None
                if correlation_id is not None:
                    step_info = correlation_to_step.get((pid, int(correlation_id)))
                if step_info is not None:
                    via_correlation += 1
                if step_info is None:
                    # GPU-timestamp containment, so cpu_only steps are excluded
                    # by construction: their timestamps are host-side and must
                    # never bound GPU work.  The correlationId path above is
                    # the only association they may use.
                    containing = [
                        item
                        for item in steps_by_pid[pid]
                        if not item[2].cpu_only
                        and item[2].gpu_start_ns <= int(start)
                        and item[2].gpu_end_ns >= int(end)
                    ]
                    if len(containing) > 1:
                        ambiguous_ops += 1
                    if containing:
                        step_info = min(
                            containing,
                            key=lambda item: item[2].gpu_end_ns - item[2].gpu_start_ns,
                        )
                if step_info is None:
                    unassigned_ops += 1
                    continue
                tag, seq, _ = step_info
                phase, layer = label
                group = (tag, seq, phase, layer)
                intervals[group].append((int(start), int(end)))
                op_counts[group] += 1

    per_rank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (tag, seq, phase, layer), phase_intervals in intervals.items():
        gpu_start = min(start for start, _ in phase_intervals)
        gpu_end = max(end for _, end in phase_intervals)
        per_rank[tag].append(
            {
                "kind": "moe_phase",
                "layer": layer,
                "phase": phase,
                "ms": (gpu_end - gpu_start) / 1_000_000.0,
                "num_tokens": None,
                "seq": seq,
                "gpu_ops": op_counts[(tag, seq, phase, layer)],
                "gpu_start_ns": gpu_start,
                "gpu_end_ns": gpu_end,
                "source": "cuda_graph_node",
            }
        )
    phases_per_step: dict[tuple[str, int], int] = defaultdict(int)
    for tag, seq, _phase, _layer in intervals:
        phases_per_step[(tag, seq)] += 1
    counts = sorted(phases_per_step.values())
    cpu_steps = sum(1 for _tag, _seq, step in indexed_steps if step.cpu_only)
    diagnostics = {
        "cpu_steps": cpu_steps,
        "total_steps": len(indexed_steps),
        "steps_with_recovered_phases": len(phases_per_step),
        "phase_ops_via_correlation": via_correlation,
        "phase_ops_unassigned": unassigned_ops,
        "phase_ops_multiply_assignable": ambiguous_ops,
        "phases_per_step_min": counts[0] if counts else 0,
        "phases_per_step_median": counts[len(counts) // 2] if counts else 0,
        "phases_per_step_max": counts[-1] if counts else 0,
    }
    return (
        dict(per_rank),
        len(node_labels),
        graph_gpu_ops,
        labeled_graph_gpu_ops,
        diagnostics,
    )


def _nsys_executable(nsys_bin: str) -> str:
    executable = shutil.which(nsys_bin)
    if executable is None:
        raise RuntimeError(
            f"Cannot find {nsys_bin!r}; install Nsight Systems or pass --nsys-bin."
        )
    return executable


def ensure_sqlite(report: str | os.PathLike[str], nsys_bin: str = "nsys") -> Path:
    path = Path(report).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".sqlite":
        return path
    if not path.name.endswith(".nsys-rep"):
        raise ValueError(f"Expected a .nsys-rep or .sqlite file, got {path}")

    sqlite_path = path.with_name(path.name[: -len(".nsys-rep")] + ".sqlite")
    if sqlite_path.exists() and sqlite_path.stat().st_mtime >= path.stat().st_mtime:
        return sqlite_path
    command = [
        _nsys_executable(nsys_bin),
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        "--quiet=true",
        f"--output={sqlite_path}",
        str(path),
    ]
    subprocess.run(command, check=True)
    return sqlite_path


def discover_report_series(report: str | os.PathLike[str]) -> list[Path]:
    """Find numbered capture-range reports that belong to one nsys launch."""
    path = Path(report).expanduser().resolve()
    name = path.name
    for suffix in (".nsys-rep", ".sqlite"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    root_name = re.sub(r"\.\d+$", "", name)
    pattern = re.compile(rf"^{re.escape(root_name)}(?:\.(\d+))?\.(nsys-rep|sqlite)$")
    selected: dict[int, Path] = {}
    for candidate in path.parent.iterdir():
        match = pattern.match(candidate.name)
        if match is None:
            continue
        index = int(match.group(1) or 0)
        previous = selected.get(index)
        if previous is None or candidate.suffix == ".sqlite":
            selected[index] = candidate.resolve()
    if path.exists():
        match = pattern.match(path.name)
        index = int(match.group(1) or 0) if match else 0
        previous = selected.get(index)
        if previous is None or path.suffix == ".sqlite":
            selected[index] = path
    return [selected[index] for index in sorted(selected)]


def load_projected_ranges(
    sqlite_path: Path, nsys_bin: str = "nsys"
) -> list[ProjectedRange]:
    command = [
        _nsys_executable(nsys_bin),
        "stats",
        "--report",
        "nvtx_gpu_proj_trace",
        "--format",
        "csv",
        "--output",
        "-",
        "--quiet",
        str(sqlite_path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return parse_projection_csv(result.stdout)


def _union_duration_ns(intervals: Iterable[tuple[int, int]]) -> int:
    ordered = sorted((start, end) for start, end in intervals if end > start)
    if not ordered:
        return 0
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


def load_profiler_overhead(
    sqlite_path: Path,
    windows: dict[str, tuple[int, int]],
) -> dict[str, ProfilerOverhead]:
    sqlite_uri = sqlite_path.as_uri() + "?mode=ro"
    with sqlite3.connect(sqlite_uri, uri=True) as connection:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='PROFILER_OVERHEAD'"
        ).fetchone()
        if not exists:
            return {}
        raw_events = connection.execute(
            "SELECT p.start, p.end, p.globalTid, s.value "
            "FROM PROFILER_OVERHEAD AS p "
            "JOIN StringIds AS s ON s.id = p.nameId "
            "ORDER BY p.start"
        ).fetchall()

    events_by_pid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for start, end, global_tid, name in raw_events:
        if global_tid is None:
            continue
        pid = (int(global_tid) >> 24) & 0x00FFFFFF
        events_by_pid[pid].append((int(start), int(end), str(name)))

    summaries: dict[str, ProfilerOverhead] = {}
    for tag, (trace_start, trace_end) in windows.items():
        pid = int(tag.split(".", 1)[0].removeprefix("pid"))
        events = events_by_pid.get(pid, [])
        recorded_total_ns = _union_duration_ns((start, end) for start, end, _ in events)
        clipped = [
            (max(start, trace_start), min(end, trace_end), name)
            for start, end, name in events
            if start < trace_end and end > trace_start
        ]
        in_trace_ns = _union_duration_ns((start, end) for start, end, _ in clipped)
        span_ns = max(trace_end - trace_start, 0)
        by_name_ms = {
            name: _union_duration_ns(
                (start, end) for start, end, event_name in clipped if event_name == name
            )
            / 1_000_000.0
            for name in sorted({name for _, _, name in clipped})
        }
        summaries[tag] = ProfilerOverhead(
            event_count=len(events),
            trace_span_ms=span_ns / 1_000_000.0,
            in_trace_ms=in_trace_ns / 1_000_000.0,
            in_trace_fraction=(in_trace_ns / span_ns if span_ns else 0.0),
            recorded_total_ms=recorded_total_ns / 1_000_000.0,
            by_name_ms=by_name_ms,
        )
    return summaries


def load_trace(report: str, nsys_bin: str = "nsys") -> TraceData:
    sqlite_path = ensure_sqlite(report, nsys_bin)
    series_sqlite_paths: list[Path] = []
    for candidate in discover_report_series(report):
        candidate_sqlite = ensure_sqlite(candidate, nsys_bin)
        if candidate_sqlite not in series_sqlite_paths:
            series_sqlite_paths.append(candidate_sqlite)
    if sqlite_path not in series_sqlite_paths:
        series_sqlite_paths.append(sqlite_path)
    ranges = load_projected_ranges(sqlite_path, nsys_bin)
    if any(item.kind == "phase" for item in ranges) and not any(
        item.kind == "step" for item in ranges
    ):
        # Graph-replay traces project phases but not steps; recover the step
        # hierarchy from CPU-side NVTX.  See load_cpu_step_ranges.
        for candidate in series_sqlite_paths:
            ranges.extend(load_cpu_step_ranges(candidate))
            if any(item.kind == "step" for item in ranges):
                break
    per_rank, windows = projection_to_rows(ranges)
    direct_phase_rows = sum(
        row["kind"] == "moe_phase"
        for rows in per_rank.values()
        for row in rows
    )
    (
        graph_rows,
        labeled_nodes,
        graph_gpu_ops,
        labeled_graph_gpu_ops,
        graph_diagnostics,
    ) = load_graph_phase_rows(
        sqlite_path,
        ranges,
        series_sqlite_paths,
    )
    if graph_diagnostics.get("cpu_steps"):
        d = graph_diagnostics
        print(
            "[graph-replay recovery] "
            f"CPU steps {d['cpu_steps']}/{d['total_steps']}; "
            f"steps with recovered phases {d['steps_with_recovered_phases']}; "
            f"phase ops via correlationId {d['phase_ops_via_correlation']}, "
            f"unassigned {d['phase_ops_unassigned']}, "
            f"multiply-assignable {d['phase_ops_multiply_assignable']}; "
            f"phases/step min {d['phases_per_step_min']} "
            f"median {d['phases_per_step_median']} "
            f"max {d['phases_per_step_max']}",
            file=sys.stderr,
        )
    graph_phase_rows = 0
    for tag, rows in graph_rows.items():
        existing = {
            (row["seq"], row["phase"], row.get("layer"))
            for row in per_rank.get(tag, [])
            if row["kind"] == "moe_phase"
        }
        for row in rows:
            key = (row["seq"], row["phase"], row.get("layer"))
            if key not in existing:
                per_rank.setdefault(tag, []).append(row)
                existing.add(key)
                graph_phase_rows += 1
    for rows in per_rank.values():
        rows.sort(key=lambda row: (row["seq"], row["kind"], row["phase"]))
    if graph_gpu_ops and not labeled_nodes:
        if direct_phase_rows:
            print(
                "[info] CUDA graph node activities were captured while MoE "
                "timing came from direct launches outside graph replay. Zero "
                "MoE-labeled graph nodes is expected when fused MoE is a "
                "PIECEWISE splitting op.",
                file=sys.stderr,
            )
        else:
            print(
                "[warn] CUDA graph node activities were captured, but no MoE "
                "nodes could be linked to phase NVTX. Enable the graph-metadata "
                "capture window (VLLM_MOE_NSYS_CAPTURE_GRAPHS=1).",
                file=sys.stderr,
            )
    return TraceData(
        report=str(Path(report).resolve()),
        sqlite_path=str(sqlite_path),
        per_rank=per_rank,
        overhead=load_profiler_overhead(sqlite_path, windows),
        projected_ranges=len(ranges),
        graph_phase_rows=graph_phase_rows,
        labeled_graph_nodes=labeled_nodes,
        graph_gpu_ops=graph_gpu_ops,
        labeled_graph_gpu_ops=labeled_graph_gpu_ops,
    )


def load_rows(report: str, nsys_bin: str = "nsys") -> dict[str, list[dict[str, Any]]]:
    """Compatibility helper used by ``plot_time_breakdown.py``."""
    return load_trace(report, nsys_bin).per_rank


def collect_step_classes(
    rows: Iterable[dict[str, Any]],
    decode_token_threshold: int,
    skip_first_steps: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Group projected phase ranges into matched decode/prefill steps."""
    steps: dict[int, dict[str, Any]] = {}
    for row in rows:
        seq = row["seq"]
        entry = steps.setdefault(
            seq,
            {
                "seq": seq,
                "total": None,
                "num_tokens": None,
                "phases": defaultdict(float),
            },
        )
        if row["kind"] == "model_forward":
            entry["total"] = row["ms"]
            entry["num_tokens"] = row["num_tokens"]
            entry["model_forward_gpu_ms"] = row.get("model_forward_gpu_ms")
            entry["moe_envelope_gpu_ms"] = row.get("moe_envelope_gpu_ms")
            entry["gpu_projection"] = row.get("gpu_projection", True)
        else:
            entry["phases"][row["phase"]] += row["ms"]

    # Retain a step when it carries valid recovered phase measurements even if
    # the model-forward GPU projection is unavailable.  Under CUDA graph replay
    # the forward range has no projection at all (see load_cpu_step_ranges), so
    # the old `total is not None` gate discarded the step AND every phase
    # measured under it -- which is how a trace with 115k recovered phases
    # produced zero analysable steps.
    matched = {
        seq: entry
        for seq, entry in steps.items()
        if entry["total"] is not None or entry["phases"]
    }
    ordered = [matched[seq] for seq in sorted(matched)]
    skipped = ordered[:skip_first_steps]
    kept = ordered[skip_first_steps:]
    return {
        "decode": [
            entry for entry in kept if entry["num_tokens"] <= decode_token_threshold
        ],
        "prefill": [
            entry for entry in kept if entry["num_tokens"] > decode_token_threshold
        ],
        "all": kept,
        "skipped": skipped,
    }


def summarize_rank(
    tag: str,
    rows: list[dict[str, Any]],
    decode_token_threshold: int,
    skip_first_steps: int = 0,
    emit: Callable[[str], None] = print,
) -> dict[str, dict[str, float | int]]:
    classes = collect_step_classes(rows, decode_token_threshold, skip_first_steps)
    matched = classes["all"]

    emit(f"\n===== {tag} =====")
    emit(
        f"steps with projected model forward: {len(matched)} "
        f"(decode {len(classes['decode'])}, prefill {len(classes['prefill'])})"
    )
    for entry in classes["skipped"]:
        emit(
            f"  skipped warmup step : {entry['total']:9.3f} ms "
            f"({entry['num_tokens']} tokens, "
            f"dispatch {entry['phases']['dispatch']:.3f} ms)"
        )

    result: dict[str, dict[str, float | int]] = {}
    for name in ("decode", "prefill", "all"):
        entries = classes[name]
        if not entries:
            continue
        total_ms = sum(entry["total"] for entry in entries)
        phase_ms = {
            phase: sum(entry["phases"][phase] for entry in entries)
            for phase in MOE_PHASES
        }
        moe_ms = sum(phase_ms.values())
        comm_ms = phase_ms["dispatch"] + phase_ms["combine"]
        comm_share_moe = comm_ms / moe_ms if moe_ms else 0.0
        comm_share_step = comm_ms / total_ms if total_ms else 0.0
        result[name] = {
            "steps": len(entries),
            "mean_step_gpu_ms": total_ms / len(entries),
            "dispatch_ms": phase_ms["dispatch"],
            "compute_ms": phase_ms["compute"],
            "combine_ms": phase_ms["combine"],
            "moe_share_step": moe_ms / total_ms if total_ms else 0.0,
            "comm_share_moe": comm_share_moe,
            "comm_share_step": comm_share_step,
        }

        emit(f"\n-- {name} ({len(entries)} steps) --")
        emit(f"  mean step GPU span : {total_ms / len(entries):9.3f} ms")
        for phase in MOE_PHASES:
            suffix = f" ({phase_ms[phase] / total_ms:6.1%} of step)" if total_ms else ""
            emit(f"  {phase:<9} total : {phase_ms[phase]:9.1f} ms{suffix}")
        if total_ms:
            emit(f"  MoE share of step : {moe_ms / total_ms:6.1%}")
        emit(f"  comm share of MoE : {comm_share_moe:6.1%}")
        emit(f"  comm share of step: {comm_share_step:6.1%}")
    return result


def emit_overhead(
    tag: str,
    overhead: ProfilerOverhead,
    emit: Callable[[str], None] = print,
) -> None:
    emit(f"\n--- Nsight profiling overhead ({tag}) ---")
    emit(f"  measured trace span       : {overhead.trace_span_ms:9.3f} ms")
    emit(
        f"  overhead inside trace span: {overhead.in_trace_ms:9.3f} ms "
        f"({overhead.in_trace_fraction:6.2%})"
    )
    emit(f"  all recorded overhead     : {overhead.recorded_total_ms:9.3f} ms")
    emit(f"  profiler overhead events  : {overhead.event_count:9d}")
    for name, duration_ms in sorted(
        overhead.by_name_ms.items(), key=lambda item: -item[1]
    )[:8]:
        emit(f"    {duration_ms:9.3f} ms  {name}")


def amdahl_table(
    comm_share: float,
    label: str,
    highlight: float | None,
    emit: Callable[[str], None] = print,
) -> None:
    emit(
        f"\nAmdahl ceiling ({label}, comm share c = {comm_share:.1%}): "
        "max speedup = 1 / (1 - c*z) for traffic reduction z"
    )
    grid = [value / 10 for value in range(1, 11)]
    if highlight is not None and highlight not in grid:
        grid = sorted(grid + [highlight])
    for reduction in grid:
        speedup = 1.0 / (1.0 - comm_share * reduction)
        marker = "  <-- --traffic-reduction" if reduction == highlight else ""
        emit(f"  z = {reduction:4.0%}: max step speedup {speedup:6.3f}x{marker}")


# ===========================================================================
# Interval-correct decomposition (multi-stream union arithmetic).
#
# The legacy path above sums NVTX-projected per-phase GPU *spans*; that is
# kept bit-compatible for existing consumers. Everything below classifies
# individual GPU ops and builds per-step interval unions across streams so
# overlap is never double counted. See utils/nsys_intervals.py for the
# category/field semantics.
# ===========================================================================

try:
    from utils import nsys_intervals as ni
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from utils import nsys_intervals as ni

NON_MOE_GROUPS = (
    "attention",
    "sampler",
    "norm_elementwise",
    "dense_gemm",
    "collective",
    "memcpy_other",
    "interstice_other",
    "unclassified",
)
MOE_GROUPS = (
    "comm_dispatch",
    "comm_combine",
    "expert_gemm",
    "expert_activation",
    "expert_other",
    "shared_expert",
    "moe_routing",
    "moe_layout",
    "moe_glue_dispatch",
    "moe_glue_compute",
    "moe_glue_combine",
    "moe_glue_step",
    "dummy_moe",
)

# Per-step metrics carried into stats blocks, per-step files, and paired
# deltas. Keys are ni.StepRecord.derived() entries (ns).
STEP_METRICS = (
    "wall",
    "cycle",
    "moe_wall",
    "moe_bubble",
    "comm_active",
    "comm_dispatch_active",
    "comm_combine_active",
    "comm_only",
    "comm_compute_overlap",
    "compute_active",
    "compute_only",
    "other_moe_active",
    "non_moe",
    "non_moe_excl",
    "non_moe_workload",
    "other_moe_excl",
    "interstice",
    "dummy_moe",
    "gpu_idle",
    "gpu_active",
)


@dataclass
class IntervalRank:
    tag: str
    pid: int
    tid: int
    kept: list[Any]  # ni.StepRecord, after --skip-first-steps
    skipped: list[Any]
    derived: dict[int, dict[str, int]]  # seq -> derived ns metrics
    window_overlaps: int
    assertion_errors: list[str]
    # Index-aligned with kept; entries are None where no sidecar forward
    # corresponds to that step (prefill steps, see align_sidecar_to_rank).
    sidecar: list[dict[str, Any] | None] | None = None
    # Identity of the DP rank this trace belongs to. Read straight from the
    # sidecar rows, which carry it on every line, so it survives even when
    # step alignment fails.
    dp_rank: int | None = None


@dataclass
class IntervalRun:
    label: str
    report: str
    ranks: list[IntervalRank]  # sorted by pid
    classifier: Any
    diagnostics: dict[str, Any]


def _class_of(record: Any, decode_token_threshold: int) -> str:
    return "decode" if record.tokens <= decode_token_threshold else "prefill"


def interval_analyze(
    report: str,
    nsys_bin: str,
    skip_first_steps: int,
    label: str,
) -> IntervalRun:
    sqlite_path = ensure_sqlite(report, nsys_bin)
    node_labels: dict[tuple[int, int], tuple[str, str]] = {}
    try:
        series = [
            ensure_sqlite(candidate, nsys_bin)
            for candidate in discover_report_series(report)
        ]
        node_labels = load_graph_node_labels(series or [sqlite_path])
    except Exception as exc:  # metadata-only helper; never fatal
        print(f"[warn] graph node labels unavailable: {exc}", file=sys.stderr)
    trace = ni.load_raw_trace(sqlite_path, node_labels)
    tables, classifier = ni.build_step_tables(trace)

    total_op_ns = {
        pid: sum(op[1] - op[0] for op in ops)
        for pid, ops in trace.ops_by_pid.items()
    }
    attributed_ns = 0
    ranks: list[IntervalRank] = []
    for tag in sorted(tables, key=lambda t: tables[t].pid):
        table = tables[tag]
        records = table.records
        attributed_ns += sum(
            sum(v for k, v in record.sums.items() if not k.startswith("group:"))
            for record in records
        )
        derived = {record.seq: record.derived() for record in records}
        ranks.append(
            IntervalRank(
                tag=tag,
                pid=table.pid,
                tid=table.tid,
                kept=records[skip_first_steps:],
                skipped=records[:skip_first_steps],
                derived=derived,
                window_overlaps=table.step_window_overlaps,
                assertion_errors=table.assertion_errors,
            )
        )

    # Instrumentation overhead as collected data (report table): nsys's own
    # PROFILER_OVERHEAD events inside each rank's analyzed step span, plus
    # the sidecar staging copies via their dedicated classifier group. The
    # docstring caveat stands: this quantifies in-trace tracer work, not an
    # end-to-end unprofiled slowdown.
    overhead_windows = {
        f"pid{rank.pid}": (rank.kept[0].cpu_start, rank.kept[-1].cpu_end)
        for rank in ranks
        if rank.kept
    }
    profiler_overhead = load_profiler_overhead(sqlite_path, overhead_windows)
    instrumentation: dict[str, dict] = {}
    for rank in ranks:
        if not rank.kept:
            continue
        n_steps = len(rank.kept)
        sidecar_ms_per_step = (
            sum(
                record.sums.get("group:sidecar_stage_copy", 0)
                for record in rank.kept
            )
            / n_steps
            / ni.NS_PER_MS
        )
        wall_ms_per_step = (
            sum(rank.derived[record.seq]["wall"] for record in rank.kept)
            / n_steps
            / ni.NS_PER_MS
        )
        overhead = profiler_overhead.get(f"pid{rank.pid}")
        instrumentation[rank.tag] = {
            "steps": n_steps,
            "sidecar_stage_copy_ms_per_step": sidecar_ms_per_step,
            "sidecar_share_of_step_wall": (
                sidecar_ms_per_step / wall_ms_per_step
                if wall_ms_per_step
                else 0.0
            ),
            "profiler_overhead_in_trace_fraction": (
                overhead.in_trace_fraction if overhead else None
            ),
            "profiler_overhead_ms_in_window": (
                overhead.in_trace_ms if overhead else None
            ),
            "profiler_overhead_events": (
                overhead.event_count if overhead else None
            ),
        }

    total_ns = sum(total_op_ns.values())
    unmatched_ns = sum(entry[1] for entry in classifier.unmatched.values())
    defaulted_ns = sum(entry[1] for entry in classifier.defaulted.values())
    diagnostics = {
        "instrumentation": instrumentation,
        "sqlite_path": str(sqlite_path),
        "total_gpu_op_ms": total_ns / ni.NS_PER_MS,
        "attributed_ms": attributed_ns / ni.NS_PER_MS,
        "unattributed_fraction": (
            (total_ns - attributed_ns) / total_ns if total_ns else 0.0
        ),
        "dropped_no_api_ops": trace.dropped_no_api,
        "dropped_no_api_ms": trace.dropped_no_api_ns / ni.NS_PER_MS,
        "skipped_other_thread_ops": trace.skipped_other_thread,
        "skipped_other_thread_ms": trace.skipped_other_thread_ns / ni.NS_PER_MS,
        "rule_fallback_ops": sum(e[0] for e in classifier.unmatched.values()),
        "rule_fallback_ms": unmatched_ns / ni.NS_PER_MS,
        # Names carried only by a per-location catch-all. Unlike
        # rule_fallback_* this can actually be nonzero, and a large value
        # means the rule table has stopped describing the workload.
        "rule_default_ops": sum(e[0] for e in classifier.defaulted.values()),
        "rule_default_ms": defaulted_ns / ni.NS_PER_MS,
        "rule_default_top": [
            {"location": loc, "name": nm, "count": e[0],
             "total_ms": e[1] / ni.NS_PER_MS}
            for (loc, nm), e in sorted(
                classifier.defaulted.items(), key=lambda kv: -kv[1][1]
            )[:10]
        ],
        "graph_ops": trace.graph_ops,
        "graph_ops_labelled": trace.graph_ops_labelled,
        "graph_label_coverage": (
            trace.graph_ops_labelled / trace.graph_ops if trace.graph_ops else 1.0
        ),
        "graph_moe_ops": trace.graph_moe_ops,
        "graph_moe_ops_unlabelled": trace.graph_moe_ops_unlabelled,
        "graph_moe_stranded_fraction": (
            trace.graph_moe_ops_unlabelled / trace.graph_moe_ops
            if trace.graph_moe_ops
            else 0.0
        ),
        "step_window_overlaps": {
            rank.tag: rank.window_overlaps for rank in ranks
        },
        "assertion_errors": [
            error for rank in ranks for error in rank.assertion_errors
        ],
    }
    return IntervalRun(
        label=label,
        report=str(Path(report).resolve()),
        ranks=ranks,
        classifier=classifier,
        diagnostics=diagnostics,
    )


def summarize_interval_class(
    records: list[Any], derived: dict[int, dict[str, int]]
) -> dict[str, Any]:
    """Class-level (decode/prefill/all) interval summary for one rank."""
    if not records:
        return {}
    ms = ni.NS_PER_MS

    def metric_values(key: str) -> list[float]:
        return [derived[record.seq][key] / ms for record in records]

    totals = {key: sum(metric_values(key)) for key in STEP_METRICS}
    spans = {
        phase: sum(record.phase_spans.get(phase, 0) for record in records) / ms
        for phase in MOE_PHASES
    }
    span_moe = sum(spans.values())
    span_comm = spans["dispatch"] + spans["combine"]
    wall_total = totals["wall"]

    group_sums = defaultdict(float)
    coarse_counts = defaultdict(int)
    memcpy_bytes = 0
    for record in records:
        for key, value in record.sums.items():
            if key.startswith("group:"):
                group_sums[key[len("group:"):]] += value / ms
        for key, value in record.counts.items():
            coarse_counts[key] += value
        memcpy_bytes += record.memcpy_bytes

    summary: dict[str, Any] = {
        "steps": len(records),
        # Legacy span semantics (kept bit-compatible with the historical
        # nvtx_gpu_proj pipeline).
        "mean_step_gpu_ms": wall_total / len(records),
        "dispatch_ms": spans["dispatch"],
        "compute_ms": spans["compute"],
        "combine_ms": spans["combine"],
        "moe_share_step": span_moe / wall_total if wall_total else 0.0,
        "comm_share_moe": span_comm / span_moe if span_moe else 0.0,
        "comm_share_step": span_comm / wall_total if wall_total else 0.0,
        # Interval-union fields (never double count across streams).
        "step_wall_ms": totals["wall"],
        "step_cycle_ms": totals["cycle"],
        "moe_wall_ms": totals["moe_wall"],
        "moe_bubble_ms": totals["moe_bubble"],
        "comm_active_ms": totals["comm_active"],
        "comm_dispatch_active_ms": totals["comm_dispatch_active"],
        "comm_combine_active_ms": totals["comm_combine_active"],
        "comm_only_ms": totals["comm_only"],
        "comm_compute_overlap_ms": totals["comm_compute_overlap"],
        "compute_active_ms": totals["compute_active"],
        "compute_only_ms": totals["compute_only"],
        "other_moe_active_ms": totals["other_moe_active"],
        # Exclusive wall-partition components (comm_only + overlap +
        # compute_only + other_moe_excl + non_moe_excl + gpu_idle = wall):
        "other_moe_excl_ms": totals["other_moe_excl"],
        "non_moe_excl_ms": totals["non_moe_excl"],
        "non_moe_ms": totals["non_moe"],
        "interstice_ms": totals["interstice"],
        "dummy_moe_ms": totals["dummy_moe"],
        "gpu_idle_ms": totals["gpu_idle"],
        "comm_share_moe_active": (
            totals["comm_active"]
            / (totals["comm_active"] + totals["compute_active"] + totals["other_moe_active"])
            if totals["comm_active"] else 0.0
        ),
        "comm_only_share_step": (
            totals["comm_only"] / wall_total if wall_total else 0.0
        ),
        "non_moe_breakdown_sum_ms": {
            group: group_sums.get(group, 0.0) for group in NON_MOE_GROUPS
        },
        "moe_breakdown_sum_ms": {
            group: group_sums.get(group, 0.0) for group in MOE_GROUPS
        },
        "op_counts": dict(coarse_counts),
        "memcpy_bytes": memcpy_bytes,
        "tokens_per_step_stats": ni.stats_block(
            [float(record.tokens) for record in records]
        ),
    }
    for key, name in (
        ("wall", "step_gpu_ms_stats"),
        ("cycle", "step_cycle_ms_stats"),
        ("moe_wall", "moe_wall_ms_stats"),
        ("comm_active", "comm_active_ms_stats"),
        ("comm_only", "comm_only_ms_stats"),
        ("compute_active", "compute_active_ms_stats"),
        ("compute_only", "compute_only_ms_stats"),
        ("comm_compute_overlap", "comm_compute_overlap_ms_stats"),
        ("moe_bubble", "moe_bubble_ms_stats"),
        ("other_moe_active", "other_moe_active_ms_stats"),
        ("non_moe", "non_moe_ms_stats"),
        ("interstice", "interstice_ms_stats"),
    ):
        summary[name] = ni.stats_block(metric_values(key))
    return summary


def interval_rank_classes(
    rank: IntervalRank, decode_token_threshold: int
) -> dict[str, list[Any]]:
    classes: dict[str, list[Any]] = {"decode": [], "prefill": [], "all": []}
    for record in rank.kept:
        classes["all"].append(record)
        classes[_class_of(record, decode_token_threshold)].append(record)
    return classes


# ---------------------------------------------------------------------------
# Cross-rank comm skew (HT dispatch/combine kernels spin-wait; aligning the
# two ranks' windows in the shared session timebase separates skew from
# transfer). Positive skew = this rank started after rank 0.
# ---------------------------------------------------------------------------


def compute_skew(run: IntervalRun) -> dict[str, Any] | None:
    if len(run.ranks) < 2:
        return None
    reference = run.ranks[0]
    result: dict[str, Any] = {}
    for other in run.ranks[1:]:
        matched = ni.match_steps_by_time(reference.kept, other.kept)
        per_step_disp: list[float] = []
        per_step_comb: list[float] = []
        per_step_disp_signed: list[float] = []
        for index_a, index_b in matched:
            rec_a = reference.kept[index_a]
            rec_b = other.kept[index_b]
            layer_deltas_d: list[float] = []
            layer_deltas_c: list[float] = []
            for layer, windows_b in rec_b.layer_comm.items():
                windows_a = rec_a.layer_comm.get(layer)
                if windows_a is None:
                    continue
                if (
                    windows_a["dispatch"][0] is not None
                    and windows_b["dispatch"][0] is not None
                ):
                    layer_deltas_d.append(
                        (windows_b["dispatch"][0] - windows_a["dispatch"][0])
                        / ni.NS_PER_MS
                    )
                if (
                    windows_a["combine"][0] is not None
                    and windows_b["combine"][0] is not None
                ):
                    layer_deltas_c.append(
                        (windows_b["combine"][0] - windows_a["combine"][0])
                        / ni.NS_PER_MS
                    )
            if layer_deltas_d:
                per_step_disp.append(
                    sum(abs(d) for d in layer_deltas_d) / len(layer_deltas_d)
                )
                per_step_disp_signed.append(
                    sum(layer_deltas_d) / len(layer_deltas_d)
                )
            if layer_deltas_c:
                per_step_comb.append(
                    sum(abs(d) for d in layer_deltas_c) / len(layer_deltas_c)
                )
        result[f"{reference.tag}->{other.tag}"] = {
            "dispatch_start_abs_skew_ms_stats": ni.stats_block(per_step_disp),
            "dispatch_start_signed_skew_ms_stats": ni.stats_block(
                per_step_disp_signed
            ),
            "combine_start_abs_skew_ms_stats": ni.stats_block(per_step_comb),
        }
    return result


# ---------------------------------------------------------------------------
# Per-step machine-readable output
# ---------------------------------------------------------------------------

PER_STEP_COLUMNS = (
    "rank",
    "phase",
    "step_id",
    "tokens",
    "step_start_ns",
    "step_end_ns",
    "step_wall_ms",
    "step_cycle_ms",
    "moe_start_ns",
    "moe_end_ns",
    "moe_wall_ms",
    "dispatch_sum_ms",
    "combine_sum_ms",
    "compute_sum_ms",
    "comm_active_ms",
    "comm_dispatch_active_ms",
    "comm_combine_active_ms",
    "compute_active_ms",
    "comm_compute_overlap_ms",
    "comm_only_ms",
    "compute_only_ms",
    "other_moe_active_ms",
    "other_moe_excl_ms",
    "moe_bubble_ms",
    "non_moe_ms",
    "non_moe_excl_ms",
    "non_moe_attention_ms",
    "non_moe_sampler_ms",
    "non_moe_other_ms",
    "interstice_ms",
    "dummy_moe_ms",
    "gpu_idle_ms",
    "non_moe_kernels",
    "non_moe_crc",
    "tokens_dispatched",
    "tokens_remote",
    "bytes_estimated",
)


def per_step_rows(
    run: IntervalRun, decode_token_threshold: int
) -> list[dict[str, Any]]:
    ms = ni.NS_PER_MS
    rows: list[dict[str, Any]] = []
    for rank in run.ranks:
        for index, record in enumerate(rank.kept):
            d = rank.derived[record.seq]
            envs = [
                (lo, hi) for lo, hi in record.layer_env.values() if hi > lo
            ]
            sums = record.sums
            sidecar = (
                rank.sidecar[index]
                if rank.sidecar is not None and index < len(rank.sidecar)
                else None
            )
            attention = sums.get("group:attention", 0) / ms
            sampler = sums.get("group:sampler", 0) / ms
            non_moe_named = attention + sampler
            non_moe_total_sum = sum(
                sums.get("group:" + group, 0) for group in NON_MOE_GROUPS
            ) / ms
            rows.append(
                {
                    "rank": rank.tag,
                    "phase": _class_of(record, decode_token_threshold),
                    "step_id": record.seq,
                    "tokens": record.tokens,
                    "step_start_ns": record.gpu_start,
                    "step_end_ns": record.gpu_end,
                    "step_wall_ms": d["wall"] / ms,
                    "step_cycle_ms": d["cycle"] / ms,
                    "moe_start_ns": min(s for s, _ in envs) if envs else -1,
                    "moe_end_ns": max(e for _, e in envs) if envs else -1,
                    "moe_wall_ms": d["moe_wall"] / ms,
                    "dispatch_sum_ms": record.phase_spans.get("dispatch", 0) / ms,
                    "combine_sum_ms": record.phase_spans.get("combine", 0) / ms,
                    "compute_sum_ms": record.phase_spans.get("compute", 0) / ms,
                    "comm_active_ms": d["comm_active"] / ms,
                    "comm_dispatch_active_ms": d["comm_dispatch_active"] / ms,
                    "comm_combine_active_ms": d["comm_combine_active"] / ms,
                    "compute_active_ms": d["compute_active"] / ms,
                    "comm_compute_overlap_ms": d["comm_compute_overlap"] / ms,
                    "comm_only_ms": d["comm_only"] / ms,
                    "compute_only_ms": d["compute_only"] / ms,
                    "other_moe_active_ms": d["other_moe_active"] / ms,
                    "other_moe_excl_ms": d["other_moe_excl"] / ms,
                    "moe_bubble_ms": d["moe_bubble"] / ms,
                    "non_moe_ms": d["non_moe"] / ms,
                    "non_moe_excl_ms": d["non_moe_excl"] / ms,
                    "non_moe_attention_ms": attention,
                    "non_moe_sampler_ms": sampler,
                    "non_moe_other_ms": max(non_moe_total_sum - non_moe_named, 0.0),
                    "interstice_ms": d["interstice"] / ms,
                    "dummy_moe_ms": d["dummy_moe"] / ms,
                    "gpu_idle_ms": d["gpu_idle"] / ms,
                    "non_moe_kernels": record.non_moe_kernels,
                    "non_moe_crc": record.non_moe_crc,
                    "tokens_dispatched": (
                        sidecar["tokens_dispatched"] if sidecar else ""
                    ),
                    "tokens_remote": sidecar["tokens_remote"] if sidecar else "",
                    "bytes_estimated": sidecar["bytes_wire"] if sidecar else "",
                }
            )
    return rows


def write_per_step_file(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PER_STEP_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in PER_STEP_COLUMNS})


# ---------------------------------------------------------------------------
# HT token/byte sidecar ingestion (produced by
# vllm/model_executor/layers/fused_moe/deepep_stats_logger.py)
# ---------------------------------------------------------------------------


def load_sidecar_files(spec: str) -> dict[int, list[dict[str, Any]]]:
    """Load sidecar JSONL rows grouped into per-forward records per pid.

    ``spec`` is a file, a directory (all ``*.jsonl`` / ``*.jsonl.gz``
    inside), or a glob.
    Returns {pid: [forward, ...]} where each forward aggregates one MoE
    model forward: {"seq", "dummy", "tokens", "tokens_dispatched",
    "tokens_remote", "bytes_remote", "bytes_wire", "recv_rows"}.
    """
    root = Path(spec)
    if root.is_dir():
        files = sorted(root.glob("*.jsonl*"))
    elif root.exists():
        files = [root]
    else:
        files = sorted(root.parent.glob(root.name))
    if not files:
        raise FileNotFoundError(f"No sidecar files match {spec!r}")

    by_pid: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for file_path in files:
        opener = gzip.open if file_path.suffix == ".gz" else open
        with opener(file_path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                pid = int(row.get("pid", -1))
                seq = int(row["seq"])
                row_is_dummy = bool(row.get("dummy"))
                missing = [
                    field
                    for field in ("send_to_rank", "recv_rows")
                    if row.get(field) is None
                ]
                if missing and not row_is_dummy:
                    raise ValueError(
                        "Incomplete DeepEP sidecar row at "
                        f"{file_path}:{line_number} (pid={pid}, seq={seq}, "
                        f"layer={row.get('layer')!r}): missing "
                        f"{', '.join(missing)}; profiling data must not be "
                        "treated as zero"
                    )
                forward = by_pid[pid].setdefault(
                    seq,
                    {
                        "seq": seq,
                        "dp_rank": (
                            int(row["dp_rank"])
                            if row.get("dp_rank") is not None
                            else None
                        ),
                        "dummy": False,
                        "tokens": int(row["send_rows"]),
                        "tokens_dispatched": 0,
                        "tokens_remote": 0,
                        "bytes_remote": 0,
                        "bytes_wire": 0,
                        "recv_rows": 0,
                        "layers": 0,
                    },
                )
                forward["dummy"] = forward["dummy"] or row_is_dummy
                send_to_rank = row.get("send_to_rank")
                ep_rank = int(row.get("ep_rank", 0))
                token_bytes = int(row.get("token_bytes", 0))
                forward["layers"] += 1
                recv_rows = row.get("recv_rows")
                if recv_rows is not None:
                    forward["recv_rows"] += int(recv_rows)
                if send_to_rank is not None:
                    dispatched = sum(int(v) for v in send_to_rank)
                    remote = dispatched - int(send_to_rank[ep_rank])
                    forward["tokens_dispatched"] += dispatched
                    forward["tokens_remote"] += remote
                    forward["bytes_remote"] += remote * token_bytes
                    # dispatch payload + combine return for the same tokens
                    forward["bytes_wire"] += 2 * remote * token_bytes
    return {
        pid: [forwards[seq] for seq in sorted(forwards)]
        for pid, forwards in by_pid.items()
    }


def align_sidecar_to_rank(
    rank: IntervalRank, forwards: list[dict[str, Any]]
) -> tuple[bool, str]:
    """Match the trace's kept-step token sequence to a contiguous run of the
    sidecar's real (non-dummy) forwards. Returns (ok, detail)."""
    real = [forward for forward in forwards if not forward["dummy"]]
    trace_tokens = [record.tokens for record in rank.kept]
    side_tokens = [forward["tokens"] for forward in real]
    n = len(trace_tokens)
    if n == 0 or not side_tokens:
        return False, (
            f"sidecar has {len(side_tokens)} real forwards, trace has {n} steps"
        )

    def window(length: int) -> list[int]:
        """Offsets where the trace's trailing `length` steps match."""
        tail = trace_tokens[n - length:]
        return [
            offset
            for offset in range(len(side_tokens) - length + 1)
            if side_tokens[offset:offset + length] == tail
        ]

    if len(side_tokens) >= n:
        matches = window(n)
        if matches:
            offset = matches[-1]
            rank.sidecar = list(real[offset:offset + n])
            ambiguous = (
                "" if len(matches) == 1 else f" ({len(matches)} matches; used last)"
            )
            return True, f"aligned at sidecar forward offset {offset}{ambiguous}"

    # A prefill step drives several MoE micro-batches, so one trace step maps
    # to several sidecar forwards and the token counts cannot line up over the
    # prefill head (trace shows e.g. 16384, sidecar never exceeds the
    # micro-batch size). The decode tail is 1:1, so fall back to the longest
    # trailing run that does match and leave the head unaligned rather than
    # discarding the whole rank's byte accounting.
    best_length, best_offset = 0, None
    for length in range(min(n, len(side_tokens)), 0, -1):
        matches = window(length)
        if matches:
            best_length, best_offset = length, matches[-1]
            break
    if not best_length:
        return False, "no contiguous sidecar window matches the step token sequence"

    aligned = real[best_offset:best_offset + best_length]
    rank.sidecar = [None] * (n - best_length) + list(aligned)
    return True, (
        f"aligned trailing {best_length}/{n} steps at sidecar forward offset "
        f"{best_offset}; leading {n - best_length} step(s) unaligned "
        "(prefill micro-batching)"
    )


# ---------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------


def _delta_stats(deltas: list[float]) -> dict[str, Any]:
    block = ni.stats_block(deltas)
    if deltas:
        block["frac_negative"] = sum(1 for d in deltas if d < 0) / len(deltas)
        block["frac_positive"] = sum(1 for d in deltas if d > 0) / len(deltas)
    return block


def paired_compare(
    run_a: IntervalRun,
    run_b: IntervalRun,
    decode_token_threshold: int,
    nonmoe_gate_ms: float,
    run_meta: dict[str, dict[str, Any]],
    emit: Callable[[str], None],
    trim_head: int = 0,
    trim_tail: int = 0,
) -> dict[str, Any]:
    """Per-step paired deltas (B - A) with validity gates."""
    ms = ni.NS_PER_MS
    result: dict[str, Any] = {
        "a": {
            "label": run_a.label,
            "report": run_a.report,
            "instrumentation": run_a.diagnostics.get("instrumentation"),
        },
        "b": {
            "label": run_b.label,
            "report": run_b.report,
            "instrumentation": run_b.diagnostics.get("instrumentation"),
        },
        "trim_head": trim_head,
        "trim_tail": trim_tail,
        "gates": {},
        "rank_pairs": {},
    }
    gates: dict[str, dict[str, Any]] = result["gates"]

    def set_gate(name: str, ok: bool | None, detail: str) -> None:
        gates[name] = {"pass": ok, "detail": detail}

    if len(run_a.ranks) != len(run_b.ranks):
        set_gate(
            "rank_count",
            False,
            f"{len(run_a.ranks)} ranks vs {len(run_b.ranks)}",
        )
        return result
    set_gate("rank_count", True, f"{len(run_a.ranks)} ranks in both runs")

    # Rank identity: engine-core pid order is a spawn race, so the DP rank
    # holding a given prompt shard can differ between runs. Pair ranks by
    # their per-step token sequences (the shard fingerprint), not pid order.
    if 1 < len(run_b.ranks) <= 6:
        import itertools

        def signature(rank: IntervalRank) -> tuple:
            # tokens alone cannot distinguish shards once every decode step
            # has the same batch size; the non-MoE kernel CRC (attention
            # shapes) identifies the shard even then.
            return tuple(
                (record.tokens, record.non_moe_crc) for record in rank.kept
            )

        a_signatures = [signature(rank) for rank in run_a.ranks]
        best_cost, best_perm = None, tuple(range(len(run_b.ranks)))
        for perm in itertools.permutations(range(len(run_b.ranks))):
            cost = 0
            for a_sig, b_index in zip(a_signatures, perm):
                b_sig = signature(run_b.ranks[b_index])
                cost += abs(len(a_sig) - len(b_sig)) + sum(
                    1 for x, y in zip(a_sig, b_sig) if x != y
                )
            if best_cost is None or cost < best_cost:
                best_cost, best_perm = cost, perm
        if best_perm != tuple(range(len(run_b.ranks))):
            run_b = IntervalRun(
                label=run_b.label, report=run_b.report,
                ranks=[run_b.ranks[i] for i in best_perm],
                classifier=run_b.classifier, diagnostics=run_b.diagnostics,
            )
        result["rank_pairing"] = {
            "b_permutation": list(best_perm),
            "token_mismatch_cost": best_cost,
            "note": "B ranks reordered to match A prompt shards by per-step "
            "token sequence" if best_perm != tuple(range(len(run_b.ranks)))
            else "pid order already matched",
        }

    if trim_head or trim_tail:
        # The nsys capture edge / racy prefill flight can differ at either
        # end of a trace; trimming the same count from BOTH runs keeps index
        # pairing meaningful. Trims run AFTER rank pairing (the trimmed-off
        # head steps are what makes shards distinguishable) and are
        # reported, never silent.
        def _trim(rank: IntervalRank) -> IntervalRank:
            end = len(rank.kept) - trim_tail
            return IntervalRank(
                tag=rank.tag,
                pid=rank.pid,
                tid=rank.tid,
                kept=rank.kept[trim_head:end],
                skipped=rank.skipped,
                derived=rank.derived,
                window_overlaps=rank.window_overlaps,
                assertion_errors=rank.assertion_errors,
                sidecar=(
                    rank.sidecar[trim_head:end]
                    if rank.sidecar is not None
                    else None
                ),
                dp_rank=rank.dp_rank,
            )

        run_a = IntervalRun(
            label=run_a.label, report=run_a.report,
            ranks=[_trim(rank) for rank in run_a.ranks],
            classifier=run_a.classifier, diagnostics=run_a.diagnostics,
        )
        run_b = IntervalRun(
            label=run_b.label, report=run_b.report,
            ranks=[_trim(rank) for rank in run_b.ranks],
            classifier=run_b.classifier, diagnostics=run_b.diagnostics,
        )

    # Preemption / recompute: only recoverable from driver metadata.
    preempt_details = []
    preempt_ok: bool | None = None
    for label, run in (("a", run_a), ("b", run_b)):
        meta = run_meta.get(label) or run_meta.get(run.label)
        if meta is None:
            preempt_details.append(f"{run.label}: no run-meta provided")
        else:
            count = meta.get("preemptions")
            preempt_details.append(f"{run.label}: preemptions={count}")
            ok = count == 0
            preempt_ok = ok if preempt_ok is None else (preempt_ok and ok)
    set_gate("zero_preemption", preempt_ok, "; ".join(preempt_details))

    # Everything below reads only indices [0, min(n_a, n_b)), so a trace that
    # caught one extra drain step at the tail contributes nothing to any
    # delta. Gate on the aligned prefix rather than raw length equality; a gap
    # wider than one step means the arms really did diverge and is still a
    # hard failure.
    step_count_tolerance = 1
    counts_ok = True
    tokens_ok = True
    crc_ok = True
    all_wall_deltas: list[float] = []
    per_index_wall: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)

    for pair_index, (rank_a, rank_b) in enumerate(zip(run_a.ranks, run_b.ranks)):
        pair_tag = f"rankpair{pair_index}"
        n_a, n_b = len(rank_a.kept), len(rank_b.kept)
        if abs(n_a - n_b) > step_count_tolerance:
            counts_ok = False
        n = min(n_a, n_b)
        token_mismatches = [
            index
            for index in range(n)
            if rank_a.kept[index].tokens != rank_b.kept[index].tokens
        ]
        crc_mismatches = [
            index
            for index in range(n)
            if rank_a.kept[index].non_moe_crc != rank_b.kept[index].non_moe_crc
        ]
        if token_mismatches:
            tokens_ok = False
        if crc_mismatches:
            crc_ok = False

        deltas: dict[str, list[float]] = defaultdict(list)
        decode_indexes: list[int] = []
        for index in range(n):
            rec_a, rec_b = rank_a.kept[index], rank_b.kept[index]
            d_a = rank_a.derived[rec_a.seq]
            d_b = rank_b.derived[rec_b.seq]
            if (
                _class_of(rec_a, decode_token_threshold) == "decode"
                and _class_of(rec_b, decode_token_threshold) == "decode"
            ):
                decode_indexes.append(index)
            for key in STEP_METRICS:
                deltas[key].append((d_b[key] - d_a[key]) / ms)
            per_index_wall[index][f"a{pair_index}"] = (
                d_a["wall"] / ms,
                d_a["moe_wall"] / ms,
            )
            per_index_wall[index][f"b{pair_index}"] = (
                d_b["wall"] / ms,
                d_b["moe_wall"] / ms,
            )

        pair_result: dict[str, Any] = {
            "a_rank": rank_a.tag,
            "b_rank": rank_b.tag,
            "a_dp_rank": rank_a.dp_rank,
            "b_dp_rank": rank_b.dp_rank,
            "steps_a": n_a,
            "steps_b": n_b,
            "aligned_steps": n,
            "decode_steps": len(decode_indexes),
            "token_mismatches": len(token_mismatches),
            "first_token_mismatch": token_mismatches[0] if token_mismatches else None,
            "crc_mismatches": len(crc_mismatches),
            "first_crc_mismatch": crc_mismatches[0] if crc_mismatches else None,
            "delta_stats": {},
            "delta_stats_decode": {},
        }
        for key, values in deltas.items():
            pair_result["delta_stats"][key] = _delta_stats(values)
            pair_result["delta_stats_decode"][key] = _delta_stats(
                [values[i] for i in decode_indexes]
            )
        all_wall_deltas.extend(deltas["wall"])

        # Accounting on decode means: exact identity and task-style form.
        def mean_of(
            key: str,
            current_deltas: dict[str, list[float]] = deltas,
            current_decode_indexes: list[int] = decode_indexes,
        ) -> float:
            values = [
                current_deltas[key][i] for i in current_decode_indexes
            ]
            return sum(values) / len(values) if values else 0.0

        exact = {
            "d_step_wall": mean_of("wall"),
            "d_comm_only": mean_of("comm_only"),
            "d_compute_active": mean_of("compute_active"),
            "d_other_moe_excl": mean_of("other_moe_excl"),
            "d_non_moe_excl": mean_of("non_moe_excl"),
            "d_gpu_idle": mean_of("gpu_idle"),
        }
        exact["residual"] = exact["d_step_wall"] - (
            exact["d_comm_only"]
            + exact["d_compute_active"]
            + exact["d_other_moe_excl"]
            + exact["d_non_moe_excl"]
            + exact["d_gpu_idle"]
        )
        approx = {
            "d_step_wall": mean_of("wall"),
            "d_comm_only": mean_of("comm_only"),
            "d_overlap": mean_of("comm_compute_overlap"),
            "d_other_moe": mean_of("other_moe_active"),
            "d_bubble": mean_of("moe_bubble"),
            "d_non_moe": mean_of("non_moe"),
        }
        approx["residual"] = approx["d_step_wall"] - (
            approx["d_comm_only"]
            + approx["d_overlap"]
            + approx["d_other_moe"]
            + approx["d_bubble"]
            + approx["d_non_moe"]
        )
        pair_result["accounting_exact_decode_mean_ms"] = exact
        pair_result["accounting_task_decode_mean_ms"] = approx

        # Byte attribution from sidecars, when aligned on both sides.
        if rank_a.sidecar is not None and rank_b.sidecar is not None:
            byte_rows = []
            for index in decode_indexes:
                side_a = rank_a.sidecar[index]
                side_b = rank_b.sidecar[index]
                if side_a is None or side_b is None:
                    # Unaligned prefill head; no byte counts to attribute.
                    continue
                d_a = rank_a.derived[rank_a.kept[index].seq]
                d_b = rank_b.derived[rank_b.kept[index].seq]
                byte_rows.append(
                    {
                        "d_bytes_wire": side_b["bytes_wire"] - side_a["bytes_wire"],
                        "d_tokens_remote": side_b["tokens_remote"]
                        - side_a["tokens_remote"],
                        "a_bytes_wire": side_a["bytes_wire"],
                        "a_comm_active_ms": d_a["comm_active"] / ms,
                        "d_comm_active_ms": (d_b["comm_active"] - d_a["comm_active"])
                        / ms,
                    }
                )
            total_a_bytes = sum(row["a_bytes_wire"] for row in byte_rows)
            total_a_comm = sum(row["a_comm_active_ms"] for row in byte_rows)
            bandwidth_a = total_a_bytes / total_a_comm if total_a_comm else 0.0
            mean_d_bytes = (
                sum(row["d_bytes_wire"] for row in byte_rows) / len(byte_rows)
                if byte_rows
                else 0.0
            )
            mean_d_comm = (
                sum(row["d_comm_active_ms"] for row in byte_rows) / len(byte_rows)
                if byte_rows
                else 0.0
            )
            predicted = mean_d_bytes / bandwidth_a if bandwidth_a else 0.0
            pair_result["byte_attribution_decode"] = {
                "baseline_effective_bandwidth_GBps": bandwidth_a / 1e6,
                "mean_d_wire_bytes": mean_d_bytes,
                "mean_d_tokens_remote": (
                    sum(row["d_tokens_remote"] for row in byte_rows)
                    / len(byte_rows)
                    if byte_rows
                    else 0.0
                ),
                "mean_d_comm_active_ms": mean_d_comm,
                "volume_predicted_d_comm_ms": predicted,
                "skew_latency_residual_ms": mean_d_comm - predicted,
            }
        result["rank_pairs"][pair_tag] = pair_result

    set_gate(
        "step_counts_equal",
        counts_ok,
        f"tolerance {step_count_tolerance} step (deltas are computed on the "
        f"aligned prefix); "
        + "; ".join(
            f"{p['a_rank']}={p['steps_a']} vs {p['b_rank']}={p['steps_b']}"
            for p in result["rank_pairs"].values()
        ),
    )
    set_gate(
        "per_step_tokens_identical",
        tokens_ok,
        "; ".join(
            f"{tag}: {p['token_mismatches']} mismatches"
            for tag, p in result["rank_pairs"].items()
        ),
    )
    set_gate(
        "non_moe_kernel_signature_identical",
        crc_ok,
        "; ".join(
            f"{tag}: {p['crc_mismatches']} mismatches"
            for tag, p in result["rank_pairs"].items()
        ),
    )
    # Gate on the router-independent workload groups (attention/dense-GEMM/
    # sampler/memcpy): generic elementwise names can carry router-adjacent
    # glue in either run, so full non-MoE is reported but not gated.
    worst_workload = max(
        (
            abs(pair["delta_stats_decode"].get("non_moe_workload", {}).get("mean", 0.0))
            for pair in result["rank_pairs"].values()
        ),
        default=0.0,
    )
    worst_nonmoe = max(
        (
            abs(pair["delta_stats_decode"].get("non_moe", {}).get("mean", 0.0))
            for pair in result["rank_pairs"].values()
        ),
        default=0.0,
    )
    set_gate(
        "non_moe_delta_within_noise",
        worst_workload <= nonmoe_gate_ms,
        f"max |mean d(attention+gemm+sampler+memcpy)| = {worst_workload:.4f} ms "
        f"(threshold {nonmoe_gate_ms} ms); full d_non_moe = {worst_nonmoe:.4f} ms "
        "(informational: generic elementwise may carry router glue)",
    )
    dummy_ms = {
        run.label: sum(
            rank.derived[record.seq]["dummy_moe"]
            for rank in run.ranks
            for record in rank.kept
        )
        / ms
        for run in (run_a, run_b)
    }
    set_gate(
        "dummy_forwards",
        None,
        "dummy-forward MoE GPU time (informational): "
        + ", ".join(f"{k}={v:.1f} ms" for k, v in dummy_ms.items()),
    )

    hard_gates = (
        "rank_count",
        "step_counts_equal",
        "per_step_tokens_identical",
        "non_moe_kernel_signature_identical",
        "non_moe_delta_within_noise",
    )
    result["valid"] = all(gates[g]["pass"] for g in hard_gates)
    if gates["zero_preemption"]["pass"] is False:
        result["valid"] = False

    # Critical-rank view (only meaningful with >1 rank).
    if len(run_a.ranks) > 1:
        crit: dict[str, Any] = {}
        for run_key, run in (("a", run_a), ("b", run_b)):
            frac = defaultdict(int)
            crit_wall: list[float] = []
            crit_moe: list[float] = []
            base = run.ranks[0]
            # Time-matched cross-rank step tuples (capture boundaries can be
            # one step apart per rank, so index pairing is not safe here).
            maps = [
                dict(ni.match_steps_by_time(base.kept, rank.kept))
                for rank in run.ranks[1:]
            ]
            common = [
                index
                for index in range(len(base.kept))
                if all(index in m for m in maps)
            ]
            for index in common:
                walls = []
                for rank_index, rank in enumerate(run.ranks):
                    local = (
                        index if rank_index == 0 else maps[rank_index - 1][index]
                    )
                    record = rank.kept[local]
                    walls.append(
                        (
                            rank.derived[record.seq]["wall"] / ms,
                            rank.derived[record.seq]["moe_wall"] / ms,
                            rank.tag,
                        )
                    )
                wall, moe, tag = max(walls)
                frac[tag] += 1
                crit_wall.append(wall)
                crit_moe.append(moe)
            n = max(len(common), 1)
            crit[run_key] = {
                "critical_fraction": {
                    tag: count / n for tag, count in sorted(frac.items())
                },
                "mean_critical_step_wall_ms": (
                    sum(crit_wall) / len(crit_wall) if crit_wall else 0.0
                ),
                "mean_critical_moe_wall_ms": (
                    sum(crit_moe) / len(crit_moe) if crit_moe else 0.0
                ),
                "critical_wall_series": crit_wall,
            }
        series_a = crit["a"].pop("critical_wall_series")
        series_b = crit["b"].pop("critical_wall_series")
        n = min(len(series_a), len(series_b))
        crit["delta_critical_wall_ms_stats"] = _delta_stats(
            [series_b[i] - series_a[i] for i in range(n)]
        )
        result["critical_rank"] = crit

    # --- textual report -----------------------------------------------------
    emit("\n======== paired comparison (B - A) ========")
    emit(f"A = {run_a.label}: {run_a.report}")
    emit(f"B = {run_b.label}: {run_b.report}")
    emit("\n-- validity gates --")
    for name, gate in gates.items():
        status = {True: "PASS", False: "FAIL", None: "INFO"}[gate["pass"]]
        emit(f"  [{status}] {name}: {gate['detail']}")
    if not result["valid"]:
        emit(
            "\nGATES FAILED: the runs are not step-identical. Deltas below "
            "are reported for diagnosis only and MUST NOT be interpreted "
            "as router effect."
        )
    for tag, pair in result["rank_pairs"].items():
        emit(
            f"\n-- {tag}: {pair['a_rank']} vs {pair['b_rank']} "
            f"({pair['decode_steps']} decode steps of {pair['aligned_steps']}) --"
        )
        emit(
            f"  {'metric':<22}{'mean d':>10}{'p50':>10}{'p90':>10}"
            f"{'p99':>10}{'frac<0':>9}"
        )
        for key in (
            "wall",
            "cycle",
            "moe_wall",
            "comm_active",
            "comm_only",
            "comm_compute_overlap",
            "compute_active",
            "other_moe_active",
            "moe_bubble",
            "non_moe",
            "gpu_idle",
        ):
            stats = pair["delta_stats_decode"].get(key, {})
            if stats.get("n"):
                emit(
                    f"  {key:<22}{stats['mean']:>10.3f}{stats['p50']:>10.3f}"
                    f"{stats['p90']:>10.3f}{stats['p99']:>10.3f}"
                    f"{stats['frac_negative']:>9.2%}"
                )
        exact = pair["accounting_exact_decode_mean_ms"]
        approx = pair["accounting_task_decode_mean_ms"]
        emit("  accounting (decode means, ms):")
        emit(
            "    exact: d_wall = d_comm_only + d_compute_active + "
            "d_other_moe_excl + d_non_moe_excl + d_gpu_idle + residual"
        )
        emit(
            f"           {exact['d_step_wall']:.3f} = {exact['d_comm_only']:.3f}"
            f" + {exact['d_compute_active']:.3f} + {exact['d_other_moe_excl']:.3f}"
            f" + {exact['d_non_moe_excl']:.3f} + {exact['d_gpu_idle']:.3f}"
            f" + {exact['residual']:.3f}"
        )
        emit(
            "    task:  d_wall = d_comm_only + d_overlap + d_other_moe + "
            "d_bubble + d_non_moe + residual"
        )
        emit(
            f"           {approx['d_step_wall']:.3f} = {approx['d_comm_only']:.3f}"
            f" + {approx['d_overlap']:.3f} + {approx['d_other_moe']:.3f}"
            f" + {approx['d_bubble']:.3f} + {approx['d_non_moe']:.3f}"
            f" + {approx['residual']:.3f}"
        )
        bytes_attr = pair.get("byte_attribution_decode")
        if bytes_attr:
            emit("  byte attribution (decode means):")
            emit(
                f"    baseline effective bandwidth "
                f"{bytes_attr['baseline_effective_bandwidth_GBps']:.2f} GB/s; "
                f"d_wire_bytes {bytes_attr['mean_d_wire_bytes']:.0f}; "
                f"volume-predicted d_comm "
                f"{bytes_attr['volume_predicted_d_comm_ms']:.3f} ms; "
                f"measured d_comm {bytes_attr['mean_d_comm_active_ms']:.3f} ms; "
                f"skew/latency residual "
                f"{bytes_attr['skew_latency_residual_ms']:.3f} ms"
            )
    if "critical_rank" in result:
        crit = result["critical_rank"]
        emit("\n-- critical rank --")
        for run_key, label in (("a", run_a.label), ("b", run_b.label)):
            emit(
                f"  {label}: critical fraction "
                f"{crit[run_key]['critical_fraction']}; mean critical wall "
                f"{crit[run_key]['mean_critical_step_wall_ms']:.3f} ms; "
                f"mean critical MoE wall "
                f"{crit[run_key]['mean_critical_moe_wall_ms']:.3f} ms"
            )
        stats = crit["delta_critical_wall_ms_stats"]
        if stats.get("n"):
            emit(
                f"  d critical wall: mean {stats['mean']:.3f} ms, "
                f"p50 {stats['p50']:.3f}, p90 {stats['p90']:.3f}, "
                f"frac<0 {stats['frac_negative']:.2%}"
            )
    return result


def emit_interval_summary(
    tag: str,
    classes: dict[str, list[Any]],
    rank: IntervalRank,
    emit: Callable[[str], None],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for name in ("decode", "prefill", "all"):
        records = classes[name]
        if not records:
            continue
        summary = summarize_interval_class(records, rank.derived)
        summaries[name] = summary
        if name != "decode":
            continue
        steps = summary["steps"]
        emit(f"\n-- interval decomposition ({tag}, decode, {steps} steps) --")
        for label, key in (
            ("step wall", "step_wall_ms"),
            ("MoE wall (layer envelopes)", "moe_wall_ms"),
            ("comm active", "comm_active_ms"),
            ("comm only (not hidden)", "comm_only_ms"),
            ("comm-compute overlap", "comm_compute_overlap_ms"),
            ("expert compute active", "compute_active_ms"),
            ("other-MoE active", "other_moe_active_ms"),
            ("MoE bubble", "moe_bubble_ms"),
            ("non-MoE active", "non_moe_ms"),
            ("GPU idle in step", "gpu_idle_ms"),
            ("interstice (sampler/gaps)", "interstice_ms"),
            ("dummy-forward MoE", "dummy_moe_ms"),
        ):
            emit(
                f"  {label:<28}: {summary[key]:>10.1f} ms total, "
                f"{summary[key] / steps:>8.3f} ms/step"
            )
        breakdown = summary["non_moe_breakdown_sum_ms"]
        emit(
            "  non-MoE sum breakdown      : "
            + ", ".join(
                f"{group}={breakdown[group]:.1f}"
                for group in NON_MOE_GROUPS
                if breakdown[group] > 0.05
            )
        )
    return summaries


def parse_report_arg(item: str) -> tuple[str, str]:
    label, separator, report = item.partition("=")
    if separator:
        return label, report
    path = Path(item)
    name = path.name
    for suffix in (".nsys-rep", ".sqlite"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name, item


def parse_labeled_paths(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        label, separator, value = item.partition("=")
        if not separator:
            raise SystemExit(f"Expected LABEL=PATH, got {item!r}")
        out[label] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "reports",
        nargs="+",
        metavar="[LABEL=]REPORT",
        help="Nsight Systems .nsys-rep or exported .sqlite file(s).",
    )
    parser.add_argument(
        "--decode-token-threshold",
        type=int,
        default=1024,
        help="Model forwards with at most this many tokens are decode steps.",
    )
    parser.add_argument(
        "--traffic-reduction",
        type=float,
        default=None,
        help="Highlight this remote-traffic reduction fraction (0..1).",
    )
    parser.add_argument(
        "--per-layer",
        action="store_true",
        help="Also print per-layer dispatch+combine projected GPU time.",
    )
    parser.add_argument(
        "--skip-first-steps",
        type=int,
        default=0,
        help="Drop this many initial projected steps per worker (default: 0; "
        "the harness starts capture after its warmup).",
    )
    parser.add_argument("--nsys-bin", default="nsys")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument(
        "--no-intervals",
        action="store_true",
        help="Skip the interval-correct decomposition (legacy summary only).",
    )
    parser.add_argument(
        "--skip-legacy",
        action="store_true",
        help="Skip the legacy nsys-stats projection pass (no nsys binary "
        "needed); rank summaries come from the interval engine alone.",
    )
    parser.add_argument(
        "--intervals-outdir",
        type=Path,
        default=None,
        help="Directory for per-step tables ({label}.steps.csv) and the "
        "kernel-name -> category mapping ({label}.kernel_map.json).",
    )
    parser.add_argument(
        "--per-step-format",
        choices=("csv", "jsonl"),
        default="csv",
        help="Format of the per-step table written to --intervals-outdir.",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Treat the first two reports as A (reference) and B (treatment) "
        "and emit per-step paired deltas with validity gates.",
    )
    parser.add_argument(
        "--paired-json",
        type=Path,
        default=None,
        help="Write the paired-comparison result to this JSON file.",
    )
    parser.add_argument(
        "--sidecar",
        action="append",
        metavar="LABEL=PATH",
        help="HT token/byte sidecar JSONL or JSONL.gz (file, dir, or glob) for the "
        "report with this label; enables byte accounting.",
    )
    parser.add_argument(
        "--run-meta",
        action="append",
        metavar="LABEL=PATH",
        help="Driver metadata JSON for a report label (used for the "
        "zero-preemption gate).",
    )
    parser.add_argument(
        "--nonmoe-gate-ms",
        type=float,
        default=0.2,
        help="Paired validity gate: max |mean per-step non-MoE delta| (ms).",
    )
    parser.add_argument(
        "--paired-trim-head",
        type=int,
        default=0,
        help="Drop this many leading kept steps from BOTH runs before "
        "pairing (capture-edge partial steps).",
    )
    parser.add_argument(
        "--paired-trim-tail",
        type=int,
        default=0,
        help="Drop this many trailing kept steps from BOTH runs before "
        "pairing (capture-edge partial steps).",
    )
    args = parser.parse_args()

    if args.decode_token_threshold < 0:
        parser.error("--decode-token-threshold must be non-negative")
    if args.skip_first_steps < 0:
        parser.error("--skip-first-steps must be non-negative")
    if args.traffic_reduction is not None and not 0 <= args.traffic_reduction <= 1:
        parser.error("--traffic-reduction must be in [0, 1]")
    if args.paired and len(args.reports) < 2:
        parser.error("--paired needs two reports (A then B)")
    if args.skip_legacy and args.no_intervals:
        parser.error("--skip-legacy with --no-intervals leaves nothing to do")

    sidecar_specs = parse_labeled_paths(args.sidecar)
    run_meta: dict[str, dict[str, Any]] = {}
    for label, path in parse_labeled_paths(args.run_meta).items():
        run_meta[label] = json.loads(Path(path).read_text(encoding="utf-8"))

    lines: list[str] = []
    emit = lines.append
    rank_summaries: dict[str, Any] = {}
    trace_summaries: list[dict[str, Any]] = []
    shares: list[dict[str, dict[str, float | int]]] = []
    multiple_reports = len(args.reports) > 1
    analyzed_traces = 0
    interval_runs: list[IntervalRun] = []

    for item in args.reports:
        label, report = parse_report_arg(item)
        trace_json: dict[str, Any] = {"label": label, "overhead": {}}

        if not args.skip_legacy:
            trace = load_trace(report, args.nsys_bin)
            if not trace.per_rank:
                # A short first capture may contain only CUDA-graph
                # construction metadata. load_trace() makes it available to
                # numbered sibling reports, so it is intentionally omitted
                # from timing summaries.
                continue
            analyzed_traces += 1
            emit(f"\n######## {label} ########")
            emit(f"Nsight report: {trace.report}")
            emit(f"SQLite export: {trace.sqlite_path}")
            emit(f"Projected MoE ranges: {trace.projected_ranges}")
            if trace.graph_gpu_ops:
                emit(
                    "CUDA graph node mapping: "
                    f"{trace.labeled_graph_gpu_ops}/{trace.graph_gpu_ops} replay "
                    f"GPU ops are MoE-labeled across "
                    f"{trace.labeled_graph_nodes} graph nodes; "
                    f"{trace.graph_phase_rows} phase rows reconstructed"
                )

            trace_json.update(
                {
                    "report": trace.report,
                    "sqlite_path": trace.sqlite_path,
                    "projected_ranges": trace.projected_ranges,
                    "graph_phase_rows": trace.graph_phase_rows,
                    "labeled_graph_nodes": trace.labeled_graph_nodes,
                    "graph_gpu_ops": trace.graph_gpu_ops,
                    "labeled_graph_gpu_ops": trace.labeled_graph_gpu_ops,
                }
            )
            for tag, rows in trace.per_rank.items():
                display_tag = f"{label}/{tag}" if multiple_reports else tag
                summary = summarize_rank(
                    display_tag,
                    rows,
                    args.decode_token_threshold,
                    args.skip_first_steps,
                    emit,
                )
                rank_summaries[display_tag] = summary
                if "all" in summary:
                    shares.append(summary)

                overhead = trace.overhead.get(tag)
                if overhead is not None:
                    emit_overhead(display_tag, overhead, emit)
                    trace_json["overhead"][tag] = asdict(overhead)

                if args.per_layer:
                    classes = collect_step_classes(
                        rows,
                        args.decode_token_threshold,
                        args.skip_first_steps,
                    )
                    kept_seqs = {entry["seq"] for entry in classes["all"]}
                    layer_comm: dict[str, float] = defaultdict(float)
                    for row in rows:
                        if (
                            row["seq"] in kept_seqs
                            and row["kind"] == "moe_phase"
                            and row["phase"] != "compute"
                        ):
                            layer_comm[row.get("layer") or "?"] += row["ms"]
                    emit("\n  per-layer dispatch+combine GPU time (top 10):")
                    for layer, duration_ms in sorted(
                        layer_comm.items(), key=lambda item: -item[1]
                    )[:10]:
                        emit(f"    {duration_ms:9.1f} ms  {layer}")
        else:
            emit(f"\n######## {label} ########")

        if not args.no_intervals:
            run = interval_analyze(
                report, args.nsys_bin, args.skip_first_steps, label
            )
            interval_runs.append(run)
            if args.skip_legacy and run.ranks:
                analyzed_traces += 1
            diag = run.diagnostics
            emit(
                f"\n-- interval engine ({label}) --\n"
                f"  GPU op time attributed to steps: "
                f"{diag['attributed_ms']:.1f} / {diag['total_gpu_op_ms']:.1f} ms "
                f"(unattributed fraction {diag['unattributed_fraction']:.4%}: "
                f"warmup/pre-capture, "
                f"{diag['dropped_no_api_ops']} ops without launch API, "
                f"{diag['skipped_other_thread_ops']} ops from other threads)\n"
                f"  rule-fallback (unclassified name) GPU time: "
                f"{diag['rule_fallback_ms']:.1f} ms "
                f"across {diag['rule_fallback_ops']} ops\n"
                f"  rule-default (catch-all only) GPU time: "
                f"{diag.get('rule_default_ms', 0.0):.1f} ms "
                f"across {diag.get('rule_default_ops', 0)} ops\n"
                f"  step-window overlaps: {diag['step_window_overlaps']}; "
                f"graph ops: {diag['graph_ops']} "
                f"({diag.get('graph_moe_ops', 0)} MoE, "
                f"{diag.get('graph_moe_ops_unlabelled', 0)} stranded)"
            )
            stranded = diag.get("graph_moe_stranded_fraction", 0.0)
            if stranded > GRAPH_MOE_STRANDED_MAX:
                emit(
                    f"  *** DEGRADED: {diag['graph_moe_ops_unlabelled']} of "
                    f"{diag['graph_moe_ops']} MoE graph ops carry no phase "
                    f"label ({stranded:.2%}). CUDA_GRAPH_NODE_EVENTS lives in "
                    "the graph-capture range and no "
                    f"{LABEL_SIDECAR_NAME} was found beside the trace, so those "
                    "ops fall back to LOC_STEP and their expert kernels are "
                    "counted as moe_glue_step. The MoE breakdown for this "
                    "report is NOT trustworthy -- re-export the capture-range "
                    "series or re-run the profile."
                )
            for row in diag.get("rule_default_top", [])[:5]:
                if row["total_ms"] < 1.0:
                    break
                emit(
                    f"    default[{row['location']}] {row['total_ms']:9.1f} ms "
                    f"x{row['count']:<8} {row['name'][:60]}"
                )
            if diag["assertion_errors"]:
                emit(
                    f"  SANITY ASSERTION FAILURES: {len(diag['assertion_errors'])}"
                )
                for error in diag["assertion_errors"][:10]:
                    emit(f"    {error}")

            sidecar_spec = sidecar_specs.get(label)
            if sidecar_spec:
                try:
                    sidecar_by_pid = load_sidecar_files(sidecar_spec)
                    for rank in run.ranks:
                        forwards = sidecar_by_pid.get(rank.pid)
                        if forwards is None and len(sidecar_by_pid) == len(
                            run.ranks
                        ):
                            ordered = [
                                sidecar_by_pid[key]
                                for key in sorted(sidecar_by_pid)
                            ]
                            forwards = ordered[run.ranks.index(rank)]
                        if forwards is None:
                            emit(
                                f"  [sidecar] no rows for pid {rank.pid}; "
                                "skipping byte accounting for this rank"
                            )
                            continue
                        # Rank identity is a property of the process, not of
                        # any particular step, so record it before alignment
                        # is attempted -- it must survive an alignment miss.
                        rank.dp_rank = next(
                            (
                                forward["dp_rank"]
                                for forward in forwards
                                if forward.get("dp_rank") is not None
                            ),
                            None,
                        )
                        ok, detail = align_sidecar_to_rank(rank, forwards)
                        emit(
                            f"  [sidecar] {rank.tag}: "
                            f"{'OK' if ok else 'FAILED'} - {detail}"
                        )
                except (OSError, ValueError, KeyError) as exc:
                    emit(f"  [sidecar] failed to load {sidecar_spec}: {exc}")

            interval_json: dict[str, Any] = {"diagnostics": diag}
            for rank in run.ranks:
                display_tag = (
                    f"{label}/{rank.tag}" if multiple_reports else rank.tag
                )
                classes = interval_rank_classes(
                    rank, args.decode_token_threshold
                )
                summaries = emit_interval_summary(
                    display_tag, classes, rank, emit
                )
                target = rank_summaries.setdefault(display_tag, {})
                parity: dict[str, float] = {}
                for class_name, summary in summaries.items():
                    existing = target.get(class_name)
                    if existing is None:
                        target[class_name] = summary
                        continue
                    for key, value in summary.items():
                        if key in existing:
                            if isinstance(value, (int, float)) and isinstance(
                                existing[key], (int, float)
                            ):
                                parity[f"{class_name}.{key}"] = abs(
                                    float(value) - float(existing[key])
                                )
                        else:
                            existing[key] = value
                if parity:
                    worst_key = max(parity, key=parity.get)
                    interval_json.setdefault("legacy_parity_max_abs", {})[
                        rank.tag
                    ] = {worst_key: parity[worst_key]}
                    if parity[worst_key] > 1.0:
                        emit(
                            f"  [parity] {display_tag}: interval-recomputed "
                            f"legacy field {worst_key} deviates by "
                            f"{parity[worst_key]:.3f} from the nsys-stats value"
                        )

            skew = compute_skew(run)
            if skew:
                interval_json["comm_skew"] = skew
                for pair, blocks in skew.items():
                    stats = blocks["dispatch_start_abs_skew_ms_stats"]
                    if stats.get("n"):
                        emit(
                            f"  [skew] {pair}: per-step mean |dispatch-start "
                            f"skew| mean {stats['mean']:.3f} ms, "
                            f"p95 {stats['p95']:.3f} ms (n={stats['n']})"
                        )

            if args.intervals_outdir is not None:
                outdir = args.intervals_outdir
                outdir.mkdir(parents=True, exist_ok=True)
                suffix = "jsonl" if args.per_step_format == "jsonl" else "csv"
                steps_path = outdir / f"{label}.steps.{suffix}"
                write_per_step_file(
                    steps_path,
                    per_step_rows(run, args.decode_token_threshold),
                )
                map_path = outdir / f"{label}.kernel_map.json"
                map_payload = run.classifier.mapping_report()
                map_payload["diagnostics"] = diag
                map_path.write_text(
                    json.dumps(map_payload, indent=2) + "\n", encoding="utf-8"
                )
                emit(
                    f"  wrote {steps_path} and {map_path.name}"
                )
                interval_json["per_step_path"] = str(steps_path)
                interval_json["kernel_map_path"] = str(map_path)
            trace_json["interval"] = interval_json
        trace_summaries.append(trace_json)

    if not analyzed_traces:
        raise SystemExit(
            f"No {NSYS_STEP_PREFIX!r} GPU-projected NVTX ranges found. Check "
            "VLLM_MOE_NSYS_PROFILE=1, --trace=cuda,nvtx, and the measured "
            "CUDA-profiler capture window."
        )

    paired_result: dict[str, Any] | None = None
    if args.paired and len(interval_runs) >= 2:
        paired_result = paired_compare(
            interval_runs[0],
            interval_runs[1],
            args.decode_token_threshold,
            args.nonmoe_gate_ms,
            run_meta,
            emit,
            trim_head=args.paired_trim_head,
            trim_tail=args.paired_trim_tail,
        )
        if args.paired_json is not None:
            args.paired_json.parent.mkdir(parents=True, exist_ok=True)
            args.paired_json.write_text(
                json.dumps(paired_result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    for name in ("decode", "all"):
        values = [
            float(summary[name]["comm_share_step"])
            for summary in shares
            if name in summary
        ]
        if values:
            amdahl_table(
                sum(values) / len(values),
                f"{name}, mean over workers",
                args.traffic_reduction,
                emit,
            )
    # Interval-based ceiling: only comm time NOT hidden by expert compute is
    # addressable by traffic reduction.
    comm_only_shares = [
        summary["comm_only_share_step"]
        for run in interval_runs
        for rank in run.ranks
        for summary in [
            summarize_interval_class(
                interval_rank_classes(rank, args.decode_token_threshold)["all"],
                rank.derived,
            )
        ]
        if summary
    ]
    if comm_only_shares:
        amdahl_table(
            sum(comm_only_shares) / len(comm_only_shares),
            "comm-only (interval, unhidden), mean over workers",
            args.traffic_reduction,
            emit,
        )

    emit(
        "\nNote: PROFILER_OVERHEAD is Nsight's recorded tracer work. "
        "Measure an otherwise identical unprofiled run for exact end-to-end "
        "slowdown."
    )
    text = "\n".join(lines).lstrip() + "\n"
    print(text, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "reports": trace_summaries,
            "ranks": rank_summaries,
        }
        if paired_result is not None:
            payload["paired"] = paired_result
        args.json_output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
