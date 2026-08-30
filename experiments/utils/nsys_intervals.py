"""Interval-correct decomposition of Nsight Systems MoE traces.

This module powers the interval mode of ``analyze_time_breakdown.py``. It
reads an nsys ``.sqlite`` export directly (no ``nsys stats`` subprocess),
joins every GPU operation (kernel/memcpy/memset) to its launching CUDA API
call via ``correlationId``, assigns it to the enclosing ``vllm_moe_step`` /
``vllm_moe_phase`` NVTX range by CPU launch-time containment on the
launching thread, classifies it into COMM / EXPERT_COMPUTE / OTHER_MOE /
NON_MOE (+ groups), and builds per-step multi-stream interval unions.

Semantics (documented once, used everywhere):

- *raw summed duration*  — sum of individual op durations; double counts
  overlap across streams. Only used for per-group breakdown fields whose
  name ends in ``_sum_ms`` and the legacy ``dispatch_ms``/``compute_ms``/
  ``combine_ms`` span fields.
- *active duration* — measure of the union of op intervals across all
  streams (fields ending in ``_active_ms`` or defined as unions, e.g.
  ``comm_only_ms``). Never double counts.
- *wall duration* — end minus start of an envelope (``step_wall_ms``,
  ``moe_wall_ms``).

Rank identity: one table per (pid, tid, deviceId). NVTX steps are per-thread
but GPU ops are per-device, and unioning two devices' timelines into one rank
would invent overlap that never happened -- Nsight's own overlap recipes group
by (pid, deviceId) for the same reason. The tag stays ``pid<P>.tid<T>`` unless
a thread actually drove more than one device, which keeps single-GPU-per-worker
traces (every trace in this repo so far) tagged exactly as before.

Step assignment policy: a GPU op belongs to the step whose CPU-side NVTX
step range contained its launching API call. Ops launched between step
ranges ("interstice": sampler, DP-sync collectives, dummy DP forwards) are
assigned to the *preceding* step on that thread and reported separately;
they never enter step-wall unions. GPU intervals are used as recorded (no
clipping) because envelopes are derived from the assigned ops themselves;
overlap between consecutive step envelopes is detected and reported.

CUDA-graph traces: ops carrying ``graphNodeId`` are classified through the
(pid, graphNodeId) -> (phase, layer) map recovered from graph construction
(see ``analyze_time_breakdown.load_graph_node_labels``) and assigned to
steps via their ``cudaGraphLaunch`` API row. This keeps the engine usable
for ``--cuda-graph-trace=node`` captures; the eager path is the one
validated against real traces.
"""

from __future__ import annotations

import re
import sqlite3
import struct
import zlib
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

NS_PER_MS = 1_000_000.0

STEP_PREFIX = "vllm_moe_step|tokens="
PHASE_PREFIX = "vllm_moe_phase|"
PHASES = ("dispatch", "compute", "combine")

# ---------------------------------------------------------------------------
# Interval arithmetic. Intervals are half-open [start, end) integer ns pairs.
# ---------------------------------------------------------------------------


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and coalesce; drops empty/inverted intervals."""
    ordered = sorted((s, e) for s, e in intervals if e > s)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def union_length(merged: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merged)


def intersect_merged(
    a: list[tuple[int, int]], b: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Intersection of two merged interval lists (two-pointer sweep)."""
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            out.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract_merged(
    a: list[tuple[int, int]], b: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Set difference a \\ b for merged interval lists."""
    out: list[tuple[int, int]] = []
    j = 0
    for start, end in a:
        cursor = start
        while j < len(b) and b[j][1] <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k][0] < end:
            if b[k][0] > cursor:
                out.append((cursor, b[k][0]))
            cursor = max(cursor, b[k][1])
            if cursor >= end:
                break
            k += 1
        if cursor < end:
            out.append((cursor, end))
    return out


def clip_merged(
    merged: list[tuple[int, int]], lo: int, hi: int
) -> list[tuple[int, int]]:
    return [(max(s, lo), min(e, hi)) for s, e in merged if e > lo and s < hi]


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile of an ascending list, q in [0, 1]."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lower = int(pos)
    frac = pos - lower
    if lower + 1 >= len(sorted_values):
        return sorted_values[-1]
    return sorted_values[lower] * (1 - frac) + sorted_values[lower + 1] * frac


def stats_block(values: list[float]) -> dict[str, Any]:
    """mean/p50/p90/p95/p99 with sample count and weak-tail flag."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return {"n": 0}
    p99_tail_n = max(1, round(0.01 * n))
    return {
        "n": n,
        "mean": sum(ordered) / n,
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "p99_tail_n": p99_tail_n,
        "p99_weak_tail": p99_tail_n < 5,
    }


# ---------------------------------------------------------------------------
# Kernel classification
# ---------------------------------------------------------------------------

# Coarse categories
COMM = "COMM"
EXPERT = "EXPERT_COMPUTE"
OTHER_MOE = "OTHER_MOE"
NON_MOE = "NON_MOE"
DUMMY_MOE = "DUMMY_MOE"  # MoE work in a dummy DP-sync forward (interstice)

# Locations
LOC_DISPATCH = "dispatch"
LOC_COMPUTE = "compute"
LOC_COMBINE = "combine"
LOC_STEP = "step"  # inside a step range but outside any phase range
LOC_INTERSTICE = "interstice"

_ANY_PHASE = frozenset((LOC_DISPATCH, LOC_COMPUTE, LOC_COMBINE))
_ALL_LOCS = frozenset((*_ANY_PHASE, LOC_STEP, LOC_INTERSTICE))

_GEMM_RE = r"cutlass|cublas|gemm|gemv|splitKreduce|nvjet|wgrad"
_ROUTING_RE = (
    r"sbtopk|gatherTopK|laserRouting|grouped_topk|topk_softmax|moe_topk"
    r"|fused__softmax|masked_fill_scatter|triton_poi_fused__to_copy_\d+$"
    r"|fused_renormalize|sigmoid.*rout|rout.*sigmoid"
)
_MOE_GLUE_RE = r"vllm::moe::|moe_align|count_and_sort_expert|expert_first_token"
_EXPERT_GEMM_RE = (
    r"fused_moe_kernel|deep_gemm|DeepGemm|fp8_gemm|grouped_gemm|group_gemm"
    r"|moe_wna16|marlin_moe|cutlass_moe|batched_.*gemm"
    # BatchedTritonExperts -- the expert kernel of the DeepEP low-latency
    # decode path -- launches ``batched_triton_kernel`` (and, when invoked
    # per expert, ``expert_triton_kernel``). Neither name contains "gemm",
    # so ``batched_.*gemm`` never matched them: the single largest kernel
    # in every LL trace fell through to the compute catch-all below.
    r"|batched_triton_kernel|expert_triton_kernel"
)
_EXPERT_ACT_RE = r"act_and_mul|silu|gelu|swiglu"
_ATTENTION_RE = (
    r"flash|fmha|attention|paged_attn|reshape_and_cache|concat_and_cache"
    r"|rotary_embedding|cache_kernel|mla_|cascade"
)
_SAMPLER_RE = (
    r"ArgMax|argmax|multinomial|gumbel|sampling|radixSort|sortKeyValue"
    r"|DeviceRadixSort|DeviceSegmentedRadixSort"
)


@dataclass(frozen=True)
class Rule:
    """First-match-wins classification rule."""

    locations: frozenset[str]
    pattern: str
    coarse: str
    group: str

    def matches(self, location: str, name: str) -> bool:
        return location in self.locations and re.search(self.pattern, name) is not None


# Order matters. deep_ep::layout must precede the generic deep_ep rules; the
# interstice DUMMY rules must precede interstice NON_MOE rules.
DEFAULT_RULES: tuple[Rule, ...] = (
    # DeepEP kernels (unambiguous names, any location; interstice occurrences
    # are dummy-forward work and get remapped to DUMMY_MOE below).
    # Tolerate namespace segments between ``deep_ep::`` and ``layout::``
    # the way the combine rule below already does. DeepEP moved these
    # kernels under a ``legacy::`` segment, so the anchored form stopped
    # matching ``deep_ep::legacy::layout::get_dispatch_layout`` and the
    # purely local layout kernel fell through to the comm catch-all --
    # ~3.6% of every reported comm figure was local compute.
    Rule(_ALL_LOCS, r"deep_ep::.*layout::", OTHER_MOE, "moe_layout"),
    Rule(_ALL_LOCS, r"deep_ep::.*combine", COMM, "comm_combine"),
    Rule(_ALL_LOCS, r"deep_ep::", COMM, "comm_dispatch"),
    # Expert computation inside the compute phase.
    Rule(frozenset({LOC_COMPUTE}), _EXPERT_GEMM_RE, EXPERT, "expert_gemm"),
    Rule(frozenset({LOC_COMPUTE}), _EXPERT_ACT_RE, EXPERT, "expert_activation"),
    Rule(frozenset({LOC_COMPUTE}), _MOE_GLUE_RE, OTHER_MOE, "moe_glue_compute"),
    # Non-kernel ops are never compute. Nsight's own overlap recipes only
    # ever classify CUPTI_ACTIVITY_KIND_KERNEL rows, so memcpy/memset must
    # be taken out before the default-to-compute rule below sees them.
    Rule(frozenset({LOC_COMPUTE}), r"^mem(cpy|set)$", OTHER_MOE,
         "moe_glue_compute"),
    # Default to compute, after nsys_recipe/lib/nccl.py::add_kernel_type,
    # which marks a kernel as communication only when its name says so and
    # calls everything else compute. Defaulting the other way (the previous
    # behaviour) means an unrecognised expert kernel leaves compute_active
    # and the comm/compute overlap silently, with the wall partition still
    # balancing -- exactly how batched_triton_kernel went unnoticed. The
    # group is named apart from expert_gemm so the audit map still shows
    # which kernels were only classified by the default.
    Rule(frozenset({LOC_COMPUTE}), r".", EXPERT, "expert_other"),
    # Sidecar staging copies (deepep_stats_logger): the tiny pinned D2H
    # copies are the only memcpys inside the dispatch phase, so a dedicated
    # group makes the instrumentation cost directly reportable from the
    # trace (expected count: 2 per MoE layer per step).
    Rule(frozenset({LOC_DISPATCH}), r"^mem(cpy|set)$", OTHER_MOE,
         "sidecar_stage_copy"),
    # Inside dispatch, non-DeepEP ops are quant/mask/layout glue.
    Rule(frozenset({LOC_DISPATCH}), r".", OTHER_MOE, "moe_glue_dispatch"),
    # Inside combine, GEMM/activation/elementwise = shared experts running
    # overlapped with DeepEP combine on the compute stream (modular kernel
    # finalize). Everything else is glue.
    Rule(frozenset({LOC_COMBINE}), _GEMM_RE, EXPERT, "shared_expert"),
    Rule(
        frozenset({LOC_COMBINE}),
        r"elementwise|silu|gelu|Functor|vectorized",
        EXPERT,
        "shared_expert",
    ),
    Rule(frozenset({LOC_COMBINE}), r".", OTHER_MOE, "moe_glue_combine"),
    # In-step (no phase): MoE routing/top-k and MoE glue by name. Routing
    # patterns first: LASER's routing kernels live in the vllm::moe::
    # namespace and must land in moe_routing, not glue.
    Rule(frozenset({LOC_STEP}), _ROUTING_RE, OTHER_MOE, "moe_routing"),
    Rule(frozenset({LOC_STEP}), _EXPERT_GEMM_RE, OTHER_MOE, "moe_glue_step"),
    Rule(frozenset({LOC_STEP}), _MOE_GLUE_RE, OTHER_MOE, "moe_glue_step"),
    # In-step non-MoE, decomposed by group.
    Rule(frozenset({LOC_STEP}), r"^mem(cpy|set)$", NON_MOE, "memcpy_other"),
    Rule(frozenset({LOC_STEP}), r"^nccl", NON_MOE, "collective"),
    Rule(frozenset({LOC_STEP}), _ATTENTION_RE, NON_MOE, "attention"),
    Rule(frozenset({LOC_STEP}), _GEMM_RE, NON_MOE, "dense_gemm"),
    Rule(
        frozenset({LOC_STEP}),
        r"elementwise|rsqrt|norm|reduce_kernel|Functor|triton_|fill|copy"
        r"|gather|scatter|index|cat|where|CompareEq|embedding",
        NON_MOE,
        "norm_elementwise",
    ),
    # Interstice: dummy-forward MoE work first, then sampler, then the rest.
    Rule(frozenset({LOC_INTERSTICE}), _EXPERT_GEMM_RE, DUMMY_MOE, "dummy_moe"),
    Rule(frozenset({LOC_INTERSTICE}), _MOE_GLUE_RE, DUMMY_MOE, "dummy_moe"),
    Rule(frozenset({LOC_INTERSTICE}), _ROUTING_RE, DUMMY_MOE, "dummy_moe"),
    Rule(frozenset({LOC_INTERSTICE}), r"^mem(cpy|set)$", NON_MOE, "memcpy_other"),
    Rule(frozenset({LOC_INTERSTICE}), r"^nccl", NON_MOE, "collective"),
    Rule(frozenset({LOC_INTERSTICE}), _SAMPLER_RE, NON_MOE, "sampler"),
    Rule(frozenset({LOC_INTERSTICE}), _ATTENTION_RE, NON_MOE, "interstice_other"),
    Rule(frozenset({LOC_INTERSTICE}), r".", NON_MOE, "interstice_other"),
)


class KernelClassifier:
    """Applies DEFAULT_RULES with memoisation and records the mapping used."""

    def __init__(self, rules: tuple[Rule, ...] = DEFAULT_RULES) -> None:
        self.rules = rules
        self._cache: dict[tuple[str, str], tuple[str, str, int]] = {}
        # (location, name) -> [count, total_ns]; serialized as the audit map.
        self.observed: dict[tuple[str, str, str, str], list[int]] = {}
        self.unmatched: dict[tuple[str, str], list[int]] = {}
        # Names that only matched a per-location catch-all (pattern ".").
        # ``unmatched`` can never fire while every location has a catch-all,
        # so this is the diagnostic that actually surfaces "the rules do not
        # know this kernel".
        self.defaulted: dict[tuple[str, str], list[int]] = {}

    def classify(self, location: str, name: str) -> tuple[str, str, int | None]:
        key = (location, name)
        hit = self._cache.get(key)
        if hit is None:
            hit = (NON_MOE, "unclassified", -1)
            for index, rule in enumerate(self.rules):
                if rule.matches(location, name):
                    hit = (rule.coarse, rule.group, index)
                    break
            self._cache[key] = hit
        return hit

    def record(self, location: str, name: str, duration_ns: int) -> tuple[str, str]:
        coarse, group, rule_index = self.classify(location, name)
        entry = self.observed.setdefault((location, name, coarse, group), [0, 0, rule_index])
        entry[0] += 1
        entry[1] += duration_ns
        if group == "unclassified":
            miss = self.unmatched.setdefault((location, name), [0, 0])
            miss[0] += 1
            miss[1] += duration_ns
        elif rule_index is not None and rule_index >= 0 and (
            self.rules[rule_index].pattern == "."
        ):
            fell = self.defaulted.setdefault((location, name), [0, 0])
            fell[0] += 1
            fell[1] += duration_ns
        return coarse, group

    def mapping_report(self) -> dict[str, Any]:
        rules = [
            {
                "index": index,
                "locations": sorted(rule.locations),
                "pattern": rule.pattern,
                "coarse": rule.coarse,
                "group": rule.group,
            }
            for index, rule in enumerate(self.rules)
        ]
        observed = [
            {
                "location": location,
                "name": name,
                "coarse": coarse,
                "group": group,
                "rule_index": entry[2],
                "count": entry[0],
                "total_ms": entry[1] / NS_PER_MS,
            }
            for (location, name, coarse, group), entry in sorted(
                self.observed.items(), key=lambda item: -item[1][1]
            )
        ]
        return {"rules": rules, "observed": observed}


# ---------------------------------------------------------------------------
# SQLite loading
# ---------------------------------------------------------------------------


def _pid_of(global_id: int) -> int:
    return (int(global_id) >> 24) & 0x00FFFFFF


# MoE kernels identifiable from the name alone. Used only to tell whether a
# graph op *should* have carried a phase label: these always run inside a
# dispatch/compute/combine range, so one at LOC_STEP means the label was lost.
_PHASE_BOUND_MOE_RE = re.compile(
    r"deep_ep::|" + _EXPERT_GEMM_RE + r"|" + _EXPERT_ACT_RE
)

_LAUNCH_NAME_RE = re.compile(
    r"^(cu|cuda)(Graph)?(LaunchKernel|LaunchKernelEx|LaunchKernelExC"
    r"|Launch|Memcpy|Memset|MemsetD)"
)


@dataclass
class RawTrace:
    """Everything pulled from one sqlite export, pre-assignment."""

    sqlite_path: str
    # per pid: list of op tuples
    # (gpu_start, gpu_end, stream, tid, api_start, name, kind, bytes,
    #  graph_node_id, device_id)
    ops_by_pid: dict[int, list[tuple]] = field(default_factory=dict)
    # (pid, tid) -> sorted [(start, end, tokens)]
    steps: dict[tuple[int, int], list[tuple[int, int, int]]] = field(
        default_factory=dict
    )
    # (pid, tid) -> sorted [(start, end, phase, layer)]
    phases: dict[tuple[int, int], list[tuple[int, int, str, str]]] = field(
        default_factory=dict
    )
    dropped_no_api: int = 0
    dropped_no_api_ns: int = 0
    skipped_other_thread: int = 0
    skipped_other_thread_ns: int = 0
    graph_ops: int = 0
    # Graph ops whose (pid, graphNodeId) resolved to a phase. Informational
    # only: most graph ops are attention/norm/dense, which sit in no
    # vllm_moe_phase range and can never carry a label, so a low ratio here is
    # normal and says nothing about correctness.
    graph_ops_labelled: int = 0
    # The measure that does matter: MoE kernels -- named unambiguously, so the
    # judgement needs no phase -- that got no label and therefore land at
    # LOC_STEP, where expert GEMMs become moe_glue_step. In a healthy trace
    # this is 0; it goes large exactly when the label map is lost.
    graph_moe_ops: int = 0
    graph_moe_ops_unlabelled: int = 0


def load_raw_trace(
    sqlite_path: str | Path,
    graph_node_labels: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> RawTrace:
    """Load GPU ops + NVTX markers from an nsys sqlite export.

    ``graph_node_labels`` maps (pid, graphNodeId) -> (phase, layer) for
    CUDA-graph node-level traces (see analyze_time_breakdown); eager traces
    do not need it.
    """
    path = Path(sqlite_path).resolve()
    uri = path.as_uri() + "?mode=ro"
    trace = RawTrace(sqlite_path=str(path))
    with sqlite3.connect(uri, uri=True) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "NVTX_EVENTS" not in tables:
            return trace

        # NVTX step/phase ranges keyed by launching thread.
        steps: dict[tuple[int, int], list] = defaultdict(list)
        phases: dict[tuple[int, int], list] = defaultdict(list)
        for start, end, gtid, text in connection.execute(
            "SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) "
            "FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON s.id = n.textId "
            "WHERE n.end IS NOT NULL AND n.globalTid IS NOT NULL"
        ):
            text = str(text or "")
            index = text.find(STEP_PREFIX)
            if index >= 0:
                value = text[index + len(STEP_PREFIX):].split("|", 1)[0]
                key = (_pid_of(gtid), int(gtid) & 0x00FFFFFF)
                steps[key].append((int(start), int(end), int(value)))
                continue
            index = text.find(PHASE_PREFIX)
            if index >= 0:
                payload = text[index + len(PHASE_PREFIX):]
                phase, separator, layer = payload.partition("|")
                if separator and phase in PHASES:
                    key = (_pid_of(gtid), int(gtid) & 0x00FFFFFF)
                    phases[key].append((int(start), int(end), phase, layer or "?"))
        trace.steps = {key: sorted(value) for key, value in steps.items()}
        trace.phases = {key: sorted(value) for key, value in phases.items()}

        # Launch-class CUDA API rows: correlation -> (tid, api_start).
        name_rows = connection.execute(
            "SELECT DISTINCT r.nameId, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "AS r JOIN StringIds AS s ON s.id = r.nameId"
        ).fetchall()
        launch_ids = [
            int(name_id)
            for name_id, value in name_rows
            if _LAUNCH_NAME_RE.match(str(value))
        ]
        api: dict[tuple[int, int], tuple[int, int]] = {}
        if launch_ids:
            placeholders = ",".join("?" * len(launch_ids))
            for corr, gtid, start in connection.execute(
                "SELECT correlationId, globalTid, start "
                "FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                f"WHERE nameId IN ({placeholders}) AND correlationId IS NOT NULL",
                launch_ids,
            ):
                api[(_pid_of(gtid), int(corr))] = (int(gtid) & 0x00FFFFFF, int(start))

        ops_by_pid: dict[int, list] = defaultdict(list)

        def ingest(query: str, kind: str, has_name: bool, has_bytes: bool) -> None:
            for row in connection.execute(query):
                if has_name and has_bytes:
                    start, end, stream, gpid, corr, node, device, name, nbytes = row
                elif has_name:
                    start, end, stream, gpid, corr, node, device, name = row
                    nbytes = 0
                else:
                    start, end, stream, gpid, corr, node, device, nbytes = row
                    name = kind
                pid = _pid_of(gpid)
                hit = api.get((pid, int(corr))) if corr is not None else None
                if hit is None:
                    trace.dropped_no_api += 1
                    trace.dropped_no_api_ns += int(end) - int(start)
                    continue
                tid, api_start = hit
                if node is not None:
                    trace.graph_ops += 1
                    labelled = bool(graph_node_labels) and (
                        (pid, int(node)) in graph_node_labels
                    )
                    if labelled:
                        trace.graph_ops_labelled += 1
                    if _PHASE_BOUND_MOE_RE.search(str(name)):
                        trace.graph_moe_ops += 1
                        if not labelled:
                            trace.graph_moe_ops_unlabelled += 1
                ops_by_pid[pid].append(
                    (
                        int(start),
                        int(end),
                        int(stream),
                        tid,
                        api_start,
                        str(name),
                        kind,
                        int(nbytes or 0),
                        int(node) if node is not None else None,
                        int(device) if device is not None else -1,
                    )
                )

        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            ingest(
                "SELECT k.start, k.end, k.streamId, k.globalPid, k.correlationId,"
                " k.graphNodeId, k.deviceId, s.value,"
                " (k.gridX * 1048576 + k.gridY * 1024 + k.gridZ)"
                " FROM CUPTI_ACTIVITY_KIND_KERNEL AS k"
                " JOIN StringIds AS s ON s.id = k.demangledName",
                "kernel",
                has_name=True,
                has_bytes=True,  # bytes slot carries the packed grid
            )
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            ingest(
                "SELECT start, end, streamId, globalPid, correlationId,"
                " graphNodeId, deviceId, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY",
                "memcpy",
                has_name=False,
                has_bytes=True,
            )
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            ingest(
                "SELECT start, end, streamId, globalPid, correlationId,"
                " graphNodeId, deviceId, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET",
                "memset",
                has_name=False,
                has_bytes=True,
            )

        for pid, ops in ops_by_pid.items():
            ops.sort(key=lambda op: op[0])
        trace.ops_by_pid = dict(ops_by_pid)
    # Stash node labels for build_step_table's use.
    trace_labels = graph_node_labels or {}
    trace.graph_node_labels = trace_labels  # type: ignore[attr-defined]
    return trace


# ---------------------------------------------------------------------------
# Per-step assembly
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    seq: int
    tokens: int
    cpu_start: int
    cpu_end: int
    # GPU windows (ns); -1 when no ops observed.
    gpu_start: int = -1
    gpu_end: int = -1
    next_gpu_start: int = -1  # start of the following step's window
    # Merged interval lists per coarse category (forward ops only).
    comm: list = field(default_factory=list)
    comm_dispatch: list = field(default_factory=list)
    comm_combine: list = field(default_factory=list)
    expert: list = field(default_factory=list)
    other_moe: list = field(default_factory=list)
    non_moe: list = field(default_factory=list)
    interstice: list = field(default_factory=list)
    dummy: list = field(default_factory=list)
    # Per-layer MoE envelopes and comm windows.
    layer_env: dict = field(default_factory=dict)  # layer -> [lo, hi]
    layer_comm: dict = field(default_factory=dict)
    # layer -> {"dispatch": (start,end,sum), "combine": (start,end,sum)}
    # Raw sums (ns) per (coarse or group)
    sums: dict = field(default_factory=lambda: defaultdict(int))
    counts: dict = field(default_factory=lambda: defaultdict(int))
    # Legacy per-phase-instance span sums (ns).
    phase_spans: dict = field(default_factory=lambda: defaultdict(int))
    # Workload signature: crc32 over ordered non-MoE kernel (name, grid).
    non_moe_crc: int = 0
    non_moe_kernels: int = 0
    memcpy_bytes: int = 0

    def finalize(self) -> None:
        self.comm = merge_intervals(self.comm)
        self.comm_dispatch = merge_intervals(self.comm_dispatch)
        self.comm_combine = merge_intervals(self.comm_combine)
        self.expert = merge_intervals(self.expert)
        self.other_moe = merge_intervals(self.other_moe)
        self.non_moe = merge_intervals(self.non_moe)
        self.interstice = merge_intervals(self.interstice)
        self.dummy = merge_intervals(self.dummy)

    # -- derived metrics (all ns ints; ms conversion at reporting time) -----

    def wall_ns(self) -> int:
        return max(self.gpu_end - self.gpu_start, 0) if self.gpu_start >= 0 else 0

    def cycle_ns(self) -> int:
        if self.gpu_start < 0:
            return 0
        if self.next_gpu_start > self.gpu_start:
            return self.next_gpu_start - self.gpu_start
        end = self.gpu_end
        if self.interstice:
            end = max(end, self.interstice[-1][1])
        return end - self.gpu_start

    def derived(self) -> dict[str, int]:
        comm = self.comm
        expert = self.expert
        overlap = intersect_merged(comm, expert)
        comm_only = subtract_merged(comm, expert)
        compute_only = subtract_merged(expert, comm)
        moe_union = merge_intervals([*comm, *expert, *self.other_moe])
        envelopes = merge_intervals(
            [(lo, hi) for lo, hi in self.layer_env.values() if hi > lo]
        )
        covered = intersect_merged(moe_union, envelopes)
        moe_wall = union_length(envelopes)
        moe_covered = union_length(covered)
        out = {
            "comm_active": union_length(comm),
            "comm_dispatch_active": union_length(self.comm_dispatch),
            "comm_combine_active": union_length(self.comm_combine),
            "compute_active": union_length(expert),
            "other_moe_active": union_length(self.other_moe),
            "comm_compute_overlap": union_length(overlap),
            "comm_only": union_length(comm_only),
            "compute_only": union_length(compute_only),
            "moe_wall": moe_wall,
            "moe_covered": moe_covered,
            "moe_bubble": moe_wall - moe_covered,
            "moe_union": union_length(moe_union),
            "non_moe": union_length(self.non_moe),
            "interstice": union_length(self.interstice),
            "dummy_moe": union_length(self.dummy),
            "wall": self.wall_ns(),
            "cycle": self.cycle_ns(),
        }
        all_union = merge_intervals([*moe_union, *self.non_moe])
        out["gpu_active"] = union_length(all_union)
        out["gpu_idle"] = max(out["wall"] - out["gpu_active"], 0)
        # Router-independent workload proxy (raw sums): attention, dense
        # GEMM, sampler, memcpy can never contain router-adjacent ops, so
        # their paired delta is the clean validity signal even when generic
        # elementwise names leak router glue into NON_MOE.
        out["non_moe_workload"] = (
            self.sums.get("group:attention", 0)
            + self.sums.get("group:dense_gemm", 0)
            + self.sums.get("group:sampler", 0)
            + self.sums.get("group:memcpy_other", 0)
        )
        # Exact wall identity components (mutually exclusive, sum + idle = wall)
        non_moe_excl = subtract_merged(self.non_moe, moe_union)
        other_excl = subtract_merged(
            self.other_moe, merge_intervals([*comm, *expert])
        )
        out["non_moe_excl"] = union_length(non_moe_excl)
        out["other_moe_excl"] = union_length(other_excl)
        return out

    def assert_sane(self) -> list[str]:
        errors: list[str] = []
        d = self.derived()
        if not (
            0
            <= d["comm_compute_overlap"]
            <= min(d["comm_active"], d["compute_active"]) + 1
        ):
            errors.append(
                f"step {self.seq}: overlap {d['comm_compute_overlap']} outside "
                f"[0, min(comm={d['comm_active']}, compute={d['compute_active']})]"
            )
        if d["comm_only"] + d["comm_compute_overlap"] != d["comm_active"]:
            errors.append(f"step {self.seq}: comm_only + overlap != comm_active")
        if d["compute_only"] + d["comm_compute_overlap"] != d["compute_active"]:
            errors.append(f"step {self.seq}: compute_only + overlap != compute_active")
        if d["moe_covered"] > d["moe_wall"]:
            errors.append(f"step {self.seq}: covered {d['moe_covered']} > wall {d['moe_wall']}")
        if d["moe_bubble"] < 0:
            errors.append(f"step {self.seq}: negative bubble")
        return errors


def _locate(ranges: list, t: int) -> int | None:
    """Index of the range containing t among sorted disjoint ranges."""
    index = bisect_right(ranges, (t, float("inf"))) - 1
    if index >= 0 and ranges[index][0] <= t <= ranges[index][1]:
        return index
    return None


def _preceding(ranges: list, t: int) -> int | None:
    """Index of the last range starting at or before t."""
    index = bisect_right(ranges, (t, float("inf"))) - 1
    return index if index >= 0 else None


@dataclass
class RankTable:
    tag: str
    pid: int
    tid: int
    records: list[StepRecord]
    device_id: int = -1
    step_window_overlaps: int = 0
    assertion_errors: list[str] = field(default_factory=list)


def match_steps_by_time(
    reference: list[StepRecord], other: list[StepRecord]
) -> list[tuple[int, int]]:
    """Pair steps of two ranks of the SAME run by GPU-window overlap.

    DP ranks step in lockstep inside one nsys session (shared timebase), but
    capture may start/stop one step apart per rank, so index pairing can be
    off by one. Two-pointer sweep: pair when windows overlap; otherwise
    advance whichever step ends earlier. Returns (ref_index, other_index).
    """
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < len(reference) and j < len(other):
        a, b = reference[i], other[j]
        if a.gpu_start < 0:
            i += 1
            continue
        if b.gpu_start < 0:
            j += 1
            continue
        if a.gpu_end <= b.gpu_start:
            i += 1
        elif b.gpu_end <= a.gpu_start:
            j += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def build_step_tables(
    trace: RawTrace,
    classifier: KernelClassifier | None = None,
) -> tuple[dict[str, RankTable], KernelClassifier]:
    """Assign every op to (step, phase), classify, and build per-step records."""
    classifier = classifier or KernelClassifier()
    node_labels: dict[tuple[int, int], tuple[str, str]] = getattr(
        trace, "graph_node_labels", {}
    )

    tables: dict[str, RankTable] = {}
    for pid, ops in sorted(trace.ops_by_pid.items()):
        # Threads with step markers in this pid.
        pid_step_threads = {
            tid: ranges for (p, tid), ranges in trace.steps.items() if p == pid
        }
        if not pid_step_threads:
            continue
        # This fork emits steps from one thread per worker process.
        for tid, step_ranges in sorted(pid_step_threads.items()):
            # GPU ops are per-device while NVTX steps are per-thread. Nsight's
            # own overlap recipes group by (pid, deviceId) for exactly this
            # reason: unioning two GPUs' timelines into one rank would invent
            # overlap that never happened. Build one table per device the
            # thread actually drove, and only widen the tag when there is more
            # than one, so single-GPU-per-process traces keep their tags.
            thread_devices = sorted({op[9] for op in ops if op[3] == tid})
            if not thread_devices:
                continue
            for device in thread_devices:
                phase_ranges = trace.phases.get((pid, tid), [])
                records = [
                    StepRecord(
                        seq=index + 1,
                        tokens=tokens,
                        cpu_start=start,
                        cpu_end=end,
                    )
                    for index, (start, end, tokens) in enumerate(step_ranges)
                ]
                if not records:
                    continue
                tag = f"pid{pid}.tid{tid}"
                if len(thread_devices) > 1:
                    tag = f"{tag}.dev{device}"
                table = RankTable(
                    tag=tag, pid=pid, tid=tid, records=records,
                    device_id=device,
                )

                # Pre-index dispatch ranges per step for routing-op attribution.
                phase_starts = [r[0] for r in phase_ranges]

                for op in ops:
                    (
                        gpu_start,
                        gpu_end,
                        stream,
                        op_tid,
                        api_start,
                        name,
                        kind,
                        extra,
                        node_id,
                        op_device,
                    ) = op
                    if op_device != device:
                        continue
                    if op_tid != tid:
                        # Op launched from a different thread of this process.
                        # It is handled by that thread's own table when one
                        # exists; otherwise it is counted as skipped so coverage
                        # reporting stays honest.
                        if op_tid not in pid_step_threads:
                            trace.skipped_other_thread += 1
                            trace.skipped_other_thread_ns += gpu_end - gpu_start
                        continue
                    step_index = _locate(step_ranges, api_start)
                    phase_index = _locate(phase_ranges, api_start) if step_index is not None else None

                    # CUDA-graph node path: phase/layer from graph construction.
                    phase = layer = None
                    if phase_index is not None:
                        _, _, phase, layer = phase_ranges[phase_index]
                    elif node_id is not None:
                        label = node_labels.get((pid, node_id))
                        if label is not None:
                            phase, layer = label

                    if step_index is None:
                        location = LOC_INTERSTICE
                        target = _preceding(step_ranges, api_start)
                        if target is None:
                            continue  # before the first step: warmup, ignore
                        record = records[target]
                    elif phase is None:
                        location = LOC_STEP
                        record = records[step_index]
                    else:
                        location = phase
                        record = records[step_index]

                    duration = gpu_end - gpu_start
                    coarse, group = classifier.record(location, name, duration)
                    interval = (gpu_start, gpu_end)
                    record.sums[coarse] += duration
                    record.sums["group:" + group] += duration
                    record.counts[coarse] += 1
                    if kind != "kernel":
                        record.memcpy_bytes += extra if kind == "memcpy" else 0

                    if location == LOC_INTERSTICE:
                        if coarse == DUMMY_MOE:
                            record.dummy.append(interval)
                        else:
                            record.interstice.append(interval)
                        continue

                    # Forward op: extend step GPU window.
                    if record.gpu_start < 0 or gpu_start < record.gpu_start:
                        record.gpu_start = gpu_start
                    if gpu_end > record.gpu_end:
                        record.gpu_end = gpu_end

                    if coarse == COMM:
                        record.comm.append(interval)
                        if group == "comm_combine":
                            record.comm_combine.append(interval)
                        else:
                            record.comm_dispatch.append(interval)
                    elif coarse == EXPERT:
                        record.expert.append(interval)
                    elif coarse == OTHER_MOE:
                        record.other_moe.append(interval)
                    else:
                        record.non_moe.append(interval)
                        if kind == "kernel":
                            record.non_moe_kernels += 1

                    # Layer attribution for envelopes / comm windows.
                    env_layer = None
                    if phase is not None and layer is not None:
                        env_layer = layer
                    elif coarse == OTHER_MOE and location == LOC_STEP:
                        # Routing op: attribute to the next dispatch range in the
                        # same step on this thread.
                        nxt = bisect_right(phase_starts, api_start)
                        while nxt < len(phase_ranges):
                            candidate = phase_ranges[nxt]
                            if candidate[0] > record.cpu_end:
                                break
                            if candidate[2] == LOC_DISPATCH:
                                env_layer = candidate[3]
                                break
                            nxt += 1
                    if env_layer is not None:
                        env = record.layer_env.get(env_layer)
                        if env is None:
                            record.layer_env[env_layer] = [gpu_start, gpu_end]
                        else:
                            if gpu_start < env[0]:
                                env[0] = gpu_start
                            if gpu_end > env[1]:
                                env[1] = gpu_end
                    if coarse == COMM and layer is not None:
                        slot = record.layer_comm.setdefault(
                            layer,
                            {
                                "dispatch": [None, None, 0],
                                "combine": [None, None, 0],
                            },
                        )
                        part = "combine" if group == "comm_combine" else "dispatch"
                        window = slot[part]
                        if window[0] is None or gpu_start < window[0]:
                            window[0] = gpu_start
                        if window[1] is None or gpu_end > window[1]:
                            window[1] = gpu_end
                        window[2] += duration

                # Legacy phase spans: per phase-range instance, span of its ops.
                span_state: dict[int, list[int]] = {}
                for op in ops:
                    gpu_start, gpu_end, _, op_tid, api_start = op[0], op[1], op[2], op[3], op[4]
                    if op_tid != tid or op[9] != device:
                        continue
                    phase_index = _locate(phase_ranges, api_start)
                    if phase_index is None:
                        continue
                    window = span_state.get(phase_index)
                    if window is None:
                        span_state[phase_index] = [gpu_start, gpu_end]
                    else:
                        if gpu_start < window[0]:
                            window[0] = gpu_start
                        if gpu_end > window[1]:
                            window[1] = gpu_end
                for phase_index, (lo, hi) in span_state.items():
                    start, _, phase, _ = phase_ranges[phase_index]
                    step_index = _locate(step_ranges, start)
                    if step_index is not None:
                        records[step_index].phase_spans[phase] += hi - lo

                # Workload signature: crc over launch-ordered non-MoE kernels.
                for record in records:
                    record.finalize()
                crc_by_step: dict[int, int] = {}
                for op in ops:
                    gpu_start, gpu_end, _, op_tid, api_start, name, kind = (
                        op[0], op[1], op[2], op[3], op[4], op[5], op[6]
                    )
                    if op_tid != tid or kind != "kernel" or op[9] != device:
                        continue
                    step_index = _locate(step_ranges, api_start)
                    if step_index is None:
                        continue
                    phase_index = _locate(phase_ranges, api_start)
                    location = phase_ranges[phase_index][2] if phase_index is not None else LOC_STEP
                    coarse, group, _ = classifier.classify(location, name)
                    # Workload signature over ATTENTION kernels only: they are
                    # router-independent and capture batch/seqlen shapes fully.
                    # Broader NON_MOE hashing leaks router-adjacent elementwise
                    # ops (e.g. top-k weight renormalisation) and then differs on
                    # every step between routers by construction.
                    if coarse != NON_MOE or group != "attention":
                        continue
                    grid = op[7]
                    seq = records[step_index].seq
                    crc_by_step[seq] = zlib.crc32(
                        struct.pack("<IQ", zlib.crc32(name.encode()) & 0xFFFFFFFF, grid),
                        crc_by_step.get(seq, 0),
                    )
                for record in records:
                    record.non_moe_crc = crc_by_step.get(record.seq, 0)

                # next-step windows + overlap detection + assertions.
                with_window = [r for r in records if r.gpu_start >= 0]
                for current, following in zip(with_window, with_window[1:]):
                    current.next_gpu_start = following.gpu_start
                    if following.gpu_start < current.gpu_end:
                        table.step_window_overlaps += 1
                for record in records:
                    table.assertion_errors.extend(record.assert_sane())
                tables[table.tag] = table

    return tables, classifier
