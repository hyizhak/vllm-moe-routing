"""Unit tests for the interval-correct trace decomposition helpers.

Run:  python -m pytest experiments/tests/test_nsys_intervals.py -q
No GPU, nsys binary, or trace files required.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import nsys_intervals as ni  # noqa: E402


# ---------------------------------------------------------------------------
# Interval arithmetic
# ---------------------------------------------------------------------------


def test_merge_intervals_basic():
    assert ni.merge_intervals([]) == []
    assert ni.merge_intervals([(5, 3)]) == []  # inverted dropped
    assert ni.merge_intervals([(0, 10)]) == [(0, 10)]
    assert ni.merge_intervals([(0, 5), (5, 10)]) == [(0, 10)]  # adjacency
    assert ni.merge_intervals([(0, 4), (6, 8), (3, 7)]) == [(0, 8)]
    assert ni.merge_intervals([(10, 12), (0, 2)]) == [(0, 2), (10, 12)]
    # containment
    assert ni.merge_intervals([(0, 10), (2, 3), (4, 5)]) == [(0, 10)]


def test_union_length():
    assert ni.union_length([]) == 0
    assert ni.union_length([(0, 5), (10, 12)]) == 7


def test_intersect_merged():
    a = [(0, 10), (20, 30)]
    b = [(5, 25)]
    assert ni.intersect_merged(a, b) == [(5, 10), (20, 25)]
    assert ni.intersect_merged(a, []) == []
    assert ni.intersect_merged([(0, 5)], [(5, 8)]) == []  # touching, no overlap
    # identical lists intersect to themselves
    assert ni.intersect_merged(a, a) == a


def test_subtract_merged():
    a = [(0, 10)]
    assert ni.subtract_merged(a, [(3, 5)]) == [(0, 3), (5, 10)]
    assert ni.subtract_merged(a, [(0, 10)]) == []
    assert ni.subtract_merged(a, []) == [(0, 10)]
    assert ni.subtract_merged(a, [(10, 20)]) == [(0, 10)]
    assert ni.subtract_merged([(0, 4), (6, 10)], [(2, 8)]) == [(0, 2), (8, 10)]
    # b interval entirely before a
    assert ni.subtract_merged([(5, 9)], [(0, 2), (6, 7)]) == [(5, 6), (7, 9)]


def test_set_identities_random():
    """|A| = |A∩B| + |A\\B| and |A∪B| = |A| + |B| − |A∩B| on pseudo-random sets."""
    import random

    rng = random.Random(1234)
    for _ in range(50):
        a = ni.merge_intervals(
            [(s, s + rng.randint(1, 40)) for s in rng.sample(range(0, 1000), 12)]
        )
        b = ni.merge_intervals(
            [(s, s + rng.randint(1, 40)) for s in rng.sample(range(0, 1000), 12)]
        )
        inter = ni.intersect_merged(a, b)
        diff = ni.subtract_merged(a, b)
        union = ni.merge_intervals([*a, *b])
        assert ni.union_length(a) == ni.union_length(inter) + ni.union_length(diff)
        assert (
            ni.union_length(union)
            == ni.union_length(a) + ni.union_length(b) - ni.union_length(inter)
        )


def test_clip_merged():
    assert ni.clip_merged([(0, 10), (20, 30)], 5, 25) == [(5, 10), (20, 25)]
    assert ni.clip_merged([(0, 10)], 12, 20) == []


def test_percentile_and_stats():
    values = [float(v) for v in range(1, 101)]  # 1..100
    assert ni.percentile(sorted(values), 0.5) == pytest.approx(50.5)
    assert ni.percentile(sorted(values), 0.0) == 1.0
    assert ni.percentile(sorted(values), 1.0) == 100.0
    assert ni.percentile([7.0], 0.9) == 7.0
    block = ni.stats_block(values)
    assert block["n"] == 100
    assert block["mean"] == pytest.approx(50.5)
    assert block["p99_tail_n"] == 1
    assert block["p99_weak_tail"] is True
    assert ni.stats_block([]) == {"n": 0}
    big = ni.stats_block([1.0] * 1000)
    assert big["p99_tail_n"] == 10
    assert big["p99_weak_tail"] is False


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


CASES = [
    # (location, kernel name, expected coarse, expected group)
    (ni.LOC_DISPATCH, "void deep_ep::intranode::dispatch<(int)2>", ni.COMM, "comm_dispatch"),
    (ni.LOC_DISPATCH, "void deep_ep::intranode::notify_dispatch<(int)2>", ni.COMM, "comm_dispatch"),
    (ni.LOC_DISPATCH, "void deep_ep::layout::get_dispatch_layout<...>", ni.OTHER_MOE, "moe_layout"),
    # Same kernels under the ``legacy::`` namespace segment DeepEP moved them
    # to. get_dispatch_layout is the one that regressed: with the rule pattern
    # anchored at ``deep_ep::layout::`` it fell through to comm_dispatch and
    # counted local layout compute as communication.
    (ni.LOC_DISPATCH, "void deep_ep::legacy::layout::get_dispatch_layout<...>", ni.OTHER_MOE, "moe_layout"),
    (ni.LOC_DISPATCH, "void deep_ep::legacy::intranode::dispatch<(int)2>", ni.COMM, "comm_dispatch"),
    (ni.LOC_DISPATCH, "void deep_ep::legacy::intranode::notify_dispatch<(int)2>", ni.COMM, "comm_dispatch"),
    (ni.LOC_DISPATCH, "void deep_ep::legacy::internode_ll::dispatch<(bool)0, (bool)0, (int)2048>", ni.COMM, "comm_dispatch"),
    (ni.LOC_COMBINE, "void deep_ep::legacy::intranode::combine<bf16>", ni.COMM, "comm_combine"),
    (ni.LOC_COMBINE, "void deep_ep::legacy::intranode::cached_notify_combine<(int)2>", ni.COMM, "comm_combine"),
    (ni.LOC_COMBINE, "void deep_ep::legacy::internode_ll::combine<(bool)0, (int)2048, (int)11, (int)4>", ni.COMM, "comm_combine"),
    (ni.LOC_DISPATCH, "void at::native::vectorized_elementwise_kernel<...>", ni.OTHER_MOE, "moe_glue_dispatch"),
    (ni.LOC_COMBINE, "void deep_ep::intranode::combine<bf16>", ni.COMM, "comm_combine"),
    (ni.LOC_COMBINE, "void deep_ep::intranode::cached_notify_combine<(int)2>", ni.COMM, "comm_combine"),
    (ni.LOC_COMBINE, "void cutlass::Kernel2<cutlass_80_tensorop_...>", ni.EXPERT, "shared_expert"),
    (ni.LOC_COMBINE, "void cublasLt::splitKreduce_kernel<...>", ni.EXPERT, "shared_expert"),
    (ni.LOC_COMBINE, "void at::native::elementwise_kernel<silu...>", ni.EXPERT, "shared_expert"),
    (ni.LOC_COMPUTE, "fused_moe_kernel", ni.EXPERT, "expert_gemm"),
    (ni.LOC_COMPUTE, "void vllm::act_and_mul_kernel<c10::BFloat16, silu>", ni.EXPERT, "expert_activation"),
    (ni.LOC_COMPUTE, "void vllm::moe::moe_align_block_size_small_batch_expert_kernel<long>", ni.OTHER_MOE, "moe_glue_compute"),
    # BatchedTritonExperts (DeepEP low-latency decode path). Named rules --
    # not the catch-all -- must claim these; they are the dominant kernel of
    # every LL trace.
    (ni.LOC_COMPUTE, "batched_triton_kernel", ni.EXPERT, "expert_gemm"),
    (ni.LOC_COMPUTE, "expert_triton_kernel", ni.EXPERT, "expert_gemm"),
    # Default-to-compute: an unrecognised kernel inside the compute phase is
    # expert work, and lands in its own group so the audit map still shows
    # that only the catch-all matched it.
    (ni.LOC_COMPUTE, "void at::native::reduce_kernel<sum...>", ni.EXPERT, "expert_other"),
    # ... but non-kernel ops are still glue, never compute.
    (ni.LOC_COMPUTE, "memcpy", ni.OTHER_MOE, "moe_glue_compute"),
    (ni.LOC_COMPUTE, "memset", ni.OTHER_MOE, "moe_glue_compute"),
    (ni.LOC_STEP, "void at::native::sbtopk::gatherTopK<c10::BFloat16, ...>", ni.OTHER_MOE, "moe_routing"),
    # Mixtral's gating softmax lives in the vllm::moe namespace and must be
    # MoE-classified (glue) so it never leaks into the attention signature.
    (ni.LOC_STEP, "void vllm::moe::topkGatingSoftmax<...>", ni.OTHER_MOE, "moe_glue_step"),
    (ni.LOC_STEP, "void vllm::moe::laserRoutingSoftmax<(bool)1, ...>", ni.OTHER_MOE, "moe_routing"),
    (ni.LOC_STEP, "triton_red_fused__softmax_exp_max_prepare_softmax_online_sub_view_0", ni.OTHER_MOE, "moe_routing"),
    (ni.LOC_STEP, "triton_poi_fused__to_copy_2", ni.OTHER_MOE, "moe_routing"),
    # RMSNorm feeding the MoE block contains "moe" in its inductor name but
    # must remain NON_MOE.
    (ni.LOC_STEP, "triton_red_fused__to_copy_add_mean_moe_forward_shared_mul_pow_rsqrt_0", ni.NON_MOE, "norm_elementwise"),
    (ni.LOC_STEP, "void flash::flash_fwd_splitkv_kernel<...>", ni.NON_MOE, "attention"),
    (ni.LOC_STEP, "void vllm::reshape_and_cache_flash_kernel<...>", ni.NON_MOE, "attention"),
    (ni.LOC_STEP, "void cutlass::Kernel2<cutlass_80_tensorop_bf16_...>", ni.NON_MOE, "dense_gemm"),
    (ni.LOC_STEP, "ncclDevKernel_AllReduce_Sum_u32_RING_LL(...)", ni.NON_MOE, "collective"),
    (ni.LOC_STEP, "memcpy", ni.NON_MOE, "memcpy_other"),
    (ni.LOC_INTERSTICE, "void deep_ep::intranode::dispatch<(int)2>", ni.COMM, "comm_dispatch"),
    (ni.LOC_INTERSTICE, "fused_moe_kernel", ni.DUMMY_MOE, "dummy_moe"),
    (ni.LOC_INTERSTICE, "void at::native::reduce_kernel<(int)512, ..., ArgMaxOps<float>, ...>", ni.NON_MOE, "sampler"),
    (ni.LOC_INTERSTICE, "void cutlass::Kernel2<...>", ni.NON_MOE, "interstice_other"),
    (ni.LOC_INTERSTICE, "memcpy", ni.NON_MOE, "memcpy_other"),
]


@pytest.mark.parametrize("location,name,coarse,group", CASES)
def test_classification(location, name, coarse, group):
    classifier = ni.KernelClassifier()
    got_coarse, got_group, _ = classifier.classify(location, name)
    assert (got_coarse, got_group) == (coarse, group)


def test_named_rules_claim_the_expert_kernels():
    """The expert kernel of each path must be matched by name, not defaulted.

    ``batched_triton_kernel`` reached 4.9e6 ms of corpus GPU time while the
    catch-all was silently absorbing it, so guard both expert paths here:
    DeepEP HT runs TritonExperts (``fused_moe_kernel``) and DeepEP LL runs
    BatchedTritonExperts (``batched_triton_kernel``).
    """
    classifier = ni.KernelClassifier()
    for name in ("fused_moe_kernel", "batched_triton_kernel"):
        coarse, group, _ = classifier.classify(ni.LOC_COMPUTE, name)
        assert (coarse, group) == (ni.EXPERT, "expert_gemm")
        classifier.record(ni.LOC_COMPUTE, name, 1_000)
    assert classifier.defaulted == {}


def test_defaulted_tracks_catch_all_hits():
    classifier = ni.KernelClassifier()
    classifier.record(ni.LOC_COMPUTE, "fused_moe_kernel", 100)
    classifier.record(ni.LOC_COMPUTE, "some_unknown_kernel", 250)
    classifier.record(ni.LOC_COMPUTE, "some_unknown_kernel", 250)
    # Every location has a catch-all, so nothing is ever "unclassified";
    # `defaulted` is the diagnostic that actually fires.
    assert classifier.unmatched == {}
    assert classifier.defaulted == {(ni.LOC_COMPUTE, "some_unknown_kernel"): [2, 500]}


def test_deep_ep_interstice_is_comm_not_dummy():
    """DeepEP kernels match before the interstice DUMMY rules by design: a
    dummy forward's dispatch is still communication. The dummy_moe bucket is
    for expert/glue work; the analyzer keeps ALL interstice ops out of step
    unions either way (comm-classified interstice ops land in interstice)."""
    classifier = ni.KernelClassifier()
    coarse, _, _ = classifier.classify(
        ni.LOC_INTERSTICE, "void deep_ep::intranode::combine<...>"
    )
    assert coarse == ni.COMM


def test_mapping_report_records_observations():
    classifier = ni.KernelClassifier()
    classifier.record(ni.LOC_COMPUTE, "fused_moe_kernel", 1000)
    classifier.record(ni.LOC_COMPUTE, "fused_moe_kernel", 500)
    report = classifier.mapping_report()
    observed = [
        row for row in report["observed"] if row["name"] == "fused_moe_kernel"
    ]
    assert len(observed) == 1
    assert observed[0]["count"] == 2
    assert observed[0]["total_ms"] == pytest.approx(0.0015)
    assert observed[0]["coarse"] == ni.EXPERT
    assert any(rule["pattern"] for rule in report["rules"])


# ---------------------------------------------------------------------------
# Step assembly on a synthetic trace
# ---------------------------------------------------------------------------


def _op(start, end, stream, tid, api_start, name, kind="kernel", extra=0, node=None,
        device=0):
    return (start, end, stream, tid, api_start, name, kind, extra, node, device)


def _synthetic_trace():
    """One pid, one thread, two steps.

    CPU timeline (ns)      : step1 range [1000, 2000], step2 [3000, 4000]
    step1 phases           : dispatch [1100,1200], compute [1250,1350],
                             combine [1400,1500]
    GPU timeline           : routing 900-1000 (launched in-step at 1050)
                             dispatch kernel (comm stream) 1000-1600
                             expert kernel  (main stream)  1300-1500
                             shared expert inside combine  1550-1650
                             non-moe attention              700-900
                             sampler in interstice          2100-2200
    """
    trace = ni.RawTrace(sqlite_path="synthetic")
    tid = 7
    pid = 42
    trace.steps = {(pid, tid): [(1000, 2000, 32), (3000, 4000, 32)]}
    trace.phases = {
        (pid, tid): [
            (1100, 1200, "dispatch", "L0"),
            (1250, 1350, "compute", "L0"),
            (1400, 1500, "combine", "L0"),
            (3100, 3200, "dispatch", "L0"),
            (3250, 3350, "compute", "L0"),
            (3400, 3500, "combine", "L0"),
        ]
    }
    ops = [
        # step 1 forward
        _op(700, 900, 1, tid, 1010, "void flash::flash_fwd_splitkv_kernel<x>"),
        _op(900, 1000, 1, tid, 1050, "void at::native::sbtopk::gatherTopK<x>"),
        _op(1000, 1600, 2, tid, 1150, "void deep_ep::intranode::dispatch<x>"),
        _op(1300, 1500, 1, tid, 1300, "fused_moe_kernel"),
        _op(1550, 1650, 1, tid, 1450, "void cutlass::Kernel2<shared>"),
        # interstice after step 1
        _op(2100, 2200, 1, tid, 2500, "void at::native::reduce_kernel<ArgMaxOps>"),
        # step 2 forward (same shape, shifted by 2000)
        _op(2700, 2900, 1, tid, 3010, "void flash::flash_fwd_splitkv_kernel<x>"),
        _op(2900, 3000, 1, tid, 3050, "void at::native::sbtopk::gatherTopK<x>"),
        _op(3000, 3600, 2, tid, 3150, "void deep_ep::intranode::dispatch<x>"),
        _op(3300, 3500, 1, tid, 3300, "fused_moe_kernel"),
        _op(3550, 3650, 1, tid, 3450, "void cutlass::Kernel2<shared>"),
    ]
    trace.ops_by_pid = {pid: sorted(ops, key=lambda o: o[0])}
    return trace


def test_build_step_tables_synthetic():
    trace = _synthetic_trace()
    tables, classifier = ni.build_step_tables(trace)
    assert list(tables) == ["pid42.tid7"]
    table = tables["pid42.tid7"]
    assert table.assertion_errors == []
    assert len(table.records) == 2

    record = table.records[0]
    assert record.tokens == 32
    derived = record.derived()
    # comm = dispatch kernel [1000,1600]
    assert derived["comm_active"] == 600
    # expert = fused_moe [1300,1500] + shared [1550,1650]
    assert derived["compute_active"] == 300
    # overlap = fused∩dispatch [1300,1500] + shared∩dispatch [1550,1600]
    assert derived["comm_compute_overlap"] == 250
    assert derived["comm_only"] == 350
    assert derived["compute_only"] == 50
    # other_moe = routing gatherTopK [900,1000]
    assert derived["other_moe_active"] == 100
    # envelope: routing attributed to L0 -> env [900, 1650]
    assert derived["moe_wall"] == 750
    # covered = [900,1000] ∪ [1000,1600] ∪ [1550,1650] = [900,1650] minus gap?
    # dispatch ends 1600, shared starts 1550 -> contiguous: covered 750
    assert derived["moe_covered"] == 750
    assert derived["moe_bubble"] == 0
    # non-moe = attention [700,900]
    assert derived["non_moe"] == 200
    # step window = [700, 1650]
    assert record.gpu_start == 700 and record.gpu_end == 1650
    assert derived["wall"] == 950
    # idle = wall - |all unions| = 950 - (700..1650 minus [1000?]...)
    # active = [700,1000] ∪ [1000,1600] ∪ [1550,1650] = 950 -> idle 0
    assert derived["gpu_idle"] == 0
    # interstice sampler [2100,2200]
    assert derived["interstice"] == 100
    assert record.sums["group:sampler"] == 100
    # cycle = next step window start (2700) - own start (700)
    assert derived["cycle"] == 2000
    # phase spans: dispatch instance span = 600 (its only op)
    assert record.phase_spans["dispatch"] == 600
    assert record.phase_spans["compute"] == 200
    assert record.phase_spans["combine"] == 100

    # workload signature: identical steps must hash identically
    second = table.records[1]
    assert record.non_moe_crc == second.non_moe_crc != 0
    # second step: no following step -> cycle covers its own extent
    assert second.next_gpu_start == -1


def test_match_steps_by_time_offset():
    def rec(start, end):
        r = ni.StepRecord(seq=0, tokens=1, cpu_start=0, cpu_end=0)
        r.gpu_start = start
        r.gpu_end = end
        return r

    reference = [rec(0, 10), rec(20, 30), rec(40, 50)]
    other = [rec(21, 31), rec(41, 51), rec(60, 70)]  # first step not captured
    assert ni.match_steps_by_time(reference, other) == [(1, 0), (2, 1)]


def test_sanity_assertions_clean_on_wellformed_records():
    """The step invariants are guaranteed by construction (derived() computes
    every quantity from the same merged lists), so on well-formed records the
    assertion list must be empty; helper-level correctness that the
    guarantees rest on is covered by test_set_identities_random."""
    trace = _synthetic_trace()
    tables, _ = ni.build_step_tables(trace)
    for record in tables["pid42.tid7"].records:
        assert record.assert_sane() == []


# ---------------------------------------------------------------------------
# Sidecar alignment (analyze_time_breakdown helpers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compressed", [False, True])
def test_load_sidecar_files_plain_and_gzip(tmp_path, compressed):
    import analyze_time_breakdown as atb

    suffix = ".jsonl.gz" if compressed else ".jsonl"
    path = tmp_path / f"rank0-pid7{suffix}"
    rows = [
        {
            "pid": 7,
            "seq": 3,
            "send_rows": 8,
            "send_to_rank": [4, 4],
            "recv_rows": 8,
        },
        {
            "pid": 7,
            "seq": 3,
            "send_rows": 8,
            "send_to_rank": [4, 4],
            "recv_rows": 8,
        },
    ]
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    loaded = atb.load_sidecar_files(str(tmp_path))
    assert list(loaded) == [7]
    assert loaded[7][0]["seq"] == 3
    assert loaded[7][0]["tokens"] == 8
    assert loaded[7][0]["tokens_dispatched"] == 16


def test_load_sidecar_rejects_incomplete_real_rows(tmp_path):
    import analyze_time_breakdown as atb

    path = tmp_path / "rank0-pid7.jsonl"
    path.write_text(
        json.dumps(
            {
                "pid": 7,
                "seq": 3,
                "dummy": False,
                "send_rows": 8,
                "send_to_rank": None,
                "recv_rows": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Incomplete DeepEP sidecar row"):
        atb.load_sidecar_files(str(tmp_path))


def test_load_sidecar_allows_incomplete_dummy_rows(tmp_path):
    import analyze_time_breakdown as atb

    path = tmp_path / "rank0-pid7.jsonl"
    path.write_text(
        json.dumps(
            {
                "pid": 7,
                "seq": 3,
                "dummy": True,
                "send_rows": 8,
                "send_to_rank": None,
                "recv_rows": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = atb.load_sidecar_files(str(tmp_path))
    assert loaded[7][0]["dummy"] is True
    assert loaded[7][0]["recv_rows"] == 0


def test_align_sidecar():
    import analyze_time_breakdown as atb

    def rec(tokens):
        r = ni.StepRecord(seq=0, tokens=tokens, cpu_start=0, cpu_end=0)
        return r

    rank = atb.IntervalRank(
        tag="pid1.tid1",
        pid=1,
        tid=1,
        kept=[rec(32), rec(32), rec(48)],
        skipped=[],
        derived={},
        window_overlaps=0,
        assertion_errors=[],
    )
    forwards = [
        {"tokens": 8, "dummy": False},
        {"tokens": 1, "dummy": True},  # dummy rows are ignored
        {"tokens": 32, "dummy": False},
        {"tokens": 32, "dummy": False},
        {"tokens": 48, "dummy": False},
    ]
    ok, detail = atb.align_sidecar_to_rank(rank, forwards)
    assert ok, detail
    assert [f["tokens"] for f in rank.sidecar] == [32, 32, 48]

    rank.sidecar = None
    bad = [{"tokens": 9, "dummy": False}] * 5
    ok, detail = atb.align_sidecar_to_rank(rank, bad)
    assert not ok


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _two_device_trace():
    """One pid, one thread, driving two GPUs with temporally coincident work.

    DeepEP comm runs on device 0 over [1000, 1600); an expert GEMM runs on
    device 1 over [1300, 1500). They never share a GPU, so neither rank may
    report comm/compute overlap -- unioning the two devices into one rank
    would invent 200 ns of it.
    """
    trace = ni.RawTrace(sqlite_path="synthetic-2dev")
    tid, pid = 7, 42
    trace.steps = {(pid, tid): [(1000, 2000, 32)]}
    trace.phases = {
        (pid, tid): [
            (1100, 1200, "dispatch", "L0"),
            (1250, 1350, "compute", "L0"),
        ]
    }
    ops = [
        _op(1000, 1600, 1, tid, 1150, "void deep_ep::intranode::dispatch<x>",
            device=0),
        _op(1300, 1500, 2, tid, 1300, "fused_moe_kernel", device=1),
    ]
    trace.ops_by_pid = {pid: sorted(ops, key=lambda o: o[0])}
    return trace


def test_devices_are_not_unioned_into_one_rank():
    tables, _ = ni.build_step_tables(_two_device_trace())
    assert sorted(tables) == ["pid42.tid7.dev0", "pid42.tid7.dev1"]
    assert {t.device_id for t in tables.values()} == {0, 1}

    dev0 = tables["pid42.tid7.dev0"].records[0].derived()
    dev1 = tables["pid42.tid7.dev1"].records[0].derived()
    # Device 0 holds only the comm kernel, device 1 only the expert kernel.
    assert (dev0["comm_active"], dev0["compute_active"]) == (600, 0)
    assert (dev1["comm_active"], dev1["compute_active"]) == (0, 200)
    # Neither may claim overlap: the kernels ran on different GPUs.
    assert dev0["comm_compute_overlap"] == 0
    assert dev1["comm_compute_overlap"] == 0
    for table in tables.values():
        assert table.assertion_errors == []


def test_single_device_keeps_the_plain_tag():
    """The common case must not churn rank tags in stored analyses."""
    tables, _ = ni.build_step_tables(_synthetic_trace())
    assert list(tables) == ["pid42.tid7"]
    assert tables["pid42.tid7"].device_id == 0


# ---------------------------------------------------------------------------
# Graph-node label persistence and coverage reporting.
# ---------------------------------------------------------------------------


def _minimal_graph_sqlite(path, node_id=555, with_graph_table=False,
                          kernel_name="batched_triton_kernel"):
    """Smallest sqlite load_raw_trace will ingest: one graph kernel in a step."""
    import sqlite3 as _sq

    con = _sq.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, text TEXT,
                                  globalTid INT, textId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT,
                                  globalTid INT, correlationId INT, nameId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT,
                                  globalPid INT, correlationId INT, graphNodeId INT,
                                  deviceId INT, demangledName INT,
                                  gridX INT, gridY INT, gridZ INT);
        """
    )
    gtid = (42 << 24) | 7  # _pid_of/_serialized_tid split on the 24-bit boundary
    con.execute("INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch')")
    con.execute("INSERT INTO StringIds VALUES (2, ?)", (kernel_name,))
    con.execute(
        "INSERT INTO NVTX_EVENTS VALUES (1000, 2000, 0,"
        " 'vllm_moe_step|tokens=32', ?, NULL)",
        (gtid,),
    )
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1100, 1110, ?, 9, 1)",
        (gtid,),
    )
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL"
        " VALUES (1200, 1400, 7, ?, 9, ?, 0, 2, 1, 1, 1)",
        (gtid, node_id),
    )
    con.commit()
    con.close()


def test_graph_label_coverage_counts_labelled_nodes(tmp_path):
    db = tmp_path / "trace.2.sqlite"
    _minimal_graph_sqlite(db, node_id=555)
    pid = ni._pid_of((42 << 24) | 7)

    unlabelled = ni.load_raw_trace(db)
    assert unlabelled.graph_ops == 1
    assert unlabelled.graph_ops_labelled == 0

    labelled = ni.load_raw_trace(db, {(pid, 555): ("compute", "L0")})
    assert labelled.graph_ops == 1
    assert labelled.graph_ops_labelled == 1

    # The metric that gates the DEGRADED warning is the MoE-only one.
    assert (unlabelled.graph_moe_ops, unlabelled.graph_moe_ops_unlabelled) == (1, 1)
    assert (labelled.graph_moe_ops, labelled.graph_moe_ops_unlabelled) == (1, 0)


def test_unlabelled_non_moe_graph_op_is_not_stranded(tmp_path):
    """Attention/norm graph nodes sit in no MoE phase and never carry a label.

    Gating on overall label coverage called a perfectly good trace degraded --
    at bs32 the non-MoE graph nodes outnumbered the MoE ones roughly 6:1, so
    coverage read 39% on a run whose every deep_ep and expert kernel was
    correctly placed. Only stranded MoE ops count.
    """
    db = tmp_path / "trace.2.sqlite"
    _minimal_graph_sqlite(
        db, node_id=777, kernel_name="void flash::flash_fwd_splitkv_kernel<x>"
    )
    trace = ni.load_raw_trace(db)
    assert trace.graph_ops == 1
    assert trace.graph_ops_labelled == 0     # unlabelled...
    assert trace.graph_moe_ops == 0          # ...but not MoE, so not stranded
    assert trace.graph_moe_ops_unlabelled == 0


def test_unlabelled_graph_op_degrades_to_step_location(tmp_path):
    """The failure the coverage warning exists to catch."""
    db = tmp_path / "trace.2.sqlite"
    _minimal_graph_sqlite(db, node_id=555)
    pid = ni._pid_of((42 << 24) | 7)

    _, without = ni.build_step_tables(ni.load_raw_trace(db))
    assert [
        (o[0], o[3]) for o in
        [(loc, nm, co, gp) for (loc, nm, co, gp) in without.observed]
    ] == [("step", "moe_glue_step")]

    _, with_labels = ni.build_step_tables(
        ni.load_raw_trace(db, {(pid, 555): ("compute", "L0")})
    )
    assert [
        (o[0], o[3]) for o in
        [(loc, nm, co, gp) for (loc, nm, co, gp) in with_labels.observed]
    ] == [("compute", "expert_gemm")]
