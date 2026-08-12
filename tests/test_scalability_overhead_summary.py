# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "scalability_simulation"
    / "benchmark_overhead_matrix.py"
)
SPEC = importlib.util.spec_from_file_location("benchmark_overhead_matrix", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
overhead = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = overhead
SPEC.loader.exec_module(overhead)


def test_overhead_summary_combines_measured_components_and_scales_launches(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(overhead, "REPO_ROOT", tmp_path)
    out_dir = tmp_path / "out"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True)
    route = {
        "results": {
            "torch_fused_topk": {"avg_ms": 0.010, "p50_ms": 0.010},
            "laser": {
                "installed": {
                    "5": {
                        "alloc_steady_uniform_plus_kernel": {
                            "avg_ms": 0.020,
                            "p50_ms": 0.020,
                        }
                    }
                }
            },
        }
    }
    post = {
        "check_ok": True,
        "bench": {
            "derive_pools": {"avg_ms": 0.030, "p50_ms": 0.030},
            "count_and_mark": {"avg_ms": 0.010, "p50_ms": 0.010},
            "place": {"avg_ms": 0.010, "p50_ms": 0.010},
            "active_stage_net": {"p50_ms": 0.050},
        },
    }
    (raw_dir / "mixtral_256_routing.json").write_text(json.dumps(route))
    (raw_dir / "mixtral_256_post_balance.json").write_text(json.dumps(post))
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps([{"model": "mixtral", "tokens_per_launch": {"p50": 194}}])
    )
    args = Namespace(
        out_dir=out_dir,
        calibration=calibration,
        models=["mixtral"],
        num_tokens=[256],
        gpu_counts=[2, 32],
    )

    components, scale = overhead.summarize_measurements(args)
    assert components[0]["pb_total_us"] == pytest.approx(50.0)
    assert components[0]["ours_total_us"] == pytest.approx(70.0)
    assert components[0]["incremental_us_per_moe_layer"] == pytest.approx(60.0)
    assert scale[0]["incremental_critical_path_ms"] == pytest.approx(1.92)
    assert scale[0]["ours_launches_cluster"] == 6 * 32 * 2
    assert scale[1]["ours_launches_cluster"] == 6 * 32 * 32
    assert scale[1]["incremental_cluster_gpu_ms"] == pytest.approx(1.92 * 32)
