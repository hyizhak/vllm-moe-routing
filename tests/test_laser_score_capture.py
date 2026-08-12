# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import torch

from vllm.model_executor.layers.fused_moe import laser_score_capture


def test_router_score_capture_writes_indexed_float32(tmp_path, monkeypatch):
    trigger = tmp_path / "enabled"
    trigger.touch()
    monkeypatch.setenv("VLLM_ROUTER_SCORE_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_ROUTER_SCORE_CAPTURE_TRIGGER", str(trigger))
    monkeypatch.setenv("RANK", "3")
    laser_score_capture._STATE.clear()

    logits = torch.tensor([[1.25, -2.5], [3.0, 4.5]], dtype=torch.float32)
    laser_score_capture.maybe_capture_router_logits(
        layer_name="model.layers.4.mlp.experts",
        router_logits=logits,
        top_k=2,
        scoring_func="softmax",
        use_grouped_topk=False,
        topk_group=None,
        num_expert_group=None,
        routed_scaling_factor=1.0,
        renormalize=True,
        e_score_correction_bias=None,
    )

    index_path = next(tmp_path.glob("rank3-pid*.jsonl"))
    binary_path = next(tmp_path.glob("rank3-pid*.f32"))
    record = json.loads(index_path.read_text(encoding="utf-8"))
    restored = np.fromfile(binary_path, dtype=np.float32).reshape(2, 2)

    assert record["layer_name"] == "model.layers.4.mlp.experts"
    assert record["byte_length"] == logits.numel() * 4
    np.testing.assert_array_equal(restored, logits.numpy())
