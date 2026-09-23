"""The patched HuggingFace MoE block must reproduce each family's own routing
exactly when the allocator is pinned to the default k, and honour variable
k* otherwise. Tiny random configs, CPU only."""

import pytest
import torch

pytest.importorskip("transformers")

from transformers import (  # noqa: E402
    MixtralConfig,
    MixtralForCausalLM,
    OlmoeConfig,
    OlmoeForCausalLM,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from baselines.ada_k.hf import (  # noqa: E402
    AdaKController,
    RolloutCollector,
    find_moe_blocks,
    patch_model,
)

COMMON = dict(
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=97,
    max_position_embeddings=64,
)


def _build(family):
    torch.manual_seed(0)
    if family == "mixtral":
        cfg = MixtralConfig(num_local_experts=6, num_experts_per_tok=2, **COMMON)
        return MixtralForCausalLM(cfg).eval(), 2, 6
    if family == "qwen3_moe":
        cfg = Qwen3MoeConfig(
            num_experts=6,
            num_experts_per_tok=3,
            moe_intermediate_size=24,
            norm_topk_prob=True,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            **COMMON,
        )
        return Qwen3MoeForCausalLM(cfg).eval(), 3, 6
    if family == "qwen2_moe":
        cfg = Qwen2MoeConfig(
            num_experts=6,
            num_experts_per_tok=3,
            moe_intermediate_size=24,
            shared_expert_intermediate_size=24,
            norm_topk_prob=False,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            **COMMON,
        )
        return Qwen2MoeForCausalLM(cfg).eval(), 3, 6
    if family == "olmoe":
        cfg = OlmoeConfig(
            num_experts=6, num_experts_per_tok=3, norm_topk_prob=False, **COMMON
        )
        return OlmoeForCausalLM(cfg).eval(), 3, 6
    raise ValueError(family)


FAMILIES = ["mixtral", "qwen3_moe", "qwen2_moe", "olmoe"]


@pytest.mark.parametrize("family", FAMILIES)
def test_fixed_default_k_reproduces_stock_forward(family):
    model, top_k, num_experts = _build(family)
    ids = torch.randint(0, 97, (2, 9))
    with torch.no_grad():
        ref = model(ids).logits
    controller = AdaKController(mode="fixed", fixed_k=top_k)
    blocks = patch_model(model, controller)
    assert sorted(blocks) == [0, 1]
    for block in blocks.values():
        assert block.allocator.weight.shape == (num_experts, 32)
    with torch.no_grad():
        out = model(ids).logits
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    # the 'topk' controller mode is the same baseline path
    controller.mode = "topk"
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_variable_k_changes_output_and_records_rollout(family):
    model, top_k, num_experts = _build(family)
    ids = torch.randint(0, 97, (2, 9))
    controller = AdaKController(mode="fixed", fixed_k=top_k)
    blocks = patch_model(model, controller)
    assert all(block.k_max == num_experts for block in blocks.values())
    with torch.no_grad():
        ref = model(ids).logits
    controller.mode = "fixed"
    controller.fixed_k = 1
    with torch.no_grad():
        top1 = model(ids).logits
    assert not torch.allclose(top1, ref)

    controller.mode = "sample"
    controller.seed = 0
    mask = torch.zeros(18, dtype=torch.bool)
    mask[:10] = True
    controller.token_mask = mask
    controller.collector = RolloutCollector(
        record_states=True,
        record_actions=True,
        top_p_grid=torch.tensor([0.3, 0.6, 0.9]),
        pseudo_label_p=0.3,
    )
    with torch.no_grad():
        model(ids)
    col = controller.collector
    assert col.layer_indices() == [0, 1]
    assert col.stacked("states").shape == (2, 10, 32)
    assert col.stacked("actions").shape == (2, 10)
    assert col.stacked("logp_old").shape == (2, 10)
    assert col.stacked("top_p_counts").shape == (2, 10, 3)
    assert col.stacked("pseudo_labels").min() >= 1
    k_star = col.stacked("k_star")
    assert torch.equal(k_star, col.stacked("actions") + 1)
    assert k_star.min() >= 1 and k_star.max() <= num_experts


def test_find_moe_blocks_reports_layer_indices_and_conventions():
    model, top_k, _ = _build("qwen2_moe")
    found = find_moe_blocks(model)
    assert [spec.layer_idx for _, _, spec in found] == [0, 1]
    spec = found[0][2]
    assert spec.top_k == top_k and spec.renormalize is False
    assert spec.shared is not None and spec.returns_router_logits


def test_loaded_weights_are_used(tmp_path):
    model, top_k, num_experts = _build("olmoe")
    weights = {0: torch.randn(num_experts, 32), 1: torch.randn(num_experts, 32)}
    blocks = patch_model(model, AdaKController(mode="argmax"), weights=weights)
    assert sorted(blocks) == [0, 1]
    torch.testing.assert_close(blocks[1].allocator.weight.detach(), weights[1])
