"""CPU unit tests for the Ada-K math core (routing, losses, checkpoint)."""

import math

import pytest
import torch

from baselines.ada_k import (
    AdaKAllocator,
    activation_regularization,
    expected_expert_count,
    layer_advantages,
    load_allocators,
    mean_expert_count_for_thresholds,
    ppo_clipped_loss,
    save_allocators,
    select_top_p_threshold,
    top_p_expert_count,
    variable_topk,
    warm_start_loss,
)


def _probs(num_tokens=7, num_experts=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(num_tokens, num_experts, generator=g) * 2, -1)


@pytest.mark.parametrize("renormalize", [True, False])
def test_variable_topk_equals_fixed_topk_when_k_star_is_k(renormalize):
    probs = _probs()
    k = 3
    k_star = torch.full((probs.shape[0],), k)
    weights, ids = variable_topk(probs, k_star, k_max=8, renormalize=renormalize)
    ref_w, ref_i = torch.topk(probs, k, dim=-1)
    if renormalize:
        ref_w = ref_w / ref_w.sum(-1, keepdim=True)
    assert torch.equal(ids[:, :k].long(), ref_i)
    torch.testing.assert_close(weights[:, :k], ref_w)
    assert torch.all(ids[:, k:] == -1)
    assert torch.all(weights[:, k:] == 0)


def test_variable_topk_masks_per_token_and_renormalizes_prefix():
    probs = _probs()
    k_star = torch.tensor([1, 2, 3, 4, 8, 5, 1])
    weights, ids = variable_topk(probs, k_star, k_max=8, renormalize=True)
    assert torch.equal((ids >= 0).sum(-1), k_star)
    torch.testing.assert_close(weights.sum(-1), torch.ones(7))
    # kept slots are in descending probability order
    kept = weights[4]
    assert torch.all(kept[:-1] >= kept[1:])


def test_variable_topk_k_max_caps_slots():
    probs = _probs()
    weights, ids = variable_topk(probs, torch.full((7,), 8), k_max=4, renormalize=False)
    assert ids.shape == (7, 4)
    torch.testing.assert_close(weights, torch.topk(probs, 4, -1).values)


def test_variable_topk_scaling_factor_only_without_renormalize():
    probs = _probs()
    k_star = torch.full((7,), 2)
    w_scaled, _ = variable_topk(
        probs, k_star, 8, renormalize=False, routed_scaling_factor=2.5
    )
    w_plain, _ = variable_topk(probs, k_star, 8, renormalize=False)
    torch.testing.assert_close(w_scaled, w_plain * 2.5)
    w_norm, _ = variable_topk(
        probs, k_star, 8, renormalize=True, routed_scaling_factor=2.5
    )
    torch.testing.assert_close(w_norm.sum(-1), torch.ones(7))


def test_top_p_expert_count_matches_hand_computation():
    probs = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
    # sorted desc: [0.5, 0.3, 0.2] -> cum [0.5, 0.8, 1.0]
    #              [0.6, 0.3, 0.1] -> cum [0.6, 0.9, 1.0]
    assert top_p_expert_count(probs, 0.3).tolist() == [1, 1]
    assert top_p_expert_count(probs, 0.5).tolist() == [1, 1]
    assert top_p_expert_count(probs, 0.6).tolist() == [2, 1]
    assert top_p_expert_count(probs, 0.8).tolist() == [2, 2]
    assert top_p_expert_count(probs, 0.95).tolist() == [3, 3]
    assert top_p_expert_count(probs, 1.0).tolist() == [3, 3]
    grid = torch.tensor([0.3, 0.6, 0.95])
    assert top_p_expert_count(probs, grid).tolist() == [[1, 2, 3], [1, 1, 3]]


def test_select_top_p_threshold_picks_closest_mean():
    probs = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
    grid = torch.tensor([0.3, 0.6, 0.8, 0.95])
    means = mean_expert_count_for_thresholds(probs, grid)
    torch.testing.assert_close(
        means, torch.tensor([1.0, 1.5, 2.0, 3.0], dtype=torch.float64)
    )
    p_star, idx = select_top_p_threshold(means, grid, default_top_k=2)
    assert (p_star, idx) == (pytest.approx(0.8), 2)
    # ties resolve to the smaller threshold
    p_star, idx = select_top_p_threshold(
        torch.tensor([1.0, 3.0]), torch.tensor([0.1, 0.9]), 2
    )
    assert idx == 0


def test_expected_expert_count_uniform_and_peaked():
    torch.testing.assert_close(
        expected_expert_count(torch.zeros(3, 4)), torch.full((3,), 2.5)
    )
    peaked = torch.full((1, 6), -1e9)
    peaked[0, 3] = 0.0
    torch.testing.assert_close(expected_expert_count(peaked), torch.tensor([4.0]))
    assert activation_regularization(torch.zeros(2, 5, 4)).item() == pytest.approx(2.5)


def test_layer_advantages_discount_and_sign():
    reward = torch.tensor([-1.0, -2.0])
    baseline = torch.tensor([-1.5, -1.5])
    adv = layer_advantages(reward, baseline, num_moe_layers=3, gamma=0.5)
    # layer 3 (last) undiscounted, layer 1 discounted by gamma^2
    torch.testing.assert_close(adv[2], torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(adv[0], torch.tensor([0.125, -0.125]))
    assert torch.equal(layer_advantages(reward, baseline, 4, 1.0)[0], adv[2])
    with pytest.raises(ValueError):
        layer_advantages(reward, baseline, 2, gamma=0.0)


def test_ppo_clipped_loss_hand_values():
    logp_old = torch.zeros(3)
    # ratios 2.0, 0.5, 1.0
    logp_new = torch.tensor([math.log(2.0), math.log(0.5), 0.0])
    adv = torch.tensor([1.0, 1.0, -1.0])
    # r=2, A>0: min(2, 1.2) = 1.2 ; r=0.5, A>0: min(0.5, 0.8) = 0.5 ; r=1, A<0: -1
    expected = -(1.2 + 0.5 - 1.0) / 3
    assert ppo_clipped_loss(logp_new, logp_old, adv, 0.2).item() == pytest.approx(
        expected
    )


def test_ppo_loss_gradient_only_through_new_logp():
    logits = torch.zeros(4, 3, requires_grad=True)
    allocator = AdaKAllocator(2, 3)
    action = torch.tensor([0, 1, 2, 1])
    logp = allocator.log_prob(logits, action)
    loss = ppo_clipped_loss(logp, logp.detach() - 0.1, torch.ones(4))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_warm_start_loss_targets_count_minus_one():
    logits = torch.full((2, 4), -1e9)
    logits[0, 2] = 0.0  # predicts count 3
    logits[1, 0] = 0.0  # predicts count 1
    assert warm_start_loss(logits, torch.tensor([3, 1])).item() == pytest.approx(
        0.0, abs=1e-6
    )


def test_allocator_decisions_and_param_count():
    torch.manual_seed(0)
    alloc = AdaKAllocator(hidden_size=16, num_experts=8)
    assert sum(p.numel() for p in alloc.parameters()) == 16 * 8
    x = torch.randn(5, 16)
    logits = alloc(x)
    assert logits.dtype == torch.float32 and logits.shape == (5, 8)
    assert torch.equal(alloc.decide(logits, "argmax"), logits.argmax(-1))
    fixed = alloc.decide(logits, "fixed", fixed_k=3)
    assert torch.equal(alloc.expert_counts(fixed), torch.full((5,), 3))
    sampled = alloc.decide(logits, "sample", generator=torch.Generator().manual_seed(1))
    assert sampled.shape == (5,) and sampled.min() >= 0 and sampled.max() < 8
    assert torch.equal(
        alloc.expert_counts(torch.tensor([0, 7]), min_k=2, max_k=6),
        torch.tensor([2, 6]),
    )
    with pytest.raises(ValueError):
        alloc.decide(logits, "nope")


def test_checkpoint_roundtrip(tmp_path):
    weights = {1: torch.randn(8, 16), 3: torch.randn(8, 16)}
    save_allocators(tmp_path, weights, {"model": "tiny", "hidden_size": 16})
    loaded, cfg = load_allocators(tmp_path)
    assert cfg["moe_layer_indices"] == [1, 3] and cfg["model"] == "tiny"
    for idx, w in weights.items():
        torch.testing.assert_close(loaded[idx], w)
