"""CPU tests for SERE re-routing (Algorithm 2) and similarity estimation."""

import pytest
import torch

from baselines.sere import (
    SimilarityAccumulator,
    active_expert_mask,
    cka_linear_similarity,
    count_active_experts,
    load_similarity,
    merge_duplicate_slots,
    reroute_experts,
    save_similarity,
)


def _figure3_case():
    # 4 tokens, 4 experts, top-2. Primary (top-1) experts: 1 and 4 -> ids 0, 3.
    # Secondary experts 2 (id 1) and 3 (id 2). Expert 2 is similar to expert 1;
    # expert 3 is dissimilar to everything (critical).
    ids = torch.tensor([[0, 1], [3, 1], [0, 2], [3, 2]])
    sim = torch.eye(4)
    sim[0, 1] = sim[1, 0] = 0.9
    sim[3, 1] = sim[1, 3] = 0.4
    sim[2, 0] = sim[0, 2] = 0.1
    sim[2, 3] = sim[3, 2] = 0.2
    return ids, sim


def test_reroute_matches_figure_3_example():
    ids, sim = _figure3_case()
    out = reroute_experts(ids, sim, select_top_k=1, threshold=0.3)
    # expert 2 -> expert 1 (its most similar primary); expert 3 kept (0.2 < 0.3)
    assert out.tolist() == [[0, 0], [3, 0], [0, 2], [3, 2]]
    assert active_expert_mask(out, 4).tolist() == [True, False, True, True]
    assert count_active_experts(out, 4).item() == 3
    assert count_active_experts(ids, 4).item() == 4


def test_threshold_zero_always_reroutes_and_primary_untouched():
    ids, sim = _figure3_case()
    out = reroute_experts(ids, sim, select_top_k=1, threshold=0.0)
    # expert 3's best primary is expert 4 (0.2) -> re-routed despite low similarity
    assert out.tolist() == [[0, 0], [3, 0], [0, 3], [3, 3]]
    # primary slots never change
    assert torch.equal(out[:, 0], ids[:, 0])


def test_threshold_one_disables_rerouting_and_select_all_is_identity():
    ids, sim = _figure3_case()
    assert torch.equal(reroute_experts(ids, sim, 1, 1.0), ids)
    assert torch.equal(reroute_experts(ids, sim, 2, 0.0), ids)


def test_ties_resolve_to_lowest_primary_index_and_dtype_preserved():
    ids = torch.tensor([[2, 1], [3, 1]], dtype=torch.int32)
    sim = torch.eye(4)
    sim[1, 2] = sim[2, 1] = 0.7
    sim[1, 3] = sim[3, 1] = 0.7
    out = reroute_experts(ids, sim, 1, 0.5)
    assert out.dtype == torch.int32
    assert out.tolist() == [[2, 2], [3, 2]]


def test_masked_slots_pass_through():
    ids = torch.tensor([[0, 1, -1], [2, -1, -1]])
    sim = torch.ones(3, 3)
    out = reroute_experts(ids, sim, 1, 0.0)
    assert out.tolist() == [[0, 0, -1], [2, -1, -1]]


def test_merge_duplicates_preserves_weighted_sum():
    ids = torch.tensor([[0, 0, 2], [1, 3, 1], [4, -1, 4]])
    w = torch.tensor([[0.5, 0.3, 0.2], [0.6, 0.3, 0.1], [0.7, 0.0, 0.3]])
    new_ids, new_w = merge_duplicate_slots(ids, w)
    assert new_ids.tolist() == [[0, -1, 2], [1, 3, -1], [4, -1, -1]]
    torch.testing.assert_close(
        new_w, torch.tensor([[0.8, 0.0, 0.2], [0.7, 0.3, 0.0], [1.0, 0.0, 0.0]])
    )
    # per-expert total weight per token is unchanged
    for t in range(3):
        for e in range(5):
            before = w[t][ids[t] == e].sum()
            after = new_w[t][new_ids[t] == e].sum()
            torch.testing.assert_close(before, after)


def test_frobenius_accumulator_streams_exactly_and_normalises():
    torch.manual_seed(0)
    outputs = torch.randn(5, 64, 16)
    outputs[1] = outputs[0] + 0.01 * torch.randn(64, 16)  # near-duplicate experts
    one_shot = SimilarityAccumulator(5, "frobenius")
    one_shot.update(outputs)
    streamed = SimilarityAccumulator(5, "frobenius")
    for chunk in outputs.split(16, dim=1):
        streamed.update(chunk)
    a, b = one_shot.finalize(), streamed.finalize()
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    assert torch.equal(a, a.T) and torch.all(a.diagonal() == 1)
    assert a.min() == 0.0  # the farthest pair scores exactly 0 (Eq. 11)
    assert a[0, 1] > 0.95  # near-duplicates score close to 1
    # Eq. 10-11 by hand
    dist = torch.cdist(
        outputs.transpose(0, 1).reshape(64, 5, 16).permute(1, 0, 2).reshape(5, -1),
        outputs.reshape(5, -1),
    )
    expected = 1 - dist / dist.max()
    expected.fill_diagonal_(1.0)
    torch.testing.assert_close(a, expected.float(), atol=1e-5, rtol=1e-5)


def test_cosine_and_cka_ranges():
    torch.manual_seed(0)
    outputs = torch.randn(4, 32, 8)
    outputs[2] = -outputs[0]  # anti-correlated pair
    acc = SimilarityAccumulator(4, "cosine")
    acc.update(outputs[:, :16])
    acc.update(outputs[:, 16:])
    cos = acc.finalize()
    assert cos[0, 2] == pytest.approx(0.0, abs=1e-6) and cos[0, 0] == 1.0
    cka = cka_linear_similarity(outputs)
    assert cka.shape == (4, 4) and cka.min() >= 0 and cka.max() <= 1
    assert cka[0, 2] == pytest.approx(1.0, abs=1e-5)  # CKA is sign-invariant


def test_similarity_roundtrip(tmp_path):
    mats = {0: torch.rand(4, 4), 5: torch.rand(4, 4)}
    save_similarity(tmp_path, mats, {"method": "frobenius"})
    loaded, cfg = load_similarity(tmp_path)
    assert cfg["moe_layer_indices"] == [0, 5] and cfg["method"] == "frobenius"
    torch.testing.assert_close(loaded[5], mats[5])
