# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

UTILS_DIR = Path(__file__).parents[1] / "experiments" / "utils"
sys.path.insert(0, str(UTILS_DIR))

from benchmark_dataset import ImbalancedRandomDataset  # noqa: E402


class _Tokenizer:
    vocab_size = 20000
    all_special_ids = [0, 1]

    @staticmethod
    def num_special_tokens_to_add() -> int:
        return 1

    @staticmethod
    def decode(token_ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    @staticmethod
    def encode(prompt: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [int(value) for value in prompt.split()]


def test_exact_hot_token_prompts_preserve_requested_length():
    dataset = ImbalancedRandomDataset(random_seed=0)
    requests = dataset.sample(
        tokenizer=_Tokenizer(),
        num_requests=2,
        input_len=8,
        output_len=4,
        imbalance=1.0,
        hot_token_ids=[7],
        direct_token_ids=True,
    )

    assert dataset.selected_hot_token_ids == [7]
    assert [request.prompt_len for request in requests] == [8, 8]
    assert all(request.prompt == [7] * 8 for request in requests)


def test_default_workload_uses_calibrated_mixtral_token():
    dataset = ImbalancedRandomDataset(random_seed=0)
    requests = dataset.sample(
        tokenizer=_Tokenizer(),
        num_requests=1,
        input_len=8,
        output_len=4,
    )

    assert dataset.selected_hot_token_ids == [16756]
    assert requests[0].prompt == [16756] * 8


def test_decode_only_workload_does_not_skew_prompt():
    dataset = ImbalancedRandomDataset(random_seed=0)
    requests = dataset.sample(
        tokenizer=_Tokenizer(),
        num_requests=1,
        input_len=32,
        output_len=4,
        imbalance=1.0,
        hot_token_ids=[7],
        direct_token_ids=True,
        skew_prompt=False,
    )

    assert requests[0].prompt != [7] * 32


def test_forced_hot_token_must_not_be_special():
    dataset = ImbalancedRandomDataset(random_seed=0)
    with pytest.raises(ValueError, match="special tokens"):
        dataset.sample(
            tokenizer=_Tokenizer(),
            num_requests=1,
            input_len=8,
            output_len=4,
            hot_token_ids=[1],
        )
