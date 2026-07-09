# SPDX-License-Identifier: Apache-2.0
"""
Generate an *artificial, load-imbalanced* prompt dataset for MoE serving
benchmarks (vLLM).

Motivation
----------
LLEP / laser experiments need inputs that make a pretrained MoE model route
tokens *unevenly* across experts (hot experts -> GPU load imbalance). At the
serving API you cannot set expert assignment directly -- the router decides it
from token content. The lever you have is the **token ids** of the prompt.

Imbalance model (token-level)
-----------------------------
`--imbalance x` means: exactly x% of the token positions are a fixed "hot"
token, and the remaining (1 - x)% are drawn uniformly at random from the vocab.

  * The hot token is identical everywhere, so every hot position routes to the
    *same* top-k experts -> those experts get x% of all tokens -> hot experts.
  * The random tokens spread over the vocab -> their routing stays balanced.

So x directly controls the fraction of load piled onto one expert group. This
is the input-side analogue of LLEP's `create_imbalanced_routing`, where a
`hot_expert_ratio` fraction of tokens is sent to a small hot expert set.

`--num-hot-tokens > 1` spreads the hot mass over a few shared tokens instead of
one (i.e. a few hot expert groups); the default of 1 makes all hot tokens route
to a single shared top-k.

Two independent knobs
---------------------
  --input-len   : prompt length in tokens (with optional --range-ratio jitter).
  --imbalance   : 0.0 -> fully random (balanced) ... 1.0 -> every token is hot
                  (all load on one expert group).

Outputs (both written next to --out):
  <out>.jsonl        : one record per request {prompt, prompt_len, output_len}.
  <out>.sharegpt.json: ShareGPT-format file loadable by benchmark_serving.py
                       via `--dataset-name sharegpt --dataset-path <file>`.

Example
-------
  python gen_imbalanced_dataset.py \
      --model openai/gpt-oss-20b \
      --num-prompts 512 --input-len 1024 --output-len 128 \
      --imbalance 0.9 --num-hot-tokens 1 --range-ratio 0.1 \
      --out ./data/imbal_i1024_b90
"""

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class ImbalanceConfig:
    """Controls the token-level routing imbalance.

    imbalance      : fraction x in [0, 1] of token positions set to a hot token.
                     0 = all random (balanced), 1 = all hot (max imbalance).
    num_hot_tokens : size of the shared hot-token set. 1 (default) => every hot
                     position uses the same token id, so they all route to a
                     single top-k. >1 spreads the hot mass over a few groups.
    """

    imbalance: float = 0.9
    num_hot_tokens: int = 1


def choose_hot_tokens(
    vocab_size: int,
    num_hot_tokens: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick the fixed hot-token id(s), shared across the whole dataset."""
    n = max(1, int(num_hot_tokens))
    return rng.choice(vocab_size, size=n, replace=False)


def sample_prompt_token_ids(
    num_tokens: int,
    vocab_size: int,
    hot_token_ids: np.ndarray,
    imbalance: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build one prompt's token ids.

    Exactly round(imbalance * num_tokens) positions (chosen at random) are set
    to a hot token; the rest are uniform-random over the vocab.
    """
    b = float(np.clip(imbalance, 0.0, 1.0))
    tokens = rng.integers(0, vocab_size, size=num_tokens)  # random baseline
    n_hot = int(round(b * num_tokens))
    if n_hot > 0:
        hot_positions = rng.choice(num_tokens, size=n_hot, replace=False)
        if len(hot_token_ids) == 1:
            tokens[hot_positions] = hot_token_ids[0]
        else:
            tokens[hot_positions] = rng.choice(
                hot_token_ids, size=n_hot, replace=True
            )
    return tokens


def sample_lengths(
    base_len: int,
    num_requests: int,
    range_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Per-request lengths in [base*(1-r), base*(1+r)] (inclusive)."""
    if range_ratio <= 0.0:
        return np.full(num_requests, base_len, dtype=np.int64)
    low = max(1, int(base_len * (1 - range_ratio)))
    high = int(base_len * (1 + range_ratio))
    return rng.integers(low, high + 1, size=num_requests, dtype=np.int64)


def gen_requests(
    tokenizer,
    num_requests: int,
    input_len: int,
    output_len: int,
    cfg: ImbalanceConfig,
    range_ratio: float = 0.0,
    seed: int = 0,
) -> list[dict]:
    """Generate synthetic requests with token-level routing imbalance.

    Returns a list of {prompt, prompt_len, expected_output_len} dicts.
    """
    rng = np.random.default_rng(seed)
    vocab_size = tokenizer.vocab_size
    num_special = tokenizer.num_special_tokens_to_add()

    hot_token_ids = choose_hot_tokens(vocab_size, cfg.num_hot_tokens, rng)
    input_lens = sample_lengths(input_len, num_requests, range_ratio, rng)

    requests: list[dict] = []
    for i in range(num_requests):
        target_len = int(input_lens[i])
        real_len = max(1, target_len - num_special)
        token_ids = sample_prompt_token_ids(
            real_len, vocab_size, hot_token_ids, cfg.imbalance, rng
        ).tolist()

        prompt = tokenizer.decode(token_ids)
        # Re-encode/truncate so the *actual* token count matches target, since
        # decode->encode is not always length-preserving (same trick as the
        # stock RandomDataset).
        re_encoded = tokenizer.encode(prompt, add_special_tokens=False)[:real_len]
        prompt = tokenizer.decode(re_encoded)

        requests.append(
            {
                "prompt": prompt,
                "prompt_len": len(re_encoded),
                "expected_output_len": int(output_len),
            }
        )
    return requests


def token_skew_stats(
    requests: list[dict],
    tokenizer,
    top_k: int = 10,
) -> dict:
    """Diagnostics: how concentrated is the realized token distribution?"""
    counts: dict[int, int] = {}
    total = 0
    for r in requests:
        for t in tokenizer.encode(r["prompt"], add_special_tokens=False):
            counts[t] = counts.get(t, 0) + 1
            total += 1
    if total == 0:
        return {"total_tokens": 0}

    freqs = np.array(sorted(counts.values(), reverse=True), dtype=np.float64)
    p = freqs / freqs.sum()
    # Normalized Shannon entropy: 1.0 = perfectly uniform, ~0 = one token.
    entropy = float(-(p * np.log(p)).sum())
    max_entropy = float(np.log(len(p))) if len(p) > 1 else 1.0
    top_share = float(freqs[:top_k].sum() / freqs.sum())
    return {
        "total_tokens": total,
        "distinct_tokens": len(counts),
        "normalized_entropy": entropy / max_entropy if max_entropy > 0 else 0.0,
        f"top{top_k}_token_share": top_share,
    }


def to_sharegpt(requests: list[dict]) -> list[dict]:
    """Wrap prompts in the minimal ShareGPT schema the loader expects
    (>= 2 conversation turns: human prompt + placeholder gpt turn)."""
    out = []
    for i, r in enumerate(requests):
        out.append(
            {
                "id": f"imbal-{i}",
                "conversations": [
                    {"from": "human", "value": r["prompt"]},
                    {"from": "gpt", "value": ""},
                ],
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="HF model id / path for the tokenizer (use the model "
                         "you will actually serve so token ids map to its vocab).")
    ap.add_argument("--num-prompts", type=int, default=256)
    ap.add_argument("--input-len", type=int, default=1024,
                    help="Target prompt length in tokens.")
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--range-ratio", type=float, default=0.0,
                    help="Per-request length jitter: lengths drawn from "
                         "[input_len*(1-r), input_len*(1+r)]. 0 = fixed length.")
    ap.add_argument("--imbalance", type=float, default=0.9,
                    help="Fraction x in [0,1] of token positions set to a hot "
                         "token. 0=balanced (all random), 1=all hot.")
    ap.add_argument("--num-hot-tokens", type=int, default=1,
                    help="Size of the shared hot-token set. 1 => all hot tokens "
                         "route to a single top-k; >1 spreads over a few groups.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True,
                    help="Output path prefix (writes <out>.jsonl and "
                         "<out>.sharegpt.json).")
    ap.add_argument("--no-stats", action="store_true",
                    help="Skip the (somewhat slow) token-skew diagnostics.")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    cfg = ImbalanceConfig(
        imbalance=args.imbalance,
        num_hot_tokens=args.num_hot_tokens,
    )
    requests = gen_requests(
        tokenizer=tokenizer,
        num_requests=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        cfg=cfg,
        range_ratio=args.range_ratio,
        seed=args.seed,
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    jsonl_path = f"{args.out}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sharegpt_path = f"{args.out}.sharegpt.json"
    with open(sharegpt_path, "w", encoding="utf-8") as f:
        json.dump(to_sharegpt(requests), f, ensure_ascii=False)

    lens = [r["prompt_len"] for r in requests]
    print(f"Wrote {len(requests)} requests")
    print(f"  raw     : {jsonl_path}")
    print(f"  sharegpt: {sharegpt_path}")
    print(f"  prompt_len: min={min(lens)} max={max(lens)} "
          f"mean={sum(lens)/len(lens):.1f}")
    print(f"  imbalance={args.imbalance} num_hot_tokens={args.num_hot_tokens}")
    if not args.no_stats:
        stats = token_skew_stats(requests, tokenizer)
        print(f"  token skew: {json.dumps(stats)}")
        print("  (normalized_entropy -> 1.0 balanced, -> 0.0 concentrated)")


if __name__ == "__main__":
    main()
