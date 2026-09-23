"""Teacher-forced NLL of held-out texts through vLLM, for cross-checking the
serving path against ``evaluate.py`` (which runs the same routing in HF).

    python -m baselines.ada_k.vllm_nll_check \
        --config baselines/ada_k/configs/mixtral_8x7b.yaml \
        --num-samples 128 --out nll_vanilla.json
    python -m baselines.ada_k.vllm_nll_check --config ... --out nll_argmax.json \
        --ada-k '{"allocator_path": ".../ppo", "decision": "argmax", "max_k": 8}'

Uses the same held-out draw as evaluate.py (data seed + 12345) and the same
reward positions (every token after the first), so the mean NLL per token is
directly comparable.
"""

from __future__ import annotations

import argparse
import json

from baselines.ada_k.data import build_examples
from baselines.ada_k.train import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ada-k", default=None)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--seed-offset", type=int, default=12345)
    parser.add_argument("--out", required=True)
    parser.add_argument("--additional-config", default=None, help="full JSON")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    args = parser.parse_args()
    cfg = load_config(args.config, [])

    from transformers import AutoTokenizer

    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name_or_path)
    examples = build_examples(
        cfg.data.sources,
        args.num_samples,
        cfg.data.seed + args.seed_offset,
        cfg.data.cache_dir,
        cfg.data.strict_sources,
    )
    prompts = []
    for ex in examples:
        if "messages" in ex:
            ids = tokenizer.apply_chat_template(ex["messages"], tokenize=True)
            if isinstance(ids, dict):
                ids = ids["input_ids"]
        else:
            ids = tokenizer(ex["text"])["input_ids"]
        ids = list(ids)[: args.max_model_len - 1]
        if len(ids) >= 2:
            prompts.append({"prompt_token_ids": ids})

    additional_config = (
        json.loads(args.additional_config) if args.additional_config else {}
    )
    if args.ada_k:
        additional_config["ada_k"] = json.loads(args.ada_k)
    llm = LLM(
        model=cfg.model.name_or_path,
        additional_config=additional_config,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=0,
    )
    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    outs = llm.generate(prompts, params)
    total_lp, total_tok = 0.0, 0
    for out in outs:
        for lp in (out.prompt_logprobs or [])[1:]:
            if lp:
                total_lp += next(iter(lp.values())).logprob
                total_tok += 1
    result = {
        "ada_k": additional_config,
        "num_examples": len(prompts),
        "num_tokens": total_tok,
        "nll_per_token": -total_lp / max(total_tok, 1),
    }
    try:
        from vllm.model_executor.layers.fused_moe.ada_k import get_ada_k_stats

        result["driver_stats"] = get_ada_k_stats().snapshot() or None
    except Exception:  # pragma: no cover
        pass
    print(json.dumps(result, indent=1))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
