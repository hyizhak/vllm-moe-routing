"""Offline vLLM probe for the Ada-K baseline.

Loads a model with an optional ``additional_config`` and records greedy
completions plus prompt log-probs for a few prompts so arms can be compared
across processes (vanilla vs Ada-K fixed-k parity vs Ada-K argmax).

    python -m baselines.ada_k.vllm_probe --model allenai/OLMoE-1B-7B-0924-Instruct \\
        --out probe_vanilla.json
    python -m baselines.ada_k.vllm_probe --model ... --out probe_fixed.json \\
        --ada-k '{"allocator_path": "...", "decision": "fixed", "fixed_k": 8}'
"""

from __future__ import annotations

import argparse
import json

PROMPTS = [
    "The capital of France is",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences why the sky is blue.",
    "Question: What is 17 * 23? Answer:",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--ada-k", default=None, help="JSON for additional_config.ada_k"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--additional-config", default=None, help="full JSON")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--prompts-from-config",
        default=None,
        help="model YAML: replace the built-in prompts with the first 64 tokens of "
        "held-out SFT texts (same draw as evaluate.py)",
    )
    parser.add_argument("--num-prompts", type=int, default=128)
    parser.add_argument(
        "--max-num-seqs", type=int, default=None, help="decode batch cap"
    )
    parser.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="use CUDA graphs (default enforce_eager; decision=sample needs eager)",
    )
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    additional_config = (
        json.loads(args.additional_config) if args.additional_config else {}
    )
    if args.ada_k:
        additional_config["ada_k"] = json.loads(args.ada_k)
    prompts = list(PROMPTS)
    prompt_inputs = prompts
    if args.prompts_from_config:
        from transformers import AutoTokenizer

        from baselines.ada_k.data import build_examples
        from baselines.ada_k.train import load_config

        cfg = load_config(args.prompts_from_config, [])
        tok = AutoTokenizer.from_pretrained(cfg.model.name_or_path)
        examples = build_examples(
            cfg.data.sources,
            args.num_prompts,
            cfg.data.seed + 12345,
            cfg.data.cache_dir,
            cfg.data.strict_sources,
        )
        prompt_inputs, prompts = [], []
        for ex in examples[: args.num_prompts]:
            text = ex["messages"][0]["content"] if "messages" in ex else ex["text"]
            ids = tok(text)["input_ids"][:64]
            prompt_inputs.append({"prompt_token_ids": ids})
            prompts.append(tok.decode(ids))
    llm_kwargs = {}
    if args.max_num_seqs:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
    llm = LLM(
        model=args.model,
        additional_config=additional_config,
        enforce_eager=not args.cuda_graphs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=1024,
        seed=0,
        **llm_kwargs,
    )
    params = SamplingParams(
        temperature=0.0, max_tokens=args.max_tokens, prompt_logprobs=0, logprobs=1
    )
    outs = llm.generate(prompt_inputs, params)
    records = []
    for prompt, out in zip(prompts, outs):
        comp = out.outputs[0]
        prompt_lp = [
            (next(iter(lp.values())).logprob if lp else None)
            for lp in (out.prompt_logprobs or [])
        ]
        records.append(
            {
                "prompt": prompt,
                "text": comp.text,
                "token_ids": list(comp.token_ids),
                "cumulative_logprob": comp.cumulative_logprob,
                "prompt_logprobs": prompt_lp,
            }
        )
    stats = None
    try:
        from vllm.model_executor.layers.fused_moe.ada_k import get_ada_k_stats

        stats = get_ada_k_stats().snapshot() or None
    except Exception:  # pragma: no cover
        stats = None
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {"ada_k": additional_config, "records": records, "driver_stats": stats},
            f,
            indent=1,
        )
    print(json.dumps({"out": args.out, "driver_stats": stats}, indent=1))


if __name__ == "__main__":
    main()
