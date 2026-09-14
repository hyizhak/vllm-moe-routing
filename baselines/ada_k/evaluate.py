"""Measure Ada-K's activation statistics and likelihood on a HuggingFace model.

Reports the paper's computation metrics -- ``Act`` (mean activated experts
per token, overall and per layer) and ``Rate = 1 - Act / k`` -- the full
``k*`` histogram, the share of tokens above candidate ``max_k`` caps (to pick
the vLLM slot budget), and the per-token NLL of Ada-K versus default Top-K.
Accuracy on benchmarks is left to lm-eval through vLLM.

Usage::

    python -m baselines.ada_k.evaluate --config baselines/ada_k/configs/olmoe.yaml \
        --allocators baselines/ada_k/runs/olmoe/ppo --num-samples 128
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from typing import Any

import torch

from baselines.ada_k.checkpoint import load_allocators
from baselines.ada_k.data import (
    build_examples,
    collate_batch,
    load_jsonl_examples,
    micro_batches,
    reward_token_mask,
    tokenize_examples,
)
from baselines.ada_k.hf.patch import AdaKController, RolloutCollector, patch_model
from baselines.ada_k.train import AdaKTrainer, load_config

logger = logging.getLogger("ada_k.evaluate")


def evaluate(
    cfg,
    allocators: str,
    mode: str,
    num_samples: int,
    eval_jsonl: str | None,
    micro_batch_size: int,
    seed_offset: int = 12345,
) -> dict[str, Any]:
    trainer = AdaKTrainer(cfg)
    trainer.cfg.init_allocators = None
    # Reuse the trainer's loading path but install the trained weights.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mc = cfg.model
    kwargs: dict[str, Any] = dict(
        torch_dtype=getattr(torch, mc.dtype),
        device_map=mc.device_map,
        trust_remote_code=mc.trust_remote_code,
    )
    if mc.attn_implementation:
        kwargs["attn_implementation"] = mc.attn_implementation
    if mc.decompress_quantized:
        from transformers import CompressedTensorsConfig

        kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
    model = (
        AutoModelForCausalLM.from_pretrained(mc.name_or_path, **kwargs)
        .eval()
        .requires_grad_(False)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        mc.name_or_path, trust_remote_code=mc.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    weights, ckpt_cfg = load_allocators(allocators)
    controller = AdaKController(mode="topk")
    blocks = patch_model(model, controller, weights=weights)
    trainer.model, trainer.tokenizer, trainer.blocks, trainer.controller = (
        model,
        tokenizer,
        blocks,
        controller,
    )
    spec = next(iter(blocks.values())).spec
    k, num_experts, num_layers = spec.top_k, spec.num_experts, len(blocks)

    if eval_jsonl:
        examples = load_jsonl_examples(eval_jsonl)[:num_samples]
    else:
        examples = build_examples(
            cfg.data.sources,
            num_samples,
            cfg.data.seed + seed_offset,
            cfg.data.cache_dir,
            cfg.data.strict_sources,
        )
    items = tokenize_examples(
        examples,
        tokenizer,
        cfg.data.max_length,
        cfg.data.loss_on,
        cfg.data.use_chat_template,
    )

    hist: Counter[int] = Counter()
    per_layer_sum = torch.zeros(num_layers, dtype=torch.float64)
    nll = {"topk": 0.0, mode: 0.0}
    tokens = 0
    for micro in micro_batches(items, micro_batch_size):
        batch = collate_batch(micro, tokenizer.pad_token_id)
        mask = reward_token_mask(batch)
        controller.mode, controller.collector, controller.token_mask = (
            "topk",
            None,
            None,
        )
        logits = trainer._forward(batch)
        nll["topk"] -= (
            trainer._token_logprobs(logits, batch["input_ids"])
            .reshape(-1)[mask.to(logits.device)]
            .sum()
            .item()
        )
        controller.mode = mode
        controller.token_mask = mask
        controller.collector = RolloutCollector()
        logits = trainer._forward(batch)
        nll[mode] -= (
            trainer._token_logprobs(logits, batch["input_ids"])
            .reshape(-1)[mask.to(logits.device)]
            .sum()
            .item()
        )
        k_star = controller.collector.stacked("k_star")  # [L, T]
        per_layer_sum += k_star.double().sum(dim=1)
        hist.update(k_star.reshape(-1).tolist())
        tokens += int(mask.sum())
    controller.collector = None

    act_per_layer = (per_layer_sum / tokens).tolist()
    act = sum(act_per_layer) / num_layers
    total = sum(hist.values())
    above = {
        f"k*>{c}": sum(v for kk, v in hist.items() if kk > c) / total
        for c in sorted({k, 2 * k, 4 * k, 8 * k, 16 * k})
        if c < num_experts
    }
    result = {
        "allocators": os.path.abspath(allocators),
        "checkpoint_stage": ckpt_cfg.get("stage"),
        "mode": mode,
        "num_examples": len(items),
        "num_reward_tokens": tokens,
        "default_top_k": k,
        "num_experts": num_experts,
        "act": act,
        "rate": 1.0 - act / k,
        "act_per_layer": act_per_layer,
        "k_star_histogram": {str(kk): v / total for kk, v in sorted(hist.items())},
        "fraction_above_cap": above,
        "nll_per_token": {name: v / tokens for name, v in nll.items()},
    }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--allocators", required=True, help="checkpoint directory")
    parser.add_argument("--mode", default="argmax", choices=["argmax", "sample"])
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--eval-jsonl", default=None)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--output", default=None, help="write the JSON report here")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    cfg = load_config(args.config, args.override)
    result = evaluate(
        cfg,
        args.allocators,
        args.mode,
        args.num_samples,
        args.eval_jsonl,
        args.micro_batch_size,
    )
    text = json.dumps(result, indent=2)
    print(text)
    out = args.output or os.path.join(args.allocators, f"eval_{args.mode}.json")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
