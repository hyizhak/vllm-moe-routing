"""Training data for Ada-K (paper appendix E, Table 12).

The default recipe is 10k samples drawn at random from public SFT sets:
Alpaca-GPT4, UltraChat-200k, LIMA, Open-Platypus, CodeAlpaca-20k, WikiQA and
MathInstruct. The paper does not give per-source proportions, so sources are
sampled evenly and shuffled. The pretraining-style ablation mix (Wikipedia,
RedPajama-V2, StarCoder) is wired best-effort; gated or offline sources are
skipped with a warning unless ``strict`` is set.

Examples are dicts with either ``messages`` (chat turns) or ``text``. They
are rendered with the tokenizer's chat template when available so that the
frozen instruct models see their native format.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

Example = dict[str, Any]


@dataclass(frozen=True)
class SourceSpec:
    key: str
    hf_id: str
    split: str
    formatter: Callable[[dict], Example | None]
    config: str | None = None
    note: str = ""


def _msgs(user: str, assistant: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def _instruction_io(row: dict) -> Example | None:
    instruction = (row.get("instruction") or "").strip()
    extra = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if not instruction or not output:
        return None
    user = f"{instruction}\n\n{extra}" if extra else instruction
    return {"messages": _msgs(user, output)}


def _ultrachat(row: dict) -> Example | None:
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in row.get("messages", [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    if len(messages) < 2 or messages[0]["role"] != "user":
        return None
    return {"messages": messages}


def _lima(row: dict) -> Example | None:
    turns = [t for t in row.get("conversations", []) if t]
    if len(turns) < 2:
        return None
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t}
        for i, t in enumerate(turns)
    ]
    if messages[-1]["role"] != "assistant":
        messages = messages[:-1]
    return {"messages": messages} if len(messages) >= 2 else None


def _wiki_qa(row: dict) -> Example | None:
    if int(row.get("label", 0)) != 1:
        return None
    return {"messages": _msgs(row["question"].strip(), row["answer"].strip())}


def _text(field: str) -> Callable[[dict], Example | None]:
    def fmt(row: dict) -> Example | None:
        text = (row.get(field) or "").strip()
        return {"text": text} if text else None

    return fmt


SFT_SOURCES: dict[str, SourceSpec] = {
    "alpaca_gpt4": SourceSpec(
        "alpaca_gpt4", "vicgalle/alpaca-gpt4", "train", _instruction_io
    ),
    "ultrachat_200k": SourceSpec(
        "ultrachat_200k", "HuggingFaceH4/ultrachat_200k", "train_sft", _ultrachat
    ),
    "lima": SourceSpec("lima", "GAIR/lima", "train", _lima, note="gated on the Hub"),
    "open_platypus": SourceSpec(
        "open_platypus", "garage-bAInd/Open-Platypus", "train", _instruction_io
    ),
    "code_alpaca_20k": SourceSpec(
        "code_alpaca_20k", "sahil2801/CodeAlpaca-20k", "train", _instruction_io
    ),
    "wiki_qa": SourceSpec("wiki_qa", "microsoft/wiki_qa", "train", _wiki_qa),
    "math_instruct": SourceSpec(
        "math_instruct", "TIGER-Lab/MathInstruct", "train", _instruction_io
    ),
}

PRETRAIN_SOURCES: dict[str, SourceSpec] = {
    "wikipedia": SourceSpec(
        "wikipedia", "wikimedia/wikipedia", "train", _text("text"), config="20231101.en"
    ),
    "redpajama_v2": SourceSpec(
        "redpajama_v2",
        "togethercomputer/RedPajama-Data-V2",
        "train",
        _text("raw_content"),
        config="sample",
        note="large download",
    ),
    "starcoder": SourceSpec(
        "starcoder",
        "bigcode/starcoderdata",
        "train",
        _text("content"),
        config="python",
        note="gated on the Hub",
    ),
}

ALL_SOURCES = {**SFT_SOURCES, **PRETRAIN_SOURCES}
DEFAULT_SFT_SOURCES = tuple(SFT_SOURCES)


def _load_source(spec: SourceSpec, cache_dir: str | None):
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": spec.split}
    if spec.config:
        kwargs["name"] = spec.config
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    return load_dataset(spec.hf_id, **kwargs)


def build_examples(
    source_keys: Sequence[str] = DEFAULT_SFT_SOURCES,
    num_samples: int = 10_000,
    seed: int = 0,
    cache_dir: str | None = None,
    strict: bool = False,
    oversample: float = 1.5,
) -> list[Example]:
    """Draw ``num_samples`` examples spread evenly over ``source_keys``.

    Each source is shuffled with ``seed`` and the first
    ``ceil(oversample * num_samples / len(sources))`` rows are formatted;
    formatting drops malformed rows, the survivors are pooled, shuffled and
    truncated to ``num_samples``.
    """
    specs = [ALL_SOURCES[k] for k in source_keys]
    rng = random.Random(seed)
    per_source = math.ceil(oversample * num_samples / max(len(specs), 1))
    pooled: list[Example] = []
    for spec in specs:
        try:
            ds = _load_source(spec, cache_dir)
        except Exception as exc:  # gated / offline / renamed
            msg = f"skipping data source {spec.key} ({spec.hf_id}): {exc}"
            if strict:
                raise RuntimeError(msg) from exc
            logger.warning(msg)
            continue
        ds = ds.shuffle(seed=seed)
        kept = scanned = 0
        # Scan until the quota is met so low-yield sources (WikiQA keeps only
        # rows labelled as correct answers) still contribute their share.
        for row in ds:
            scanned += 1
            example = spec.formatter(row)
            if example is None:
                continue
            example["source"] = spec.key
            pooled.append(example)
            kept += 1
            if kept >= per_source:
                break
        logger.info("source %s: kept %d of %d scanned rows", spec.key, kept, scanned)
    if not pooled:
        raise RuntimeError("no training data could be loaded")
    rng.shuffle(pooled)
    # Even mix: round-robin over sources so truncation keeps the balance.
    by_source: dict[str, list[Example]] = {}
    for ex in pooled:
        by_source.setdefault(ex["source"], []).append(ex)
    ordered: list[Example] = []
    queues = list(by_source.values())
    while len(ordered) < num_samples and queues:
        for q in list(queues):
            if q:
                ordered.append(q.pop())
            else:
                queues.remove(q)
            if len(ordered) >= num_samples:
                break
    rng.shuffle(ordered)
    return ordered


def load_jsonl_examples(path: str | os.PathLike) -> list[Example]:
    examples: list[Example] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def save_jsonl_examples(path: str | os.PathLike, examples: Iterable[Example]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _render_plain(messages: list[dict[str, str]]) -> tuple[str, list[str]]:
    """Fallback rendering when a tokenizer has no chat template. Returns the
    full text and the prefix text before each assistant turn."""
    text = ""
    prefixes: list[str] = []
    for m in messages:
        if m["role"] == "assistant":
            prefixes.append(text + "### Assistant:\n")
            text += f"### Assistant:\n{m['content']}\n\n"
        else:
            text += f"### {m['role'].capitalize()}:\n{m['content']}\n\n"
    return text, prefixes


def tokenize_examples(
    examples: Sequence[Example],
    tokenizer,
    max_length: int = 2048,
    loss_on: str = "all",
    use_chat_template: bool = True,
) -> list[dict[str, Any]]:
    """Tokenise examples into ``{"input_ids", "loss_mask", "source"}``.

    ``loss_on="all"`` puts the language-modelling reward on every token (the
    paper's "caption loss" reading); ``"response"`` restricts it to assistant
    turns. Sequences are truncated to ``max_length`` from the right.
    """
    if loss_on not in ("all", "response"):
        raise ValueError("loss_on must be 'all' or 'response'")
    has_template = use_chat_template and getattr(tokenizer, "chat_template", None)
    items: list[dict[str, Any]] = []
    skipped = 0
    for ex in examples:
        try:
            item = _tokenize_one(ex, tokenizer, max_length, loss_on, has_template)
        except Exception as exc:  # e.g. chat templates that reject a role layout
            skipped += 1
            logger.debug("skipping example from %s: %s", ex.get("source"), exc)
            continue
        if item is not None:
            items.append(item)
    if skipped:
        logger.warning("skipped %d examples the chat template rejected", skipped)
    return items


def _tokenize_one(ex, tokenizer, max_length, loss_on, has_template):
    if True:
        if "text" in ex and "messages" not in ex:
            ids = tokenizer(ex["text"], add_special_tokens=True)["input_ids"]
            mask = [True] * len(ids)
        else:
            messages = ex["messages"]
            if has_template:
                ids = tokenizer.apply_chat_template(messages, tokenize=True)
                if isinstance(ids, dict):
                    ids = ids["input_ids"]
                mask = [loss_on == "all"] * len(ids)
                if loss_on == "response":
                    for j, m in enumerate(messages):
                        if m["role"] != "assistant":
                            continue
                        start = len(
                            tokenizer.apply_chat_template(
                                messages[:j], tokenize=True, add_generation_prompt=True
                            )
                        )
                        end = len(
                            tokenizer.apply_chat_template(
                                messages[: j + 1], tokenize=True
                            )
                        )
                        for t in range(min(start, len(ids)), min(end, len(ids))):
                            mask[t] = True
            else:
                text, prefixes = _render_plain(messages)
                ids = tokenizer(text, add_special_tokens=True)["input_ids"]
                if (
                    tokenizer.eos_token_id is not None
                    and ids[-1] != tokenizer.eos_token_id
                ):
                    ids = ids + [tokenizer.eos_token_id]
                mask = [loss_on == "all"] * len(ids)
                if loss_on == "response":
                    for j, prefix in enumerate(prefixes):
                        start = len(
                            tokenizer(prefix, add_special_tokens=True)["input_ids"]
                        )
                        nxt = prefixes[j + 1] if j + 1 < len(prefixes) else None
                        end = (
                            len(ids)
                            if nxt is None
                            else len(
                                tokenizer(nxt, add_special_tokens=True)["input_ids"]
                            )
                        )
                        for t in range(min(start, len(ids)), min(end, len(ids))):
                            mask[t] = True
        ids = list(ids)[:max_length]
        mask = list(mask)[:max_length]
        if len(ids) < 2 or not any(mask[1:]):
            return None
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "loss_mask": torch.tensor(mask, dtype=torch.bool),
            "source": ex.get("source", "jsonl"),
        }


def collate_batch(
    items: Sequence[dict[str, Any]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Right-pad a micro-batch. ``loss_mask`` marks label positions."""
    max_len = max(len(it["input_ids"]) for it in items)
    batch = len(items)
    input_ids = torch.full((batch, max_len), pad_token_id, dtype=torch.long)
    attention = torch.zeros((batch, max_len), dtype=torch.long)
    loss_mask = torch.zeros((batch, max_len), dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(it["input_ids"])
        input_ids[i, :n] = it["input_ids"]
        attention[i, :n] = 1
        loss_mask[i, :n] = it["loss_mask"]
    return {"input_ids": input_ids, "attention_mask": attention, "loss_mask": loss_mask}


def reward_token_mask(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Flat ``[batch * seq]`` mask of positions whose *next* token is a label.

    Position ``t`` of sequence ``b`` is rewarded with ``log P(x_{t+1} | x_<=t)``;
    the last position of every sequence and padding are excluded.
    """
    attention, loss_mask = batch["attention_mask"].bool(), batch["loss_mask"]
    valid = torch.zeros_like(loss_mask)
    valid[:, :-1] = attention[:, 1:] & loss_mask[:, 1:] & attention[:, :-1]
    return valid.reshape(-1)


def micro_batches(
    items: Sequence[dict[str, Any]], size: int
) -> Iterable[Sequence[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
