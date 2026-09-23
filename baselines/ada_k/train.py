"""Train Ada-K allocators on a frozen HuggingFace MoE model.

Stages (paper section 3.3 and Table 11):

1. ``select-p``  -- Eq. (13): choose the nucleus threshold ``p*`` whose mean
   Eq. (12) count over a token set matches the default ``k``.
2. ``warm-start`` -- P-Warm: one epoch of cross-entropy towards ``n_j(p*)``
   pseudo-labels (AdamW, lr 1e-3, wd 0.1, batch 64, cosine decay). K-Warm
   (constant-``k`` labels) and no warm start are available as ablations.
3. ``ppo``       -- one epoch over 10k samples, batch 64, 2 PPO epochs per
   batch, constant lr 1e-3, clip ``eps``, reward = per-token log-likelihood
   of the label token (Eq. (6)) with a default Top-K forward pass as the
   baseline (Eq. (9)), plus ``lambda = 3e-3`` times the expected-count
   regulariser (Eq. (10)-(11)).

The backbone is frozen and the allocator output only reaches the model
through a non-differentiable sample, so the gradient of every objective
lives entirely in the allocators. The trainer therefore records the allocator
inputs during no-grad forward passes and back-propagates through the
allocators alone; this is mathematically identical to back-propagating the
PPO loss through the whole frozen network, just cheaper.

Usage::

    python -m baselines.ada_k.train --config baselines/ada_k/configs/olmoe.yaml \
        --stage all --override data.num_samples=256
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import yaml

from baselines.ada_k.checkpoint import load_allocators, save_allocators
from baselines.ada_k.data import (
    DEFAULT_SFT_SOURCES,
    build_examples,
    collate_batch,
    load_jsonl_examples,
    micro_batches,
    reward_token_mask,
    save_jsonl_examples,
    tokenize_examples,
)
from baselines.ada_k.hf.patch import (
    AdaKController,
    AdaKMoEBlock,
    RolloutCollector,
    allocator_parameters,
    allocator_weights,
    patch_model,
)
from baselines.ada_k.losses import (
    activation_regularization,
    layer_advantages,
    ppo_clipped_loss,
    warm_start_loss,
)
from baselines.ada_k.routing import (
    select_top_p_threshold,
)

logger = logging.getLogger("ada_k.train")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class ModelCfg:
    name_or_path: str = ""
    dtype: str = "bfloat16"
    device_map: str | dict = "auto"
    trust_remote_code: bool = False
    attn_implementation: str | None = "sdpa"
    decompress_quantized: bool = False
    max_memory: dict | None = None


@dataclass
class DataCfg:
    sources: list[str] = field(default_factory=lambda: list(DEFAULT_SFT_SOURCES))
    num_samples: int = 10_000
    max_length: int = 2048
    seed: int = 0
    use_chat_template: bool = True
    loss_on: str = "all"
    jsonl: str | None = None
    cache_dir: str | None = None
    strict_sources: bool = False


@dataclass
class WarmStartCfg:
    mode: str = "p"  # p | k | none
    p: float | None = None
    p_grid: list[float] = field(
        default_factory=lambda: [round(0.05 * i, 2) for i in range(1, 20)]
    )
    p_select_samples: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.1
    batch_size: int = 64
    micro_batch_size: int = 8
    epochs: int = 1
    lr_schedule: str = "cosine"


@dataclass
class PPOCfg:
    lr: float = 1e-3
    weight_decay: float = 0.1
    batch_size: int = 64
    micro_batch_size: int = 8
    epochs: int = 1
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    gamma: float = 1.0
    reg_coef: float = 3e-3
    reg_mode: str = "loss"  # loss | reward
    advantage_normalize: bool = False
    buffer_device: str = "cpu"
    temperature: float = 1.0
    seed: int = 0
    log_every: int = 1
    save_every: int = 0


@dataclass
class TrainCfg:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    warm_start: WarmStartCfg = field(default_factory=WarmStartCfg)
    ppo: PPOCfg = field(default_factory=PPOCfg)
    output_dir: str = "baselines/ada_k/runs/default"
    init_allocators: str | None = None
    log_level: str = "INFO"


def _from_dict(cls, data: dict[str, Any]):
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if dataclasses.is_dataclass(f.type) or f.name in (
            "model",
            "data",
            "warm_start",
            "ppo",
        ):
            sub = {
                "model": ModelCfg,
                "data": DataCfg,
                "warm_start": WarmStartCfg,
                "ppo": PPOCfg,
            }[f.name]
            value = _from_dict(sub, value or {})
        kwargs[f.name] = value
    unknown = set(data) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**kwargs)


def _apply_override(cfg_dict: dict[str, Any], dotted: str) -> None:
    key, _, raw = dotted.partition("=")
    if not _:
        raise ValueError(f"override must look like a.b=value, got {dotted!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError:
        value = raw
    node = cfg_dict
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(path: str | None, overrides: list[str]) -> TrainCfg:
    cfg_dict: dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}
    for ov in overrides:
        _apply_override(cfg_dict, ov)
    cfg = _from_dict(TrainCfg, cfg_dict)
    if not cfg.model.name_or_path:
        raise ValueError("model.name_or_path is required")
    return cfg


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class AdaKTrainer:
    def __init__(self, cfg: TrainCfg) -> None:
        self.cfg = cfg
        os.makedirs(cfg.output_dir, exist_ok=True)
        self.log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
        self.p_star: float | None = cfg.warm_start.p
        self.model = None
        self.tokenizer = None
        self.blocks: dict[int, AdaKMoEBlock] = {}
        self.controller = AdaKController(mode="topk")
        self.items: list[dict[str, Any]] = []

    # ---- setup ----------------------------------------------------------- #
    def load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        mc = self.cfg.model
        dtype = getattr(torch, mc.dtype)
        kwargs: dict[str, Any] = dict(
            torch_dtype=dtype,
            device_map=mc.device_map,
            trust_remote_code=mc.trust_remote_code,
        )
        if mc.attn_implementation:
            kwargs["attn_implementation"] = mc.attn_implementation
        if mc.max_memory:
            kwargs["max_memory"] = mc.max_memory
        if mc.decompress_quantized:
            from transformers import CompressedTensorsConfig

            kwargs["quantization_config"] = CompressedTensorsConfig(
                run_compressed=False
            )
        logger.info("loading %s", mc.name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(mc.name_or_path, **kwargs)
        self.model.eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(
            mc.name_or_path, trust_remote_code=mc.trust_remote_code
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        init = None
        if self.cfg.init_allocators:
            init, _ = load_allocators(self.cfg.init_allocators)
        self.blocks = patch_model(self.model, self.controller, weights=init)
        spec = next(iter(self.blocks.values())).spec
        self.num_layers = len(self.blocks)
        self.default_top_k = spec.top_k
        self.num_experts = spec.num_experts
        self.hidden_size = spec.hidden_size
        self.renormalize = spec.renormalize
        logger.info(
            "patched %d MoE layers (N=%d experts, k=%d, hidden=%d, renormalize=%s); "
            "allocator params=%d",
            self.num_layers,
            self.num_experts,
            self.default_top_k,
            self.hidden_size,
            self.renormalize,
            sum(p.numel() for p in allocator_parameters(self.blocks)),
        )

    def prepare_data(self) -> None:
        dc = self.cfg.data
        cache = os.path.join(self.cfg.output_dir, "train_examples.jsonl")
        if dc.jsonl:
            examples = load_jsonl_examples(dc.jsonl)[: dc.num_samples]
        elif os.path.exists(cache):
            examples = load_jsonl_examples(cache)
            logger.info("reusing %d cached examples from %s", len(examples), cache)
        else:
            examples = build_examples(
                dc.sources, dc.num_samples, dc.seed, dc.cache_dir, dc.strict_sources
            )
            save_jsonl_examples(cache, examples)
        self.items = tokenize_examples(
            examples, self.tokenizer, dc.max_length, dc.loss_on, dc.use_chat_template
        )
        total_tokens = sum(len(it["input_ids"]) for it in self.items)
        logger.info(
            "%d examples, %d tokens (mean %.0f)",
            len(self.items),
            total_tokens,
            total_tokens / max(len(self.items), 1),
        )

    # ---- helpers --------------------------------------------------------- #
    def _model_device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    def _forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        device = self._model_device()
        with torch.no_grad():
            out = self.model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                use_cache=False,
            )
        return out.logits

    @staticmethod
    def _token_logprobs(
        logits: torch.Tensor, input_ids: torch.Tensor, rows: int = 1024
    ) -> torch.Tensor:
        """``[B, S]`` log-prob of the next token at each position (last = 0)."""
        bsz, seq, _ = logits.shape
        out = torch.zeros(bsz, seq, dtype=torch.float32, device=logits.device)
        targets = input_ids.to(logits.device)
        for b in range(bsz):
            for start in range(0, seq - 1, rows):
                end = min(start + rows, seq - 1)
                lp = torch.log_softmax(logits[b, start:end].float(), dim=-1)
                out[b, start:end] = lp.gather(
                    -1, targets[b, start + 1 : end + 1, None]
                ).squeeze(-1)
        return out

    @staticmethod
    def _batches(items, batch_size: int, micro_batch_size: int):
        """Yield optimizer batches as lists of micro-batches. Batch composition
        stays in dataset order (random); items inside a batch are sorted by
        length so micro-batches pad less."""
        for start in range(0, len(items), batch_size):
            batch = sorted(
                items[start : start + batch_size],
                key=lambda it: len(it["input_ids"]),
                reverse=True,
            )
            yield list(micro_batches(batch, micro_batch_size))

    def _make_optimizer(self, lr: float, weight_decay: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            allocator_parameters(self.blocks), lr=lr, weight_decay=weight_decay
        )

    def _log(self, record: dict[str, Any]) -> None:
        record["time"] = time.time()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(
            " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in record.items()
                if k != "time"
            )
        )

    def _checkpoint_config(
        self, stage: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        cfg = {
            "model_name_or_path": self.cfg.model.name_or_path,
            "hidden_size": self.hidden_size,
            "num_experts": self.num_experts,
            "default_top_k": self.default_top_k,
            "renormalize": self.renormalize,
            "num_moe_layers": self.num_layers,
            "decision_space": [1, self.num_experts],
            "p_star": self.p_star,
            "stage": stage,
            "train_config": asdict(self.cfg),
        }
        if extra:
            cfg.update(extra)
        return cfg

    def save(self, stage: str, extra: dict[str, Any] | None = None) -> str:
        out = os.path.join(self.cfg.output_dir, stage)
        save_allocators(
            out, allocator_weights(self.blocks), self._checkpoint_config(stage, extra)
        )
        logger.info("saved allocators to %s", out)
        return out

    # ---- stage 1: p* ------------------------------------------------------ #
    def select_p(self) -> float:
        ws = self.cfg.warm_start
        if ws.p is not None:
            self.p_star = float(ws.p)
            logger.info("using configured warm-start threshold p=%.3f", self.p_star)
            return self.p_star
        grid = torch.tensor(ws.p_grid, dtype=torch.float32)
        sums = torch.zeros(len(grid), dtype=torch.float64)
        count = 0
        per_layer = torch.zeros(self.num_layers, len(grid), dtype=torch.float64)
        self.controller.mode = "topk"
        items = self.items[: ws.p_select_samples]
        for micro in micro_batches(items, ws.micro_batch_size):
            batch = collate_batch(micro, self.tokenizer.pad_token_id)
            self.controller.token_mask = batch["attention_mask"].bool().reshape(-1)
            self.controller.collector = RolloutCollector(top_p_grid=grid)
            self._forward(batch)
            counts = self.controller.collector.stacked(
                "top_p_counts"
            ).double()  # [L, T, P]
            per_layer += counts.sum(dim=1)
            sums += counts.sum(dim=(0, 1))
            count += counts.shape[0] * counts.shape[1]
        self.controller.collector = None
        self.controller.token_mask = None
        means = sums / count
        self.p_star, idx = select_top_p_threshold(means, grid, self.default_top_k)
        table = {f"{p:.2f}": round(m, 3) for p, m in zip(grid.tolist(), means.tolist())}
        self._log(
            {
                "stage": "select-p",
                "p_star": self.p_star,
                "mean_count_at_p_star": means[idx].item(),
                "mean_counts": table,
            }
        )
        layer_means = (per_layer / (count / self.num_layers))[:, idx].tolist()
        logger.info("per-layer mean n(p*): %s", [round(v, 2) for v in layer_means])
        return self.p_star

    # ---- stage 2: warm start ---------------------------------------------- #
    def warm_start(self) -> None:
        ws = self.cfg.warm_start
        if ws.mode == "none":
            logger.info("warm start disabled (random allocator init)")
            return
        if ws.mode == "p" and self.p_star is None:
            self.select_p()
        steps_per_epoch = math.ceil(len(self.items) / ws.batch_size)
        total_steps = steps_per_epoch * ws.epochs
        optimizer = self._make_optimizer(ws.lr, ws.weight_decay)
        if ws.lr_schedule == "cosine":
            sched = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda s: (
                    0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps))
                ),
            )
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
        self.controller.mode = "topk"
        step = 0
        for epoch in range(ws.epochs):
            for batch_micros in self._batches(
                self.items, ws.batch_size, ws.micro_batch_size
            ):
                loss_sum, correct, n_tok = 0.0, 0.0, 0
                for micro in batch_micros:
                    batch = collate_batch(micro, self.tokenizer.pad_token_id)
                    self.controller.token_mask = (
                        batch["attention_mask"].bool().reshape(-1)
                    )
                    self.controller.collector = RolloutCollector(
                        record_states=True,
                        pseudo_label_p=self.p_star if ws.mode == "p" else None,
                        device="cpu",
                    )
                    self._forward(batch)
                    col = self.controller.collector
                    for layer_idx in col.layer_indices():
                        block = self.blocks[layer_idx]
                        states = col.records[layer_idx]["states"].to(
                            block.allocator.weight.device
                        )
                        if ws.mode == "p":
                            labels = col.records[layer_idx]["pseudo_labels"].to(
                                states.device
                            )
                        else:
                            labels = torch.full(
                                (states.shape[0],),
                                self.default_top_k,
                                device=states.device,
                            )
                        logits = block.allocator(states)
                        loss = warm_start_loss(logits, labels) / (
                            self.num_layers * len(batch_micros)
                        )
                        loss.backward()
                        loss_sum += loss.item()
                        correct += (
                            (logits.argmax(-1) + 1 == labels).float().sum().item()
                        )
                        n_tok += labels.numel()
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                self._log(
                    {
                        "stage": "warm-start",
                        "epoch": epoch,
                        "step": step,
                        "loss": loss_sum,
                        "label_acc": correct / max(n_tok, 1),
                        "lr": sched.get_last_lr()[0],
                    }
                )
        self.controller.collector = None
        self.controller.token_mask = None
        self.save("warm_start")

    # ---- stage 3: PPO ----------------------------------------------------- #
    def ppo(self) -> None:
        pc = self.cfg.ppo
        optimizer = self._make_optimizer(pc.lr, pc.weight_decay)
        self.controller.temperature = pc.temperature
        self.controller.seed = pc.seed
        self.controller.min_k, self.controller.max_k = 1, None
        buffer_device = torch.device(pc.buffer_device)
        batch_id = 0
        for epoch in range(pc.epochs):
            for batch_micros in self._batches(
                self.items, pc.batch_size, pc.micro_batch_size
            ):
                rollouts = []
                stats = {"reward": 0.0, "baseline": 0.0, "k_sampled": 0.0, "tokens": 0}
                t0 = time.time()
                for micro in batch_micros:
                    batch = collate_batch(micro, self.tokenizer.pad_token_id)
                    mask = reward_token_mask(batch)
                    # Baseline trajectory: default Top-K everywhere (the `*` of Eq. 9).
                    self.controller.mode, self.controller.collector = "topk", None
                    logits = self._forward(batch)
                    r_base = self._token_logprobs(logits, batch["input_ids"]).reshape(
                        -1
                    )[mask.to(logits.device)]
                    # Sampled trajectory: actions ~ pi_theta_old per layer.
                    self.controller.mode = "sample"
                    self.controller.token_mask = mask
                    self.controller.collector = RolloutCollector(
                        record_states=True, record_actions=True, device=buffer_device
                    )
                    logits = self._forward(batch)
                    r_new = self._token_logprobs(logits, batch["input_ids"]).reshape(
                        -1
                    )[mask.to(logits.device)]
                    col = self.controller.collector
                    k_star = col.stacked("k_star").float()  # [L, T]
                    if pc.reg_mode == "reward":
                        # Ablation "As Reward": fold the per-layer count into the
                        # return.
                        adv = layer_advantages(r_new, r_base, self.num_layers, pc.gamma)
                        adv = adv - pc.reg_coef * (
                            k_star.to(adv.device) - self.default_top_k
                        )
                    else:
                        adv = layer_advantages(r_new, r_base, self.num_layers, pc.gamma)
                    rollouts.append(
                        {
                            "layers": col.layer_indices(),
                            "states": [
                                col.records[i]["states"] for i in col.layer_indices()
                            ],
                            "actions": col.stacked("actions"),
                            "logp_old": col.stacked("logp_old"),
                            "adv": adv.to(buffer_device),
                        }
                    )
                    stats["reward"] += r_new.sum().item()
                    stats["baseline"] += r_base.sum().item()
                    stats["k_sampled"] += k_star.mean(0).sum().item()
                    stats["tokens"] += int(mask.sum())
                self.controller.collector = None
                self.controller.token_mask = None
                if stats["tokens"] == 0:
                    continue
                if pc.advantage_normalize:
                    all_adv = torch.cat([r["adv"].reshape(-1) for r in rollouts])
                    mean, std = all_adv.mean(), all_adv.std().clamp_min(1e-6)
                    for r in rollouts:
                        r["adv"] = (r["adv"] - mean) / std
                total_tokens = stats["tokens"]
                update = self._ppo_update(rollouts, optimizer, total_tokens)
                batch_id += 1
                self._log(
                    {
                        "stage": "ppo",
                        "epoch": epoch,
                        "batch": batch_id,
                        "tokens": total_tokens,
                        "reward": stats["reward"] / total_tokens,
                        "baseline_reward": stats["baseline"] / total_tokens,
                        "advantage": (stats["reward"] - stats["baseline"])
                        / total_tokens,
                        "k_sampled": stats["k_sampled"] / total_tokens,
                        **update,
                        "sec": time.time() - t0,
                    }
                )
                if pc.save_every and batch_id % pc.save_every == 0:
                    self.save("ppo", {"batches": batch_id})
        self.save("ppo", {"batches": batch_id})

    def _ppo_update(self, rollouts, optimizer, total_tokens: int) -> dict[str, float]:
        pc = self.cfg.ppo
        last: dict[str, float] = {}
        for ppo_epoch in range(pc.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            agg = {
                "loss_rl": 0.0,
                "loss_reg": 0.0,
                "expected_k": 0.0,
                "clip_frac": 0.0,
                "ratio": 0.0,
            }
            for roll in rollouts:
                frac = roll["actions"].shape[1] / total_tokens
                logits, logp_new = [], []
                for slot, layer_idx in enumerate(roll["layers"]):
                    alloc = self.blocks[layer_idx].allocator
                    dev = alloc.weight.device
                    lg = alloc(roll["states"][slot].to(dev, non_blocking=True))
                    logits.append(lg)
                    logp_new.append(alloc.log_prob(lg, roll["actions"][slot].to(dev)))
                dev0 = logits[0].device
                logits = torch.stack([lg.to(dev0) for lg in logits])  # [L, T, N]
                logp_new = torch.stack([lp.to(dev0) for lp in logp_new])  # [L, T]
                logp_old = roll["logp_old"].to(dev0)
                adv = roll["adv"].to(dev0)
                loss_rl = ppo_clipped_loss(logp_new, logp_old, adv, pc.clip_eps)
                loss_reg = activation_regularization(logits)
                loss = loss_rl + (
                    pc.reg_coef * loss_reg if pc.reg_mode == "loss" else 0.0
                )
                (loss * frac).backward()
                with torch.no_grad():
                    ratio = torch.exp(logp_new - logp_old)
                    agg["loss_rl"] += loss_rl.item() * frac
                    agg["loss_reg"] += loss_reg.item() * frac
                    agg["expected_k"] += loss_reg.item() * frac
                    agg["clip_frac"] += (
                        (ratio - 1).abs() > pc.clip_eps
                    ).float().mean().item() * frac
                    agg["ratio"] += ratio.mean().item() * frac
            optimizer.step()
            last = {f"{k}_e{ppo_epoch + 1}": v for k, v in agg.items()}
        return last


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="YAML config (see baselines/ada_k/configs)")
    parser.add_argument(
        "--stage", default="all", choices=["all", "select-p", "warm-start", "ppo"]
    )
    parser.add_argument(
        "--override", nargs="*", default=[], help="dotted overrides, e.g. ppo.lr=5e-4"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.override)
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    os.makedirs(cfg.output_dir, exist_ok=True)  # trainer creates it too, but later
    with open(
        os.path.join(cfg.output_dir, "resolved_config.yaml"), "w", encoding="utf-8"
    ) as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)

    trainer = AdaKTrainer(cfg)
    trainer.load_model()
    trainer.prepare_data()
    if args.stage == "select-p":
        trainer.select_p()
    elif args.stage == "warm-start":
        trainer.warm_start()
    elif args.stage == "ppo":
        if cfg.init_allocators is None and cfg.warm_start.mode != "none":
            logger.warning(
                "running PPO from randomly initialised allocators; pass "
                "init_allocators=<warm_start dir> for the paper recipe"
            )
        trainer.ppo()
    else:
        trainer.warm_start()
        trainer.ppo()


if __name__ == "__main__":
    main()
