"""Expert similarity estimation (SERE section 3.1, Algorithm 1, Appendix A.2).

For every MoE layer, every calibration token is pushed through *every* expert
and pairwise similarities of the resulting activation matrices are computed:

* **Frobenius** (the paper's final choice, Eq. 10-11):
  ``x[E, F] = ||X_E - X_F||_F`` and ``M_fro = 1 - x / max(x)`` with the max
  over all expert pairs of the layer, so the closest pair scores ~1 and the
  farthest 0.
* **Cosine** (Eq. 9): mean over tokens of the per-token cosine between the two
  experts' outputs, mapped from [-1, 1] to [0, 1].
* **Linear CKA** (Eq. 12-13) on centred features.

Frobenius and cosine are accumulated from exact sufficient statistics, so
feeding the calibration set in micro-batches gives the same matrix as one
forward over the whole set (the official calibration runs all sequences in a
single forward). Linear CKA needs the full activation matrices and is only
offered in-memory.

Matrices are stored as ``similarity.safetensors`` (``layers.<idx>.similarity``,
``[num_experts, num_experts]`` fp32, diagonal 1) plus ``similarity_config.json``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import torch
from safetensors.torch import load_file, save_file

SIMILARITY_METHODS = ("frobenius", "cosine", "cka_linear")
SIMILARITY_WEIGHTS_FILE = "similarity.safetensors"
SIMILARITY_CONFIG_FILE = "similarity_config.json"


def frobenius_similarity_matrix(sq_distances: torch.Tensor) -> torch.Tensor:
    """Eq. (11) from accumulated squared Frobenius distances ``[M, M]``."""
    dist = sq_distances.clamp_min(0).sqrt()
    max_dist = dist.max()
    sim = 1.0 - dist / max_dist.clamp_min(torch.finfo(dist.dtype).tiny)
    return _finish(sim)


def cosine_similarity_matrix(cos_sums: torch.Tensor, count: float) -> torch.Tensor:
    """Eq. (9) from accumulated per-token cosines, mapped to ``[0, 1]``."""
    mean = cos_sums / max(count, 1.0)
    return _finish((mean + 1.0) / 2.0)


def cka_linear_similarity(outputs: torch.Tensor) -> torch.Tensor:
    """Eq. (12)-(13): linear CKA between experts from ``[M, T, d]`` outputs."""
    x = outputs.to(torch.float64)
    x = x - x.mean(dim=1, keepdim=True)
    num_experts = x.shape[0]
    sim = torch.empty(num_experts, num_experts, dtype=torch.float64, device=x.device)
    # ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)
    self_norm = torch.stack([(xe.T @ xe).norm() for xe in x])
    for p in range(num_experts):
        for q in range(p, num_experts):
            hsic = (x[p].T @ x[q]).square().sum()
            val = hsic / (self_norm[p] * self_norm[q]).clamp_min(1e-30)
            sim[p, q] = sim[q, p] = val
    return _finish(sim.to(torch.float32).clamp(0.0, 1.0))


def _finish(sim: torch.Tensor) -> torch.Tensor:
    sim = 0.5 * (sim + sim.T)
    sim = sim.clamp(0.0, 1.0)
    sim.fill_diagonal_(1.0)
    return sim.to(torch.float32)


class SimilarityAccumulator:
    """Accumulates one layer's pairwise statistics over calibration batches."""

    def __init__(self, num_experts: int, method: str = "frobenius") -> None:
        if method not in SIMILARITY_METHODS:
            raise ValueError(
                f"method must be one of {SIMILARITY_METHODS}, got {method!r}"
            )
        self.num_experts = num_experts
        self.method = method
        self.count = 0.0
        self._stat: torch.Tensor | None = None
        self._chunks: list[torch.Tensor] = []

    def update(self, expert_outputs: torch.Tensor) -> None:
        """``expert_outputs``: ``[M, T, d]`` outputs of every expert on the
        same ``T`` tokens. Pairwise statistics are formed with one fp32 Gram
        matmul over the flattened ``T * d`` axis and accumulated in fp64."""
        if expert_outputs.shape[0] != self.num_experts:
            raise ValueError("expert_outputs must have num_experts rows")
        m, t, _ = expert_outputs.shape
        if self.method == "cka_linear":
            self._chunks.append(expert_outputs.to(torch.float32).cpu())
            self.count += t
            return
        x = expert_outputs.to(torch.float32)
        if self._stat is None:
            self._stat = torch.zeros(m, m, dtype=torch.float64, device=x.device)
        if self.method == "frobenius":
            # Direct squared differences (as the official code takes
            # ||X_E - X_F||_F): no catastrophic cancellation for near-identical
            # experts. One row of pairs at a time keeps memory at O(M * T * d).
            flat = x.reshape(m, -1)
            for p in range(m):
                sq = (flat[p].unsqueeze(0) - flat[p:]).square().sum(dim=1)
                self._stat[p, p:] += sq.to(torch.float64)
                self._stat[p + 1 :, p] += sq[1:].to(torch.float64)
        else:  # cosine: sum over tokens of per-token cosine similarity
            normed = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            flat = normed.reshape(m, -1)
            self._stat += (flat @ flat.T).to(torch.float64)
        self.count += t

    def finalize(self) -> torch.Tensor:
        if self.method == "cka_linear":
            if not self._chunks:
                raise RuntimeError("no calibration batches seen")
            return cka_linear_similarity(torch.cat(self._chunks, dim=1))
        if self._stat is None:
            raise RuntimeError("no calibration batches seen")
        if self.method == "frobenius":
            return frobenius_similarity_matrix(self._stat)
        return cosine_similarity_matrix(self._stat, self.count)


def similarity_key(layer_idx: int) -> str:
    return f"layers.{layer_idx}.similarity"


def save_similarity(
    out_dir: str | os.PathLike,
    matrices: Mapping[int, torch.Tensor],
    config: Mapping[str, Any],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tensors = {
        similarity_key(i): m.detach().to("cpu", torch.float32).contiguous()
        for i, m in sorted(matrices.items())
    }
    save_file(tensors, os.path.join(out_dir, SIMILARITY_WEIGHTS_FILE))
    payload = dict(config)
    payload.setdefault("format", "sere_similarity_v1")
    payload["moe_layer_indices"] = sorted(int(i) for i in matrices)
    with open(
        os.path.join(out_dir, SIMILARITY_CONFIG_FILE), "w", encoding="utf-8"
    ) as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_similarity(
    path: str | os.PathLike, device: torch.device | str = "cpu"
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    path = os.fspath(path)
    directory = path if os.path.isdir(path) else os.path.dirname(path)
    tensors = load_file(
        os.path.join(directory, SIMILARITY_WEIGHTS_FILE), device=str(device)
    )
    matrices: dict[int, torch.Tensor] = {}
    for key, value in tensors.items():
        parts = key.split(".")
        if len(parts) != 3 or parts[0] != "layers" or parts[2] != "similarity":
            raise ValueError(f"unexpected tensor name {key!r}")
        matrices[int(parts[1])] = value
    with open(os.path.join(directory, SIMILARITY_CONFIG_FILE), encoding="utf-8") as f:
        config = json.load(f)
    return matrices, config
