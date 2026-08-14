# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import atexit
import os
from collections import deque
from collections.abc import Callable

import deep_ep
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.deepep_stats_logger import (
    StagedVectorRing,
    get_deepep_stats_logger,
    is_dummy_forward,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_maybe_run_recv_hook,
)

logger = init_logger(__name__)

# DeepEP kernels quantize dispatch inputs in 128 element chunks.
DEEPEP_QUANT_BLOCK_SIZE = 128
DEEPEP_QUANT_BLOCK_SHAPE = [DEEPEP_QUANT_BLOCK_SIZE, DEEPEP_QUANT_BLOCK_SIZE]


def _no_recv_hook() -> bool:
    # DeepEP documents allow_nvlink_for_low_latency_mode as "somehow
    # incompatible with the hook-based overlapping"; this switch runs
    # dispatch/combine recv inline (single fused kernel launch) instead of
    # via recv hooks. DBO structurally requires hooks, so it wins if enabled.
    return os.environ.get("VLLM_DEEPEP_LL_NO_RECV_HOOK", "0") == "1"

logger = init_logger(__name__)


def dequant_fp8(
    expert_x_fp8: torch.Tensor, expert_x_scales: torch.Tensor
) -> torch.Tensor:
    """
    Return dequantized tensor in fp32
    """
    # TODO (varun) : Optimize leverage num_tokens_per_expert counts
    assert expert_x_fp8.is_contiguous()
    expert_x_scales = expert_x_scales.contiguous()
    num_experts = expert_x_fp8.size(0)

    expert_x_fp32 = expert_x_fp8.to(torch.float32).view(
        num_experts, -1, DEEPEP_QUANT_BLOCK_SIZE
    )
    expert_x_scales = expert_x_scales.view(num_experts, -1, 1)
    return (expert_x_fp32 * expert_x_scales).view(expert_x_fp8.size())


class DeepEPLLPrepareAndFinalize(mk.FusedMoEPrepareAndFinalize):
    """
    Prepare/Finalize using DeepEP low-latency kernels.
    """

    # DeepEP low-latency kernels are compiled only for certain
    # specific hidden sizes.
    # NOTE: Keep this list sorted, maybe_roundup_layer_hidden_size depends
    # on it.
    SUPPORTED_HIDDEN_SIZES = [2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192]

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int) -> int:
        # Round up hidden size to the closest supported hidden size.
        _supported_hs = DeepEPLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES
        # Check sorted
        num_supported_hs = len(_supported_hs)
        assert all(
            [
                _supported_hs[i] < _supported_hs[i + 1]
                for i in range(num_supported_hs - 1)
            ]
        )

        for x in _supported_hs:
            if x >= hidden_size:
                return x

        raise ValueError(
            f"Hidden Size {hidden_size} is greater than the "
            f"maximum supported hidden size {_supported_hs[-1]}"
        )

    def __init__(
        self,
        buffer: deep_ep.Buffer,
        max_tokens_per_rank: int,
        num_dispatchers: int,
        use_fp8_dispatch: bool = False,
        global_to_physical: torch.Tensor | None = None,
        physical_to_global: torch.Tensor | None = None,
        local_expert_global_ids: torch.Tensor | None = None,
    ):
        super().__init__()

        self.buffer = buffer
        self.max_tokens_per_rank = max_tokens_per_rank
        self.use_fp8_dispatch = use_fp8_dispatch
        # The dispatch function returns a handle that the combine function
        # requires. We store the handle here so it is available to the
        # combine function.
        self.handles: list[tuple | None] = [None, None]
        self.dispatch_topk_ids: list[torch.Tensor | None] = [None, None]
        self.num_dispatchers_ = num_dispatchers

        topk_indices_dtype = self.topk_indices_dtype()

        def _maybe_cast(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or topk_indices_dtype is None:
                return tensor
            return tensor.to(dtype=topk_indices_dtype)

        self.global_to_physical = _maybe_cast(global_to_physical)
        self.physical_to_global = _maybe_cast(physical_to_global)
        self.local_expert_global_ids = _maybe_cast(local_expert_global_ids)

        # We don't have enough information to determine if we should dispatch
        # activation scales in a packed ue8m0 format during object construction
        # time. This setting is handled by post_init_setup.
        self.use_ue8m0_dispatch = False

        # Optional token/byte sidecar (VLLM_DEEPEP_STATS_DIR); same row
        # schema as the HT path. LL never blocks the host, so every
        # GPU-resident quantity (send counts computed from topk_ids, the
        # recv expert_num_tokens tensor) is staged through a pinned ring
        # and rows are drained on later prepare calls / at exit once their
        # copy events have completed — no sync is ever added to the
        # measurement path, and both A/B replays pay the identical cost.
        self._stats_logger = get_deepep_stats_logger()
        self._stats_seq = 0
        # One staging pool per field so slot shapes are stable and completed
        # pinned buffers can be recycled. The pools grow rather than
        # overwriting live handles when the CPU gets far ahead of the GPU.
        self._stats_rings = (
            {
                "send_to_rank": StagedVectorRing(16),
                "send_per_expert": StagedVectorRing(16),
                "per_expert": StagedVectorRing(16),
            }
            if self._stats_logger is not None
            else None
        )
        self._stats_pending: deque = deque()
        self._stats_atexit_registered = False

    def post_init_setup(self, fused_experts: mk.FusedMoEPermuteExpertsUnpermute):
        if not fused_experts.supports_packed_ue8m0_act_scales():
            # Early exit.
            return

        if self.use_fp8_dispatch:
            logger.debug_once(
                "Update DeepEPLLPrepareFinalize to do packed ue8m0 scales dispatch."
            )
            self.use_ue8m0_dispatch = True
        else:
            logger.warning_once(
                "DeepEPLLPrepareAndFinalize is setup to dispatch raw/unquantized "
                f"activations despite ({fused_experts.__class__.__name__}) being able "
                "to support quantized activations.",
                scope="local",
            )

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int64

    def _map_global_to_physical_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.global_to_physical is None:
            return topk_ids
        return self.global_to_physical[topk_ids]

    def _map_local_to_global_ids(self, expert_topk_ids: torch.Tensor) -> torch.Tensor:
        if self.local_expert_global_ids is None:
            return expert_topk_ids
        return self.local_expert_global_ids[expert_topk_ids]

    def _do_quant(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        a1_dtype: torch.dtype,
        quant_config: FusedMoEQuantConfig,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_fp8_dispatch:
            can_consume_dispatched_fp8 = (
                quant_config.quant_dtype == current_platform.fp8_dtype()
                and quant_config.block_shape == DEEPEP_QUANT_BLOCK_SHAPE
            )
            block_k = (
                quant_config.block_shape[1]
                if quant_config.block_shape is not None
                else None
            )
            if can_consume_dispatched_fp8 and block_k == DEEPEP_QUANT_BLOCK_SIZE:
                # DeepEP kernels did the quantization for us.
                x, x_scales = x
                return x, x_scales

            # Dequant to get back the tokens in the datatype we dispatched in.
            x_fp8, x_scales = x
            x = dequant_fp8(x_fp8, x_scales).to(dtype=a1_dtype)

        assert isinstance(x, torch.Tensor)

        num_experts, max_tokens, hidden_dim = x.size()

        # TODO (varun): Optimization - Use a batched version of quant
        x = x.view((-1, hidden_dim))
        q_dtype = quant_config.quant_dtype

        if envs.VLLM_FLASHINFER_MOE_BACKEND == "masked_gemm":
            logger.info_once(
                "Skip quantization when using FlashInfer CUTEDSL(masked_gemm) "
                "for ModelOptNvFp4FusedMoE."
            )
            q_dtype = None

        x, x_scales = moe_kernel_quantize_input(
            x,
            quant_config.a1_scale,
            q_dtype,
            quant_config.per_act_token_quant,
            quant_config.block_shape,
        )
        x = x.view((num_experts, -1, hidden_dim))

        if q_dtype is not None:
            assert x_scales is not None
            x_scales = normalize_batched_scales_shape(x_scales, num_experts)

        return x, x_scales

    def supports_async(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Token/byte sidecar (VLLM_DEEPEP_STATS_DIR): LL variant of the HT
    # logging in deepep_ht_prepare_finalize. Zero-sync — see the stats
    # logger module docstring and StagedVectorRing.
    # ------------------------------------------------------------------

    @staticmethod
    def _stats_send_counts(
        topk_ids: torch.Tensor,
        num_experts: int,
        num_local: int,
        ep_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU-side send stats from the dispatched (physical) topk ids:
        per-global-expert assignment counts, and deduplicated
        per-destination-rank token copies (a token counts once per rank
        however many of its experts live there). Invalid (< 0) slots fall
        into an overflow bucket that is sliced away."""
        flat = topk_ids.reshape(-1)
        safe = torch.where(
            flat >= 0, flat, torch.full_like(flat, num_experts)
        )
        send_per_expert = torch.zeros(
            num_experts + 1, dtype=torch.int32, device=topk_ids.device
        )
        send_per_expert.scatter_add_(
            0, safe, torch.ones_like(safe, dtype=torch.int32)
        )
        # num_experts // num_local == ep_size, so invalid slots land in
        # the extra one-hot column.
        rank_ids = (safe // num_local).view(topk_ids.shape)
        onehot = torch.zeros(
            topk_ids.size(0),
            ep_size + 1,
            dtype=torch.int32,
            device=topk_ids.device,
        )
        onehot.scatter_(1, rank_ids, 1)
        send_to_rank = onehot[:, :ep_size].sum(dim=0, dtype=torch.int32)
        return send_per_expert[:num_experts], send_to_rank

    def _stats_begin_row(
        self,
        a1: torch.Tensor,
        dispatch_topk_ids: torch.Tensor,
        num_experts: int,
    ) -> dict | None:
        """Queue a pending sidecar row for this dispatch. Host-known fields
        are recorded now; GPU-resident vectors are staged and read on later
        prepare calls (or at exit) once their copy events completed."""
        if self._stats_logger is None:
            return None
        try:
            self._drain_stats()
            ep_size = int(
                getattr(self.buffer, "group_size", self.num_dispatchers_)
            )
            num_local = max(num_experts // max(ep_size, 1), 1)
            send_per_expert, send_to_rank = self._stats_send_counts(
                dispatch_topk_ids, num_experts, num_local, ep_size
            )
            self._stats_seq += 1
            hidden = int(a1.size(1))
            if self.use_fp8_dispatch:
                # fp8 payload + one fp32 scale per 128-element block.
                token_bytes = hidden + (
                    hidden // DEEPEP_QUANT_BLOCK_SIZE
                ) * 4
            else:
                token_bytes = hidden * a1.element_size()
            row = {
                "fields": {
                    "seq": self._stats_seq,
                    "ubatch": dbo_current_ubatch_id(),
                    "layer": getattr(self, "layer_name", None),
                    "dummy": is_dummy_forward(),
                    "ep_rank": int(getattr(self.buffer, "rank", 0)),
                    "ep_size": ep_size,
                    "send_rows": int(a1.size(0)),
                    "hidden": hidden,
                    "token_bytes": token_bytes,
                    "topk": int(dispatch_topk_ids.size(1)),
                },
                "send_to_rank": self._stats_rings["send_to_rank"].stage(
                    send_to_rank
                ),
                "send_per_expert": self._stats_rings[
                    "send_per_expert"
                ].stage(send_per_expert),
                "per_expert": None,  # attached in _receiver after recv
            }
            self._stats_pending.append(row)
            if not self._stats_atexit_registered:
                self._stats_atexit_registered = True
                atexit.register(self._drain_stats, wait=True)
            return row
        except Exception:
            logger.warning(
                "DeepEP LL stats sidecar failed; disabling.", exc_info=True
            )
            self._stats_logger = None
            return None

    def _stats_attach_recv(
        self, row: dict | None, expert_num_tokens: torch.Tensor
    ) -> None:
        if row is None or self._stats_logger is None:
            return
        try:
            values = expert_num_tokens
            if values.dtype != torch.int32:
                values = values.to(torch.int32)
            row["per_expert"] = self._stats_rings["per_expert"].stage(values)
        except Exception:
            logger.warning(
                "DeepEP LL stats sidecar failed; disabling.", exc_info=True
            )
            self._stats_logger = None

    def _materialize_stats_row(self, row: dict, wait: bool = False) -> None:
        fields = dict(row["fields"])
        for key in ("send_to_rank", "send_per_expert", "per_expert"):
            handle = row[key]
            fields[key] = handle.read(wait=wait) if handle is not None else None
        missing = [
            key
            for key in ("send_to_rank", "send_per_expert", "per_expert")
            if fields[key] is None
        ]
        if missing:
            raise RuntimeError(
                "incomplete DeepEP LL stats row "
                f"seq={fields['seq']} layer={fields['layer']!r}: "
                f"missing {', '.join(missing)}"
            )
        per_expert = fields["per_expert"]
        recv_rows = sum(per_expert)
        fields["recv_rows"] = recv_rows
        fields["recv_bytes"] = recv_rows * fields["token_bytes"]
        self._stats_logger.log(fields)

    def _drain_stats(self, wait: bool = False) -> None:
        """Log every pending row whose staged copies have completed; with
        ``wait=True`` (teardown only) block on the remaining events."""
        if self._stats_logger is None:
            self._stats_pending.clear()
            return
        try:
            while self._stats_pending:
                row = self._stats_pending[0]
                if not wait:
                    ready = row["per_expert"] is not None and all(
                        row[key] is None or row[key].read() is not None
                        for key in (
                            "send_to_rank",
                            "send_per_expert",
                            "per_expert",
                        )
                    )
                    if not ready:
                        return  # keep rows ordered by seq
                self._stats_pending.popleft()
                self._materialize_stats_row(row, wait=wait)
        except Exception:
            logger.warning(
                "DeepEP LL stats sidecar failed; disabling.", exc_info=True
            )
            self._stats_logger = None
            self._stats_pending.clear()

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
    ) -> tuple[Callable, mk.ReceiverType]:
        hidden_size = a1.size(1)
        assert hidden_size in self.SUPPORTED_HIDDEN_SIZES, (
            f"Hidden Size {hidden_size} not in supported list of hidden sizes"
            f"{self.SUPPORTED_HIDDEN_SIZES}"
        )

        a2a_idx = dbo_current_ubatch_id()

        if self.use_fp8_dispatch:
            assert hidden_size % 128 == 0, (
                "DeepEP kernels quantize the inputs in blocks of shape 128"
            )

        has_per_token_scales = (
            quant_config.a1_scale.numel() != 1
            if quant_config.a1_scale is not None
            else (
                quant_config.a2_scale.numel() != 1
                if quant_config.a2_scale is not None
                else False
            )
        )
        assert not has_per_token_scales, (
            "low_latency kernels doesn't support dispatching per-token scales"
        )

        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            # TODO: this only works for topK=1, will need to update for topK>1
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        # Dispatch
        dispatch_topk_ids = self._map_global_to_physical_ids(topk_ids)
        self.dispatch_topk_ids[a2a_idx] = dispatch_topk_ids
        use_recv_hook = not _no_recv_hook() or dbo_enabled()
        expert_x, expert_num_tokens, handle, _, hook = self.buffer.low_latency_dispatch(
            a1,
            dispatch_topk_ids,
            self.max_tokens_per_rank,
            num_experts,
            use_fp8=self.use_fp8_dispatch,
            # round_scale needs to be set to dispatch in ue8m0
            round_scale=self.use_ue8m0_dispatch,
            use_ue8m0=self.use_ue8m0_dispatch,
            async_finish=False,
            return_recv_hook=use_recv_hook,
        )
        self.handles[a2a_idx] = handle
        if not use_recv_hook:
            # recv already completed inline on the current stream
            hook = lambda: None  # noqa: E731

        # After the dispatch is enqueued so the tiny count kernels never
        # delay its launch.
        stats_row = self._stats_begin_row(a1, dispatch_topk_ids, num_experts)

        return (
            hook,
            lambda: self._receiver(
                expert_x,
                expert_num_tokens,
                quant_config.a1_scale,
                a1.dtype,
                quant_config,
                stats_row,
            ),
        )

    def _receiver(
        self,
        expert_x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        expert_num_tokens: torch.Tensor,
        a1_scale: torch.Tensor | None,
        a1_dtype: torch.dtype,
        quant_config: FusedMoEQuantConfig,
        stats_row: dict | None = None,
    ) -> mk.PrepareResultType:
        # The mk framework invokes the receiver after the recv hook, so
        # expert_num_tokens is safe to stage from here.
        self._stats_attach_recv(stats_row, expert_num_tokens)

        expert_x, expert_x_scale = self._do_quant(expert_x, a1_dtype, quant_config)

        expert_tokens_meta = mk.ExpertTokensMetadata(
            expert_num_tokens=expert_num_tokens, expert_num_tokens_cpu=None
        )

        return expert_x, expert_x_scale, expert_tokens_meta, None, None

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
    ) -> mk.PrepareResultType:
        hook, receiver = self.prepare_async(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
        )
        hook()
        return receiver()

    def _finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        do_async: bool,
    ) -> tuple[Callable, Callable]:
        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "Weight application and reduction happens in the combine kernel."
        )

        a2a_idx = dbo_current_ubatch_id()
        do_recv_hook = dbo_enabled() or (do_async and not _no_recv_hook())
        handle = self.handles[a2a_idx]
        assert handle is not None

        combine_topk_weights = topk_weights
        if apply_router_weight_on_input:
            # weights have already been applied.
            combine_topk_weights = torch.ones_like(topk_weights)

        combine_topk_ids = self.dispatch_topk_ids[a2a_idx]
        if combine_topk_ids is None:
            combine_topk_ids = self._map_global_to_physical_ids(topk_ids)
        # TODO (varun) : Enable zero copy mode
        dbo_maybe_run_recv_hook()
        try:
            _, _, recv_hook = self.buffer.low_latency_combine(
                fused_expert_output,
                combine_topk_ids,
                combine_topk_weights,
                handle,
                async_finish=False,
                zero_copy=False,
                return_recv_hook=do_recv_hook,
                out=output,
            )
        finally:
            self.dispatch_topk_ids[a2a_idx] = None

        if recv_hook is None:
            # return_recv_hook was off: combine recv completed inline
            recv_hook = lambda: None  # noqa: E731
        return recv_hook, lambda: None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> tuple[Callable, Callable]:
        return self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=True,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
