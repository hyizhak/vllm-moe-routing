# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import json
from dataclasses import dataclass
from enum import IntEnum, Enum
from typing import Optional, Union

import torch

import vllm.envs as envs
from vllm.config import ParallelConfig
from vllm.distributed import (
    get_dp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_DTYPES,
    OCP_MX_Scheme,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.utils.flashinfer import has_flashinfer_cutlass_fused_moe
from vllm.utils.import_utils import has_triton_kernels
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

if has_triton_kernels():
    try:
        from triton_kernels.matmul_ogs import PrecisionConfig
    except (ImportError, AttributeError) as e:
        logger.error(
            "Failed to import Triton kernels. Please make sure your triton "
            "version is compatible. Error: %s",
            e,
        )


def _get_config_dtype_str(
    dtype: torch.dtype,
    use_fp8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    """
    Return a string used to construct the filename that contains the
    tuning info for a particular quantization scheme.  See
    try_get_optimal_moe_config in fused_moe.py.
    """
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_int8_w8a16:
        return "int8_w8a16"
    elif use_int4_w4a16:
        return "int4_w4a16"
    elif ocp_mx_scheme is not None:
        # The output of this function is passed to `try_get_optimal_moe_config`,
        # and as we only simulate OCP MX execution in fused_moe for now,
        # we will NOT look for `*,dtype=w_mxfp4_a_mxfp4.json` for now.
        return None
    elif dtype == torch.float:
        # avoiding cases where kernel fails when float32 MoE
        # use fp16/bfloat16 configs
        return "float32"
    return None


def _quant_flags_to_group_shape(
    quant_dtype: torch.dtype | str | None,
    per_act_token_quant: bool,
    per_out_ch_quant: bool,
    block_shape: list[int] | None,
) -> tuple[GroupShape | None, GroupShape | None]:
    """
    Convert MoE quantization flags into more generic GroupShapes.
    """
    a_shape: GroupShape | None
    w_shape: GroupShape | None
    if block_shape is not None:
        assert not per_act_token_quant
        assert not per_out_ch_quant
        # TODO(bnell): this is not quite right for activations since first
        # dim should be 1.
        a_shape = GroupShape(row=block_shape[0], col=block_shape[1])
        w_shape = GroupShape(row=block_shape[0], col=block_shape[1])
    else:
        w_shape = None
        a_shape = None if quant_dtype is None else GroupShape.PER_TENSOR

        if per_act_token_quant:
            a_shape = GroupShape.PER_TOKEN

        if per_out_ch_quant:
            w_shape = GroupShape.PER_TOKEN

    return a_shape, w_shape


# The type of method in top-K routing
# Please keep this in sync with the counterpart defined in https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/trtllm/fused_moe/runner.h
class RoutingMethodType(IntEnum):
    # Default: Softmax -> TopK
    Default = (0,)
    # Renormalize: TopK -> Softmax
    Renormalize = (1,)
    # DeepSeekV3: Sigmoid -> RoutingBiasAdd -> Top2 in group -> Top4 groups
    # -> Top8 experts from the Top4 groups
    DeepSeekV3 = (2,)
    # Llama4: Top1 -> Sigmoid
    Llama4 = (3,)
    # RenormalizeNaive: Softmax -> TopK -> Renormalize
    RenormalizeNaive = (4,)
    # TopK: TopK (no softmax)
    TopK = (5,)
    # Unspecified
    Unspecified = 6.0


@dataclass
class FusedMoEQuantDesc:
    """
    A quantization descriptor for fused MoE ops. This class can describe
    either activations or weights.
    """

    # The quantized type of this parameters.  None means unquantized or
    # already quantized.
    # TODO (bnell): use scalar_type instead of Union.
    dtype: torch.dtype | str | None = None

    # A field that describes the quantization group shape, from quant_utils.py.
    #  * (-1, -1)   for per-tensor quantization
    #  * (1, -1)    for per-row quantization
    #  * (-1, 1)    for per-column quantization
    #  * (128, 128) for 128x128 deepseek style block quantization
    #  * (1, 128)   for deepseek style activation quantization
    #               (i.e. per-token-per-group)
    shape: GroupShape | None = None

    # Quantization scales.
    # TODO(bnell): maybe put PrecisionConfigs in subclass of QuantDesc?
    scale: Union[torch.Tensor, "PrecisionConfig", None] = None

    # Quantization alphas or gscales, used for nvfp4 types.
    # TODO(bnell): put some of these in subclasses
    alpha_or_gscale: torch.Tensor | None = None

    # Zero points for int4/int8 types
    zp: torch.Tensor | None = None

    # Biases for GPT triton MoE
    bias: torch.Tensor | None = None


# TODO(bnell): have subclasses for specific moe methods?
# e.g. for specific arguments bias, precision, etc.
@dataclass
class FusedMoEQuantConfig:
    """
    The FusedMoEQuantConfig contains all the quantization parameters for
    a single FusedMoEMethodBase operation.  It consists of four
    FusedMoEQuantDescs, one for each activation and set of weights.

    Each FusedMoEMethodBase must implement a get_fused_moe_quant_config
    method to construct a FusedMoEQuantConfig for use with that class.

    FusedMoEQuant configs are only used for modular kernels, fused_experts
    (from fused_moe.py), cutlass_moe_fp[48], rocm_aiter_fused_experts and
    triton_kernel_moe_forward.  Other MoE methods can ignore the
    FusedMoEQuantConfig (for now) and hardcode it to None.

    There are currently some restrictions on what can be expressed:
    - Most MoE ops only support similar quantization strategies for
      each parameter, e.g. both weights must have the same GroupShape
      and both activations must share the same GroupShape.  One exception to
      this is the cutlass moe which allows per channel quantization on the
      outputs.  Note: this restrictions are not always rigorously checked.
    - Not all fused MoE functions support all the parameters, e.g. zero points,
      global scales, alphas and biases are not universally supported.
    - Fully general GroupShapes are not allowed.  Activations only support
      per token, per tensor or K-blocked.
    - Weights are not required to have a GroupShape since they have already
      been quantized.

    Other notes:
    - PrecisionConfigs are specific to GPT OSS Triton.
    - As a follow up it would probably make sense to subclass FusedMoEQuantDesc
      or FusedMoEQuantConfig for particular FusedMoEMethodBase subclasses
      so that only the required quantization parameters are used/stored.
    """

    # TODO(bnell) make sure a1_scales/a2_scales don't interfere with chunking
    _a1: FusedMoEQuantDesc
    _a2: FusedMoEQuantDesc
    _w1: FusedMoEQuantDesc
    _w2: FusedMoEQuantDesc

    def __post_init__(self):
        assert not self.per_act_token_quant or self.block_shape is None, (
            "illegal quantization"
        )

    #
    # Convenience accessors for various properties.
    #

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self._a1.dtype

    @property
    def is_quantized(self) -> bool:
        return self.quant_dtype is not None

    @property
    def is_per_act_token(self) -> bool:
        return self._a1.shape == GroupShape.PER_TOKEN

    @property
    def per_act_token_quant(self) -> bool:
        return self._a1.shape == GroupShape.PER_TOKEN

    @property
    def per_out_ch_quant(self) -> bool:
        return self._w1.shape == GroupShape.PER_TOKEN

    @property
    def is_per_tensor(self) -> bool:
        return self._a1.shape == GroupShape.PER_TENSOR

    @property
    def block_shape(self) -> list[int] | None:
        if (
            self._a1.shape is not None
            and self._a1.shape != GroupShape.PER_TENSOR
            and self._a1.shape != GroupShape.PER_TOKEN
        ):
            return [self._a1.shape.row, self._a1.shape.col]
        else:
            return None

    @property
    def is_block_quantized(self) -> bool:
        return self.block_shape is not None

    @property
    def a1_scale(self) -> torch.Tensor | None:
        assert self._a1.scale is None or isinstance(self._a1.scale, torch.Tensor)
        return self._a1.scale

    @property
    def a1_gscale(self) -> torch.Tensor | None:
        return self._a1.alpha_or_gscale

    @property
    def a2_scale(self) -> torch.Tensor | None:
        assert self._a2.scale is None or isinstance(self._a2.scale, torch.Tensor)
        return self._a2.scale

    @property
    def a2_gscale(self) -> torch.Tensor | None:
        return self._a2.alpha_or_gscale

    @property
    def w1_scale(self) -> torch.Tensor | None:
        assert self._w1.scale is None or isinstance(self._w1.scale, torch.Tensor)
        return self._w1.scale

    @property
    def w1_zp(self) -> torch.Tensor | None:
        return self._w1.zp

    @property
    def w1_bias(self) -> torch.Tensor | None:
        return self._w1.bias

    @property
    def w1_precision(self) -> Optional["PrecisionConfig"]:
        assert self._w1.scale is None or isinstance(self._w1.scale, PrecisionConfig)
        return self._w1.scale

    @property
    def g1_alphas(self) -> torch.Tensor | None:
        return self._w1.alpha_or_gscale

    @property
    def w2_scale(self) -> torch.Tensor | None:
        assert self._w2.scale is None or isinstance(self._w2.scale, torch.Tensor)
        return self._w2.scale

    @property
    def w2_zp(self) -> torch.Tensor | None:
        return self._w2.zp

    @property
    def w2_bias(self) -> torch.Tensor | None:
        return self._w2.bias

    @property
    def w2_precision(self) -> Optional["PrecisionConfig"]:
        assert self._w2.scale is None or isinstance(self._w2.scale, PrecisionConfig)
        return self._w2.scale

    @property
    def g2_alphas(self) -> torch.Tensor | None:
        return self._w2.alpha_or_gscale

    @property
    def use_fp8_w8a8(self) -> bool:
        return self.quant_dtype == torch.float8_e4m3fn

    @property
    def use_int8_w8a8(self) -> bool:
        return self.quant_dtype == torch.int8

    @property
    def use_int8_w8a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == torch.int8

    @property
    def use_int4_w4a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == "int4"

    @property
    def ocp_mx_scheme(self) -> str | None:
        if not hasattr(self, "_ocp_mx_scheme"):
            if (self._a1.dtype is not None and not isinstance(self._a1.dtype, str)) or (
                self._w1.dtype is not None and not isinstance(self._w1.dtype, str)
            ):
                self._ocp_mx_scheme = None
            else:
                ocp_mx_scheme = OCP_MX_Scheme.from_quant_dtype(
                    self._a1.dtype, self._w1.dtype
                )

                if ocp_mx_scheme is not None:
                    ocp_mx_scheme = ocp_mx_scheme.value

                self._ocp_mx_scheme = ocp_mx_scheme

        return self._ocp_mx_scheme

    @property
    def use_mxfp4_w4a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == "mxfp4"

    @property
    def use_nvfp4_w4a4(self) -> bool:
        return self.quant_dtype == "nvfp4"

    def config_name(self, dtype: torch.dtype) -> str | None:
        """
        Return a string used to construct the filename that contains the
        tuning info for a particular quantization scheme.  See
        try_get_optimal_moe_config in fused_moe.py.
        """
        return _get_config_dtype_str(
            use_fp8_w8a8=self.use_fp8_w8a8,
            use_int8_w8a16=self.use_int8_w8a16,
            use_int4_w4a16=self.use_int4_w4a16,
            ocp_mx_scheme=self.ocp_mx_scheme,
            dtype=dtype,
        )

    def scale_shape(
        self,
        max_tokens: int,
        hidden_dim: int,
    ) -> tuple[int, int] | None:
        """
        Construct the proper activation scale shape for this
        config.
        """
        if self.is_quantized:
            if self.is_block_quantized:
                assert self.block_shape is not None
                _, block_k = self.block_shape
                k_tiles = cdiv(hidden_dim, block_k)
                return (max_tokens, k_tiles)
            elif self.is_per_act_token:
                return (max_tokens, 1)
            else:
                return (1, 1)
        else:
            return None

    def batched_scale_shape(
        self,
        num_experts: int,
        max_tokens: int,
        hidden_dim: int,
    ) -> tuple[int, int, int] | None:
        """
        Construct the proper activation batched scale shape for this
        config, e.g. (num experts, *scale_shape).
        """
        if self.is_quantized:
            scale_shape = self.scale_shape(max_tokens, hidden_dim)
            assert scale_shape is not None
            return (num_experts, *scale_shape)
        else:
            return None

    @staticmethod
    def make(
        quant_dtype: torch.dtype | str | None = None,
        per_act_token_quant: bool = False,
        per_out_ch_quant: bool = False,
        block_shape: list[int] | None = None,
        w1_scale: Union[torch.Tensor, "PrecisionConfig", None] = None,
        w2_scale: Union[torch.Tensor, "PrecisionConfig", None] = None,
        a1_scale: torch.Tensor | None = None,
        a2_scale: torch.Tensor | None = None,
        g1_alphas: torch.Tensor | None = None,
        g2_alphas: torch.Tensor | None = None,
        a1_gscale: torch.Tensor | None = None,
        a2_gscale: torch.Tensor | None = None,
        w1_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
        w1_zp: torch.Tensor | None = None,
        w2_zp: torch.Tensor | None = None,
        weight_dtype: torch.dtype | str | None = None,
    ) -> "FusedMoEQuantConfig":
        """
        General builder function for a FusedMoEQuantConfig.
        - quant_dtype: Optional quantization type. None if activations are
          unquantized or quantized prior to calling.  Note: "nvfp4", "mxfp4",
          "mxfp6_e3m2", "mxfp6_e2m3" are the only valid string values
          for quant_dtype.
        - per_act_token_quant: Activations have per token quantization.
        - per_out_ch_quant: Outputs have per channel quantization. (only
          for cutlass).
        - block_shape: Optional block size for block-wise quantization.
          Incompatible with per_act_token and per_out_ch quant.
        - w1_scale: Optional scale to be used for w1.
        - w2_scale: Optional scale to be used for w2.
        - a1_scale: Optional scale to be used for a1.
        - a2_scale: Optional scale to be used for a2.
        - g1_alphas: Optional global quantization scales for w1 (for nvfp4).
        - g2_alphas: Optional global quantization scales for w2 (for nvfp4).
        - a1_gscale: Optional global quantization scales for a1 (for nvfp4).
        - a2_gscale: Optional global quantization scales for a2 (for nvfp4).
        - w1_bias: Optional biases for w1 (GPT OSS Triton).
        - w2_bias: Optional biases for w1 (GPT OSS Triton).
        - w1_zp: Optional w1 zero points for int4/int8 quantization.
        - w2_zp: Optional w2 zero points for int4/int8 quantization.
        """
        assert not isinstance(quant_dtype, str) or quant_dtype in {
            "nvfp4",
            "mxfp4",
            "mxfp6_e3m2",
            "mxfp6_e2m3",
        }
        assert not isinstance(weight_dtype, str) or weight_dtype in {
            "nvfp4",
            "mxfp4",
            "mxfp6_e3m2",
            "mxfp6_e2m3",
        }

        if weight_dtype is None:
            weight_dtype = quant_dtype

        a_shape, w_shape = _quant_flags_to_group_shape(
            quant_dtype, per_act_token_quant, per_out_ch_quant, block_shape
        )
        quant_config = FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(quant_dtype, a_shape, a1_scale, a1_gscale),
            _a2=FusedMoEQuantDesc(quant_dtype, a_shape, a2_scale, a2_gscale),
            _w1=FusedMoEQuantDesc(
                weight_dtype, w_shape, w1_scale, g1_alphas, w1_zp, w1_bias
            ),
            _w2=FusedMoEQuantDesc(
                weight_dtype, w_shape, w2_scale, g2_alphas, w2_zp, w2_bias
            ),
        )
        assert quant_config.per_act_token_quant == per_act_token_quant
        assert quant_config.per_out_ch_quant == per_out_ch_quant
        assert quant_config.block_shape == block_shape
        return quant_config


def fp8_w8a8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    per_act_token_quant: bool = False,
    per_out_ch_quant: bool = False,
    block_shape: list[int] | None = None,
    a1_gscale: torch.Tensor | None = None,
    a2_gscale: torch.Tensor | None = None,
    g1_alphas: torch.Tensor | None = None,
    g2_alphas: torch.Tensor | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for fp8 activations and fp8 weights.
    """
    return FusedMoEQuantConfig.make(
        torch.float8_e4m3fn,
        w1_scale=w1_scale,
        g1_alphas=g1_alphas,
        w2_scale=w2_scale,
        g2_alphas=g2_alphas,
        a1_scale=a1_scale,
        a1_gscale=a1_gscale,
        a2_scale=a2_scale,
        a2_gscale=a2_gscale,
        per_act_token_quant=per_act_token_quant,
        per_out_ch_quant=per_out_ch_quant,
        block_shape=block_shape,
    )


def int8_w8a8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    per_act_token_quant: bool = False,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for int8 activations and int8 weights.
    """
    return FusedMoEQuantConfig.make(
        torch.int8,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        per_act_token_quant=per_act_token_quant,
        per_out_ch_quant=False,
        block_shape=None,
    )


def mxfp4_w4a16_moe_quant_config(
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for unquantized activations and mxfp4 weights.
    """
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
    )


def mxfp4_mxfp8_moe_quant_config(
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for mxfp4 activations and mxfp4 weights.
    """
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc("mxfp8"),
        _a2=FusedMoEQuantDesc("mxfp8"),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
    )


def ocp_mx_moe_quant_config(
    quant_dtype: str,
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    weight_dtype: str | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for mxfp4 activations and mxfp4 weights.
    """
    assert quant_dtype in OCP_MX_DTYPES
    return FusedMoEQuantConfig.make(
        quant_dtype=quant_dtype,
        weight_dtype=weight_dtype,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        per_act_token_quant=False,
        per_out_ch_quant=False,
        block_shape=block_shape,
    )


def nvfp4_moe_quant_config(
    g1_alphas: torch.Tensor,
    g2_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for mxfp4 activations and nvp4 weights.
    """
    return FusedMoEQuantConfig.make(
        "nvfp4",
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        per_act_token_quant=False,
        per_out_ch_quant=False,
        block_shape=None,
    )


def int4_w4a16_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    block_shape: list[int] | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for 16-bit float activations and int4 weights.
    Note: Activations are pre-quantized.
    """
    group_shape = GroupShape(*block_shape) if block_shape is not None else None
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(shape=group_shape),
        _a2=FusedMoEQuantDesc(shape=group_shape),
        _w1=FusedMoEQuantDesc("int4", group_shape, w1_scale, None, w1_zp),
        _w2=FusedMoEQuantDesc("int4", group_shape, w2_scale, None, w2_zp),
    )


def int8_w8a16_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None,
    w2_zp: torch.Tensor | None,
    block_shape: list[int] | None = None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for 16-bit float activations and int8 weights.
    Note: Activations are pre-quantized.
    """
    group_shape = GroupShape(*block_shape) if block_shape is not None else None
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(shape=group_shape),
        _a2=FusedMoEQuantDesc(shape=group_shape),
        _w1=FusedMoEQuantDesc(torch.int8, group_shape, w1_scale, None, w1_zp),
        _w2=FusedMoEQuantDesc(torch.int8, group_shape, w2_scale, None, w2_zp),
    )


def biased_moe_quant_config(
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> FusedMoEQuantConfig:
    """
    Construct a quant config for unquantized activations with biases.
    """
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc(bias=w1_bias),
        _w2=FusedMoEQuantDesc(bias=w2_bias),
    )


# A FusedMoEQuantConfig constant for an unquantized MoE op.
FUSED_MOE_UNQUANTIZED_CONFIG: FusedMoEQuantConfig = FusedMoEQuantConfig.make()


@dataclass
class FusedMoEParallelConfig:
    tp_size: int
    pcp_size: int
    dp_size: int
    ep_size: int
    tp_rank: int
    pcp_rank: int
    dp_rank: int
    ep_rank: int

    use_ep: bool  # whether to use EP or not
    all2all_backend: str  # all2all backend for MoE communication

    @property
    def use_all2all_kernels(self):
        return self.dp_size > 1 and self.use_ep

    @property
    def use_pplx_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "pplx"

    @property
    def use_deepep_ht_kernels(self):
        return (
            self.use_all2all_kernels
            and self.all2all_backend == "deepep_high_throughput"
        )

    @property
    def use_deepep_ll_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "deepep_low_latency"

    @staticmethod
    def flatten_tp_across_dp_and_pcp(
        tp_size: int, dp_size: int, dp_rank: int, pcp_size: int, pcp_rank: int
    ) -> tuple[int, int]:
        tp_rank = 0 if tp_size == 1 else get_tensor_model_parallel_rank()
        # There are actually dp_size * pcp_size * tp_size devices.
        # Update tp_size and tp_rank so we shard across all devices.
        flatten_tp_size = dp_size * pcp_size * tp_size
        flatten_tp_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank
        return flatten_tp_size, flatten_tp_rank

    @staticmethod
    def make(
        tp_size_: int,
        pcp_size_: int,
        dp_size_: int,
        vllm_parallel_config: ParallelConfig,
    ) -> "FusedMoEParallelConfig":
        """
        Determine MoE parallel configuration. Based on the input `tp_size_`,
        `dp_size_` and vllm's parallel config, determine what
        level's of parallelism to use in the fused moe layer.

        Args:
            tp_size_ (int): `tp_size` passed into the FusedMoE constructor.
            pcp_size_ (int): `pcp_size` passed into the FusedMoE constructor.
            dp_size_ (int): `dp_size` passed into the FusedMoE constructor.
            vllm_parallel_config (ParallelConfig): vLLM's parallel config
                object which contains the `enable_expert_parallel` flag.

        Examples:
            When there is no parallelism requested,
            i.e. `tp_size_` = `pcp_size_` = `dp_size_` = 1, we simply return the sizes
            unaltered and the ranks set to 0.

            Expert Parallelism is considered only when either `dp_size_`, `pcp_size_` or
            `tp_size_` is non trivial.

            Note that PCP serves the same function as DP here.

            When TP = 2, DP(PCP) = 1 and EP = False, the configuration on different
            devices:

            - device 0 : TP = {2, 0} DP = {1, 0} EP = {1, 0} //
                legend : {size, rank}
            - device 1 : TP = {2, 1} DP = {1, 0} EP = {1, 0}
            - Comment : Tensors are sharded across 2 devices.

            When TP = 1, DP(PCP) = 2 and EP = False, the configuration on different
                devices:

            - device 0 : TP = {2, 0} DP = {2, 0} EP = {1, 0}
            - device 1 : TP = {2, 1} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
                across 2 decvices.

            When TP = 2, DP(PCP) = 2 and EP = False, the configuration on different
                devices:

            - device 0: TP = {4, 0} DP = {2, 0} EP = {1, 0}
            - device 1: TP = {4, 1} DP = {2, 0} EP = {1, 0}
            - device 2: TP = {4, 2} DP = {2, 1} EP = {1, 0}
            - device 3: TP = {4, 3} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
                across 4 devices.

            When, TP = 2, DP(PCP) = 1 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {1, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {1, 0} EP = {2, 1}
            - Comment: The experts are split between the 2 devices.

            When, TP = 1, DP(PCP) = 2 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {2, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {2, 1} EP = {2, 1}
            - Comment: There are 2 engine instances and the experts are split
                between the 2 devices.

            When TP = 2, DP(PCP) = 2 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {2, 0} EP = {4, 0}
            - device 1: TP = {1, 0} DP = {2, 0} EP = {4, 1}
            - device 2: TP = {1, 0} DP = {2, 1} EP = {4, 2}
            - device 3: TP = {1, 0} DP = {2, 1} EP = {4, 3}
            - Comment: There are 2 engine instances and the experts are split
                between the 4 devices.
        """

        use_ep = (
            dp_size_ * pcp_size_ * tp_size_ > 1
            and vllm_parallel_config.enable_expert_parallel
        )

        dp_size = dp_size_
        dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
        pcp_size = pcp_size_
        pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
        tp_size, tp_rank = FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp(
            tp_size_, dp_size_, dp_rank, pcp_size_, pcp_rank
        )

        if not use_ep:
            return FusedMoEParallelConfig(
                tp_size=tp_size,
                tp_rank=tp_rank,
                pcp_size=pcp_size,
                pcp_rank=pcp_rank,
                dp_size=dp_size,
                dp_rank=dp_rank,
                ep_size=1,
                ep_rank=0,
                use_ep=False,
                all2all_backend=vllm_parallel_config.all2all_backend,
            )
        # DP + EP / TP + EP / DP + TP + EP
        assert use_ep
        # In EP, each device owns a set of experts fully. There is no tensor
        # parallel update tp_size, tp_rank, ep_size and ep_rank to reflect that.
        ep_size = tp_size
        ep_rank = tp_rank
        return FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=pcp_size,
            pcp_rank=pcp_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            use_ep=True,
            all2all_backend=vllm_parallel_config.all2all_backend,
        )


# Adapted from pplx-kernels tests/all_to_all_utils.py
@dataclass
class FusedMoEConfig:
    num_experts: int
    experts_per_token: int
    hidden_dim: int

    num_local_experts: int
    moe_parallel_config: FusedMoEParallelConfig

    # The activation type.
    in_dtype: torch.dtype

    max_num_tokens: int = envs.VLLM_MOE_DP_CHUNK_SIZE

    has_bias: bool = False

    is_act_and_mul: bool = True

    is_lora_enabled: bool = False

    def __post_init__(self):
        if self.dp_size > 1:
            logger.debug_once(
                "Using FusedMoEConfig::max_num_tokens=%d", self.max_num_tokens
            )

        assert self.max_num_tokens > 0

    @property
    def tp_size(self):
        return self.moe_parallel_config.tp_size

    @property
    def dp_size(self):
        return self.moe_parallel_config.dp_size

    @property
    def ep_size(self):
        return self.moe_parallel_config.ep_size

    @property
    def tp_rank(self):
        return self.moe_parallel_config.tp_rank

    @property
    def dp_rank(self):
        return self.moe_parallel_config.dp_rank

    @property
    def ep_rank(self):
        return self.moe_parallel_config.ep_rank

    @property
    def use_ep(self):
        return self.moe_parallel_config.use_ep

    @property
    def use_pplx_kernels(self):
        return self.moe_parallel_config.use_pplx_kernels

    @property
    def use_deepep_ht_kernels(self):
        return self.moe_parallel_config.use_deepep_ht_kernels

    @property
    def use_deepep_ll_kernels(self):
        return self.moe_parallel_config.use_deepep_ll_kernels

    @property
    def use_flashinfer_cutlass_kernels(self):
        """
        Whether to use FlashInfer cutlass kernels for NVFP4 MoE.
        """
        return (
            envs.VLLM_USE_FLASHINFER_MOE_FP4
            and has_flashinfer_cutlass_fused_moe()
            and envs.VLLM_FLASHINFER_MOE_BACKEND == "throughput"
        )


class LaserMode(Enum):
    TOP = "top"
    RANDOM = "random"
    P2C = "p2c"


@dataclass
class LaserConfig:
    """
    Configuration for the LASER routing algorithm.
    
    Args:
        epsilon_high (float): Threshold for the top-k mass. If the sum of top-k probabilities is greater than this, the distribution is considered "sharp" enough, and we skip LASER (fallback to standard Top-K).
        t_fix (float): Threshold factor for candidate selection. A generic expert is considered a candidate if its score >= t_fix * s(k), where s(k) is the kth baseline top-k score.
        max_candidates (int): Maximum number of candidates to consider per token.
        m_choices (int): Number of experts to subsample.
        load_decay (float): Decay of the cross-step load EMA (see
            load_ema_weight). The EMA is updated once per routing call from
            the finalized assignments and frozen while a batch routes, so
            it stays batch-preserving. Rank-local on DeepEP-style paths
            (each rank observes its own tokens).
        mode (LaserMode): The LASER mode to use, either TOP or RANDOM.
        log_metrics (bool): Whether to compute and log LASER metrics.
            NOTE: disables the comm-only single-launch CUDA fast path, so
            it changes the code path being measured. For monitoring runs
            that must stay on the production path use log_routing_stats.
        log_routing_stats (bool): Compute lightweight per-step routing
            statistics (per-expert load imbalance, per-EP-rank assignment
            counts, remote-assignment fraction, mean per-token EP-rank
            fan-out) from the FINAL topk_ids into persistent device
            buffers (laser_stats_*). Pure tensor ops: CUDA-graph-safe and
            does NOT disable the single-launch fast path, unlike
            log_metrics. The buffers are sampled between engine steps by
            the laser stats logger (additional_config["laser_stats_log"]).
        load_scale_factor (float): A large constant used to construct the sort key to ensure load balancing takes precedence over score.
        enable_locality (bool | None): Whether to add a comm-locality
            penalty when all-to-all expert parallel kernels are active.
            None (default) resolves automatically: on when comm_cost_only
            is set, off otherwise. An explicit false always wins — with
            comm_cost_only + load_ema_weight this gives pure EMA load
            balancing with no comm term (and no chunking).
        locality_bias (float): Remote-expert penalty in units of one expected
            routed-token load step when locality is enabled.
        minimize_fanout (bool): When locality is active, make final top-k
            selection incremental. The first expert uses the normal
            communication score; each later slot charges one additional
            locality-cost unit if it opens a new remote destination rank.
            Local experts and experts on a remote rank already selected for
            that token pay no fan-out charge. This reduces all-to-all peer
            fan-out without expanding the accuracy-bounded candidate pool.
            Enabled by default for communication-aware routing, including
            comm_cost_only and normal post_balance. It never applies to
            post_balance_only, whose first stage remains plain top-k.
        comm_cost_only (bool): Drop the dynamic within-batch load term and
            route the whole batch in a single kernel launch (no chunking;
            CUDA-graph-friendly fast path). Despite the name this is the
            switch for ALL batch-preserving-only routing: combine with
            load_ema_weight for cross-step EMA load balancing, and with
            enable_locality: false to run pure EMA load with no comm term.
        t_fix_reference (str): Which baseline score anchors the candidate
            threshold: "top1" (legacy, threshold = t_fix * s(1)) or "topk"
            (threshold = t_fix * s(k), a per-slot regret bound relative to
            the weakest baseline expert a candidate can displace). The two
            parameterizations are NOT comparable at the same t_fix value.
        load_granularity (str): Unit at which the dynamic load term is
            measured. "ep_rank" (default) sums the per-expert counts over
            each EP rank's local experts and charges every expert its owner
            rank's total — the compute straggler that sets step time is the
            slowest EP rank, not the hottest expert. "expert" is the legacy
            per-expert count. Behaves as "expert" when ep_size == 1 (rank
            totals would be constant across experts and carry no signal).
        comm_cost_profile (str): Path to a comm-cost profile JSON produced by
            experiments/kernel_optimization/profile_comm_cost.py. Its ordinal
            tiers replace the binary local/remote locality cost. With
            comm_cost_continuous the profile's measured pairwise p2p costs
            (metadata.pairwise_us_per_mb) are used instead: each rank takes
            its row of the normalized round-trip cost matrix, so per-expert
            comm costs reflect the real link asymmetries rather than 3
            tiers. Falls back to the tier magnitudes derived from
            metadata.measured_us_per_mb when the matrix is absent or was
            profiled at a different world size.
        comm_cost_tiers (dict): Inline cost tiers, e.g.
            {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0}. Takes
            precedence over comm_cost_profile. When neither is set,
            ordinal mode uses the binary local(0)/remote(1) cost; in
            continuous mode the automatically detected rank->node map is
            consulted first — a multi-node EP group gets default
            magnitudes local 0 / intra_node 0.5 / inter_node 1.0, a
            single-node group keeps binary (which is exact there).
            Ordinal mode requires tier gaps of 0 or >= 1; with
            comm_cost_continuous any non-decreasing non-negative values
            are accepted.
        comm_cost_continuous (bool): Rank candidates by an integrated
            SYSTEM cost built only from batch-preserving metrics — values
            computable per token at batch start, independent of other
            tokens' routing decisions in the same batch:

                raw_cost_e = comm_cost_e + load_ema_weight * ema_term_e

            The raw cost is quantized to buckets of cost_quantum and made
            lexicographically dominant in the sort key; the gating score
            never trades against system cost (accuracy is guaranteed by
            the stage-1 candidate pool) and only breaks ties within a
            cost bucket. The dynamic within-batch load term is NOT part
            of this blend — it depends on preceding routing decisions and
            keeps its own separate, dominant scale when enabled.
        load_ema_only (bool): Pure EMA load balancing as a single flag:
            routes each batch in one kernel launch (no chunking, no
            dynamic within-batch load), drops the comm term entirely, and
            balances load only through the cross-step EMA. Equivalent to
            comm_cost_only + enable_locality: false + a positive
            load_ema_weight (which defaults to 1.0 under this flag).
            Incompatible with enable_locality: true and with
            comm_cost_tiers/comm_cost_profile — those describe a comm
            term this mode does not have.
        load_ema_weight (float): Weight of the cross-step load-EMA
            congestion term inside the integrated cost, in units of the
            (normalized, max 1.0) comm cost. 0 disables the term (except
            under load_ema_only, where it defaults to 1.0). The EMA
            tracks realized expert popularity across steps (decay =
            load_decay), is frozen during each batch, and is aggregated to
            EP-rank totals when load_granularity is "ep_rank". Setting it
            > 0 implies comm_cost_continuous.
        cost_quantum (float): Bucket width for quantizing the integrated
            cost. Cost differences below this are considered equal and
            resolved by the gating score; differences above it always win
            regardless of score. Default 1/16.
        post_balance (bool): Enable the post-balancing stage. After the
            normal assignment (comm-only or any other LASER mode) is
            finalized, a hard rebalance runs inside the same CUDA op: every
            EP rank whose token load exceeds capacity =
            ceil(post_balance_capacity_factor * mean_rank_load) attempts to
            shed excess slots. Each token considers its weaker slots first;
            successful redirects reserve live destination capacity and choose
            the best eligible expert in the token's configured LASER pool.
            It is rank-local and intentionally nondeterministic under equal
            reservations (no cross-rank sync). Candidate starvation can leave
            a heavy rank above capacity. Only takes effect on the single-launch
            comm-only CUDA fast path and when ep_size > 1; a no-op otherwise.
        post_balance_capacity_factor (float): Capacity multiple of the mean
            per-rank load above which a rank is "too heavy" and sheds excess.
            Must be >= 1.0 (a value below the mean cannot be satisfied by the
            water-fill). Default 1.0, i.e. shed until every rank is at the
            mean. Floored to LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS when the
            stage sees exactly two EP ranks, where a tight capacity makes
            placement degenerate (see that constant). Measured against the previous 1.1 default on
            deepseek-humaneval (8 EP ranks, m22): rank imbalance 1.1016 ->
            1.0000 and rank MV 0.1016 -> ~0, for the same routing cost
            (+1.222 vs +1.224 ms/step -- the stage's cost is dominated by
            rebuilding candidate pools, which happens regardless of how many
            slots actually move) and no measurable accuracy change (MMLU
            -0.0006 vs -0.0005 vs vanilla). Raise it toward 1.1 to displace
            fewer tokens off their top-scoring expert.
        post_balance_only (bool): "Plain top-k assignment, then balance" as
            a single flag. Routes each batch in one comm-only launch with a
            plain top-k first-stage assignment (no comm/locality term, no
            load-EMA reordering), then post-balancing may redirect mover
            slots within the configured LASER candidate subset
            (max_candidates/m_choices/t_fix). Implies comm_cost_only and
            post_balance. m_choices affects the post-balance move pool, not
            the first-stage assignment. Incompatible with enable_locality: true,
            comm_cost_tiers/comm_cost_profile, comm_cost_continuous,
            load_ema_weight > 0, and load_ema_only (all describe an
            assignment this mode deliberately does not use). A no-op unless
            ep_size > 1.
        comm_tail_only (bool): "LASER comm-tail" as a single flag: comm-aware
            routing that only reroutes the TAIL of top-k. Implies
            comm_cost_only, enable_locality and locality_stratified_pool, and
            defaults freeze_top_slots to round(0.75 * top_k) so the strongest
            slots keep native routing. Where plain LASER comm lets any slot move
            and therefore needs a tight t_fix, comm-tail pins the slots whose
            reassignment costs the most score mass and spends the freed budget
            on a much wider candidate pool, which is where the locality
            headroom is. Pair it with t_fix around 0.02-0.05; above ~0.15 the
            pool is too narrow for locality to have anything to choose from and
            the inter-node reduction collapses toward plain top-k. Set
            freeze_top_slots explicitly to override the 0.75 default. A no-op
            unless ep_size > 1.
        freeze_top_slots (int): Pin the leading j top-k slots to native
            routing; only slots j..top_k-1 may be redirected. One t_fix
            charges a swap of the strongest expert the same as a swap of the
            weakest even though their accuracy costs differ by an order of
            magnitude, so a single threshold has to stay tight for everyone.
            Freezing bounds the loss explicitly ("the top j experts are never
            touched") and lets t_fix be loosened for the remaining slots,
            which is where the locality headroom is.
        locality_stratified_pool (bool): Bias the C-to-M subsample toward
            experts on the token's own node (its own rank when no node map is
            configured), keeping the baseline top-k anchored. Every candidate
            in C already cleared t_fix, so which of them survive the M-cut is
            free accuracy-wise; the default uniform noise discards locality
            information for nothing. Inert while the qualified pool is
            narrower than m_choices, so it pairs with a loosened t_fix.
        comm_virtual_ranks (int): Compute locality costs against a virtual
            EP-rank partition of this size instead of the physical one
            (0/1 = off). The locality analogue of VLLM_LASER_PB_VIRTUAL_RANKS.
            At ep_size 2 a token already finds half the experts local, so
            comm-aware routing barely deviates from top-k and an accuracy
            measurement there says nothing about a 32-rank deployment, where a
            node owns a small slice of the experts and routing must swap much
            harder. Only the locality cost and the token owner map change;
            physical dispatch, remote-fraction accounting and post-balancing
            are untouched, so this reproduces which experts get CHOSEN without
            pretending to measure a real all-to-all.
        comm_virtual_gpus_per_node (int): GPUs per node inside the virtual
            partition, so comm_virtual_ranks / this = node count. Must divide
            comm_virtual_ranks. Only meaningful with comm_cost_tiers.
    """
    epsilon_high: float = 0.7
    t_fix: float = 0.3
    max_candidates: int = 4
    m_choices: int = 3
    chunk_size: int = 128
    load_decay: float = 0.9
    mode: LaserMode = LaserMode.TOP
    log_metrics: bool = False
    log_routing_stats: bool = False
    load_scale_factor: float = 1e6
    noise_multiplier: float = 0.0
    enable_locality: Optional[bool] = None
    locality_bias: float = 5.0
    minimize_fanout: bool = True
    comm_cost_only: bool = False
    t_fix_reference: str = "top1"
    load_granularity: str = "ep_rank"
    comm_cost_profile: Optional[str] = None
    comm_cost_tiers: Optional[dict] = None
    comm_cost_continuous: bool = False
    load_ema_only: bool = False
    load_ema_weight: float = 0.0
    cost_quantum: float = 0.0625
    post_balance: bool = False
    post_balance_capacity_factor: float = 1.0
    post_balance_only: bool = False
    comm_tail_only: bool = False
    freeze_top_slots: int = 0
    locality_stratified_pool: bool = False
    # Replace the random C-to-M subsample key with a probability-ordered
    # positional key: inside a pool class the cut keeps the strongest experts
    # and routing becomes bit-reproducible given the logits (removes the
    # run-to-run rank-work skew the random cut can produce). Requires
    # non-random mode; accuracy-gated like any pool-rule change.
    deterministic_pool_cut: bool = False
    # Post-balance destination policy: prefer the highest-prob pool candidate
    # among ranks with room instead of the least-loaded rank (any under-cap
    # destination satisfies the capacity contract). Experimental; gate on
    # validate_kernel_vs_replay like every placement change.
    post_balance_accuracy_first: bool = False
    comm_virtual_ranks: int = 0
    comm_virtual_gpus_per_node: int = 1

    def __post_init__(self):
        if self.freeze_top_slots < 0:
            raise ValueError(
                f"freeze_top_slots must be >= 0, got {self.freeze_top_slots}"
            )
        if self.comm_virtual_ranks < 0:
            raise ValueError(
                "comm_virtual_ranks must be >= 0, got "
                f"{self.comm_virtual_ranks}"
            )
        if self.comm_virtual_gpus_per_node < 1:
            raise ValueError(
                "comm_virtual_gpus_per_node must be >= 1, got "
                f"{self.comm_virtual_gpus_per_node}"
            )
        if self.comm_virtual_ranks > 1 and (
            self.comm_virtual_ranks % self.comm_virtual_gpus_per_node
        ):
            raise ValueError(
                f"comm_virtual_ranks ({self.comm_virtual_ranks}) must be a "
                "multiple of comm_virtual_gpus_per_node "
                f"({self.comm_virtual_gpus_per_node})"
            )
        if self.comm_tail_only:
            if self.post_balance_only:
                raise ValueError(
                    "comm_tail_only and post_balance_only are mutually "
                    "exclusive routing modes; pick one"
                )
            if self.load_ema_only:
                raise ValueError(
                    "comm_tail_only routes on a comm term; load_ema_only "
                    "removes it — pick one"
                )
            if self.enable_locality is False:
                raise ValueError(
                    "comm_tail_only is comm-aware routing; it cannot be "
                    "combined with enable_locality: false"
                )
        self.__post_init_mode__()
        if self.deterministic_pool_cut and self.mode == LaserMode.RANDOM:
            raise ValueError(
                "deterministic_pool_cut orders the C-to-M cut by descending "
                "score, which random candidate selection does not have; "
                "disable one of them"
            )

    def __post_init_mode__(self):
        # additional_config arrives as JSON, so laser_configs carries mode as
        # a plain string ("random"). LaserMode is a value Enum, so an
        # un-coerced string never equals LaserMode.RANDOM and the mode would
        # silently stay TOP; coerce here where every construction path lands.
        if isinstance(self.mode, str):
            try:
                self.mode = LaserMode(self.mode.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown LASER mode {self.mode!r}; valid modes: "
                    f"{[m.value for m in LaserMode]}"
                ) from None


COMM_COST_TIER_NAMES = ("local", "intra_node", "inter_node")

# Fixed sort-key separation between comm-cost tiers/buckets. With gating scores
# in [0, 1] (softmax/sigmoid) and tier gaps of 0 or >= 1 (enforced below),
# score - LASER_COMM_TIER_SEPARATION * tier orders candidates exactly
# lexicographically: lower tier always wins; the gating score decides only
# within a tier, at full fp32 resolution. The separation must stay SMALL:
# fp32 keys near 1e6 have 0.0625 ulp, which quantizes within-tier score
# ordering into 1/16 buckets (ties then fall to the lowest expert index) and
# makes the fanout charge/restore roundtrip (key -= s; key += s) destroy the
# score outright ((0.3 - 1e6) + 1e6 == 0.3125). Near 8.0 the same roundtrip
# error is ~1e-7.
LASER_COMM_TIER_SEPARATION = 8.0

# Minimum post-balance capacity factor when the stage sees exactly two EP
# ranks. At two ranks a tight capacity is degenerate: load_src + load_dst = n
# and cap = ceil(factor * n / 2), so the destination's room minus the source's
# excess is exactly (factor - 1) * n slots -- zero at factor 1.0. Supply then
# equals demand identically, every unit of room is contested, and the losers
# hit the retry path in laserPostBalancePlace, which filters candidates by
# rr != src: with only two ranks there is no "different rank" for the rescan
# to try, so each lost claim burns an O(m_choices^2) pool scan and places
# nothing. Three or more ranks do not degenerate -- a token's pool spans
# several under-cap destinations, so the retry does real work -- which is why
# the 1.0 default stands at EP >= 4 and is floored only here.
LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS = 1.1


def normalize_comm_cost_tiers(
    tiers,
    origin: str,
    *,
    continuous: bool = False,
) -> dict[str, float]:
    """Validate a tier table (from a profile file or inline config).

    Ordinal mode (default): tiers must be non-decreasing local <=
    intra_node <= inter_node with gaps of 0 or >= 1; measured
    latencies/bandwidths live in profile metadata, not in the tiers (see
    LaserRoutingMixin's lexicographic-safety invariant).

    Continuous mode: tiers are relative cost magnitudes entering the
    quantized integrated system cost, so the ordinal gap rule is dropped
    — any non-negative, non-decreasing values are valid.
    """
    if not isinstance(tiers, dict) or "local" not in tiers:
        raise ValueError(f"comm-cost tiers from {origin} lack 'local'")
    unknown = set(tiers) - set(COMM_COST_TIER_NAMES)
    if unknown:
        raise ValueError(
            f"comm-cost tiers from {origin} have unknown names "
            f"{sorted(unknown)}; valid: {COMM_COST_TIER_NAMES}"
        )
    tiers = {name: float(value) for name, value in tiers.items()}
    if any(value < 0.0 for value in tiers.values()):
        raise ValueError(
            f"comm-cost tiers from {origin} must be non-negative, "
            f"got {tiers}"
        )
    ordered = [
        tiers[name] for name in COMM_COST_TIER_NAMES if name in tiers
    ]
    if any(a > b for a, b in zip(ordered, ordered[1:])):
        raise ValueError(
            f"comm-cost tiers from {origin} must be non-decreasing in "
            f"{COMM_COST_TIER_NAMES} order, got {tiers}"
        )
    if continuous:
        return tiers
    # Gaps of 0 (merged tiers) or >= 1 keep tier separation strictly larger
    # than the [0, 1] gating-score range under LASER_COMM_TIER_SEPARATION.
    if any(0.0 < b - a < 1.0 for a, b in zip(ordered, ordered[1:])):
        raise ValueError(
            f"comm-cost tier gaps from {origin} must be 0 or >= 1 "
            f"(ordinal tiers), got {tiers}"
        )
    return tiers


def _continuous_tiers_from_profile_metadata(
    profile: dict,
    path: str,
) -> dict[str, float]:
    """Relative continuous costs from a profile's measured magnitudes,
    normalized so the most expensive tier is 1.0. Local stays 0: a token
    routed to a local expert never enters dispatch/combine, so its
    marginal comm cost is ~zero regardless of the measured local copy
    bandwidth."""
    metadata = profile.get("metadata")
    measured = (
        metadata.get("measured_us_per_mb")
        if isinstance(metadata, dict)
        else None
    )
    if not isinstance(measured, dict):
        raise ValueError(
            f"comm-cost profile {path} lacks metadata.measured_us_per_mb; "
            "re-run profile_comm_cost.py or provide inline comm_cost_tiers "
            "for continuous mode"
        )
    intra = measured.get("intra_node")
    inter = measured.get("inter_node")
    tiers: dict[str, float] = {"local": 0.0}
    if inter:
        tiers["inter_node"] = 1.0
        if intra:
            tiers["intra_node"] = min(max(float(intra) / float(inter), 0.0), 1.0)
    elif intra:
        tiers["intra_node"] = 1.0
    else:
        raise ValueError(
            f"comm-cost profile {path} has no remote measurements in "
            "metadata.measured_us_per_mb; continuous mode needs at least "
            "one of intra_node/inter_node"
        )
    return tiers


def _read_comm_cost_profile(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        profile = json.load(f)
    if profile.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported comm-cost profile schema in {path}: "
            f"{profile.get('schema_version')!r}"
        )
    return profile


@functools.lru_cache(maxsize=8)
def load_comm_cost_profile(
    path: str,
    continuous: bool = False,
) -> dict[str, float]:
    """Load the tier table of a comm-cost profile JSON (produced by
    experiments/kernel_optimization/profile_comm_cost.py). Cached so the
    ~num_layers LaserConfig instances sharing one profile parse it once.

    Ordinal mode returns the profile's `tiers`; continuous mode derives
    relative magnitudes from `metadata.measured_us_per_mb` instead.

    The path must be readable on EVERY EP rank (use a shared filesystem):
    a rank that fails here diverges before the node-topology collectives
    in _laser_lookup_rank_node_ids and can hang the remaining ranks."""
    profile = _read_comm_cost_profile(path)
    if continuous:
        tiers = _continuous_tiers_from_profile_metadata(profile, path)
    else:
        tiers = profile.get("tiers")
    return normalize_comm_cost_tiers(tiers, path, continuous=continuous)


@functools.lru_cache(maxsize=8)
def load_comm_cost_pair_matrix(path: str) -> tuple[tuple[float, ...], ...] | None:
    """Normalized round-trip rank-pair cost matrix from a comm-cost
    profile's measured pairwise p2p costs (metadata.pairwise_us_per_mb).

    matrix[src][dst] = us/MB(src->dst) + us/MB(dst->src) at the largest
    measured message size (bandwidth regime; dispatch plus combine both
    cross the link), normalized so the most expensive pair costs 1.0.
    The diagonal is 0: a token routed to a local expert never enters
    dispatch/combine. Returns None when the profile carries no pairwise
    data. The matrix is indexed by the profiling run's ranks, so it is
    only valid when the serving EP size (and host/GPU order) matches the
    profiling world size — callers must check len(matrix) == ep_size."""
    profile = _read_comm_cost_profile(path)
    metadata = profile.get("metadata") or {}
    pair_costs = metadata.get("pairwise_us_per_mb")
    world_size = metadata.get("world_size")
    if not isinstance(pair_costs, dict) or not world_size:
        return None
    n = int(world_size)
    one_way = [[0.0] * n for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for pair, per_size in pair_costs.items():
        src_str, dst_str = pair.split("->")
        src, dst = int(src_str), int(dst_str)
        largest = max(per_size, key=float)
        one_way[src][dst] = float(per_size[largest])
        seen.add((src, dst))
    missing = [
        f"{s}->{d}"
        for s in range(n)
        for d in range(n)
        if s != d and (s, d) not in seen
    ]
    if missing:
        raise ValueError(
            f"comm-cost profile {path} pairwise data is missing rank "
            f"pairs {missing}"
        )
    matrix = [
        [one_way[s][d] + one_way[d][s] for d in range(n)] for s in range(n)
    ]
    peak = max(max(row) for row in matrix)
    if peak <= 0.0:
        return None
    return tuple(
        tuple(value / peak for value in row) for row in matrix
    )
