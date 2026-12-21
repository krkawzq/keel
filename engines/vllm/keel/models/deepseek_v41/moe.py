# SPDX-License-Identifier: Apache-2.0
"""FP8/MXFP4 MoE layer for Keel DeepSeek V4.1 (single canonical weight copy, TP expert sharding).

Combines vLLM's Humming/Marlin routed experts with Keel's SM90a fused router
(``moe_router_topk``), side-stream overlapped zero-redundancy small-T shared expert
(``moe_shared_mlp_small_t``), and deterministic combine (``moe_combine_add``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.utils.math_utils import cdiv

from . import ops
from .config import DeepSeekV41Config

_VALID_MOE_BACKENDS = ("humming", "native_fp4", "auto")
_FP4_MAX_CHUNK_ROWS = 8192

_DEFAULT_SHARED_STREAMS: dict[int, torch.cuda.Stream] = {}
_FUSED_FP4_OPS_CHECKED = False
_OP_FP4_ROUTER_PREP: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_OP_FP4_ROUTED_PREPPED: Callable[..., torch.Tensor] | None = None
_OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT = False
_OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16 = False
_OP_FP4_ROUTED_NATIVE: Callable[..., torch.Tensor] | None = None
_OP_FP4_ROUTED_SUPPORTS_PREQUANT = False
_OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS = False
_OP_SHARED_MLP_PREQUANT_K128: Callable[..., torch.Tensor] | None = None
_OP_ROUTER_TOPK_FP8: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None


def _get_default_shared_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _DEFAULT_SHARED_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _DEFAULT_SHARED_STREAMS[dev_idx] = stream
    return stream


def _resolve_fused_fp4_ops() -> tuple[
    Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
    Callable[..., torch.Tensor] | None,
]:
    global _FUSED_FP4_OPS_CHECKED
    global _OP_FP4_ROUTER_PREP
    global _OP_FP4_ROUTED_PREPPED
    global _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT
    global _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16
    global _OP_FP4_ROUTED_NATIVE
    global _OP_FP4_ROUTED_SUPPORTS_PREQUANT
    global _OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS
    global _OP_SHARED_MLP_PREQUANT_K128
    global _OP_ROUTER_TOPK_FP8
    if not _FUSED_FP4_OPS_CHECKED:
        if ops.has_native_fp4_moe():
            ns = getattr(torch.ops, "keel_deepseek_v41", None)
            if (
                ns is not None
                and hasattr(ns, "moe_fp4_router_prep")
                and hasattr(ns, "moe_fp4_routed_prepped")
            ):
                _OP_FP4_ROUTER_PREP = ns.moe_fp4_router_prep
                _OP_FP4_ROUTED_PREPPED = ns.moe_fp4_routed_prepped
                try:
                    rp_ov = getattr(_OP_FP4_ROUTER_PREP, "default", _OP_FP4_ROUTER_PREP)
                    rp_names = {arg.name for arg in rp_ov._schema.arguments}  # type: ignore[attr-defined]
                    _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT = (
                        {"bias_vl", "image_mask", "prequant_x_fp8", "prequant_x_scale"}
                        <= rp_names
                    )
                except Exception:
                    _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT = False
                try:
                    rd_ov = getattr(_OP_FP4_ROUTED_PREPPED, "default", _OP_FP4_ROUTED_PREPPED)
                    rd_names = {arg.name for arg in rd_ov._schema.arguments}  # type: ignore[attr-defined]
                    _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16 = (
                        {"prequant_x_fp8", "prequant_x_scale", "bf16_slots"} <= rd_names
                    )
                except Exception:
                    _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16 = False
            if ns is not None and hasattr(ns, "moe_fp4_routed"):
                _OP_FP4_ROUTED_NATIVE = ns.moe_fp4_routed
                try:
                    overload = getattr(_OP_FP4_ROUTED_NATIVE, "default", _OP_FP4_ROUTED_NATIVE)
                    schema = overload._schema  # type: ignore[attr-defined]
                    _OP_FP4_ROUTED_SUPPORTS_PREQUANT = any(
                        arg.name == "prequant_x_fp8" for arg in schema.arguments
                    )
                    _OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS = any(
                        arg.name == "bf16_slots" for arg in schema.arguments
                    )
                except Exception:
                    _OP_FP4_ROUTED_SUPPORTS_PREQUANT = False
                    _OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS = False
            if ns is not None and hasattr(ns, "moe_shared_mlp_prequant_k128"):
                _OP_SHARED_MLP_PREQUANT_K128 = ns.moe_shared_mlp_prequant_k128
            if ns is not None and hasattr(ns, "moe_router_topk_fp8"):
                _OP_ROUTER_TOPK_FP8 = ns.moe_router_topk_fp8
        _FUSED_FP4_OPS_CHECKED = True
    return _OP_FP4_ROUTER_PREP, _OP_FP4_ROUTED_PREPPED


def has_native_moe_router_topk_fp8() -> bool:
    _resolve_fused_fp4_ops()
    return _OP_ROUTER_TOPK_FP8 is not None


def _use_high_t(
    rows: int, tp_size: int, is_draft: bool, use_fp8: bool
) -> bool:
    """Match select_fp4_high_t_bm before choosing the activation and slot layout."""
    if rows < 16:
        return False
    tile = os.environ.get("KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM") or os.environ.get(
        "KEEL_DEEPSEEK_V41_HIGHT_BM"
    )
    if tile == "0":
        return False
    if tile in ("64", "80", "128", "160"):
        return True
    if not use_fp8:
        return rows >= (1280 if is_draft else 1792)
    if tile in ("16", "24", "32", "40", "48", "82", "84", "164", "824", "864"):
        return True
    if is_draft:
        return rows > 256
    limit = int(os.environ.get("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T") or "256")
    last = max(15, min(320, limit))
    return rows > (max(191, last) if tp_size == 8 else last)


def can_skip_router_bf16(
    *, uncombined: bool, rows: int, tp_size: int, is_draft: bool
) -> bool:
    """Only the uncombined router and prequantized experts can both omit BF16."""
    return (
        uncombined
        and os.environ.get("KEEL_DEEPSEEK_V41_ROUTER_FP8", "0") not in ("", "0")
        and os.environ.get("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "0") in ("", "0")
        and (os.environ.get("KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8")
             or os.environ.get("KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8", "1")) == "1"
        # The G8 experts quantize BF16 input in 32-wide blocks even when
        # the router itself can consume a prequantized per-token input.
        and 160 <= rows <= 768
        and _use_high_t(rows, tp_size, is_draft, use_fp8=True)
        and has_native_moe_router_topk_fp8()
        and _OP_FP4_ROUTED_SUPPORTS_PREQUANT
    )


class _DisabledMoEQuantMethod:
    """No-op quant method installed after B1 load-time packing frees raw Humming weights."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None


def resolve_moe_expert_backend(
    requested: str | None,
    *,
    cfg: DeepSeekV41Config,
    tp_size: int,
    n_routed_experts: int,
) -> str:
    """Resolve routed-expert backend ('native_fp4' | 'humming').

    Both ``native_fp4`` (the default) and ``auto`` fall back to ``humming``
    when the native kernels are unavailable or the shape is unsupported.
    """
    raw = (
        requested
        if requested is not None
        else os.environ.get("KEEL_DEEPSEEK_V41_MOE_BACKEND", "native_fp4")
    )
    mode = raw.strip().lower()
    if mode not in _VALID_MOE_BACKENDS:
        raise ValueError(
            f"Unsupported moe_expert_backend={raw!r}; expected one of {_VALID_MOE_BACKENDS}"
        )

    can_native_fp4 = (
        cfg.expert_dtype == "fp4"
        and cfg.hidden_size == ops.HIDDEN_SIZE
        and cfg.moe_intermediate_size == 2304
        and n_routed_experts in (384, 128)
        and tp_size in (4, 8)
        and ops.has_native_fp4_moe()
    )
    if mode == "humming":
        return "humming"
    return "native_fp4" if can_native_fp4 else "humming"


def _linear_fp8_scale_tensor(layer: nn.Module) -> torch.Tensor | None:
    if hasattr(layer, "weight_scale") and isinstance(layer.weight_scale, torch.Tensor):
        return layer.weight_scale
    if hasattr(layer, "weight_scale_inv") and isinstance(layer.weight_scale_inv, torch.Tensor):
        return layer.weight_scale_inv
    return None


class KeelNativeSm90Router(FusedMoERouter):
    """Fused SM90a MoE router invoking ``ops.moe_router_topk`` directly on ``hidden_states``."""

    def __init__(
        self,
        *,
        gate: GateLinear,
        top_k: int,
        renormalize: bool,
        routed_scaling_factor: float,
        scoring_func: str,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.top_k = int(top_k)
        self.renormalize = bool(renormalize)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.scoring_func = str(scoring_func)
        self._capture_fn: Callable[[torch.Tensor], None] | None = None

    def set_capture_fn(
        self,
        capture_fn: Callable[[torch.Tensor], None] | None,
    ) -> None:
        self._capture_fn = capture_fn

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.DeepSeekV3

    @property
    def supports_monolithic_kernels(self) -> bool:
        return False

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (router_logits, input_ids)
        img_mask = getattr(self, "_active_image_mask", None)
        bvl = (
            self.gate.bias_vl
            if (
                img_mask is not None
                and getattr(self.gate, "bias_vl", None) is not None
                and getattr(self.gate, "_bias_vl_loaded", False)
            )
            else None
        )
        topk_weights, topk_ids = ops.moe_router_topk(
            hidden_states,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            top_k=self.top_k,
            renormalize=self.renormalize,
            routed_scaling_factor=self.routed_scaling_factor,
            scoring_func=self.scoring_func,
            bias_vl=bvl,
            image_mask=img_mask if bvl is not None else None,
        )
        if topk_indices_dtype is not None and topk_ids.dtype != topk_indices_dtype:
            topk_ids = topk_ids.to(topk_indices_dtype)
        return topk_weights, topk_ids


class KeelSharedMLP(nn.Module):
    """FP8 block-quantized shared expert MLP with TP intermediate sharding."""

    # Contiguous native thresholds validated against the fallback paths (no T=9..64 hole):
    # - Against BF16 cuBLAS 3-op fallback: native SM90a TC wins across 1..256.
    # - Against FP8 3-op fallback: native SM90a TC wins across 1..512.
    BF16_FALLBACK_MAX_T = 256
    FP8_FALLBACK_MAX_T = 512

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float | None,
        quant_config: QuantizationConfig,
        *,
        reduce_results: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
        tp_size = get_tensor_model_parallel_world_size()
        block_size = getattr(quant_config, "weight_block_size", None)
        if block_size is not None:
            n_local = cdiv(intermediate_size // block_size[0], tp_size)
            intermediate_size = n_local * block_size[0] * tp_size
        self.intermediate_local = intermediate_size // tp_size

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = (
            SiluAndMulWithClamp(swiglu_limit) if swiglu_limit is not None else SiluAndMul()
        )
        self._cached_s32_ptrs: tuple[int, int] | None = None
        self._cached_s32: tuple[torch.Tensor, torch.Tensor] | None = None
        self._small_t_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._prealign_k128 = os.environ.get("KEEL_DEEPSEEK_V41_PREALIGN_K128", "1") != "0"
        self._drop_bf16_weights = (
            os.environ.get("KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS", "1") != "0"
            and self._prealign_k128
        )
        self._prealigned_k128 = False

    @staticmethod
    def _drop_linear_bf16_weight(layer: nn.Module) -> int:
        """Release redundant linear weight/scale tensors and skip load-time BF16 dequant."""
        freed = 0
        for attr in ("weight", "weight_scale", "weight_scale_inv"):
            t = getattr(layer, attr, None)
            if isinstance(t, torch.Tensor):
                freed += int(t.numel() * t.element_size())
                if attr in layer._parameters:
                    layer._parameters[attr] = None
                elif attr in layer._buffers:
                    layer._buffers[attr] = None
                else:
                    setattr(layer, attr, None)
        if hasattr(layer, "quant_method"):
            layer.quant_method = None
        return freed

    @staticmethod
    def _collapse_block32_scale(
        scale: torch.Tensor,
        rows: int,
        cols: int,
    ) -> torch.Tensor | None:
        """Return ``[rows // 32, cols // 32]`` scale for ``moe_shared_mlp_small_t``.

        Handles both native ``[rows // 32, cols // 32]`` scales and
        ``ModelOptLinearMethod``-expanded ``[rows, cols // 32]`` scales whose 32-row
        groups share a single block scale.
        """
        if scale.ndim != 2 or cols % 32 != 0 or rows % 32 != 0:
            return None
        scale_k = cols // 32
        if scale.shape[1] < scale_k:
            return None
        s = scale[:, :scale_k]
        if s.shape[0] == rows // 32:
            return s.contiguous()
        if s.shape[0] > rows // 32 and s.shape[0] < rows:
            return s[: rows // 32].contiguous()
        if s.shape[0] >= rows:
            s = s[:rows]
            raw = s.view(torch.uint8) if s.element_size() == 1 else s
            first = raw[::32]
            if bool((raw.view(rows // 32, 32, scale_k) == first.unsqueeze(1)).all().item()):
                return s[::32, :].contiguous()
        return None

    def snapshot_small_t_fp8_weights(self) -> None:
        """Clone canonical row-major FP8 weights/scales before load-time BF16 conversion."""
        gu_w = getattr(self.gate_up_proj, "weight", None)
        dn_w = getattr(self.down_proj, "weight", None)
        gu_s = _linear_fp8_scale_tensor(self.gate_up_proj)
        dn_s = _linear_fp8_scale_tensor(self.down_proj)
        if (
            gu_w is None
            or dn_w is None
            or gu_s is None
            or dn_s is None
            or gu_w.dtype != torch.float8_e4m3fn
            or dn_w.dtype != torch.float8_e4m3fn
            or gu_w.ndim != 2
            or dn_w.ndim != 2
            or gu_w.shape != (2 * self.intermediate_local, self.hidden_size)
            or dn_w.shape != (self.hidden_size, self.intermediate_local)
        ):
            self._small_t_fp8 = None
            return
        gu_s32 = self._collapse_block32_scale(gu_s, gu_w.shape[0], gu_w.shape[1])
        dn_s32 = self._collapse_block32_scale(dn_s, dn_w.shape[0], dn_w.shape[1])
        if gu_s32 is None or dn_s32 is None:
            self._small_t_fp8 = None
            self._prealigned_k128 = False
            return
        can_prealign = (
            self._prealign_k128
            and gu_w.is_cuda
            and dn_w.is_cuda
            and ops.has_native_attn_proj()
            and hasattr(torch.ops.keel_deepseek_v41, "attn_prealign_e8m0_k128")
            and (self.hidden_size % 512 == 0)
            and (self.intermediate_local % 32 == 0)
            and self.intermediate_local <= 4096
        )
        if can_prealign:
            gu_w_al, gu_s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(
                gu_w.detach().contiguous(), gu_s32.detach().contiguous()
            )
            dn_w_al, dn_s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(
                dn_w.detach().contiguous(), dn_s32.detach().contiguous()
            )
            self._small_t_fp8 = (gu_w_al, gu_s_al, dn_w_al, dn_s_al)
            self._prealigned_k128 = True
            if self._drop_bf16_weights:
                self._drop_linear_bf16_weight(self.gate_up_proj)
                self._drop_linear_bf16_weight(self.down_proj)
            return
        self._prealigned_k128 = False
        self._small_t_fp8 = (
            gu_w.detach().contiguous().clone(),
            gu_s32.detach().contiguous().clone(),
            dn_w.detach().contiguous().clone(),
            dn_s32.detach().contiguous().clone(),
        )

    def prepare_small_t_scales(self) -> None:
        """Materialize collapsed ``[N/32, K/32]`` scales once after weight loading."""
        gu_w = getattr(self.gate_up_proj, "weight", None)
        dn_w = getattr(self.down_proj, "weight", None)
        gu_s = _linear_fp8_scale_tensor(self.gate_up_proj)
        dn_s = _linear_fp8_scale_tensor(self.down_proj)
        if (
            gu_w is None
            or dn_w is None
            or gu_s is None
            or dn_s is None
            or gu_w.dtype != torch.float8_e4m3fn
            or dn_w.dtype != torch.float8_e4m3fn
            or gu_w.ndim != 2
            or dn_w.ndim != 2
            or gu_w.shape != (2 * self.intermediate_local, self.hidden_size)
            or dn_w.shape != (self.hidden_size, self.intermediate_local)
        ):
            self._cached_s32_ptrs = None
            self._cached_s32 = None
            return
        ptrs = (int(gu_s.data_ptr()), int(dn_s.data_ptr()))
        gu_s32 = self._collapse_block32_scale(gu_s, gu_w.shape[0], gu_w.shape[1])
        dn_s32 = self._collapse_block32_scale(dn_s, dn_w.shape[0], dn_w.shape[1])
        self._cached_s32_ptrs = ptrs
        self._cached_s32 = (gu_s32, dn_s32) if (gu_s32 is not None and dn_s32 is not None) else None

    def _is_bf16_fallback(self) -> bool:
        gu_w = getattr(self.gate_up_proj, "weight", None)
        return gu_w is not None and gu_w.dtype == torch.bfloat16

    def _is_native_token_count(self, num_tokens: int) -> bool:
        if num_tokens <= 0:
            return False
        if getattr(self, "_prealigned_k128", False):
            return True
        max_t = self.BF16_FALLBACK_MAX_T if self._is_bf16_fallback() else self.FP8_FALLBACK_MAX_T
        return num_tokens <= max_t

    def _resolve_native_small_t_scales(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or not self._is_native_token_count(x.shape[0])
            or x.shape[1] != self.hidden_size
        ):
            return None
        gu_w = getattr(self.gate_up_proj, "weight", None)
        dn_w = getattr(self.down_proj, "weight", None)
        gu_s = _linear_fp8_scale_tensor(self.gate_up_proj)
        dn_s = _linear_fp8_scale_tensor(self.down_proj)
        if (
            gu_w is None
            or dn_w is None
            or gu_s is None
            or dn_s is None
            or gu_w.dtype != torch.float8_e4m3fn
            or dn_w.dtype != torch.float8_e4m3fn
            or gu_w.ndim != 2
            or dn_w.ndim != 2
            or gu_w.shape != (2 * self.intermediate_local, self.hidden_size)
            or dn_w.shape != (self.hidden_size, self.intermediate_local)
        ):
            return None
        ptrs = (int(gu_s.data_ptr()), int(dn_s.data_ptr()))
        if self._cached_s32_ptrs != ptrs:
            if torch.cuda.is_current_stream_capturing():
                if (
                    gu_s.ndim == 2
                    and dn_s.ndim == 2
                    and gu_s.shape == (gu_w.shape[0] // 32, gu_w.shape[1] // 32)
                    and dn_s.shape == (dn_w.shape[0] // 32, dn_w.shape[1] // 32)
                ):
                    return gu_s, dn_s
                return None
            self.prepare_small_t_scales()
        return self._cached_s32

    def _resolve_native_small_t_weights(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or not self._is_native_token_count(x.shape[0])
            or x.shape[1] != self.hidden_size
        ):
            return None
        if self._small_t_fp8 is not None:
            return self._small_t_fp8
        scales = self._resolve_native_small_t_scales(x)
        if scales is None:
            return None
        return (
            self.gate_up_proj.weight,
            scales[0],
            self.down_proj.weight,
            scales[1],
        )

    def can_use_prequant_k128(self, num_tokens: int) -> bool:
        min_t = 33 if self.intermediate_local > 384 else 65
        return bool(
            num_tokens >= min_t
            and getattr(self, "_prealigned_k128", False)
            and self._small_t_fp8 is not None
            and (self.hidden_size % 256 == 0)
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        packed = self._resolve_native_small_t_weights(x)
        if packed is not None:
            gu_w, gu_s, dn_w, dn_s = packed
            if prequant_fp8 is not None and self.can_use_prequant_k128(int(x.shape[0])):
                _resolve_fused_fp4_ops()
                if _OP_SHARED_MLP_PREQUANT_K128 is not None:
                    return _OP_SHARED_MLP_PREQUANT_K128(
                        prequant_fp8[0],
                        prequant_fp8[1],
                        gu_w,
                        gu_s,
                        dn_w,
                        dn_s,
                        self.swiglu_limit,
                        None,
                        False,
                    )
            return ops.moe_shared_mlp_small_t(
                x,
                gu_w,
                gu_s,
                dn_w,
                dn_s,
                swiglu_limit=self.swiglu_limit,
            )
        gate_up, _ = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(gate_up))[0]


class KeelDeepSeekV41MoE(nn.Module):
    """FP8/MXFP4 DeepSeek V4.1 MoE block (main 384/top-6 or draft 128/top-3).

    Supports dual routed-expert backends via ``moe_expert_backend``
    (``"native_fp4"`` | ``"humming"`` | ``"auto"``). The native FP4 backend
    packs B1 weights at load time and dispatches across SM90a low-latency,
    mid-T W4A8, and high-T B1->FP8 WGMMA kernels with canonical slot combine.
    """

    # Side-stream overlap thresholds (no regression on large T):
    # - native_fp4 Main (E=384): overlap wins for T<=64; serial wins for T>=128.
    # - native_fp4 Draft (E=128): overlap wins across T<=128.
    # - Humming TP4: overlap wins for T<=128; serial avoids T=160/640 thrashing.
    # - Humming TP8: overlap wins across the entire T<=640 regime.
    SHARED_OVERLAP_MAX_T = 256
    FP4_MAIN_OVERLAP_MAX_T = 64
    FP4_DRAFT_OVERLAP_MAX_T = 128
    DECODE3_MAIN_OVERLAP_MAX_T = FP4_MAIN_OVERLAP_MAX_T
    DECODE3_DRAFT_OVERLAP_MAX_T = FP4_DRAFT_OVERLAP_MAX_T
    HUMMING_TP4_OVERLAP_MAX_T = 128
    HUMMING_TP8_OVERLAP_MAX_T = 640

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        layer_id: int,
        prefix: str,
        reduce_results: bool = True,
        shared_stream: torch.cuda.Stream | None = None,
        moe_expert_backend: str | None = None,
        workspace: Any | None = None,
        enable_vision: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.prefix = prefix
        self._workspace = workspace
        self.is_draft = layer_id >= cfg.num_hidden_layers
        self.n_routed_experts = (
            cfg.dspark_n_routed_experts if self.is_draft else cfg.n_routed_experts
        )
        self.n_activated_experts = (
            cfg.dspark_num_experts_per_tok
            if self.is_draft
            else cfg.num_experts_per_tok
        )
        self.reduce_results = reduce_results
        self.tp_size = get_tensor_model_parallel_world_size()
        self.moe_expert_backend = resolve_moe_expert_backend(
            moe_expert_backend,
            cfg=cfg,
            tp_size=self.tp_size,
            n_routed_experts=self.n_routed_experts,
        )
        self._b1_w13: torch.Tensor | None = None
        self._b1_w2: torch.Tensor | None = None
        self.shared_stream = shared_stream
        self._ev_start: torch.cuda.Event | None = (
            torch.cuda.Event() if torch.cuda.is_available() else None
        )
        self._ev_done: torch.cuda.Event | None = (
            torch.cuda.Event() if torch.cuda.is_available() else None
        )

        quant_config = vllm_config.quant_config
        assert quant_config is not None, "Keel DeepSeek V4.1 requires FP8 quant_config."

        self.gate = GateLinear(
            input_size=cfg.hidden_size,
            output_size=self.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = (
            nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            if cfg.topk_method == "noaux_tc"
            else None
        )
        self.gate.tid2eid = None
        self.gate._bias_vl_loaded = False
        if enable_vision and not self.is_draft and cfg.topk_method == "noaux_tc":
            bvl_param = nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

            def _load_bias_vl(
                param: nn.Parameter, loaded_weight: torch.Tensor
            ) -> None:
                param.data.copy_(loaded_weight.to(dtype=param.dtype, device=param.device))
                self.gate._bias_vl_loaded = True

            bvl_param.weight_loader = _load_bias_vl  # type: ignore[attr-defined]
            self.gate.bias_vl = bvl_param
        else:
            self.gate.bias_vl = None

        self.shared_experts: KeelSharedMLP | None = None
        if cfg.n_shared_experts > 0:
            self.shared_experts = KeelSharedMLP(
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.moe_intermediate_size * cfg.n_shared_experts,
                swiglu_limit=cfg.swiglu_limit,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.native_router = KeelNativeSm90Router(
            gate=self.gate,
            top_k=self.n_activated_experts,
            renormalize=cfg.norm_topk_prob,
            routed_scaling_factor=cfg.routed_scaling_factor,
            scoring_func=cfg.scoring_func,
        )

        # Keep routed experts unreduced internally so routed + shared combine
        # deterministically before either a single TP all-reduce or a fused mHC junction.
        self.experts = FusedMoEFactory(
            reduce_results=False,
            shared_experts=None,
            gate=None,
            router=self.native_router,
            num_experts=self.n_routed_experts,
            top_k=self.n_activated_experts,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            renormalize=cfg.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            ckpt_names=("w1", "w2", "w3"),
            scoring_func=cfg.scoring_func,
            routed_scaling_factor=cfg.routed_scaling_factor,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=None,
            bias_vl=None,
            image_sentinel_lo=0,
            swiglu_limit=cfg.swiglu_limit,
            router_logits_dtype=torch.float32,
            enable_eplb=False,
            num_redundant_experts=0,
            is_sequence_parallel=False,
        )

    def prepare_fp4_weights(self, max_rows: int = 512) -> bool:
        """Pack canonical MXFP4 expert weights into B1 layout and free raw Humming weights."""
        if self.moe_expert_backend != "native_fp4":
            return False
        if self._b1_w13 is not None and self._b1_w2 is not None:
            return True

        experts = getattr(self.experts, "routed_experts", self.experts)
        w13 = getattr(experts, "w13_weight", None)
        w13s = getattr(experts, "w13_weight_scale", None)
        w2 = getattr(experts, "w2_weight", None)
        w2s = getattr(experts, "w2_weight_scale", None)
        if (
            w13 is None
            or w13s is None
            or w2 is None
            or w2s is None
            or not w13.is_cuda
            or w13.ndim != 3
            or w2.ndim != 3
        ):
            self.moe_expert_backend = "humming"
            return False

        w13_u8 = w13.detach().view(torch.uint8) if w13.element_size() == 1 else w13.detach()
        w13s_u8 = w13s.detach().view(torch.uint8) if w13s.element_size() == 1 else w13s.detach()
        w2_u8 = w2.detach().view(torch.uint8) if w2.element_size() == 1 else w2.detach()
        w2s_u8 = w2s.detach().view(torch.uint8) if w2s.element_size() == 1 else w2s.detach()

        # Strip Mxfp4MoEMethod alignment padding on TP8 (i_pad > i_local = 2304 // tp_size).
        i_local = 2304 // self.tp_size
        i_pad = int(w13_u8.shape[1]) // 2
        if i_pad > i_local and w13_u8.shape[1] == 2 * i_pad:
            w13_u8 = torch.cat(
                (w13_u8[:, :i_local, :], w13_u8[:, i_pad : i_pad + i_local, :]),
                dim=1,
            ).contiguous()
            w13s_u8 = torch.cat(
                (w13s_u8[:, :i_local, :], w13s_u8[:, i_pad : i_pad + i_local, :]),
                dim=1,
            ).contiguous()
            w2_u8 = w2_u8[:, :, : i_local // 2].contiguous()
            w2s_u8 = w2s_u8[:, :, : i_local // 32].contiguous()

        b1_w13, b1_w2 = ops.moe_fp4_pack_weights(
            w13_u8,
            w13s_u8,
            w2_u8,
            w2s_u8,
            self.tp_size,
        )
        self._b1_w13 = b1_w13
        self._b1_w2 = b1_w2

        # Release canonical weights immediately so only a single B1 copy occupies VRAM.
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=w13.device)
        for attr_name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            if hasattr(experts, attr_name):
                setattr(experts, attr_name, nn.Parameter(empty_u8, requires_grad=False))
        if hasattr(experts, "quant_method"):
            experts.quant_method = _DisabledMoEQuantMethod()

        # Reserve native W13/W2 buffers before graph capture. Growing them
        # during eager prefill frees addresses referenced by decode graphs.
        prep_rows = min(int(max_rows), 16384)
        if self._workspace is not None and hasattr(
            self._workspace, "ensure_shared_scratch"
        ):
            # External scratch only needs a 4K FP32 chunk or 8K BF16 slots.
            scratch_bytes = ops.moe_fp4_scratch_bytes(min(prep_rows, 4096))
            if scratch_bytes > 0:
                self._workspace.ensure_shared_scratch(scratch_bytes)
            ops.moe_fp4_prepare(
                self.tp_size, max_rows=prep_rows, alloc_scratch=False
            )
        else:
            ops.moe_fp4_prepare(
                self.tp_size, max_rows=prep_rows, alloc_scratch=True
            )
        return True

    def _shared_overlap_schedule(
        self,
        hidden_states: torch.Tensor,
        *,
        use_native_fp4: bool = False,
    ) -> tuple[bool, bool, int]:
        """Return ``(overlap_shared, shared_after_router, reserve_sms)``.

        SM-budgeted FFN co-scheduling avoids the t=0 triple-collision between
        ``mhc_mixes`` (80 CTAs), ``SharedMLP``, and ``Router+Prep`` (53 CTAs):
        when ``shared_after_router=True``, ``Router+Prep`` runs uncontested first
        and ``SharedMLP`` launches onto ``shared_stream`` right before FP4 MoE
        with ``reserve_sms`` SMs carved out so both run concurrently with zero
        serialization or L2 thrashing.
        """
        if (
            self.shared_experts is None
            or self._ev_start is None
            or self._ev_done is None
            or not hidden_states.is_cuda
        ):
            return False, False, 0
        num_tokens = hidden_states.shape[0]
        if num_tokens <= 0:
            return False, False, 0
        if not use_native_fp4:
            max_t = (
                self.HUMMING_TP8_OVERLAP_MAX_T
                if self.tp_size >= 8
                else self.HUMMING_TP4_OVERLAP_MAX_T
            )
            return num_tokens <= max_t, False, 0

        return self._fp4_shared_overlap_plan(num_tokens, self.tp_size, self.is_draft)

    @staticmethod
    def _fp4_shared_overlap_plan(
        num_tokens: int, tp_size: int, is_draft: bool
    ) -> tuple[bool, bool, int]:
        if num_tokens <= 0 or tp_size not in (4, 8):
            return False, False, 0
        if num_tokens > 640:
            if not is_draft and tp_size == 4 and num_tokens <= 16384:
                return True, (num_tokens <= 2560), 0
            return False, False, 0

        if is_draft:
            if tp_size == 4:
                if 97 <= num_tokens <= 144 or 240 <= num_tokens <= 384:
                    return True, True, 12
                return True, False, 0
            # TP8 Draft (E=128, K=3)
            if num_tokens <= 2 or 7 <= num_tokens <= 10:
                return True, True, 32
            if 97 <= num_tokens <= 144:
                return True, True, 24
            return True, False, 0

        # Main (E=384, K=6)
        if tp_size == 4:
            if num_tokens <= 4:
                return True, False, 0
            if num_tokens <= 6:
                return True, True, 12
            if num_tokens <= 128:
                return True, False, 0
            res_env = os.environ.get("KEEL_DEEPSEEK_V41_SHARED_MLP_RESERVE_SMS")
            if res_env is not None and res_env != "":
                return True, True, max(0, int(res_env))
            return True, True, 0

        # TP8 Main (E=384, K=6)
        if num_tokens == 1:
            return True, True, 24
        if num_tokens <= 5:
            return True, True, 32
        if num_tokens <= 12:
            return True, True, 16
        if num_tokens <= 64:
            return True, False, 0
        if num_tokens <= 192:
            return False, False, 0
        if num_tokens <= 512:
            return True, False, 0
        return True, True, 0

    def _get_shared_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self.shared_stream is not None:
            return self.shared_stream
        return _get_default_shared_stream(device)

    def _high_t_fused_combine_max_rows(
        self,
        num_tokens: int,
        scratch: torch.Tensor | None,
    ) -> int:
        """Return max single-pass chunk rows for High-T BF16-slot fused combine, or 0 if inactive."""
        if num_tokens < 16:
            return 0
        fp8_env = os.environ.get("KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8") or os.environ.get(
            "KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8", "1"
        )
        use_fp8 = bool(int(fp8_env or "1"))
        if (
            not use_fp8
            and self.tp_size == 4
            and int(os.environ.get("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE") or "0")
        ):
            # BF16 WGMMA stores T*K slots. Only FP8 W2 can reduce into T rows.
            return 0
        if not _use_high_t(num_tokens, self.tp_size, self.is_draft, use_fp8):
            return 0
        router_prep_op, routed_prepped_op = _resolve_fused_fp4_ops()
        if router_prep_op is None or routed_prepped_op is None:
            return 0
        for max_cap in (16384, _FP4_MAX_CHUNK_ROWS):
            cap = min(num_tokens, max_cap)
            if scratch is None:
                return cap
            if cap > _FP4_MAX_CHUNK_ROWS and not torch.cuda.is_current_stream_capturing():
                # Eager execution allocates BF16 slots separately. Only the
                # sort metadata needs shared scratch for a single pass.
                need_bytes = 4 * 1024 * 1024
            else:
                # High-T BF16-slot layout: ~0.6 MB sort metadata + cap * K * H * 2 bytes.
                #   cap=8192 (K=6, H=5120): ~503.6 MB <= 525.1 MB (4096-row shared_scratch)
                need_bytes = (cap * self.n_activated_experts * self.cfg.hidden_size * 2) + (
                    2 * 1024 * 1024
                )
            if scratch.numel() >= need_bytes:
                return cap
        return 0

    def _resolve_fp4_scratch_and_chunk_rows(
        self,
        num_tokens: int,
    ) -> tuple[torch.Tensor | None, int]:
        scratch = (
            self._workspace.shared_scratch
            if self._workspace is not None
            else None
        )
        chunk_rows = _FP4_MAX_CHUNK_ROWS
        if (
            scratch is not None
            and num_tokens > 4096
            and ops.has_native_fp4_moe()
            and scratch.numel()
            < ops.moe_fp4_scratch_bytes(min(num_tokens, chunk_rows))
        ):
            chunk_rows = 4096
        return scratch, chunk_rows

    _supports_after_router_hook: bool = True

    def _active_bias_vl(self, image_mask: torch.Tensor | None) -> torch.Tensor | None:
        if (
            image_mask is not None
            and self.gate.bias_vl is not None
            and getattr(self.gate, "_bias_vl_loaded", False)
        ):
            return self.gate.bias_vl
        return None

    def _run_fp4_moe_uncombined(
        self,
        hidden_states: torch.Tensor,
        *,
        overlap_shared: bool,
        scratch: torch.Tensor | None,
        shared_after_router: bool = False,
        reserve_sms: int = 0,
        after_router_hook: Callable[[], None] | None = None,
        image_mask: torch.Tensor | None = None,
        prequant_fp8_k128: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8_tok: tuple[torch.Tensor, torch.Tensor] | None = None,
        bf16_slots: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self._b1_w13 is not None and self._b1_w2 is not None
        num_tokens = hidden_states.shape[0]
        shared_out: torch.Tensor | None = None
        # Always fire after_router_hook immediately after router (never after SharedMLP,
        # which can finish after fp4_moe_low_lat and serialize mhc_mixes on the critical path).
        fire_hook_after_shared = False

        def _launch_shared_on_side_stream() -> torch.Tensor:
            assert self.shared_experts is not None
            assert self._ev_start is not None and self._ev_done is not None
            main_stream = torch.cuda.current_stream(hidden_states.device)
            shared_stream = self._get_shared_stream(hidden_states.device)
            hidden_states.record_stream(shared_stream)
            if prequant_fp8_k128 is not None:
                prequant_fp8_k128[0].record_stream(shared_stream)
                prequant_fp8_k128[1].record_stream(shared_stream)
            self._ev_start.record(main_stream)
            with torch.cuda.stream(shared_stream):
                shared_stream.wait_event(self._ev_start)
                out = (
                    self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                    if prequant_fp8_k128 is not None
                    else self.shared_experts(hidden_states)
                )
                if fire_hook_after_shared and after_router_hook is not None:
                    after_router_hook()
                self._ev_done.record(shared_stream)
            return out

        if overlap_shared and not shared_after_router and self.shared_experts is not None:
            shared_out = _launch_shared_on_side_stream()

        active_bvl = self._active_bias_vl(image_mask)
        router_prep_op, routed_prepped_op = _resolve_fused_fp4_ops()
        fused_prep_max_t = 64 if not self.is_draft else 32
        use_fused_router_prep = (
            active_bvl is None
            and not bf16_slots
            and router_prep_op is not None
            and routed_prepped_op is not None
            and 1 <= num_tokens <= fused_prep_max_t
            and self.gate.weight.dtype == torch.bfloat16
        )

        if use_fused_router_prep:
            assert router_prep_op is not None and routed_prepped_op is not None
            topk_weights, topk_ids = router_prep_op(
                hidden_states,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                self.n_activated_experts,
                self.cfg.norm_topk_prob,
                self.cfg.routed_scaling_factor,
                self.cfg.scoring_func,
                scratch,
            )
            if overlap_shared and shared_after_router and self.shared_experts is not None:
                shared_out = _launch_shared_on_side_stream()
            if after_router_hook is not None and not fire_hook_after_shared:
                after_router_hook()
            slots_fp32 = routed_prepped_op(
                hidden_states,
                topk_weights,
                topk_ids,
                self._b1_w13,
                self._b1_w2,
                self.tp_size,
                self.n_routed_experts,
                scratch,
                None,
                None,
                False,
                False,
                reserve_sms,
            )
        else:
            use_fp8_router = (
                prequant_fp8_tok is not None
                and active_bvl is None
                and _OP_ROUTER_TOPK_FP8 is not None
                and 160 <= num_tokens <= 768
                and self.gate.weight.dtype == torch.bfloat16
                and os.environ.get("KEEL_DEEPSEEK_V41_ROUTER_FP8", "0") not in ("", "0")
            )
            if use_fp8_router:
                assert _OP_ROUTER_TOPK_FP8 is not None and prequant_fp8_tok is not None
                topk_weights, topk_ids = _OP_ROUTER_TOPK_FP8(
                    prequant_fp8_tok[0],
                    prequant_fp8_tok[1],
                    self.gate.weight,
                    self.gate.e_score_correction_bias,
                    self.n_activated_experts,
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling_factor,
                    self.cfg.scoring_func,
                )
            else:
                topk_weights, topk_ids = ops.moe_router_topk(
                    hidden_states,
                    self.gate.weight,
                    self.gate.e_score_correction_bias,
                    top_k=self.n_activated_experts,
                    renormalize=self.cfg.norm_topk_prob,
                    routed_scaling_factor=self.cfg.routed_scaling_factor,
                    scoring_func=self.cfg.scoring_func,
                    bias_vl=active_bvl,
                    image_mask=image_mask if active_bvl is not None else None,
                )
            if overlap_shared and shared_after_router and self.shared_experts is not None:
                shared_out = _launch_shared_on_side_stream()
            if after_router_hook is not None and not fire_hook_after_shared:
                after_router_hook()
            if (
                bf16_slots
                and _OP_FP4_ROUTED_NATIVE is not None
                and _OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS
            ):
                pq_fp8 = prequant_fp8_tok[0] if prequant_fp8_tok is not None else None
                pq_sc = prequant_fp8_tok[1] if prequant_fp8_tok is not None else None
                slots_fp32 = _OP_FP4_ROUTED_NATIVE(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    self._b1_w13,
                    self._b1_w2,
                    self.tp_size,
                    self.n_routed_experts,
                    scratch,
                    reserve_sms,
                    pq_fp8,
                    pq_sc,
                    True,
                )
            elif (
                prequant_fp8_tok is not None
                and _OP_FP4_ROUTED_NATIVE is not None
                and _OP_FP4_ROUTED_SUPPORTS_PREQUANT
            ):
                slots_fp32 = _OP_FP4_ROUTED_NATIVE(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    self._b1_w13,
                    self._b1_w2,
                    self.tp_size,
                    self.n_routed_experts,
                    scratch,
                    reserve_sms,
                    prequant_fp8_tok[0],
                    prequant_fp8_tok[1],
                )
            elif reserve_sms > 0 and _OP_FP4_ROUTED_NATIVE is not None:
                slots_fp32 = _OP_FP4_ROUTED_NATIVE(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    self._b1_w13,
                    self._b1_w2,
                    self.tp_size,
                    self.n_routed_experts,
                    scratch,
                    reserve_sms,
                )
            else:
                slots_fp32 = ops.moe_fp4_routed(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    self._b1_w13,
                    self._b1_w2,
                    tp_size=self.tp_size,
                    num_experts=self.n_routed_experts,
                    scratch=scratch,
                )

        if overlap_shared and self.shared_experts is not None:
            assert self._ev_done is not None
            main_stream = torch.cuda.current_stream(hidden_states.device)
            main_stream.wait_event(self._ev_done)
            if shared_out is not None:
                shared_out.record_stream(main_stream)
        elif self.shared_experts is not None:
            shared_out = (
                self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                if prequant_fp8_k128 is not None
                else self.shared_experts(hidden_states)
            )

        return slots_fp32, topk_ids, shared_out

    supports_bf16_slots: bool = True

    def forward_uncombined(
        self,
        hidden_states: torch.Tensor,
        *,
        after_router_hook: Callable[[], None] | None = None,
        image_mask: torch.Tensor | None = None,
        prequant_fp8_k128: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8_tok: tuple[torch.Tensor, torch.Tensor] | None = None,
        bf16_slots: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Run native FP4 MoE + overlapped SharedMLP and return uncombined rank-local tensors.

        Returns FP32 or BF16 slots, expert IDs and the shared output ready on
        the main stream for mHC combine. Returns ``None`` if the selected path
        needs multiple chunks or an internal reduction.
        """
        use_native_fp4 = (
            self._b1_w13 is not None
            and self._b1_w2 is not None
            and hidden_states.is_cuda
        )
        if not use_native_fp4:
            return None
        num_tokens = hidden_states.shape[0]
        if num_tokens <= 0:
            return None
        _resolve_fused_fp4_ops()
        scratch, chunk_rows = self._resolve_fp4_scratch_and_chunk_rows(num_tokens)
        high_t_cap = self._high_t_fused_combine_max_rows(num_tokens, scratch)
        use_w2_dr = os.environ.get("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "0") not in ("", "0")
        if bf16_slots and _OP_FP4_ROUTED_SUPPORTS_BF16_SLOTS and high_t_cap >= num_tokens:
            # BF16 slots let the TP AllReduce fuse the combine while SharedMLP
            # overlaps routed work. Direct W2 reduction needs the combined path.
            if use_w2_dr and num_tokens >= (160 if not self.is_draft else 240) and self.tp_size == 4:
                return None
        else:
            if num_tokens > chunk_rows:
                return None
            # Prefer fused BF16 combine over FP32 slots for large batches.
            if (
                not bf16_slots
                and (self._active_bias_vl(image_mask) is None or _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT)
                and num_tokens >= 4096
                and high_t_cap >= num_tokens
            ):
                return None
        overlap_shared, shared_after_router, reserve_sms = self._shared_overlap_schedule(
            hidden_states, use_native_fp4=True
        )
        return self._run_fp4_moe_uncombined(
            hidden_states,
            overlap_shared=overlap_shared,
            scratch=scratch,
            shared_after_router=shared_after_router,
            reserve_sms=reserve_sms,
            after_router_hook=after_router_hook,
            image_mask=image_mask,
            prequant_fp8_k128=prequant_fp8_k128,
            prequant_fp8_tok=prequant_fp8_tok,
            bf16_slots=bf16_slots,
        )

    def _forward_fp4_moe(
        self,
        hidden_states: torch.Tensor,
        *,
        overlap_shared: bool,
        shared_after_router: bool = False,
        reserve_sms: int = 0,
        reduce_results: bool | None = None,
        after_router_hook: Callable[[], None] | None = None,
        image_mask: torch.Tensor | None = None,
        prequant_fp8_k128: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8_tok: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        assert self._b1_w13 is not None and self._b1_w2 is not None
        num_tokens = hidden_states.shape[0]
        scratch, chunk_rows = self._resolve_fp4_scratch_and_chunk_rows(num_tokens)
        active_bvl = self._active_bias_vl(image_mask)

        router_prep_op, routed_prepped_op = _resolve_fused_fp4_ops()
        high_t_fused_cap = (
            0
            if (active_bvl is not None and not _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT)
            else self._high_t_fused_combine_max_rows(num_tokens, scratch)
        )
        if high_t_fused_cap > 0:
            assert router_prep_op is not None and routed_prepped_op is not None
            shared_out: torch.Tensor | None = None
            launched_shared_async = False
            if overlap_shared and self.shared_experts is not None:
                assert self._ev_start is not None and self._ev_done is not None
                main_stream = torch.cuda.current_stream(hidden_states.device)
                shared_stream = self._get_shared_stream(hidden_states.device)
                hidden_states.record_stream(shared_stream)
                if prequant_fp8_k128 is not None:
                    prequant_fp8_k128[0].record_stream(shared_stream)
                    prequant_fp8_k128[1].record_stream(shared_stream)
                self._ev_start.record(main_stream)
                with torch.cuda.stream(shared_stream):
                    shared_stream.wait_event(self._ev_start)
                    shared_out = (
                        self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                        if prequant_fp8_k128 is not None
                        else self.shared_experts(hidden_states)
                    )
                    self._ev_done.record(shared_stream)
                launched_shared_async = True

            # Prep can skip quantization only when the same pair reaches W13.
            if not (
                _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT
                and _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16
            ):
                prequant_fp8_tok = None
            pq_fp8 = prequant_fp8_tok[0] if prequant_fp8_tok is not None else None
            pq_sc = prequant_fp8_tok[1] if prequant_fp8_tok is not None else None
            vl_mask = image_mask if active_bvl is not None else None
            use_w2_dr = (
                self.tp_size == 4
                and os.environ.get("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "0") not in ("", "0")
            )

            if num_tokens <= high_t_fused_cap:
                if _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT:
                    topk_weights, topk_ids = router_prep_op(
                        hidden_states,
                        self.gate.weight,
                        self.gate.e_score_correction_bias,
                        self.n_activated_experts,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                        self.cfg.scoring_func,
                        scratch,
                        active_bvl,
                        vl_mask,
                        pq_fp8,
                        pq_sc,
                    )
                else:
                    topk_weights, topk_ids = router_prep_op(
                        hidden_states,
                        self.gate.weight,
                        self.gate.e_score_correction_bias,
                        self.n_activated_experts,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                        self.cfg.scoring_func,
                        scratch,
                    )
                if after_router_hook is not None:
                    after_router_hook()

                if launched_shared_async and _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16:
                    # Wait after routed W13 and W2 so SharedMLP can overlap both.
                    assert self._ev_done is not None
                    main_stream = torch.cuda.current_stream(hidden_states.device)
                    if use_w2_dr:
                        combined = routed_prepped_op(
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            None,
                            None,
                            True,
                            False,
                            reserve_sms,
                            pq_fp8,
                            pq_sc,
                            True,
                        )
                        main_stream.wait_event(self._ev_done)
                        if shared_out is not None:
                            shared_out.record_stream(main_stream)
                            ops.moe_combine_add(combined, shared_out, out=combined)
                    else:
                        slots_bf16 = routed_prepped_op(
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            None,
                            None,
                            False,
                            False,
                            reserve_sms,
                            pq_fp8,
                            pq_sc,
                            True,
                        )
                        main_stream.wait_event(self._ev_done)
                        if shared_out is not None:
                            shared_out.record_stream(main_stream)
                        combined = ops.moe_combine_slots(slots_bf16, topk_ids, shared_out)
                else:
                    if launched_shared_async:
                        assert self._ev_done is not None
                        main_stream = torch.cuda.current_stream(hidden_states.device)
                        main_stream.wait_event(self._ev_done)
                        if shared_out is not None:
                            shared_out.record_stream(main_stream)
                    elif self.shared_experts is not None:
                        shared_out = (
                            self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                            if prequant_fp8_k128 is not None
                            else self.shared_experts(hidden_states)
                        )
                    if _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16:
                        combined = routed_prepped_op(
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            shared_out,
                            None,
                            True,
                            False,
                            reserve_sms,
                            pq_fp8,
                            pq_sc,
                            True,
                        )
                    else:
                        combined = routed_prepped_op(
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            shared_out,
                            None,
                            True,
                            False,
                            reserve_sms,
                        )
            else:
                if launched_shared_async:
                    assert self._ev_done is not None
                    main_stream = torch.cuda.current_stream(hidden_states.device)
                    main_stream.wait_event(self._ev_done)
                    if shared_out is not None:
                        shared_out.record_stream(main_stream)
                elif self.shared_experts is not None:
                    shared_out = (
                        self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                        if prequant_fp8_k128 is not None
                        else self.shared_experts(hidden_states)
                    )
                combined = torch.empty_like(hidden_states)
                first_chunk = True
                for start in range(0, num_tokens, high_t_fused_cap):
                    end = min(num_tokens, start + high_t_fused_cap)
                    x_sl = hidden_states[start:end]
                    pq_fp8_sl = pq_fp8[start:end] if pq_fp8 is not None else None
                    pq_sc_sl = pq_sc[start:end] if pq_sc is not None else None
                    vl_mask_sl = vl_mask[start:end] if vl_mask is not None else None
                    if _OP_FP4_ROUTER_PREP_SUPPORTS_VL_PREQUANT:
                        tw_sl, ti_sl = router_prep_op(
                            x_sl,
                            self.gate.weight,
                            self.gate.e_score_correction_bias,
                            self.n_activated_experts,
                            self.cfg.norm_topk_prob,
                            self.cfg.routed_scaling_factor,
                            self.cfg.scoring_func,
                            scratch,
                            active_bvl,
                            vl_mask_sl,
                            pq_fp8_sl,
                            pq_sc_sl,
                        )
                    else:
                        tw_sl, ti_sl = router_prep_op(
                            x_sl,
                            self.gate.weight,
                            self.gate.e_score_correction_bias,
                            self.n_activated_experts,
                            self.cfg.norm_topk_prob,
                            self.cfg.routed_scaling_factor,
                            self.cfg.scoring_func,
                            scratch,
                        )
                    if first_chunk and after_router_hook is not None:
                        after_router_hook()
                    first_chunk = False
                    sh_sl = shared_out[start:end] if shared_out is not None else None
                    if _OP_FP4_ROUTED_PREPPED_SUPPORTS_PREQUANT_BF16:
                        routed_prepped_op(
                            x_sl,
                            tw_sl,
                            ti_sl,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            sh_sl,
                            combined[start:end],
                            True,
                            False,
                            reserve_sms,
                            pq_fp8_sl,
                            pq_sc_sl,
                            True,
                        )
                    else:
                        routed_prepped_op(
                            x_sl,
                            tw_sl,
                            ti_sl,
                            self._b1_w13,
                            self._b1_w2,
                            self.tp_size,
                            self.n_routed_experts,
                            scratch,
                            sh_sl,
                            combined[start:end],
                            True,
                            False,
                            reserve_sms,
                        )
        elif num_tokens <= chunk_rows:
            slots_fp32, topk_ids, shared_out = self._run_fp4_moe_uncombined(
                hidden_states,
                overlap_shared=overlap_shared,
                scratch=scratch,
                shared_after_router=shared_after_router,
                reserve_sms=reserve_sms,
                after_router_hook=after_router_hook,
                image_mask=image_mask,
                prequant_fp8_k128=prequant_fp8_k128,
                prequant_fp8_tok=prequant_fp8_tok,
            )
            combined = ops.moe_combine_slots(slots_fp32, topk_ids, shared_out)
        else:
            shared_out: torch.Tensor | None = None
            if overlap_shared and self.shared_experts is not None:
                assert self._ev_start is not None and self._ev_done is not None
                main_stream = torch.cuda.current_stream(hidden_states.device)
                shared_stream = self._get_shared_stream(hidden_states.device)
                hidden_states.record_stream(shared_stream)
                if prequant_fp8_k128 is not None:
                    for buf in prequant_fp8_k128:
                        buf.record_stream(shared_stream)
                self._ev_start.record(main_stream)
                with torch.cuda.stream(shared_stream):
                    shared_stream.wait_event(self._ev_start)
                    shared_out = (
                        self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                        if prequant_fp8_k128 is not None
                        else self.shared_experts(hidden_states)
                    )
                    self._ev_done.record(shared_stream)

            topk_weights, topk_ids = ops.moe_router_topk(
                hidden_states,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                top_k=self.n_activated_experts,
                renormalize=self.cfg.norm_topk_prob,
                routed_scaling_factor=self.cfg.routed_scaling_factor,
                scoring_func=self.cfg.scoring_func,
                bias_vl=active_bvl,
                image_mask=image_mask if active_bvl is not None else None,
            )
            if after_router_hook is not None:
                after_router_hook()
            if overlap_shared and self.shared_experts is not None:
                assert self._ev_done is not None
                main_stream = torch.cuda.current_stream(hidden_states.device)
                main_stream.wait_event(self._ev_done)
                if shared_out is not None:
                    shared_out.record_stream(main_stream)
            elif self.shared_experts is not None:
                shared_out = (
                    self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                    if prequant_fp8_k128 is not None
                    else self.shared_experts(hidden_states)
                )
            combined = torch.empty_like(hidden_states)
            for start in range(0, num_tokens, chunk_rows):
                end = min(num_tokens, start + chunk_rows)
                slots_fp32 = ops.moe_fp4_routed(
                    hidden_states[start:end],
                    topk_weights[start:end],
                    topk_ids[start:end],
                    self._b1_w13,
                    self._b1_w2,
                    tp_size=self.tp_size,
                    num_experts=self.n_routed_experts,
                    scratch=scratch,
                )
                sh_slice = shared_out[start:end] if shared_out is not None else None
                ops.moe_combine_slots(
                    slots_fp32,
                    topk_ids[start:end],
                    sh_slice,
                    out=combined[start:end],
                )

        do_reduce = self.reduce_results if reduce_results is None else reduce_results
        if do_reduce and self.tp_size > 1:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        reduce_results: bool | None = None,
        after_router_hook: Callable[[], None] | None = None,
        image_mask: torch.Tensor | None = None,
        prequant_fp8_k128: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8_tok: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        use_native_fp4 = (
            self._b1_w13 is not None
            and self._b1_w2 is not None
            and hidden_states.is_cuda
        )
        overlap_shared, shared_after_router, reserve_sms = (
            self._shared_overlap_schedule(hidden_states, use_native_fp4=use_native_fp4)
        )
        if use_native_fp4:
            return self._forward_fp4_moe(
                hidden_states,
                overlap_shared=overlap_shared,
                shared_after_router=shared_after_router,
                reserve_sms=reserve_sms,
                reduce_results=reduce_results,
                after_router_hook=after_router_hook,
                image_mask=image_mask,
                prequant_fp8_k128=prequant_fp8_k128,
                prequant_fp8_tok=prequant_fp8_tok,
            )

        shared_out: torch.Tensor | None = None
        self.native_router._active_image_mask = image_mask
        try:
            if overlap_shared:
                assert self.shared_experts is not None
                assert self._ev_start is not None and self._ev_done is not None
                main_stream = torch.cuda.current_stream(hidden_states.device)
                shared_stream = self._get_shared_stream(hidden_states.device)
                hidden_states.record_stream(shared_stream)
                if prequant_fp8_k128 is not None:
                    prequant_fp8_k128[0].record_stream(shared_stream)
                    prequant_fp8_k128[1].record_stream(shared_stream)
                self._ev_start.record(main_stream)
                with torch.cuda.stream(shared_stream):
                    shared_stream.wait_event(self._ev_start)
                    shared_out = (
                        self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                        if prequant_fp8_k128 is not None
                        else self.shared_experts(hidden_states)
                    )
                    self._ev_done.record(shared_stream)
                routed_out = self.experts(
                    hidden_states=hidden_states, router_logits=hidden_states
                )
                if after_router_hook is not None:
                    after_router_hook()
                main_stream.wait_event(self._ev_done)
                if shared_out is not None:
                    shared_out.record_stream(main_stream)
            else:
                routed_out = self.experts(
                    hidden_states=hidden_states, router_logits=hidden_states
                )
                if after_router_hook is not None:
                    after_router_hook()
                if self.shared_experts is not None:
                    shared_out = (
                        self.shared_experts(hidden_states, prequant_fp8=prequant_fp8_k128)
                        if prequant_fp8_k128 is not None
                        else self.shared_experts(hidden_states)
                    )
        finally:
            self.native_router._active_image_mask = None

        if isinstance(routed_out, tuple):
            routed_out = routed_out[1]

        combined = ops.moe_combine_add(routed_out, shared_out)
        do_reduce = self.reduce_results if reduce_results is None else reduce_results
        if do_reduce and self.tp_size > 1:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined
