# SPDX-License-Identifier: Apache-2.0
"""Decoupled GPU-only Engram fusion for Keel DeepSeek V4.1.

The giant FP8+E8M0 n-gram embedding tables (tens to hundreds of GB) live exclusively
in the node-wide Rust ``keel-engram-host`` process (0 GPU VRAM, 1 Host RAM copy shared
across all TP4/TP8 replicas).

Each LLM GPU replica owns ONLY the tiny per-layer projection and gating weights
(``wkv``, ``q_weight``, ``k_weight``) and consumes pre-gathered rows from the shared
pinned ``EngramStaging`` buffer asynchronously overlapped with Layer 0 execution.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.model_executor.layers.linear import ReplicatedLinear

from . import ops
from .config import DeepSeekV41Config
from .engram_lookup import (
    ENGRAM_DEAD_ID as ENGRAM_DEAD_ID,
    ENGRAM_PAGE_BYTES as ENGRAM_PAGE_BYTES,
    ENGRAM_RECORD272_BYTES as ENGRAM_RECORD272_BYTES,
    ENGRAM_RECORD272_HEAD_DIM as ENGRAM_RECORD272_HEAD_DIM,
    ENGRAM_RECORD272_PACKED_BYTES as ENGRAM_RECORD272_PACKED_BYTES,
    ENGRAM_RECORD272_SCALE_COLS as ENGRAM_RECORD272_SCALE_COLS,
    ENGRAM_RECORDS_PER_PAGE as ENGRAM_RECORDS_PER_PAGE,
    Record272Hasher as Record272Hasher,
    Record272LayoutConfig as Record272LayoutConfig,
    Record272ShmLookup as Record272ShmLookup,
    _engram_find_next_prime as _engram_find_next_prime,
    _engram_is_prime as _engram_is_prime,
    _record272_cpp_enabled as _record272_cpp_enabled,
    _record272_num_threads as _record272_num_threads,
    engram_default_multipliers as engram_default_multipliers,
    packed_record272_bytes as packed_record272_bytes,
    record272_offset as record272_offset,
)
from .kernel_types import StepEngramRef

_NATIVE_ENGRAM_DEQUANT: Callable[..., torch.Tensor] | None = None
_NATIVE_ENGRAM_DEQUANT_FAST: Callable[..., torch.Tensor] | None = None
_NATIVE_ENGRAM_WAIT_DEQUANT: Callable[..., None] | None = None
_NATIVE_ENGRAM_WAIT_PACKED_FP8: Callable[..., None] | None = None
_NATIVE_ENGRAM_STAGE_STATIC: Callable[..., None] | None = None
_NATIVE_ENGRAM_WKV_FP8: Callable[..., torch.Tensor] | None = None
_NATIVE_ENGRAM_WKV_FP8_PREQUANT: Callable[..., torch.Tensor] | None = None
_NATIVE_ENGRAM_PACKED_TO_FP8_K128: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_NATIVE_ENGRAM_PREALIGN_K128: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
_NATIVE_ENGRAM_WKV_PREPARE: Callable[[], None] | None = None
_NATIVE_RECORD272_CREATE: Callable[..., int] | None = None
_NATIVE_RECORD272_CLOSE: Callable[[int], None] | None = None
_NATIVE_RECORD272_GATHER: Callable[..., int] | None = None
_NATIVE_RECORD272_SUBMIT_ASYNC: Callable[..., int] | None = None
_NATIVE_RECORD272_SUBMIT_B1_ASYNC: Callable[..., int] | None = None
_NATIVE_RECORD272_WAIT_ASYNC: Callable[[int, int], None] | None = None
_NATIVE_ENGRAM_CHECKED: bool = False


def _ensure_native_engram_ops() -> None:
    global _NATIVE_ENGRAM_DEQUANT, _NATIVE_ENGRAM_DEQUANT_FAST
    global _NATIVE_ENGRAM_WAIT_DEQUANT, _NATIVE_ENGRAM_WAIT_PACKED_FP8, _NATIVE_ENGRAM_STAGE_STATIC
    global _NATIVE_ENGRAM_WKV_FP8, _NATIVE_ENGRAM_WKV_FP8_PREQUANT
    global _NATIVE_ENGRAM_PACKED_TO_FP8_K128, _NATIVE_ENGRAM_PREALIGN_K128
    global _NATIVE_ENGRAM_WKV_PREPARE
    global _NATIVE_RECORD272_CREATE, _NATIVE_RECORD272_CLOSE, _NATIVE_RECORD272_GATHER
    global _NATIVE_RECORD272_SUBMIT_ASYNC, _NATIVE_RECORD272_SUBMIT_B1_ASYNC
    global _NATIVE_RECORD272_WAIT_ASYNC
    global _NATIVE_ENGRAM_CHECKED
    if _NATIVE_ENGRAM_CHECKED:
        return
    ops.has_native_lm_head_forward()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is not None:
        _NATIVE_ENGRAM_DEQUANT = getattr(ns, "engram_dequant_fp8_e8m0_to_bf16", None)
        _NATIVE_ENGRAM_DEQUANT_FAST = getattr(ns, "engram_dequant_fp8_e8m0_to_bf16_fast", None)
        _NATIVE_ENGRAM_WAIT_DEQUANT = getattr(ns, "engram_wait_and_dequant_pinned", None)
        _NATIVE_ENGRAM_WAIT_PACKED_FP8 = getattr(
            ns, "engram_wait_and_packed_to_fp8_k128_pinned", None
        )
        _NATIVE_ENGRAM_STAGE_STATIC = getattr(ns, "engram_stage_static_from_host", None)
        _NATIVE_ENGRAM_WKV_FP8 = getattr(ns, "engram_wkv_fp8_linear", None)
        _NATIVE_ENGRAM_WKV_FP8_PREQUANT = getattr(ns, "engram_wkv_fp8_linear_prequant", None)
        _NATIVE_ENGRAM_PACKED_TO_FP8_K128 = getattr(ns, "engram_packed_to_fp8_k128", None)
        _NATIVE_ENGRAM_PREALIGN_K128 = getattr(ns, "attn_prealign_e8m0_k128", None)
        _NATIVE_ENGRAM_WKV_PREPARE = getattr(ns, "engram_wkv_prepare", None)
        _NATIVE_RECORD272_CREATE = getattr(ns, "engram_record272_create", None)
        _NATIVE_RECORD272_CLOSE = getattr(ns, "engram_record272_close", None)
        _NATIVE_RECORD272_GATHER = getattr(ns, "engram_record272_gather_into_pinned", None)
        _NATIVE_RECORD272_SUBMIT_ASYNC = getattr(ns, "engram_record272_submit_async", None)
        _NATIVE_RECORD272_SUBMIT_B1_ASYNC = getattr(ns, "engram_record272_submit_b1_async", None)
        _NATIVE_RECORD272_WAIT_ASYNC = getattr(ns, "engram_record272_wait_async", None)
    _NATIVE_ENGRAM_CHECKED = True


def _engram_wkv_fp8_max_t() -> int:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_WKV_FP8_MAX_T", "").strip()
    if not raw:
        return 1 << 30
    try:
        return max(0, int(raw))
    except ValueError:
        return 1 << 30


def _engram_aux_stream_priority() -> int:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_AUX_PRIORITY", "-1").strip()
    try:
        return int(raw)
    except ValueError:
        return -1


def _engram_l1_max_ctas(t_rows: int = 0) -> int:
    if t_rows <= 0:
        return 0
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            return 0
    # Throttle Layer-1 wkv on high-priority stream -1 so it does not preempt
    # Layer-0 MoE/AllReduce while still completing inside Layer-0's overlap window:
    # - T=1..16: 96 CTAs fit the short Layer-0 window while leaving SMs free.
    # - T>=17:   48 CTAs fit the wider Layer-0 window while leaving more SMs free.
    return 96 if t_rows <= 16 else 48


def _engram_l14_max_ctas(t_rows: int = 0) -> int:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_L14_MAX_CTAS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            return 0
    # Default: 64 CTAs for small-T MMA (T <= 16) and large batches (T >= 256)
    # eliminates SM/L2 contention while finishing well within the Layers 2..13
    # overlap window and keeping intermediate batches (17..255) unthrottled.
    return 64 if (t_rows >= 256 or (0 < t_rows <= 16)) else 0


def _engram_prealign_k128_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_PREALIGN_K128", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _engram_direct_fp8_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_DIRECT_FP8", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _engram_tp_shard_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_TP_SHARD", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _engram_tp_shard_min_tokens() -> int:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_TP_SHARD_MIN_T", "2048").strip()
    try:
        return int(raw)
    except ValueError:
        return 2048


def _resolve_engram_tp_group() -> tuple[Any | None, int, int]:
    """Return ``(process_group, tp_rank, tp_size)`` for Engram Prefill row-sharding.

    Uses the authoritative vLLM TP process group when model parallel is initialized
    (never silently falling back to WORLD in multi-DP topologies). Fallback to default
    ``torch.distributed`` WORLD is only permitted when explicitly opted in via
    ``KEEL_DEEPSEEK_V41_ENGRAM_TP_SHARD_ALLOW_WORLD=1`` (for standalone multi-GPU tests).
    """
    try:
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )
    except ImportError:
        model_parallel_is_initialized = None  # type: ignore[assignment]
        get_tp_group = None  # type: ignore[assignment]

    if model_parallel_is_initialized is not None and model_parallel_is_initialized():
        assert get_tp_group is not None
        tpg = get_tp_group()
        ws = int(tpg.world_size)
        if ws > 1:
            return tpg.device_group, int(tpg.rank_in_group), ws
        return None, 0, 1

    allow_world = (
        os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_TP_SHARD_ALLOW_WORLD", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    if allow_world:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            ws = int(dist.get_world_size())
            if ws > 1:
                return None, int(dist.get_rank()), ws
    return None, 0, 1

# CUDA 12+ cudaStreamWaitEvent external-event flag for CUDA Graph cross-stream overlap.
_CUDA_EVENT_WAIT_EXTERNAL: int = 1
_CUDART_WAIT_EVENT_FN: Any = False  # False=unprobed, None=unavailable, callable=bound


def _get_cudart_stream_wait_event() -> Any | None:
    """Resolve ``cudaStreamWaitEvent(stream, event, flags)`` from libcudart if CUDA >= 12."""
    global _CUDART_WAIT_EVENT_FN
    if _CUDART_WAIT_EVENT_FN is not False:
        return _CUDART_WAIT_EVENT_FN
    cuda_ver = getattr(torch.version, "cuda", None)
    if not cuda_ver:
        _CUDART_WAIT_EVENT_FN = None
        return None
    try:
        major = int(str(cuda_ver).split(".", 1)[0])
    except ValueError:
        major = 0
    if major < 12:
        _CUDART_WAIT_EVENT_FN = None
        return None

    lib = None
    candidates = [
        ctypes.util.find_library("cudart"),
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    ]
    for name in candidates:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None or not hasattr(lib, "cudaStreamWaitEvent"):
        _CUDART_WAIT_EVENT_FN = None
        return None

    fn = lib.cudaStreamWaitEvent
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    _CUDART_WAIT_EVENT_FN = fn
    return fn


def cuda_event_wait_external_supported() -> bool:
    """Return True when ``cudaStreamWaitEvent(..., cudaEventWaitExternal)`` is available."""
    return _get_cudart_stream_wait_event() is not None


def async_static_h2d_enabled() -> bool:
    """Return True when overlapped ``copy_into_static_buffers`` on ``_h2d_stream`` is enabled."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_STATIC_H2D", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return cuda_event_wait_external_supported()


def _stream_wait_event_external(stream: Any, event: Any) -> bool:
    """Emit a ``cudaEventWaitExternal`` wait node on ``stream`` (safe during graph capture)."""
    fn = _get_cudart_stream_wait_event()
    if fn is None:
        return False
    stream_ptr = int(getattr(stream, "cuda_stream", 0))
    event_ptr = int(getattr(event, "cuda_event", 0))
    if event_ptr == 0:
        return False
    rc = int(fn(ctypes.c_void_p(stream_ptr), ctypes.c_void_p(event_ptr), _CUDA_EVENT_WAIT_EXTERNAL))
    return rc == 0


def _prefill_pipeline_min_tokens() -> int:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_PREFILL_PIPELINE_MIN_TOKENS", "128").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 128


def _get_native_engram_dequant() -> Callable[..., torch.Tensor] | None:
    _ensure_native_engram_ops()
    return _NATIVE_ENGRAM_DEQUANT


def _get_native_engram_dequant_fast() -> Callable[..., torch.Tensor] | None:
    _ensure_native_engram_ops()
    return _NATIVE_ENGRAM_DEQUANT_FAST or _NATIVE_ENGRAM_DEQUANT


def dequant_packed_fp8_e8m0_to_bf16(
    packed: torch.Tensor,
    head_dim: int,
    *,
    row_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pad_rows: int = 0,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Dequantize ``[..., head_dim + head_dim // 32]`` uint8 (FP8 E4M3 + UE8M0) to BF16.

    When running on CUDA, uses the zero-division warp-per-head SM90a
    ``engram_dequant_fp8_e8m0_to_bf16_fast`` kernel (supporting both GPU and zero-copy
    CUDA pinned inputs, optional GPU ``row_indices`` gather, preallocated ``out`` buffers,
    trailing ``pad_rows`` zero-padding, and single-layer ``layer_idx`` selection in one launch).
    """
    if head_dim > 0 and head_dim % 32 == 0:
        _ensure_native_engram_ops()
        if (
            packed.ndim == 4
            and _NATIVE_ENGRAM_DEQUANT_FAST is not None
            and (
                packed.is_cuda
                or (out is not None and out.is_cuda and packed.is_pinned())
            )
        ):
            return _NATIVE_ENGRAM_DEQUANT_FAST(
                packed, int(head_dim), row_indices, out, int(pad_rows), int(layer_idx)
            )
        if packed.is_cuda and _NATIVE_ENGRAM_DEQUANT is not None:
            return _NATIVE_ENGRAM_DEQUANT(
                packed, int(head_dim), row_indices, out, int(pad_rows), int(layer_idx)
            )

    src = packed
    if layer_idx >= 0 and src.ndim == 4:
        src = src[layer_idx : layer_idx + 1]
    if row_indices is not None:
        src = src.index_select(1, row_indices.to(device=src.device, dtype=torch.long))

    scale_cols = head_dim // 32
    w_u8 = src[..., :head_dim]
    s_u8 = src[..., head_dim : head_dim + scale_cols]

    # Interpret raw bytes as float8_e4m3fn and UE8M0 power-of-two exponent scales.
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    s_i32 = s_u8.to(torch.int32)
    valid_scale = (s_i32 != 0) & (s_i32 != 255)
    s_f32 = torch.where(
        valid_scale,
        (s_i32 << 23).view(torch.float32),
        torch.zeros((), dtype=torch.float32, device=src.device),
    )
    w_grouped = w_f32.view(*src.shape[:-1], scale_cols, 32)
    res = (w_grouped * s_f32.unsqueeze(-1)).reshape(*src.shape[:-1], head_dim).to(
        torch.bfloat16
    )

    if out is not None:
        if layer_idx >= 0 and out.ndim == 2:
            t_out = out.shape[0]
            t_copy = (
                max(0, min(res.shape[1], t_out - pad_rows))
                if pad_rows > 0
                else min(res.shape[1], t_out)
            )
            if t_copy > 0:
                out[:t_copy].copy_(res[0, :t_copy].reshape(t_copy, -1))
            if t_copy < t_out:
                out[t_copy:].zero_()
            return out
        if layer_idx >= 0:
            dst_slot = layer_idx if out.shape[0] > layer_idx else 0
            t_out = out.shape[1]
            t_copy = (
                max(0, min(res.shape[1], t_out - pad_rows))
                if pad_rows > 0
                else min(res.shape[1], t_out)
            )
            if t_copy > 0:
                out[dst_slot, :t_copy].copy_(
                    res[0, :t_copy].reshape(t_copy, -1) if out.ndim == 3 else res[0, :t_copy]
                )
            if t_copy < t_out:
                out[dst_slot, t_copy:].zero_()
            return out
        l_eff = min(out.shape[0], res.shape[0])
        t_out = out.shape[1]
        t_copy = (
            max(0, min(res.shape[1], t_out - pad_rows))
            if pad_rows > 0
            else min(res.shape[1], t_out)
        )
        res_view = (
            res[:l_eff, :t_copy].reshape(l_eff, t_copy, -1)
            if out.ndim == 3
            else res[:l_eff, :t_copy]
        )
        if t_copy > 0:
            out[:l_eff, :t_copy].copy_(res_view)
        if t_copy < t_out:
            out[:l_eff, t_copy:].zero_()
        return out

    if pad_rows > 0 and res.ndim == 4:
        padded = torch.zeros(
            (res.shape[0], res.shape[1] + pad_rows, res.shape[2], res.shape[3]),
            dtype=torch.bfloat16,
            device=res.device,
        )
        padded[:, : res.shape[1]].copy_(res)
        return padded
    return res


def _extract_wkv_fp8_pair(
    layer: nn.Module,
    expected_k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Snapshot canonical row-major FP8 weight + compacted UE8M0/FP32 scale before BF16 dequant."""
    w = getattr(layer, "weight", None)
    s = getattr(layer, "weight_scale", None)
    if s is None:
        s = getattr(layer, "weight_scale_inv", None)
    if (
        w is None
        or s is None
        or not isinstance(w, torch.Tensor)
        or not isinstance(s, torch.Tensor)
        or not w.is_cuda
        or not s.is_cuda
        or w.dtype != torch.float8_e4m3fn
        or w.ndim != 2
        or w.shape[1] != expected_k
    ):
        return None
    w_c = w.detach().contiguous().clone()
    s_raw = s.detach().contiguous()
    if s_raw.dtype == torch.float8_e8m0fnu:
        s_raw = s_raw.view(torch.uint8)
    n_out = int(w_c.shape[0])
    # Compact row-repeated [N, K // 32] UE8M0 scales to [N // 32, K // 32] uint8 when uniform
    # per 32-row block (matches checkpoint [N // 32, K // 32] 32x32 block scaling).
    if (
        s_raw.dtype == torch.uint8
        and s_raw.ndim == 2
        and s_raw.shape[0] == n_out
        and n_out % 32 == 0
    ):
        grouped = s_raw.view(n_out // 32, 32, s_raw.shape[1])
        if bool((grouped == grouped[:, :1, :]).all().item()):
            s_raw = grouped[:, 0, :].contiguous()
    return w_c, s_raw.clone()


def _prealign_wkv_k128_pair(
    pair: tuple[torch.Tensor, torch.Tensor],
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool]:
    """Load-time static K=128 prealignment for block-32 Engram ``wkv`` weights."""
    w_fp8, s_raw = pair
    if not _engram_prealign_k128_enabled():
        return pair, False
    _ensure_native_engram_ops()
    prealign_op = _NATIVE_ENGRAM_PREALIGN_K128
    if prealign_op is None:
        return pair, False
    if not (w_fp8.is_cuda and s_raw.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.ndim == 2):
        return pair, False
    n_out, k_in = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if n_out <= 0 or (n_out % 128) != 0 or k_in <= 0 or (k_in % 256) != 0:
        return pair, False
    if (
        s_raw.ndim == 2
        and int(s_raw.shape[0]) == n_out // 32
        and int(s_raw.shape[1]) == k_in // 32
        and s_raw.dtype in (torch.uint8, torch.float8_e8m0fnu, torch.float32)
    ):
        w_al, s_al = prealign_op(w_fp8.contiguous(), s_raw.contiguous())
        return (w_al, s_al), True
    return pair, False


class KeelEngramFusionLayer(nn.Module):
    """Per-layer GPU-only Engram projection + gated mHC residual fusion (no big table)."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        n_hash_cols: int,
        head_dim: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.dim = cfg.hidden_size
        self.hc_mult = cfg.hc_mult
        self.eps = cfg.rms_norm_eps
        self.clamp_value = 1e-6
        self.input_dim = n_hash_cols * head_dim
        self.output_dim = self.dim * (self.hc_mult + 1)

        # Replicated across TP ranks to eliminate 2 NCCL all_gathers per step and allow
        # side-stream fork-join wkv overlap inside CUDA Graphs without cross-stream NCCL.
        self.wkv = ReplicatedLinear(
            self.input_dim,
            self.output_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.wkv",
        )
        self.wkv_is_replicated: bool = True
        self._small_t_wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        self._prealigned_k128: bool = False
        self.q_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.k_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self._qk_weight_f32: torch.Tensor | None = None
        self._qk_ptrs: tuple[int, int] | None = None

    @staticmethod
    def _drop_linear_bf16_weight(layer: nn.Module) -> int:
        """Release redundant linear weight/scale tensors once native FP8 snapshot owns all T."""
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

    def snapshot_small_t_fp8_weights(self) -> None:
        """Retain K128-prealigned FP8 snapshot of ``wkv`` (157 MB vs 315 MB BF16) for SM90a WGMMA.

        When the native SM90a FP8 kernel handles all ``T`` (``N % 128 == 0``, ``K % 256 == 0``,
        and no explicit ``KEEL_DEEPSEEK_V41_ENGRAM_WKV_FP8_MAX_T`` cap is set), releases the redundant
        BF16 ``self.wkv`` weights immediately (~0.59 GiB saved across 2 Engram layers).
        """
        pair = _extract_wkv_fp8_pair(self.wkv, self.input_dim)
        self._prealigned_k128 = False
        if pair is not None:
            _ensure_native_engram_ops()
            if _NATIVE_ENGRAM_WKV_PREPARE is not None:
                _NATIVE_ENGRAM_WKV_PREPARE()
            pair, self._prealigned_k128 = _prealign_wkv_k128_pair(pair)
        self._small_t_wkv = pair
        if self._small_t_wkv is not None:
            w_fp8, _ = self._small_t_wkv
            drop_bf16 = os.environ.get("KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS", "1") != "0"
            explicit_cap = bool(os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_WKV_FP8_MAX_T", "").strip())
            if (
                drop_bf16
                and not explicit_cap
                and _NATIVE_ENGRAM_WKV_FP8 is not None
                and w_fp8.shape[0] % 128 == 0
                and w_fp8.shape[1] % 256 == 0
            ):
                self._drop_linear_bf16_weight(self.wkv)

    def supports_direct_fp8_wkv(self, expected_k: int) -> bool:
        """True when this layer can consume pre-quantized 1x128 FP8 activations directly."""
        pair = self._small_t_wkv
        if pair is None:
            return False
        w_fp8, w_scale = pair
        if (
            not w_fp8.is_cuda
            or not w_scale.is_cuda
            or w_fp8.dtype != torch.float8_e4m3fn
            or w_fp8.ndim != 2
            or int(w_fp8.shape[1]) != expected_k
            or int(w_fp8.shape[0]) % 128 != 0
            or int(w_fp8.shape[1]) % 256 != 0
        ):
            return False
        if w_scale.dtype != torch.float32 or w_scale.ndim != 2:
            return False
        n_out, k_in = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        is_transposed_k128 = (
            int(w_scale.shape[0]) == k_in // 128
            and int(w_scale.shape[1]) == n_out // 32
        )
        is_native_blk128 = (
            int(w_scale.shape[0]) == n_out // 128
            and int(w_scale.shape[1]) == k_in // 128
        )
        return is_transposed_k128 or is_native_blk128

    def forward_wkv_prequant(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        max_ctas: int = 0,
    ) -> torch.Tensor:
        """Execute ``wkv`` directly from pre-quantized 1x128 FP8 activations (zero BF16 round-trip)."""
        pair = self._small_t_wkv
        if pair is None:
            raise RuntimeError("forward_wkv_prequant requires FP8 weight snapshot")
        _ensure_native_engram_ops()
        if _NATIVE_ENGRAM_WKV_FP8_PREQUANT is None:
            raise RuntimeError("engram_wkv_fp8_linear_prequant op unavailable")
        w_fp8, w_scale = pair
        return _NATIVE_ENGRAM_WKV_FP8_PREQUANT(
            x_fp8, x_scales, w_fp8, w_scale, out, int(max_ctas)
        )

    def forward_wkv(
        self,
        staged_rows_bf16: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        max_ctas: int = 0,
    ) -> torch.Tensor:
        """Execute ``wkv`` projection, using SM90a FP8 WGMMA (2x lower HBM traffic)."""
        pair = self._small_t_wkv
        if (
            pair is not None
            and staged_rows_bf16.is_cuda
            and staged_rows_bf16.dtype == torch.bfloat16
            and staged_rows_bf16.ndim == 2
        ):
            t_rows = int(staged_rows_bf16.shape[0])
            max_t = _engram_wkv_fp8_max_t()
            if 1 <= t_rows <= max_t:
                _ensure_native_engram_ops()
                if _NATIVE_ENGRAM_WKV_FP8 is not None:
                    w_fp8, w_scale = pair
                    if (
                        w_fp8.shape[1] == staged_rows_bf16.shape[1]
                        and w_fp8.shape[0] % 128 == 0
                        and w_fp8.shape[1] % 256 == 0
                    ):
                        return _NATIVE_ENGRAM_WKV_FP8(
                            staged_rows_bf16, w_fp8, w_scale, out, int(max_ctas)
                        )
        kv = self.wkv(staged_rows_bf16)
        if out is not None:
            out.copy_(kv)
            return out
        return kv

    def prepare_fused_weight(self) -> torch.Tensor:
        """Pre-multiply ``q_weight * k_weight`` in FP32 once after weight loading."""
        ptrs = (int(self.q_weight.data_ptr()), int(self.k_weight.data_ptr()))
        if self._qk_weight_f32 is not None and self._qk_ptrs == ptrs:
            return self._qk_weight_f32
        self._qk_weight_f32 = (
            self.q_weight.detach().float() * self.k_weight.detach().float()
        ).contiguous()
        self._qk_ptrs = ptrs
        return self._qk_weight_f32

    @property
    def qk_weight_f32(self) -> torch.Tensor | None:
        if self._qk_weight_f32 is not None:
            return self._qk_weight_f32
        if not torch.cuda.is_current_stream_capturing():
            return self.prepare_fused_weight()
        return None

    def forward_post_wkv(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply Engram gating + residual fusion given precomputed ``kv [T, (hc_mult + 1) * dim]``."""
        if hidden_states.is_cuda:
            from vllm.models.deepseek_v41.common.engram import (
                _fused_engram_post_wkv_kernel,
            )
            from vllm.triton_utils import triton

            out = torch.empty_like(hidden_states)
            num_tokens = hidden_states.shape[0]
            block = triton.next_power_of_2(self.dim)
            has_mask = token_mask is not None
            mask_arg = (
                token_mask
                if token_mask is not None
                else torch.empty(1, dtype=torch.bool, device=hidden_states.device)
            )
            _fused_engram_post_wkv_kernel[(num_tokens * self.hc_mult,)](
                hidden_states,
                kv,
                self.q_weight,
                self.k_weight,
                mask_arg,
                out,
                num_tokens,
                hidden_states.stride(0),
                hidden_states.stride(1),
                hidden_states.stride(2),
                kv.stride(0),
                kv.stride(1),
                self.q_weight.stride(0),
                self.q_weight.stride(1),
                self.k_weight.stride(0),
                self.k_weight.stride(1),
                mask_arg.stride(0) if has_mask else 0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                self.eps,
                self.clamp_value,
                DIM=self.dim,
                HC_MULT=self.hc_mult,
                BLOCK_SIZE=block,
                HAS_MASK=has_mask,
            )
            return out

        # Reference CPU path matching `_fused_engram_post_wkv_kernel` math.
        h = hidden_states.float()
        keys = kv[:, : self.hc_mult * self.dim].view(-1, self.hc_mult, self.dim).float()
        val = kv[:, self.hc_mult * self.dim :].unsqueeze(1).float()
        h_rms = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + self.eps)
        k_rms = torch.rsqrt(keys.square().mean(dim=-1, keepdim=True) + self.eps)
        dot = (
            (h * self.q_weight.float() * self.k_weight.float() * keys).sum(dim=-1, keepdim=True)
            * h_rms
            * k_rms
            * (self.dim**-0.5)
        )
        gate_in = torch.sqrt(torch.clamp(dot.abs(), min=self.clamp_value))
        gate_in = torch.where(dot < 0.0, -gate_in, gate_in)
        gate = torch.sigmoid(gate_in)
        if token_mask is not None:
            gate = torch.where(token_mask.view(-1, 1, 1), gate, torch.zeros_like(gate))
        return (h + gate * val).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        staged_rows_bf16: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse pre-gathered ``staged_rows_bf16 [T, n_hash_cols * head_dim]`` into mHC stream."""
        kv = self.forward_wkv(staged_rows_bf16)  # [T, (hc_mult + 1) * dim]
        return self.forward_post_wkv(hidden_states, kv, token_mask)


def _call_layer_wkv(
    mod: Any,
    rows: torch.Tensor,
    max_ctas: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None and isinstance(mod, KeelEngramFusionLayer):
        return mod.forward_wkv(rows, out=out, max_ctas=max_ctas)
    fwd = getattr(mod, "forward_wkv", None)
    kv = fwd(rows, max_ctas=max_ctas) if fwd is not None else mod.wkv(rows)
    if out is not None:
        out.copy_(kv)
        return out
    return kv


def _op_supports_arity(op: Any, min_args: int) -> bool:
    if op is None:
        return False
    schema = getattr(op, "_schema", None)
    if schema is not None:
        args = getattr(schema, "arguments", None)
        if args is not None:
            return len(args) >= min_args
    default_overload = getattr(op, "default", None)
    if default_overload is not None:
        schema = getattr(default_overload, "_schema", None)
        if schema is not None:
            args = getattr(schema, "arguments", None)
            if args is not None:
                return len(args) >= min_args
    return False


def _serialize_record272(fn):
    @wraps(fn)
    def locked(self, *args, **kwargs):
        with self.record272_lock:
            return fn(self, *args, **kwargs)

    return locked


record272_capture_fences: ContextVar[list | None] = ContextVar(
    "record272_capture_fences", default=None
)


def _normalize_device(dev: torch.device | str) -> torch.device:
    d = dev if isinstance(dev, torch.device) else torch.device(dev)
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return d


def _seq_len(x: Sequence[Any] | np.ndarray | torch.Tensor) -> int:
    return int(x.numel()) if isinstance(x, torch.Tensor) else int(len(x))


def _seq_len_1d(x: Sequence[Any] | np.ndarray | torch.Tensor, name: str) -> int:
    if isinstance(x, torch.Tensor):
        if x.ndim != 1:
            raise ValueError(f"{name} must be 1D (got shape {tuple(x.shape)})")
        return int(x.numel())
    if isinstance(x, np.ndarray):
        if x.ndim != 1:
            raise ValueError(f"{name} must be 1D (got shape {x.shape})")
        return int(x.size)
    return int(len(x))


@dataclass(frozen=True)
class Record272MixedGather:
    """Parameters for single-CTA mixed host+draft/ragged Record272 token assembly."""

    gather_op: Callable[..., None]
    draft_tokens_ws: torch.Tensor
    req_slot_ids: torch.Tensor
    is_draft_flags: Sequence[bool]
    member_tokens: Sequence[Sequence[int]]
    max_qlen: int
    uniform_qlen: bool
    max_draft_cols: int | None = None


class KeelEngramController:
    """Async H2D staging & GPU fusion controller backed by external ``keel-engram-host``."""

    _rec272_read_done_ptr: int = 0
    _rec272_rows_cap: int = 0
    _rec272_cached_draft_ws: torch.Tensor | None = None
    _rec272_cached_draft_ws_shape: tuple[int, int] = (0, 0)
    _rec272_submit_b1_op: Any = None

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig | None,
        *,
        max_batch_tokens: int,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        device = _normalize_device(device)
        self.device = device
        self._p2p_dma_handle: int = -1
        self.layer_ids: tuple[int, ...] = cfg.engram_layer_ids
        self.layer_index: dict[int, int] = {
            lid: idx for idx, lid in enumerate(self.layer_ids)
        }
        raw = cfg.engram_raw_config or {}
        max_ngram = int(raw.get("engram_max_ngram_size", 4))
        n_heads = int(raw.get("engram_n_heads", 8))
        self.n_hash_cols = max(1, (max_ngram - 1) * n_heads)
        self.head_dim = int(raw.get("engram_head_dim", 128))

        self.layers: dict[int, KeelEngramFusionLayer] = {}
        if self.layer_ids and vllm_config is not None:
            for lid in self.layer_ids:
                self.layers[lid] = KeelEngramFusionLayer(
                    cfg,
                    vllm_config,
                    n_hash_cols=self.n_hash_cols,
                    head_dim=self.head_dim,
                    prefix=f"layers.{lid}.engram",
                )

        self._h2d_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device, priority=_engram_aux_stream_priority())
            if device.type == "cuda"
            else None
        )
        # Separate normal-priority stream for Layer 14's wide Layers 2..13 overlap window so
        # large-batch wkv(L14) never preempts main-stream TP all-reduces while Layer 1 keeps
        # high priority inside the tight Layer-0 window.
        self._wkv_l14_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device, priority=0)
            if device.type == "cuda"
            else None
        )
        self._h2d_done: torch.cuda.Event | None = (
            torch.cuda.Event() if device.type == "cuda" else None
        )
        self._static_reuse_ev: torch.cuda.Event | None = (
            torch.cuda.Event() if device.type == "cuda" else None
        )
        if self._h2d_stream is not None:
            # Materialize underlying cudaEvent_t handles once before first step / capture.
            if self._h2d_done is not None:
                self._h2d_done.record(self._h2d_stream)
            if self._static_reuse_ev is not None:
                self._static_reuse_ev.record(self._h2d_stream)
        self._layer_h2d_done: dict[int, torch.cuda.Event] = (
            {lid: torch.cuda.Event() for lid in self.layer_ids}
            if device.type == "cuda"
            else {}
        )
        self._wkv_fork: dict[int, torch.cuda.Event] = (
            {lid: torch.cuda.Event() for lid in self.layer_ids}
            if device.type == "cuda"
            else {}
        )
        self._wkv_done: dict[int, torch.cuda.Event] = (
            {lid: torch.cuda.Event() for lid in self.layer_ids}
            if device.type == "cuda"
            else {}
        )
        self._wkv_outputs: dict[int, torch.Tensor] = {}
        self._wkv_allgathered: set[int] = set()
        self._active_rows: torch.Tensor | None = None  # [num_layers, T, n_hash_cols * head_dim] bf16
        self._active_fp8_rows: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._direct_fp8_active: bool = False
        self._active_mask: torch.Tensor | None = None  # [T] bool
        self._tp_shard_state: dict[str, Any] | None = None
        self._prefill_step_src: dict[str, Any] | None = None
        self._layers_consumed: set[int] = set()
        self._h2d_waited: bool = True
        self._main_h2d_waited: bool = True
        self._static_h2d_pending: bool = False
        self._layer_h2d_enqueued: set[int] = set()
        self._layer_h2d_waited: set[int] = set()
        self._deferred_layer_state: dict[str, Any] | None = None
        self._h2d_trace: list[tuple[str, int]] = []
        self.max_batch_tokens = max_batch_tokens

        # Dual-buffered (ping-pong) per-stream staging buffers so two overlapped
        # prefill_depth2 steps never clobber each other's pinned/device staging.
        self._h2d_buf_lane: int = 0
        self._h2d_packed_dev: torch.Tensor | None = None
        self._h2d_packed_dev_lanes: list[torch.Tensor | None] = [None, None]
        self._static_packed_dev: torch.Tensor | None = None
        self._row_idx_pin: torch.Tensor | None = None
        self._row_idx_dev: torch.Tensor | None = None
        self._row_idx_pin_lanes: list[torch.Tensor | None] = [None, None]
        self._row_idx_dev_lanes: list[torch.Tensor | None] = [None, None]
        self._mask_pin: torch.Tensor | None = None
        self._mask_tmp_dev: torch.Tensor | None = None
        self._mask_pin_lanes: list[torch.Tensor | None] = [None, None]
        self._mask_tmp_dev_lanes: list[torch.Tensor | None] = [None, None]
        self._mask_h2d_events = [
            torch.cuda.Event() if device.type == "cuda" else None for _ in range(2)
        ]
        self._cpu_gather_h2d_ev_lanes: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if device.type == "cuda" else None for _ in range(2)
        ]
        self._cpu_gather_h2d_pending_lanes: list[bool] = [False, False]

        # 4-slot CUDA pinned ring buffer for zero-stall 1-call `engram_stage_static_from_host`
        # (eliminates pageable cudaMemcpy stalls when memfd mmap is not cudaHostRegister'd).
        self._stage_ring_rows_pin: list[torch.Tensor | None] = [None, None, None, None]
        self._stage_ring_mask_pin: list[torch.Tensor | None] = [None, None, None, None]
        self._stage_ring_ev: list[torch.cuda.Event] = (
            [torch.cuda.Event() for _ in range(4)] if device.type == "cuda" else []
        )
        if self._h2d_stream is not None:
            for _ev in self._stage_ring_ev:
                _ev.record(self._h2d_stream)
        self._stage_ring_used: list[bool] = [False, False, False, False]
        self._stage_ring_idx: int = 0
        self._stage_dummy_dev: torch.Tensor | None = (
            torch.empty((1,), dtype=torch.uint8, device=device)
            if device.type == "cuda"
            else None
        )

        # Worker-local Record272 direct SHM lookup + Layer-0 async window hiding state.
        self._record272_lookup: Record272ShmLookup | None = None
        self._rec272_rows_pin: torch.Tensor | None = None
        self._rec272_mask_pin: torch.Tensor | None = None
        self._rec272_ready_flags_pin: torch.Tensor | None = None
        self._rec272_target_seq_pin: torch.Tensor | None = None
        self._rec272_target_seq_np: np.ndarray | None = None
        self._rec272_num_active_pin: torch.Tensor | None = None
        self._rec272_num_active_np: np.ndarray | None = None
        self._rec272_tokens_d2h_pin: torch.Tensor | None = None
        self._rec272_tokens_d2h_pin_np: np.ndarray | None = None
        self._rec272_first_pin: torch.Tensor | None = None
        self._rec272_first_pin_np: np.ndarray | None = None
        self._rec272_buffers_pinned: bool = False
        self._rec272_copy_and_record_op = (
            getattr(torch.ops.keel_deepseek_v41, "cuda_copy_and_record", None)
            if device.type == "cuda"
            else None
        )
        self._rec272_native_gather_op = (
            getattr(torch.ops.keel_deepseek_v41, "engram_gather_rec272_tokens_to_pinned", None)
            if device.type == "cuda"
            else None
        )
        self._rec272_native_gather_supports_event: bool = _op_supports_arity(
            self._rec272_native_gather_op, 9
        )
        self._rec272_is_draft_pin: torch.Tensor | None = None
        self._rec272_qstarts_pin: torch.Tensor | None = None
        self.record272_lock = threading.RLock()
        self.record272_input_lane = 0
        self._rec272_d2h_events = (
            (torch.cuda.Event(), torch.cuda.Event()) if device.type == "cuda" else ()
        )
        self._rec272_d2h_ev_ptrs: list[int] = [0, 0]
        self._rec272_gather_ev = torch.cuda.Event() if device.type == "cuda" else None
        self._rec272_replay_fence: torch.cuda.Event | None = None
        self._rec272_tail_fence: torch.cuda.Event | None = None
        self._rec272_token_read: torch.cuda.Event | None = None
        self._rec272_seq: int = 0
        self._rec272_last_job_id: int = 0
        self._rec272_job_owner: Record272ShmLookup | None = None
        self._rec272_read_done: torch.cuda.Event | None = None
        self._rec272_read_done_ptr: int = 0
        self._rec272_rows_cap: int = 0
        self._rec272_cached_draft_ws: torch.Tensor | None = None
        self._rec272_cached_draft_ws_shape: tuple[int, int] = (0, 0)
        self._rec272_submit_b1_op = (
            getattr(torch.ops.keel_deepseek_v41, "engram_record272_submit_b1_async", None)
            if device.type == "cuda"
            else None
        )
        self._rec272_async_pending: bool = False
        self._static_async_rec272: bool = False
        self._static_direct_fp8_active: bool = False
        self._static_fp8_bufs: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._rec272_waited_layers: set[int] = set()
        self._rec272_pin_locked: bool = False
        # Keep replaced zero-copy pinned buffers alive until CUDA Graphs are cleared.
        self._retired_pin_refs: list[torch.Tensor] = []

    def clear_retired_pin_refs(self) -> None:
        """Release retired pinned buffers after captured CUDA Graphs are cleared."""
        self._retired_pin_refs.clear()
        self._rec272_pin_locked = False

    def sync_pending_static_h2d_on_current_stream(self) -> None:
        """Fence any pending async static-Engram H2D work onto the caller's CUDA stream."""
        if (
            self.device.type == "cuda"
            and self._h2d_done is not None
            and (self._static_h2d_pending or not self._h2d_waited)
            and not torch.cuda.is_current_stream_capturing()
        ):
            torch.cuda.current_stream(self.device).wait_event(self._h2d_done)
            self._static_h2d_pending = False
            self._h2d_waited = True

    @property
    def enabled(self) -> bool:
        return bool(self.layers)

    @property
    def wkv_is_replicated(self) -> bool:
        """True when all Engram wkv projections are replicated (zero NCCL, CG fork-join safe)."""
        return all(getattr(mod, "wkv_is_replicated", False) for mod in self.layers.values())

    @property
    def has_record272_lookup(self) -> bool:
        return self._record272_lookup is not None

    @_serialize_record272
    def attach_record272_lookup(self, lookup: Record272ShmLookup) -> None:
        """Attach a worker-local Record272 SHM table lookup for zero-UDS Layer-0 hiding."""
        self.detach_record272_lookup()
        self._record272_lookup = lookup
        if self.device.type == "cuda":
            self._ensure_rec272_pin_buffers(max(64, int(self.max_batch_tokens)))

    @_serialize_record272
    def detach_record272_lookup(self) -> None:
        self._acquire_record272_staging()
        self._record272_lookup = None
        self._static_async_rec272 = False
        self._static_direct_fp8_active = False

    def snapshot_small_t_fp8_weights(self) -> None:
        """Snapshot FP8 weights for all Engram wkv layers before BF16 load-time dequant."""
        for mod in self.layers.values():
            if hasattr(mod, "snapshot_small_t_fp8_weights"):
                mod.snapshot_small_t_fp8_weights()
        if self.device.type == "cuda":
            _ensure_native_engram_ops()
            if _NATIVE_ENGRAM_WKV_PREPARE is not None:
                _NATIVE_ENGRAM_WKV_PREPARE()

    def prepare_fused_weights(self) -> None:
        for mod in self.layers.values():
            mod.prepare_fused_weight()

    def _ensure_rec272_pin_buffers(self, cap_tokens: int) -> None:
        """Allocate fixed-address CUDA pinned buffers for zero-copy Record272 Layer-0 hiding."""
        n_layers = max(1, len(self.layer_ids))
        pin = self.device.type == "cuda"
        need_alloc = (
            self._rec272_rows_pin is None
            or self._rec272_rows_pin.shape[0] < n_layers
            or self._rec272_rows_pin.shape[1] < cap_tokens
            or self._rec272_rows_pin.shape[2] != self.n_hash_cols
        )
        if need_alloc:
            if pin and (torch.cuda.is_current_stream_capturing() or self._rec272_pin_locked):
                cur_cap = 0 if self._rec272_rows_pin is None else int(self._rec272_rows_pin.shape[1])
                raise RuntimeError(
                    f"Record272 pinned buffers cannot grow during or after CUDA Graph capture "
                    f"(need {cap_tokens}, have {cur_cap}); pre-size before capture"
                )
            eff_cap = max(int(cap_tokens), int(self.max_batch_tokens) * 3, 4096)
            for old_pin in (
                self._rec272_rows_pin,
                self._rec272_mask_pin,
                self._rec272_tokens_d2h_pin,
                self._rec272_first_pin,
                self._rec272_is_draft_pin,
                self._rec272_qstarts_pin,
            ):
                if old_pin is not None:
                    self._retired_pin_refs.append(old_pin)
            self._rec272_rows_pin = torch.zeros(
                (n_layers, eff_cap, self.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES),
                dtype=torch.uint8,
                pin_memory=pin,
            )
            self._rec272_rows_cap = eff_cap
            self._rec272_mask_pin = torch.zeros(
                (eff_cap,), dtype=torch.bool, pin_memory=pin
            )
            self._rec272_tokens_d2h_pin = torch.zeros(
                (2, eff_cap), dtype=torch.int32, pin_memory=pin
            )
            self._rec272_tokens_d2h_pin_np = self._rec272_tokens_d2h_pin.numpy()
            self._rec272_first_pin = torch.empty(
                (2, eff_cap), dtype=torch.int32, pin_memory=pin
            )
            self._rec272_first_pin_np = self._rec272_first_pin.numpy()
            self._rec272_buffers_pinned = bool(pin)
            self._rec272_is_draft_pin = torch.zeros(
                (2, eff_cap), dtype=torch.uint8, pin_memory=pin
            )
            self._rec272_qstarts_pin = torch.zeros(
                (2, eff_cap + 1), dtype=torch.int32, pin_memory=pin
            )
        if self._rec272_ready_flags_pin is None or self._rec272_ready_flags_pin.numel() < n_layers:
            if self._rec272_ready_flags_pin is not None:
                self._retired_pin_refs.append(self._rec272_ready_flags_pin)
            self._rec272_ready_flags_pin = torch.zeros(
                (n_layers,), dtype=torch.int32, pin_memory=pin
            )
        if self._rec272_target_seq_pin is None:
            self._rec272_target_seq_pin = torch.zeros(
                (1,), dtype=torch.int32, pin_memory=pin
            )
            self._rec272_target_seq_np = self._rec272_target_seq_pin.numpy()
        if self._rec272_num_active_pin is None:
            self._rec272_num_active_pin = torch.zeros(
                (1,), dtype=torch.int32, pin_memory=pin
            )
            self._rec272_num_active_np = self._rec272_num_active_pin.numpy()

    @_serialize_record272
    def reset_async_record272_for_capture(self) -> None:
        """Set target_seq=0 so CUDA Graph warmup/capture or zero-lookup passes wait-flag with zero spin."""
        if self.device.type != "cuda" or not torch.cuda.is_current_stream_capturing():
            self._acquire_record272_staging()
        self._ensure_rec272_pin_buffers(max(64, int(self.max_batch_tokens)))
        assert self._rec272_target_seq_pin is not None
        assert self._rec272_num_active_pin is not None
        self._rec272_target_seq_pin[0] = 0
        self._rec272_num_active_pin[0] = 0
        self._rec272_async_pending = False

    def order_record272_token_reuse(self) -> None:
        """Order writes to the gather scratch after any outstanding side-stream copy."""
        done = self._rec272_token_read
        if done is not None and not done.query():
            torch.cuda.current_stream(self.device).wait_event(done)

    @_serialize_record272
    def begin_async_record272_step_b1(
        self,
        *,
        pos0: int,
        width: int,
        n_active: int,
        anchor_token: int,
        lookback_tokens: Sequence[int],
        draft_tokens_ws: torch.Tensor | None = None,
        draft_slot: int = -1,
        host_tokens: Sequence[int] = (),
        lookup: Record272ShmLookup | None = None,
    ) -> int | None:
        """Single-call native fast path for B=1 async Record272 submission."""
        return self._begin_async_record272_step_b1_unlocked(
            pos0=pos0,
            width=width,
            n_active=n_active,
            anchor_token=anchor_token,
            lookback_tokens=lookback_tokens,
            draft_tokens_ws=draft_tokens_ws,
            draft_slot=draft_slot,
            host_tokens=host_tokens,
            lookup=lookup,
        )

    def _begin_async_record272_step_b1_unlocked(
        self,
        *,
        pos0: int,
        width: int,
        n_active: int,
        anchor_token: int,
        lookback_tokens: Sequence[int],
        draft_tokens_ws: torch.Tensor | None = None,
        draft_slot: int = -1,
        host_tokens: Sequence[int] = (),
        lookup: Record272ShmLookup | None = None,
    ) -> int | None:
        """Caller must hold ``self.record272_lock``."""
        eff_lookup = lookup if lookup is not None else self._record272_lookup
        if eff_lookup is None or self.device.type != "cuda":
            return None
        submit_b1 = self._rec272_submit_b1_op
        if submit_b1 is None:
            _ensure_native_engram_ops()
            submit_b1 = _NATIVE_RECORD272_SUBMIT_B1_ASYNC
            self._rec272_submit_b1_op = submit_b1
        handle = getattr(eff_lookup, "_native_handle", -1)
        if submit_b1 is None or handle < 0 or width < 1 or not (0 <= n_active <= width):
            return None
        if (
            self._rec272_rows_cap < width
            or self._rec272_rows_pin is None
            or self._rec272_mask_pin is None
            or self._rec272_ready_flags_pin is None
            or self._rec272_target_seq_pin is None
            or self._rec272_num_active_pin is None
            or self._rec272_tokens_d2h_pin is None
            or not self._rec272_buffers_pinned
        ):
            return None
        next_seq = self._rec272_seq + 1
        if next_seq >= 0x7FFF_FFFE:
            return None
        lane = self.record272_input_lane
        d2h_ev_ptr = 0
        if draft_slot >= 0:
            if draft_tokens_ws is not self._rec272_cached_draft_ws:
                if (
                    draft_tokens_ws is None
                    or not draft_tokens_ws.is_cuda
                    or _normalize_device(draft_tokens_ws.device) != self.device
                ):
                    return None
                self._rec272_cached_draft_ws = draft_tokens_ws
                self._rec272_cached_draft_ws_shape = (
                    int(draft_tokens_ws.size(0)),
                    int(draft_tokens_ws.size(1)),
                )
            ws_n0, ws_n1 = self._rec272_cached_draft_ws_shape
            if draft_slot >= ws_n0 or ws_n1 < width - 1:
                return None
            d2h_ev_ptr = self._rec272_d2h_ev_ptrs[lane]
            if d2h_ev_ptr == 0:
                return None
        rd_ev = self._rec272_read_done
        if rd_ev is None:
            rd_ev_ptr = 0
        else:
            rd_ev_ptr = self._rec272_read_done_ptr
            if rd_ev_ptr == 0:
                rd_ev_ptr = int(rd_ev.cuda_event)
                self._rec272_read_done_ptr = rd_ev_ptr
                if rd_ev_ptr == 0:
                    return None
        prev_job_id = 0
        if self._rec272_job_owner is not None:
            if self._rec272_job_owner is eff_lookup:
                prev_job_id = self._rec272_last_job_id
            else:
                self._rec272_job_owner.wait_async(self._rec272_last_job_id)
                self._rec272_last_job_id = 0
                self._rec272_job_owner = None
        # Keep prior job ownership intact if submission raises before retiring it;
        # waiting on an already-retired job id is idempotent.
        job_id = int(
            submit_b1(
                handle,
                int(pos0),
                int(width),
                int(n_active),
                int(anchor_token),
                lookback_tokens,
                draft_tokens_ws if draft_slot >= 0 else None,
                int(draft_slot),
                host_tokens if draft_slot < 0 else (),
                self._rec272_tokens_d2h_pin,
                lane,
                d2h_ev_ptr,
                rd_ev_ptr,
                self._rec272_rows_pin,
                self._rec272_mask_pin,
                self._rec272_ready_flags_pin,
                self._rec272_target_seq_pin,
                self._rec272_num_active_pin,
                next_seq,
                prev_job_id,
            )
        )
        if draft_slot >= 0:
            self._rec272_token_read = self._rec272_d2h_events[lane]
        self._rec272_seq = next_seq
        self._rec272_replay_fence = None
        if job_id > 0:
            self._rec272_last_job_id = job_id
            self._rec272_job_owner = eff_lookup
            self.record272_input_lane = lane ^ 1
        self._rec272_async_pending = True
        return job_id

    @_serialize_record272
    def begin_async_record272_step(
        self,
        query_starts: Sequence[int] | np.ndarray | torch.Tensor,
        positions: Sequence[int] | np.ndarray | torch.Tensor,
        lookback_tokens: Sequence[int] | np.ndarray | torch.Tensor,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        num_reqs: int | None = None,
        lookup: Record272ShmLookup | None = None,
        async_d2h_stream: torch.cuda.Stream | None = None,
        draft_gather: tuple[Callable, torch.Tensor, torch.Tensor, int] | None = None,
        mixed_gather: Record272MixedGather | None = None,
        draft_slot_b1: int | None = None,
    ) -> int:
        """Overlap input DMA with slab retirement and lookup with Layer 0.

        Contract for token/request counts:
        - ``request_count`` is the number of requests (``len(query_starts) - 1``,
          allowing ``0`` when ``query_starts == [0]`` and ``tokens`` is empty).
        - ``token_rows`` is the total number of tokens to gather (``query_starts[-1]``
          for ``mixed_gather`` / plain lookup, or ``request_count * width`` for
          ``draft_gather``).
        - ``num_reqs`` (optional) sets the active token row count ``n_active``
          consumed by dynamic GPU dequantization in ``[0, token_rows]``; ``None``
          defaults to ``token_rows``.
        """
        eff_lookup = lookup if lookup is not None else self._record272_lookup
        if eff_lookup is None:
            raise RuntimeError("No Record272ShmLookup attached to KeelEngramController")

        self_dev = self.device
        if async_d2h_stream is not None and _normalize_device(async_d2h_stream.device) != self_dev:
            raise RuntimeError(
                f"begin_async_record272_step: async_d2h_stream must be on {self_dev} "
                f"(got {async_d2h_stream.device})"
            )
        if isinstance(tokens, torch.Tensor) and tokens.is_cuda:
            if _normalize_device(tokens.device) != self_dev:
                raise RuntimeError(
                    f"begin_async_record272_step: tokens must be on {self_dev} "
                    f"(got {tokens.device})"
                )

        token_rows = _seq_len_1d(tokens, "tokens")
        qstarts_len = _seq_len_1d(query_starts, "query_starts")
        pos_len = _seq_len_1d(positions, "positions")
        lb_len = _seq_len_1d(lookback_tokens, "lookback_tokens")
        request_count = qstarts_len - 1
        if draft_gather is not None:
            gather, drafts, slots, width = draft_gather
            if self_dev.type == "cuda":
                if not drafts.is_cuda or _normalize_device(drafts.device) != self_dev:
                    raise RuntimeError(
                        f"begin_async_record272_step: draft_tokens must be on {self_dev} "
                        f"(got {drafts.device})"
                    )
                if slots.is_cuda and _normalize_device(slots.device) != self_dev:
                    raise RuntimeError(
                        f"begin_async_record272_step: req_slot_ids must be on {self_dev} "
                        f"(got {slots.device})"
                    )
            if width < 1 or slots.numel() != token_rows:
                raise ValueError("invalid Record272 gather geometry")
            if drafts.dim() != 2 or drafts.stride(1) != 1 or drafts.dtype != torch.int32 or drafts.size(1) < width - 1:
                raise ValueError("invalid Record272 gather draft_tokens shape/dtype")
            if slots.dim() != 1 or not slots.is_contiguous() or slots.dtype != torch.int32:
                raise ValueError("invalid Record272 gather req_slot_ids shape/dtype")
            request_count = int(slots.numel())
            token_rows *= width
            if qstarts_len != request_count + 1:
                raise ValueError("invalid Record272 gather query_starts prefix")
            if type(query_starts) is torch.Tensor and query_starts.device.type == "cpu":
                qs_np = query_starts.numpy()
                if int(qs_np[0]) != 0:
                    raise ValueError("invalid Record272 gather query_starts prefix")
                if request_count == 1:
                    if int(qs_np[1]) != width:
                        raise ValueError("invalid uniform Record272 gather query_starts")
                else:
                    for _b in range(1, request_count + 1):
                        if int(qs_np[_b]) != _b * width:
                            raise ValueError("invalid uniform Record272 gather query_starts")
            else:
                if int(query_starts[0]) != 0:
                    raise ValueError("invalid Record272 gather query_starts prefix")
                for _b in range(request_count + 1):
                    if int(query_starts[_b]) != _b * width:
                        raise ValueError("invalid uniform Record272 gather query_starts")
        elif mixed_gather is not None:
            if self_dev.type == "cuda":
                if (
                    not mixed_gather.draft_tokens_ws.is_cuda
                    or _normalize_device(mixed_gather.draft_tokens_ws.device) != self_dev
                ):
                    raise RuntimeError(
                        f"begin_async_record272_step: draft_tokens_ws must be on {self_dev} "
                        f"(got {mixed_gather.draft_tokens_ws.device})"
                    )
                if (
                    mixed_gather.req_slot_ids.is_cuda
                    and _normalize_device(mixed_gather.req_slot_ids.device) != self_dev
                ):
                    raise RuntimeError(
                        f"begin_async_record272_step: req_slot_ids must be on {self_dev} "
                        f"(got {mixed_gather.req_slot_ids.device})"
                    )
            if (
                mixed_gather.max_qlen < 1
                or mixed_gather.draft_tokens_ws.dim() != 2
                or mixed_gather.draft_tokens_ws.stride(1) != 1
                or mixed_gather.draft_tokens_ws.dtype != torch.int32
            ):
                raise ValueError("invalid Record272 mixed gather draft_tokens_ws shape/dtype")
            if (
                mixed_gather.req_slot_ids.dim() != 1
                or not mixed_gather.req_slot_ids.is_contiguous()
                or mixed_gather.req_slot_ids.dtype != torch.int32
            ):
                raise ValueError("invalid Record272 mixed gather req_slot_ids shape/dtype")
            request_count = int(mixed_gather.req_slot_ids.numel())
            if (
                request_count != token_rows
                or len(mixed_gather.is_draft_flags) != request_count
                or len(mixed_gather.member_tokens) != request_count
            ):
                raise ValueError("invalid Record272 mixed gather geometry")
            if qstarts_len != request_count + 1 or int(query_starts[0]) != 0:
                raise ValueError("invalid Record272 mixed gather query_starts prefix")
            actual_max_draft_cols = 0
            for _b in range(request_count):
                r0 = int(query_starts[_b])
                r1 = int(query_starts[_b + 1])
                seg = r1 - r0
                if mixed_gather.uniform_qlen:
                    if seg != mixed_gather.max_qlen or r0 != _b * mixed_gather.max_qlen:
                        raise ValueError("invalid uniform Record272 mixed gather query_starts")
                elif seg < 1 or seg > mixed_gather.max_qlen:
                    raise ValueError(
                        f"invalid ragged Record272 segment length {seg} at request {_b}"
                    )
                if len(mixed_gather.member_tokens[_b]) != seg:
                    raise ValueError(
                        f"member_tokens length mismatch at request {_b}: "
                        f"got {len(mixed_gather.member_tokens[_b])}, expected {seg}"
                    )
                if mixed_gather.is_draft_flags[_b] and seg - 1 > actual_max_draft_cols:
                    actual_max_draft_cols = seg - 1
            eff_draft_cols = actual_max_draft_cols
            if mixed_gather.max_draft_cols is not None:
                req_draft_cols = int(mixed_gather.max_draft_cols)
                if (
                    req_draft_cols < actual_max_draft_cols
                    or req_draft_cols > mixed_gather.max_qlen - 1
                ):
                    raise ValueError(
                        f"invalid Record272 mixed gather "
                        f"max_draft_cols={req_draft_cols} "
                        f"(actual={actual_max_draft_cols}, "
                        f"max_qlen={mixed_gather.max_qlen})"
                    )
                eff_draft_cols = req_draft_cols
            if mixed_gather.draft_tokens_ws.size(1) < eff_draft_cols:
                raise ValueError(
                    "invalid Record272 mixed gather draft_tokens_ws shape/dtype"
                )
            token_rows = int(query_starts[request_count])
        else:
            if qstarts_len < 1 or (token_rows > 0 and qstarts_len < 2) or int(query_starts[0]) != 0:
                raise ValueError("invalid Record272 query_starts prefix")
            if int(query_starts[request_count]) != token_rows:
                raise ValueError("invalid Record272 query_starts total")

        if pos_len != token_rows:
            raise ValueError(
                f"begin_async_record272_step: positions length ({pos_len}) != token_rows ({token_rows})"
            )
        hasher = getattr(eff_lookup, "hasher", None)
        if hasher is not None:
            expected_lb = request_count * int(hasher.lookback_depth)
            if lb_len != expected_lb:
                raise ValueError(
                    f"begin_async_record272_step: lookback_tokens length ({lb_len}) != {expected_lb}"
                )
        if num_reqs is not None and (int(num_reqs) < 0 or int(num_reqs) > token_rows):
            raise ValueError(
                f"begin_async_record272_step: num_reqs ({num_reqs}) must be in [0, {token_rows}]"
            )
        n_active = token_rows if num_reqs is None else int(num_reqs)
        cap = max(token_rows, n_active, 1)
        if self._rec272_rows_pin is None or self._rec272_rows_pin.shape[1] < cap:
            self._acquire_record272_staging()
            self._ensure_rec272_pin_buffers(cap)
        assert self._rec272_rows_pin is not None
        assert self._rec272_mask_pin is not None
        assert self._rec272_ready_flags_pin is not None
        assert self._rec272_target_seq_pin is not None
        assert self._rec272_num_active_pin is not None
        assert self._rec272_tokens_d2h_pin is not None

        # Only input DMA and CPU metadata alternate. The graph reads a single
        # fixed-address output slab, including its mask, flags and target.
        lane = self.record272_input_lane
        d2h_ev: torch.cuda.Event | None = None
        tok_arg: Any = tokens
        if draft_gather is not None:
            # Metadata and Draft are ordered on the submission stream. Only the
            # native CPU worker needs a completion event for the mapped writes.
            assert self._rec272_first_pin is not None
            first = self._rec272_first_pin[lane, :request_count]
            tok_arg = self._rec272_tokens_d2h_pin[lane, :token_rows]
            if not self._rec272_buffers_pinned and (not first.is_pinned() or not tok_arg.is_pinned()):
                raise RuntimeError("Record272 gather requires pinned host buffers")
            d2h_ev = self._rec272_d2h_events[lane]
            # A timed-out lookup can leave this lane's GPU writes in flight
            # even after the opposite lane becomes the most recent reader.
            if not d2h_ev.query():
                d2h_ev.synchronize()
            ev_ptr = self._rec272_d2h_ev_ptrs[lane]
            native_gather = self._rec272_native_gather_op
            if native_gather is None:
                native_gather = getattr(
                    torch.ops.keel_deepseek_v41, "engram_gather_rec272_tokens_to_pinned", None
                )
                self._rec272_native_gather_op = native_gather
                self._rec272_native_gather_supports_event = _op_supports_arity(
                    native_gather, 9
                )
            gather_supports_event = getattr(
                self, "_rec272_native_gather_supports_event", False
            )
            copy_rec_op = self._rec272_copy_and_record_op
            if copy_rec_op is None and self_dev.type == "cuda":
                copy_rec_op = getattr(
                    torch.ops.keel_deepseek_v41, "cuda_copy_and_record", None
                )
                self._rec272_copy_and_record_op = copy_rec_op
            if (
                request_count == 1
                and draft_slot_b1 is not None
                and width >= 2
                and 0 <= draft_slot_b1 < drafts.size(0)
                and gather is native_gather
                and copy_rec_op is not None
                and self._rec272_tokens_d2h_pin_np is not None
            ):
                # Single-request fast path: write anchor on CPU and D2H only the
                # draft tokens via cudaMemcpyAsync (zero kernel launch or UVA lookup).
                self._rec272_tokens_d2h_pin_np[lane, 0] = int(tokens[0])
                dst_drafts = tok_arg[1:width]
                src_drafts = drafts[draft_slot_b1, : width - 1]
                if ev_ptr != 0:
                    copy_rec_op(dst_drafts, src_drafts, ev_ptr)
                else:
                    copy_rec_op(dst_drafts, src_drafts, 0)
                    d2h_ev.record(torch.cuda.current_stream(self_dev))
                    self._rec272_d2h_ev_ptrs[lane] = int(d2h_ev.cuda_event)
                self._rec272_token_read = d2h_ev
            else:
                if self._rec272_first_pin_np is not None:
                    self._rec272_first_pin_np[lane, :request_count] = tokens
                else:
                    first.numpy()[:] = tokens
                if ev_ptr != 0 and gather is native_gather and gather_supports_event:
                    gather(first, drafts, slots, tok_arg, None, 0, request_count, width - 1, ev_ptr)
                    self._rec272_token_read = d2h_ev
                else:
                    cur_stream = torch.cuda.current_stream(self_dev)
                    try:
                        gather(first, drafts, slots, tok_arg, None, 0, request_count, width - 1)
                    finally:
                        d2h_ev.record(cur_stream)
                        if ev_ptr == 0:
                            self._rec272_d2h_ev_ptrs[lane] = int(d2h_ev.cuda_event)
                        self._rec272_token_read = d2h_ev
        elif mixed_gather is not None:
            assert self._rec272_is_draft_pin is not None
            assert self._rec272_qstarts_pin is not None
            tok_arg = self._rec272_tokens_d2h_pin[lane, :token_rows]
            is_draft_t = self._rec272_is_draft_pin[lane, :request_count]
            if not tok_arg.is_pinned() or not is_draft_t.is_pinned():
                raise RuntimeError("Record272 mixed gather requires pinned host buffers")
            d2h_ev = self._rec272_d2h_events[lane]
            if not d2h_ev.query():
                d2h_ev.synchronize()
            tok_np = tok_arg.numpy()
            is_draft_np = is_draft_t.numpy()
            if mixed_gather.uniform_qlen:
                tok_2d = tok_np.reshape(request_count, mixed_gather.max_qlen)
                tok_2d[:, 0] = tokens
                for _b in range(request_count):
                    if mixed_gather.is_draft_flags[_b]:
                        is_draft_np[_b] = 1
                    else:
                        is_draft_np[_b] = 0
                        if mixed_gather.max_qlen > 1:
                            tok_2d[_b, 1:] = mixed_gather.member_tokens[_b][1:]
                qs_pin_arg = None
            else:
                qs_pin_arg = self._rec272_qstarts_pin[lane, : request_count + 1]
                qs_pin_arg.numpy()[:] = query_starts[: request_count + 1]
                for _b in range(request_count):
                    r0 = int(query_starts[_b])
                    tok_np[r0] = int(tokens[_b])
                    if mixed_gather.is_draft_flags[_b]:
                        is_draft_np[_b] = 1
                    else:
                        is_draft_np[_b] = 0
                        tail = mixed_gather.member_tokens[_b][1:]
                        if len(tail) > 0:
                            tok_np[r0 + 1 : r0 + 1 + len(tail)] = tail
            try:
                if _op_supports_arity(mixed_gather.gather_op, 10):
                    mixed_gather.gather_op(
                        mixed_gather.draft_tokens_ws,
                        mixed_gather.req_slot_ids,
                        is_draft_t,
                        qs_pin_arg,
                        tok_arg,
                        None,
                        0,
                        request_count,
                        mixed_gather.max_qlen,
                        eff_draft_cols,
                    )
                else:
                    mixed_gather.gather_op(
                        mixed_gather.draft_tokens_ws,
                        mixed_gather.req_slot_ids,
                        is_draft_t,
                        qs_pin_arg,
                        tok_arg,
                        None,
                        0,
                        request_count,
                        mixed_gather.max_qlen,
                    )
            finally:
                d2h_ev.record(torch.cuda.current_stream(self.device))
                self._rec272_token_read = d2h_ev
        elif (
            isinstance(tokens, torch.Tensor)
            and tokens.is_cuda
            and self.device.type == "cuda"
            and self._rec272_d2h_events
        ):
            cur_stream = torch.cuda.current_stream(self.device)
            d2h_stream = async_d2h_stream or self._h2d_stream or cur_stream
            tok_i32 = (
                tokens.reshape(-1)
                if tokens.dtype == torch.int32
                else tokens.reshape(-1).to(torch.int32)
            )
            dst_pin = self._rec272_tokens_d2h_pin[lane, :token_rows]
            d2h_ev = self._rec272_d2h_events[lane]
            # A failed submission can leave this input DMA in flight.
            if not d2h_ev.query():
                d2h_stream.wait_event(d2h_ev)
            if d2h_stream is not cur_stream:
                self._rec272_gather_ev.record(cur_stream)
                d2h_stream.wait_event(self._rec272_gather_ev)
                tok_i32.record_stream(d2h_stream)
            with torch.cuda.stream(d2h_stream):
                dst_pin.copy_(tok_i32, non_blocking=True)
                d2h_ev.record(d2h_stream)
            self._rec272_token_read = d2h_ev
            tok_arg = dst_pin

        self._acquire_record272_staging()
        self._rec272_seq += 1
        if self._rec272_seq >= 0x7FFF_FFFE:
            self._rec272_seq = 1
            self._rec272_ready_flags_pin.zero_()
        seq = self._rec272_seq
        if self._rec272_target_seq_np is not None and self._rec272_num_active_np is not None:
            self._rec272_target_seq_np[0] = seq
            self._rec272_num_active_np[0] = n_active
        else:
            self._rec272_target_seq_pin[0] = seq
            self._rec272_num_active_pin[0] = n_active
        try:
            job_id = eff_lookup.submit_async(
                query_starts,
                positions,
                lookback_tokens,
                tok_arg,
                self._rec272_rows_pin,
                self._rec272_mask_pin,
                self._rec272_ready_flags_pin,
                seq,
                cuda_d2h_event=d2h_ev,
            )
            if job_id < 0:
                raise RuntimeError("Record272 submission failed")
        except BaseException:
            self._rec272_target_seq_pin.zero_()
            self._rec272_num_active_pin.zero_()
            raise
        if job_id > 0:
            self._rec272_last_job_id = job_id
            self._rec272_job_owner = eff_lookup
            self.record272_input_lane = lane ^ 1
        self._rec272_async_pending = True
        return job_id

    @property
    def pending_record272_job(self) -> int:
        return self._rec272_last_job_id

    @_serialize_record272
    def wait_async_record272_step(self, job_id: int = 0) -> None:
        """Wait for the in-flight background C++ Record272 lookup job (if any)."""
        eff_id = job_id if job_id > 0 else self._rec272_last_job_id
        owner = self._rec272_job_owner
        if owner is not None and eff_id == self._rec272_last_job_id:
            owner.wait_async(eff_id)
            self._rec272_last_job_id = 0
            self._rec272_job_owner = None

    def _acquire_record272_staging(self) -> None:
        # The background writer can finish while a replay still reads the
        # pinned rows, ready flags and sequence number.
        self.wait_async_record272_step()
        if self._rec272_read_done is not None and not self._rec272_read_done.query():
            self._rec272_read_done.synchronize()
        self._rec272_replay_fence = None
        self._rec272_async_pending = False

    @_serialize_record272
    def record272_reads_submitted(self) -> None:
        """Fence the last GPU reader before a new lookup can write the slab."""
        if self.device.type == "cuda":
            event = self._rec272_replay_fence
            self._rec272_replay_fence = None
            if event is None:
                # Eager copies, failed replay and graphs without a complete join.
                if self._rec272_tail_fence is None:
                    self._rec272_tail_fence = torch.cuda.Event()
                event = self._rec272_tail_fence
                event.record(torch.cuda.current_stream(self.device))
            self._rec272_read_done = event
            self._rec272_read_done_ptr = int(event.cuda_event)
        self._rec272_async_pending = False

    def _ensure_packed_buf(self, attr: str, nbytes: int) -> torch.Tensor:
        if attr == "_h2d_packed_dev":
            lane = self._h2d_buf_lane
            buf = self._h2d_packed_dev_lanes[lane]
            if buf is None or buf.numel() < nbytes:
                cap = max(nbytes, 64 * 1024 if buf is None else buf.numel() * 2)
                buf = torch.empty((cap,), dtype=torch.uint8, device=self.device)
                self._h2d_packed_dev_lanes[lane] = buf
            self._h2d_packed_dev = buf
            return buf[:nbytes]
        buf = getattr(self, attr)
        if buf is None or buf.numel() < nbytes:
            cap = max(nbytes, 64 * 1024 if buf is None else buf.numel() * 2)
            buf = torch.empty((cap,), dtype=torch.uint8, device=self.device)
            setattr(self, attr, buf)
        return buf[:nbytes]

    def _ensure_row_idx_bufs(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        lane = self._h2d_buf_lane
        pin = self._row_idx_pin_lanes[lane]
        dev = self._row_idx_dev_lanes[lane]
        if pin is None or dev is None or pin.numel() < n:
            cap = max(n, 256 if pin is None else pin.numel() * 2)
            pin = torch.empty((cap,), dtype=torch.int32, pin_memory=True)
            dev = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self._row_idx_pin_lanes[lane] = pin
            self._row_idx_dev_lanes[lane] = dev
        self._row_idx_pin = pin
        self._row_idx_dev = dev
        return pin[:n], dev[:n]

    def _stage_gather_mask(
        self, mask: torch.Tensor, indices: torch.Tensor, dst: torch.Tensor
    ) -> None:
        # The row-index event precedes the mask DMA. Fence the mask separately
        # even when this rank has no local rows in a TP-sharded gather.
        lane = self._h2d_buf_lane
        done = self._mask_h2d_events[lane]
        if done is not None and not done.query():
            done.synchronize()
        n = dst.numel()
        pin = self._mask_pin_lanes[lane]
        if pin is None or pin.numel() < n:
            cap = max(n, 256 if pin is None else pin.numel() * 2)
            pin = torch.empty((cap,), dtype=torch.bool, pin_memory=dst.is_cuda)
            self._mask_pin_lanes[lane] = pin
        self._mask_pin = pin
        torch.index_select(mask, 0, indices, out=pin[:n])
        dst.copy_(pin[:n], non_blocking=True)
        if done is not None:
            done.record(torch.cuda.current_stream(self.device))

    def _ensure_mask_tmp_dev(self, n: int) -> torch.Tensor:
        lane = self._h2d_buf_lane
        dev = self._mask_tmp_dev_lanes[lane]
        if dev is None or dev.numel() < n:
            cap = max(n, 256 if dev is None else dev.numel() * 2)
            dev = torch.empty((cap,), dtype=torch.bool, device=self.device)
            self._mask_tmp_dev_lanes[lane] = dev
        self._mask_tmp_dev = dev
        return dev[:n]

    @staticmethod
    def _contiguous_slice_bounds(idx_cpu: torch.Tensor) -> tuple[int, int] | None:
        n = int(idx_cpu.numel())
        if n == 0:
            return (0, 0)
        start = int(idx_cpu[0].item())
        end = int(idx_cpu[-1].item()) + 1
        if end - start == n and bool(
            (idx_cpu == torch.arange(start, end, dtype=idx_cpu.dtype)).all().item()
        ):
            return (start, end)
        return None

    @staticmethod
    def _analyze_row_indices(
        row_indices: list[int] | torch.Tensor | None,
        num_tokens: int,
    ) -> tuple[str, list[int] | torch.Tensor | None, int, int, int]:
        """Classify ``row_indices`` without triggering any CUDA-to-host sync.

        Returns ``(kind, payload, span_start, span_end, num_selected)`` where ``kind`` is
        one of ``"all"``, ``"empty"``, ``"slice"``, ``"cpu_gather"``, or ``"gpu_gather"``.
        """
        if row_indices is None:
            return ("all", None, 0, num_tokens, num_tokens)

        if isinstance(row_indices, torch.Tensor):
            n = int(row_indices.numel())
            if n == 0:
                return ("empty", None, 0, 0, 0)
            if row_indices.is_cuda:
                idx_i32 = (
                    row_indices
                    if row_indices.dtype == torch.int32
                    else row_indices.to(torch.int32)
                )
                return ("gpu_gather", idx_i32, 0, num_tokens, n)
            idx_cpu = row_indices.detach().to(device="cpu", dtype=torch.long)
            min_idx = int(idx_cpu.min().item())
            max_idx = int(idx_cpu.max().item())
            if min_idx < 0 or max_idx >= num_tokens:
                raise ValueError(
                    f"Engram row_indices out of bounds [0, {num_tokens}): "
                    f"min={min_idx}, max={max_idx}"
                )
            bounds = KeelEngramController._contiguous_slice_bounds(idx_cpu)
            if bounds is not None:
                return ("slice", None, bounds[0], bounds[1], n)
            return ("cpu_gather", idx_cpu, min_idx, max_idx + 1, n)

        n = len(row_indices)
        if n == 0:
            return ("empty", None, 0, 0, 0)
        first = int(row_indices[0])
        last = int(row_indices[-1])
        is_contig = last - first + 1 == n
        if is_contig:
            for i, v in enumerate(row_indices):
                if v != first + i:
                    is_contig = False
                    break
        if is_contig:
            min_idx, max_idx = first, last
        else:
            min_idx = min(row_indices)
            max_idx = max(row_indices)
        if min_idx < 0 or max_idx >= num_tokens:
            raise ValueError(
                f"Engram row_indices out of bounds [0, {num_tokens}): "
                f"min={min_idx}, max={max_idx}"
            )
        if is_contig:
            return ("slice", None, first, last + 1, n)
        return ("cpu_gather", row_indices, min_idx, max_idx + 1, n)

    def _copy_pinned_packed_span(
        self,
        rows_cpu: torch.Tensor,
        s0: int,
        s1: int,
        n_layers: int,
        attr: str,
    ) -> torch.Tensor:
        """Async H2D copy of pinned ``rows_cpu[:n_layers, s0:s1]`` into resident GPU staging."""
        span_len = s1 - s0
        n_cols = rows_cpu.shape[2]
        bph = rows_cpu.shape[3]
        packed_dev = self._ensure_packed_buf(
            attr, n_layers * span_len * n_cols * bph
        ).view(n_layers, span_len, n_cols, bph)
        if s0 == 0 and s1 == rows_cpu.shape[1]:
            packed_dev.copy_(rows_cpu[:n_layers], non_blocking=True)
        else:
            for l_idx in range(n_layers):
                packed_dev[l_idx].copy_(rows_cpu[l_idx, s0:s1], non_blocking=True)
        return packed_dev

    def _stage_cpu_gather_indices(
        self,
        payload: list[int] | torch.Tensor,
        s0: int,
        n_rows: int,
    ) -> torch.Tensor:
        """Copy shifted gather indices into ping-pong pinned staging and launch async H2D."""
        lane = self._h2d_buf_lane
        ev = self._cpu_gather_h2d_ev_lanes[lane]
        if self._cpu_gather_h2d_pending_lanes[lane] and ev is not None:
            ev.synchronize()
            self._cpu_gather_h2d_pending_lanes[lane] = False
        pin_idx, dev_idx = self._ensure_row_idx_bufs(n_rows)
        if isinstance(payload, torch.Tensor):
            shifted = (payload[:n_rows] - s0).to(torch.int32)
            pin_idx.copy_(shifted)
        else:
            if s0 == 0:
                pin_idx.copy_(torch.tensor(payload[:n_rows], dtype=torch.int32))
            else:
                pin_idx.copy_(
                    torch.tensor([int(v) - s0 for v in payload[:n_rows]], dtype=torch.int32)
                )
        dev_idx.copy_(pin_idx, non_blocking=True)
        if ev is not None and self.device.type == "cuda":
            ev.record(torch.cuda.current_stream(self.device))
            self._cpu_gather_h2d_pending_lanes[lane] = True
        return dev_idx

    def _wait_event_on_stream(self, stream: Any, event: Any) -> None:
        """Wait on ``event`` from ``stream``, using ``cudaEventWaitExternal`` inside graph capture."""
        if (
            self.device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
            and _stream_wait_event_external(stream, event)
        ):
            return
        stream.wait_event(event)

    def _enqueue_deferred_layer_h2d(self, layer_id: int) -> None:
        """Stage + dequantize (or direct-FP8 convert) a single deferred Prefill Engram layer."""
        st = self._deferred_layer_state
        if st is None or layer_id in self._layer_h2d_enqueued:
            return
        l_idx = self.layer_index.get(layer_id)
        if l_idx is None or l_idx >= st["num_layers"] or self._active_rows is None:
            return

        rows_cpu = st["rows_cpu"]
        engram_ref = st["engram_ref"]
        kind = st["kind"]
        local_s0 = st["local_s0"]
        local_s1 = st["local_s1"]
        local_t = st["local_t"]
        use_native_cuda = st["use_native_cuda"]
        use_direct_fp8 = st["use_direct_fp8"]
        idx_dev = st["idx_dev"]
        idx_long_cpu = st["idx_long_cpu"]
        flat_dim = engram_ref.n_hash_cols * engram_ref.head_dim
        dst_2d = None if use_direct_fp8 else self._active_rows[l_idx]

        def _do_layer() -> None:
            if local_t == 0:
                if use_direct_fp8:
                    self._active_fp8_rows[l_idx] = (
                        torch.empty((0, flat_dim), dtype=torch.uint8, device=self.device),
                        torch.empty((flat_dim // 128, 0), dtype=torch.int32, device=self.device),
                        0,
                    )
                return
            if use_direct_fp8:
                assert _NATIVE_ENGRAM_PACKED_TO_FP8_K128 is not None
                packed_1l = self._copy_pinned_packed_span(
                    rows_cpu[l_idx : l_idx + 1], local_s0, local_s1, 1, "_h2d_packed_dev"
                )
                x_fp8, x_scales = _NATIVE_ENGRAM_PACKED_TO_FP8_K128(
                    packed_1l, int(engram_ref.head_dim), idx_dev, 0
                )
                self._active_fp8_rows[l_idx] = (x_fp8, x_scales, local_t)
            elif use_native_cuda:
                assert dst_2d is not None
                packed_1l = self._copy_pinned_packed_span(
                    rows_cpu[l_idx : l_idx + 1], local_s0, local_s1, 1, "_h2d_packed_dev"
                )
                dequant_packed_fp8_e8m0_to_bf16(
                    packed_1l,
                    engram_ref.head_dim,
                    row_indices=idx_dev,
                    out=dst_2d,
                    layer_idx=0,
                )
            elif kind in ("all", "slice"):
                assert dst_2d is not None
                src_slice = rows_cpu[l_idx, local_s0:local_s1]
                if engram_ref.format == 0:
                    packed_1l = torch.empty(
                        (1, local_t, engram_ref.n_hash_cols, engram_ref.bytes_per_head()),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    packed_1l[0].copy_(src_slice, non_blocking=True)
                    dequant_packed_fp8_e8m0_to_bf16(
                        packed_1l, engram_ref.head_dim, out=dst_2d, layer_idx=0
                    )
                elif engram_ref.format == 1:
                    dst_2d.copy_(
                        src_slice.view(torch.bfloat16).reshape(local_t, -1),
                        non_blocking=True,
                    )
                else:
                    raise ValueError(f"unsupported EngramRowFormat {engram_ref.format}")
            else:
                assert dst_2d is not None and idx_long_cpu is not None
                row_sel = rows_cpu[l_idx : l_idx + 1].index_select(1, idx_long_cpu).contiguous()
                if engram_ref.format == 0:
                    packed_1l = row_sel.to(self.device, non_blocking=True)
                    dequant_packed_fp8_e8m0_to_bf16(
                        packed_1l, engram_ref.head_dim, out=dst_2d, layer_idx=0
                    )
                elif engram_ref.format == 1:
                    dst_2d.copy_(
                        row_sel.view(torch.bfloat16).reshape(local_t, -1).to(
                            self.device, non_blocking=True
                        )
                    )
                else:
                    raise ValueError(f"unsupported EngramRowFormat {engram_ref.format}")

        if self._h2d_stream is not None:
            with torch.cuda.stream(self._h2d_stream):
                _do_layer()
                ev = self._layer_h2d_done.get(layer_id)
                if ev is not None:
                    ev.record(self._h2d_stream)
        else:
            _do_layer()

        self._layer_h2d_enqueued.add(layer_id)
        self._h2d_trace.append(("h2d", layer_id))
        if len(self._layer_h2d_enqueued) >= st["num_layers"]:
            self._deferred_layer_state = None

    def _enqueue_next_deferred_layer_h2d(self) -> None:
        """Kick off the next un-staged Prefill Engram layer right behind an in-flight ``wkv``."""
        st = self._deferred_layer_state
        if st is None:
            return
        for lid in self.layer_ids[: st["num_layers"]]:
            if lid not in self._layer_h2d_enqueued:
                self._enqueue_deferred_layer_h2d(lid)
                return

    def _can_use_direct_fp8(
        self,
        engram_ref: StepEngramRef,
        num_selected: int,
    ) -> bool:
        if (
            self.device.type != "cuda"
            or engram_ref.format != 0
            or engram_ref.head_dim <= 0
            or (engram_ref.head_dim % 128) != 0
            or not _engram_direct_fp8_enabled()
        ):
            return False
        if num_selected <= 0:
            return False
        if num_selected > _engram_wkv_fp8_max_t():
            return False
        _ensure_native_engram_ops()
        if (
            _NATIVE_ENGRAM_PACKED_TO_FP8_K128 is None
            or _NATIVE_ENGRAM_WKV_FP8_PREQUANT is None
        ):
            return False
        if not self.layers or len(self.layer_ids) < engram_ref.num_layers:
            return False
        flat_dim = engram_ref.n_hash_cols * engram_ref.head_dim
        if (flat_dim % 256) != 0:
            return False
        for lid in self.layer_ids[: engram_ref.num_layers]:
            mod = self.layers.get(lid)
            if mod is None or not hasattr(mod, "supports_direct_fp8_wkv"):
                return False
            if not mod.supports_direct_fp8_wkv(flat_dim):
                return False
        return True

    def begin_step_h2d(
        self,
        engram_ref: StepEngramRef | None,
        staging: AuxSharedBufferMapping | None,
        row_indices: list[int] | torch.Tensor | None = None,
        *,
        pipeline_layers: bool | None = None,
        allow_tp_shard: bool = True,
        allow_direct_fp8: bool = True,
    ) -> None:
        """Kick off async pinned H2D (+ fused GPU dequant/direct-FP8/gather) before Layer 0.

        For multi-layer Prefill batches (``num_selected >= prefill_pipeline_min_tokens``),
        pipelines H2D + conversion **per layer** so Layer 1's H2D + ``wkv`` finish inside
        Layer 0 without waiting for Layer 14's H2D, and Layer 14 overlaps across Layers 1..13.
        When TP > 1 and ``num_selected >= KEEL_DEEPSEEK_V41_ENGRAM_TP_SHARD_MIN_T`` (default 2048),
        row-shards H2D + local ``wkv`` across TP ranks and AllGathers ``kv`` on the main
        stream at each Engram layer join point.
        """
        self._h2d_buf_lane ^= 1
        self._active_rows = None
        self._active_row_map = self._active_gather_flags = None
        self._active_fp8_rows.clear()
        self._direct_fp8_active = False
        self._active_mask = None
        self._wkv_outputs.clear()
        self._wkv_allgathered.clear()
        self._tp_shard_state = None
        self._prefill_step_src = None
        self._layers_consumed.clear()
        self._h2d_waited = True
        self._main_h2d_waited = True
        self._static_h2d_pending = False
        self._rec272_async_pending = False
        self._static_async_rec272 = False
        self._layer_h2d_enqueued.clear()
        self._layer_h2d_waited.clear()
        self._deferred_layer_state = None
        self._h2d_trace.clear()
        if engram_ref is None or staging is None or engram_ref.num_tokens == 0:
            return

        kind, payload, s0, s1, num_selected = self._analyze_row_indices(
            row_indices, engram_ref.num_tokens
        )
        if kind == "empty":
            return

        buf = staging.uint8_tensor()
        r0 = engram_ref.rows_offset
        r1 = r0 + engram_ref.rows_byte_len
        m0 = engram_ref.mask_offset
        m1 = m0 + engram_ref.mask_byte_len
        if r1 > buf.numel() or m1 > buf.numel():
            raise ValueError("StepEngramRef slice exceeds attached EngramStaging buffer")

        bph = engram_ref.bytes_per_head()
        rows_cpu = buf[r0:r1].view(
            engram_ref.num_layers,
            engram_ref.num_tokens,
            engram_ref.n_hash_cols,
            bph,
        )
        mask_cpu = buf[m0:m1].view(torch.bool)
        use_native_cuda = (
            self.device.type == "cuda"
            and engram_ref.format == 0
            and _get_native_engram_dequant() is not None
        )

        # Prefill TP row-sharding: shard rows [t_start : t_end) across TP ranks for large Prefill
        # (never inside CUDA Graph capture; requires replicated wkv weights).
        tp_shard_min = _engram_tp_shard_min_tokens()
        tp_pg: Any | None = None
        tp_rank = 0
        tp_size = 1
        use_tp_shard = False
        if (
            allow_tp_shard
            and self.device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
            and _engram_tp_shard_enabled()
            and tp_shard_min > 0
            and num_selected >= tp_shard_min
            and bool(self.layers)
            and self.wkv_is_replicated
            and all(hasattr(mod, "forward_post_wkv") for mod in self.layers.values())
        ):
            tp_pg, tp_rank, tp_size = _resolve_engram_tp_group()
            if tp_size > 1:
                use_tp_shard = True

        # Ensure uniform FP8 vs BF16 dispatch across all TP ranks: if global T exceeds
        # explicit KEEL_DEEPSEEK_V41_ENGRAM_WKV_FP8_MAX_T while local chunk <= max_t, disable
        # TP sharding so ranks never split precision paths on the same batch.
        if use_tp_shard:
            max_fp8_t = _engram_wkv_fp8_max_t()
            chunk_cand = (num_selected + tp_size - 1) // tp_size
            if num_selected > max_fp8_t and (chunk_cand <= max_fp8_t or (num_selected - (tp_size - 1) * chunk_cand) <= max_fp8_t):
                use_tp_shard = False

        if use_tp_shard:
            chunk = (num_selected + tp_size - 1) // tp_size
            t_start = min(num_selected, tp_rank * chunk)
            t_end = min(num_selected, t_start + chunk)
            local_t = t_end - t_start
            self._tp_shard_state = {
                "tp_pg": tp_pg,
                "tp_rank": tp_rank,
                "tp_size": tp_size,
                "total_t": num_selected,
                "chunk": chunk,
                "t_start": t_start,
                "t_end": t_end,
                "local_t": local_t,
            }
        else:
            t_start = 0
            t_end = num_selected
            local_t = num_selected

        use_direct_fp8 = allow_direct_fp8 and self._can_use_direct_fp8(
            engram_ref, num_selected
        )
        self._direct_fp8_active = use_direct_fp8

        # Compute this rank's local H2D span & gather payload.
        local_payload: list[int] | torch.Tensor | None = payload
        if not use_tp_shard:
            local_s0, local_s1 = s0, s1
        elif kind in ("all", "slice"):
            local_s0 = s0 + t_start
            local_s1 = s0 + t_end
        elif kind == "cpu_gather":
            assert payload is not None
            local_payload = payload[t_start:t_end]
            if local_t == 0:
                local_s0, local_s1 = 0, 0
            elif isinstance(local_payload, torch.Tensor):
                local_s0 = int(local_payload.min().item())
                local_s1 = int(local_payload.max().item()) + 1
            else:
                local_s0 = min(local_payload)
                local_s1 = max(local_payload) + 1
        else:
            # gpu_gather: payload is CUDA tensor; slice inside _h2d_stream after wait_stream.
            local_s0, local_s1 = s0, s1

        if use_direct_fp8 or use_tp_shard:
            self._prefill_step_src = {
                "engram_ref": engram_ref,
                "staging": staging,
                "kind": kind,
                "payload": payload,
                "s0": s0,
                "num_selected": num_selected,
            }

        flat_dim = engram_ref.n_hash_cols * engram_ref.head_dim

        # Multi-layer Prefill pipelining: stage Layer 0 (lid=1) immediately so wkv(L1)
        # launches without stalling behind Layer 14's H2D + dequant/conversion.
        do_pipeline = (
            pipeline_layers
            if pipeline_layers is not None
            else (engram_ref.num_layers > 1 and num_selected >= _prefill_pipeline_min_tokens())
        )
        if do_pipeline and engram_ref.num_layers > 1 and len(self.layer_ids) >= engram_ref.num_layers:
            idx_dev: torch.Tensor | None = None
            idx_long_cpu: torch.Tensor | None = None

            def _prep_mask_and_idx() -> torch.Tensor:
                nonlocal idx_dev, idx_long_cpu
                if use_native_cuda or use_direct_fp8:
                    if kind in ("all", "slice"):
                        m_dev = torch.empty((num_selected,), dtype=torch.bool, device=self.device)
                        m_dev.copy_(mask_cpu[s0:s1], non_blocking=True)
                        return m_dev
                    if kind == "gpu_gather":
                        assert isinstance(payload, torch.Tensor)
                        idx_dev = payload[t_start:t_end].contiguous() if use_tp_shard else payload
                        mask_tmp = self._ensure_mask_tmp_dev(s1 - s0)
                        mask_tmp.copy_(mask_cpu[s0:s1], non_blocking=True)
                        return mask_tmp.index_select(0, payload.long())
                    assert payload is not None
                    if local_t > 0:
                        assert local_payload is not None
                        idx_dev = self._stage_cpu_gather_indices(local_payload, local_s0, local_t)
                    full_idx_long = (
                        payload
                        if isinstance(payload, torch.Tensor)
                        else torch.tensor(payload, dtype=torch.long)
                    )
                    idx_long_cpu = full_idx_long[t_start:t_end] if use_tp_shard else full_idx_long
                    m_dev = torch.empty((num_selected,), dtype=torch.bool, device=self.device)
                    self._stage_gather_mask(mask_cpu, full_idx_long, m_dev)
                    return m_dev

                if kind == "all":
                    return mask_cpu.to(self.device, non_blocking=True)
                if kind == "slice":
                    return mask_cpu[s0:s1].to(self.device, non_blocking=True)
                assert payload is not None
                full_idx_long = (
                    payload.detach().to(device="cpu", dtype=torch.long)
                    if isinstance(payload, torch.Tensor)
                    else torch.tensor(payload, dtype=torch.long)
                )
                idx_long_cpu = full_idx_long[t_start:t_end] if use_tp_shard else full_idx_long
                return mask_cpu.index_select(0, full_idx_long).contiguous().to(
                    self.device, non_blocking=True
                )

            alloc_rows_t = 0 if use_direct_fp8 else local_t
            if self._h2d_stream is not None:
                if kind == "gpu_gather" and isinstance(payload, torch.Tensor):
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._h2d_stream.wait_stream(cur_stream)
                    payload.record_stream(self._h2d_stream)
                with torch.cuda.stream(self._h2d_stream):
                    # Allocate on _h2d_stream so ownership matches the writer stream
                    # and never collides with queued default-stream allocator blocks.
                    self._active_rows = torch.empty(
                        (engram_ref.num_layers, alloc_rows_t, flat_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._active_mask = _prep_mask_and_idx()
            else:
                self._active_rows = torch.empty(
                    (engram_ref.num_layers, alloc_rows_t, flat_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._active_mask = _prep_mask_and_idx()

            self._deferred_layer_state = {
                "rows_cpu": rows_cpu,
                "engram_ref": engram_ref,
                "num_layers": engram_ref.num_layers,
                "kind": kind,
                "payload": payload,
                "local_s0": local_s0,
                "local_s1": local_s1,
                "local_t": local_t,
                "use_native_cuda": use_native_cuda,
                "use_direct_fp8": use_direct_fp8,
                "idx_dev": idx_dev,
                "idx_long_cpu": idx_long_cpu,
            }
            self._h2d_waited = False if self._h2d_stream is not None else True
            self._main_h2d_waited = self._h2d_waited
            # Immediately stage ONLY the first Engram layer (e.g. Layer 1) before Layer 0!
            self._enqueue_deferred_layer_h2d(self.layer_ids[0])
            return

        def _transfer_and_prepare() -> tuple[torch.Tensor, torch.Tensor]:
            if use_native_cuda or use_direct_fp8:
                if kind in ("all", "slice"):
                    idx_dev: torch.Tensor | None = None
                    mask_dev = torch.empty(
                        (num_selected,), dtype=torch.bool, device=self.device
                    )
                    mask_dev.copy_(mask_cpu[s0:s1], non_blocking=True)
                elif kind == "gpu_gather":
                    assert isinstance(payload, torch.Tensor)
                    idx_dev = payload[t_start:t_end].contiguous() if use_tp_shard else payload
                    mask_tmp = self._ensure_mask_tmp_dev(s1 - s0)
                    mask_tmp.copy_(mask_cpu[s0:s1], non_blocking=True)
                    mask_dev = mask_tmp.index_select(0, payload.long())
                else:
                    assert payload is not None
                    if local_t > 0:
                        assert local_payload is not None
                        idx_dev = self._stage_cpu_gather_indices(local_payload, local_s0, local_t)
                    else:
                        idx_dev = None
                    idx_long = (
                        payload
                        if isinstance(payload, torch.Tensor)
                        else torch.tensor(payload, dtype=torch.long)
                    )
                    mask_dev = torch.empty(
                        (num_selected,), dtype=torch.bool, device=self.device
                    )
                    self._stage_gather_mask(mask_cpu, idx_long, mask_dev)

                if local_t == 0:
                    if use_direct_fp8:
                        for l_i in range(engram_ref.num_layers):
                            self._active_fp8_rows[l_i] = (
                                torch.empty((0, flat_dim), dtype=torch.uint8, device=self.device),
                                torch.empty((flat_dim // 128, 0), dtype=torch.int32, device=self.device),
                                0,
                            )
                    empty_rows = torch.empty(
                        (engram_ref.num_layers, 0, flat_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    return empty_rows, mask_dev

                packed_dev = self._copy_pinned_packed_span(
                    rows_cpu, local_s0, local_s1, engram_ref.num_layers, "_h2d_packed_dev"
                )
                if use_direct_fp8:
                    assert _NATIVE_ENGRAM_PACKED_TO_FP8_K128 is not None
                    for l_i in range(engram_ref.num_layers):
                        x_fp8, x_scales = _NATIVE_ENGRAM_PACKED_TO_FP8_K128(
                            packed_dev, int(engram_ref.head_dim), idx_dev, l_i
                        )
                        self._active_fp8_rows[l_i] = (x_fp8, x_scales, local_t)
                    sentinel_rows = torch.empty(
                        (engram_ref.num_layers, 0, flat_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    return sentinel_rows, mask_dev

                bf16_dev = dequant_packed_fp8_e8m0_to_bf16(
                    packed_dev, engram_ref.head_dim, row_indices=idx_dev
                )
                flat_dev = bf16_dev.reshape(
                    engram_ref.num_layers,
                    local_t,
                    flat_dim,
                )
                return flat_dev, mask_dev

            # Fallback path (BF16 format or CPU execution).
            if kind == "all":
                mask_sel = mask_cpu
                if use_tp_shard:
                    per_layer_slices = [
                        rows_cpu[li, local_s0:local_s1] for li in range(engram_ref.num_layers)
                    ]
                else:
                    per_layer_slices = None
                rows_sel = rows_cpu
            elif kind == "slice":
                mask_sel = mask_cpu[s0:s1]
                per_layer_slices = [
                    rows_cpu[li, local_s0:local_s1] for li in range(engram_ref.num_layers)
                ]
                rows_sel = rows_cpu
            else:
                full_idx_long = (
                    payload.detach().to(device="cpu", dtype=torch.long)
                    if isinstance(payload, torch.Tensor)
                    else torch.tensor(payload, dtype=torch.long)
                )
                mask_sel = mask_cpu.index_select(0, full_idx_long).contiguous()
                local_idx_long = full_idx_long[t_start:t_end] if use_tp_shard else full_idx_long
                rows_sel = rows_cpu.index_select(1, local_idx_long).contiguous()
                per_layer_slices = None

            mask_dev = mask_sel.to(self.device, non_blocking=True)
            if local_t == 0:
                return (
                    torch.empty(
                        (engram_ref.num_layers, 0, flat_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                    mask_dev,
                )
            if per_layer_slices is not None:
                if engram_ref.format == 0:
                    packed_dev = torch.empty(
                        (
                            engram_ref.num_layers,
                            local_t,
                            engram_ref.n_hash_cols,
                            bph,
                        ),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    for l_idx, src_slice in enumerate(per_layer_slices):
                        packed_dev[l_idx].copy_(src_slice, non_blocking=True)
                    bf16_dev = dequant_packed_fp8_e8m0_to_bf16(
                        packed_dev, engram_ref.head_dim
                    )
                elif engram_ref.format == 1:
                    bf16_dev = torch.empty(
                        (
                            engram_ref.num_layers,
                            local_t,
                            engram_ref.n_hash_cols,
                            engram_ref.head_dim,
                        ),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    for l_idx, src_slice in enumerate(per_layer_slices):
                        bf16_dev[l_idx].copy_(
                            src_slice.view(torch.bfloat16), non_blocking=True
                        )
                else:
                    raise ValueError(f"unsupported EngramRowFormat {engram_ref.format}")
            else:
                if engram_ref.format == 0:
                    packed_dev = rows_sel.to(self.device, non_blocking=True)
                    bf16_dev = dequant_packed_fp8_e8m0_to_bf16(
                        packed_dev, engram_ref.head_dim
                    )
                elif engram_ref.format == 1:
                    bf16_dev = rows_sel.view(torch.bfloat16).to(
                        self.device, non_blocking=True
                    )
                else:
                    raise ValueError(f"unsupported EngramRowFormat {engram_ref.format}")

            flat_dev = bf16_dev.reshape(
                engram_ref.num_layers,
                local_t,
                flat_dim,
            )
            return flat_dev, mask_dev

        if self._h2d_stream is not None and self._h2d_done is not None:
            if kind == "gpu_gather" and isinstance(payload, torch.Tensor):
                cur_stream = torch.cuda.current_stream(self.device)
                self._h2d_stream.wait_stream(cur_stream)
                payload.record_stream(self._h2d_stream)
            with torch.cuda.stream(self._h2d_stream):
                self._active_rows, self._active_mask = _transfer_and_prepare()
                self._h2d_done.record(self._h2d_stream)
            self._h2d_waited = False
            self._main_h2d_waited = False
        else:
            self._active_rows, self._active_mask = _transfer_and_prepare()
            self._h2d_waited = True
            self._main_h2d_waited = True

    def copy_into_static_buffers(
        self,
        engram_ref: StepEngramRef,
        staging: AuxSharedBufferMapping,
        static_rows: torch.Tensor,
        static_mask: torch.Tensor | None,
        *,
        num_reqs: int,
        row_indices: list[int] | torch.Tensor | None = None,
        single_layer_idx: int | None = None,
        layer_id: int | None = None,
        async_h2d: bool | None = None,
    ) -> None:
        """H2D + dequantize step Engram rows directly into fixed-address CUDA Graph static buffers.

        Must run outside CUDA Graph capture/replay. Padded rows ``[num_reqs:]`` are zeroed
        in-kernel and have their mask cleared to False so padded bucket slots never perturb gates.
        Pass ``layer_id`` (e.g. ``1`` or ``14``) or ``single_layer_idx`` (e.g. ``0`` or ``1``)
        to stage and dequantize only one Engram layer independently.

        When ``async_h2d`` is enabled (default ON on CUDA 12+ via ``cudaEventWaitExternal``),
        runs the H2D copy and FP8->BF16 dequant on ``self._h2d_stream`` and records
        ``self._h2d_done`` so the subsequent ``graph.replay()`` overlaps Layer 0 immediately
        while Layer 1's Engram branch waits externally on ``self._h2d_done``.
        """
        if layer_id is not None:
            if layer_id not in self.layer_index:
                raise ValueError(f"Unknown Engram layer_id={layer_id}; expected {self.layer_ids}")
            single_layer_idx = self.layer_index[layer_id]
        if single_layer_idx is not None and not (0 <= single_layer_idx < engram_ref.num_layers):
            raise ValueError(
                f"single_layer_idx={single_layer_idx} out of range [0, {engram_ref.num_layers})"
            )

        self._active_rows = None
        self._active_row_map = self._active_gather_flags = None
        self._active_fp8_rows.clear()
        self._direct_fp8_active = False
        self._active_mask = None
        self._wkv_outputs.clear()
        self._wkv_allgathered.clear()
        self._tp_shard_state = None
        self._prefill_step_src = None
        self._layers_consumed.clear()
        self._h2d_waited = True
        self._main_h2d_waited = True
        self._static_h2d_pending = False
        self._rec272_async_pending = False
        self._static_async_rec272 = False
        self._deferred_layer_state = None
        self._layer_h2d_enqueued.clear()
        self._layer_h2d_waited.clear()

        if (
            self.device.type == "cuda"
            and static_rows.is_cuda
            and (static_mask is None or static_mask.is_cuda)
            and engram_ref.format in (0, 1)
        ):
            use_async = (
                (bool(async_h2d) if async_h2d is not None else async_static_h2d_enabled())
                and self._h2d_stream is not None
                and self._h2d_done is not None
                and not torch.cuda.is_current_stream_capturing()
            )

            # Ultra-low-overhead 1-call C++ fast path for async static FP8 staging:
            # performs reuse-event sync, ring-slot query, pinned copy, fused dequant+mask,
            # and done-event record inside ONE C++ op with zero Python stream/event overhead!
            if (
                use_async
                and engram_ref.format == 0
                and engram_ref.num_tokens > 0
                and num_reqs > 0
                and engram_ref.head_dim > 0
                and engram_ref.head_dim % 32 == 0
                and isinstance(self._h2d_stream, torch.cuda.Stream)
                and isinstance(self._h2d_done, torch.cuda.Event)
                and isinstance(self._static_reuse_ev, torch.cuda.Event)
            ):
                native_stage_fast = _NATIVE_ENGRAM_STAGE_STATIC
                if native_stage_fast is None:
                    _ensure_native_engram_ops()
                    native_stage_fast = _NATIVE_ENGRAM_STAGE_STATIC
                if native_stage_fast is not None:
                    if row_indices is None:
                        kind_f, s0_f, num_sel_f = "all", 0, engram_ref.num_tokens
                    else:
                        kind_f, _p_f, s0_f, _s1_f, num_sel_f = self._analyze_row_indices(
                            row_indices, engram_ref.num_tokens
                        )
                    if kind_f in ("all", "slice"):
                        if single_layer_idx is not None:
                            n_layers_f = 1
                            bucket_rows_f = (
                                static_rows.shape[0]
                                if static_rows.ndim == 2
                                else static_rows.shape[1]
                            )
                            sli_f = int(single_layer_idx)
                        else:
                            n_layers_f = min(static_rows.shape[0], engram_ref.num_layers)
                            bucket_rows_f = static_rows.shape[1]
                            sli_f = -1
                        n_rows_f = min(int(num_reqs), bucket_rows_f, num_sel_f)
                        bph_f = engram_ref.bytes_per_head()
                        need_r = max(1, n_layers_f * n_rows_f * engram_ref.n_hash_cols * bph_f)
                        bucket_need_r = max(
                            need_r, n_layers_f * bucket_rows_f * engram_ref.n_hash_cols * bph_f
                        )
                        need_m = max(1, n_rows_f)
                        bucket_need_m = max(need_m, bucket_rows_f)
                        slot_f = self._stage_ring_idx & 3
                        self._stage_ring_idx += 1
                        slot_was_used = bool(self._stage_ring_used[slot_f])
                        pin_r = self._stage_ring_rows_pin[slot_f]
                        pin_m = self._stage_ring_mask_pin[slot_f]
                        need_realloc = (
                            pin_r is None
                            or pin_r.numel() < need_r
                            or pin_m is None
                            or pin_m.numel() < need_m
                        )
                        if need_realloc and slot_was_used and self._stage_ring_ev:
                            ev_s = self._stage_ring_ev[slot_f]
                            if not ev_s.query():
                                ev_s.synchronize()
                            slot_was_used = False
                        if pin_r is None or pin_r.numel() < need_r:
                            cap_r = max(
                                bucket_need_r,
                                64 * 1024,
                                (pin_r.numel() * 2) if pin_r is not None else 0,
                            )
                            pin_r = torch.empty((cap_r,), dtype=torch.uint8, pin_memory=True)
                            self._stage_ring_rows_pin[slot_f] = pin_r
                        if pin_m is None or pin_m.numel() < need_m:
                            cap_m = max(
                                bucket_need_m,
                                1024,
                                (pin_m.numel() * 2) if pin_m is not None else 0,
                            )
                            pin_m = torch.empty((cap_m,), dtype=torch.uint8, pin_memory=True)
                            self._stage_ring_mask_pin[slot_f] = pin_m
                        if n_rows_f > 16 or engram_ref.head_dim != 256:
                            with torch.cuda.stream(self._h2d_stream):
                                dev_p = self._ensure_packed_buf("_static_packed_dev", need_r)
                        else:
                            dev_p = self._stage_dummy_dev
                            if dev_p is None:
                                dev_p = torch.empty((1,), dtype=torch.uint8, device=self.device)
                                self._stage_dummy_dev = dev_p
                        cur_stream_ptr = int(torch.cuda.current_stream(self.device).cuda_stream)
                        h2d_stream_ptr = int(self._h2d_stream.cuda_stream)
                        reuse_ev_ptr = int(self._static_reuse_ev.cuda_event)
                        done_ev_ptr = int(self._h2d_done.cuda_event)
                        slot_ev_ptr = int(self._stage_ring_ev[slot_f].cuda_event) if self._stage_ring_ev else 0
                        native_stage_fast(
                            staging.uint8_tensor(),
                            int(engram_ref.rows_offset),
                            int(engram_ref.mask_offset),
                            int(engram_ref.num_layers),
                            int(engram_ref.num_tokens),
                            int(engram_ref.n_hash_cols),
                            int(engram_ref.head_dim),
                            int(s0_f),
                            int(n_rows_f),
                            static_rows,
                            static_mask,
                            pin_r,
                            pin_m,
                            dev_p,
                            sli_f,
                            bool(getattr(staging, "is_pinned", False)),
                            h2d_stream_ptr,
                            cur_stream_ptr,
                            reuse_ev_ptr,
                            done_ev_ptr,
                            slot_ev_ptr,
                            slot_was_used,
                        )
                        self._stage_ring_used[slot_f] = True
                        self._static_h2d_pending = True
                        self._h2d_waited = False
                        return

            def _run_cuda_static() -> None:
                if engram_ref.num_tokens == 0 or num_reqs <= 0:
                    if static_mask is not None:
                        static_mask.zero_()
                    return

                kind, payload, s0, s1, num_selected = self._analyze_row_indices(
                    row_indices, engram_ref.num_tokens
                )
                if kind == "empty":
                    if static_mask is not None:
                        static_mask.zero_()
                    return

                native_stage = (
                    _NATIVE_ENGRAM_STAGE_STATIC
                    if (
                        engram_ref.format == 0
                        and engram_ref.head_dim > 0
                        and engram_ref.head_dim % 32 == 0
                        and kind in ("all", "slice")
                    )
                    else None
                )
                if native_stage is None:
                    _ensure_native_engram_ops()
                    if (
                        _NATIVE_ENGRAM_STAGE_STATIC is not None
                        and engram_ref.format == 0
                        and engram_ref.head_dim > 0
                        and engram_ref.head_dim % 32 == 0
                        and kind in ("all", "slice")
                    ):
                        native_stage = _NATIVE_ENGRAM_STAGE_STATIC

                if native_stage is not None:
                    if single_layer_idx is not None:
                        n_layers = 1
                        bucket_rows = (
                            static_rows.shape[0]
                            if static_rows.ndim == 2
                            else static_rows.shape[1]
                        )
                        sli = int(single_layer_idx)
                    else:
                        n_layers = min(static_rows.shape[0], engram_ref.num_layers)
                        bucket_rows = static_rows.shape[1]
                        sli = -1
                    n_rows = min(int(num_reqs), bucket_rows, num_selected)
                    bph = engram_ref.bytes_per_head()
                    need_row_bytes = max(1, n_layers * n_rows * engram_ref.n_hash_cols * bph)
                    bucket_row_bytes = max(
                        need_row_bytes, n_layers * bucket_rows * engram_ref.n_hash_cols * bph
                    )
                    need_mask_bytes = max(1, n_rows)
                    bucket_mask_bytes = max(need_mask_bytes, bucket_rows)

                    slot = self._stage_ring_idx & 3
                    self._stage_ring_idx += 1
                    if self._stage_ring_used[slot] and self._stage_ring_ev:
                        ev_s = self._stage_ring_ev[slot]
                        if not ev_s.query():
                            ev_s.synchronize()

                    pin_r = self._stage_ring_rows_pin[slot]
                    if pin_r is None or pin_r.numel() < need_row_bytes:
                        cap_r = max(
                            bucket_row_bytes,
                            64 * 1024,
                            (pin_r.numel() * 2) if pin_r is not None else 0,
                        )
                        pin_r = torch.empty((cap_r,), dtype=torch.uint8, pin_memory=True)
                        self._stage_ring_rows_pin[slot] = pin_r
                    pin_m = self._stage_ring_mask_pin[slot]
                    if pin_m is None or pin_m.numel() < need_mask_bytes:
                        cap_m = max(
                            bucket_mask_bytes,
                            1024,
                            (pin_m.numel() * 2) if pin_m is not None else 0,
                        )
                        pin_m = torch.empty((cap_m,), dtype=torch.uint8, pin_memory=True)
                        self._stage_ring_mask_pin[slot] = pin_m

                    if n_rows > 16 or engram_ref.head_dim != 256:
                        dev_p = self._ensure_packed_buf("_static_packed_dev", need_row_bytes)
                    else:
                        dev_p = self._stage_dummy_dev
                        if dev_p is None:
                            dev_p = torch.empty((1,), dtype=torch.uint8, device=self.device)
                            self._stage_dummy_dev = dev_p

                    buf = staging.uint8_tensor()
                    native_stage(
                        buf,
                        int(engram_ref.rows_offset),
                        int(engram_ref.mask_offset),
                        int(engram_ref.num_layers),
                        int(engram_ref.num_tokens),
                        int(engram_ref.n_hash_cols),
                        int(engram_ref.head_dim),
                        int(s0),
                        int(n_rows),
                        static_rows,
                        static_mask,
                        pin_r,
                        pin_m,
                        dev_p,
                        sli,
                        bool(getattr(staging, "is_pinned", False)),
                    )
                    if self._stage_ring_ev:
                        self._stage_ring_ev[slot].record(torch.cuda.current_stream(self.device))
                        self._stage_ring_used[slot] = True
                    return

                buf = staging.uint8_tensor()
                r0 = engram_ref.rows_offset
                r1 = r0 + engram_ref.rows_byte_len
                m0 = engram_ref.mask_offset
                m1 = m0 + engram_ref.mask_byte_len
                if r1 > buf.numel() or m1 > buf.numel():
                    raise ValueError("StepEngramRef slice exceeds attached EngramStaging buffer")

                bph = engram_ref.bytes_per_head()
                rows_cpu = buf[r0:r1].view(
                    engram_ref.num_layers,
                    engram_ref.num_tokens,
                    engram_ref.n_hash_cols,
                    bph,
                )
                mask_cpu = buf[m0:m1].view(torch.bool)

                if single_layer_idx is not None:
                    rows_cpu_sel = rows_cpu[single_layer_idx : single_layer_idx + 1]
                    n_layers = 1
                    if static_rows.ndim == 2:
                        dst_rows = static_rows
                        bucket_rows = static_rows.shape[0]
                    else:
                        dst_slot = single_layer_idx if static_rows.shape[0] > single_layer_idx else 0
                        dst_rows = static_rows[dst_slot]
                        bucket_rows = static_rows.shape[1]
                    dequant_layer_idx = 0
                else:
                    rows_cpu_sel = rows_cpu
                    n_layers = min(static_rows.shape[0], engram_ref.num_layers)
                    dst_rows = static_rows
                    bucket_rows = static_rows.shape[1]
                    dequant_layer_idx = -1

                n_rows = min(int(num_reqs), bucket_rows, num_selected)
                if n_rows <= 0:
                    if static_mask is not None:
                        static_mask.zero_()
                    return
                pad_rows = bucket_rows - n_rows

                native_dequant = (
                    _get_native_engram_dequant_fast()
                    if (
                        engram_ref.format == 0
                        and engram_ref.head_dim > 0
                        and engram_ref.head_dim % 32 == 0
                    )
                    else None
                )
                if native_dequant is not None:
                    hdim_i = int(engram_ref.head_dim)
                    if kind in ("all", "slice"):
                        copy_end = s0 + n_rows
                        packed_dev = self._copy_pinned_packed_span(
                            rows_cpu_sel, s0, copy_end, n_layers, "_static_packed_dev"
                        )
                        native_dequant(
                            packed_dev,
                            hdim_i,
                            None,
                            dst_rows,
                            int(pad_rows),
                            int(dequant_layer_idx),
                        )
                        if static_mask is not None:
                            static_mask[:n_rows].copy_(mask_cpu[s0:copy_end], non_blocking=True)
                            if pad_rows > 0:
                                static_mask[n_rows:].zero_()
                        return

                    if kind == "gpu_gather":
                        assert isinstance(payload, torch.Tensor)
                        idx_dev = payload[:n_rows]
                        packed_dev = self._copy_pinned_packed_span(
                            rows_cpu_sel, s0, s1, n_layers, "_static_packed_dev"
                        )
                        native_dequant(
                            packed_dev,
                            hdim_i,
                            idx_dev,
                            dst_rows,
                            int(pad_rows),
                            int(dequant_layer_idx),
                        )
                        if static_mask is not None:
                            mask_tmp = self._ensure_mask_tmp_dev(s1 - s0)
                            mask_tmp.copy_(mask_cpu[s0:s1], non_blocking=True)
                            static_mask[:n_rows].copy_(mask_tmp.index_select(0, idx_dev.long()))
                            if pad_rows > 0:
                                static_mask[n_rows:].zero_()
                        return

                    # Non-contiguous CPU gather: synchronize previous `_h2d_done` before
                    # reusing shared pinned CPU scratch buffers (`_row_idx_pin`/`_mask_pin`).
                    if use_async and self._h2d_done is not None:
                        self._h2d_done.synchronize()
                    assert payload is not None
                    if n_rows < num_selected:
                        sub_payload = payload[:n_rows]
                        if isinstance(sub_payload, torch.Tensor):
                            s0 = int(sub_payload.min().item())
                            s1 = int(sub_payload.max().item()) + 1
                        else:
                            s0 = min(sub_payload)
                            s1 = max(sub_payload) + 1
                    else:
                        sub_payload = payload
                    idx_long = (
                        sub_payload
                        if isinstance(sub_payload, torch.Tensor)
                        else torch.tensor(sub_payload, dtype=torch.long)
                    )
                    packed_dev = self._copy_pinned_packed_span(
                        rows_cpu_sel, s0, s1, n_layers, "_static_packed_dev"
                    )
                    idx_dev = self._stage_cpu_gather_indices(idx_long, s0, n_rows)
                    native_dequant(
                        packed_dev,
                        hdim_i,
                        idx_dev,
                        dst_rows,
                        int(pad_rows),
                        int(dequant_layer_idx),
                    )
                    if static_mask is not None:
                        self._stage_gather_mask(
                            mask_cpu, idx_long, static_mask[:n_rows]
                        )
                        if pad_rows > 0:
                            static_mask[n_rows:].zero_()
                    return

                if engram_ref.format == 1 and kind in ("all", "slice"):
                    copy_end = s0 + n_rows
                    rows_bf16 = rows_cpu_sel.view(torch.bfloat16).reshape(
                        n_layers,
                        engram_ref.num_tokens,
                        engram_ref.n_hash_cols * engram_ref.head_dim,
                    )
                    if single_layer_idx is not None:
                        dst_rows[:n_rows].copy_(rows_bf16[0, s0:copy_end], non_blocking=True)
                        if pad_rows > 0:
                            dst_rows[n_rows:].zero_()
                    else:
                        if s0 == 0 and copy_end == engram_ref.num_tokens:
                            static_rows[:n_layers, :n_rows].copy_(
                                rows_bf16[:n_layers], non_blocking=True
                            )
                        else:
                            for l_idx in range(n_layers):
                                static_rows[l_idx, :n_rows].copy_(
                                    rows_bf16[l_idx, s0:copy_end], non_blocking=True
                                )
                        if pad_rows > 0:
                            static_rows[:n_layers, n_rows:].zero_()
                    if static_mask is not None:
                        static_mask[:n_rows].copy_(mask_cpu[s0:copy_end], non_blocking=True)
                        if pad_rows > 0:
                            static_mask[n_rows:].zero_()
                    return

                # Rare fallback (CUDA format=1 non-contiguous gather or missing native kernel)
                raise _StaticFallbackSignal()

            try:
                if use_async:
                    assert self._h2d_stream is not None and self._h2d_done is not None
                    cur_stream = torch.cuda.current_stream(self.device)
                    if self._static_reuse_ev is not None:
                        # Prevent overwriting static_rows/static_mask while prior graph replay
                        # on `cur_stream` is still reading them (zero wait when idle).
                        self._static_reuse_ev.record(cur_stream)
                        self._h2d_stream.wait_event(self._static_reuse_ev)
                    if isinstance(row_indices, torch.Tensor) and row_indices.is_cuda:
                        row_indices.record_stream(self._h2d_stream)
                    with torch.cuda.stream(self._h2d_stream):
                        _run_cuda_static()
                        self._h2d_done.record(self._h2d_stream)
                    self._static_h2d_pending = True
                    self._h2d_waited = False
                    return
                _run_cuda_static()
                return
            except _StaticFallbackSignal:
                pass

        # CPU / generic fallback.
        self.begin_step_h2d(
            engram_ref,
            staging,
            row_indices=row_indices,
            pipeline_layers=False,
            allow_tp_shard=False,
            allow_direct_fp8=False,
        )
        cur_stream = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda"
            else None
        )
        if not self._h2d_waited and self._h2d_done is not None and cur_stream is not None:
            cur_stream.wait_event(self._h2d_done)
            self._h2d_waited = True
        if static_mask is not None:
            static_mask.zero_()
        if self._active_rows is not None and self._active_mask is not None and num_reqs > 0:
            if cur_stream is not None:
                if self._active_rows.is_cuda:
                    self._active_rows.record_stream(cur_stream)
                if self._active_mask.is_cuda:
                    self._active_mask.record_stream(cur_stream)
            if single_layer_idx is not None:
                if static_rows.ndim == 2:
                    dst_2d = static_rows
                else:
                    dst_slot = single_layer_idx if static_rows.shape[0] > single_layer_idx else 0
                    dst_2d = static_rows[dst_slot]
                n_rows = min(int(num_reqs), dst_2d.shape[0], self._active_rows.shape[1])
                dst_2d[:n_rows].copy_(self._active_rows[single_layer_idx, :n_rows])
                if n_rows < dst_2d.shape[0]:
                    dst_2d[n_rows:].zero_()
            else:
                n_layers = min(static_rows.shape[0], self._active_rows.shape[0])
                n_rows = min(int(num_reqs), static_rows.shape[1], self._active_rows.shape[1])
                static_rows[:n_layers, :n_rows].copy_(self._active_rows[:n_layers, :n_rows])
                if n_rows < static_rows.shape[1]:
                    static_rows[:n_layers, n_rows:].zero_()
            if static_mask is not None:
                static_mask[:n_rows].copy_(self._active_mask[:n_rows])
        self._active_rows = None
        self._active_mask = None
        self._wkv_outputs.clear()
        self._wkv_allgathered.clear()

    @_serialize_record272
    def lookup_from_record272_into_static(
        self,
        lookup: Record272ShmLookup,
        query_starts: Sequence[int] | np.ndarray | torch.Tensor,
        positions: Sequence[int] | np.ndarray | torch.Tensor,
        lookback_tokens: Sequence[int] | np.ndarray | torch.Tensor,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        static_rows: torch.Tensor,
        static_mask: torch.Tensor | None,
        *,
        num_reqs: int | None = None,
        async_h2d: bool | None = None,
    ) -> None:
        """Zero-UDS direct lookup from Record272 SHM into static GPU buffers via no-GIL C++."""
        self_dev = self.device
        if self_dev.type == "cuda":
            if not static_rows.is_cuda or _normalize_device(static_rows.device) != self_dev:
                raise RuntimeError(
                    f"lookup_from_record272_into_static: static_rows must be on {self_dev} "
                    f"(got {static_rows.device})"
                )
            if static_mask is not None and (
                not static_mask.is_cuda or _normalize_device(static_mask.device) != self_dev
            ):
                raise RuntimeError(
                    f"lookup_from_record272_into_static: static_mask must be on {self_dev} "
                    f"(got {static_mask.device})"
                )
        else:
            if static_rows.device.type != "cpu":
                raise RuntimeError(
                    f"lookup_from_record272_into_static: static_rows must be on cpu "
                    f"(got {static_rows.device})"
                )
            if static_mask is not None and static_mask.device.type != "cpu":
                raise RuntimeError(
                    f"lookup_from_record272_into_static: static_mask must be on cpu "
                    f"(got {static_mask.device})"
                )

        if static_rows.dim() != 3:
            raise RuntimeError(
                f"lookup_from_record272_into_static: static_rows must be 3D [L, B, C*HD], "
                f"got shape {tuple(static_rows.shape)}"
            )
        dst_layers = int(static_rows.shape[0])
        bucket_rows = int(static_rows.shape[1])
        src_layers = len(lookup.hasher.layer_ids)
        if dst_layers > src_layers:
            raise RuntimeError(
                f"lookup_from_record272_into_static: source layers ({src_layers}) "
                f"< static_rows layers ({dst_layers})"
            )
        if dst_layers == 0 and static_mask is not None and static_mask.numel() > 0:
            raise RuntimeError(
                "lookup_from_record272_into_static: static_rows has 0 layers with non-empty static_mask"
            )
        if static_mask is not None and static_mask.numel() < bucket_rows:
            raise RuntimeError(
                f"lookup_from_record272_into_static: static_mask length ({static_mask.numel()}) "
                f"< bucket_rows ({bucket_rows})"
            )

        num_tokens = _seq_len(tokens)
        n_rows = int(num_reqs) if num_reqs is not None else num_tokens
        if n_rows < 0 or n_rows > bucket_rows or n_rows > num_tokens:
            raise RuntimeError(
                f"lookup_from_record272_into_static: n_rows ({n_rows}) must be in "
                f"[0, min(bucket_rows={bucket_rows}, num_tokens={num_tokens})]"
            )
        pad_rows = bucket_rows - n_rows
        n_layers = dst_layers

        use_async = (
            (bool(async_h2d) if async_h2d is not None else async_static_h2d_enabled())
            and self.device.type == "cuda"
            and self._h2d_stream is not None
            and self._h2d_done is not None
            and not torch.cuda.is_current_stream_capturing()
        )
        self._acquire_record272_staging()
        self._ensure_rec272_pin_buffers(max(num_tokens, 1))
        assert self._rec272_rows_pin is not None
        assert self._rec272_mask_pin is not None
        # This synchronous gather owns the slab until its H2D fence. Pack the
        # active layers next to one another so they can share a single DMA.
        slab = self._rec272_rows_pin
        layers, _, cols, width = slab.shape
        rows = slab.view(-1)[: layers * num_tokens * cols * width].view(
            layers, num_tokens, cols, width
        )
        if num_tokens > 0:
            lookup.gather_into_pinned(
                query_starts,
                positions,
                lookback_tokens,
                tokens,
                rows,
                self._rec272_mask_pin,
            )

        stage_rows = rows if num_tokens > 0 else self._rec272_rows_pin
        stage_pinned_op = (
            getattr(torch.ops.keel_deepseek_v41, "engram_stage_record272_pinned_into_static", None)
            if self.device.type == "cuda"
            else None
        )
        if (
            stage_pinned_op is not None
            and stage_rows.is_pinned()
            and stage_rows.shape[0] >= static_rows.shape[0]
            and len(lookup.hasher.layer_ids) >= static_rows.shape[0]
            and n_rows <= stage_rows.shape[1]
            and lookup.hasher.head_dim == 256
            and static_rows.is_cuda
            and static_rows.dim() == 3
            and static_rows.dtype == torch.bfloat16
            and static_rows.is_contiguous()
            and (static_mask is None or (static_mask.is_cuda and static_mask.is_contiguous()))
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.sync_pending_static_h2d_on_current_stream()
            try:
                stage_pinned_op(
                    stage_rows,
                    self._rec272_mask_pin,
                    static_rows,
                    static_mask,
                    n_rows,
                    lookup.hasher.head_dim,
                )
            finally:
                self.record272_reads_submitted()
            self._static_h2d_pending = False
            self._h2d_waited = True
            return

        rows_t = rows[:n_layers, :n_rows]
        mask_t = self._rec272_mask_pin[:n_rows]

        def _stage() -> None:
            if n_rows <= 0:
                if pad_rows > 0:
                    static_rows[:n_layers].zero_()
                if static_mask is not None:
                    static_mask.zero_()
                return
            if self.device.type == "cuda":
                packed_dev = self._ensure_packed_buf(
                    "_static_packed_dev",
                    n_layers * n_rows * self.n_hash_cols * ENGRAM_RECORD272_PACKED_BYTES,
                ).view(n_layers, n_rows, self.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES)
                if n_rows == num_tokens:
                    packed_dev.copy_(rows_t, non_blocking=True)
                else:
                    for l_idx in range(n_layers):
                        packed_dev[l_idx].copy_(rows_t[l_idx], non_blocking=True)
                dequant_packed_fp8_e8m0_to_bf16(
                    packed_dev,
                    lookup.hasher.head_dim,
                    out=static_rows,
                    pad_rows=pad_rows,
                )
                if static_mask is not None:
                    static_mask[:n_rows].copy_(mask_t, non_blocking=True)
                    if pad_rows > 0:
                        static_mask[n_rows:].zero_()
            else:
                dequant_packed_fp8_e8m0_to_bf16(
                    rows_t,
                    lookup.hasher.head_dim,
                    out=static_rows,
                    pad_rows=pad_rows,
                )
                if static_mask is not None:
                    static_mask[:n_rows].copy_(mask_t)
                    if pad_rows > 0:
                        static_mask[n_rows:].zero_()

        if use_async:
            assert self._h2d_stream is not None and self._h2d_done is not None
            cur_stream = torch.cuda.current_stream(self.device)
            if self._static_reuse_ev is not None:
                self._static_reuse_ev.record(cur_stream)
                self._h2d_stream.wait_event(self._static_reuse_ev)
            with torch.cuda.stream(self._h2d_stream):
                try:
                    _stage()
                finally:
                    self.record272_reads_submitted()
                    self._h2d_done.record(self._h2d_stream)
            self._static_h2d_pending = True
            self._h2d_waited = False
        else:
            self.sync_pending_static_h2d_on_current_stream()
            try:
                _stage()
            finally:
                self.record272_reads_submitted()
            self._static_h2d_pending = False
            self._h2d_waited = True

    def _record272_remap_inputs(self):
        """Keep optional adaptive row metadata alive on the consuming stream."""
        row_map = getattr(self, "_active_row_map", None)
        flags = getattr(self, "_active_gather_flags", None)
        if row_map is not None and row_map.is_cuda:
            stream = torch.cuda.current_stream(row_map.device)
            row_map.record_stream(stream)
            if flags is not None and flags.is_cuda:
                flags.record_stream(stream)
        return row_map, flags

    def bind_static_inputs(
        self,
        static_rows: torch.Tensor,
        static_mask: torch.Tensor,
        row_map: torch.Tensor | None = None,
        gather_flags: torch.Tensor | None = None,
        *,
        async_record272: bool | None = None,
    ) -> None:
        """Bind pre-populated fixed-address GPU buffers for CUDA Graph capture/replay."""
        self._active_rows = static_rows
        self._active_fp8_rows.clear()
        self._rec272_waited_layers.clear()
        self._direct_fp8_active = False
        self._static_direct_fp8_active = False
        self._active_mask = static_mask
        self._active_row_map: torch.Tensor | None = row_map
        self._active_gather_flags: torch.Tensor | None = gather_flags
        self._wkv_outputs.clear()
        self._wkv_allgathered.clear()
        self._tp_shard_state = None
        self._prefill_step_src = None
        self._layers_consumed.clear()
        self._deferred_layer_state = None
        self._layer_h2d_enqueued.clear()
        self._layer_h2d_waited.clear()
        self._static_async_rec272 = bool(
            self._rec272_async_pending if async_record272 is None else async_record272
        )
        if self._static_async_rec272:
            bucket_rows = int(static_rows.shape[1])
            if bucket_rows == 0:
                self._static_async_rec272 = False
                self._h2d_waited = self._main_h2d_waited = True
                self._static_h2d_pending = False
                return
            self._ensure_rec272_pin_buffers(bucket_rows)
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                self._rec272_pin_locked = True
            self._h2d_waited = True
            self._main_h2d_waited = True
            self._static_h2d_pending = False
            # Enable Direct-FP8 (Record272 -> K128 FP8 -> prequant WKV) for static CUDA Graph
            # Decode/Verify across all T >= 1 when all Engram layers support prequant K128 WKV.
            if (
                self.device.type == "cuda"
                and self.head_dim == 256
                and _engram_direct_fp8_enabled()
                and bucket_rows <= _engram_wkv_fp8_max_t()
                and bool(self.layers)
                and static_rows.ndim == 3
                and int(static_rows.shape[2]) == self.n_hash_cols * self.head_dim
                and (int(static_rows.shape[2]) % 256) == 0
            ):
                _ensure_native_engram_ops()
                flat_dim = int(static_rows.shape[2])
                if (
                    _NATIVE_ENGRAM_WAIT_PACKED_FP8 is not None
                    and _NATIVE_ENGRAM_WKV_FP8_PREQUANT is not None
                    and all(
                        hasattr(mod, "supports_direct_fp8_wkv")
                        and mod.supports_direct_fp8_wkv(flat_dim)
                        for mod in self.layers.values()
                    )
                ):
                    self._static_direct_fp8_active = True
                    self._direct_fp8_active = True
            return
        if self.device.type == "cuda" and self._h2d_done is not None:
            # During graph capture (including dummy precapture), always leave `_h2d_waited=False`
            # when async static H2D is enabled so the captured graph embeds a
            # `cudaEventWaitExternal` node before Layer 1 Engram while Layer 0 runs unblocked!
            if self._static_h2d_pending or (
                torch.cuda.is_current_stream_capturing() and async_static_h2d_enabled()
            ):
                self._h2d_waited = False
                self._main_h2d_waited = False
            else:
                self._h2d_waited = True
                self._main_h2d_waited = True
        else:
            self._h2d_waited = True
            self._main_h2d_waited = True

    def _local_t_for_layer(self, l_idx: int) -> int:
        fp8_entry = self._active_fp8_rows.get(l_idx)
        if fp8_entry is not None:
            return fp8_entry[2]
        if self._tp_shard_state is not None:
            return int(self._tp_shard_state["local_t"])
        if self._active_rows is not None and self._active_rows.ndim >= 2:
            return int(self._active_rows.shape[1])
        return 0

    def _layer_output_dim(self, mod: Any) -> int:
        out_dim = getattr(mod, "output_dim", None)
        if isinstance(out_dim, int) and out_dim > 0:
            return out_dim
        pair = getattr(mod, "_small_t_wkv", None)
        if pair is not None and isinstance(pair[0], torch.Tensor):
            return int(pair[0].shape[0])
        wkv_mod = getattr(mod, "wkv", None)
        if wkv_mod is not None:
            out_f = getattr(wkv_mod, "out_features", None) or getattr(wkv_mod, "output_size", None)
            if isinstance(out_f, int) and out_f > 0:
                return out_f
            w = getattr(wkv_mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim >= 1:
                return int(w.shape[0])
        return int(self.cfg.hidden_size * (self.cfg.hc_mult + 1))

    def _compute_layer_wkv(
        self,
        mod: Any,
        l_idx: int,
        max_ctas: int = 0,
    ) -> torch.Tensor:
        """Compute local (or full) ``wkv`` output on the currently active CUDA stream."""
        fp8_entry = self._active_fp8_rows.get(l_idx)
        if self._direct_fp8_active and fp8_entry is None:
            raise RuntimeError(
                f"Engram layer index {l_idx} direct-FP8 activation already consumed or not staged"
            )
        tp_st = self._tp_shard_state
        if tp_st is not None:
            chunk = int(tp_st["chunk"])
            local_t = int(tp_st["local_t"])
            out_dim = self._layer_output_dim(mod)
            kv_send = torch.empty((chunk, out_dim), dtype=torch.bfloat16, device=self.device)
            if local_t > 0:
                dst = kv_send if local_t == chunk else kv_send[:local_t]
                if fp8_entry is not None:
                    mod.forward_wkv_prequant(
                        fp8_entry[0], fp8_entry[1], out=dst, max_ctas=max_ctas
                    )
                else:
                    assert self._active_rows is not None
                    _call_layer_wkv(mod, self._active_rows[l_idx], max_ctas, out=dst)
                if local_t < chunk:
                    kv_send[local_t:].zero_()
            else:
                kv_send.zero_()
            return kv_send

        if fp8_entry is not None:
            return mod.forward_wkv_prequant(
                fp8_entry[0], fp8_entry[1], max_ctas=max_ctas
            )
        assert self._active_rows is not None
        return _call_layer_wkv(mod, self._active_rows[l_idx], max_ctas)

    def set_p2p_dma_handle(self, handle: int) -> None:
        self._p2p_dma_handle = int(handle)

    def _p2p_dma_active(self) -> bool:
        handle = getattr(self, "_p2p_dma_handle", -1)
        if handle < 0:
            return False
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return False
        from . import ops as _dsv41_ops

        return _dsv41_ops.p2p_dma_ready(handle)

    def _allgather_sharded_kv(self, kv_local: torch.Tensor) -> torch.Tensor:
        """Gather row shards into [T, N] on the caller's current stream."""
        tp_st = self._tp_shard_state
        if tp_st is None:
            return kv_local

        tp_pg = tp_st["tp_pg"]
        tp_size = int(tp_st["tp_size"])
        total_t = int(tp_st["total_t"])
        chunk = int(tp_st["chunk"])
        kv_full = torch.empty(
            (tp_size * chunk, kv_local.shape[1]),
            dtype=kv_local.dtype,
            device=kv_local.device,
        )
        if self._p2p_dma_active():
            from . import ops as _dsv41_ops

            _dsv41_ops.p2p_dma_allgather(
                self._p2p_dma_handle, kv_local.contiguous(), kv_full
            )
            return kv_full[:total_t]

        import torch.distributed as dist

        all_gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        if tp_pg is not None:
            all_gather_fn(kv_full, kv_local.contiguous(), group=tp_pg)
        else:
            all_gather_fn(kv_full, kv_local.contiguous())
        return kv_full[:total_t]

    def launch_wkv_async(self, layer_id: int) -> None:
        """Launch ``engram.wkv`` on the Engram side stream ahead of ``layer_id``.

        Uses explicit fork/join CUDA events (plus ``cudaEventWaitExternal`` for overlapped
        static-buffer H2D inside CUDA Graphs, or ``engram_wait_and_dequant_pinned`` when
        Layer-0 async Record272 hiding is active) so Layer 0 runs with zero Engram stall,
        and in multi-layer Prefill automatically pipelines the next deferred layer's H2D
        behind ``wkv`` so Layer 14's H2D + conversion + ``wkv`` hide behind Layers 1..13.
        """
        mod = self.layers.get(layer_id)
        if mod is None or self._active_rows is None or layer_id in self._wkv_outputs:
            return
        l_idx = self.layer_index[layer_id]
        if l_idx >= self._active_rows.shape[0]:
            return

        # Ensure this layer's H2D + dequant/conversion has been enqueued if pipelining is active.
        if self._deferred_layer_state is not None and layer_id not in self._layer_h2d_enqueued:
            self._enqueue_deferred_layer_h2d(layer_id)

        local_t = self._local_t_for_layer(l_idx)
        max_ctas = _engram_l14_max_ctas(local_t) if l_idx > 0 else _engram_l1_max_ctas(local_t)

        if self._h2d_stream is None:
            # CPU / mock pipelined path: execute wkv now and trigger next deferred layer H2D.
            self._wkv_outputs[layer_id] = self._compute_layer_wkv(mod, l_idx, max_ctas)
            self._h2d_trace.append(("wkv", layer_id))
            if self._deferred_layer_state is not None:
                self._enqueue_next_deferred_layer_h2d()
            return

        fork_ev = self._wkv_fork.get(layer_id)
        done_ev = self._wkv_done.get(layer_id)
        if fork_ev is None or done_ev is None:
            return
        wkv_stream = (
            self._wkv_l14_stream
            if (
                l_idx > 0
                and self._wkv_l14_stream is not None
                and isinstance(self._h2d_stream, torch.cuda.Stream)
                and self._deferred_layer_state is None
            )
            else self._h2d_stream
        )
        cur_stream = torch.cuda.current_stream(self.device)
        capturing = torch.cuda.is_current_stream_capturing()
        fork_ev.record(cur_stream)
        wkv_stream.wait_event(fork_ev)
        if not self._static_async_rec272:
            if layer_id in self._layer_h2d_enqueued:
                if wkv_stream is not self._h2d_stream or capturing:
                    ev_layer = self._layer_h2d_done.get(layer_id)
                    if ev_layer is not None:
                        self._wait_event_on_stream(wkv_stream, ev_layer)
            elif self._h2d_done is not None and (
                self._static_h2d_pending or async_static_h2d_enabled()
            ):
                if capturing or wkv_stream is not self._h2d_stream:
                    # Inside CUDA Graph capture (or on the separate L14 stream), wait on
                    # `_h2d_done` only when async static H2D is enabled or pending.
                    self._wait_event_on_stream(wkv_stream, self._h2d_done)
                    self._h2d_waited = True
        fp8_entry = self._active_fp8_rows.get(l_idx)
        if fp8_entry is not None:
            fp8_entry[0].record_stream(wkv_stream)
            fp8_entry[1].record_stream(wkv_stream)
        elif self._active_rows.is_cuda:
            self._active_rows.record_stream(wkv_stream)
        with torch.cuda.stream(wkv_stream):
            if self._static_async_rec272:
                _ensure_native_engram_ops()
                if (
                    self._static_direct_fp8_active
                    and _NATIVE_ENGRAM_WAIT_PACKED_FP8 is not None
                    and self._rec272_rows_pin is not None
                    and self._rec272_ready_flags_pin is not None
                    and self._rec272_target_seq_pin is not None
                    and self._rec272_num_active_pin is not None
                ):
                    bucket_rows = int(self._active_rows.shape[1])
                    flat_dim = int(self._active_rows.shape[2])
                    t_aligned = ((bucket_rows + 127) // 128) * 128
                    if capturing:
                        fp8_buf = torch.empty(
                            (bucket_rows, flat_dim), dtype=torch.uint8, device=self.device
                        )
                        sc_buf = torch.empty(
                            (flat_dim // 128, t_aligned), dtype=torch.int32, device=self.device
                        )
                    else:
                        buf_key = (int(l_idx), bucket_rows, flat_dim)
                        pair_buf = self._static_fp8_bufs.get(buf_key)
                        if pair_buf is None:
                            fp8_buf = torch.empty(
                                (bucket_rows, flat_dim), dtype=torch.uint8, device=self.device
                            )
                            sc_buf = torch.empty(
                                (flat_dim // 128, t_aligned), dtype=torch.int32, device=self.device
                            )
                            self._static_fp8_bufs[buf_key] = (fp8_buf, sc_buf)
                        else:
                            fp8_buf, sc_buf = pair_buf
                    self._active_fp8_rows[l_idx] = (fp8_buf, sc_buf, bucket_rows)
                    row_map_arg, gflags_arg = self._record272_remap_inputs()
                    if row_map_arg is not None:
                        _NATIVE_ENGRAM_WAIT_PACKED_FP8(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            fp8_buf,
                            sc_buf,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                            row_map_arg,
                            gflags_arg,
                        )
                    else:
                        _NATIVE_ENGRAM_WAIT_PACKED_FP8(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            fp8_buf,
                            sc_buf,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                        )
                    self._rec272_waited_layers.add(l_idx)
                elif (
                    _NATIVE_ENGRAM_WAIT_DEQUANT is not None
                    and self._rec272_rows_pin is not None
                    and self._rec272_ready_flags_pin is not None
                    and self._rec272_target_seq_pin is not None
                    and self._rec272_num_active_pin is not None
                ):
                    row_map_arg, gflags_arg = self._record272_remap_inputs()
                    if row_map_arg is not None:
                        _NATIVE_ENGRAM_WAIT_DEQUANT(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            self._active_rows,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                            row_map_arg,
                            gflags_arg,
                        )
                    else:
                        _NATIVE_ENGRAM_WAIT_DEQUANT(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            self._active_rows,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                        )
                    self._rec272_waited_layers.add(l_idx)
            kv = self._compute_layer_wkv(mod, l_idx, max_ctas)
            if self._tp_shard_state is not None and not capturing and self._p2p_dma_active():
                # Zero-SM Copy Engine P2P DMA Push overlaps safely on wkv_stream
                # alongside main-stream mHC P2P without SM-occupancy deadlock.
                kv = self._allgather_sharded_kv(kv)
                self._wkv_allgathered.add(layer_id)
            done_ev.record(wkv_stream)
        self._wkv_outputs[layer_id] = kv
        self._h2d_trace.append(("wkv", layer_id))
        if self._deferred_layer_state is not None:
            # Queue the next layer's transfer and conversion behind WKV.
            self._enqueue_next_deferred_layer_h2d()

    def select_active_rows(self, row_indices: torch.Tensor) -> None:
        """Slice active Engram rows and mask to match a pruned token subset (e.g. Late stage)."""
        if self._active_rows is None:
            return
        all_consumed = bool(self.layer_ids) and all(
            lid in self._layers_consumed for lid in self.layer_ids
        )
        if not all_consumed and self._deferred_layer_state is not None:
            for lid in self.layer_ids[: self._deferred_layer_state["num_layers"]]:
                if lid not in self._layer_h2d_enqueued:
                    self._enqueue_deferred_layer_h2d(lid)
        if self.device.type == "cuda":
            cur_stream = torch.cuda.current_stream(self.device)
            if not self._main_h2d_waited and self._h2d_done is not None:
                cur_stream.wait_event(self._h2d_done)
                self._h2d_waited = True
                self._main_h2d_waited = True
            for lid in list(self._layer_h2d_enqueued):
                if lid not in self._layer_h2d_waited:
                    ev = self._layer_h2d_done.get(lid)
                    if ev is not None:
                        cur_stream.wait_event(ev)
                    self._layer_h2d_waited.add(lid)
            for lid in list(self._wkv_outputs.keys()):
                ev = self._wkv_done.get(lid)
                if ev is not None:
                    cur_stream.wait_event(ev)
        self._wkv_outputs.clear()
        self._wkv_allgathered.clear()
        if row_indices.numel() == 0:
            self._active_rows = None
            self._active_fp8_rows.clear()
            self._direct_fp8_active = False
            self._active_mask = None
            self._tp_shard_state = None
            self._prefill_step_src = None
            return

        if all_consumed:
            # All Engram layers (e.g. L1 & L14 before cut_layer=20) already ran; drop staging cleanly.
            self._active_fp8_rows.clear()
            self._direct_fp8_active = False
            self._tp_shard_state = None
            self._prefill_step_src = None
            self._active_rows = None
            if self._active_mask is not None:
                idx_m = row_indices.to(device=self._active_mask.device, dtype=torch.long)
                if self.device.type == "cuda" and self._active_mask.is_cuda:
                    self._active_mask.record_stream(torch.cuda.current_stream(self.device))
                self._active_mask = self._active_mask.index_select(0, idx_m).contiguous()
            return

        if self._direct_fp8_active or self._active_fp8_rows or self._tp_shard_state is not None:
            src = self._prefill_step_src
            if src is not None:
                sel_cpu = row_indices.detach().to(device="cpu", dtype=torch.long)
                if src["kind"] in ("all", "slice"):
                    mapped = sel_cpu + int(src["s0"])
                else:
                    orig_p = src["payload"]
                    orig_idx = (
                        orig_p.detach().to(device="cpu", dtype=torch.long)
                        if isinstance(orig_p, torch.Tensor)
                        else torch.tensor(orig_p, dtype=torch.long)
                    )
                    mapped = orig_idx.index_select(0, sel_cpu)
                prev_consumed = set(self._layers_consumed)
                self.begin_step_h2d(
                    src["engram_ref"],
                    src["staging"],
                    row_indices=mapped,
                    pipeline_layers=False,
                    allow_tp_shard=False,
                    allow_direct_fp8=False,
                )
                self._layers_consumed.update(prev_consumed)
                if self.device.type == "cuda" and not self._h2d_waited and self._h2d_done is not None:
                    torch.cuda.current_stream(self.device).wait_event(self._h2d_done)
                    self._h2d_waited = True
                return

        idx = row_indices.to(device=self._active_rows.device, dtype=torch.long)
        if self.device.type == "cuda":
            cur_stream = torch.cuda.current_stream(self.device)
            if self._active_rows.is_cuda:
                self._active_rows.record_stream(cur_stream)
            if self._active_mask is not None and self._active_mask.is_cuda:
                self._active_mask.record_stream(cur_stream)
        self._active_rows = self._active_rows.index_select(1, idx).contiguous()
        if self._active_mask is not None:
            self._active_mask = self._active_mask.index_select(0, idx).contiguous()

    def layer_fn(
        self, layer_id: int
    ) -> Callable[[torch.Tensor], torch.Tensor] | None:
        mod = self.layers.get(layer_id)
        if mod is None or self._active_rows is None:
            return None
        l_idx = self.layer_index[layer_id]
        if l_idx >= self._active_rows.shape[0]:
            return None

        def _apply(hidden_states: torch.Tensor) -> torch.Tensor:
            if hasattr(mod, "forward_post_wkv"):
                fused = self.layer_fused_inputs(layer_id)
                assert fused is not None
                kv, _, _, mask, _ = fused
                return mod.forward_post_wkv(hidden_states, kv, mask)
            if self._deferred_layer_state is not None and layer_id not in self._layer_h2d_enqueued:
                self._enqueue_deferred_layer_h2d(layer_id)
            if self.device.type == "cuda":
                cur_stream = torch.cuda.current_stream(self.device)
                if layer_id in self._layer_h2d_enqueued:
                    if layer_id not in self._layer_h2d_waited:
                        ev = self._layer_h2d_done.get(layer_id)
                        if ev is not None:
                            self._wait_event_on_stream(cur_stream, ev)
                        self._layer_h2d_waited.add(layer_id)
                elif not self._main_h2d_waited and self._h2d_done is not None:
                    self._wait_event_on_stream(cur_stream, self._h2d_done)
                    self._h2d_waited = True
                    self._main_h2d_waited = True
            assert self._active_rows is not None
            if self.device.type == "cuda":
                cur_stream = torch.cuda.current_stream(self.device)
                if self._active_rows.is_cuda:
                    self._active_rows.record_stream(cur_stream)
                if self._active_mask is not None and self._active_mask.is_cuda:
                    self._active_mask.record_stream(cur_stream)
            self._layers_consumed.add(layer_id)
            return mod(hidden_states, self._active_rows[l_idx], self._active_mask)

        return _apply

    def layer_fused_inputs(
        self, layer_id: int
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None
    ):
        """Return ``(kv, q_weight, k_weight, mask, qk_weight_f32)`` for fused mHC+Engram gate."""
        mod = self.layers.get(layer_id)
        if mod is None or self._active_rows is None:
            return None
        l_idx = self.layer_index[layer_id]
        if l_idx >= self._active_rows.shape[0]:
            return None
        if self._deferred_layer_state is not None and layer_id not in self._layer_h2d_enqueued:
            self._enqueue_deferred_layer_h2d(layer_id)
        cur_stream = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda"
            else None
        )
        wkv_allgathered = getattr(self, "_wkv_allgathered", None)
        already_allgathered = bool(wkv_allgathered is not None and layer_id in wkv_allgathered)
        if wkv_allgathered is not None:
            wkv_allgathered.discard(layer_id)
        if layer_id in self._wkv_outputs:
            kv = self._wkv_outputs.pop(layer_id)
            ev = self._wkv_done.get(layer_id)
            if cur_stream is not None and ev is not None:
                cur_stream.wait_event(ev)
                kv.record_stream(cur_stream)
                if self._active_mask is not None:
                    self._active_mask.record_stream(cur_stream)
            self._layer_h2d_waited.add(layer_id)
            self._h2d_waited = True
            self._main_h2d_waited = True
            self._static_h2d_pending = False
        else:
            if cur_stream is not None:
                if layer_id in self._layer_h2d_enqueued:
                    if layer_id not in self._layer_h2d_waited:
                        ev = self._layer_h2d_done.get(layer_id)
                        if ev is not None:
                            self._wait_event_on_stream(cur_stream, ev)
                        self._layer_h2d_waited.add(layer_id)
                elif not self._main_h2d_waited and self._h2d_done is not None:
                    self._wait_event_on_stream(cur_stream, self._h2d_done)
                    self._h2d_waited = True
                    self._main_h2d_waited = True
                    self._static_h2d_pending = False
                fp8_entry = self._active_fp8_rows.get(l_idx)
                if fp8_entry is not None:
                    fp8_entry[0].record_stream(cur_stream)
                    fp8_entry[1].record_stream(cur_stream)
                elif self._active_rows.is_cuda:
                    self._active_rows.record_stream(cur_stream)
                if self._active_mask is not None and self._active_mask.is_cuda:
                    self._active_mask.record_stream(cur_stream)
            if self._static_async_rec272 and l_idx not in self._rec272_waited_layers:
                _ensure_native_engram_ops()
                if (
                    self._static_direct_fp8_active
                    and l_idx not in self._active_fp8_rows
                    and _NATIVE_ENGRAM_WAIT_PACKED_FP8 is not None
                    and self._rec272_rows_pin is not None
                    and self._rec272_ready_flags_pin is not None
                    and self._rec272_target_seq_pin is not None
                    and self._rec272_num_active_pin is not None
                ):
                    bucket_rows = int(self._active_rows.shape[1])
                    flat_dim = int(self._active_rows.shape[2])
                    t_aligned = ((bucket_rows + 127) // 128) * 128
                    fp8_buf = torch.empty(
                        (bucket_rows, flat_dim), dtype=torch.uint8, device=self.device
                    )
                    sc_buf = torch.empty(
                        (flat_dim // 128, t_aligned), dtype=torch.int32, device=self.device
                    )
                    self._active_fp8_rows[l_idx] = (fp8_buf, sc_buf, bucket_rows)
                    row_map_arg, gflags_arg = self._record272_remap_inputs()
                    if row_map_arg is not None:
                        _NATIVE_ENGRAM_WAIT_PACKED_FP8(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            fp8_buf,
                            sc_buf,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                            row_map_arg,
                            gflags_arg,
                        )
                    else:
                        _NATIVE_ENGRAM_WAIT_PACKED_FP8(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            fp8_buf,
                            sc_buf,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                        )
                    self._rec272_waited_layers.add(l_idx)
                elif (
                    not self._static_direct_fp8_active
                    and _NATIVE_ENGRAM_WAIT_DEQUANT is not None
                    and self._rec272_rows_pin is not None
                    and self._rec272_ready_flags_pin is not None
                    and self._rec272_target_seq_pin is not None
                    and self._rec272_num_active_pin is not None
                ):
                    row_map_arg, gflags_arg = self._record272_remap_inputs()
                    if row_map_arg is not None:
                        _NATIVE_ENGRAM_WAIT_DEQUANT(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            self._active_rows,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                            row_map_arg,
                            gflags_arg,
                        )
                    else:
                        _NATIVE_ENGRAM_WAIT_DEQUANT(
                            self._rec272_rows_pin,
                            self._rec272_mask_pin if l_idx == 0 else None,
                            self._rec272_ready_flags_pin,
                            self._rec272_target_seq_pin,
                            self._rec272_num_active_pin,
                            self._active_rows,
                            self._active_mask if l_idx == 0 else None,
                            int(self.head_dim),
                            int(l_idx),
                        )
                    self._rec272_waited_layers.add(l_idx)
            kv = self._compute_layer_wkv(mod, l_idx, max_ctas=0)

        # Row-sharded Prefill TP AllGather runs on `cur_stream` (main stream) if not already
        # overlapped on `wkv_stream` inside `launch_wkv_async`.
        if self._tp_shard_state is not None and not already_allgathered:
            kv = self._allgather_sharded_kv(kv)
        self._layers_consumed.add(layer_id)
        if (
            self._static_async_rec272
            and cur_stream is not None
            and len(self._rec272_waited_layers) == len(self.layer_ids)
            and all(lid in self._layers_consumed for lid in self.layer_ids)
        ):
            # Each WKV stream has joined the main stream. Only device tensors
            # remain live. External event nodes are visible to the CPU on replay.
            fences = record272_capture_fences.get()
            if fences is not None:
                event = torch.cuda.Event(external=True)
                event.record(cur_stream)
                fences.append((self, event))
        # Release direct-FP8 staging for this layer immediately (safe via prior record_stream).
        self._active_fp8_rows.pop(l_idx, None)
        return kv, mod.q_weight, mod.k_weight, self._active_mask, mod.qk_weight_f32


class _StaticFallbackSignal(Exception):
    """Internal control-flow signal for rare non-fast-path static buffer staging."""
