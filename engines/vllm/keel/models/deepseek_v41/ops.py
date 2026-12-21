# SPDX-License-Identifier: Apache-2.0
"""Custom SM90a CUDA operator bridge and exact PyTorch reference fallbacks for DeepSeek V4.1.

Loads ``_C.abi3.so`` (or ``_C*.so``) lazily via ``torch.ops.load_library`` to expose
``torch.ops.keel_deepseek_v41.*`` operators. When the native extension is unavailable or
tensors reside on CPU, every operator falls back transparently to a bit-faithful
PyTorch reference implementation matching ``csrc/common/keel_deepseek_v41_contract.h`` and
``csrc/common/batch_context.h``.
"""

from __future__ import annotations

import math
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Model & physical layout constants (mirror keel_deepseek_v41_contract.h)
# ---------------------------------------------------------------------------

HIDDEN_SIZE = 5120
QUERY_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = 448
SLIDING_WINDOW = 128
TOPK = 512
DRAFT_BLOCK_SIZE = 5
MAX_VERIFY_SPEC_TOKENS = 7
MAX_VERIFY_WIDTH = MAX_VERIFY_SPEC_TOKENS + 1
VOCAB_SIZE = 129280
MARKOV_RANK = 256
DSPARK_NOISE_TOKEN_ID = 128799

SWA_DATA_BYTES = 512
SWA_SCALE_BYTES = 16
SWA_ROW_BYTES = 528
SWA_RING_ALIGN = 512

NVFP4_DATA_BYTES = 256
NVFP4_SCALE_BYTES = 32
NVFP4_ROW_BYTES = 288
NVFP4_PAGE_ALIGN = 256

EMPTY_PENDING_POSITION = -1
EMPTY_PENDING_POSITION_U32 = 0xFFFFFFFF
SKIP_PREFIX_WRITE = 0xFFFFFFFF

# MlaMode enum
MLA_MODE_DECODE = 0
MLA_MODE_VERIFY = 1
MLA_MODE_MTP = 2
MLA_MODE_PREFILL = 3

# LongKvKind enum
LONG_KV_NONE = 0
LONG_KV_C1 = 1
LONG_KV_C2 = 2

# MlaCtxForm enum
CTX_BF16_RAW = 0
CTX_FP8 = 1
CTX_BF16_GRID = 2

# Sampling domains (mirror sample_contract.h)
RNG_DOMAIN_TARGET = 0
RNG_DOMAIN_DRAFT = 1
RNG_DOMAIN_ACCEPT = 2
MIN_TEMPERATURE = 1e-5


def effective_temperature(
    request_temp: float, draft_temp: float | None = None
) -> float:
    """Return effective temperature matching CUDA `effective_temperature`:
    `draft_temp < 0` inherits `request_temp`; any value `> 0` clamps to `MIN_TEMPERATURE`;
    values `<= 0` denote greedy (`0.0`).
    """
    t = (
        float(request_temp)
        if (draft_temp is None or float(draft_temp) < 0.0)
        else float(draft_temp)
    )
    return max(t, MIN_TEMPERATURE) if t > 0.0 else 0.0


def shifted_logits(
    logits: torch.Tensor, temperature: float | torch.Tensor
) -> torch.Tensor:
    """Subtract the finite row maximum before scaling to avoid FP32 overflow."""
    raw = logits.float()
    raw = raw.masked_fill(~torch.isfinite(raw), -torch.inf)
    peak = raw.amax(dim=-1, keepdim=True)
    return (raw - torch.where(torch.isfinite(peak), peak, 0.0)) / temperature


def shifted_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = shifted_logits(logits, temperature)
    return F.softmax(scaled, dim=-1).nan_to_num(0.0)


_NVFP4_E2M1_MAX = 6.0
_NVFP4_AMAX_FLOOR = 6.0 / 512.0
_MXFP8_MAX = 448.0
_MXFP8_AMAX_FLOOR = 1e-4

_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# ---------------------------------------------------------------------------
# Lazy native library loader
# ---------------------------------------------------------------------------

_NATIVE_LOADED: bool | None = None
_NATIVE_NS: Any = None
_CUDA_AVAILABLE: bool = torch.cuda.is_available()
_OP_CACHE: dict[str, Any] = {}
_UNSET = object()

# Cached module-level availability booleans & direct op callables (bound once on load).
_HAS_NATIVE_FP4_MOE: bool = False
_HAS_LM_HEAD_SMALL_T: bool = False
_HAS_LM_HEAD_FORWARD: bool = False
_HAS_LM_HEAD_LOCAL_ARGMAX: bool = False
_HAS_RMSNORM_LM_HEAD: bool = False
_HAS_RMSNORM_LM_HEAD_LOCAL_ARGMAX: bool = False
_HAS_MHC: bool = False
_HAS_MHC_FINAL_COLLAPSE_TP: bool = False
_HAS_INDEXER: bool = False
_HAS_INDEXER_FULL_SCAN: bool = False
_HAS_FILL_SHORT_CTX_PACKED: bool = False
_HAS_ATTN_PROJ: bool = False
_HAS_DUAL_RMSNORM_SPLIT: bool = False
_HAS_QUANTIZE_GROUPED_FP8: bool = False
_HAS_BATCH_MLA_VIEWS: bool = False
_HAS_MLA_FP8_SHADOW: bool = False

_OP_SPARSE_MLA_FORWARD: Any = None
_OP_SPARSE_MLA_SUPPORTS_SHADOW: bool = False
_OP_MLA_BUILD_FP8_SHADOW_KV: Any = None
_OP_PACK_INDEXER_TOPK: Any = None
_OP_MLA_BATCH_VIEWS_BYTES: Any = None
_OP_BUILD_MLA_VIEWS_BATCH: Any = None
_OP_MOE_ROUTER_TOPK: Any = None
_OP_MOE_ROUTER_SUPPORTS_VL_BIAS: bool = False
_OP_MOE_COMBINE_ADD: Any = None
_OP_MOE_SHARED_MLP: Any = None
_OP_MOE_FP4_ROUTED: Any = None
_OP_MOE_COMBINE_SLOTS: Any = None
_OP_MHC_EXPAND_PRE: Any = None
_OP_MHC_FUSED_POST_PRE: Any = None
_OP_MHC_JUNCTION_TP_STEP: Any = None
_OP_MHC_FINAL_COLLAPSE: Any = None
_OP_MHC_FINAL_COLLAPSE_TP_STEP: Any = None
_OP_MHC_SYNC_MIXES: Any = None
_OP_INDEXER_C1_RESCORE: Any = None
_OP_INDEXER_FULL_SCAN: Any = None
_OP_INDEXER_K_STORE: Any = None
_OP_INDEXER_Q_QUANT: Any = None
_OP_FILL_SHORT_CTX_PACKED: Any = None
_OP_ATTN_K5_SMALL_T: Any = None
_OP_ATTN_WQB_SMALL_T: Any = None
_OP_ATTN_WQB_ROPE: Any = None
_OP_ATTN_WO_AB_SMALL_T: Any = None
_OP_ATTN_DUAL_RMSNORM_SPLIT: Any = None
_OP_QUANTIZE_GROUPED_FP8: Any = None

_NEXT_MOCK_HANDLE: int = 1
_MOCK_HX_STATES: dict[int, dict[str, Any]] = {}
_MOCK_MARKOV_PLANS: dict[int, dict[str, Any]] = {}


def _bind_native_ops() -> None:
    global _NATIVE_NS, _CUDA_AVAILABLE
    global _HAS_NATIVE_FP4_MOE, _HAS_LM_HEAD_SMALL_T, _HAS_LM_HEAD_FORWARD
    global _HAS_LM_HEAD_LOCAL_ARGMAX, _HAS_RMSNORM_LM_HEAD, _HAS_RMSNORM_LM_HEAD_LOCAL_ARGMAX
    global _HAS_MHC, _HAS_MHC_FINAL_COLLAPSE_TP
    global _HAS_INDEXER, _HAS_INDEXER_FULL_SCAN, _HAS_FILL_SHORT_CTX_PACKED
    global _HAS_ATTN_PROJ, _HAS_DUAL_RMSNORM_SPLIT, _HAS_QUANTIZE_GROUPED_FP8, _HAS_BATCH_MLA_VIEWS
    global _HAS_MLA_FP8_SHADOW
    global _OP_SPARSE_MLA_FORWARD, _OP_SPARSE_MLA_SUPPORTS_SHADOW, _OP_MLA_BUILD_FP8_SHADOW_KV, _OP_PACK_INDEXER_TOPK
    global _OP_MLA_BATCH_VIEWS_BYTES, _OP_BUILD_MLA_VIEWS_BATCH
    global _OP_MOE_ROUTER_TOPK, _OP_MOE_ROUTER_SUPPORTS_VL_BIAS, _OP_MOE_COMBINE_ADD, _OP_MOE_SHARED_MLP
    global _OP_MOE_FP4_ROUTED, _OP_MOE_COMBINE_SLOTS
    global _OP_MHC_EXPAND_PRE, _OP_MHC_FUSED_POST_PRE, _OP_MHC_JUNCTION_TP_STEP
    global _OP_MHC_FINAL_COLLAPSE, _OP_MHC_FINAL_COLLAPSE_TP_STEP, _OP_MHC_SYNC_MIXES
    global _OP_INDEXER_C1_RESCORE, _OP_INDEXER_FULL_SCAN, _OP_INDEXER_K_STORE, _OP_INDEXER_Q_QUANT
    global _OP_FILL_SHORT_CTX_PACKED
    global _OP_ATTN_K5_SMALL_T, _OP_ATTN_WQB_SMALL_T, _OP_ATTN_WQB_ROPE, _OP_ATTN_WO_AB_SMALL_T
    global _OP_ATTN_DUAL_RMSNORM_SPLIT, _OP_QUANTIZE_GROUPED_FP8

    _OP_CACHE.clear()
    _CUDA_AVAILABLE = torch.cuda.is_available()
    ns = getattr(torch.ops, "keel_deepseek_v41", None) if _NATIVE_LOADED else None
    _NATIVE_NS = ns

    def _get(name: str) -> Any:
        op = getattr(ns, name, None) if ns is not None else None
        _OP_CACHE[name] = op
        return op

    _OP_SPARSE_MLA_FORWARD = _get("sparse_mla_forward")
    _OP_MLA_BUILD_FP8_SHADOW_KV = _get("mla_build_fp8_shadow_kv")
    _OP_SPARSE_MLA_SUPPORTS_SHADOW = False
    if _OP_SPARSE_MLA_FORWARD is not None:
        try:
            _ov = getattr(_OP_SPARSE_MLA_FORWARD, "default", _OP_SPARSE_MLA_FORWARD)
            _OP_SPARSE_MLA_SUPPORTS_SHADOW = {"shadow_kv", "dense_causal_long"} <= {
                arg.name for arg in _ov._schema.arguments
            }
        except Exception:
            _OP_SPARSE_MLA_SUPPORTS_SHADOW = False
    _OP_PACK_INDEXER_TOPK = _get("pack_indexer_topk")
    _OP_MLA_BATCH_VIEWS_BYTES = _get("mla_batch_views_bytes")
    _OP_BUILD_MLA_VIEWS_BATCH = _get("build_mla_views_batch")
    _OP_MOE_ROUTER_TOPK = _get("moe_router_topk")
    _OP_MOE_ROUTER_SUPPORTS_VL_BIAS = False
    if _OP_MOE_ROUTER_TOPK is not None:
        try:
            _ov = getattr(_OP_MOE_ROUTER_TOPK, "default", _OP_MOE_ROUTER_TOPK)
            _OP_MOE_ROUTER_SUPPORTS_VL_BIAS = {"bias_vl", "image_mask"} <= {
                arg.name for arg in _ov._schema.arguments
            }
        except Exception:
            _OP_MOE_ROUTER_SUPPORTS_VL_BIAS = False
    _OP_MOE_COMBINE_ADD = _get("moe_combine_add")
    _OP_MOE_SHARED_MLP = _get("moe_shared_mlp_small_t")
    _OP_MOE_FP4_ROUTED = _get("moe_fp4_routed")
    _OP_MOE_COMBINE_SLOTS = _get("moe_combine_slots")
    _OP_MHC_EXPAND_PRE = _get("mhc_expand_pre")
    _OP_MHC_FUSED_POST_PRE = _get("mhc_fused_post_pre")
    _OP_MHC_JUNCTION_TP_STEP = _get("mhc_junction_tp_step")
    _OP_MHC_FINAL_COLLAPSE = _get("mhc_final_collapse")
    _OP_MHC_FINAL_COLLAPSE_TP_STEP = _get("mhc_final_collapse_tp_step")
    _OP_MHC_SYNC_MIXES = _get("mhc_sync_mixes")
    _OP_INDEXER_C1_RESCORE = _get("indexer_c1_rescore")
    _OP_INDEXER_FULL_SCAN = _get("indexer_full_scan")
    _OP_INDEXER_K_STORE = _get("indexer_k_norm_rope_mxfp4_store")
    _OP_INDEXER_Q_QUANT = _get("indexer_q_rope_mxfp4_quant")
    _OP_FILL_SHORT_CTX_PACKED = _get("fill_short_context_packed_topk")
    _OP_ATTN_K5_SMALL_T = _get("attn_k5_small_t")
    _OP_ATTN_WQB_SMALL_T = _get("attn_wqb_small_t")
    _OP_ATTN_WQB_ROPE = _get("attn_wqb_rope")
    _OP_ATTN_WO_AB_SMALL_T = _get("attn_wo_ab_small_t")
    _OP_ATTN_DUAL_RMSNORM_SPLIT = _get("attn_dual_rmsnorm_split")
    _OP_QUANTIZE_GROUPED_FP8 = _get("quantize_grouped_bf16_to_fp8")

    cuda_ok = _CUDA_AVAILABLE
    _HAS_NATIVE_FP4_MOE = (
        cuda_ok and _OP_MOE_FP4_ROUTED is not None and _get("moe_fp4_pack_weights") is not None
    )
    _HAS_LM_HEAD_SMALL_T = cuda_ok and _get("lm_head_small_t") is not None
    _HAS_LM_HEAD_FORWARD = cuda_ok and _get("lm_head_forward") is not None
    _HAS_LM_HEAD_LOCAL_ARGMAX = cuda_ok and _get("lm_head_local_argmax") is not None
    _HAS_RMSNORM_LM_HEAD = cuda_ok and _get("rmsnorm_lm_head") is not None
    _HAS_RMSNORM_LM_HEAD_LOCAL_ARGMAX = cuda_ok and _get("rmsnorm_lm_head_local_argmax") is not None
    _HAS_MHC = cuda_ok and _OP_MHC_FUSED_POST_PRE is not None
    _HAS_MHC_FINAL_COLLAPSE_TP = cuda_ok and _OP_MHC_FINAL_COLLAPSE_TP_STEP is not None
    _HAS_INDEXER = cuda_ok and _OP_INDEXER_C1_RESCORE is not None
    _HAS_INDEXER_FULL_SCAN = cuda_ok and _OP_INDEXER_FULL_SCAN is not None
    _HAS_FILL_SHORT_CTX_PACKED = cuda_ok and _OP_FILL_SHORT_CTX_PACKED is not None
    _HAS_ATTN_PROJ = cuda_ok and _OP_ATTN_K5_SMALL_T is not None
    _HAS_DUAL_RMSNORM_SPLIT = cuda_ok and _OP_ATTN_DUAL_RMSNORM_SPLIT is not None
    _HAS_QUANTIZE_GROUPED_FP8 = cuda_ok and _OP_QUANTIZE_GROUPED_FP8 is not None
    _HAS_BATCH_MLA_VIEWS = (
        cuda_ok and _OP_BUILD_MLA_VIEWS_BATCH is not None and _OP_MLA_BATCH_VIEWS_BYTES is not None
    )
    _HAS_MLA_FP8_SHADOW = (
        cuda_ok
        and _OP_MLA_BUILD_FP8_SHADOW_KV is not None
        and _OP_SPARSE_MLA_SUPPORTS_SHADOW
    )


def _try_load_native() -> bool:
    global _NATIVE_LOADED
    if _NATIVE_LOADED is not None:
        return _NATIVE_LOADED

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_C.abi3.so",
        pkg_dir / "_C.so",
        *sorted(pkg_dir.glob("_C*.so")),
    ]
    seen: set[Path] = set()
    failure = None
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            torch.ops.load_library(str(path))
            _NATIVE_LOADED = True
            _bind_native_ops()
            return True
        except OSError as exc:
            failure = exc

    # torch.ops materializes namespaces on attribute lookup. Only an
    # operator lookup can distinguish an external registration from an
    # empty namespace after the loader failed.
    _NATIVE_LOADED = hasattr(torch.ops.keel_deepseek_v41, "markov_draft_step")
    if failure is not None and not _NATIVE_LOADED and _CUDA_AVAILABLE:
        _NATIVE_LOADED = None
        raise RuntimeError("DEEPSEEK_V41 CUDA extension could not be loaded") from failure
    _bind_native_ops()
    return _NATIVE_LOADED


def has_native_ops() -> bool:
    """Return True if the compiled ``keel_deepseek_v41`` extension library is loaded."""
    if _NATIVE_LOADED is None:
        return _try_load_native()
    return _NATIVE_LOADED


def _get_native_op(name: str) -> Any:
    if _NATIVE_LOADED is None:
        _try_load_native()
    if not _NATIVE_LOADED:
        return None
    op = _OP_CACHE.get(name, _UNSET)
    if op is _UNSET:
        op = getattr(_NATIVE_NS, name, None) if _NATIVE_NS is not None else None
        _OP_CACHE[name] = op
    return op


def has_native_op(name: str) -> bool:
    """Return True if a specific ``torch.ops.keel_deepseek_v41.<name>`` op is registered."""
    return _get_native_op(name) is not None


def _use_native(name: str, *tensors: torch.Tensor | None) -> bool:
    if _get_native_op(name) is None:
        return False
    found_tensor = False
    for t in tensors:
        if t is not None:
            found_tensor = True
            if not t.is_cuda:
                return False
    return found_tensor or _CUDA_AVAILABLE


def align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


# ---------------------------------------------------------------------------
# RoPE & Planar MXFP8 / B1 NVFP4 codecs (exact reference implementations)
# ---------------------------------------------------------------------------


def apply_rope_512(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    nope_dim: int = NOPE_DIM,
    rope_dim: int = ROPE_DIM,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply GPT-J interleaved RoPE (or inverse RoPE) to the last ``rope_dim`` channels.

    Supports shapes ``[T, D]`` and ``[T, H, D]`` where ``D = nope_dim + rope_dim``.
    ``cos_sin_cache`` has shape ``[max_pos, rope_dim]`` with ``cos || sin``.
    """
    if x.shape[0] == 0:
        return x.clone()
    half = rope_dim // 2
    pos = positions.to(dtype=torch.long, device=cos_sin_cache.device)
    cs = cos_sin_cache.index_select(0, pos).to(dtype=torch.float32, device=x.device)
    cos = cs[:, :half]
    sin = cs[:, half : half * 2]
    if x.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    out = x.clone()
    rope_part = x[..., nope_dim : nope_dim + rope_dim].float()
    even = rope_part[..., 0::2]
    odd = rope_part[..., 1::2]
    if inverse:
        rot_even = even * cos + odd * sin
        rot_odd = odd * cos - even * sin
    else:
        rot_even = even * cos - odd * sin
        rot_odd = odd * cos + even * sin
    rotated = torch.stack((rot_even, rot_odd), dim=-1).reshape(*x.shape[:-1], rope_dim)
    out[..., nope_dim : nope_dim + rope_dim] = rotated.to(x.dtype)
    return out


def encode_mxfp8_row_512(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``[..., 512]`` tensor into planar MXFP8 ``(data_u8 [..., 512], scale_u8 [..., 16])``.

    Matches ``deepseek_v41::state::cache::Mxfp8Row512``: 16 groups of 32 channels,
    amax floor ``1e-4``, UE8M0 scale = smallest power of two >= ``amax / 448``.
    """
    orig_shape = x.shape[:-1]
    xf = x.float().reshape(*orig_shape, 16, 32)
    amax = xf.abs().amax(dim=-1).clamp_min(_MXFP8_AMAX_FLOOR)
    exp = torch.ceil(torch.log2(amax / _MXFP8_MAX)).to(torch.int32)
    e8 = (exp + 127).clamp(1, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), e8.to(torch.int32) - 127)
    scaled = (xf / scale.unsqueeze(-1)).clamp(-_MXFP8_MAX, _MXFP8_MAX)
    data_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).reshape(*orig_shape, 512)
    return data_u8, e8


def decode_mxfp8_row_512(data_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode planar MXFP8 ``(data_u8 [..., 512], scale_u8 [..., 16])`` to float32 ``[..., 512]``."""
    orig_shape = data_u8.shape[:-1]
    vals = data_u8.view(torch.float8_e4m3fn).float().reshape(*orig_shape, 16, 32)
    scale = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32, device=scale_u8.device),
        scale_u8.to(torch.int32) - 127,
    )
    return (vals * scale.unsqueeze(-1)).reshape(*orig_shape, 512)


def _e2m1_rn_codes(y: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even E2M1 4-bit codes matching ``nvfp4_kv::e2m1_rn``."""
    a = y.abs()
    m = torch.zeros(y.shape, dtype=torch.uint8, device=y.device)
    m = torch.where((a > 0.25) & (a < 0.75), torch.full_like(m, 1), m)
    m = torch.where((a >= 0.75) & (a <= 1.25), torch.full_like(m, 2), m)
    m = torch.where((a > 1.25) & (a < 1.75), torch.full_like(m, 3), m)
    m = torch.where((a >= 1.75) & (a <= 2.5), torch.full_like(m, 4), m)
    m = torch.where((a > 2.5) & (a < 3.5), torch.full_like(m, 5), m)
    m = torch.where((a >= 3.5) & (a <= 5.0), torch.full_like(m, 6), m)
    m = torch.where(a > 5.0, torch.full_like(m, 7), m)
    neg = (y < 0.0) & (m != 0)
    return torch.where(neg, m | 8, m)


def encode_nvfp4_b1_row_512(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``[..., 512]`` tensor into planar B1 NVFP4 ``(data_u8 [..., 256], scale_u8 [..., 32])``.

    Matches ``deepseek_v41::kernels::sm90a::nvfp4_kv::encode_row`` bit-for-bit:
    32 groups of 16 channels with E4M3 scales and B1 byte-local word packing.
    """
    orig_shape = x.shape[:-1]
    xf = x.float().reshape(*orig_shape, 32, 16)
    amax = xf.abs().amax(dim=-1).clamp_min(_NVFP4_AMAX_FLOOR)
    raw_scale = (amax / _NVFP4_E2M1_MAX).clamp(0.0, _MXFP8_MAX)
    scale_fp8 = raw_scale.to(torch.float8_e4m3fn)
    scale_u8 = scale_fp8.view(torch.uint8)
    s = scale_fp8.float().clamp_min(1.0 / 512.0)

    y = (xf / s.unsqueeze(-1)).clamp(-_NVFP4_E2M1_MAX, _NVFP4_E2M1_MAX)
    codes = _e2m1_rn_codes(y).reshape(*orig_shape, 64, 8)
    c_lo = codes[..., :4]  # slots 0..3
    c_hi = codes[..., 4:]  # slots 4..7
    packed = (
        (((c_lo >> 3) & 1) << 7)
        | (((c_hi >> 2) & 1) << 6)
        | (((c_hi >> 3) & 1) << 5)
        | ((c_lo & 7) << 2)
        | (c_hi & 3)
    ).to(torch.uint8)
    return packed.reshape(*orig_shape, 256), scale_u8.reshape(*orig_shape, 32)


def decode_nvfp4_b1_row_512(
    data_u8: torch.Tensor, scale_u8: torch.Tensor
) -> torch.Tensor:
    """Decode planar B1 NVFP4 ``(data_u8 [..., 256], scale_u8 [..., 32])`` to float32 ``[..., 512]``."""
    orig_shape = data_u8.shape[:-1]
    b = data_u8.reshape(*orig_shape, 64, 4).to(torch.int32)
    c_lo = (((b >> 7) & 1) << 3) | ((b >> 2) & 7)
    c_hi = (((b >> 5) & 1) << 3) | (((b >> 6) & 1) << 2) | (b & 3)
    codes = torch.cat((c_lo, c_hi), dim=-1).reshape(*orig_shape, 32, 16)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=data_u8.device)
    vals = lut[codes]
    scales = scale_u8.view(torch.float8_e4m3fn).float().reshape(*orig_shape, 32, 1)
    return (vals * scales).reshape(*orig_shape, 512)


# ---------------------------------------------------------------------------
# Philox4x32-10 RNG (matches csrc/spec/sample_contract.h)
# ---------------------------------------------------------------------------


def _philox4x32_10_u32(
    c0: torch.Tensor,
    c1: int,
    c2: int,
    c3: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Philox4x32-10 over 1D int64 tensor ``c0`` (values in 0..2^32-1)."""
    mask32 = 0xFFFFFFFF
    v0 = c0.to(torch.int64) & mask32
    v1 = torch.full_like(v0, c1 & mask32)
    v2 = torch.full_like(v0, c2 & mask32)
    v3 = torch.full_like(v0, c3 & mask32)
    k0 = seed & mask32
    k1 = (seed >> 32) & mask32

    for _ in range(10):
        p0 = v0 * 0xD2511F53
        p1 = v2 * 0xCD9E8D57
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        v0 = (hi1 ^ v1 ^ k0) & mask32
        v1 = lo1
        v2 = (hi0 ^ v3 ^ k1) & mask32
        v3 = lo0
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    return v0, v1, v2, v3


def _gumbel_from_u32(words: torch.Tensor) -> torch.Tensor:
    """Convert uint32-in-int64 tensor to Gumbel(0, 1) matching ``gumbel_from_word``."""
    two_m32 = 2.3283064365386963e-10
    lo_mask = words < 0x80000000
    u = (words.float() + 0.5) * two_m32
    inv_words = (~words) & 0xFFFFFFFF
    v = (inv_words.float() + 0.5) * two_m32
    exp1 = torch.where(lo_mask, -torch.log(u.clamp_min(1e-38)), -torch.log1p(-v.clamp(max=0.9999999)))
    return -torch.log(exp1.clamp_min(1e-38))


def _uniform_from_u32_scalar(word: int) -> float:
    return (float((word & 0xFFFFFFFF) >> 9) + 0.5) * 1.1920928955078125e-07


def _philox_gumbel_vocab(
    vocab_size: int,
    *,
    pos: int,
    domain: int,
    round_idx: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    n_quads = (vocab_size + 3) // 4
    c0 = torch.arange(n_quads, dtype=torch.int64, device=device)
    v0, v1, v2, v3 = _philox4x32_10_u32(c0, pos, domain, round_idx, seed)
    words = torch.stack((v0, v1, v2, v3), dim=-1).reshape(-1)[:vocab_size]
    return _gumbel_from_u32(words)


def _philox_accept_uniform(
    row_j: int, pos: int, round_idx: int, seed: int
) -> float:
    c0 = torch.tensor([row_j], dtype=torch.int64)
    v0, _, _, _ = _philox4x32_10_u32(c0, pos, RNG_DOMAIN_ACCEPT, round_idx, seed)
    return _uniform_from_u32_scalar(int(v0[0].item()))


# ---------------------------------------------------------------------------
# MLA Operators
# ---------------------------------------------------------------------------


def pack_indexer_topk(
    topk_indices: torch.Tensor,
    topk_positions_out: torch.Tensor,
    topk_counts_out: torch.Tensor,
) -> None:
    """Compact non-negative indexer top-k entries per row into dense prefix + counts."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_PACK_INDEXER_TOPK is not None
        and topk_indices.is_cuda
        and topk_positions_out.is_cuda
        and topk_counts_out.is_cuda
    ):
        _OP_PACK_INDEXER_TOPK(topk_indices, topk_positions_out, topk_counts_out)
        return

    num_rows = topk_indices.shape[0]
    if num_rows == 0:
        return
    valid = topk_indices >= 0
    counts = valid.sum(dim=-1, dtype=torch.int32)
    topk_counts_out[:num_rows].copy_(counts)

    # Stable partition: valid entries first, preserving relative order.
    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
    packed = torch.gather(topk_indices, 1, order)
    width = min(packed.shape[1], topk_positions_out.shape[1])
    packed_valid = packed[:, :width] >= 0
    topk_positions_out[:num_rows, :width].copy_(
        torch.where(packed_valid, packed[:, :width], torch.zeros_like(packed[:, :width]))
    )
    if width < topk_positions_out.shape[1]:
        topk_positions_out[:num_rows, width:].zero_()


def sparse_mla_prepare(
    mode: int,
    long_kv: int,
    tp: int,
    max_rows: int,
    max_visible: int,
    ctx_form: int = CTX_BF16_RAW,
) -> int:
    """Return GPU workspace byte size required for a ``sparse_mla_forward`` configuration."""
    if tp in (4, 8) and _use_native("sparse_mla_prepare"):
        return int(
            torch.ops.keel_deepseek_v41.sparse_mla_prepare(
                mode, long_kv, tp, max_rows, max_visible, ctx_form
            )
        )
    return max(1024, align_up(max_rows * 64, 256))


def sparse_mla_workspace_info(
    mode: int,
    long_kv: int,
    tp: int,
    max_rows: int,
    max_visible: int,
    ctx_form: int = CTX_BF16_RAW,
) -> tuple[int, int]:
    """Return ``(total_bytes, flag_bytes_per_row)`` for a ``sparse_mla_forward`` configuration."""
    if tp in (4, 8) and _use_native("sparse_mla_workspace_info"):
        total_b, flag_stride = torch.ops.keel_deepseek_v41.sparse_mla_workspace_info(
            mode, long_kv, tp, max_rows, max_visible, ctx_form
        )
        return int(total_b), int(flag_stride)
    return sparse_mla_prepare(mode, long_kv, tp, max_rows, max_visible, ctx_form), 0


def sparse_mla_breakpoints(
    mode: int,
    long_kv: int,
    tp: int,
    ctx_form: int = CTX_BF16_RAW,
) -> tuple[list[int], list[int]]:
    """Return ``(row_breakpoints, context_breakpoints)`` for plan bucketing."""
    if tp in (4, 8) and _use_native("sparse_mla_breakpoints"):
        row_bps, ctx_bps = torch.ops.keel_deepseek_v41.sparse_mla_breakpoints(
            mode, long_kv, tp, ctx_form
        )
        return [int(x) for x in row_bps], [int(x) for x in ctx_bps]
    return [1], [1]


def _read_planar_swa_row(
    rings: torch.Tensor,
    slot_id: int,
    ring_cap: int,
    pos: int,
) -> torch.Tensor:
    ring_pos = pos % ring_cap
    row_base = rings[slot_id]
    data = row_base[ring_pos * SWA_DATA_BYTES : (ring_pos + 1) * SWA_DATA_BYTES]
    scale_off = ring_cap * SWA_DATA_BYTES + ring_pos * SWA_SCALE_BYTES
    scale = row_base[scale_off : scale_off + SWA_SCALE_BYTES]
    return decode_mxfp8_row_512(data, scale)


def _read_planar_nvfp4_row(
    latent_cache: torch.Tensor,
    page_id: int,
    in_page_row: int,
    rows_per_page: int,
) -> torch.Tensor:
    page = latent_cache[page_id]
    if page.ndim == 2:
        # Support the 3D [num_pages, rows_per_page, 288] layout.
        raw = page[in_page_row]
        data = raw[:NVFP4_DATA_BYTES]
        scale = raw[NVFP4_DATA_BYTES : NVFP4_DATA_BYTES + NVFP4_SCALE_BYTES]
        return decode_nvfp4_b1_row_512(data, scale)
    data = page[in_page_row * NVFP4_DATA_BYTES : (in_page_row + 1) * NVFP4_DATA_BYTES]
    scale_off = rows_per_page * NVFP4_DATA_BYTES + in_page_row * NVFP4_SCALE_BYTES
    scale = page[scale_off : scale_off + NVFP4_SCALE_BYTES]
    return decode_nvfp4_b1_row_512(data, scale)


def has_native_mla_fp8_shadow() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_MLA_FP8_SHADOW if _NATIVE_LOADED else False


def mla_build_fp8_shadow_kv(
    *,
    latent_cache: torch.Tensor,
    latent_page_stride_bytes: int,
    page_table: torch.Tensor,
    page_counts: torch.Tensor,
    committed_tokens: torch.Tensor,
    query_spans: torch.Tensor | None,
    tokens_per_page: int,
    compress_ratio: int,
    shadow_kv_out: torch.Tensor,
    shadow_scales_out: torch.Tensor,
    req_offsets_out: torch.Tensor,
    req_lens_out: torch.Tensor,
) -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    assert _OP_MLA_BUILD_FP8_SHADOW_KV is not None
    _OP_MLA_BUILD_FP8_SHADOW_KV(
        latent_cache,
        int(latent_page_stride_bytes),
        page_table,
        page_counts,
        committed_tokens,
        query_spans,
        int(tokens_per_page),
        int(compress_ratio),
        shadow_kv_out,
        shadow_scales_out,
        req_offsets_out,
        req_lens_out,
    )


def has_native_batch_mla_views() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_BATCH_MLA_VIEWS if _NATIVE_LOADED else False


def mla_batch_views_bytes(
    max_requests: int,
    num_layers: int,
    *,
    shared_curr: bool = False,
) -> int:
    if _NATIVE_LOADED is None:
        _try_load_native()
    if _OP_MLA_BATCH_VIEWS_BYTES is not None:
        return int(_OP_MLA_BATCH_VIEWS_BYTES(int(max_requests), int(num_layers), bool(shared_curr)))
    return 0


def build_mla_views_batch(
    *,
    layer_ring_ptrs: torch.Tensor,
    cut_layer: int,
    swa_hist_slot_ids: torch.Tensor,
    swa_early_valid_begin: torch.Tensor,
    swa_early_valid_end: torch.Tensor,
    swa_late_valid_begin: torch.Tensor | None,
    swa_late_valid_end: torch.Tensor | None,
    swa_shared_curr_rings: torch.Tensor | None,
    swa_curr_slot_ids: torch.Tensor,
    swa_hist_cap: int,
    swa_curr_cap: int,
    swa_hist_stride_bytes: int,
    swa_curr_stride_bytes: int,
    page_table: torch.Tensor | None,
    page_counts: torch.Tensor | None,
    committed_tokens: torch.Tensor | None,
    views_out: torch.Tensor,
) -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    _OP_BUILD_MLA_VIEWS_BATCH(
        layer_ring_ptrs,
        int(cut_layer),
        swa_hist_slot_ids,
        swa_early_valid_begin,
        swa_early_valid_end,
        swa_late_valid_begin,
        swa_late_valid_end,
        swa_shared_curr_rings,
        swa_curr_slot_ids,
        int(swa_hist_cap),
        int(swa_curr_cap),
        int(swa_hist_stride_bytes),
        int(swa_curr_stride_bytes),
        page_table,
        page_counts,
        committed_tokens,
        views_out,
    )


def sparse_mla_forward(
    *,
    mode: int,
    long_kv: int,
    tp: int,
    ctx_form: int,
    max_rows: int,
    max_visible: int,
    q: torch.Tensor,
    sink: torch.Tensor,
    rope: torch.Tensor,
    query_spans: torch.Tensor,
    row_requests: torch.Tensor,
    swa_hist_rings: torch.Tensor,
    swa_hist_slot_ids: torch.Tensor,
    swa_hist_valid_begin: torch.Tensor,
    swa_hist_valid_end: torch.Tensor,
    swa_curr_rings: torch.Tensor,
    swa_curr_slot_ids: torch.Tensor,
    swa_hist_cap: int,
    swa_curr_cap: int,
    swa_hist_stride_bytes: int,
    swa_curr_stride_bytes: int,
    page_table: torch.Tensor | None,
    page_counts: torch.Tensor | None,
    committed_tokens: torch.Tensor | None,
    tokens_per_page: int,
    latent_cache: torch.Tensor | None,
    latent_page_stride_bytes: int,
    topk_positions: torch.Tensor | None,
    topk_counts: torch.Tensor | None,
    query_tiles: torch.Tensor | None,
    device_rows: torch.Tensor | None,
    device_requests: torch.Tensor | None,
    workspace: torch.Tensor,
    out_bf16: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_fp8_scales: torch.Tensor | None = None,
    precomputed_views: torch.Tensor | None = None,
    view_layer_index: int = 0,
    view_num_layers: int = 0,
    view_shared_curr: bool = False,
    shadow_kv: torch.Tensor | None = None,
    shadow_scales: torch.Tensor | None = None,
    shadow_req_offsets: torch.Tensor | None = None,
    shadow_req_lens: torch.Tensor | None = None,
    dense_causal_long: bool = False,
) -> None:
    """Execute 4-mode SM90 native Sparse MLA (Decode / Verify / MTP / Prefill)."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    native_heads_ok = tp in (4, 8) and (
        (q.ndim == 3 and q.shape[1] == QUERY_HEADS // tp)
        or (q.ndim == 2 and q.shape[1] == (QUERY_HEADS // tp) * HEAD_DIM)
    )
    if (
        native_heads_ok
        and _OP_SPARSE_MLA_FORWARD is not None
        and q.is_cuda
        and swa_hist_rings.is_cuda
        and out_bf16.is_cuda
    ):
        has_long = long_kv != LONG_KV_NONE
        if _OP_SPARSE_MLA_SUPPORTS_SHADOW and shadow_kv is not None:
            _OP_SPARSE_MLA_FORWARD(
                mode,
                long_kv,
                tp,
                ctx_form,
                max_rows,
                max_visible,
                q,
                sink,
                rope,
                query_spans,
                row_requests,
                swa_hist_rings,
                swa_hist_slot_ids,
                swa_hist_valid_begin,
                swa_hist_valid_end,
                swa_curr_rings,
                swa_curr_slot_ids,
                swa_hist_cap,
                swa_curr_cap,
                swa_hist_stride_bytes,
                swa_curr_stride_bytes,
                page_table if has_long else None,
                page_counts if has_long else None,
                committed_tokens if has_long else None,
                tokens_per_page,
                latent_cache if has_long else None,
                latent_page_stride_bytes,
                topk_positions if has_long else None,
                topk_counts if has_long else None,
                query_tiles if (query_tiles is not None and query_tiles.numel() > 0) else None,
                device_rows if (device_rows is not None and device_rows.numel() > 0) else None,
                device_requests if (device_requests is not None and device_requests.numel() > 0) else None,
                workspace,
                out_bf16,
                out_fp8,
                out_fp8_scales,
                precomputed_views,
                view_layer_index,
                view_num_layers,
                view_shared_curr,
                shadow_kv,
                shadow_scales,
                shadow_req_offsets,
                shadow_req_lens,
                bool(dense_causal_long),
            )
            return
        _OP_SPARSE_MLA_FORWARD(
            mode,
            long_kv,
            tp,
            ctx_form,
            max_rows,
            max_visible,
            q,
            sink,
            rope,
            query_spans,
            row_requests,
            swa_hist_rings,
            swa_hist_slot_ids,
            swa_hist_valid_begin,
            swa_hist_valid_end,
            swa_curr_rings,
            swa_curr_slot_ids,
            swa_hist_cap,
            swa_curr_cap,
            swa_hist_stride_bytes,
            swa_curr_stride_bytes,
            page_table if has_long else None,
            page_counts if has_long else None,
            committed_tokens if has_long else None,
            tokens_per_page,
            latent_cache if has_long else None,
            latent_page_stride_bytes,
            topk_positions if has_long else None,
            topk_counts if has_long else None,
            query_tiles if (query_tiles is not None and query_tiles.numel() > 0) else None,
            device_rows if (device_rows is not None and device_rows.numel() > 0) else None,
            device_requests if (device_requests is not None and device_requests.numel() > 0) else None,
            workspace,
            out_bf16,
            out_fp8,
            out_fp8_scales,
            precomputed_views,
            view_layer_index,
            view_num_layers,
            view_shared_curr,
        )
        return

    num_rows = (
        int(device_rows[0].item())
        if (device_rows is not None and device_rows.numel() > 0)
        else q.shape[0]
    )
    if num_rows == 0:
        return

    num_heads = q.shape[1]
    scale = HEAD_DIM**-0.5
    spans_cpu = query_spans.cpu().tolist()
    row_req_cpu = row_requests[:num_rows].cpu().tolist()
    hist_slots_cpu = swa_hist_slot_ids.cpu().tolist()
    curr_slots_cpu = swa_curr_slot_ids.cpu().tolist()
    vb_cpu = swa_hist_valid_begin.cpu().tolist()
    ve_cpu = swa_hist_valid_end.cpu().tolist()
    pt_cpu = page_table.cpu().tolist() if (page_table is not None and page_table.numel() > 0) else []
    pc_cpu = page_counts.cpu().tolist() if (page_counts is not None and page_counts.numel() > 0) else []
    sink_f = sink[:num_heads].float().to(q.device)

    cr = 0
    if long_kv == LONG_KV_C1:
        cr = 1
    elif long_kv == LONG_KV_C2:
        cr = 2
    rows_per_page = (tokens_per_page // cr) if cr > 0 else 0

    tk_pos_cpu = topk_positions[:num_rows].cpu().tolist() if (cr > 0 and topk_positions is not None) else None
    tk_cnt_cpu = topk_counts[:num_rows].cpu().tolist() if (cr > 0 and topk_counts is not None) else None

    q_positions = torch.empty((num_rows,), dtype=torch.int64, device=q.device)
    raw_out = torch.zeros((num_rows, num_heads, HEAD_DIM), dtype=torch.float32, device=q.device)

    for t in range(num_rows):
        r = row_req_cpu[t]
        row_begin, row_count, first_pos = spans_cpu[r]
        q_pos = first_pos + (t - row_begin)
        q_positions[t] = q_pos

        hist_slot = hist_slots_cpu[r]
        curr_slot = curr_slots_cpu[r]
        # Support valid_begin/end indexed either per-request [B] or per-slot [max_seqs].
        if len(vb_cpu) == len(spans_cpu):
            h_begin, h_end = vb_cpu[r], ve_cpu[r]
        else:
            h_begin, h_end = vb_cpu[hist_slot], ve_cpu[hist_slot]

        kv_rows: list[torch.Tensor] = []

        if mode == MLA_MODE_MTP:
            # Non-causal intra-block: up to 128 committed history + full block [first_pos, first_pos + row_count).
            hist_lo = max(h_begin, first_pos - SLIDING_WINDOW)
            hist_hi = min(h_end, first_pos)
            for p in range(hist_lo, hist_hi):
                kv_rows.append(_read_planar_swa_row(swa_hist_rings, hist_slot, swa_hist_cap, p))
            for p in range(first_pos, first_pos + row_count):
                kv_rows.append(_read_planar_swa_row(swa_curr_rings, curr_slot, swa_curr_cap, p))
        else:
            # Causal SWA window: [max(floor, q_pos - 127), q_pos].
            win_lo = max(0, q_pos - (SLIDING_WINDOW - 1))
            hist_lo = max(h_begin, win_lo)
            hist_hi = min(h_end, first_pos)
            for p in range(hist_lo, hist_hi):
                kv_rows.append(_read_planar_swa_row(swa_hist_rings, hist_slot, swa_hist_cap, p))
            curr_lo = max(first_pos, win_lo)
            for p in range(curr_lo, q_pos + 1):
                kv_rows.append(_read_planar_swa_row(swa_curr_rings, curr_slot, swa_curr_cap, p))

        # Append long-range NVFP4 compressed KV rows selected by indexer top-k.
        if cr > 0 and latent_cache is not None and tk_pos_cpu is not None and tk_cnt_cpu is not None:
            vis_comp = (q_pos + 1) // cr
            cnt = tk_cnt_cpu[t]
            req_pages = pt_cpu[r] if r < len(pt_cpu) else []
            num_pages = pc_cpu[r] if r < len(pc_cpu) else len(req_pages)
            for k_idx in range(cnt):
                c_pos = tk_pos_cpu[t][k_idx]
                if c_pos < 0 or c_pos >= vis_comp:
                    continue
                p_idx = c_pos // rows_per_page
                if p_idx >= num_pages or p_idx >= len(req_pages):
                    continue
                phys_page = req_pages[p_idx]
                in_page = c_pos % rows_per_page
                kv_rows.append(
                    _read_planar_nvfp4_row(latent_cache, phys_page, in_page, rows_per_page)
                )

        if not kv_rows:
            continue

        K = torch.stack(kv_rows, dim=0).to(device=q.device, dtype=torch.float32)  # [N_k, 512]
        qt = q[t].float()  # [H, 512]
        scores = torch.matmul(qt, K.transpose(0, 1)) * scale  # [H, N_k]
        max_s = torch.maximum(scores.amax(dim=-1, keepdim=True), sink_f.unsqueeze(-1))
        exp_scores = torch.exp(scores - max_s)
        exp_sink = torch.exp(sink_f.unsqueeze(-1) - max_s)
        denom = exp_scores.sum(dim=-1, keepdim=True) + exp_sink
        weights = exp_scores / denom
        raw_out[t] = torch.matmul(weights, K)

    if ctx_form == CTX_BF16_RAW:
        final_out = apply_rope_512(raw_out, q_positions, rope, inverse=True)
    else:
        final_out = raw_out
    out_bf16[:num_rows].copy_(final_out.to(out_bf16.dtype))


# ---------------------------------------------------------------------------
# KV Write & Commit Operators
# ---------------------------------------------------------------------------


def swa_rope_quant_insert(
    kv: torch.Tensor,
    q: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    swa_rings: torch.Tensor,
    req_slot_ids: torch.Tensor,
    row_requests: torch.Tensor,
    ring_cap: int,
    ring_stride_bytes: int,
    req_min_write_pos: torch.Tensor | None = None,
) -> None:
    """Apply RoPE to KV (and optionally in-place to Q) and write planar MXFP8 SWA rows."""
    if _use_native("swa_rope_quant_insert", kv, swa_rings):
        if req_min_write_pos is None:
            torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
                kv,
                q,
                positions,
                cos_sin_cache,
                swa_rings,
                req_slot_ids,
                row_requests,
                ring_cap,
                ring_stride_bytes,
            )
        else:
            torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
                kv,
                q,
                positions,
                cos_sin_cache,
                swa_rings,
                req_slot_ids,
                row_requests,
                ring_cap,
                ring_stride_bytes,
                req_min_write_pos,
            )
        return

    num_rows = kv.shape[0]
    if num_rows == 0:
        return
    if q is not None:
        q.copy_(apply_rope_512(q, positions, cos_sin_cache, inverse=False))

    kv_rot = apply_rope_512(kv, positions, cos_sin_cache, inverse=False)
    data_u8, scale_u8 = encode_mxfp8_row_512(kv_rot)

    pos_cpu = positions.cpu().tolist()
    req_cpu = row_requests.cpu().tolist()
    slots_cpu = req_slot_ids.cpu().tolist()
    min_write_cpu = (
        req_min_write_pos.cpu().tolist()
        if (req_min_write_pos is not None and req_min_write_pos.numel() > 0)
        else None
    )
    scale_base = ring_cap * SWA_DATA_BYTES

    for t in range(num_rows):
        req_idx = req_cpu[t]
        pos_val = pos_cpu[t]
        if min_write_cpu is not None and pos_val < min_write_cpu[req_idx]:
            continue
        slot = slots_cpu[req_idx]
        ring_pos = pos_val % ring_cap
        swa_rings[slot, ring_pos * SWA_DATA_BYTES : (ring_pos + 1) * SWA_DATA_BYTES] = data_u8[t]
        swa_rings[
            slot, scale_base + ring_pos * SWA_SCALE_BYTES : scale_base + (ring_pos + 1) * SWA_SCALE_BYTES
        ] = scale_u8[t]


def swa_prefill_commit(
    staging_rings: torch.Tensor,
    dst_rings: torch.Tensor,
    dst_slot_ids: torch.Tensor,
    query_spans: torch.Tensor,
    staging_cap: int,
    staging_stride_bytes: int,
    dst_cap: int,
    dst_stride_bytes: int,
) -> None:
    """Copy the trailing ``min(row_count, min(dst_cap, 128))`` rows from staging to persistent SWA rings."""
    if _use_native("swa_prefill_commit", staging_rings, dst_rings):
        torch.ops.keel_deepseek_v41.swa_prefill_commit(
            staging_rings,
            dst_rings,
            dst_slot_ids,
            query_spans,
            staging_cap,
            staging_stride_bytes,
            dst_cap,
            dst_stride_bytes,
        )
        return

    spans_cpu = query_spans.cpu().tolist()
    dst_slots_cpu = dst_slot_ids.cpu().tolist()
    src_scale_base = staging_cap * SWA_DATA_BYTES
    dst_scale_base = dst_cap * SWA_DATA_BYTES
    max_copy = min(dst_cap, SLIDING_WINDOW)

    for r, (row_begin, row_count, first_pos) in enumerate(spans_cpu):
        _ = row_begin
        if row_count <= 0:
            continue
        dst_slot = dst_slots_cpu[r]
        end_pos = first_pos + row_count
        copy_start = max(first_pos, end_pos - max_copy)
        for p in range(copy_start, end_pos):
            s_slot = p % staging_cap
            d_slot = p % dst_cap
            dst_rings[dst_slot, d_slot * SWA_DATA_BYTES : (d_slot + 1) * SWA_DATA_BYTES].copy_(
                staging_rings[r, s_slot * SWA_DATA_BYTES : (s_slot + 1) * SWA_DATA_BYTES]
            )
            dst_rings[
                dst_slot,
                dst_scale_base + d_slot * SWA_SCALE_BYTES : dst_scale_base + (d_slot + 1) * SWA_SCALE_BYTES,
            ].copy_(
                staging_rings[
                    r,
                    src_scale_base + s_slot * SWA_SCALE_BYTES : src_scale_base + (s_slot + 1) * SWA_SCALE_BYTES,
                ]
            )


def _is_empty_pending_pos(pos_val: int) -> bool:
    return pos_val < 0 or (pos_val & 0xFFFFFFFF) == EMPTY_PENDING_POSITION_U32


def _rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.float()
    return y.to(torch.bfloat16)


def _write_planar_nvfp4_row(
    latent_cache: torch.Tensor,
    page_id: int,
    in_page_row: int,
    rows_per_page: int,
    data_u8: torch.Tensor,
    scale_u8: torch.Tensor,
) -> None:
    if latent_cache.ndim == 3:
        latent_cache[page_id, in_page_row, :NVFP4_DATA_BYTES].copy_(data_u8)
        latent_cache[
            page_id, in_page_row, NVFP4_DATA_BYTES : NVFP4_DATA_BYTES + NVFP4_SCALE_BYTES
        ].copy_(scale_u8)
        return
    scale_base = rows_per_page * NVFP4_DATA_BYTES
    latent_cache[
        page_id, in_page_row * NVFP4_DATA_BYTES : (in_page_row + 1) * NVFP4_DATA_BYTES
    ].copy_(data_u8)
    latent_cache[
        page_id,
        scale_base + in_page_row * NVFP4_SCALE_BYTES : scale_base + (in_page_row + 1) * NVFP4_SCALE_BYTES,
    ].copy_(scale_u8)


def compress_norm_b1_insert(
    *,
    compress_ratio: int,
    kv_score: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    query_spans: torch.Tensor,
    row_requests: torch.Tensor,
    req_slot_ids: torch.Tensor,
    page_table: torch.Tensor,
    tokens_per_page: int,
    latent_cache: torch.Tensor,
    latent_page_stride_bytes: int,
    c2_pending_in_latent: torch.Tensor | None = None,
    c2_pending_in_gate: torch.Tensor | None = None,
    c2_pending_in_pos: torch.Tensor | None = None,
    c2_pending_out_latent: torch.Tensor | None = None,
    c2_pending_out_gate: torch.Tensor | None = None,
    c2_pending_out_pos: torch.Tensor | None = None,
    c2_ckpt_latent: torch.Tensor | None = None,
    c2_ckpt_gate: torch.Tensor | None = None,
    c2_ckpt_pos: torch.Tensor | None = None,
    latent_out_bf16: torch.Tensor | None = None,
    req_cached_tokens: torch.Tensor | None = None,
) -> None:
    """Compress C1/C2 KV states, RMSNorm, apply RoPE, and insert B1 NVFP4 planar pages."""
    if _use_native("compress_norm_b1_insert", kv_score, latent_cache):
        if req_cached_tokens is None:
            torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
                compress_ratio,
                kv_score,
                norm_weight,
                rms_eps,
                positions,
                cos_sin_cache,
                query_spans,
                row_requests,
                req_slot_ids,
                page_table,
                tokens_per_page,
                latent_cache,
                latent_page_stride_bytes,
                c2_pending_in_latent,
                c2_pending_in_gate,
                c2_pending_in_pos,
                c2_pending_out_latent,
                c2_pending_out_gate,
                c2_pending_out_pos,
                c2_ckpt_latent,
                c2_ckpt_gate,
                c2_ckpt_pos,
                latent_out_bf16,
            )
        else:
            torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
                compress_ratio,
                kv_score,
                norm_weight,
                rms_eps,
                positions,
                cos_sin_cache,
                query_spans,
                row_requests,
                req_slot_ids,
                page_table,
                tokens_per_page,
                latent_cache,
                latent_page_stride_bytes,
                c2_pending_in_latent,
                c2_pending_in_gate,
                c2_pending_in_pos,
                c2_pending_out_latent,
                c2_pending_out_gate,
                c2_pending_out_pos,
                c2_ckpt_latent,
                c2_ckpt_gate,
                c2_ckpt_pos,
                latent_out_bf16,
                req_cached_tokens,
            )
        return

    num_rows = kv_score.shape[0]
    if num_rows == 0:
        return

    rows_per_page = tokens_per_page // compress_ratio
    spans_cpu = query_spans.cpu().tolist()
    slots_cpu = req_slot_ids.cpu().tolist()
    pt_cpu = page_table.cpu().tolist()
    cached_cpu = (
        req_cached_tokens.cpu().tolist()
        if (req_cached_tokens is not None and req_cached_tokens.numel() > 0)
        else None
    )

    if compress_ratio == 1:
        normed = _rmsnorm_bf16(kv_score[:, :HEAD_DIM], norm_weight, rms_eps)
        if latent_out_bf16 is not None:
            latent_out_bf16[:num_rows].copy_(normed)
        rot = apply_rope_512(normed, positions, cos_sin_cache, inverse=False)
        data_u8, scale_u8 = encode_nvfp4_b1_row_512(rot)
        for r, (row_begin, row_count, first_pos) in enumerate(spans_cpu):
            req_pages = pt_cpu[r] if r < len(pt_cpu) else []
            req_cached = cached_cpu[r] if (cached_cpu is not None and r < len(cached_cpu)) else 0
            for j in range(row_count):
                t = row_begin + j
                c_pos = first_pos + j
                if c_pos < req_cached:
                    continue
                p_idx = c_pos // rows_per_page
                if p_idx < len(req_pages) and req_pages[p_idx] >= 0:
                    _write_planar_nvfp4_row(
                        latent_cache,
                        req_pages[p_idx],
                        c_pos % rows_per_page,
                        rows_per_page,
                        data_u8[t],
                        scale_u8[t],
                    )
        return

    assert compress_ratio == 2
    kv_all = kv_score[:, :HEAD_DIM].float()
    gate_all = kv_score[:, HEAD_DIM : 2 * HEAD_DIM].float()
    zero_vec = torch.zeros((HEAD_DIM,), dtype=torch.float32, device=kv_score.device)

    for r, (row_begin, row_count, first_pos) in enumerate(spans_cpu):
        slot = slots_cpu[r]
        req_pages = pt_cpu[r] if r < len(pt_cpu) else []

        if c2_pending_in_pos is not None:
            pend_pos = int(c2_pending_in_pos[slot].item())
        else:
            pend_pos = EMPTY_PENDING_POSITION

        if not _is_empty_pending_pos(pend_pos) and c2_pending_in_latent is not None and c2_pending_in_gate is not None:
            pend_kv = c2_pending_in_latent[slot].float().clone()
            pend_gate = c2_pending_in_gate[slot].float().clone()
        else:
            pend_pos = EMPTY_PENDING_POSITION
            pend_kv = zero_vec.clone()
            pend_gate = zero_vec.clone()

        for j in range(row_count):
            t = row_begin + j
            p = first_pos + j
            cur_kv = kv_all[t]
            cur_gate = gate_all[t]

            if p % 2 == 0:
                pend_kv = cur_kv
                pend_gate = cur_gate
                pend_pos = p
                if c2_ckpt_latent is not None and c2_ckpt_gate is not None and c2_ckpt_pos is not None:
                    c2_ckpt_latent[t].copy_(pend_kv.to(c2_ckpt_latent.dtype))
                    c2_ckpt_gate[t].copy_(pend_gate.to(c2_ckpt_gate.dtype))
                    c2_ckpt_pos[t] = pend_pos
            else:
                peak = torch.maximum(pend_gate, cur_gate)
                w0 = torch.exp(pend_gate - peak)
                w1 = torch.exp(cur_gate - peak)
                pooled = (pend_kv * w0 + cur_kv * w1) / (w0 + w1)
                latent_bf16 = _rmsnorm_bf16(pooled.unsqueeze(0), norm_weight, rms_eps).squeeze(0)
                if latent_out_bf16 is not None:
                    latent_out_bf16[t].copy_(latent_bf16)

                comp_pos = p // 2
                req_cached = cached_cpu[r] if (cached_cpu is not None and r < len(cached_cpu)) else 0
                if p >= req_cached:
                    comp_pos_t = torch.tensor([comp_pos], dtype=torch.int64, device=kv_score.device)
                    rot = apply_rope_512(
                        latent_bf16.unsqueeze(0), comp_pos_t, cos_sin_cache, inverse=False
                    ).squeeze(0)
                    d_u8, s_u8 = encode_nvfp4_b1_row_512(rot)
                    p_idx = comp_pos // rows_per_page
                    if p_idx < len(req_pages) and req_pages[p_idx] >= 0:
                        _write_planar_nvfp4_row(
                            latent_cache,
                            req_pages[p_idx],
                            comp_pos % rows_per_page,
                            rows_per_page,
                            d_u8,
                            s_u8,
                        )

                pend_pos = EMPTY_PENDING_POSITION
                pend_kv = zero_vec.clone()
                pend_gate = zero_vec.clone()
                if c2_ckpt_latent is not None and c2_ckpt_gate is not None and c2_ckpt_pos is not None:
                    c2_ckpt_latent[t].zero_()
                    c2_ckpt_gate[t].zero_()
                    c2_ckpt_pos[t] = EMPTY_PENDING_POSITION

        if (
            c2_pending_out_latent is not None
            and c2_pending_out_gate is not None
            and c2_pending_out_pos is not None
        ):
            c2_pending_out_latent[slot].copy_(pend_kv.to(c2_pending_out_latent.dtype))
            c2_pending_out_gate[slot].copy_(pend_gate.to(c2_pending_out_gate.dtype))
            c2_pending_out_pos[slot] = pend_pos


def commit_c2_pending(
    req_slot_ids: torch.Tensor,
    src_latent: torch.Tensor,
    src_gate: torch.Tensor,
    src_pos: torch.Tensor,
    dst_latent: torch.Tensor,
    dst_gate: torch.Tensor,
    dst_pos: torch.Tensor,
) -> None:
    """Commit scratch C2 pending state into persistent slot state."""
    if _use_native("commit_c2_pending", req_slot_ids, src_latent, dst_latent):
        torch.ops.keel_deepseek_v41.commit_c2_pending(
            req_slot_ids, src_latent, src_gate, src_pos, dst_latent, dst_gate, dst_pos
        )
        return
    idx = req_slot_ids.to(torch.long)
    dst_latent[idx] = src_latent[idx]
    dst_gate[idx] = src_gate[idx]
    dst_pos[idx] = src_pos[idx]


def commit_verify_c2_pending(
    accepted_counts: torch.Tensor,
    query_spans: torch.Tensor,
    req_slot_ids: torch.Tensor,
    c2_ckpt_latent: torch.Tensor,
    c2_ckpt_gate: torch.Tensor,
    c2_ckpt_pos: torch.Tensor,
    c2_dst_latent: torch.Tensor,
    c2_dst_gate: torch.Tensor,
    c2_dst_pos: torch.Tensor,
    next_tokens: torch.Tensor | None = None,
) -> None:
    """Install exact ``c2_ckpt[row_begin + accepted_count]`` into persistent C2 pending state."""
    if _use_native("commit_verify_c2_pending", accepted_counts, c2_ckpt_latent, c2_dst_latent):
        torch.ops.keel_deepseek_v41.commit_verify_c2_pending(
            accepted_counts,
            query_spans,
            req_slot_ids,
            c2_ckpt_latent,
            c2_ckpt_gate,
            c2_ckpt_pos,
            c2_dst_latent,
            c2_dst_gate,
            c2_dst_pos,
            next_tokens,
        )
        return

    acc_cpu = accepted_counts.cpu().tolist()
    spans_cpu = query_spans.cpu().tolist()
    slots_cpu = req_slot_ids.cpu().tolist()
    for r, (row_begin, row_count, _first_pos) in enumerate(spans_cpu):
        if row_count <= 0 or slots_cpu[r] < 0 or (
            next_tokens is not None and int(next_tokens[r]) < 0
        ):
            continue
        a = max(0, min(int(acc_cpu[r]), row_count - 1))
        ckpt_row = row_begin + a
        slot = slots_cpu[r]
        if int(c2_ckpt_pos[ckpt_row]) >= 0:
            c2_dst_latent[slot].copy_(c2_ckpt_latent[ckpt_row])
            c2_dst_gate[slot].copy_(c2_ckpt_gate[ckpt_row])
        c2_dst_pos[slot].copy_(c2_ckpt_pos[ckpt_row])


def swa_snapshot_pack(
    swa_rings: list[torch.Tensor],
    ring_ptrs_u64: torch.Tensor | None,
    layer_valid_begin: torch.Tensor,
    layer_valid_end: torch.Tensor,
    slot: int,
    ring_cap: int,
    ring_stride_bytes: int,
    snapshot_swa_region: torch.Tensor,
    compact_cap: int,
    compact_layer_stride_bytes: int,
) -> None:
    """Pack one slot's active planar SWA rings across all layers into a compact 128-row layout."""
    if (
        ring_ptrs_u64 is not None
        and _use_native("swa_snapshot_pack", ring_ptrs_u64, snapshot_swa_region)
    ):
        torch.ops.keel_deepseek_v41.swa_snapshot_pack(
            ring_ptrs_u64,
            layer_valid_begin,
            layer_valid_end,
            slot,
            ring_cap,
            ring_stride_bytes,
            snapshot_swa_region,
            compact_cap,
            compact_layer_stride_bytes,
        )
        return

    vb_cpu = layer_valid_begin.cpu().tolist()
    ve_cpu = layer_valid_end.cpu().tolist()
    ring_scale_base = ring_cap * SWA_DATA_BYTES
    snap_scale_base = compact_cap * SWA_DATA_BYTES
    for lid, ring in enumerate(swa_rings):
        v_beg = int(vb_cpu[lid])
        v_end = int(ve_cpu[lid])
        eff_beg = max(v_beg, v_end - compact_cap)
        if v_end <= eff_beg:
            continue
        snap_base = lid * compact_layer_stride_bytes
        src_row = ring[slot]
        for pos in range(eff_beg, v_end):
            r_slot = pos % ring_cap
            s_slot = pos % compact_cap
            snapshot_swa_region[
                snap_base + s_slot * SWA_DATA_BYTES : snap_base + (s_slot + 1) * SWA_DATA_BYTES
            ].copy_(
                src_row[r_slot * SWA_DATA_BYTES : (r_slot + 1) * SWA_DATA_BYTES],
                non_blocking=True,
            )
            snapshot_swa_region[
                snap_base + snap_scale_base + s_slot * SWA_SCALE_BYTES : snap_base + snap_scale_base + (s_slot + 1) * SWA_SCALE_BYTES
            ].copy_(
                src_row[
                    ring_scale_base + r_slot * SWA_SCALE_BYTES : ring_scale_base + (r_slot + 1) * SWA_SCALE_BYTES
                ],
                non_blocking=True,
            )


def swa_snapshot_unpack(
    snapshot_swa_region: torch.Tensor,
    compact_cap: int,
    compact_layer_stride_bytes: int,
    swa_rings: list[torch.Tensor],
    ring_ptrs_u64: torch.Tensor | None,
    layer_valid_begin: torch.Tensor,
    layer_valid_end: torch.Tensor,
    slot: int,
    ring_cap: int,
    ring_stride_bytes: int,
) -> None:
    """Unpack a compact 128-row planar SWA snapshot back into one slot's active rings."""
    if (
        ring_ptrs_u64 is not None
        and _use_native("swa_snapshot_unpack", ring_ptrs_u64, snapshot_swa_region)
    ):
        torch.ops.keel_deepseek_v41.swa_snapshot_unpack(
            snapshot_swa_region,
            compact_cap,
            compact_layer_stride_bytes,
            ring_ptrs_u64,
            layer_valid_begin,
            layer_valid_end,
            slot,
            ring_cap,
            ring_stride_bytes,
        )
        return

    vb_cpu = layer_valid_begin.cpu().tolist()
    ve_cpu = layer_valid_end.cpu().tolist()
    ring_scale_base = ring_cap * SWA_DATA_BYTES
    snap_scale_base = compact_cap * SWA_DATA_BYTES
    for lid, ring in enumerate(swa_rings):
        v_beg = int(vb_cpu[lid])
        v_end = int(ve_cpu[lid])
        eff_beg = max(v_beg, v_end - compact_cap)
        if v_end <= eff_beg:
            continue
        snap_base = lid * compact_layer_stride_bytes
        dst_row = ring[slot]
        for pos in range(eff_beg, v_end):
            r_slot = pos % ring_cap
            s_slot = pos % compact_cap
            dst_row[r_slot * SWA_DATA_BYTES : (r_slot + 1) * SWA_DATA_BYTES].copy_(
                snapshot_swa_region[
                    snap_base + s_slot * SWA_DATA_BYTES : snap_base + (s_slot + 1) * SWA_DATA_BYTES
                ],
                non_blocking=True,
            )
            dst_row[
                ring_scale_base + r_slot * SWA_SCALE_BYTES : ring_scale_base + (r_slot + 1) * SWA_SCALE_BYTES
            ].copy_(
                snapshot_swa_region[
                    snap_base + snap_scale_base + s_slot * SWA_SCALE_BYTES : snap_base + snap_scale_base + (s_slot + 1) * SWA_SCALE_BYTES
                ],
                non_blocking=True,
            )


def frontier_load_meta_c2(
    slot: int,
    early_beg: int,
    early_end: int,
    late_beg: int,
    late_end: int,
    draft_beg: int,
    draft_end: int,
    num_swa_layers: int,
    early_cut_layer: int,
    num_hidden_layers: int,
    header_offset: int,
    c2_offset: int,
    c2_layer_bytes: int,
    c2_head_dim: int,
    copy_c2_pending: bool,
    expected_c2_pos: int,
    prev_count: int,
    prev0: int,
    prev1: int,
    prev2: int,
    src_snapshot: torch.Tensor,
    swa_early_vb: torch.Tensor,
    swa_early_ve: torch.Tensor,
    swa_late_vb: torch.Tensor,
    swa_late_ve: torch.Tensor,
    swa_draft_vb: torch.Tensor,
    swa_draft_ve: torch.Tensor,
    engram_lookback: torch.Tensor,
    c2_lat_ptrs_u64: torch.Tensor | None,
    c2_gate_ptrs_u64: torch.Tensor | None,
    c2_pos_ptrs_u64: torch.Tensor | None,
    c2_spos_ptrs_u64: torch.Tensor | None,
    out_layer_beg: torch.Tensor,
    out_layer_end: torch.Tensor,
) -> bool:
    """Invoke fused 1-block CUDA ``frontier_load_meta_c2`` if available; returns True if ran natively."""
    if not _use_native("frontier_load_meta_c2", src_snapshot, swa_early_vb):
        return False
    torch.ops.keel_deepseek_v41.frontier_load_meta_c2(
        int(slot),
        int(early_beg),
        int(early_end),
        int(late_beg),
        int(late_end),
        int(draft_beg),
        int(draft_end),
        int(num_swa_layers),
        int(early_cut_layer),
        int(num_hidden_layers),
        int(header_offset),
        int(c2_offset),
        int(c2_layer_bytes),
        int(c2_head_dim),
        bool(copy_c2_pending),
        int(expected_c2_pos),
        int(prev_count),
        int(prev0),
        int(prev1),
        int(prev2),
        src_snapshot,
        swa_early_vb,
        swa_early_ve,
        swa_late_vb,
        swa_late_ve,
        swa_draft_vb,
        swa_draft_ve,
        engram_lookback,
        c2_lat_ptrs_u64,
        c2_gate_ptrs_u64,
        c2_pos_ptrs_u64,
        c2_spos_ptrs_u64,
        out_layer_beg,
        out_layer_end,
    )
    return True


def advance_swa_ranges_batch(
    req_slot_ids: torch.Tensor,
    first_positions: torch.Tensor,
    new_ends: torch.Tensor,
    valid_begin: torch.Tensor,
    valid_end: torch.Tensor,
    sliding_window: int,
    *,
    device_req_count: torch.Tensor | None = None,
    valid_begin_2: torch.Tensor | None = None,
    valid_end_2: torch.Tensor | None = None,
    valid_begin_3: torch.Tensor | None = None,
    valid_end_3: torch.Tensor | None = None,
    accepted_counts: torch.Tensor | None = None,
    rng_counter_src: torch.Tensor | None = None,
    rng_counter_dst: torch.Tensor | None = None,
    last_tokens_src: torch.Tensor | None = None,
    last_tokens_dst: torch.Tensor | None = None,
    verify_base: torch.Tensor | None = None,
) -> None:
    """Advance SWA valid ranges (and optional RNG/last-token state) on device without D2H sync."""
    if _use_native("advance_swa_ranges_batch", req_slot_ids, valid_begin, valid_end):
        torch.ops.keel_deepseek_v41.advance_swa_ranges_batch(
            req_slot_ids,
            first_positions,
            new_ends,
            valid_begin,
            valid_end,
            int(sliding_window),
            device_req_count,
            valid_begin_2,
            valid_end_2,
            valid_begin_3,
            valid_end_3,
            accepted_counts,
            rng_counter_src,
            rng_counter_dst,
            last_tokens_src,
            last_tokens_dst,
            verify_base,
        )
        return

    num_reqs = int(req_slot_ids.numel())
    if num_reqs == 0:
        return
    if device_req_count is not None and device_req_count.numel() > 0:
        num_reqs = min(num_reqs, int(device_req_count[0].item()))
    if num_reqs <= 0:
        return

    pairs: list[tuple[torch.Tensor, torch.Tensor]] = [(valid_begin, valid_end)]
    if valid_begin_2 is not None and valid_end_2 is not None:
        pairs.append((valid_begin_2, valid_end_2))
    if valid_begin_3 is not None and valid_end_3 is not None:
        pairs.append((valid_begin_3, valid_end_3))

    slots_cpu = req_slot_ids[:num_reqs].cpu().tolist()
    first_cpu = first_positions[:num_reqs].cpu().tolist()
    if accepted_counts is not None:
        acc_cpu = accepted_counts[:num_reqs].cpu().tolist()
        ends_cpu = [int(first_cpu[b]) + 1 + int(acc_cpu[b]) for b in range(num_reqs)]
    else:
        ends_cpu = new_ends[:num_reqs].cpu().tolist()

    max_seqs = int(valid_begin.numel())
    for b in range(num_reqs):
        slot = int(slots_cpu[b])
        if slot < 0 or slot >= max_seqs:
            continue
        if verify_base is not None:
            verify_base[:, slot] = -1
        if last_tokens_src is not None and int(last_tokens_src[b]) < 0:
            continue
        fp = int(first_cpu[b])
        ne = int(ends_cpu[b])
        if ne > fp:
            for index, (vb, ve) in enumerate(pairs):
                cur_b = int(vb[slot].item())
                cur_e = int(ve[slot].item())
                base_b = cur_b if (cur_b < cur_e and cur_e == fp) else fp
                if verify_base is not None:
                    verify_base[index, slot] = base_b
                vb[slot] = max(base_b, ne - sliding_window)
                ve[slot] = ne
        if rng_counter_src is not None and rng_counter_dst is not None:
            rng_counter_dst[slot] = rng_counter_src[b]
        if last_tokens_src is not None and last_tokens_dst is not None:
            last_tokens_dst[slot] = last_tokens_src[b]


# ---------------------------------------------------------------------------
# Speculative / HX Operators
# ---------------------------------------------------------------------------


def hx_create(rank: int, tp: int, row_capacity: int, use_ipc: bool = True) -> int:
    if _use_native("hx_create") and tp >= 1:
        return int(torch.ops.keel_deepseek_v41.hx_create(rank, tp, row_capacity, use_ipc))
    global _NEXT_MOCK_HANDLE
    handle = _NEXT_MOCK_HANDLE
    _NEXT_MOCK_HANDLE += 1
    _MOCK_HX_STATES[handle] = {
        "rank": rank,
        "tp": tp,
        "row_capacity": row_capacity,
        "use_ipc": use_ipc,
        "prepared": False,
    }
    return handle


def hx_export_blob(handle: int) -> torch.Tensor:
    if handle not in _MOCK_HX_STATES and _use_native("hx_export_blob"):
        return torch.ops.keel_deepseek_v41.hx_export_blob(handle)
    return torch.zeros((64,), dtype=torch.uint8)


def hx_import_blobs(handle: int, all_blobs: torch.Tensor) -> None:
    if handle not in _MOCK_HX_STATES and _use_native("hx_import_blobs"):
        torch.ops.keel_deepseek_v41.hx_import_blobs(handle, all_blobs)
        return
    if handle in _MOCK_HX_STATES:
        _MOCK_HX_STATES[handle]["blobs_imported"] = True


def hx_prepare(handle: int) -> None:
    if handle not in _MOCK_HX_STATES and _use_native("hx_prepare"):
        torch.ops.keel_deepseek_v41.hx_prepare(handle)
        return
    if handle in _MOCK_HX_STATES:
        _MOCK_HX_STATES[handle]["prepared"] = True


def hx_close(handle: int) -> None:
    if handle == 0:
        return
    if handle in _MOCK_HX_STATES:
        _MOCK_HX_STATES.pop(handle, None)
        return
    if _use_native("hx_close"):
        torch.ops.keel_deepseek_v41.hx_close(handle)


def markov_prepare(tp: int, temperature: bool | float = False) -> int:
    use_temp = (
        temperature
        if isinstance(temperature, bool)
        else (effective_temperature(float(temperature)) > 0.0)
    )
    if tp in (1, 2, 4, 8) and _use_native("markov_prepare"):
        return int(torch.ops.keel_deepseek_v41.markov_prepare(tp, use_temp))
    global _NEXT_MOCK_HANDLE
    handle = _NEXT_MOCK_HANDLE
    _NEXT_MOCK_HANDLE += 1
    _MOCK_MARKOV_PLANS[handle] = {"tp": tp, "temperature": use_temp}
    return handle


def markov_q_workspace_bytes(capacity: int) -> int:
    if _use_native("markov_q_workspace_bytes"):
        return int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(capacity))
    return max(1024, capacity * 4)


def markov_local_workspace_bytes(capacity: int) -> int:
    if _use_native("markov_local_workspace_bytes"):
        return int(torch.ops.keel_deepseek_v41.markov_local_workspace_bytes(capacity))
    return max(1024, capacity * 4)


def _gather_full_vocab_if_distributed(
    sharded: torch.Tensor, tp: int
) -> torch.Tensor:
    if tp <= 1:
        return sharded
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        chunks = [torch.empty_like(sharded) for _ in range(tp)]
        dist.all_gather(chunks, sharded.contiguous())
        return torch.cat(chunks, dim=-1)
    return sharded


def _filtered_reference(
    logits: torch.Tensor,
    tp: int,
    temperatures: torch.Tensor | None,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    min_p: torch.Tensor | None,
    grammar_bitmask: torch.Tensor | None,
    bitmask_per_row: bool,
    grammar_active: torch.Tensor | None,
    forced_tokens: torch.Tensor | None,
    dynamic_banned_tokens: torch.Tensor | None,
    bitmask_ready_seq: torch.Tensor | None,
    bitmask_expected_seq: int,
    bitmask_expected_seq_dev: torch.Tensor | None,
    any_grammar_active_dev: torch.Tensor | None,
    grammar_row_map: torch.Tensor | None,
):
    """Build a CPU reference for one full vocabulary, with the same row mapping as HX."""
    from vllm.keel.runtime.extensions import SamplingParams

    from .sampling import _filtered_probs

    if tp != 1:
        raise ValueError("CPU filtered reference requires the full vocabulary (tp=1)")
    enabled = any_grammar_active_dev is None or bool(any_grammar_active_dev.item())
    wait_grammar_bitmask_ready(
        -1,
        tp,
        bitmask_ready_seq,
        bitmask_expected_seq,
        bitmask_expected_seq_dev,
        any_grammar_active_dev,
    )

    def distribution(row: int, req: int) -> tuple[torch.Tensor, bool]:
        idx = row if bitmask_per_row else req
        if grammar_row_map is not None:
            idx = int(grammar_row_map[idx])
        scores = logits[row].float().clone()
        active = (
            enabled
            and idx >= 0
            and (
                grammar_active is None
                or (idx < len(grammar_active) and bool(grammar_active[idx]))
            )
        )
        forced = (
            int(forced_tokens[idx])
            if active and forced_tokens is not None and idx < len(forced_tokens)
            else -1
        )
        if 0 <= forced < scores.numel() and (
            dynamic_banned_tokens is None or forced not in dynamic_banned_tokens[req]
        ):
            scores.zero_()
            scores[forced] = 1.0
            return scores, True
        constrained = (
            active and grammar_bitmask is not None and idx < len(grammar_bitmask)
        )
        if dynamic_banned_tokens is not None:
            bans = dynamic_banned_tokens[req].long()
            scores[bans[(bans >= 0) & (bans < scores.numel())]] = -math.inf
        if constrained:
            ids = torch.arange(scores.numel())
            words = grammar_bitmask[idx].int()[ids >> 5]
            masked = scores.masked_fill(((words >> (ids & 31)) & 1) == 0, -math.inf)
            scores = masked
        scores.masked_fill_(~torch.isfinite(scores), -math.inf)
        if not torch.isfinite(scores).any():
            return torch.zeros_like(scores), constrained
        temp = float(temperatures[req]) if temperatures is not None else 0.0
        params = SamplingParams(
            temperature=max(temp, MIN_TEMPERATURE) if temp > 0 else 0.0,
            top_k=int(top_k[req]) if top_k is not None else 0,
            top_p=float(top_p[req]) if top_p is not None else 1.0,
        )
        threshold = float(min_p[req]) if min_p is not None else 0.0
        return _filtered_probs(scores, params, threshold), constrained

    return distribution


def _draw_reference(probs: torch.Tensor, pos: int, ctr: int, seed: int) -> int:
    noise = _philox_gumbel_vocab(
        probs.numel(),
        pos=pos,
        domain=RNG_DOMAIN_TARGET,
        round_idx=ctr,
        seed=seed,
        device=probs.device,
    )
    return int((probs.log() + noise).argmax())


def sample_rows_filtered(
    *,
    hx_handle: int,
    tp: int,
    logits: torch.Tensor,
    tokens_out: torch.Tensor,
    device_row_count: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
    rng_seed: torch.Tensor | None = None,
    rng_counter: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    filtered_probs_out: torch.Tensor | None = None,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    bitmask_ready_seq: torch.Tensor | None = None,
    bitmask_expected_seq: int = 0,
    bitmask_expected_seq_dev: torch.Tensor | None = None,
    any_grammar_active_dev: torch.Tensor | None = None,
    grammar_row_map: torch.Tensor | None = None,
) -> None:
    """Execute SM90a HX distributed sharded sampling with top_k / top_p / min_p."""
    if logits.device.type == "cpu":
        distribution = _filtered_reference(
            logits,
            tp,
            temperatures,
            top_k,
            top_p,
            min_p,
            grammar_bitmask,
            bitmask_per_row,
            grammar_active,
            forced_tokens,
            dynamic_banned_tokens,
            bitmask_ready_seq,
            bitmask_expected_seq,
            bitmask_expected_seq_dev,
            any_grammar_active_dev,
            grammar_row_map,
        )
        count = (
            int(device_row_count.item())
            if device_row_count is not None
            else len(logits)
        )
        for row in range(count):
            req = int(row_requests[row]) if row_requests is not None else row
            probs, _ = distribution(row, req)
            if filtered_probs_out is not None:
                filtered_probs_out[row].copy_(probs)
            if not probs.any():
                tokens_out[row] = -1
                continue
            tokens_out[row] = _draw_reference(
                probs,
                int(positions[req]) if positions is not None else 0,
                int(rng_counter[req]) if rng_counter is not None else 0,
                int(rng_seed[req]) if rng_seed is not None else 0,
            )
        return
    has_native_op("sample_decode_filtered_step")
    torch.ops.keel_deepseek_v41.sample_decode_filtered_step(
        int(hx_handle),
        int(tp),
        logits,
        device_row_count,
        row_requests,
        temperatures,
        top_k,
        top_p,
        min_p,
        rng_seed,
        rng_counter,
        positions,
        tokens_out,
        filtered_probs_out,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        forced_tokens,
        dynamic_banned_tokens,
        bitmask_ready_seq,
        bitmask_expected_seq,
        bitmask_expected_seq_dev,
        any_grammar_active_dev,
        grammar_row_map,
    )


def verify_accept_filtered(
    *,
    hx_handle: int,
    tp: int,
    target_logits: torch.Tensor,
    query_spans: torch.Tensor,
    draft_tokens: torch.Tensor,
    accepted_counts_out: torch.Tensor,
    next_tokens_out: torch.Tensor,
    device_req_count: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    draft_temperatures: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
    rng_seed: torch.Tensor | None = None,
    rng_counter: torch.Tensor | None = None,
    q_stats: torch.Tensor | None = None,
    q_logits: torch.Tensor | None = None,
    q_logits_slot_ids: torch.Tensor | None = None,
    draft_includes_bonus: bool = False,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    bitmask_ready_seq: torch.Tensor | None = None,
    bitmask_expected_seq: int = 0,
    bitmask_expected_seq_dev: torch.Tensor | None = None,
    any_grammar_active_dev: torch.Tensor | None = None,
    trigger_guard_tokens: torch.Tensor | None = None,
    trigger_fired_out: torch.Tensor | None = None,
    grammar_row_map: torch.Tensor | None = None,
) -> None:
    """Verify drafts. Set draft_includes_bonus for padded K+1 draft matrices."""
    if target_logits.device.type == "cpu":
        distribution = _filtered_reference(
            target_logits,
            tp,
            temperatures,
            top_k,
            top_p,
            min_p,
            grammar_bitmask,
            bitmask_per_row,
            grammar_active,
            forced_tokens,
            dynamic_banned_tokens,
            bitmask_ready_seq,
            bitmask_expected_seq,
            bitmask_expected_seq_dev,
            any_grammar_active_dev,
            grammar_row_map,
        )
        count = (
            int(device_req_count.item())
            if device_req_count is not None
            else len(query_spans)
        )
        b_cap = len(query_spans)
        phys_stride = int(draft_tokens.shape[1])
        q_slab_cap = 0
        q_steps = 0
        if q_logits is not None:
            if q_logits_slot_ids is not None:
                if (
                    q_logits.ndim != 3
                    or q_logits.shape[0] <= 0
                    or q_logits.shape[1] <= 0
                ):
                    raise ValueError(
                        "slab q_logits must have shape [max_seqs>0, steps>0, W]"
                    )
                q_slab_cap = int(q_logits.shape[0])
                q_steps = int(q_logits.shape[1])
            elif q_logits.ndim == 3:
                if q_logits.shape[0] < b_cap or q_logits.shape[1] <= 0:
                    raise ValueError(
                        "q_logits 3D must have shape [>=B_cap, steps>0, W]"
                    )
                q_slab_cap = int(q_logits.shape[0])
                q_steps = int(q_logits.shape[1])
            elif q_logits.ndim == 2:
                if b_cap == 1:
                    if q_logits.shape[0] <= 0:
                        raise ValueError("q_logits 2D must have at least 1 row")
                    q_steps = int(q_logits.shape[0])
                    q_slab_cap = 1
                else:
                    if q_logits.shape[0] < b_cap * phys_stride:
                        raise ValueError(
                            f"q_logits 2D rows ({q_logits.shape[0]}) < "
                            f"B_cap * max_spec ({b_cap * phys_stride})"
                        )
                    q_steps = phys_stride
                    q_slab_cap = int(q_logits.shape[0]) // phys_stride
            else:
                raise ValueError(
                    "q_logits must have shape [B, steps, W] or [rows, W]"
                )
        for b, (start, length, pos) in enumerate(query_spans[:count].tolist()):
            if trigger_fired_out is not None:
                trigger_fired_out[b] = 0
            if not length:
                continue
            guard = (
                int(trigger_guard_tokens[b]) if trigger_guard_tokens is not None else -1
            )
            ctr = int(rng_counter[b]) if rng_counter is not None else 0
            seed = int(rng_seed[b]) if rng_seed is not None else 0
            temp = float(temperatures[b]) if temperatures is not None else 0.0
            dt = (
                float(draft_temperatures[b]) if draft_temperatures is not None else -1.0
            )
            if dt < 0:
                dt = temp
            greedy = temp <= 0 or (top_k is not None and int(top_k[b]) == 1)
            for j in range(length):
                p, constrained = distribution(start + j, b)
                position = pos + 1 + j
                if not p.any():
                    token = -1
                elif j == length - 1:
                    token = _draw_reference(p, position, ctr, seed)
                else:
                    draft = int(draft_tokens[b, j])
                    if greedy:
                        token = int(p.argmax())
                    else:
                        q = torch.zeros_like(p)
                        if dt > 0 and q_logits is not None:
                            slot = (
                                int(q_logits_slot_ids[b])
                                if q_logits_slot_ids is not None
                                else b
                            )
                            q_row = None
                            if 0 <= slot < q_slab_cap and 0 <= j < q_steps:
                                q_row = (
                                    q_logits[slot, j]
                                    if q_logits.ndim == 3
                                    else q_logits[slot * q_steps + j]
                                )
                            if q_row is not None:
                                q = shifted_softmax(q_row, max(dt, MIN_TEMPERATURE))
                            else:
                                q[draft] = 1.0
                        else:
                            q[draft] = 1.0
                        u = _philox_accept_uniform(j, position, ctr, seed)
                        if u * q[draft] < p[draft]:
                            token = draft
                        else:
                            residual = (p - q).clamp_min_(0)
                            token = _draw_reference(
                                residual if residual.sum() > 0 else p,
                                position,
                                ctr,
                                seed,
                            )
                    if token == draft and (constrained or token != guard):
                        continue
                # The boundary token occupies the correction slot, including j=0.
                accepted_counts_out[b] = j
                next_tokens_out[b] = token
                if trigger_fired_out is not None:
                    trigger_fired_out[b] = int(token >= 0 and not constrained and token == guard)
                if rng_counter is not None:
                    rng_counter[b] += 1
                break
        return
    has_native_op("verify_accept_filtered_step")
    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
        int(hx_handle),
        int(tp),
        target_logits,
        query_spans,
        draft_tokens,
        device_req_count,
        temperatures,
        draft_temperatures,
        top_k,
        top_p,
        min_p,
        rng_seed,
        rng_counter,
        q_stats,
        q_logits,
        accepted_counts_out,
        next_tokens_out,
        q_logits_slot_ids,
        draft_includes_bonus,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        forced_tokens,
        dynamic_banned_tokens,
        bitmask_ready_seq,
        bitmask_expected_seq,
        bitmask_expected_seq_dev,
        any_grammar_active_dev,
        trigger_guard_tokens,
        trigger_fired_out,
        grammar_row_map,
    )


def publish_draft_ready(
    draft_tokens: torch.Tensor,
    req_count: torch.Tensor | None,
    pinned_draft_out: torch.Tensor,
    pinned_draft_ready_seq: torch.Tensor,
    draft_step_seq_dev: torch.Tensor,
) -> None:
    """Publish complete proposals and their sequence with system release ordering."""
    if draft_tokens.device.type == "cpu":
        from vllm.keel.runtime.grammar import _store

        count = len(draft_tokens) if req_count is None else int(req_count.item())
        if not 0 <= count <= min(len(draft_tokens), len(pinned_draft_out)):
            raise ValueError("draft publication exceeds the buffer capacity")
        if (
            pinned_draft_ready_seq.device.type != "cpu"
            or pinned_draft_ready_seq.numel() != 1
            or pinned_draft_ready_seq.dtype not in (torch.int64, torch.uint64)
        ):
            raise ValueError("CPU publication needs a 64-bit host sequence scalar")
        pinned_draft_out[:count].copy_(draft_tokens[:count])
        _store(pinned_draft_ready_seq.data_ptr(), int(draft_step_seq_dev.item()))
        return
    has_native_op("publish_draft_ready")
    torch.ops.keel_deepseek_v41.publish_draft_ready(
        draft_tokens,
        req_count,
        pinned_draft_out,
        pinned_draft_ready_seq,
        draft_step_seq_dev,
    )


def publish_draft_ready_ring(
    draft_tokens: torch.Tensor,
    req_count: torch.Tensor | None,
    pinned_draft_ring: torch.Tensor,
    ring_max_reqs: int,
    pinned_ready_seq_ring: torch.Tensor,
    ready_seq_slot_stride: int,
    ring_slot_idx_dev: torch.Tensor,
    num_slots: int,
    draft_step_seq_dev: torch.Tensor,
    pdl: bool = True,
) -> None:
    """Publish only the live prefix and release the selected slot's sequence."""
    if draft_tokens.is_cuda:
        if not has_native_op("publish_draft_ready_ring"):
            raise RuntimeError("CUDA draft publication needs the native extension")
        torch.ops.keel_deepseek_v41.publish_draft_ready_ring(
            draft_tokens,
            req_count,
            pinned_draft_ring,
            ring_max_reqs,
            pinned_ready_seq_ring,
            ready_seq_slot_stride,
            ring_slot_idx_dev,
            num_slots,
            draft_step_seq_dev,
            pdl,
        )
        return
    width = draft_tokens.size(1) if draft_tokens.ndim == 2 else 1
    if not ring_max_reqs:
        ring_max_reqs = (
            pinned_draft_ring.size(1)
            if pinned_draft_ring.ndim == 3
            or (
                pinned_draft_ring.ndim == 2
                and width == 1
                and pinned_draft_ring.size(1) >= len(draft_tokens)
            )
            else len(draft_tokens)
        )
    if (
        min(ready_seq_slot_stride, num_slots, width) < 1
        or ring_max_reqs < len(draft_tokens)
        or pinned_draft_ring.numel() < num_slots * ring_max_reqs * width
        or pinned_ready_seq_ring.numel() <= (num_slots - 1) * ready_seq_slot_stride
    ):
        raise ValueError("invalid draft ring capacity or stride")
    slot = (int(ring_slot_idx_dev.item()) & 0xFFFFFFFF) % num_slots
    offset = slot * ready_seq_slot_stride
    ring = pinned_draft_ring.view(-1, width)
    start = slot * ring_max_reqs
    publish_draft_ready(
        draft_tokens.view(-1, width),
        req_count,
        ring[start : start + ring_max_reqs, :width],
        pinned_ready_seq_ring.view(-1)[offset : offset + 1],
        draft_step_seq_dev,
    )


def wait_grammar_bitmask_ready(
    hx_handle: int,
    tp: int,
    bitmask_ready_seq: torch.Tensor | None,
    bitmask_expected_seq: int = 0,
    bitmask_expected_seq_dev: torch.Tensor | None = None,
    any_grammar_active_dev: torch.Tensor | None = None,
    pdl: bool = True,
) -> None:
    signals = (bitmask_ready_seq, bitmask_expected_seq_dev, any_grammar_active_dev)
    if any(t is not None and t.is_cuda for t in signals) or (
        _CUDA_AVAILABLE
        and bitmask_ready_seq is not None
        and bitmask_ready_seq.is_pinned()
        and has_native_op("wait_grammar_bitmask_ready")
    ):
        if not has_native_op("wait_grammar_bitmask_ready"):
            raise RuntimeError("CUDA grammar wait needs the native extension")
        torch.ops.keel_deepseek_v41.wait_grammar_bitmask_ready(
            hx_handle,
            tp,
            bitmask_ready_seq,
            bitmask_expected_seq,
            bitmask_expected_seq_dev,
            any_grammar_active_dev,
            pdl,
        )
        return
    if bitmask_ready_seq is None or (
        any_grammar_active_dev is not None and not any_grammar_active_dev.item()
    ):
        return
    import time
    from vllm.keel.runtime.grammar import _load

    expected = (
        int(bitmask_expected_seq_dev.item())
        if bitmask_expected_seq_dev is not None
        else bitmask_expected_seq
    )
    if bitmask_ready_seq.element_size() != 8 or not bitmask_ready_seq.numel():
        raise ValueError("expected a 64-bit grammar sequence")
    deadline = time.monotonic() + 30
    while _load(bitmask_ready_seq.data_ptr()) < expected:
        if time.monotonic() >= deadline:
            raise TimeoutError("grammar masks were not published")
        time.sleep(0.00005)


def stage_grammar_bitmask_to_device(
    hx_handle: int,
    tp: int,
    bitmask_src: torch.Tensor | None,
    grammar_active_src: torch.Tensor | None,
    forced_tokens_src: torch.Tensor | None,
    bitmask_dst: torch.Tensor | None,
    grammar_active_dst: torch.Tensor | None,
    forced_tokens_dst: torch.Tensor | None,
    row_index_map: torch.Tensor | None = None,
    row_count: torch.Tensor | None = None,
    bitmask_ready_seq: torch.Tensor | None = None,
    bitmask_expected_seq: int = 0,
    bitmask_expected_seq_dev: torch.Tensor | None = None,
    any_grammar_active_dev: torch.Tensor | None = None,
    any_grammar_active_dst: torch.Tensor | None = None,
    pdl: bool = True,
) -> None:
    """Acquire once, then gather active masks and metadata in destination order."""
    src = (bitmask_src, grammar_active_src, forced_tokens_src)
    dst = (bitmask_dst, grammar_active_dst, forced_tokens_dst)
    args = (
        *src,
        *dst,
        row_index_map,
        row_count,
        bitmask_ready_seq,
        bitmask_expected_seq,
        bitmask_expected_seq_dev,
        any_grammar_active_dev,
        any_grammar_active_dst,
        pdl,
    )
    if any(isinstance(t, torch.Tensor) and t.is_cuda for t in args):
        if not has_native_op("stage_grammar_bitmask_to_device"):
            raise RuntimeError("CUDA grammar staging needs the native extension")
        torch.ops.keel_deepseek_v41.stage_grammar_bitmask_to_device(hx_handle, tp, *args)
        return
    wait_grammar_bitmask_ready(
        hx_handle,
        tp,
        bitmask_ready_seq,
        bitmask_expected_seq,
        bitmask_expected_seq_dev,
        any_grammar_active_dev,
        pdl,
    )
    enabled = any_grammar_active_dev is None or bool(any_grammar_active_dev.item())
    if any_grammar_active_dst is not None:
        any_grammar_active_dst.fill_(int(enabled))
    if not enabled:
        return
    n = min((len(t) for t in (*dst, row_index_map) if t is not None), default=0)
    cap = min((len(t) for t in src if t is not None), default=n)
    for r in range(n if row_count is None else min(n, int(row_count.item()))):
        i = int(row_index_map[r]) if row_index_map is not None else r
        valid = 0 <= i < cap
        active = (
            int(grammar_active_src[i])
            if valid and grammar_active_src is not None
            else int(valid)
        )
        if grammar_active_dst is not None:
            grammar_active_dst[r] = active
        if forced_tokens_dst is not None:
            forced_tokens_dst[r] = (
                forced_tokens_src[i] if valid and forced_tokens_src is not None else -1
            )
        if active and bitmask_src is not None:
            bitmask_dst[r].copy_(bitmask_src[i])


def markov_greedy(
    *,
    tp: int,
    dynamic_banned_tokens: torch.Tensor | None = None,
    forced_draft_tokens: torch.Tensor | None = None,
    pinned_draft_out: torch.Tensor | None = None,
    pinned_draft_ready_seq: torch.Tensor | None = None,
    draft_step_seq_dev: torch.Tensor | None = None,
    step0_grammar_bitmask: torch.Tensor | None = None,
    step0_bitmask_is_sharded: bool = True,
    step0_grammar_active: torch.Tensor | None = None,
    grammar_bitmask_steps: int = 1,
    pinned_draft_ring_slot_idx_dev: torch.Tensor | None = None,
    pinned_draft_ring_slots: int = 1,
    pinned_draft_ring_max_reqs: int = 0,
    pinned_draft_ready_seq_slot_stride: int = 1,
    **draft: Any,
) -> None:
    """Run the greedy Markov plan for this TP group."""
    markov_draft_step(
        plan_handle=markov_prepare(tp, temperature=False),
        dynamic_banned_tokens=dynamic_banned_tokens,
        forced_draft_tokens=forced_draft_tokens,
        pinned_draft_out=pinned_draft_out,
        pinned_draft_ready_seq=pinned_draft_ready_seq,
        draft_step_seq_dev=draft_step_seq_dev,
        step0_grammar_bitmask=step0_grammar_bitmask,
        step0_bitmask_is_sharded=step0_bitmask_is_sharded,
        step0_grammar_active=step0_grammar_active,
        grammar_bitmask_steps=grammar_bitmask_steps,
        pinned_draft_ring_slot_idx_dev=pinned_draft_ring_slot_idx_dev,
        pinned_draft_ring_slots=pinned_draft_ring_slots,
        pinned_draft_ring_max_reqs=pinned_draft_ring_max_reqs,
        pinned_draft_ready_seq_slot_stride=pinned_draft_ready_seq_slot_stride,
        **draft,
    )


def markov_sample(
    *,
    tp: int,
    dynamic_banned_tokens: torch.Tensor | None = None,
    forced_draft_tokens: torch.Tensor | None = None,
    pinned_draft_out: torch.Tensor | None = None,
    pinned_draft_ready_seq: torch.Tensor | None = None,
    draft_step_seq_dev: torch.Tensor | None = None,
    step0_grammar_bitmask: torch.Tensor | None = None,
    step0_bitmask_is_sharded: bool = True,
    step0_grammar_active: torch.Tensor | None = None,
    grammar_bitmask_steps: int = 1,
    pinned_draft_ring_slot_idx_dev: torch.Tensor | None = None,
    pinned_draft_ring_slots: int = 1,
    pinned_draft_ring_max_reqs: int = 0,
    pinned_draft_ready_seq_slot_stride: int = 1,
    **draft: Any,
) -> None:
    """Run the sample Markov plan for this TP group."""
    markov_draft_step(
        plan_handle=markov_prepare(tp, temperature=True),
        dynamic_banned_tokens=dynamic_banned_tokens,
        forced_draft_tokens=forced_draft_tokens,
        pinned_draft_out=pinned_draft_out,
        pinned_draft_ready_seq=pinned_draft_ready_seq,
        draft_step_seq_dev=draft_step_seq_dev,
        step0_grammar_bitmask=step0_grammar_bitmask,
        step0_bitmask_is_sharded=step0_bitmask_is_sharded,
        step0_grammar_active=step0_grammar_active,
        grammar_bitmask_steps=grammar_bitmask_steps,
        pinned_draft_ring_slot_idx_dev=pinned_draft_ring_slot_idx_dev,
        pinned_draft_ring_slots=pinned_draft_ring_slots,
        pinned_draft_ring_max_reqs=pinned_draft_ring_max_reqs,
        pinned_draft_ready_seq_slot_stride=pinned_draft_ready_seq_slot_stride,
        **draft,
    )


def markov_draft_step(
    *,
    plan_handle: int,
    hx_handle: int,
    base_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    anchors: torch.Tensor,
    device_req_count: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    draft_temperatures: torch.Tensor | None = None,
    rng_seed: torch.Tensor | None = None,
    rng_counter: torch.Tensor | None = None,
    anchor_positions: torch.Tensor | None = None,
    skip_last_proposal: bool = False,
    draft_tokens_out: torch.Tensor,
    q_stats_out: torch.Tensor | None = None,
    q_logits_out: torch.Tensor | None = None,
    q_workspace: torch.Tensor | None = None,
    active_steps: int | None = None,
    q_logits_slot_ids: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    forced_draft_tokens: torch.Tensor | None = None,
    pinned_draft_out: torch.Tensor | None = None,
    pinned_draft_ready_seq: torch.Tensor | None = None,
    draft_step_seq_dev: torch.Tensor | None = None,
    step0_grammar_bitmask: torch.Tensor | None = None,
    step0_bitmask_is_sharded: bool = True,
    step0_grammar_active: torch.Tensor | None = None,
    grammar_bitmask_steps: int = 1,
    pinned_draft_ring_slot_idx_dev: torch.Tensor | None = None,
    pinned_draft_ring_slots: int = 1,
    pinned_draft_ring_max_reqs: int = 0,
    pinned_draft_ready_seq_slot_stride: int = 1,
    constraint_requests: torch.Tensor | None = None,
    constraint_forced: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
) -> None:
    """Fused multi-step Markov draft sampling (1..5 steps, greedy or Philox Gumbel-max)."""
    if (pinned_draft_ready_seq is None) != (draft_step_seq_dev is None) or (
        (pinned_draft_out is None) != (pinned_draft_ready_seq is None)
    ):
        raise ValueError("draft publication requires the output and both sequences")
    if not 1 <= grammar_bitmask_steps <= DRAFT_BLOCK_SIZE:
        raise ValueError("invalid grammar_bitmask_steps")
    if pinned_draft_ring_slots > 1 and pinned_draft_ring_slot_idx_dev is None:
        raise ValueError("multiple slots require a ring slot index")
    eff_active_steps = 0 if active_steps is None else int(active_steps)
    native_shape_ok = (
        w1.ndim == 2
        and w1.shape[0] == VOCAB_SIZE
        and w1.shape[1] == MARKOV_RANK
        and w2.ndim == 2
        and w2.shape[1] == MARKOV_RANK
        and base_logits.shape[-1] == w2.shape[0]
    )
    if (
        native_shape_ok
        and plan_handle not in _MOCK_MARKOV_PLANS
        and hx_handle not in _MOCK_HX_STATES
        and _use_native("markov_draft_step", base_logits, w1, w2, draft_tokens_out)
    ):
        native_args = (
            plan_handle,
            hx_handle,
            base_logits,
            w1,
            w2,
            anchors,
            device_req_count,
            temperatures,
            draft_temperatures,
            rng_seed,
            rng_counter,
            anchor_positions,
            skip_last_proposal,
            draft_tokens_out,
            q_stats_out,
            q_logits_out
            if (q_logits_out is not None and q_logits_out.numel() > 0)
            else None,
            q_workspace
            if (q_workspace is not None and q_workspace.numel() > 0)
            else None,
            eff_active_steps,
            q_logits_slot_ids,
            dynamic_banned_tokens,
            forced_draft_tokens,
            pinned_draft_out,
            pinned_draft_ready_seq,
            draft_step_seq_dev,
            step0_grammar_bitmask,
            step0_bitmask_is_sharded,
            step0_grammar_active,
            grammar_bitmask_steps,
            pinned_draft_ring_slot_idx_dev,
            pinned_draft_ring_slots,
            pinned_draft_ring_max_reqs,
            pinned_draft_ready_seq_slot_stride,
            constraint_requests,
            constraint_forced,
        )
        if top_k is not None or top_p is not None or min_p is not None:
            torch.ops.keel_deepseek_v41.markov_draft_step(
                *native_args, top_k, top_p, min_p
            )
        else:
            torch.ops.keel_deepseek_v41.markov_draft_step(*native_args)
        return

    num_reqs = (
        int(device_req_count[0].item())
        if (device_req_count is not None and device_req_count.numel() > 0)
        else anchors.shape[0]
    )
    plan = _MOCK_MARKOV_PLANS.get(plan_handle, {})
    tp = plan.get("tp", 1)
    b_cap = max(int(anchors.shape[0]), 1)
    if base_logits.ndim == 3:
        base_req_stride = int(base_logits.shape[1])
        base_2d = base_logits.reshape(-1, base_logits.shape[-1])
    else:
        base_2d = base_logits
        base_req_stride = (
            DRAFT_BLOCK_SIZE
            if base_2d.shape[0] >= b_cap * DRAFT_BLOCK_SIZE
            else max(1, int(base_2d.shape[0] // b_cap))
        )
    full_base = _gather_full_vocab_if_distributed(
        base_2d[: num_reqs * base_req_stride].float(), tp
    )
    full_w2 = _gather_full_vocab_if_distributed(
        w2.float().transpose(0, 1), tp
    ).transpose(0, 1)
    w1_f = w1.float()
    vocab_size = full_base.shape[-1]

    if eff_active_steps > 0:
        num_steps = eff_active_steps
    else:
        num_steps = DRAFT_BLOCK_SIZE - 1 if skip_last_proposal else DRAFT_BLOCK_SIZE
    num_steps = min(num_steps, draft_tokens_out.shape[1], base_req_stride)

    anchors_cpu = anchors[:num_reqs].cpu().tolist()
    temps_cpu = (
        temperatures[:num_reqs].float().cpu().tolist()
        if temperatures is not None
        else [0.0] * num_reqs
    )
    dtemps_cpu = (
        draft_temperatures[:num_reqs].float().cpu().tolist()
        if draft_temperatures is not None
        else temps_cpu
    )
    seeds_cpu = (
        rng_seed[:num_reqs].cpu().tolist() if rng_seed is not None else [0] * num_reqs
    )
    counters_cpu = (
        rng_counter[:num_reqs].cpu().tolist()
        if rng_counter is not None
        else [0] * num_reqs
    )
    pos_cpu = (
        anchor_positions[:num_reqs].cpu().tolist()
        if anchor_positions is not None
        else [0] * num_reqs
    )
    top_k_cpu = (
        top_k[:num_reqs].int().cpu().tolist() if top_k is not None else [0] * num_reqs
    )
    top_p_cpu = (
        top_p[:num_reqs].float().cpu().tolist()
        if top_p is not None
        else [1.0] * num_reqs
    )
    min_p_cpu = (
        min_p[:num_reqs].float().cpu().tolist()
        if min_p is not None
        else [0.0] * num_reqs
    )

    begin = 0
    if vocab_size > w2.size(0):
        begin = torch.distributed.get_rank() % tp * w2.size(0)
    end = begin + w2.size(0)
    allowed = None
    if step0_grammar_bitmask is not None:
        masks = step0_grammar_bitmask.flatten(0, -2)[
            : num_reqs * grammar_bitmask_steps
        ].int()
        width = w2.size(0) if step0_bitmask_is_sharded else vocab_size
        ids = torch.arange(width, device=masks.device)
        allowed = ((masks[:, ids >> 5] >> (ids & 31)) & 1).bool()
        if step0_bitmask_is_sharded:
            allowed = _gather_full_vocab_if_distributed(allowed, tp)
        if step0_grammar_active is not None:
            allowed |= ~step0_grammar_active.reshape(-1, 1)[: len(allowed)].bool()
    for b in range(num_reqs):
        prev_tok = int(anchors_cpu[b])
        if not 0 <= prev_tok < vocab_size:
            prev_tok = 0
        t_target = float(temps_cpu[b])
        t_draft = float(dtemps_cpu[b])
        t_eff = t_target if t_draft < 0 else t_draft
        if not plan.get("temperature", True):
            t_eff = 0.0
        elif t_eff > 0:
            t_eff = max(t_eff, MIN_TEMPERATURE)
        seed = int(seeds_cpu[b])
        ctr = int(counters_cpu[b])
        pos0 = int(pos_cpu[b])

        for s in range(num_steps):
            base_row_idx = b * base_req_stride + s
            row_idx = b * DRAFT_BLOCK_SIZE + s
            bias = torch.mv(full_w2, w1_f[prev_tok])
            step_logits = full_base[base_row_idx] + bias
            if dynamic_banned_tokens is not None:
                bans = dynamic_banned_tokens[b].long()
                step_logits[bans[(bans >= 0) & (bans < vocab_size)]] = -math.inf
            if allowed is not None and s < grammar_bitmask_steps:
                step_logits.masked_fill_(
                    ~allowed[b * grammar_bitmask_steps + s], -math.inf
                )
            if not torch.isfinite(step_logits).any():
                step_logits.fill_(-math.inf)
                step_logits[prev_tok] = 0
            if forced_draft_tokens is not None:
                forced = int(forced_draft_tokens[b, s])
                if 0 <= forced < vocab_size:
                    step_logits.fill_(-math.inf)
                    step_logits[forced] = 0.0
            else:
                forced = -1

            if t_eff > 0 and forced < 0:
                tk = int(top_k_cpu[b])
                tp_val = float(top_p_cpu[b])
                mp_val = float(min_p_cpu[b])
                has_filt = (
                    (0 < tk < vocab_size)
                    or (0.0 < tp_val < 1.0)
                    or (0.0 < mp_val < 1.0)
                )
                if has_filt and torch.isfinite(step_logits).any():
                    raw_max = float(step_logits[torch.isfinite(step_logits)].max().item())
                    delta = (raw_max - step_logits) * (1.0 / t_eff)
                    delta_min_p = -math.log(mp_val) if (0.0 < mp_val < 1.0) else 1e9
                    if tk == 1:
                        d_cut = 0.0
                    elif (1 < tk < vocab_size) or (0.0 < tp_val < 1.0):
                        bw = 0.1875
                        valid = torch.isfinite(step_logits) & (
                            (delta <= delta_min_p) | (step_logits >= raw_max)
                        )
                        v_delta = delta[valid].clamp_min(0.0)
                        bins = (v_delta / bw).long().clamp(0, 63)
                        h_sum = torch.zeros(64, dtype=torch.float32, device=step_logits.device)
                        h_cnt = torch.zeros(64, dtype=torch.int64, device=step_logits.device)
                        h_sum.scatter_add_(0, bins, (-v_delta).exp())
                        h_cnt.scatter_add_(0, bins, torch.ones_like(bins))
                        d_p = 1e9
                        total_z = float(h_sum.sum().item())
                        if 0.0 < tp_val < 1.0 and total_z > 0.0:
                            cs = torch.cumsum(h_sum, dim=0)
                            hits = (cs >= tp_val * total_z).nonzero(as_tuple=False)
                            if hits.numel() > 0 and int(hits[0].item()) < 63:
                                d_p = (int(hits[0].item()) + 1) * bw
                        d_k = 1e9
                        if 0 < tk < vocab_size:
                            cc = torch.cumsum(h_cnt, dim=0)
                            hits = (cc >= tk).nonzero(as_tuple=False)
                            if hits.numel() > 0 and int(hits[0].item()) < 63:
                                d_k = (int(hits[0].item()) + 1) * bw
                        d_cut = max(0.0, min(delta_min_p, d_p, d_k))
                    else:
                        d_cut = delta_min_p
                    keep = torch.isfinite(step_logits) & (
                        (step_logits >= raw_max) | (delta <= d_cut)
                    )
                    step_logits.masked_fill_(~keep, -math.inf)

            if t_eff > 0 and q_logits_out is not None and q_logits_out.numel() > 0:
                flat = q_logits_out.view(-1, q_logits_out.shape[-1])
                if q_logits_slot_ids is not None:
                    row_idx = int(q_logits_slot_ids[b]) * DRAFT_BLOCK_SIZE + s
                if 0 <= row_idx < len(flat):
                    flat[row_idx].copy_(step_logits[begin:end])

            if t_eff <= 0:
                scaled = step_logits
                tok = int(scaled.argmax())
            else:
                scaled = step_logits * (1.0 / t_eff)
                # The fused draft kernel uses one Philox key per position and
                # a 32-bit permutation of the global token ID on each rank.
                key = _philox4x32_10_u32(
                    torch.zeros(1, dtype=torch.long, device=scaled.device),
                    pos0 + 1 + s,
                    RNG_DOMAIN_DRAFT,
                    ctr,
                    seed,
                )
                ids = torch.arange(vocab_size, device=scaled.device)
                bits = ((ids ^ key[0]) * 0x85EBCA6B) & 0xFFFFFFFF
                bits = (((bits >> 16) ^ bits ^ key[1]) * 0xC2B2AE35) & 0xFFFFFFFF
                bits ^= (bits >> 13) ^ key[2]
                bits ^= bits >> 16
                u = ((bits.float() + 0.5) * 2**-32).clamp_max_(1.0 - 2**-24)
                score = scaled * math.log2(math.e) - torch.log2(-torch.log2(u))
                tok = int(score.argmax())
            if t_eff > 0 and q_stats_out is not None:
                local = scaled[begin:end]
                peak = local.max()
                q_stats_out[b, s, 0] = peak
                q_stats_out[b, s, 1] = (local - peak).exp().nan_to_num().sum()
                q_stats_out[b, s, 2] = scaled[tok] if begin <= tok < end else -math.inf

            draft_tokens_out[b, s] = tok
            prev_tok = tok
        draft_tokens_out[b, num_steps:DRAFT_BLOCK_SIZE] = anchors_cpu[b]

    if pinned_draft_out is not None:
        assert pinned_draft_ready_seq is not None and draft_step_seq_dev is not None
        if pinned_draft_ring_slot_idx_dev is not None:
            publish_draft_ready_ring(
                draft_tokens_out,
                device_req_count,
                pinned_draft_out,
                pinned_draft_ring_max_reqs,
                pinned_draft_ready_seq,
                pinned_draft_ready_seq_slot_stride,
                pinned_draft_ring_slot_idx_dev,
                pinned_draft_ring_slots,
                draft_step_seq_dev,
            )
            return
        publish_draft_ready(
            draft_tokens_out,
            device_req_count,
            pinned_draft_out,
            pinned_draft_ready_seq,
            draft_step_seq_dev,
        )


def verify_accept_step(
    *,
    hx_handle: int,
    tp: int,
    target_logits: torch.Tensor,
    query_spans: torch.Tensor,
    draft_tokens: torch.Tensor,
    device_req_count: torch.Tensor | None,
    temperatures: torch.Tensor | None,
    draft_temperatures: torch.Tensor | None,
    rng_seed: torch.Tensor | None,
    rng_counter: torch.Tensor | None,
    q_stats: torch.Tensor | None,
    q_logits: torch.Tensor | None,
    accepted_counts_out: torch.Tensor,
    next_tokens_out: torch.Tensor,
) -> None:
    """Verify ragged ``M + 1`` target logits against drafted tokens (greedy & stochastic)."""
    native_shape_ok = tp in (1, 2, 4, 8) and target_logits.shape[-1] == VOCAB_SIZE // tp
    if (
        native_shape_ok
        and hx_handle not in _MOCK_HX_STATES
        and _use_native("verify_accept_step", target_logits, query_spans, accepted_counts_out)
    ):
        torch.ops.keel_deepseek_v41.verify_accept_step(
            hx_handle,
            tp,
            target_logits,
            query_spans,
            draft_tokens,
            device_req_count,
            temperatures,
            draft_temperatures,
            rng_seed,
            rng_counter,
            q_stats,
            q_logits if (q_logits is not None and q_logits.numel() > 0) else None,
            accepted_counts_out,
            next_tokens_out,
        )
        return

    num_reqs = (
        int(device_req_count[0].item())
        if (device_req_count is not None and device_req_count.numel() > 0)
        else query_spans.shape[0]
    )
    if num_reqs == 0:
        return

    full_target = _gather_full_vocab_if_distributed(target_logits.float(), tp)
    vocab_size = full_target.shape[-1]
    full_q_logits: torch.Tensor | None = None
    if q_logits is not None and q_logits.numel() > 0:
        full_q_logits = _gather_full_vocab_if_distributed(q_logits.float(), tp)

    spans_cpu = query_spans[:num_reqs].cpu().tolist()
    drafts_cpu = draft_tokens[:num_reqs].cpu().tolist()
    temps_cpu = (
        temperatures[:num_reqs].float().cpu().tolist()
        if temperatures is not None
        else [0.0] * num_reqs
    )
    dtemps_cpu = (
        draft_temperatures[:num_reqs].float().cpu().tolist()
        if draft_temperatures is not None
        else temps_cpu
    )
    seeds_cpu = (
        rng_seed[:num_reqs].cpu().tolist() if rng_seed is not None else [0] * num_reqs
    )
    counters_cpu = (
        rng_counter[:num_reqs].cpu().tolist()
        if rng_counter is not None
        else [0] * num_reqs
    )

    for b in range(num_reqs):
        row_begin, row_count, first_pos = spans_cpu[b]
        num_drafts = max(0, row_count - 1)
        t_target = effective_temperature(float(temps_cpu[b]))
        # Without full q_logits, degrade uniformly to a Dirac proposal at the realized
        # draft token (matching native CUDA Verify kernels) to keep sampling unbiased.
        t_q = (
            effective_temperature(float(temps_cpu[b]), float(dtemps_cpu[b]))
            if full_q_logits is not None
            else 0.0
        )
        seed = int(seeds_cpu[b])
        ctr = int(counters_cpu[b])

        accepted = 0
        next_tok = 0

        if t_target <= 0.0:
            for j in range(num_drafts):
                pred = int(torch.argmax(full_target[row_begin + j]).item())
                if pred == int(drafts_cpu[b][j]):
                    accepted += 1
                else:
                    next_tok = pred
                    break
            else:
                next_tok = int(torch.argmax(full_target[row_begin + num_drafts]).item())
        else:
            for j in range(num_drafts):
                p_probs = shifted_softmax(full_target[row_begin + j], t_target)
                d_tok = int(drafts_cpu[b][j])
                p_d = float(p_probs[d_tok].item())

                if t_q > 0 and full_q_logits is not None:
                    q_row = (
                        full_q_logits[b, j]
                        if full_q_logits.ndim == 3
                        else full_q_logits[b * DRAFT_BLOCK_SIZE + j]
                    )
                    q_probs = shifted_softmax(q_row, t_q)
                    q_d = float(q_probs[d_tok].item())
                else:
                    q_probs = None
                    q_d = 1.0

                u = _philox_accept_uniform(j, first_pos + 1 + j, ctr, seed)
                if u * q_d < p_d:
                    accepted += 1
                else:
                    if q_probs is not None:
                        res = (p_probs - q_probs).clamp_min(0.0)
                    else:
                        res = p_probs.clone()
                        res[d_tok] = max(0.0, p_d - q_d)
                    res_sum = float(res.sum().item())
                    if res_sum <= 1e-12:
                        res = p_probs
                        res_sum = float(res.sum().item())
                    log_res = torch.log((res / res_sum).clamp_min(1e-38))
                    gumbel = _philox_gumbel_vocab(
                        vocab_size,
                        pos=first_pos + 1 + j,
                        domain=RNG_DOMAIN_TARGET,
                        round_idx=ctr,
                        seed=seed,
                        device=full_target.device,
                    )
                    next_tok = int(torch.argmax(log_res + gumbel).item())
                    break
            else:
                scaled = shifted_logits(full_target[row_begin + num_drafts], t_target)
                gumbel = _philox_gumbel_vocab(
                    vocab_size,
                    pos=first_pos + 1 + num_drafts,
                    domain=RNG_DOMAIN_TARGET,
                    round_idx=ctr,
                    seed=seed,
                    device=full_target.device,
                )
                next_tok = int(torch.argmax(scaled + gumbel).item())

        accepted_counts_out[b] = accepted
        next_tokens_out[b] = next_tok
        if rng_counter is not None:
            rng_counter[b] = ctr + 1


def sample_decode_step(
    *,
    hx_handle: int,
    tp: int,
    logits: torch.Tensor,
    device_row_count: torch.Tensor | None,
    temperatures: torch.Tensor | None,
    rng_seed: torch.Tensor | None,
    rng_counter: torch.Tensor | None,
    positions: torch.Tensor | None,
    tokens_out: torch.Tensor,
) -> None:
    """Sample next tokens from sharded Decode/Prefill logits via HX or reference fallback."""
    native_shape_ok = tp in (1, 2, 4, 8) and logits.shape[-1] == VOCAB_SIZE // tp
    if (
        native_shape_ok
        and hx_handle not in _MOCK_HX_STATES
        and _use_native("sample_decode_step", logits, tokens_out)
    ):
        torch.ops.keel_deepseek_v41.sample_decode_step(
            hx_handle,
            tp,
            logits,
            device_row_count,
            temperatures,
            rng_seed,
            rng_counter,
            positions,
            tokens_out,
        )
        return

    num_rows = (
        int(device_row_count[0].item())
        if (device_row_count is not None and device_row_count.numel() > 0)
        else logits.shape[0]
    )
    if num_rows == 0:
        return

    full_logits = _gather_full_vocab_if_distributed(logits[:num_rows].float(), tp)
    vocab_size = full_logits.shape[-1]
    temps_cpu = (
        temperatures[:num_rows].float().cpu().tolist()
        if temperatures is not None
        else [0.0] * num_rows
    )
    seeds_cpu = (
        rng_seed[:num_rows].cpu().tolist() if rng_seed is not None else [0] * num_rows
    )
    counters_cpu = (
        rng_counter[:num_rows].cpu().tolist()
        if rng_counter is not None
        else [0] * num_rows
    )
    pos_cpu = (
        positions[:num_rows].cpu().tolist() if positions is not None else [0] * num_rows
    )

    for r in range(num_rows):
        t = effective_temperature(float(temps_cpu[r]))
        ctr = int(counters_cpu[r])
        if t <= 0.0:
            tok = int(torch.argmax(full_logits[r]).item())
        else:
            scaled = shifted_logits(full_logits[r], t)
            gumbel = _philox_gumbel_vocab(
                vocab_size,
                pos=int(pos_cpu[r]),
                domain=RNG_DOMAIN_TARGET,
                round_idx=ctr,
                seed=int(seeds_cpu[r]),
                device=full_logits.device,
            )
            tok = int(torch.argmax(scaled + gumbel).item())
        tokens_out[r] = tok
        if rng_counter is not None:
            rng_counter[r] = ctr + 1


# ---------------------------------------------------------------------------
# SM90a MoE Router, Combine, and Zero-Redundancy Small-T Shared MLP
# ---------------------------------------------------------------------------


def moe_router_topk(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    top_k: int = 6,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
    scoring_func: str = "sqrtsoftplus",
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SM90a MoE router GEMM + scoring + noaux_tc top-k + renormalization.

    When both ``bias_vl`` and ``image_mask`` (``[T] bool``) are provided, image-token rows
    select experts using ``bias_vl`` while text-token rows continue using
    ``e_score_correction_bias``. Pure-text and decode steps pass ``image_mask=None`` and
    remain on the zero-overhead native SM90a router path.
    """
    if _NATIVE_LOADED is None:
        _try_load_native()
    use_vl_bias = bias_vl is not None and image_mask is not None
    if (
        (not use_vl_bias or _OP_MOE_ROUTER_SUPPORTS_VL_BIAS)
        and _OP_MOE_ROUTER_TOPK is not None
        and hidden_states.is_cuda
        and gate_weight.is_cuda
    ):
        if use_vl_bias:
            return _OP_MOE_ROUTER_TOPK(
                hidden_states,
                gate_weight,
                e_score_correction_bias,
                top_k,
                renormalize,
                routed_scaling_factor,
                scoring_func,
                bias_vl,
                image_mask,
            )
        return _OP_MOE_ROUTER_TOPK(
            hidden_states,
            gate_weight,
            e_score_correction_bias,
            top_k,
            renormalize,
            routed_scaling_factor,
            scoring_func,
        )

    if hidden_states.is_cuda and gate_weight.is_cuda:
        logits = F.linear(hidden_states.to(gate_weight.dtype), gate_weight).float()
    else:
        logits = F.linear(hidden_states.float(), gate_weight.float())
    if scoring_func == "sqrtsoftplus":
        scores = torch.sqrt(F.softplus(logits, beta=1.0, threshold=20.0))
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif scoring_func == "softmax":
        scores = F.softmax(logits, dim=-1)
    else:
        raise ValueError(f"Unsupported scoring_func: {scoring_func}")

    if use_vl_bias:
        assert bias_vl is not None and image_mask is not None
        if bias_vl.shape != (scores.shape[1],) or image_mask.shape != (scores.shape[0],):
            raise ValueError("bias_vl must have shape [E] and image_mask shape [T]")
        mask_col = image_mask.to(device=scores.device, dtype=torch.bool).unsqueeze(1)
        b_vl = bias_vl.to(device=scores.device, dtype=torch.float32).unsqueeze(0)
        if e_score_correction_bias is not None:
            b_txt = e_score_correction_bias.to(
                device=scores.device, dtype=torch.float32
            ).unsqueeze(0)
            key = scores + torch.where(mask_col, b_vl, b_txt)
        else:
            key = scores + torch.where(
                mask_col, b_vl, torch.zeros((), dtype=torch.float32, device=scores.device)
            )
    else:
        key = (
            scores + e_score_correction_bias.float()
            if e_score_correction_bias is not None
            else scores
        )
    _, topk_ids = torch.topk(key, k=top_k, dim=-1, largest=True, sorted=True)
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        topk_weights = topk_weights * (routed_scaling_factor / denom)
    else:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def moe_combine_add(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    routed_scale: float = 1.0,
    shared_scale: float = 1.0,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Deterministic FP32-accumulated MoE routed + shared combine."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_MOE_COMBINE_ADD is not None
        and routed_out.is_cuda
        and (shared_out is None or shared_out.is_cuda)
        and (out is None or out.is_cuda)
    ):
        return _OP_MOE_COMBINE_ADD(
            routed_out,
            shared_out,
            out,
            routed_scale,
            shared_scale,
            out_fp32,
        )

    acc = routed_out.float() * routed_scale
    if shared_out is not None:
        acc = acc + shared_out.float() * shared_scale
    dst_dtype = torch.float32 if out_fp32 else routed_out.dtype
    res = acc.to(dst_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _dequant_fp8_block_2d(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """Reference block-quantized FP8 E4M3 dequantizer supporting UE8M0 uint8/fp8 and FP32 scales."""
    n, k = weight.shape
    w_f32 = weight.view(torch.float8_e4m3fn).to(torch.float32) if weight.dtype == torch.uint8 else weight.to(torch.float32)
    if scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
        s_i32 = scale.view(torch.uint8).to(torch.int32)
        s_f32 = torch.where(
            (s_i32 != 0) & (s_i32 != 255),
            (s_i32 << 23).view(torch.float32),
            torch.zeros((), dtype=torch.float32, device=scale.device),
        )
    else:
        s_f32 = scale.to(torch.float32)
    bn = n // s_f32.shape[0] if s_f32.shape[0] > 0 else block_size
    bk = k // s_f32.shape[1] if s_f32.shape[1] > 0 else block_size
    return (w_f32.view(s_f32.shape[0], bn, s_f32.shape[1], bk) * s_f32[:, None, :, None]).reshape(n, k)


def moe_shared_mlp_small_t(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    out: torch.Tensor | None = None,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Zero-redundancy-weight fused FP8 shared expert MLP."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_MOE_SHARED_MLP is not None
        and x.is_cuda
        and gate_up_weight.is_cuda
        and down_weight.is_cuda
        and (out is None or out.is_cuda)
    ):
        return _OP_MOE_SHARED_MLP(
            x,
            gate_up_weight,
            gate_up_scale,
            down_weight,
            down_scale,
            swiglu_limit,
            out,
            out_fp32,
        )

    gu_w = _dequant_fp8_block_2d(gate_up_weight, gate_up_scale)
    dn_w = _dequant_fp8_block_2d(down_weight, down_scale)
    gu = F.linear(x.float(), gu_w)
    gate, up = gu.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    h = F.silu(gate) * up
    y = F.linear(h, dn_w)
    dst_dtype = torch.float32 if out_fp32 else x.dtype
    res = y.to(dst_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def has_native_fp4_moe() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_NATIVE_FP4_MOE if _NATIVE_LOADED else False


def moe_fp4_pack_weights(
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack canonical MXFP4 routed expert weights into SM90a B1 layout on GPU."""
    return torch.ops.keel_deepseek_v41.moe_fp4_pack_weights(
        w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, int(tp_size)
    )


def moe_fp4_scratch_bytes(max_rows: int) -> int:
    if _use_native("moe_fp4_scratch_bytes"):
        return int(torch.ops.keel_deepseek_v41.moe_fp4_scratch_bytes(int(max_rows)))
    return 0


def moe_fp4_prepare(
    tp_size: int, max_rows: int = 512, *, alloc_scratch: bool = True
) -> None:
    if _use_native("moe_fp4_prepare"):
        torch.ops.keel_deepseek_v41.moe_fp4_prepare(
            int(tp_size), int(max_rows), bool(alloc_scratch)
        )


def moe_fp4_routed(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1_w13: torch.Tensor,
    b1_w2: torch.Tensor,
    *,
    tp_size: int,
    num_experts: int,
    scratch: torch.Tensor | None = None,
    reserve_sms: int = 0,
) -> torch.Tensor:
    """Execute SM90a native FP4 B1 routed experts returning SlotPartials [T*K, 5120] FP32."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MOE_FP4_ROUTED(
        hidden_states,
        topk_weights,
        topk_ids,
        b1_w13,
        b1_w2,
        int(tp_size),
        int(num_experts),
        scratch,
        int(reserve_sms),
    )


def moe_combine_slots(
    slots_fp32: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Canonical ascending-expert-id FP32 sum of SlotPartials + optional shared expert output."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_MOE_COMBINE_SLOTS is not None
        and slots_fp32.is_cuda
        and topk_ids.is_cuda
        and (shared_out is None or shared_out.is_cuda)
        and (out is None or out.is_cuda)
    ):
        return _OP_MOE_COMBINE_SLOTS(
            slots_fp32, topk_ids, shared_out, out, out_fp32
        )
    num_tokens, top_k = topk_ids.shape
    slots = slots_fp32.view(num_tokens, top_k, -1).float()
    # Negative IDs leave their scratch rows unwritten, potentially containing NaNs.
    slots = slots.masked_fill((topk_ids < 0).unsqueeze(-1), 0)
    order = torch.argsort(topk_ids, dim=-1, stable=True)
    ordered = torch.gather(
        slots, 1, order.unsqueeze(-1).expand(-1, -1, slots.shape[-1])
    )
    acc = ordered.sum(dim=1)
    if shared_out is not None:
        acc = acc + shared_out.float()
    res = acc if out_fp32 else acc.to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ---------------------------------------------------------------------------
# SM90a Wide-T TMA+WGMMA & Small-T Streaming FP32 LM Head
# ---------------------------------------------------------------------------


def has_native_lm_head_small_t() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_LM_HEAD_SMALL_T if _NATIVE_LOADED else False


def has_native_lm_head_forward() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_LM_HEAD_FORWARD if _NATIVE_LOADED else False


def has_native_lm_head_local_argmax() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_LM_HEAD_LOCAL_ARGMAX if _NATIVE_LOADED else False


def has_native_rmsnorm_lm_head() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_RMSNORM_LM_HEAD if _NATIVE_LOADED else False


def has_native_rmsnorm_lm_head_local_argmax() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_RMSNORM_LM_HEAD_LOCAL_ARGMAX if _NATIVE_LOADED else False


def lm_head_prepare() -> None:
    if _use_native("lm_head_prepare"):
        torch.ops.keel_deepseek_v41.lm_head_prepare()


def lm_head_small_t(
    x_norm: torch.Tensor,
    w_head: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Streaming BF16xBF16 -> FP32 LM Head for T <= 32 with PDL."""
    if _use_native("lm_head_small_t", x_norm, w_head, out):
        return torch.ops.keel_deepseek_v41.lm_head_small_t(x_norm, w_head, out)
    res = torch.mm(x_norm.contiguous(), w_head.t(), out_dtype=torch.float32)
    if out is not None:
        out.copy_(res)
        return out
    return res


# The separate Decode precapture entry point calls the model's plain head API.
_decode_head: ContextVar[dict[str, Any] | None] = ContextVar(
    "decode_head", default=None
)


def _logits_controls(
    forced_tokens,
    any_unforced_row_dev,
    grammar_active,
    dynamic_banned_tokens,
    row_requests,
    bitmask_per_row,
):
    capture = _decode_head.get()
    if capture is not None:
        return (
            capture["forced_tokens"],
            capture["any_unforced_row_dev"],
            capture["grammar_active"],
            capture["dynamic_banned_tokens"],
            capture["row_requests"],
            True,
        )
    return (
        forced_tokens,
        any_unforced_row_dev,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        bitmask_per_row,
    )


def _argmax_controls(
    banned_bitmask,
    grammar_bitmask,
    bitmask_is_sharded,
    bitmask_per_row,
    grammar_active,
    dynamic_banned_tokens,
    row_requests,
    forced_tokens,
    any_unforced_row_dev,
):
    capture = _decode_head.get()
    if capture is not None:
        return (
            banned_bitmask,
            capture["grammar_bitmask"],
            capture["bitmask_is_sharded"],
            True,
            capture["grammar_active"],
            capture["dynamic_banned_tokens"],
            capture["row_requests"],
            capture["forced_tokens"],
            capture["any_unforced_row_dev"],
        )
    return (
        banned_bitmask,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
        any_unforced_row_dev,
    )


def _head_rows(x, block_size, active_steps):
    if block_size > 0 and 0 < active_steps != block_size:
        if active_steps > block_size or len(x) % block_size:
            raise ValueError("invalid LM head block layout")
        return x.unflatten(0, (-1, block_size))[:, :active_steps].flatten(0, 1)
    return x


def _head_output(value, out):
    if out is None:
        return value
    out[: len(value)].copy_(value)
    return out


def _head_metadata(
    x,
    bitmask_per_row,
    grammar_active,
    dynamic_banned_tokens,
    row_requests,
    forced_tokens,
):
    rows = torch.arange(len(x), device=x.device)
    req = rows if row_requests is None else row_requests[: len(x)].long()
    idx = rows if bitmask_per_row else req
    active = idx >= 0
    if grammar_active is not None:
        active &= (idx < len(grammar_active)) & grammar_active[
            idx.clamp(0, len(grammar_active) - 1)
        ].bool()
    banned = None
    if dynamic_banned_tokens is not None:
        valid = (req >= 0) & (req < len(dynamic_banned_tokens))
        banned = dynamic_banned_tokens[req.clamp(0, len(dynamic_banned_tokens) - 1)]
        banned = banned.masked_fill(~valid[:, None], -1)
    forced = torch.full_like(rows, -1)
    if forced_tokens is not None:
        valid = active & (idx < len(forced_tokens))
        forced = torch.where(
            valid, forced_tokens[idx.clamp(0, len(forced_tokens) - 1)], -1
        )
        if banned is not None:
            forced.masked_fill_((banned == forced[:, None]).any(1), -1)
    return idx, active, banned, forced


def _head_logits_reference(
    x,
    weight,
    out,
    forced_tokens,
    any_unforced_row_dev,
    grammar_active,
    dynamic_banned_tokens,
    row_requests,
    bitmask_per_row,
):
    # Compacted rows have no writeback. Their consumer reads the forced ID.
    if out is None:
        out = x.new_full((len(x), len(weight)), -math.inf, dtype=torch.float32)
    if forced_tokens is None:
        return _head_output(x.float() @ weight.float().T, out)
    *_, forced = _head_metadata(
        x,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
    )
    unforced = forced < 0
    out[unforced] = x[unforced].float() @ weight.float().T
    return out


def _apply_banned_bitmask_to_logits(
    logits: torch.Tensor,
    banned_bitmask: torch.Tensor,
    *,
    vocab_begin: int = 0,
) -> torch.Tensor:
    local_w = int(logits.shape[-1])
    if local_w == 0:
        return logits
    bm = banned_bitmask.to(device=logits.device, dtype=torch.int32).reshape(-1)
    local_words = (local_w + 31) // 32
    idx = torch.arange(local_w, device=logits.device, dtype=torch.int64)
    if vocab_begin > 0 and int(bm.numel()) > local_words:
        idx = idx + int(vocab_begin)
    words = bm.index_select(0, idx >> 5)
    mask = ((words >> (idx & 31).to(torch.int32)) & 1) != 0
    return logits.masked_fill(mask.unsqueeze(0), float("-inf"))


def _head_select_reference(
    x,
    weight,
    vocab_begin,
    out_vals,
    out_ids,
    banned_bitmask,
    grammar_bitmask,
    bitmask_is_sharded,
    bitmask_per_row,
    grammar_active,
    dynamic_banned_tokens,
    row_requests,
    forced_tokens,
    any_unforced_row_dev,
    top_k=None,
    out_lse_max=None,
    out_lse_sum=None,
):
    idx, active, bans, forced = _head_metadata(
        x,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
    )
    if banned_bitmask is not None:
        width = len(weight)
        bm = banned_bitmask.reshape(-1)
        global_mask = bm.numel() > (width + 31) // 32
        base = 0 if global_mask else vocab_begin
        local_id = forced - base
        valid = (local_id >= 0) & (local_id < bm.numel() * 32)
        bit = local_id.clamp(0, bm.numel() * 32 - 1)
        blocked = ((bm[bit >> 5] >> (bit & 31)) & 1).bool()
        forced.masked_fill_(~valid | blocked, -1)
        if global_mask:
            banned_bitmask = bm[vocab_begin >> 5 :]
    logits = x.new_full((len(x), len(weight)), -math.inf, dtype=torch.float32)
    live = forced < 0
    logits[live] = x[live].float() @ weight.float().T
    if banned_bitmask is not None:
        logits = _apply_banned_bitmask_to_logits(logits, banned_bitmask)
    local = torch.arange(len(weight), device=x.device)
    ids = local + vocab_begin
    if bans is not None:
        logits.masked_fill_((bans[:, :, None] == ids).any(1), -math.inf)
    logits.masked_fill_(~torch.isfinite(logits), -math.inf)
    if grammar_bitmask is not None:
        bits = local if bitmask_is_sharded else ids
        masks = grammar_bitmask.int()[idx.clamp(0, len(grammar_bitmask) - 1)]
        allowed = (masks[:, bits >> 5] >> (bits & 31)) & 1
        active &= idx < len(grammar_bitmask)
        logits.masked_fill_(active[:, None] & ~allowed.bool(), -math.inf)
    logits.masked_fill_(forced[:, None] == ids, torch.finfo(torch.float32).max)
    peak, best = logits.max(1)
    if top_k is None:
        best = (best + vocab_begin).masked_fill_(peak.isneginf(), -1)
        return _head_output(peak, out_vals), _head_output(best.int(), out_ids)
    if not 1 <= top_k <= 64:
        raise ValueError("top_k must be in [1, 64]")
    sums = (logits - peak[:, None]).exp().nan_to_num().sum(1)
    order = logits.argsort(dim=1, descending=True, stable=True)[:, :top_k]
    values = logits.gather(1, order)
    selected = (order + vocab_begin).int().masked_fill_(values.isneginf(), -1)
    pad = (0, top_k - values.size(1))
    return (
        _head_output(F.pad(values, pad, value=-math.inf), out_vals),
        _head_output(F.pad(selected, pad, value=-1), out_ids),
        _head_output(peak, out_lse_max),
        _head_output(sums, out_lse_sum),
    )


def _head_sparse_reference(x, weight, allowed_local_ids, allowed_count_dev, out):
    ids = allowed_local_ids.long()
    valid = (ids >= 0) & (ids < len(weight))
    if allowed_count_dev is not None:
        valid &= torch.arange(len(ids), device=ids.device) < allowed_count_dev.item()
    logits = x.float() @ weight[ids.clamp(0, len(weight) - 1)].float().T
    return _head_output(logits.masked_fill_(~valid, -math.inf), out)


def lm_head_forward(
    x_norm: torch.Tensor,
    w_head: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    bitmask_per_row: bool = True,
) -> torch.Tensor:
    controls = _logits_controls(
        forced_tokens,
        any_unforced_row_dev,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        bitmask_per_row,
    )
    if _use_native("lm_head_forward", x_norm, w_head):
        return torch.ops.keel_deepseek_v41.lm_head_forward(
            x_norm, w_head, out, block_size, active_steps, *controls
        )
    x_norm = _head_rows(x_norm, block_size, active_steps)
    return _head_logits_reference(x_norm, w_head, out, *controls)


def rmsnorm_lm_head(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_head: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    bitmask_per_row: bool = True,
) -> torch.Tensor:
    controls = _logits_controls(
        forced_tokens,
        any_unforced_row_dev,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        bitmask_per_row,
    )
    if _use_native("rmsnorm_lm_head", x, w_head):
        return torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
            x, norm_weight, eps, w_head, out, block_size, active_steps, *controls
        )
    x = _head_rows(x, block_size, active_steps)
    x = _rmsnorm_bf16(x, norm_weight, eps)
    return _head_logits_reference(x, w_head, out, *controls)


def lm_head_local_argmax(
    x_norm: torch.Tensor,
    w_head: torch.Tensor,
    *,
    vocab_begin: int = 0,
    out_vals: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    banned_bitmask: torch.Tensor | None = None,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    controls = _argmax_controls(
        banned_bitmask,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
        any_unforced_row_dev,
    )
    if _use_native("lm_head_local_argmax", x_norm, w_head):
        return torch.ops.keel_deepseek_v41.lm_head_local_argmax(
            x_norm, w_head, vocab_begin, out_vals, out_ids, *controls
        )
    return _head_select_reference(
        x_norm, w_head, vocab_begin, out_vals, out_ids, *controls
    )


def rmsnorm_lm_head_local_argmax(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_head: torch.Tensor,
    *,
    vocab_begin: int = 0,
    out_vals: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
    banned_bitmask: torch.Tensor | None = None,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    controls = _argmax_controls(
        banned_bitmask,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
        any_unforced_row_dev,
    )
    if _use_native("rmsnorm_lm_head_local_argmax", x, w_head):
        return torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
            x,
            norm_weight,
            eps,
            w_head,
            vocab_begin,
            out_vals,
            out_ids,
            block_size,
            active_steps,
            *controls,
        )
    x = _head_rows(x, block_size, active_steps)
    x = _rmsnorm_bf16(x, norm_weight, eps)
    return _head_select_reference(x, w_head, vocab_begin, out_vals, out_ids, *controls)


def lm_head_sparse_vocab(
    x_norm: torch.Tensor,
    w_head: torch.Tensor,
    allowed_local_ids: torch.Tensor,
    *,
    allowed_count_dev: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
) -> torch.Tensor:
    if _use_native("lm_head_sparse_vocab", x_norm, w_head):
        return torch.ops.keel_deepseek_v41.lm_head_sparse_vocab(
            x_norm,
            w_head,
            allowed_local_ids,
            allowed_count_dev,
            out,
            block_size,
            active_steps,
        )
    x_norm = _head_rows(x_norm, block_size, active_steps)
    return _head_sparse_reference(
        x_norm,
        w_head,
        allowed_local_ids=allowed_local_ids,
        allowed_count_dev=allowed_count_dev,
        out=out,
    )


def rmsnorm_lm_head_sparse_vocab(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_head: torch.Tensor,
    allowed_local_ids: torch.Tensor,
    *,
    allowed_count_dev: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
) -> torch.Tensor:
    if _use_native("rmsnorm_lm_head_sparse_vocab", x, w_head):
        return torch.ops.keel_deepseek_v41.rmsnorm_lm_head_sparse_vocab(
            x,
            norm_weight,
            eps,
            w_head,
            allowed_local_ids,
            allowed_count_dev,
            out,
            block_size,
            active_steps,
        )
    x = _head_rows(x, block_size, active_steps)
    x = _rmsnorm_bf16(x, norm_weight, eps)
    return _head_sparse_reference(
        x,
        w_head,
        allowed_local_ids=allowed_local_ids,
        allowed_count_dev=allowed_count_dev,
        out=out,
    )


def lm_head_local_topk_lse(
    x_norm: torch.Tensor,
    w_head: torch.Tensor,
    *,
    top_k: int = 64,
    vocab_begin: int = 0,
    out_vals: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    out_lse_max: torch.Tensor | None = None,
    out_lse_sum: torch.Tensor | None = None,
    banned_bitmask: torch.Tensor | None = None,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    controls = (
        banned_bitmask,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
        any_unforced_row_dev,
    )
    if _use_native("lm_head_local_topk_lse", x_norm, w_head):
        return torch.ops.keel_deepseek_v41.lm_head_local_topk_lse(
            x_norm,
            w_head,
            top_k,
            vocab_begin,
            out_vals,
            out_ids,
            out_lse_max,
            out_lse_sum,
            *controls,
        )
    return _head_select_reference(
        x_norm,
        w_head,
        vocab_begin,
        out_vals,
        out_ids,
        *controls,
        top_k,
        out_lse_max,
        out_lse_sum,
    )


def rmsnorm_lm_head_local_topk_lse(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_head: torch.Tensor,
    *,
    top_k: int = 64,
    vocab_begin: int = 0,
    out_vals: torch.Tensor | None = None,
    out_ids: torch.Tensor | None = None,
    out_lse_max: torch.Tensor | None = None,
    out_lse_sum: torch.Tensor | None = None,
    block_size: int = 0,
    active_steps: int = 0,
    banned_bitmask: torch.Tensor | None = None,
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = True,
    bitmask_per_row: bool = True,
    grammar_active: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    forced_tokens: torch.Tensor | None = None,
    any_unforced_row_dev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    controls = (
        banned_bitmask,
        grammar_bitmask,
        bitmask_is_sharded,
        bitmask_per_row,
        grammar_active,
        dynamic_banned_tokens,
        row_requests,
        forced_tokens,
        any_unforced_row_dev,
    )
    if _use_native("rmsnorm_lm_head_local_topk_lse", x, w_head):
        return torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_topk_lse(
            x,
            norm_weight,
            eps,
            w_head,
            top_k,
            vocab_begin,
            out_vals,
            out_ids,
            out_lse_max,
            out_lse_sum,
            block_size,
            active_steps,
            *controls,
        )
    x = _head_rows(x, block_size, active_steps)
    x = _rmsnorm_bf16(x, norm_weight, eps)
    return _head_select_reference(
        x,
        w_head,
        vocab_begin,
        out_vals,
        out_ids,
        *controls,
        top_k,
        out_lse_max,
        out_lse_sum,
    )


# ---------------------------------------------------------------------------
# SM90a mHC Junction & Fused Engram Operators
# ---------------------------------------------------------------------------


def has_native_mhc() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_MHC if _NATIVE_LOADED else False


def has_native_mhc_final_collapse_tp_step() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_MHC_FINAL_COLLAPSE_TP if _NATIVE_LOADED else False


def mhc_prepare() -> None:
    if _use_native("mhc_prepare"):
        torch.ops.keel_deepseek_v41.mhc_prepare()


def mhc_sync_mixes() -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    if _OP_MHC_SYNC_MIXES is not None and _CUDA_AVAILABLE:
        _OP_MHC_SYNC_MIXES()


def mhc_comm_create(
    rank: int,
    tp_size: int,
    max_rows: int,
    enable_oneshot: bool = True,
    enable_exchange: bool = True,
) -> int:
    if _use_native("mhc_comm_create") and tp_size in (4, 8):
        return int(
            torch.ops.keel_deepseek_v41.mhc_comm_create(
                rank, tp_size, max_rows, enable_oneshot, enable_exchange
            )
        )
    return -1


def mhc_comm_export_blob(handle: int, kind: int) -> torch.Tensor:
    return torch.ops.keel_deepseek_v41.mhc_comm_export_blob(handle, kind)


def mhc_comm_import_blobs(handle: int, kind: int, blobs_2d_u8: torch.Tensor) -> int:
    return int(torch.ops.keel_deepseek_v41.mhc_comm_import_blobs(handle, kind, blobs_2d_u8))


def mhc_comm_close(handle: int) -> None:
    if handle >= 0 and _use_native("mhc_comm_close"):
        torch.ops.keel_deepseek_v41.mhc_comm_close(handle)


def has_native_p2p_dma() -> bool:
    return _use_native("p2p_dma_allgather")


def p2p_dma_create(rank: int, tp_size: int, chunk_bytes: int) -> int:
    if _use_native("p2p_dma_create") and 2 <= tp_size <= 8:
        return int(torch.ops.keel_deepseek_v41.p2p_dma_create(rank, tp_size, chunk_bytes))
    return -1


def p2p_dma_export_blob(handle: int) -> torch.Tensor:
    return torch.ops.keel_deepseek_v41.p2p_dma_export_blob(handle)


def p2p_dma_import_blobs(handle: int, blobs_2d_u8: torch.Tensor) -> int:
    return int(torch.ops.keel_deepseek_v41.p2p_dma_import_blobs(handle, blobs_2d_u8))


def p2p_dma_allgather(handle: int, send_buf: torch.Tensor, recv_buf: torch.Tensor) -> None:
    torch.ops.keel_deepseek_v41.p2p_dma_allgather(handle, send_buf, recv_buf)


def p2p_dma_close(handle: int) -> None:
    if handle >= 0 and _use_native("p2p_dma_close"):
        torch.ops.keel_deepseek_v41.p2p_dma_close(handle)


def p2p_dma_ready(handle: int) -> bool:
    if handle >= 0 and _use_native("p2p_dma_ready"):
        return bool(torch.ops.keel_deepseek_v41.p2p_dma_ready(handle))
    return False


def mhc_expand_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    split_mixes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MHC_EXPAND_PRE(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_norm_eps,
        hc_eps,
        hc_post_alpha,
        hc_sinkhorn_iters,
        norm_eps,
        split_mixes,
    )


def mhc_fused_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    engram_kv: torch.Tensor | None = None,
    engram_q_weight: torch.Tensor | None = None,
    engram_k_weight: torch.Tensor | None = None,
    engram_token_mask: torch.Tensor | None = None,
    capture_aux: bool = False,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    engram_clamp: float = 1e-6,
    engram_weight: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    split_mixes: bool = False,
    norm_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MHC_FUSED_POST_PRE(
        x,
        residual,
        post_mix,
        res_mix,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        engram_kv,
        engram_q_weight,
        engram_k_weight,
        engram_token_mask,
        capture_aux,
        rms_norm_eps,
        hc_eps,
        hc_post_alpha,
        hc_sinkhorn_iters,
        norm_eps,
        engram_clamp,
        engram_weight,
        aux_out,
        split_mixes,
        norm_only,
    )


def mhc_junction_tp_step(
    comm_handle: int,
    x_partial: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    engram_kv: torch.Tensor | None = None,
    engram_q_weight: torch.Tensor | None = None,
    engram_k_weight: torch.Tensor | None = None,
    engram_token_mask: torch.Tensor | None = None,
    capture_aux: bool = False,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    engram_clamp: float = 1e-6,
    comm_mode: int = 0,
    engram_weight: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    split_mixes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MHC_JUNCTION_TP_STEP(
        comm_handle,
        x_partial,
        residual,
        post_mix,
        res_mix,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        engram_kv,
        engram_q_weight,
        engram_k_weight,
        engram_token_mask,
        capture_aux,
        rms_norm_eps,
        hc_eps,
        hc_post_alpha,
        hc_sinkhorn_iters,
        norm_eps,
        engram_clamp,
        comm_mode,
        engram_weight,
        aux_out,
        split_mixes,
    )


def mhc_final_collapse_native(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    capture_aux: bool = False,
    aux_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MHC_FINAL_COLLAPSE(
        x, residual, post_mix, res_mix, pre_mix, capture_aux, aux_out
    )


def mhc_final_collapse_tp_step(
    comm_handle: int,
    x_partial: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    capture_aux: bool = False,
    comm_mode: int = 0,
    aux_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_MHC_FINAL_COLLAPSE_TP_STEP(
        comm_handle, x_partial, residual, post_mix, res_mix, pre_mix, capture_aux, comm_mode, aux_out
    )


# ---------------------------------------------------------------------------
# SM90a Lightning Indexer C1 Candidate-Only Rescore & MXFP4 Q/K Quant
# ---------------------------------------------------------------------------


def has_native_indexer() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_INDEXER if _NATIVE_LOADED else False


def has_native_indexer_full_scan() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_INDEXER_FULL_SCAN if _NATIVE_LOADED else False


def has_native_fill_short_context_packed_topk() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_FILL_SHORT_CTX_PACKED if _NATIVE_LOADED else False


def fill_short_context_packed_topk(
    positions: torch.Tensor,
    topk_indices_out: torch.Tensor | None = None,
    topk_positions_out: torch.Tensor | None = None,
    topk_counts_out: torch.Tensor | None = None,
    *,
    compress_ratio: int = 1,
    top_k: int = TOPK,
) -> None:
    """Populate short-context [0..count) indices and packed positions/counts in one CUDA launch."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if _OP_FILL_SHORT_CTX_PACKED is not None and positions.is_cuda:
        _OP_FILL_SHORT_CTX_PACKED(
            positions,
            topk_indices_out,
            topk_positions_out,
            topk_counts_out,
            int(compress_ratio),
            int(top_k),
        )
        return
    num_rows = positions.shape[0]
    if num_rows == 0:
        return
    counts = ((positions.to(torch.int32) + 1) // int(compress_ratio)).clamp(0, int(top_k))
    ar = torch.arange(int(top_k), dtype=torch.int32, device=positions.device).unsqueeze(0)
    mask = ar < counts.unsqueeze(1)
    if topk_indices_out is not None:
        topk_indices_out[:num_rows, :top_k].copy_(torch.where(mask, ar, torch.full_like(ar, -1)))
    if topk_positions_out is not None:
        topk_positions_out[:num_rows, :top_k].copy_(torch.where(mask, ar, torch.zeros_like(ar)))
    if topk_counts_out is not None:
        topk_counts_out[:num_rows].copy_(counts)


def indexer_full_scan_workspace_bytes(
    max_rows: int,
    max_visible_hint: int = 65536,
    max_cand_blocks: int = 0,
) -> int:
    if _use_native("indexer_full_scan_workspace_bytes"):
        return int(
            torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(
                max_rows, max_visible_hint, max_cand_blocks
            )
        )
    return 0


def indexer_full_scan(
    *,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_causal_limits: torch.Tensor,
    topk_indices_out: torch.Tensor,
    candidate_blocks_out: torch.Tensor | None = None,
    rows_per_page: int = 32,
    candidate_block_size: int = 8,
    max_visible_hint: int = 0,
    workspace: torch.Tensor | None = None,
    topk_positions_out: torch.Tensor | None = None,
    topk_counts_out: torch.Tensor | None = None,
) -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    _OP_INDEXER_FULL_SCAN(
        q_quant,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        topk_indices_out,
        candidate_blocks_out,
        rows_per_page,
        candidate_block_size,
        max_visible_hint,
        workspace,
        topk_positions_out,
        topk_counts_out,
    )


def indexer_c1_rescore_workspace_bytes(
    max_rows: int,
    max_cand_blocks: int = 2048,
) -> int:
    if _use_native("indexer_c1_rescore_workspace_bytes"):
        return int(
            torch.ops.keel_deepseek_v41.indexer_c1_rescore_workspace_bytes(
                max_rows, max_cand_blocks
            )
        )
    # Conservative fallback size matching split-K scratch (<128 rows).
    eff_rows = min(max(1, max_rows), 128)
    return align_up(eff_rows * max_cand_blocks * 8 * 4, 256)


def indexer_c1_rescore(
    *,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_causal_limits: torch.Tensor,
    candidate_blocks: torch.Tensor,
    topk_indices_out: torch.Tensor,
    tokens_per_page: int = 64,
    candidate_block_size: int = 8,
    workspace: torch.Tensor | None = None,
    topk_positions_out: torch.Tensor | None = None,
    topk_counts_out: torch.Tensor | None = None,
) -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    _OP_INDEXER_C1_RESCORE(
        q_quant,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        candidate_blocks,
        topk_indices_out,
        tokens_per_page,
        candidate_block_size,
        workspace,
        topk_positions_out,
        topk_counts_out,
    )


def indexer_k_norm_rope_mxfp4_store(
    k_pre: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    compress_ratio: int = 1,
) -> None:
    if _NATIVE_LOADED is None:
        _try_load_native()
    _OP_INDEXER_K_STORE(
        k_pre,
        positions,
        cos_sin_cache,
        rms_norm_weight,
        rms_norm_eps,
        k_cache,
        kv_slot_mapping,
        compress_ratio,
    )


def indexer_q_rope_mxfp4_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    *,
    softmax_scale: float,
    head_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _OP_INDEXER_Q_QUANT(
        positions,
        q,
        cos_sin_cache,
        weights,
        softmax_scale,
        head_scale,
    )


# ---------------------------------------------------------------------------
# SM90a Small-T Fused Attention Projections (K5 / wq_b / wo_a+wo_b)
# ---------------------------------------------------------------------------


def has_native_attn_proj() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_ATTN_PROJ if _NATIVE_LOADED else False


def has_native_dual_rmsnorm_split() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_DUAL_RMSNORM_SPLIT if _NATIVE_LOADED else False


def has_native_quantize_grouped_fp8() -> bool:
    if _NATIVE_LOADED is None:
        _try_load_native()
    return _HAS_QUANTIZE_GROUPED_FP8 if _NATIVE_LOADED else False


def attn_dual_rmsnorm_split(
    qr_kv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM90a PDL dual RMSNorm splitting contiguous [T, q_dim + kv_dim] BF16 into (qr, kv)."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_ATTN_DUAL_RMSNORM_SPLIT is not None
        and qr_kv.is_cuda
        and qr_kv.dtype == torch.bfloat16
        and q_norm_weight.dtype == torch.bfloat16
        and kv_norm_weight.dtype == torch.bfloat16
    ):
        return _OP_ATTN_DUAL_RMSNORM_SPLIT(qr_kv, q_norm_weight, kv_norm_weight, rms_eps)
    q_rank = q_norm_weight.numel()
    qr, kv = qr_kv.split([q_rank, kv_norm_weight.numel()], dim=-1)
    return _rmsnorm_bf16(qr, q_norm_weight, rms_eps), _rmsnorm_bf16(
        kv, kv_norm_weight, rms_eps
    )


def quantize_grouped_bf16_to_fp8(
    grouped_x: torch.Tensor,
    block_k: int = 128,
    tma_aligned_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused block-scaled FP8 quantization of [T, G, D] BF16 for DeepGEMM grouped wo_a."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_QUANTIZE_GROUPED_FP8 is not None
        and grouped_x.is_cuda
        and grouped_x.dtype == torch.bfloat16
        and block_k in (32, 128)
    ):
        return _OP_QUANTIZE_GROUPED_FP8(grouped_x.contiguous(), int(block_k), bool(tma_aligned_scales))
    num_tokens, n_groups, dim = grouped_x.shape
    num_blocks = dim // block_k
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    xf = grouped_x.float().view(num_tokens, n_groups, num_blocks, block_k)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-10)
    scales = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    q = (xf / scales.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    q = q.reshape(num_tokens, n_groups, dim)
    tma_t = ((num_tokens + 3) // 4) * 4
    if tma_aligned_scales:
        packed_k = (num_blocks + 3) // 4
        ue8m0 = (scales.view(torch.int32) >> 23) & 0xFF
        pad_cols = packed_k * 4 - num_blocks
        if pad_cols > 0:
            ue8m0 = torch.cat(
                [ue8m0, torch.zeros((num_tokens, n_groups, pad_cols), dtype=torch.int32, device=grouped_x.device)],
                dim=-1,
            )
        ue8m0 = ue8m0.view(num_tokens, n_groups, packed_k, 4)
        shifts = torch.arange(4, dtype=torch.int32, device=grouped_x.device) * 8
        packed = (ue8m0 << shifts).sum(dim=-1, dtype=torch.int32)
        s_buf = torch.zeros((n_groups, packed_k, tma_t), dtype=torch.int32, device=grouped_x.device)
        s_buf[:, :, :num_tokens].copy_(packed.permute(1, 2, 0))
        return q, s_buf.permute(2, 0, 1)[:num_tokens]
    s_buf = torch.zeros((n_groups, num_blocks, tma_t), dtype=torch.float32, device=grouped_x.device)
    s_buf[:, :, :num_tokens].copy_(scales.permute(1, 2, 0))
    return q, s_buf.permute(2, 0, 1)[:num_tokens]


def attn_k5_small_t(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    act_blk128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused K5 projection (wq_a+wkv_a) + dual RMSNorm."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if _OP_ATTN_K5_SMALL_T is not None and hidden_states.is_cuda and weight.is_cuda:
        return _OP_ATTN_K5_SMALL_T(
            hidden_states,
            weight,
            weight_scale,
            q_norm_weight,
            kv_norm_weight,
            rms_eps,
            act_blk128,
        )
    w = _dequant_fp8_block_2d(weight, weight_scale)
    y = F.linear(hidden_states.float(), w)
    q_rank = q_norm_weight.numel()
    qr, kv = y.split([q_rank, kv_norm_weight.numel()], dim=-1)
    return _rmsnorm_bf16(qr, q_norm_weight, rms_eps), _rmsnorm_bf16(
        kv, kv_norm_weight, rms_eps
    )


def attn_wqb_small_t(
    qr: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    head_dim: int = 512,
    act_blk128: bool = False,
) -> torch.Tensor:
    """SM90a wq_b projection directly to [T, H_local, head_dim] BF16."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if _OP_ATTN_WQB_SMALL_T is not None and qr.is_cuda and weight.is_cuda:
        return _OP_ATTN_WQB_SMALL_T(qr, weight, weight_scale, head_dim, act_blk128)
    w = _dequant_fp8_block_2d(weight, weight_scale)
    y = F.linear(qr.float(), w).to(qr.dtype)
    return y.view(qr.shape[0], -1, head_dim)


def attn_wqb_rope(
    qr: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    head_dim: int = 512,
    nope_dim: int = 448,
    act_blk128: bool = False,
) -> torch.Tensor:
    """SM90a wq_b projection with fused GPT-J interleaved Q-RoPE."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_ATTN_WQB_ROPE is not None
        and qr.is_cuda
        and weight.is_cuda
        and positions.is_cuda
        and cos_sin_cache.is_cuda
    ):
        return _OP_ATTN_WQB_ROPE(
            qr, weight, weight_scale, positions, cos_sin_cache, head_dim, nope_dim, act_blk128
        )
    q = attn_wqb_small_t(qr, weight, weight_scale, head_dim=head_dim)
    return apply_rope_512(
        q,
        positions,
        cos_sin_cache,
        nope_dim=nope_dim,
        rope_dim=head_dim - nope_dim,
        inverse=False,
    )


def attn_wo_ab_small_t(
    attn_out: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_scale: torch.Tensor,
    wo_b_weight: torch.Tensor,
    wo_b_scale: torch.Tensor,
    *,
    out_fp32: bool = False,
    act_blk128: bool = False,
) -> torch.Tensor:
    """Chained grouped wo_a + wo_b output projection."""
    if _NATIVE_LOADED is None:
        _try_load_native()
    if (
        _OP_ATTN_WO_AB_SMALL_T is not None
        and attn_out.is_cuda
        and wo_a_weight.is_cuda
        and wo_b_weight.is_cuda
    ):
        return _OP_ATTN_WO_AB_SMALL_T(
            attn_out,
            wo_a_weight,
            wo_a_scale,
            wo_b_weight,
            wo_b_scale,
            out_fp32,
            act_blk128,
        )
    if attn_out.stride() == (0, 0, 0):
        raise ValueError("zero-stride MLA output requires native WO projection")
    num_tokens = attn_out.shape[0]
    g = wo_a_weight.shape[0] if wo_a_weight.ndim == 3 else (wo_b_weight.shape[1] // 1024)
    wo_a_2d = wo_a_weight.reshape(-1, wo_a_weight.shape[-1])
    wo_a_s2d = wo_a_scale.reshape(-1, wo_a_scale.shape[-1])
    wa = _dequant_fp8_block_2d(wo_a_2d, wo_a_s2d).view(g, -1, wo_a_weight.shape[-1])
    wb = _dequant_fp8_block_2d(wo_b_weight, wo_b_scale)
    gx = attn_out.float().reshape(num_tokens, g, -1)
    z = torch.bmm(gx.transpose(0, 1), wa.transpose(1, 2)).transpose(0, 1).reshape(num_tokens, -1)
    y = F.linear(z, wb)
    return y.to(torch.float32 if out_fp32 else attn_out.dtype)
