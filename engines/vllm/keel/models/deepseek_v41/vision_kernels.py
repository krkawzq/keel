# SPDX-License-Identifier: Apache-2.0
"""Triton kernels and tensor helpers for packed DeepSeek V4.1 vision batches.

The ViT and Aligner use BF16 by default. Optional row-wise FP8 quantization
shares the same patch, RoPE and embedding layouts.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _libdevice

    _HAS_TRITON = True
    _TRITON_FP8_DTYPE = getattr(tl, "float8e4nv", None)
except Exception:  # pragma: no cover - CPU-only / non-triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _libdevice = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _TRITON_FP8_DTYPE = None


_FP8_MAX: float = 448.0


def has_triton_vision_kernels() -> bool:
    return _HAS_TRITON


def has_fp8_vision_support(device: torch.device | None = None) -> bool:
    if not _HAS_TRITON or _TRITON_FP8_DTYPE is None or not torch.cuda.is_available():
        return False
    try:
        idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 9 and hasattr(torch, "_scaled_mm")
    except Exception:
        return False


if _HAS_TRITON:

    @triton.jit
    def _rgb8_batch_to_patches_kernel(
        rgb_ptr,
        out_ptr,
        byte_offsets_ptr,
        patch_offsets_ptr,
        n_vit_h_ptr,
        n_vit_w_ptr,
        PATCH_SIZE: tl.constexpr,
        PP: tl.constexpr,
        BLOCK_PP: tl.constexpr,
        OUT_COLS: tl.constexpr,
        PAD_COLS: tl.constexpr,
        BLOCK_PAD: tl.constexpr,
    ):
        local_patch = tl.program_id(0)
        img_id = tl.program_id(1)

        nh = tl.load(n_vit_h_ptr + img_id)
        nw = tl.load(n_vit_w_ptr + img_id)
        if local_patch >= nh * nw:
            return

        byte_off = tl.load(byte_offsets_ptr + img_id).to(tl.int64)
        patch_off = tl.load(patch_offsets_ptr + img_id).to(tl.int64)

        ph = local_patch // nw
        pw = local_patch % nw
        img_w = nw * PATCH_SIZE

        offs = tl.arange(0, BLOCK_PP)
        mask = offs < PP
        dy = offs // PATCH_SIZE
        dx = offs % PATCH_SIZE
        y = ph * PATCH_SIZE + dy
        x = pw * PATCH_SIZE + dx

        pix_base = byte_off + ((y * img_w + x).to(tl.int64)) * 3
        r = tl.load(rgb_ptr + pix_base + 0, mask=mask, other=0).to(tl.float32)
        g = tl.load(rgb_ptr + pix_base + 1, mask=mask, other=0).to(tl.float32)
        b = tl.load(rgb_ptr + pix_base + 2, mask=mask, other=0).to(tl.float32)

        scale: tl.constexpr = 2.0 / 255.0
        r_bf16 = (_libdevice.mul_rn(r, scale) - 1.0).to(tl.bfloat16)
        g_bf16 = (_libdevice.mul_rn(g, scale) - 1.0).to(tl.bfloat16)
        b_bf16 = (_libdevice.mul_rn(b, scale) - 1.0).to(tl.bfloat16)

        out_row = (patch_off + local_patch.to(tl.int64)) * OUT_COLS
        tl.store(out_ptr + out_row + 0 * PP + offs, r_bf16, mask=mask)
        tl.store(out_ptr + out_row + 1 * PP + offs, g_bf16, mask=mask)
        tl.store(out_ptr + out_row + 2 * PP + offs, b_bf16, mask=mask)

        if PAD_COLS > 0:
            p_offs = tl.arange(0, BLOCK_PAD)
            p_mask = p_offs < PAD_COLS
            tl.store(
                out_ptr + out_row + 3 * PP + p_offs,
                tl.zeros((BLOCK_PAD,), dtype=tl.bfloat16),
                mask=p_mask,
            )

    @triton.jit
    def _build_packed_rope_kernel(
        inv_freq_ptr,
        cos_ptr,
        sin_ptr,
        patch_offsets_ptr,
        n_vit_h_ptr,
        n_vit_w_ptr,
        ROPE_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        local_patch = tl.program_id(0)
        img_id = tl.program_id(1)

        nh = tl.load(n_vit_h_ptr + img_id)
        nw = tl.load(n_vit_w_ptr + img_id)
        if local_patch >= nh * nw:
            return

        patch_off = tl.load(patch_offsets_ptr + img_id).to(tl.int64)
        ph = (local_patch // nw).to(tl.float32)
        pw = (local_patch % nw).to(tl.float32)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_DIM
        inv_f = tl.load(inv_freq_ptr + offs, mask=mask, other=0.0)

        fh = (ph * inv_f).to(tl.float64)
        fw = (pw * inv_f).to(tl.float64)
        out_base = (patch_off + local_patch.to(tl.int64)) * ROPE_DIM
        tl.store(cos_ptr + out_base + offs, _libdevice.cos(fh).to(tl.float32), mask=mask)
        tl.store(cos_ptr + out_base + HALF_DIM + offs, _libdevice.cos(fw).to(tl.float32), mask=mask)
        tl.store(sin_ptr + out_base + offs, _libdevice.sin(fh).to(tl.float32), mask=mask)
        tl.store(sin_ptr + out_base + HALF_DIM + offs, _libdevice.sin(fw).to(tl.float32), mask=mask)

    @triton.jit
    def _rmsnorm_bf16_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / D)
        rstd = _libdevice.rsqrt(var + tl.full((), eps, tl.float32))
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (_libdevice.mul_rn(w, _libdevice.mul_rn(x, rstd))).to(tl.bfloat16)
        tl.store(out_ptr + row * D + offs, y, mask=mask)

    @triton.jit
    def _fused_add_rmsnorm_bf16_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        out_ptr,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        r = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + base, mask=mask, other=0.0).to(tl.float32)
        # Round residual sum to BF16 to preserve exact BF16 residual stream parity.
        s_bf16 = (r + d).to(tl.bfloat16)
        tl.store(res_ptr + base, s_bf16, mask=mask)
        x = s_bf16.to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / D)
        rstd = _libdevice.rsqrt(var + tl.full((), eps, tl.float32))
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (_libdevice.mul_rn(w, _libdevice.mul_rn(x, rstd))).to(tl.bfloat16)
        tl.store(out_ptr + base, y, mask=mask)

    @triton.jit
    def _rmsnorm_fp8_quant_kernel(
        x_ptr,
        w_ptr,
        out_fp8_ptr,
        scale_ptr,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / D)
        rstd = _libdevice.rsqrt(var + tl.full((), eps, tl.float32))
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = w * (x * rstd)
        amax = tl.max(tl.abs(tl.where(mask, y, 0.0)), axis=0)
        scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        y_q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + row * D + offs, y_q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _fused_add_rmsnorm_fp8_quant_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        out_fp8_ptr,
        scale_ptr,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        r = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + base, mask=mask, other=0.0).to(tl.float32)
        s_bf16 = (r + d).to(tl.bfloat16)
        tl.store(res_ptr + base, s_bf16, mask=mask)
        x = s_bf16.to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / D)
        rstd = _libdevice.rsqrt(var + tl.full((), eps, tl.float32))
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = w * (x * rstd)
        amax = tl.max(tl.abs(tl.where(mask, y, 0.0)), axis=0)
        scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        y_q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + base, y_q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _fused_qkv_rope_inplace_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        N_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_QK_HEADS: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, BLOCK_QK_HEADS)
        d_offs = tl.arange(0, BLOCK_HALF)
        h_mask = h_offs < (2 * N_HEADS)
        d_mask = d_offs < HALF_DIM
        mask = h_mask[:, None] & d_mask[None, :]

        cs_base = row * HALF_DIM + d_offs
        c = tl.load(cos_ptr + cs_base, mask=d_mask, other=1.0)[None, :]
        s = tl.load(sin_ptr + cs_base, mask=d_mask, other=0.0)[None, :]

        # Packed QKV layout: [N, 3, N_HEADS, HEAD_DIM]; first 2*N_HEADS slices are Q and K.
        row_base = row * (3 * N_HEADS * HEAD_DIM)
        head_bases = row_base + h_offs[:, None].to(tl.int64) * HEAD_DIM
        p1 = head_bases + d_offs[None, :]
        p2 = head_bases + HALF_DIM + d_offs[None, :]

        x1 = tl.load(qkv_ptr + p1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(qkv_ptr + p2, mask=mask, other=0.0).to(tl.float32)

        o1 = (_libdevice.mul_rn(x1, c) - _libdevice.mul_rn(x2, s)).to(tl.bfloat16)
        o2 = (_libdevice.mul_rn(x2, c) + _libdevice.mul_rn(x1, s)).to(tl.bfloat16)

        tl.store(qkv_ptr + p1, o1, mask=mask)
        tl.store(qkv_ptr + p2, o2, mask=mask)

    @triton.jit
    def _fused_silu_and_mul_bf16_kernel(
        gate_up_ptr,
        out_ptr,
        INTER_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d_offs < INTER_DIM

        in_base = row * (2 * INTER_DIM) + d_offs
        g = tl.load(gate_up_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + in_base + INTER_DIM, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
        tl.store(out_ptr + row * INTER_DIM + d_offs, y, mask=mask)

    @triton.jit
    def _gelu_bf16_inplace_kernel(
        x_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Zero-allocation exact GELU (FP32 erf) in-place on contiguous BF16 tensor."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_sqrt2: tl.constexpr = 0.7071067811865476
        y = (0.5 * x * (1.0 + _libdevice.erf(x * inv_sqrt2))).to(tl.bfloat16)
        tl.store(x_ptr + offs, y, mask=mask)

    @triton.jit
    def _fused_silu_and_mul_fp8_quant_kernel(
        gate_up_ptr,
        out_fp8_ptr,
        scale_ptr,
        INTER_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass register-resident SwiGLU + dynamic per-row FP8 E4M3 quantization."""
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        mask = d_offs < INTER_DIM
        in_base = row * (2 * INTER_DIM) + d_offs
        g = tl.load(gate_up_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + in_base + INTER_DIM, mask=mask, other=0.0).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        amax = tl.max(tl.abs(tl.where(mask, y, 0.0)), axis=0)
        scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        y_q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + row * INTER_DIM + d_offs, y_q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _dynamic_per_token_fp8_quant_1pass_kernel(
        x_ptr,
        out_fp8_ptr,
        scale_ptr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        base = row * K + offs
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(tl.where(mask, x, 0.0)), axis=0)
        scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        x_q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + base, x_q, mask=mask)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _dynamic_per_token_fp8_quant_2pass_kernel(
        x_ptr,
        out_fp8_ptr,
        scale_ptr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        APPLY_GELU: tl.constexpr,
    ):
        """Two-pass tiled per-row dynamic FP8 quantization (for large K like 5120 / 9216)."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * K
        amax = tl.full((), 0.0, tl.float32)
        inv_sqrt2: tl.constexpr = 0.7071067811865476
        for start in tl.static_range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            if APPLY_GELU:
                x = 0.5 * x * (1.0 + _libdevice.erf(x * inv_sqrt2))
            tile_max = tl.max(tl.abs(tl.where(mask, x, 0.0)), axis=0)
            amax = tl.maximum(amax, tile_max)
        scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in tl.static_range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            if APPLY_GELU:
                x = 0.5 * x * (1.0 + _libdevice.erf(x * inv_sqrt2))
            x_q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + row_base + offs, x_q, mask=mask)

    @triton.jit
    def _fused_spatial_merge_packed_kernel(
        x_ptr,
        out_ptr,
        n_vit_h_ptr,
        n_vit_w_ptr,
        vit_off_ptr,
        align_off_ptr,
        D: tl.constexpr,
        R: tl.constexpr,
        R2: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        local_tok = tl.program_id(0)
        img_id = tl.program_id(1)
        d_blk = tl.program_id(2)

        nh = tl.load(n_vit_h_ptr + img_id)
        nw = tl.load(n_vit_w_ptr + img_id)
        rows = (nh + R - 1) // R
        cols = (nw + R - 1) // R
        if local_tok >= rows * cols:
            return

        vit_off = tl.load(vit_off_ptr + img_id).to(tl.int64)
        align_off = tl.load(align_off_ptr + img_id).to(tl.int64)

        bi = local_tok // cols
        bj = local_tok % cols
        out_row_base = (align_off + local_tok.to(tl.int64)) * (D * R2)

        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        dst_col_base = d_offs * R2

        for di in tl.static_range(R):
            hi = bi * R + di
            hi_ok = hi < nh
            for dj in tl.static_range(R):
                wj = bj * R + dj
                valid = hi_ok & (wj < nw)
                src_row = vit_off + (hi * nw + wj).to(tl.int64)
                val = tl.load(
                    x_ptr + src_row * D + d_offs,
                    mask=d_mask & valid,
                    other=0.0,
                )
                k = di * R + dj
                tl.store(
                    out_ptr + out_row_base + dst_col_base + k,
                    val,
                    mask=d_mask,
                )

    @triton.jit
    def _fused_format_images_packed_kernel(
        aligned_ptr,
        img_start_ptr,
        img_newline_ptr,
        img_end_ptr,
        out_ptrs_ptr,
        align_off_ptr,
        grid_h_ptr,
        grid_w_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        img_id = tl.program_id(1)
        h_blk = tl.program_id(2)

        gh = tl.load(grid_h_ptr + img_id)
        gw = tl.load(grid_w_ptr + img_id)
        total_toks = gh * (gw + 1) + 2
        if tok_idx >= total_toks:
            return

        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H

        if tok_idx == 0:
            val = tl.load(img_start_ptr + h_offs, mask=h_mask, other=0.0)
        elif tok_idx == total_toks - 1:
            val = tl.load(img_end_ptr + h_offs, mask=h_mask, other=0.0)
        else:
            body = tok_idx - 1
            stride_w = gw + 1
            col = body % stride_w
            if col == gw:
                val = tl.load(img_newline_ptr + h_offs, mask=h_mask, other=0.0)
            else:
                row = body // stride_w
                align_off = tl.load(align_off_ptr + img_id).to(tl.int64)
                src_row = align_off + (row * gw + col).to(tl.int64)
                val = tl.load(aligned_ptr + src_row * H + h_offs, mask=h_mask, other=0.0)

        out_ptr_i64 = tl.load(out_ptrs_ptr + img_id)
        dst_ptr = out_ptr_i64.to(tl.pointer_type(tl.bfloat16))
        tl.store(dst_ptr + tok_idx.to(tl.int64) * H + h_offs, val, mask=h_mask)

    @triton.jit
    def _fused_scatter_rows_kernel(
        dst_ptr,
        meta_i64_ptr,
        num_spans,
        dst_row_stride,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        local_row = tl.program_id(0)
        span_id = tl.program_id(1)
        h_blk = tl.program_id(2)

        slen = tl.load(meta_i64_ptr + 2 * num_spans + span_id).to(tl.int32)
        if local_row >= slen:
            return

        src_ptr = tl.load(meta_i64_ptr + span_id).to(tl.pointer_type(tl.bfloat16))
        dst_row = tl.load(meta_i64_ptr + num_spans + span_id)

        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        val = tl.load(src_ptr + local_row.to(tl.int64) * H + h_offs, mask=h_mask, other=0.0)
        dst_off = (dst_row + local_row.to(tl.int64)) * dst_row_stride + h_offs
        tl.store(dst_ptr + dst_off, val, mask=h_mask)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

# The RoPE cache and graph workspaces share the same upper patch limit.
_DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (
    256,
    512,
    768,
    1024,
    1408,
    2048,
    3072,
    4224,
    5632,
    7168,
    8320,
    9216,
    11264,
)

_INV_FREQ_CACHE: dict[tuple[int, float, torch.device], torch.Tensor] = {}
_ROPE_GPU_CACHE: OrderedDict[
    tuple[int, int, int, float, torch.device], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_PACKED_ROPE_GPU_CACHE: OrderedDict[
    tuple[tuple[tuple[int, int], ...], int, float, torch.device],
    tuple[torch.Tensor, torch.Tensor],
] = OrderedDict()


def get_single_rope_gpu(
    n_h: int,
    n_w: int,
    rope_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return GPU-cached bit-exact 2D RoPE ``(cos, sin)`` of shape ``[n_h*n_w, rope_dim]`` float32."""
    key = (n_h, n_w, rope_dim, float(rope_theta), device)
    cached = _ROPE_GPU_CACHE.get(key)
    if cached is not None:
        _ROPE_GPU_CACHE.move_to_end(key)
        return cached
    from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin

    with torch.inference_mode(False), torch.no_grad():
        cos_cpu, sin_cpu = get_vision_cos_sin(n_h, n_w, rope_dim, rope_theta)
        cos_gpu = cos_cpu.squeeze(1).to(device=device, non_blocking=True).contiguous()
        sin_gpu = sin_cpu.squeeze(1).to(device=device, non_blocking=True).contiguous()
    if n_h * n_w > _DEFAULT_GRAPH_BUCKETS[-1]:
        return cos_gpu, sin_gpu
    if len(_ROPE_GPU_CACHE) >= 64:
        _ROPE_GPU_CACHE.popitem(last=False)
    _ROPE_GPU_CACHE[key] = (cos_gpu, sin_gpu)
    return cos_gpu, sin_gpu


def get_packed_rope_gpu(
    grids: list[tuple[int, int]],
    *,
    rope_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble exact packed 2D RoPE ``(cos, sin)`` on GPU with batch-geometry LRU caching."""
    if not grids:
        empty = torch.empty((0, rope_dim), dtype=torch.float32, device=device)
        return empty, empty
    if len(grids) == 1:
        nh, nw = grids[0]
        return get_single_rope_gpu(nh, nw, rope_dim, rope_theta, device)
    batch_key = (tuple(grids), rope_dim, float(rope_theta), device)
    cached = _PACKED_ROPE_GPU_CACHE.get(batch_key)
    if cached is not None:
        _PACKED_ROPE_GPU_CACHE.move_to_end(batch_key)
        return cached
    cos_list: list[torch.Tensor] = []
    sin_list: list[torch.Tensor] = []
    for nh, nw in grids:
        c, s = get_single_rope_gpu(nh, nw, rope_dim, rope_theta, device)
        cos_list.append(c)
        sin_list.append(s)
    with torch.inference_mode(False), torch.no_grad():
        packed = (torch.cat(cos_list, dim=0), torch.cat(sin_list, dim=0))
    # Keep only graph-sized entries. A single large eager batch can otherwise
    # pin a full extra pair of FP32 tables for every distinct batch layout.
    if packed[0].shape[0] > _DEFAULT_GRAPH_BUCKETS[-1]:
        return packed
    if len(_PACKED_ROPE_GPU_CACHE) >= 24:
        _PACKED_ROPE_GPU_CACHE.popitem(last=False)
    _PACKED_ROPE_GPU_CACHE[batch_key] = packed
    return packed


def rgb8_batch_to_patches_bf16(
    rgb_flat_gpu: torch.Tensor,
    byte_offsets: torch.Tensor,
    patch_offsets: torch.Tensor,
    n_vit_h: torch.Tensor,
    n_vit_w: torch.Tensor,
    *,
    total_patches: int,
    max_patches_per_img: int,
    patch_size: int,
    out_cols: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert packed 1D uint8 RGB8 images on GPU directly into ``[total_patches, out_cols]`` BF16.

    When ``out_cols > 3 * patch_size^2`` (e.g. ``608`` for ``patch_size=14``), trailing columns
    are zero-filled in the same kernel so ``patch_embed`` hits SM90 WGMMA instead of SM80 fallback.
    """
    pp = patch_size * patch_size
    base_cols = 3 * pp
    cols = base_cols if out_cols is None else int(out_cols)
    if cols < base_cols:
        raise ValueError(f"out_cols ({cols}) < 3*patch_size^2 ({base_cols})")
    pad_cols = cols - base_cols
    if out is None:
        out = torch.empty((total_patches, cols), dtype=torch.bfloat16, device=rgb_flat_gpu.device)
    if total_patches == 0:
        return out
    n_imgs = byte_offsets.shape[0]
    block_pp = triton.next_power_of_2(pp)
    block_pad = triton.next_power_of_2(pad_cols) if pad_cols > 0 else 16
    grid = (max_patches_per_img, n_imgs)
    _rgb8_batch_to_patches_kernel[grid](
        rgb_flat_gpu,
        out,
        byte_offsets,
        patch_offsets,
        n_vit_h,
        n_vit_w,
        PATCH_SIZE=patch_size,
        PP=pp,
        BLOCK_PP=block_pp,
        OUT_COLS=cols,
        PAD_COLS=pad_cols,
        BLOCK_PAD=block_pad,
        num_warps=4,
    )
    return out


def build_packed_rope_gpu(
    patch_offsets: torch.Tensor,
    n_vit_h: torch.Tensor,
    n_vit_w: torch.Tensor,
    *,
    total_patches: int,
    max_patches_per_img: int,
    rope_dim: int,
    rope_theta: float,
    cos_out: torch.Tensor | None = None,
    sin_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate packed 2D RoPE ``(cos, sin)`` ``[total_patches, rope_dim]`` float32 on GPU."""
    device = patch_offsets.device
    if cos_out is None:
        cos_out = torch.empty((total_patches, rope_dim), dtype=torch.float32, device=device)
    if sin_out is None:
        sin_out = torch.empty((total_patches, rope_dim), dtype=torch.float32, device=device)
    if total_patches == 0:
        return cos_out, sin_out
    inv_freq = _INV_FREQ_CACHE.get((rope_dim, float(rope_theta), device))
    if inv_freq is None:
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
        )
        _INV_FREQ_CACHE[(rope_dim, float(rope_theta), device)] = inv_freq
    half_dim = rope_dim // 2
    n_imgs = patch_offsets.shape[0]
    grid = (max_patches_per_img, n_imgs)
    _build_packed_rope_kernel[grid](
        inv_freq,
        cos_out,
        sin_out,
        patch_offsets,
        n_vit_h,
        n_vit_w,
        ROPE_DIM=rope_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=triton.next_power_of_2(half_dim),
        num_warps=2,
    )
    return cos_out, sin_out


def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    n, d = x.shape
    if out is None:
        out = torch.empty_like(x)
    if n == 0:
        return out
    block_d = triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 2048 else 4
    _rmsnorm_bf16_kernel[(n,)](
        x,
        weight,
        out,
        eps,
        D=d,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def fused_add_rmsnorm_bf16(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``residual += delta`` (BF16) followed by FP32 RMSNorm -> ``out`` (BF16)."""
    n, d = residual.shape
    if out is None:
        out = torch.empty_like(residual)
    if n == 0:
        return out
    block_d = triton.next_power_of_2(d)
    num_warps = 8 if block_d >= 2048 else 4
    _fused_add_rmsnorm_bf16_kernel[(n,)](
        residual,
        delta,
        weight,
        out,
        eps,
        D=d,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def rmsnorm_fp8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 RMSNorm + per-row dynamic FP8 E4M3 quantization."""
    n, d = x.shape
    if out_fp8 is None:
        out_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=x.device)
    if out_scale is None:
        out_scale = torch.empty((n, 1), dtype=torch.float32, device=x.device)
    if n == 0:
        return out_fp8, out_scale
    block_d = triton.next_power_of_2(d)
    _rmsnorm_fp8_quant_kernel[(n,)](
        x,
        weight,
        out_fp8,
        out_scale,
        eps,
        D=d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_fp8, out_scale


def fused_add_rmsnorm_fp8_quant(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused in-place BF16 ``residual += delta`` + FP32 RMSNorm + per-row FP8 E4M3 quant."""
    n, d = residual.shape
    if out_fp8 is None:
        out_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=residual.device)
    if out_scale is None:
        out_scale = torch.empty((n, 1), dtype=torch.float32, device=residual.device)
    if n == 0:
        return out_fp8, out_scale
    block_d = triton.next_power_of_2(d)
    _fused_add_rmsnorm_fp8_quant_kernel[(n,)](
        residual,
        delta,
        weight,
        out_fp8,
        out_scale,
        eps,
        D=d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_fp8, out_scale


def fused_qkv_rope_inplace(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    n_heads: int,
    head_dim: int,
) -> None:
    """Apply 2D RoPE in-place to Q and K inside contiguous ``qkv [N, 3*n_heads*head_dim]``."""
    n = qkv.shape[0]
    if n == 0:
        return
    half_dim = head_dim // 2
    if not qkv.is_contiguous():
        raise ValueError("qkv must be contiguous for fused_qkv_rope_inplace")
    if cos.shape[1] != half_dim or sin.shape[1] != half_dim:
        raise ValueError(
            f"cos/sin width ({cos.shape[1]}, {sin.shape[1]}) != head_dim//2 ({half_dim})"
        )
    _fused_qkv_rope_inplace_kernel[(n,)](
        qkv,
        cos,
        sin,
        N_HEADS=n_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BLOCK_QK_HEADS=triton.next_power_of_2(2 * n_heads),
        BLOCK_HALF=triton.next_power_of_2(half_dim),
        num_warps=4,
    )


def gelu_bf16_inplace(x: torch.Tensor) -> torch.Tensor:
    """Apply exact FP32-erf GELU in-place on a contiguous BF16 tensor (zero allocation)."""
    n_elem = x.numel()
    if n_elem == 0:
        return x
    if not x.is_contiguous() or x.dtype != torch.bfloat16 or not x.is_cuda or not _HAS_TRITON:
        x.copy_(F.gelu(x.float()).to(x.dtype))
        return x
    block = 1024
    grid = (triton.cdiv(n_elem, block),)
    _gelu_bf16_inplace_kernel[grid](
        x,
        n_elem,
        BLOCK_SIZE=block,
        num_warps=4,
    )
    return x


def fused_silu_and_mul_bf16(
    gate_up: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    n, two_inter = gate_up.shape
    inter = two_inter // 2
    if out is None:
        out = torch.empty((n, inter), dtype=gate_up.dtype, device=gate_up.device)
    if n == 0:
        return out
    # Single-CTA-per-row is memory-bandwidth-bound for inter=2816 (BLOCK_D=4096).
    if inter <= 4096:
        block_d = triton.next_power_of_2(inter)
        num_warps = 16 if block_d >= 4096 else (8 if block_d >= 2048 else 4)
        grid = (n, 1)
    else:
        block_d = 1024
        num_warps = 8
        grid = (n, triton.cdiv(inter, block_d))
    _fused_silu_and_mul_bf16_kernel[grid](
        gate_up,
        out,
        INTER_DIM=inter,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def fused_silu_and_mul_fp8_quant(
    gate_up: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused SwiGLU + dynamic per-row FP8 E4M3 quantization."""
    n, two_inter = gate_up.shape
    inter = two_inter // 2
    if out_fp8 is None:
        out_fp8 = torch.empty((n, inter), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if out_scale is None:
        out_scale = torch.empty((n, 1), dtype=torch.float32, device=gate_up.device)
    if n == 0:
        return out_fp8, out_scale
    block_d = triton.next_power_of_2(inter)
    num_warps = 16 if block_d >= 4096 else (8 if block_d >= 2048 else 4)
    _fused_silu_and_mul_fp8_quant_kernel[(n,)](
        gate_up,
        out_fp8,
        out_scale,
        INTER_DIM=inter,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out_fp8, out_scale


def dynamic_per_token_fp8_quant(
    x: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    apply_gelu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row FP8 E4M3 quantization (with optional fused exact GELU)."""
    n, k = x.shape
    if out_fp8 is None:
        out_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=x.device)
    if out_scale is None:
        out_scale = torch.empty((n, 1), dtype=torch.float32, device=x.device)
    if n == 0:
        return out_fp8, out_scale
    if not apply_gelu and k <= 2048:
        block_k = triton.next_power_of_2(k)
        _dynamic_per_token_fp8_quant_1pass_kernel[(n,)](
            x,
            out_fp8,
            out_scale,
            K=k,
            BLOCK_K=block_k,
            num_warps=4,
        )
    else:
        block_k = 1024 if k >= 1024 else triton.next_power_of_2(k)
        _dynamic_per_token_fp8_quant_2pass_kernel[(n,)](
            x,
            out_fp8,
            out_scale,
            K=k,
            BLOCK_K=block_k,
            APPLY_GELU=apply_gelu,
            num_warps=4,
        )
    return out_fp8, out_scale


def fused_spatial_merge_packed(
    x: torch.Tensor,
    n_vit_h: torch.Tensor,
    n_vit_w: torch.Tensor,
    vit_offsets: torch.Tensor,
    align_offsets: torch.Tensor,
    *,
    total_align_tokens: int,
    max_align_tokens_per_img: int,
    downsample_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather + zero-pad + channel-major transpose ``r x r`` patches for all packed images."""
    d = x.shape[1]
    r = downsample_ratio
    r2 = r * r
    if out is None:
        out = torch.empty((total_align_tokens, d * r2), dtype=x.dtype, device=x.device)
    if total_align_tokens == 0:
        return out
    n_imgs = n_vit_h.shape[0]
    block_d = 128
    grid = (max_align_tokens_per_img, n_imgs, triton.cdiv(d, block_d))
    _fused_spatial_merge_packed_kernel[grid](
        x,
        out,
        n_vit_h,
        n_vit_w,
        vit_offsets,
        align_offsets,
        D=d,
        R=r,
        R2=r2,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def fused_format_images_packed(
    aligned: torch.Tensor,
    image_start: torch.Tensor,
    image_newline: torch.Tensor,
    image_end: torch.Tensor,
    outputs: list[torch.Tensor],
    align_offsets: torch.Tensor,
    grid_h: torch.Tensor,
    grid_w: torch.Tensor,
    *,
    max_total_tokens_per_img: int,
    out_ptrs: torch.Tensor | None = None,
) -> None:
    """Assemble ``[START] + ([IMG]*gw + [NEWLINE])*gh + [END]`` for all images in one launch."""
    n_imgs = len(outputs)
    if n_imgs == 0:
        return
    h = aligned.shape[1]
    if out_ptrs is None:
        out_ptrs = torch.tensor(
            [t.data_ptr() for t in outputs], dtype=torch.int64, device=aligned.device
        )
    block_h = 1024
    grid = (max_total_tokens_per_img, n_imgs, triton.cdiv(h, block_h))
    _fused_format_images_packed_kernel[grid](
        aligned,
        image_start,
        image_newline,
        image_end,
        out_ptrs,
        align_offsets,
        grid_h,
        grid_w,
        H=h,
        BLOCK_H=block_h,
        num_warps=4,
    )


def fused_scatter_rows(
    dst: torch.Tensor,
    src_ptrs_cpu: list[int],
    dst_rows_cpu: list[int],
    span_lens_cpu: list[int],
    max_span_len: int,
    *,
    meta_i64_gpu: torch.Tensor | None = None,
) -> None:
    """Scatter multiple contiguous ``[L_i, H]`` BF16 spans into ``dst`` in one Triton launch."""
    n_spans = len(src_ptrs_cpu)
    if n_spans == 0 or max_span_len == 0:
        return
    h = dst.shape[1]
    device = dst.device
    if meta_i64_gpu is None:
        meta_i64_gpu = torch.tensor(
            src_ptrs_cpu + dst_rows_cpu + span_lens_cpu, dtype=torch.int64, device=device
        )
    block_h = 1024
    grid = (max_span_len, n_spans, triton.cdiv(h, block_h))
    _fused_scatter_rows_kernel[grid](
        dst,
        meta_i64_gpu,
        n_spans,
        dst.stride(0),
        H=h,
        BLOCK_H=block_h,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# Fast packed ViT + Aligner executor (zero-alloc workspace + CUDA Graphs + FP8)
# ---------------------------------------------------------------------------


def _linear_bf16_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    if bias is not None:
        return torch.addmm(bias, x, weight.T, out=out)
    return torch.mm(x, weight.T, out=out)


def _linear_layer_bf16(
    x: torch.Tensor,
    layer: Any,
    *,
    use_direct_linear: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if use_direct_linear:
        bias = getattr(layer, "bias", None)
        if out is not None:
            return _linear_bf16_out(x, layer.weight, bias, out)
        return F.linear(x, layer.weight, bias)
    res = layer(x)
    return res[0] if isinstance(res, tuple) else res


def _quantize_weight_per_channel_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[N, K]`` BF16 weight -> col-major ``[K, N]`` FP8 E4M3 + ``[1, N]`` FP32 scale."""
    amax = weight.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax * (1.0 / _FP8_MAX)  # [N, 1]
    w_f8 = (weight.float() / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    # w_f8 is [N, K] row-major, so w_f8.T is [K, N] column-major as required by torch._scaled_mm.
    return w_f8.T, scale.T.contiguous()


if TYPE_CHECKING:
    from .vision_runner import FastDeepSeekV41VisionRunner as FastDeepSeekV41VisionRunner


def __getattr__(name: str) -> Any:
    # Resolve the re-export lazily because vision_runner imports this module.
    if name == "FastDeepSeekV41VisionRunner":
        from .vision_runner import FastDeepSeekV41VisionRunner

        return FastDeepSeekV41VisionRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
