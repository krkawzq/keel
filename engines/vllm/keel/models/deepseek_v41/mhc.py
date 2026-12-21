# SPDX-License-Identifier: Apache-2.0
"""Hyper-connection (mHC) junction layer for Keel DeepSeek V4.1.

Wraps vLLM's TileLang/Triton mHC kernels behind a thin per-layer class so that
future custom SM90 oneshot/Lamport mHC junctions can drop in without touching the
decoder layer control flow.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_post_tilelang,
    mhc_pre_delayed_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.models.deepseek_v41.nvidia.ops.mhc import (
    hc_expand,
    mhc_shifted_post_pre,
)

from . import ops


def _get_mhc_op(name: str):
    if not ops.has_native_ops():
        return None
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    return getattr(ns, name, None) if ns is not None else None


def has_native_mhc_expand_pre_tp_step() -> bool:
    return torch.cuda.is_available() and _get_mhc_op("mhc_expand_pre_tp_step") is not None


def has_native_mhc_junction_tp_step_combine() -> bool:
    return (
        torch.cuda.is_available()
        and _get_mhc_op("mhc_junction_tp_step_combine") is not None
    )


def has_native_mhc_final_collapse_tp_step_combine() -> bool:
    return (
        torch.cuda.is_available()
        and _get_mhc_op("mhc_final_collapse_tp_step_combine") is not None
    )


def has_native_mhc_defer_mixes() -> bool:
    return (
        torch.cuda.is_available()
        and _get_mhc_op("mhc_launch_deferred_mixes") is not None
    )


def has_native_mhc_tbo_controls() -> bool:
    return (
        torch.cuda.is_available()
        and _get_mhc_op("mhc_set_tbo_sm_budget") is not None
        and _get_mhc_op("mhc_set_mixes_slot") is not None
        and _get_mhc_op("mhc_sync_all_mixes") is not None
    )


def mhc_set_tbo_sm_budget(reserve_sms: int, comm_ctas: int) -> None:
    op = _get_mhc_op("mhc_set_tbo_sm_budget")
    if op is not None:
        op(int(reserve_sms), int(comm_ctas))


def mhc_set_mixes_slot(slot: int) -> None:
    op = _get_mhc_op("mhc_set_mixes_slot")
    if op is not None:
        op(int(slot))


def mhc_sync_all_mixes() -> None:
    op = _get_mhc_op("mhc_sync_all_mixes")
    if op is not None:
        op()
    else:
        ops.mhc_sync_mixes()


def has_native_mhc_tp_norm_only() -> bool:
    if not torch.cuda.is_available():
        return False
    op = _get_mhc_op("mhc_junction_tp_step")
    if op is None:
        return False
    try:
        overload = getattr(op, "default", op)
        schema = overload._schema  # type: ignore[attr-defined]
        return any(arg.name == "norm_only" for arg in schema.arguments)
    except Exception:
        return False


def has_native_mhc_tp_reduced_y() -> bool:
    if not torch.cuda.is_available():
        return False
    op = _get_mhc_op("mhc_junction_tp_step_combine")
    if op is None:
        return False
    try:
        overload = getattr(op, "default", op)
        schema = overload._schema  # type: ignore[attr-defined]
        return any(arg.name == "reduced_y_out" for arg in schema.arguments)
    except Exception:
        return False


def has_native_mhc_fp8_epilogue() -> bool:
    if not torch.cuda.is_available():
        return False
    op = _get_mhc_op("mhc_junction_tp_step")
    if op is None:
        return False
    try:
        overload = getattr(op, "default", op)
        schema = overload._schema  # type: ignore[attr-defined]
        return any(arg.name == "fp8_out" for arg in schema.arguments)
    except Exception:
        return False


def has_native_mhc_fp8_tok_epilogue() -> bool:
    if not torch.cuda.is_available():
        return False
    op = _get_mhc_op("mhc_junction_tp_step")
    if op is None:
        return False
    try:
        overload = getattr(op, "default", op)
        schema = overload._schema  # type: ignore[attr-defined]
        return any(arg.name == "fp8_tok_out" for arg in schema.arguments)
    except Exception:
        return False


def has_native_mhc_attn_k5_from_fp8() -> bool:
    return torch.cuda.is_available() and _get_mhc_op("mhc_attn_k5_from_fp8") is not None


def mhc_launch_deferred_mixes() -> None:
    op = _get_mhc_op("mhc_launch_deferred_mixes")
    if op is not None:
        op()


def _combine_slots_fallback(
    slots_fp32: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> torch.Tensor:
    """Reference fallback combining MoE [T*K, H] or [T, K, H] slots + optional shared_out."""
    t_rows, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if t_rows == 0:
        return torch.empty((0, slots_fp32.shape[-1]), dtype=torch.bfloat16, device=slots_fp32.device)
    # Keep the validity mask on device so graph replay can change the active experts
    # without introducing a GPU-to-CPU host synchronization.
    slots_3d = slots_fp32.reshape(t_rows, k_slots, -1)
    masked_ids = torch.where(topk_ids >= 0, topk_ids, torch.full_like(topk_ids, 0x7FFFFFFF))
    order = torch.argsort(masked_ids, dim=-1, stable=True)
    ordered_slots = torch.gather(
        slots_3d, 1, order.unsqueeze(-1).expand(-1, -1, slots_3d.shape[-1])
    )
    ordered_valid = torch.gather(topk_ids >= 0, 1, order).unsqueeze(-1)
    acc = torch.zeros((t_rows, slots_3d.shape[-1]), dtype=torch.float32, device=slots_fp32.device)
    for i in range(k_slots):
        acc = acc + torch.where(ordered_valid[:, i], ordered_slots[:, i].float(), torch.zeros_like(acc))
    if shared_out is not None:
        acc = acc + shared_out.float()
    return acc.to(torch.bfloat16)


class MhcPingPongBuffers:
    """Two-slot pre-allocated mHC output buffer pool to avoid ~400x at::empty per step.

    Alternates between slot 0 and slot 1 so ``residual_out`` never aliases ``residual_in``,
    and remains safe with ``split_mixes=True`` because every subsequent mHC entry calls
    ``sync_pending_mixes()`` before writing to the opposite slot.
    """

    __slots__ = (
        "_res",
        "_normed",
        "_post",
        "_res_mix",
        "_pre",
        "_fp8",
        "_fp8_scale",
        "_fp8_tok",
        "_fp8_tok_scale",
        "_idx",
    )

    def __init__(
        self,
        rows: int,
        device: torch.device,
        *,
        hidden_size: int = ops.HIDDEN_SIZE,
        hc_mult: int = 4,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._res = (
            torch.empty((rows, hc_mult, hidden_size), dtype=dtype, device=device),
            torch.empty((rows, hc_mult, hidden_size), dtype=dtype, device=device),
        )
        self._normed = (
            torch.empty((rows, hidden_size), dtype=dtype, device=device),
            torch.empty((rows, hidden_size), dtype=dtype, device=device),
        )
        self._post = (
            torch.empty((rows, hc_mult), dtype=torch.float32, device=device),
            torch.empty((rows, hc_mult), dtype=torch.float32, device=device),
        )
        self._res_mix = (
            torch.empty((rows, hc_mult, hc_mult), dtype=torch.float32, device=device),
            torch.empty((rows, hc_mult, hc_mult), dtype=torch.float32, device=device),
        )
        self._pre = (
            torch.empty((rows, hc_mult), dtype=torch.float32, device=device),
            torch.empty((rows, hc_mult), dtype=torch.float32, device=device),
        )
        if rows > 32 and hidden_size % 128 == 0:
            t_aligned = ((rows + 127) // 128) * 128
            self._fp8: torch.Tensor | None = torch.empty(
                (rows, hidden_size), dtype=torch.uint8, device=device
            )
            self._fp8_scale: torch.Tensor | None = torch.empty(
                (hidden_size // 128, t_aligned), dtype=torch.int32, device=device
            )
        else:
            self._fp8 = None
            self._fp8_scale = None
        if rows >= 160 and hidden_size % 128 == 0:
            self._fp8_tok: torch.Tensor | None = torch.empty(
                (rows, hidden_size), dtype=torch.uint8, device=device
            )
            self._fp8_tok_scale: torch.Tensor | None = torch.empty(
                (rows,), dtype=torch.float32, device=device
            )
        else:
            self._fp8_tok = None
            self._fp8_tok_scale = None
        self._idx = 0

    def fp8_buffers(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fp8 is None or self._fp8_scale is None:
            return None
        return self._fp8, self._fp8_scale

    def fp8_tok_buffers(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fp8_tok is None or self._fp8_tok_scale is None:
            return None
        return self._fp8_tok, self._fp8_tok_scale

    def slot(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = idx & 1
        return (
            self._res[s],
            self._normed[s],
            self._post[s],
            self._res_mix[s],
            self._pre[s],
        )

    def next_slot(
        self, current_residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        slot = self._idx
        if (
            current_residual is not None
            and current_residual.data_ptr() == self._res[slot].data_ptr()
        ):
            slot ^= 1
        self._idx = slot ^ 1
        return (
            self._res[slot],
            self._normed[slot],
            self._post[slot],
            self._res_mix[slot],
            self._pre[slot],
        )


class MhcHalfSlotView:
    """Zero-copy contiguous slice view into a full-batch ``MhcPingPongBuffers``.

    Used by Attn-Only Stage-1 TBO so microbatches A = [0, T_a) and B = [T_a, T)
    write directly into the two halves of the full [T, ...] residual / ffn_in /
    fp8_tok buffers without any concatenation copy before the single 1xT MoE pass,
    while keeping independent per-half [40, T_half_aligned] K128 FP8 buffers for
    attention entry.
    """

    __slots__ = ("_pool", "_start", "_end", "_fp8", "_fp8_scale")

    def __init__(self, pool: MhcPingPongBuffers, start: int, end: int) -> None:
        self._pool = pool
        self._start = int(start)
        self._end = int(end)
        rows = self._end - self._start
        device = pool._res[0].device
        hidden_size = int(pool._res[0].shape[2])
        if rows > 32 and hidden_size % 128 == 0:
            t_aligned = ((rows + 127) // 128) * 128
            self._fp8: torch.Tensor | None = torch.empty(
                (rows, hidden_size), dtype=torch.uint8, device=device
            )
            self._fp8_scale: torch.Tensor | None = torch.empty(
                (hidden_size // 128, t_aligned), dtype=torch.int32, device=device
            )
        else:
            self._fp8 = None
            self._fp8_scale = None

    def slot(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = idx & 1
        a, b = self._start, self._end
        return (
            self._pool._res[s][a:b],
            self._pool._normed[s][a:b],
            self._pool._post[s][a:b],
            self._pool._res_mix[s][a:b],
            self._pool._pre[s][a:b],
        )

    def fp8_buffers(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fp8 is None or self._fp8_scale is None:
            return None
        return self._fp8, self._fp8_scale

    def fp8_tok_buffers(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._pool._fp8_tok is None or self._pool._fp8_tok_scale is None:
            return None
        return (
            self._pool._fp8_tok[self._start : self._end],
            self._pool._fp8_tok_scale[self._start : self._end],
        )


class KeelMhcWeights(nn.Module):
    """Parameter container for one decoder layer's attn + ffn mHC projections."""

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        hc_eps: float,
        hc_sinkhorn_iters: int,
        rms_norm_eps: float,
        *,
        is_first_layer: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hc_eps = hc_eps
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.rms_norm_eps = rms_norm_eps
        self.hc_post_alpha = 2.0
        self.is_first_layer = is_first_layer

        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * hidden_size

        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self._hc_attn_fn_f16: torch.Tensor | None = None
        self._hc_ffn_fn_f16: torch.Tensor | None = None
        self._hc_attn_fn_broadcast_f16: torch.Tensor | None = None
        self._hc_attn_fn_bf16_split: torch.Tensor | None = None
        self._hc_ffn_fn_bf16_split: torch.Tensor | None = None
        self._hc_attn_fn_broadcast_bf16_split: torch.Tensor | None = None

    @staticmethod
    def _maybe_pack_f16(weight: torch.Tensor) -> torch.Tensor | None:
        if not weight.is_cuda:
            return None
        w = weight.detach()
        if w.numel() == 0:
            return None
        if not bool(torch.isfinite(w).all()) or float(w.abs().max().item()) >= 32768.0:
            return None
        return w.to(torch.float16).contiguous()

    @staticmethod
    def _pack_bf16_split(weight: torch.Tensor) -> torch.Tensor | None:
        """Pre-split FP32 hc_fn [24, K] -> bit-exact planar [2, 24, K] BF16 (b_hi, b_lo) planes."""
        if not weight.is_cuda:
            return None
        w = weight.detach()
        if w.numel() == 0 or w.ndim != 2 or w.shape[1] % 8 != 0:
            return None
        wf = w.to(torch.float32).contiguous()
        b_hi = wf.to(torch.bfloat16)
        b_lo = (wf - b_hi.float()).to(torch.bfloat16)
        return torch.stack((b_hi, b_lo), dim=0).contiguous()

    def prepare_bf16_split_weights(self) -> None:
        """Cache bit-exact pre-split (b_hi, b_lo) BF16 hc_fn planes for zero-ALU cp.async mixes."""
        self._hc_attn_fn_bf16_split = self._pack_bf16_split(self.hc_attn_fn)
        self._hc_ffn_fn_bf16_split = self._pack_bf16_split(self.hc_ffn_fn)
        if self.hc_attn_fn_broadcast is not None:
            self._hc_attn_fn_broadcast_bf16_split = self._pack_bf16_split(self.hc_attn_fn_broadcast)

    def prepare_packed_weights(self) -> None:
        """Cache FP16 hc_fn copies (0.5x HBM bandwidth, <6e-4 Sinkhorn parity) for mixes_stream."""
        self._hc_attn_fn_f16 = self._maybe_pack_f16(self.hc_attn_fn)
        self._hc_ffn_fn_f16 = self._maybe_pack_f16(self.hc_ffn_fn)
        if self.hc_attn_fn_broadcast is not None:
            self._hc_attn_fn_broadcast_f16 = self._maybe_pack_f16(self.hc_attn_fn_broadcast)

    def finalize_broadcast_weights(self) -> None:
        if not self.is_first_layer:
            return
        broadcast = (
            self.hc_attn_fn.detach()
            .view(-1, self.hc_mult, self.hidden_size)
            .sum(dim=1)
            .contiguous()
        )
        if self.hc_attn_fn_broadcast is None:
            self.hc_attn_fn_broadcast = broadcast
        else:
            self.hc_attn_fn_broadcast.copy_(broadcast)
        if self._hc_attn_fn_f16 is not None:
            self._hc_attn_fn_broadcast_f16 = self._maybe_pack_f16(self.hc_attn_fn_broadcast)
        if self._hc_attn_fn_bf16_split is not None:
            self._hc_attn_fn_broadcast_bf16_split = self._pack_bf16_split(self.hc_attn_fn_broadcast)

    @staticmethod
    def _select_hc_fn(
        fp32_fn: torch.Tensor,
        f16_fn: torch.Tensor | None,
        bf16_split_fn: torch.Tensor | None = None,
        *,
        num_rows: int = 0,
    ) -> torch.Tensor:
        if f16_fn is not None and f16_fn.device == fp32_fn.device and f16_fn.shape == fp32_fn.shape:
            return f16_fn
        # Planar pre-split [2, 24, K] BF16 uses cp.async.cg in m16/m32 (T > 64) for
        # lower latency with 100% bit-exact FP32 parity. For T <= 64, keep single-stream
        # contiguous FP32 to avoid dual DRAM row-buffer contention with concurrent FFN.
        if (
            num_rows > 64
            and bf16_split_fn is not None
            and bf16_split_fn.device == fp32_fn.device
            and bf16_split_fn.ndim == 3
            and bf16_split_fn.shape[0] == 2
            and bf16_split_fn.shape[1:] == fp32_fn.shape
        ):
            return bf16_split_fn
        return fp32_fn.contiguous()

    def _can_use_native_mhc(self, x: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and self.hidden_size == ops.HIDDEN_SIZE
            and self.hc_mult == 4
            and ops.has_native_mhc()
        )

    def attn_entry(
        self,
        x: torch.Tensor | None,
        residual: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        engram_fn=None,
        engram_fused: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
            | tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
            ]
            | None
        ) = None,
        capture_previous_aux: bool = False,
        aux_out: torch.Tensor | None = None,
        reduce_results: bool = False,
        mhc_comm_handle: int = -1,
        split_mixes: bool = False,
        defer_mixes: bool = False,
        norm_only: bool = False,
        out_buffers: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None,
        fp8_out_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
        skip_bf16_normed: bool = False,
        combine_inputs: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
        ) = None,
        reduced_y_spec: (
            tuple[torch.Tensor, torch.Tensor | None, int, int] | None
        ) = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Run FFN->Attn mHC junction (optional fused MoE combine + TP reduce + post + Engram + pre + norm)."""
        previous_aux: torch.Tensor | None = None
        eff_defer = bool(defer_mixes and split_mixes and not norm_only and has_native_mhc_defer_mixes())
        eff_fp8 = fp8_out_buffers if (fp8_out_buffers is not None and has_native_mhc_fp8_epilogue()) else None
        eff_skip_bf16 = bool(skip_bf16_normed and eff_fp8 is not None)
        defer_args: tuple[object, ...] = (
            (bool(eff_defer), eff_fp8[0], eff_fp8[1], eff_skip_bf16)
            if eff_fp8 is not None
            else ((True,) if eff_defer else ())
        )
        tp_norm_only_supported = has_native_mhc_tp_norm_only()
        eff_reduced_y = (
            reduced_y_spec
            if (reduced_y_spec is not None and has_native_mhc_tp_reduced_y())
            else None
        )
        if eff_reduced_y is not None:
            ry_out, ry_map, ry_beg, ry_end = eff_reduced_y
            tp_tail_args_combine: tuple[object, ...] = (
                bool(eff_defer),
                bool(norm_only),
                eff_fp8[0] if eff_fp8 is not None else None,
                eff_fp8[1] if eff_fp8 is not None else None,
                eff_skip_bf16,
                ry_out,
                ry_map,
                int(ry_beg),
                int(ry_end),
            )
            tp_tail_args: tuple[object, ...] = (
                bool(eff_defer),
                bool(norm_only),
                eff_fp8[0] if eff_fp8 is not None else None,
                eff_fp8[1] if eff_fp8 is not None else None,
                eff_skip_bf16,
                None,
                None,
                ry_out,
                ry_map,
                int(ry_beg),
                int(ry_end),
            )
        else:
            tp_tail_args = (
                (bool(eff_defer), bool(norm_only), eff_fp8[0], eff_fp8[1], eff_skip_bf16)
                if eff_fp8 is not None
                else ((False, True) if norm_only else ((True,) if eff_defer else ()))
            )
            tp_tail_args_combine = tp_tail_args
        res_out = norm_out = post_out = rmix_out = pmix_out = None
        if out_buffers is not None and not norm_only:
            res_out, norm_out, post_out, rmix_out, pmix_out = out_buffers

        if combine_inputs is not None:
            slots_fp32, topk_ids, shared_out = combine_inputs
            if (
                residual is not None
                and slots_fp32.is_cuda
                and self.hidden_size == ops.HIDDEN_SIZE
                and self.hc_mult == 4
                and ops.has_native_mhc()
                and (engram_fn is None or engram_fused is not None)
                and reduce_results
                and mhc_comm_handle >= 0
                and (not norm_only or tp_norm_only_supported)
            ):
                tp_comb_op = _get_mhc_op("mhc_junction_tp_step_combine")
                if tp_comb_op is not None:
                    assert post_mix is not None and res_mix is not None
                    if engram_fused is not None:
                        if len(engram_fused) == 5:
                            eg_kv, eg_q, eg_k, eg_mask, eg_w = engram_fused
                        else:
                            eg_kv, eg_q, eg_k, eg_mask = engram_fused
                            eg_w = None
                    else:
                        eg_kv = eg_q = eg_k = eg_mask = eg_w = None
                    attn_fn = self._select_hc_fn(
                        self.hc_attn_fn,
                        self._hc_attn_fn_f16,
                        self._hc_attn_fn_bf16_split,
                        num_rows=int(topk_ids.shape[0]),
                    )
                    return tp_comb_op(
                        int(mhc_comm_handle),
                        slots_fp32.contiguous(),
                        topk_ids.contiguous(),
                        shared_out.contiguous() if shared_out is not None else None,
                        residual.contiguous(),
                        post_mix.contiguous(),
                        res_mix.contiguous(),
                        pre_mix.contiguous() if pre_mix is not None else None,
                        attn_fn,
                        self.hc_attn_scale.contiguous(),
                        self.hc_attn_base.contiguous(),
                        norm_weight.contiguous(),
                        eg_kv.contiguous() if eg_kv is not None else None,
                        eg_q.contiguous() if eg_q is not None else None,
                        eg_k.contiguous() if eg_k is not None else None,
                        eg_mask.contiguous() if eg_mask is not None else None,
                        bool(capture_previous_aux),
                        float(self.rms_norm_eps),
                        float(self.hc_eps),
                        float(self.hc_post_alpha),
                        int(self.hc_sinkhorn_iters),
                        float(norm_eps),
                        1e-6,
                        0,
                        eg_w.contiguous() if eg_w is not None else None,
                        aux_out,
                        bool(split_mixes),
                        res_out,
                        norm_out,
                        post_out,
                        rmix_out,
                        pmix_out,
                        *tp_tail_args_combine,
                    )
            x = _combine_slots_fallback(slots_fp32, topk_ids, shared_out)
        assert x is not None

        if residual is None:
            if x.dim() == 2:
                assert self.hc_attn_fn_broadcast is not None, (
                    "Call finalize_broadcast_weights() after loading weights."
                )
                if self._can_use_native_mhc(x):
                    bcast_fn = self._select_hc_fn(
                        self.hc_attn_fn_broadcast,
                        self._hc_attn_fn_broadcast_f16,
                        self._hc_attn_fn_broadcast_bf16_split,
                        num_rows=int(x.shape[0]),
                    )
                    if reduce_results and mhc_comm_handle >= 0:
                        expand_tp_op = _get_mhc_op("mhc_expand_pre_tp_step")
                        if expand_tp_op is not None:
                            residual, post_mix, res_mix, normed, attn_pre = expand_tp_op(
                                int(mhc_comm_handle),
                                x.contiguous(),
                                bcast_fn,
                                self.hc_attn_scale.contiguous(),
                                self.hc_attn_base.contiguous(),
                                norm_weight.contiguous(),
                                float(self.rms_norm_eps),
                                float(self.hc_eps),
                                float(self.hc_post_alpha),
                                int(self.hc_sinkhorn_iters),
                                float(norm_eps),
                                0,
                                bool(split_mixes),
                                res_out,
                                norm_out,
                                post_out,
                                rmix_out,
                                pmix_out,
                                *defer_args,
                            )
                            return residual, post_mix, res_mix, normed, attn_pre, previous_aux
                    if reduce_results:
                        x = tensor_model_parallel_all_reduce(x)
                    if out_buffers is not None or bcast_fn.dtype != torch.float32 or eff_defer or eff_fp8 is not None:
                        expand_op = _get_mhc_op("mhc_expand_pre")
                        if expand_op is not None:
                            residual, post_mix, res_mix, normed, attn_pre = expand_op(
                                x.contiguous(),
                                bcast_fn,
                                self.hc_attn_scale.contiguous(),
                                self.hc_attn_base.contiguous(),
                                norm_weight.contiguous(),
                                float(self.rms_norm_eps),
                                float(self.hc_eps),
                                float(self.hc_post_alpha),
                                int(self.hc_sinkhorn_iters),
                                float(norm_eps),
                                bool(split_mixes),
                                res_out,
                                norm_out,
                                post_out,
                                rmix_out,
                                pmix_out,
                                *defer_args,
                            )
                            return residual, post_mix, res_mix, normed, attn_pre, previous_aux
                    residual, post_mix, res_mix, normed, attn_pre = ops.mhc_expand_pre(
                        x,
                        self.hc_attn_fn_broadcast,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        norm_weight,
                        rms_norm_eps=self.rms_norm_eps,
                        hc_eps=self.hc_eps,
                        hc_post_alpha=self.hc_post_alpha,
                        hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                        norm_eps=norm_eps,
                        split_mixes=split_mixes,
                    )
                    return residual, post_mix, res_mix, normed, attn_pre, previous_aux

                if reduce_results:
                    x = tensor_model_parallel_all_reduce(x)
                residual = hc_expand(x, self.hc_mult)
                post_mix, res_mix, normed, attn_pre = mhc_pre_delayed_tilelang(
                    residual,
                    self.hc_attn_fn_broadcast,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    x=x,
                    norm_weight=norm_weight,
                    norm_eps=norm_eps,
                )
            else:
                residual = engram_fn(x) if engram_fn is not None else x
                post_mix, res_mix, normed, attn_pre = mhc_pre_delayed_tilelang(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=norm_weight,
                    norm_eps=norm_eps,
                )
            return residual, post_mix, res_mix, normed, attn_pre, previous_aux

        if self._can_use_native_mhc(x) and (engram_fn is None or engram_fused is not None):
            assert post_mix is not None and res_mix is not None
            if engram_fused is not None:
                if len(engram_fused) == 5:
                    eg_kv, eg_q, eg_k, eg_mask, eg_w = engram_fused
                else:
                    eg_kv, eg_q, eg_k, eg_mask = engram_fused
                    eg_w = None
            else:
                eg_kv = eg_q = eg_k = eg_mask = eg_w = None
            attn_fn = self._select_hc_fn(
                self.hc_attn_fn,
                self._hc_attn_fn_f16,
                self._hc_attn_fn_bf16_split,
                num_rows=int(x.shape[0]),
            )
            if reduce_results and mhc_comm_handle >= 0 and (not norm_only or tp_norm_only_supported):
                if out_buffers is not None or attn_fn.dtype != torch.float32 or eff_defer or norm_only or eff_fp8 is not None:
                    tp_op = _get_mhc_op("mhc_junction_tp_step")
                    if tp_op is not None:
                        return tp_op(
                            int(mhc_comm_handle),
                            x.contiguous(),
                            residual.contiguous(),
                            post_mix.contiguous(),
                            res_mix.contiguous(),
                            pre_mix.contiguous() if pre_mix is not None else None,
                            attn_fn,
                            self.hc_attn_scale.contiguous(),
                            self.hc_attn_base.contiguous(),
                            norm_weight.contiguous(),
                            eg_kv.contiguous() if eg_kv is not None else None,
                            eg_q.contiguous() if eg_q is not None else None,
                            eg_k.contiguous() if eg_k is not None else None,
                            eg_mask.contiguous() if eg_mask is not None else None,
                            bool(capture_previous_aux),
                            float(self.rms_norm_eps),
                            float(self.hc_eps),
                            float(self.hc_post_alpha),
                            int(self.hc_sinkhorn_iters),
                            float(norm_eps),
                            1e-6,
                            0,
                            eg_w.contiguous() if eg_w is not None else None,
                            aux_out,
                            bool(split_mixes),
                            res_out,
                            norm_out,
                            post_out,
                            rmix_out,
                            pmix_out,
                            *tp_tail_args,
                        )
                return ops.mhc_junction_tp_step(
                    mhc_comm_handle,
                    x,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    norm_weight,
                    engram_kv=eg_kv,
                    engram_q_weight=eg_q,
                    engram_k_weight=eg_k,
                    engram_token_mask=eg_mask,
                    capture_aux=capture_previous_aux,
                    rms_norm_eps=self.rms_norm_eps,
                    hc_eps=self.hc_eps,
                    hc_post_alpha=self.hc_post_alpha,
                    hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                    norm_eps=norm_eps,
                    engram_weight=eg_w,
                    aux_out=aux_out,
                    split_mixes=split_mixes,
                )
            if reduce_results:
                x = tensor_model_parallel_all_reduce(x)
            if (out_buffers is not None or attn_fn.dtype != torch.float32 or eff_defer or eff_fp8 is not None) and (not norm_only or eff_fp8 is not None):
                local_op = _get_mhc_op("mhc_fused_post_pre")
                if local_op is not None:
                    return local_op(
                        x.contiguous(),
                        residual.contiguous(),
                        post_mix.contiguous(),
                        res_mix.contiguous(),
                        pre_mix.contiguous() if pre_mix is not None else None,
                        attn_fn,
                        self.hc_attn_scale.contiguous(),
                        self.hc_attn_base.contiguous(),
                        norm_weight.contiguous(),
                        eg_kv.contiguous() if eg_kv is not None else None,
                        eg_q.contiguous() if eg_q is not None else None,
                        eg_k.contiguous() if eg_k is not None else None,
                        eg_mask.contiguous() if eg_mask is not None else None,
                        bool(capture_previous_aux),
                        float(self.rms_norm_eps),
                        float(self.hc_eps),
                        float(self.hc_post_alpha),
                        int(self.hc_sinkhorn_iters),
                        float(norm_eps),
                        1e-6,
                        eg_w.contiguous() if eg_w is not None else None,
                        aux_out,
                        bool(split_mixes),
                        bool(norm_only),
                        res_out,
                        norm_out,
                        post_out,
                        rmix_out,
                        pmix_out,
                        *defer_args,
                    )
            return ops.mhc_fused_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight,
                engram_kv=eg_kv,
                engram_q_weight=eg_q,
                engram_k_weight=eg_k,
                engram_token_mask=eg_mask,
                capture_aux=capture_previous_aux,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                hc_post_alpha=self.hc_post_alpha,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                norm_eps=norm_eps,
                engram_weight=eg_w,
                aux_out=aux_out,
                split_mixes=split_mixes,
                norm_only=norm_only,
            )

        if engram_fn is not None:
            if reduce_results:
                x = tensor_model_parallel_all_reduce(x)
            prev_post = mhc_post_tilelang(x, residual, post_mix, res_mix)
            if capture_previous_aux:
                mean_val = prev_post.mean(dim=1)
                if aux_out is not None:
                    aux_out.copy_(mean_val)
                    previous_aux = aux_out
                else:
                    previous_aux = mean_val
            residual = engram_fn(prev_post)
            post_mix, res_mix, normed, attn_pre = mhc_pre_delayed_tilelang(
                residual,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
            )
            return residual, post_mix, res_mix, normed, attn_pre, previous_aux

        residual, post_mix, res_mix, normed, attn_pre, aux = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            capture_aux=capture_previous_aux,
            stream=None,
            reduce_results=reduce_results,
        )
        if capture_previous_aux:
            if aux_out is not None and aux is not None:
                aux_out.copy_(aux)
                previous_aux = aux_out
            else:
                previous_aux = aux
        return residual, post_mix, res_mix, normed, attn_pre, previous_aux

    def attn_entry_combine(
        self,
        slots_fp32: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_out: torch.Tensor | None,
        residual: torch.Tensor,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        **kwargs,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Convenience wrapper fusing MoE slot combine directly into ``attn_entry``."""
        return self.attn_entry(
            None,
            residual,
            pre_mix,
            post_mix,
            res_mix,
            norm_weight,
            norm_eps,
            combine_inputs=(slots_fp32, topk_ids, shared_out),
            **kwargs,
        )

    def ffn_entry(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        attn_pre: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        reduce_results: bool = False,
        mhc_comm_handle: int = -1,
        split_mixes: bool = False,
        defer_mixes: bool = False,
        out_buffers: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None,
        fp8_out_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
        fp8_tok_out_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
        skip_bf16_normed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Attn->FFN mHC junction (TP reduce + post of attn + pre of ffn + norm)."""
        if self._can_use_native_mhc(x):
            eff_defer = bool(defer_mixes and split_mixes and has_native_mhc_defer_mixes())
            eff_fp8 = fp8_out_buffers if (fp8_out_buffers is not None and has_native_mhc_fp8_epilogue()) else None
            eff_fp8_tok = (
                fp8_tok_out_buffers
                if (fp8_tok_out_buffers is not None and has_native_mhc_fp8_tok_epilogue())
                else None
            )
            has_any_fp8 = eff_fp8 is not None or eff_fp8_tok is not None
            eff_skip_bf16 = bool(skip_bf16_normed and has_any_fp8)
            local_tail_args: tuple[object, ...] = (
                (
                    bool(eff_defer),
                    eff_fp8[0] if eff_fp8 is not None else None,
                    eff_fp8[1] if eff_fp8 is not None else None,
                    eff_skip_bf16,
                    eff_fp8_tok[0] if eff_fp8_tok is not None else None,
                    eff_fp8_tok[1] if eff_fp8_tok is not None else None,
                )
                if eff_fp8_tok is not None
                else (
                    (bool(eff_defer), eff_fp8[0], eff_fp8[1], eff_skip_bf16)
                    if eff_fp8 is not None
                    else ((True,) if eff_defer else ())
                )
            )
            tp_tail_args: tuple[object, ...] = (
                (
                    bool(eff_defer),
                    False,
                    eff_fp8[0] if eff_fp8 is not None else None,
                    eff_fp8[1] if eff_fp8 is not None else None,
                    eff_skip_bf16,
                    eff_fp8_tok[0] if eff_fp8_tok is not None else None,
                    eff_fp8_tok[1] if eff_fp8_tok is not None else None,
                )
                if eff_fp8_tok is not None
                else (
                    (bool(eff_defer), False, eff_fp8[0], eff_fp8[1], eff_skip_bf16)
                    if eff_fp8 is not None
                    else ((True,) if eff_defer else ())
                )
            )
            res_out = norm_out = post_out = rmix_out = pmix_out = None
            if out_buffers is not None:
                res_out, norm_out, post_out, rmix_out, pmix_out = out_buffers
            ffn_fn = self._select_hc_fn(
                self.hc_ffn_fn,
                self._hc_ffn_fn_f16,
                self._hc_ffn_fn_bf16_split,
                num_rows=int(x.shape[0]),
            )
            if reduce_results and mhc_comm_handle >= 0:
                if out_buffers is not None or ffn_fn.dtype != torch.float32 or eff_defer or has_any_fp8:
                    tp_op = _get_mhc_op("mhc_junction_tp_step")
                    if tp_op is not None:
                        residual, post_mix, res_mix, normed, ffn_pre, _ = tp_op(
                            int(mhc_comm_handle),
                            x.contiguous(),
                            residual.contiguous(),
                            post_mix.contiguous(),
                            res_mix.contiguous(),
                            attn_pre.contiguous(),
                            ffn_fn,
                            self.hc_ffn_scale.contiguous(),
                            self.hc_ffn_base.contiguous(),
                            norm_weight.contiguous(),
                            None,
                            None,
                            None,
                            None,
                            False,
                            float(self.rms_norm_eps),
                            float(self.hc_eps),
                            float(self.hc_post_alpha),
                            int(self.hc_sinkhorn_iters),
                            float(norm_eps),
                            1e-6,
                            0,
                            None,
                            None,
                            bool(split_mixes),
                            res_out,
                            norm_out,
                            post_out,
                            rmix_out,
                            pmix_out,
                            *tp_tail_args,
                        )
                        return residual, post_mix, res_mix, normed, ffn_pre
                residual, post_mix, res_mix, normed, ffn_pre, _ = ops.mhc_junction_tp_step(
                    mhc_comm_handle,
                    x,
                    residual,
                    post_mix,
                    res_mix,
                    attn_pre,
                    self.hc_ffn_fn,
                    self.hc_ffn_scale,
                    self.hc_ffn_base,
                    norm_weight,
                    capture_aux=False,
                    rms_norm_eps=self.rms_norm_eps,
                    hc_eps=self.hc_eps,
                    hc_post_alpha=self.hc_post_alpha,
                    hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                    norm_eps=norm_eps,
                    split_mixes=split_mixes,
                )
                return residual, post_mix, res_mix, normed, ffn_pre
            if reduce_results:
                x = tensor_model_parallel_all_reduce(x)
            if out_buffers is not None or ffn_fn.dtype != torch.float32 or eff_defer or has_any_fp8:
                local_op = _get_mhc_op("mhc_fused_post_pre")
                if local_op is not None:
                    residual, post_mix, res_mix, normed, ffn_pre, _ = local_op(
                        x.contiguous(),
                        residual.contiguous(),
                        post_mix.contiguous(),
                        res_mix.contiguous(),
                        attn_pre.contiguous(),
                        ffn_fn,
                        self.hc_ffn_scale.contiguous(),
                        self.hc_ffn_base.contiguous(),
                        norm_weight.contiguous(),
                        None,
                        None,
                        None,
                        None,
                        False,
                        float(self.rms_norm_eps),
                        float(self.hc_eps),
                        float(self.hc_post_alpha),
                        int(self.hc_sinkhorn_iters),
                        float(norm_eps),
                        1e-6,
                        None,
                        None,
                        bool(split_mixes),
                        False,
                        res_out,
                        norm_out,
                        post_out,
                        rmix_out,
                        pmix_out,
                        *local_tail_args,
                    )
                    return residual, post_mix, res_mix, normed, ffn_pre
            residual, post_mix, res_mix, normed, ffn_pre, _ = ops.mhc_fused_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                attn_pre,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                norm_weight,
                capture_aux=False,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                hc_post_alpha=self.hc_post_alpha,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                norm_eps=norm_eps,
                split_mixes=split_mixes,
            )
            return residual, post_mix, res_mix, normed, ffn_pre

        residual, post_mix, res_mix, normed, ffn_pre, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=attn_pre,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            stream=None,
            reduce_results=reduce_results,
        )
        return residual, post_mix, res_mix, normed, ffn_pre


def mhc_final_collapse(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    capture_aux: bool = False,
    aux_out: torch.Tensor | None = None,
    reduce_results: bool = False,
    mhc_comm_handle: int = -1,
    combine_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Finalize the last decoder layer's post-mix and collapse streams to [T, H]."""
    if combine_inputs is not None:
        slots_fp32, topk_ids, shared_out = combine_inputs
        if (
            slots_fp32.is_cuda
            and residual.shape[1] == 4
            and residual.shape[2] == ops.HIDDEN_SIZE
            and ops.has_native_mhc()
            and reduce_results
            and mhc_comm_handle >= 0
        ):
            fc_comb_op = _get_mhc_op("mhc_final_collapse_tp_step_combine")
            if fc_comb_op is not None:
                return fc_comb_op(
                    int(mhc_comm_handle),
                    slots_fp32.contiguous(),
                    topk_ids.contiguous(),
                    shared_out.contiguous() if shared_out is not None else None,
                    residual.contiguous(),
                    post_mix.contiguous(),
                    res_mix.contiguous(),
                    pre_mix.contiguous(),
                    bool(capture_aux),
                    0,
                    aux_out,
                )
        x = _combine_slots_fallback(slots_fp32, topk_ids, shared_out)
    assert x is not None
    if (
        x.is_cuda
        and x.shape[-1] == ops.HIDDEN_SIZE
        and residual.shape[1] == 4
        and ops.has_native_mhc()
    ):
        if reduce_results and mhc_comm_handle >= 0 and ops.has_native_mhc_final_collapse_tp_step():
            return ops.mhc_final_collapse_tp_step(
                mhc_comm_handle,
                x,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                capture_aux=capture_aux,
                aux_out=aux_out,
            )
        if reduce_results:
            x = tensor_model_parallel_all_reduce(x)
        return ops.mhc_final_collapse_native(
            x,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            capture_aux=capture_aux,
            aux_out=aux_out,
        )
    if reduce_results:
        x = tensor_model_parallel_all_reduce(x)
    post = mhc_post_tilelang(x, residual, post_mix, res_mix)
    if capture_aux:
        mean_val = post.mean(dim=1)
        if aux_out is not None:
            aux_out.copy_(mean_val)
            aux = aux_out
        else:
            aux = mean_val
    else:
        aux = None
    collapsed = hc_collapse_triton(post, pre_mix)
    return collapsed, aux
