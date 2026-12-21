# SPDX-License-Identifier: Apache-2.0
"""Pluggable FP4-KV Sparse MLA attention backends for Keel DeepSeek V4.1.

Every deployment stores compressed MLA latent KV in planar 288 B B1 NVFP4 format and
SWA working rings in planar 528 B MXFP8 format. This module isolates the MLA core behind
``SparseMlaBackend`` with explicit ``forward_prefill``, ``forward_decode``,
``forward_verify``, and ``forward_mtp`` entrypoints:

- ``Sm90NativeSparseMlaBackend``: invokes ``torch.ops.keel_deepseek_v41.sparse_mla_forward``
  with ``ctx_form=CTX_BF16_RAW`` (zero 64-head padding, in-register inverse RoPE,
  direct BF16 output for ``wo_a``).
- ``Sm100NativeNvfp4MlaBackend``: invokes FlashMLA's native SM100 NVFP4/MXFP8 kernels.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from bisect import bisect_right
from functools import lru_cache
from typing import Any

import torch

from vllm.platforms import current_platform

from . import ops

CTX_FP8_BLK128 = 3
CTX_BF16_AND_FP8_BLK128 = 4


@lru_cache(maxsize=512)
def _shared_write_range(requests: int, layers: int) -> tuple[int, int]:
    """Locate opaque SwaWriteView records in native mla_batch_view_layout."""
    size = ops.mla_batch_views_bytes
    # An extra layer adds only one aligned read array in shared-current mode.
    read_stride = size(requests, 2, shared_curr=True) - size(
        requests, 1, shared_curr=True
    )
    # With 256 records the native 256-byte alignment adds no padding.
    extra = size(256, 2, shared_curr=False) - size(256, 2, shared_curr=True)
    if read_stride <= 0 or extra <= 0 or extra % 256:
        raise RuntimeError("unsupported native MLA batch view layout")
    return layers * read_stride, extra // 256


def _same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return True
    ai = a.index if a.index is not None else torch.cuda.current_device()
    bi = b.index if b.index is not None else torch.cuda.current_device()
    return ai == bi


def _sparse_mla_workspace_info(
    mode: int,
    long_kv: int,
    tp_size: int,
    max_rows: int,
    max_visible: int,
    ctx_form: int,
    num_requests: int = 0,
    ragged_verify: bool = False,
    max_rows_per_req: int = 0,
) -> tuple[int, int]:
    """Query Sparse MLA workspace size and arrival-flag stride, with optional fallback sizing."""
    if tp_size in (4, 8) and (num_requests > 0 or ragged_verify or max_rows_per_req > 0):
        ns = getattr(torch.ops, "keel_deepseek_v41", None)
        fn = getattr(ns, "sparse_mla_workspace_info", None) if ns is not None else None
        if fn is not None:
            try:
                if max_rows_per_req > 0:
                    nbytes, flag_stride = fn(
                        int(mode),
                        int(long_kv),
                        int(tp_size),
                        int(max_rows),
                        int(max_visible),
                        int(ctx_form),
                        int(num_requests),
                        bool(ragged_verify),
                        int(max_rows_per_req),
                    )
                elif ragged_verify:
                    nbytes, flag_stride = fn(
                        int(mode),
                        int(long_kv),
                        int(tp_size),
                        int(max_rows),
                        int(max_visible),
                        int(ctx_form),
                        int(num_requests),
                        True,
                    )
                else:
                    nbytes, flag_stride = fn(
                        int(mode),
                        int(long_kv),
                        int(tp_size),
                        int(max_rows),
                        int(max_visible),
                        int(ctx_form),
                        int(num_requests),
                    )
                return int(nbytes), int(flag_stride)
            except TypeError:
                pass
    return ops.sparse_mla_workspace_info(
        mode, long_kv, tp_size, max_rows, max_visible, ctx_form
    )


def _sparse_mla_breakpoints(
    mode: int,
    long_kv: int,
    tp_size: int,
    ctx_form: int,
    rows_per_req: int = 0,
) -> tuple[list[int], list[int]]:
    """Query Sparse MLA breakpoints, with optional rows_per_req (2..5) for Verify/MTP."""
    if rows_per_req > 0:
        ns = getattr(torch.ops, "keel_deepseek_v41", None)
        fn = getattr(ns, "sparse_mla_breakpoints", None) if ns is not None else None
        if fn is not None:
            try:
                rbps, cbps = fn(
                    int(mode),
                    int(long_kv),
                    int(tp_size),
                    int(ctx_form),
                    int(rows_per_req),
                )
                return [int(x) for x in rbps], [int(x) for x in cbps]
            except TypeError:
                pass
    return ops.sparse_mla_breakpoints(mode, long_kv, tp_size, ctx_form)


def _compress_ratio_to_long_kv(compress_ratio: int, mla_cache: torch.Tensor | None) -> int:
    if mla_cache is None or compress_ratio == 0:
        return ops.LONG_KV_NONE
    if compress_ratio == 1:
        return ops.LONG_KV_C1
    if compress_ratio == 2:
        return ops.LONG_KV_C2
    raise ValueError(f"Unsupported compress_ratio={compress_ratio}")


class SparseMlaBackend(ABC):
    """Explicit 4-mode Sparse MLA attention backend contract."""

    outputs_post_inv_rope: bool = False

    def prepare(
        self,
        *,
        max_rows: int,
        max_visible: int,
        device: torch.device,
    ) -> None:
        """Optionally pre-size reusable backend workspace buffers."""
        _ = (max_rows, max_visible, device)

    @abstractmethod
    def forward_prefill(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        window_size: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        prefill_chunk_size: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward_decode(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward_verify(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward_mtp(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        swa_metadata: Any,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError


class Sm90NativeSparseMlaBackend(SparseMlaBackend):
    """SM90 native Sparse MLA backend built directly on ``torch.ops.keel_deepseek_v41.*``.

    Operates on exact ``n_local_heads`` (no 64-head padding), planar 528 B MXFP8 SWA
    rings, and planar 288 B B1 NVFP4 long-range latent pages. Emits post-inverse-RoPE
    ``CTX_BF16_RAW`` directly for zero-quant ``wo_a`` projection.
    """

    outputs_post_inv_rope: bool = True
    supports_prepacked_topk: bool = True
    supports_fp8_only_kwarg: bool = True

    def __init__(
        self,
        tp_size: int = 1,
        *,
        fp8_wo_handoff: bool = True,
        fp8_only: bool = False,
    ) -> None:
        self.tp_size = max(1, int(tp_size))
        has_attn_proj_fp8 = ops.has_native_op("attn_wo_ab_from_fp8")
        if fp8_only and not has_attn_proj_fp8:
            raise RuntimeError("fp8_only=True requires native attn_wo_ab_from_fp8 (KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1)")
        self.fp8_wo_handoff = bool(fp8_wo_handoff and has_attn_proj_fp8)
        self.fp8_only = bool(fp8_only and has_attn_proj_fp8)
        self._plan_bytes: dict[tuple[int, int, int, int, int, int, int], int] = {}
        self._plan_flag_stride: dict[tuple[int, int, int, int, int, int, int], int] = {}
        self._breakpoints: dict[tuple[int, int, int, int], tuple[list[int], list[int]]] = {}
        self._workspaces_by_flag_bytes: dict[int, torch.Tensor] = {}
        self._workspace: torch.Tensor | None = None
        self._shared_scratch_owner: Any | None = None
        self._topk_positions: torch.Tensor | None = None
        self._topk_counts: torch.Tensor | None = None
        self._packed_topk_cache_key: tuple[int, int, int] | None = None
        # Small per-generation cache for fallback _pack_topk (avoids Mixed decode/prefill thrash).
        self._packed_topk_gen: int | None = None
        self._packed_topk_slots: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # Fast-path cache for (mode, long_kv, max_rows, max_visible, eff_num_reqs, device_idx) -> (ws, vis_bucket).
        self._ws_dispatch_cache: dict[tuple[int, int, int, int, int, int], tuple[torch.Tensor, int]] = {}
        # Pre-warming high-water marks (avoid redundant full-table re-warming).
        self._prepared_max_rows: int = 0
        self._prepared_max_visible: int = 0
        self._prepared_device: torch.device | None = None
        # Batched MLA view state (D5): builds all layers' SwaRead/SwaWrite + shared RequestPrefixView once/step.
        self._ring_ptrs_cache: dict[tuple[int, ...], tuple[torch.Tensor, dict[int, int]]] = {}
        self._batch_views_bufs: list[torch.Tensor | None] = [None, None]
        self._active_batch_views: dict[int, tuple[torch.Tensor, dict[int, int], int, bool]] = {}
        # Keep replaced persistent scratch buffers alive until CUDA Graphs are cleared.
        self._retired_buffers: list[torch.Tensor] = []
        # Per-KV-source L2-hot flat FP8 shadow KV cache for prefill.
        self._shadow_kv_buf: torch.Tensor | None = None
        self._shadow_scales_buf: torch.Tensor | None = None
        self._shadow_req_offsets_buf: torch.Tensor | None = None
        self._shadow_req_lens_buf: torch.Tensor | None = None
        self._active_shadow_key: tuple[int, int, int, int, int] | None = None
        self._active_shadow_cap: int = 0
        # Per-index-group flat FP16 shadow KV cache for TP4 Decode/Verify.
        self._decode_shadow_kv: torch.Tensor | None = None
        self._decode_shadow_counts: torch.Tensor | None = None
        self._decode_shadow_masks: torch.Tensor | None = None
        self._decode_shadow_split_ws: torch.Tensor | None = None
        self._active_decode_shadow_key: tuple[Any, ...] | None = None

    def clear_retired_buffers(self) -> None:
        """Release retired MLA buffers after captured CUDA Graphs are invalidated."""
        self._retired_buffers.clear()

    def bind_shared_scratch(self, workspace: Any) -> None:
        """Route pure-scratch (flag_bytes == 0) MLA plans into a shared workspace arena."""
        self._shared_scratch_owner = workspace
        self._workspaces_by_flag_bytes.pop(0, None)
        self._ws_dispatch_cache.clear()
        self._workspace = getattr(workspace, "shared_scratch", None)

    def register_swa_rings(self, swa_rings: list[torch.Tensor]) -> None:
        """Pre-upload per-layer SWA ring base pointers to GPU before CUDA Graph capture."""
        if not swa_rings:
            return
        dev = swa_rings[0].device
        if dev.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return
        ptrs = tuple(int(r.data_ptr()) for r in swa_rings)
        if ptrs not in self._ring_ptrs_cache:
            ptrs_t = torch.tensor(ptrs, dtype=torch.int64, device=dev)
            ptr_map = {p: i for i, p in enumerate(ptrs)}
            self._ring_ptrs_cache[ptrs] = (ptrs_t, ptr_map)
        if (
            ops.has_native_batch_mla_views()
            and (
                self._batch_views_bufs[0] is None
                or self._batch_views_bufs[0].device != dev
            )
        ):
            alloc_bytes = ops.mla_batch_views_bytes(
                256, max(len(swa_rings), 40), shared_curr=False
            )
            if alloc_bytes > 0:
                self._batch_views_bufs[0] = torch.empty(
                    (alloc_bytes,), dtype=torch.uint8, device=dev
                )

    def clear_step_views(self) -> None:
        self._active_batch_views.clear()
        self._active_shadow_key = None
        self._active_decode_shadow_key = None
        if hasattr(self, "_shadow_slots"):
            for slot in self._shadow_slots:
                slot["key"] = None

    def invalidate_shadow_kv(self, cache_ptr: int | None = None) -> None:
        if cache_ptr is None or (
            self._active_shadow_key is not None and self._active_shadow_key[0] == cache_ptr
        ):
            self._active_shadow_key = None
        if cache_ptr is None or (
            self._active_decode_shadow_key is not None and self._active_decode_shadow_key[1] == cache_ptr
        ):
            self._active_decode_shadow_key = None
        if hasattr(self, "_shadow_slots"):
            for slot in self._shadow_slots:
                k = slot["key"]
                if cache_ptr is None or (k is not None and k[0] == cache_ptr):
                    slot["key"] = None

    def _ensure_shadow_kv(
        self,
        *,
        mode: int,
        long_kv: int,
        num_rows: int,
        num_requests: int,
        mla_cache: torch.Tensor | None,
        latent_page_stride_bytes: int,
        tokens_per_page: int,
        swa_metadata: Any,
        device: torch.device,
        dense_causal_long: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        shadow_env = os.environ.get("KEEL_DEEPSEEK_V41_MLA_FP8_SHADOW", "auto").strip().lower()
        if shadow_env == "0":
            return None
        # Default ("auto"): enable Flat FP16 Shadow KV + 2D TMA on dense-causal prefill batches
        # where skipping build_union is faster; sparse mode stays opt-in ("1").
        if shadow_env != "1" and not dense_causal_long:
            return None
        if (
            mode != ops.MLA_MODE_PREFILL
            or long_kv == ops.LONG_KV_NONE
            or mla_cache is None
            or not mla_cache.is_cuda
            or num_rows < 256
            or num_requests <= 0
            or not ops.has_native_mla_fp8_shadow()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        pt = swa_metadata.page_table
        pc = swa_metadata.page_counts
        ct = swa_metadata.committed_tokens
        if pt is None or pc is None or ct is None or pt.numel() == 0:
            return None

        use_fp16_shadow = os.environ.get("KEEL_DEEPSEEK_V41_MLA_SHADOW_FMT", "fp16").lower() != "fp8"
        row_bytes = (ops.HEAD_DIM * 2) if use_fp16_shadow else ops.HEAD_DIM
        max_shadow_rows = 32768 if use_fp16_shadow else 65536

        cr = 2 if long_kv == ops.LONG_KV_C2 else 1
        rows_per_page = tokens_per_page // cr
        max_vis = max(int(swa_metadata.max_visible_tokens), num_rows)
        per_req_vis = (max_vis + cr - 1) // cr
        per_req_pages = int(pt.shape[1]) * rows_per_page
        per_req_rows = min(per_req_vis, per_req_pages)
        per_req_aligned = max(64, ((per_req_rows + 63) // 64) * 64)
        est_rows = num_requests * per_req_aligned
        if est_rows <= 0 or est_rows > max_shadow_rows:
            return None

        key = (int(mla_cache.data_ptr()), id(swa_metadata), cr, tokens_per_page, row_bytes)
        slots = getattr(self, "_shadow_slots", None)
        if slots is None:
            slots = [
                {
                    "key": self._active_shadow_key,
                    "cap": self._active_shadow_cap,
                    "kv": self._shadow_kv_buf,
                    "scales": self._shadow_scales_buf,
                    "offsets": self._shadow_req_offsets_buf,
                    "lens": self._shadow_req_lens_buf,
                },
                {
                    "key": None,
                    "cap": 0,
                    "kv": None,
                    "scales": None,
                    "offsets": None,
                    "lens": None,
                },
            ]
            self._shadow_slots = slots
            self._shadow_next_victim = 0

        for idx, slot in enumerate(slots):
            if (
                slot["key"] == key
                and slot["kv"] is not None
                and slot["scales"] is not None
                and slot["offsets"] is not None
                and slot["lens"] is not None
                and slot["kv"].device == device
                and slot["kv"].shape[1] == row_bytes
                and slot["cap"] >= est_rows
                and slot["offsets"].numel() >= num_requests
            ):
                self._shadow_next_victim = idx ^ 1
                cap = slot["cap"]
                return (
                    slot["kv"][:cap],
                    slot["scales"][:cap],
                    slot["offsets"][:num_requests],
                    slot["lens"][:num_requests],
                )

        # Pick an empty slot first (avoids allocating slot 1 outside TBO), else LRU victim.
        if slots[0]["key"] is None:
            victim = 0
        elif slots[1]["key"] is None:
            victim = 1
        else:
            victim = self._shadow_next_victim & 1
        self._shadow_next_victim = victim ^ 1
        slot = slots[victim]

        if (
            slot["kv"] is None
            or slot["kv"].device != device
            or slot["kv"].shape[0] < est_rows
            or slot["kv"].shape[1] != row_bytes
        ):
            alloc_rows = max(est_rows, 4096)
            if slot["kv"] is not None:
                self._retired_buffers.append(slot["kv"])
            if slot["scales"] is not None:
                self._retired_buffers.append(slot["scales"])
            slot["kv"] = torch.empty((alloc_rows, row_bytes), dtype=torch.uint8, device=device)
            slot["scales"] = torch.empty((alloc_rows,), dtype=torch.float32, device=device)

        if (
            slot["offsets"] is None
            or slot["offsets"].device != device
            or slot["offsets"].numel() < num_requests
        ):
            alloc_reqs = max(num_requests, 256)
            if slot["offsets"] is not None:
                self._retired_buffers.append(slot["offsets"])
            if slot["lens"] is not None:
                self._retired_buffers.append(slot["lens"])
            slot["offsets"] = torch.empty((alloc_reqs,), dtype=torch.int32, device=device)
            slot["lens"] = torch.empty((alloc_reqs,), dtype=torch.int32, device=device)

        skv = slot["kv"][:est_rows]
        ssc = slot["scales"][:est_rows]
        soff = slot["offsets"][:num_requests]
        slen = slot["lens"][:num_requests]
        ops.mla_build_fp8_shadow_kv(
            latent_cache=mla_cache,
            latent_page_stride_bytes=latent_page_stride_bytes,
            page_table=pt,
            page_counts=pc,
            committed_tokens=ct,
            query_spans=swa_metadata.query_spans,
            tokens_per_page=tokens_per_page,
            compress_ratio=cr,
            shadow_kv_out=skv,
            shadow_scales_out=ssc,
            req_offsets_out=soff,
            req_lens_out=slen,
        )
        slot["key"] = key
        slot["cap"] = est_rows
        if victim == 0:
            self._active_shadow_key = key
            self._active_shadow_cap = est_rows
            self._shadow_kv_buf = slot["kv"]
            self._shadow_scales_buf = slot["scales"]
            self._shadow_req_offsets_buf = slot["offsets"]
            self._shadow_req_lens_buf = slot["lens"]
        return skv, ssc, soff, slen

    def prepare_step_views(
        self,
        swa_rings: list[torch.Tensor],
        swa_metadata: Any,
        *,
        cut_layer: int = 0,
        use_prefill_staging: bool = False,
        layer_group_override: str | None = None,
        slot_index: int = 0,
        clear_previous: bool = True,
    ) -> None:
        """Build SwaRead/SwaWrite views for ``swa_rings`` and shared RequestPrefixView in one CUDA launch."""
        if clear_previous:
            self._active_batch_views.clear()
        if not swa_rings or not ops.has_native_batch_mla_views():
            return
        dev = swa_rings[0].device
        if dev.type != "cuda":
            return
        num_layers = len(swa_rings)
        num_requests = int(swa_metadata.req_slot_ids.numel())
        if num_requests == 0:
            return

        ptrs = tuple(int(r.data_ptr()) for r in swa_rings)
        entry = self._ring_ptrs_cache.get(ptrs)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                return
            ptrs_t = torch.tensor(ptrs, dtype=torch.int64, device=dev)
            ptr_map = {p: i for i, p in enumerate(ptrs)}
            entry = (ptrs_t, ptr_map)
            self._ring_ptrs_cache[ptrs] = entry
        ptrs_t, ptr_map = entry

        shared_curr = bool(
            use_prefill_staging and swa_metadata.prefill_swa_staging_rings is not None
        )
        needed = ops.mla_batch_views_bytes(num_requests, num_layers, shared_curr=shared_curr)
        if needed <= 0:
            return

        runs = getattr(swa_metadata, "staging_runs", ()) if shared_curr else ()
        scratch_start = needed
        if runs:
            needed += ops.mla_batch_views_bytes(num_requests, 1, shared_curr=True)
        buf = self._batch_views_bufs[slot_index]
        if buf is None or buf.device != dev or buf.numel() < needed:
            if torch.cuda.is_current_stream_capturing():
                return
            alloc_bytes = max(
                needed,
                ops.mla_batch_views_bytes(
                    max(num_requests, 256), max(num_layers, 40), shared_curr=True
                ),
            )
            new_buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=dev)
            if buf is not None:
                self._retired_buffers.append(buf)
            self._batch_views_bufs[slot_index] = new_buf
            buf = new_buf

        if layer_group_override == "draft":
            eb, ee = swa_metadata.swa_draft_valid_begin, swa_metadata.swa_draft_valid_end
            lb, le = None, None
            eff_cut = num_layers
        elif layer_group_override == "late":
            eb, ee = swa_metadata.swa_late_valid_begin, swa_metadata.swa_late_valid_end
            lb, le = None, None
            eff_cut = num_layers
        elif layer_group_override == "early":
            eb, ee = swa_metadata.swa_early_valid_begin, swa_metadata.swa_early_valid_end
            lb, le = None, None
            eff_cut = num_layers
        else:
            eb, ee = swa_metadata.swa_early_valid_begin, swa_metadata.swa_early_valid_end
            lb, le = swa_metadata.swa_late_valid_begin, swa_metadata.swa_late_valid_end
            eff_cut = cut_layer if cut_layer > 0 else num_layers

        if shared_curr:
            curr_rings = swa_metadata.prefill_swa_staging_rings
            curr_slot_ids = swa_metadata.prefill_swa_staging_slot_ids
            curr_cap = int(swa_metadata.prefill_swa_staging_cap)
            curr_stride = int(swa_metadata.prefill_swa_staging_stride_bytes)
        else:
            curr_rings = None
            curr_slot_ids = swa_metadata.req_slot_ids
            curr_cap = int(swa_metadata.swa_ring_cap)
            curr_stride = int(swa_metadata.swa_ring_stride_bytes)

        pt_slot_ids = (
            swa_metadata.req_slot_ids
            if getattr(swa_metadata, "page_table_mla_is_slot_indexed", False)
            else None
        )
        if pt_slot_ids is not None and hasattr(torch.ops, "keel_deepseek_v41"):
            torch.ops.keel_deepseek_v41.build_mla_views_batch(
                ptrs_t,
                eff_cut,
                swa_metadata.req_slot_ids,
                eb,
                ee,
                lb,
                le,
                curr_rings,
                curr_slot_ids,
                int(swa_metadata.swa_ring_cap),
                curr_cap,
                int(swa_metadata.swa_ring_stride_bytes),
                curr_stride,
                swa_metadata.page_table,
                swa_metadata.page_counts,
                swa_metadata.committed_tokens,
                buf,
                pt_slot_ids,
            )
        else:
            ops.build_mla_views_batch(
                layer_ring_ptrs=ptrs_t,
                cut_layer=eff_cut,
                swa_hist_slot_ids=swa_metadata.req_slot_ids,
                swa_early_valid_begin=eb,
                swa_early_valid_end=ee,
                swa_late_valid_begin=lb,
                swa_late_valid_end=le,
                swa_shared_curr_rings=curr_rings,
                swa_curr_slot_ids=curr_slot_ids,
                swa_hist_cap=int(swa_metadata.swa_ring_cap),
                swa_curr_cap=curr_cap,
                swa_hist_stride_bytes=int(swa_metadata.swa_ring_stride_bytes),
                swa_curr_stride_bytes=curr_stride,
                page_table=swa_metadata.page_table,
                page_counts=swa_metadata.page_counts,
                committed_tokens=swa_metadata.committed_tokens,
                views_out=buf,
            )
        if runs:
            # Keep the layer history and prefix tables intact. Build the
            # per-request current views once for all layers using native
            # record construction, preserving the packed MLA launch.
            offset, width = _shared_write_range(num_requests, num_layers)
            scratch = buf[scratch_start:]
            for run in runs:
                ix = run.requests
                count = run.rings.shape[0]
                ops.build_mla_views_batch(
                    layer_ring_ptrs=ptrs_t[:1],
                    cut_layer=1,
                    swa_hist_slot_ids=swa_metadata.req_slot_ids[ix],
                    swa_early_valid_begin=eb[ix],
                    swa_early_valid_end=ee[ix],
                    swa_late_valid_begin=None,
                    swa_late_valid_end=None,
                    swa_shared_curr_rings=run.rings,
                    swa_curr_slot_ids=curr_slot_ids[ix],
                    swa_hist_cap=int(swa_metadata.swa_ring_cap),
                    swa_curr_cap=run.cap,
                    swa_hist_stride_bytes=int(swa_metadata.swa_ring_stride_bytes),
                    swa_curr_stride_bytes=run.stride,
                    page_table=None,
                    page_counts=None,
                    committed_tokens=None,
                    views_out=scratch,
                )
                src, _ = _shared_write_range(count, 1)
                dst = offset + ix.start * width
                buf[dst : dst + count * width].copy_(scratch[src : src + count * width])
        if torch.cuda.is_current_stream_capturing():
            # A larger eager batch can replace the backend buffer before replay.
            swa_metadata.captured_mla_views = buf
        self._active_batch_views[id(swa_metadata)] = (buf, ptr_map, num_layers, shared_curr)

    def _bucket_shape(
        self,
        *,
        mode: int,
        long_kv: int,
        max_rows: int,
        max_visible: int,
        ctx_form: int,
        rows_per_req: int = 0,
    ) -> tuple[int, int]:
        bm64_env = (
            os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "auto")
            if mode == ops.MLA_MODE_PREFILL
            else ""
        )
        bp_key = (mode, long_kv, ctx_form, rows_per_req, bm64_env)
        bps = self._breakpoints.get(bp_key)
        if bps is None:
            bps = _sparse_mla_breakpoints(mode, long_kv, self.tp_size, ctx_form, rows_per_req)
            self._breakpoints[bp_key] = bps
        row_bps, ctx_bps = bps

        c_idx = max(0, bisect_right(ctx_bps, max_visible) - 1)
        vis_bucket = ctx_bps[c_idx] if ctx_bps else 1

        r_idx = max(0, bisect_right(row_bps, max_rows) - 1)
        pow2_rows = 1 << max(0, (max_rows - 1).bit_length())
        if r_idx + 1 < len(row_bps):
            interval_end = row_bps[r_idx + 1] - 1
            if interval_end - max_rows <= 64:
                row_bucket = interval_end
            else:
                row_bucket = min(interval_end, max(max_rows, pow2_rows))
        else:
            row_bucket = min(16640, max(max_rows, pow2_rows))
        return row_bucket, vis_bucket

    def _ensure_workspace(
        self,
        *,
        mode: int,
        long_kv: int,
        max_rows: int,
        max_visible: int,
        ctx_form: int,
        device: torch.device,
        num_requests: int = 0,
        ragged_verify: bool = False,
        max_rows_per_req: int = 0,
    ) -> tuple[torch.Tensor, int]:
        dev_idx = device.index if device.index is not None else 0
        # Propagate num_requests and max_rows_per_req for Verify/MTP so native plans
        # and >5-row / ragged-verify fallbacks match exact dispatch geometry.
        r_bucket = 0
        eff_num_requests = 0
        eff_max_r = max(0, int(max_rows_per_req))
        if mode in (ops.MLA_MODE_VERIFY, ops.MLA_MODE_MTP) and (num_requests > 0 or eff_max_r > 0):
            if num_requests > 0 and max_rows <= num_requests and not ragged_verify and eff_max_r <= 1:
                r_bucket = 1
                eff_num_requests = num_requests
            else:
                req_rows = (max_rows + num_requests - 1) // num_requests if num_requests > 0 else 0
                bound_rows = max(eff_max_r, req_rows)
                if ragged_verify and mode == ops.MLA_MODE_VERIFY and eff_max_r == 0:
                    bound_rows = max(ops.DRAFT_BLOCK_SIZE + 1, bound_rows)
                if bound_rows <= ops.DRAFT_BLOCK_SIZE:
                    r_bucket = 0 if bound_rows == ops.DRAFT_BLOCK_SIZE else bound_rows
                    eff_num_requests = num_requests if (r_bucket > 0 or ragged_verify or eff_max_r > 0) else 0
                else:
                    r_bucket = min(bound_rows, ops.DRAFT_BLOCK_SIZE + 1)
                    eff_num_requests = num_requests
        bm64_env = (
            os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "auto")
            if mode == ops.MLA_MODE_PREFILL
            else ""
        )
        fast_key = (
            mode,
            long_kv,
            max_rows,
            max_visible,
            eff_num_requests,
            dev_idx,
            bool(ragged_verify),
            eff_max_r,
            bm64_env,
        )
        cached = self._ws_dispatch_cache.get(fast_key)
        if cached is not None:
            return cached

        bp_r = r_bucket if r_bucket in (2, 3, 4, 6) else 0
        row_bucket, vis_bucket = self._bucket_shape(
            mode=mode,
            long_kv=long_kv,
            max_rows=max_rows,
            max_visible=max_visible,
            ctx_form=ctx_form,
            rows_per_req=bp_r,
        )
        if bp_r > 0:
            if row_bucket >= bp_r * (bp_r - 1) + 1:
                query_rows = row_bucket
                query_reqs = (row_bucket + bp_r - 1) // bp_r
            else:
                query_rows = max_rows
                query_reqs = num_requests
        elif eff_num_requests > 0:
            query_rows = max_rows
            query_reqs = eff_num_requests
        else:
            query_rows = row_bucket
            query_reqs = 0
        key = (
            mode,
            long_kv,
            self.tp_size,
            query_rows,
            vis_bucket,
            ctx_form,
            query_reqs,
            bool(ragged_verify),
            eff_max_r,
            bm64_env,
        )
        needed = self._plan_bytes.get(key)
        if needed is None:
            needed, flag_stride = _sparse_mla_workspace_info(
                mode,
                long_kv,
                self.tp_size,
                query_rows,
                vis_bucket,
                ctx_form,
                num_requests=query_reqs,
                ragged_verify=bool(ragged_verify),
                max_rows_per_req=eff_max_r,
            )
            self._plan_bytes[key] = needed
            self._plan_flag_stride[key] = flag_stride
        else:
            flag_stride = self._plan_flag_stride.get(key, 0)

        needed = max(needed, 256)
        flag_bytes = (
            ((max_rows * flag_stride + 255) // 256) * 256 if flag_stride > 0 else 0
        )
        if flag_bytes == 0 and self._shared_scratch_owner is not None:
            owner = self._shared_scratch_owner
            if _same_device(owner.device, device):
                prev_ws = getattr(owner, "shared_scratch", None)
                ws = owner.ensure_shared_scratch(needed)
                if prev_ws is not None and ws.data_ptr() != prev_ws.data_ptr():
                    self._ws_dispatch_cache.clear()
                self._workspace = ws
                res = (ws, vis_bucket)
                self._ws_dispatch_cache[fast_key] = res
                return res
        ws = self._workspaces_by_flag_bytes.get(flag_bytes)
        if ws is None or ws.device != device or ws.numel() < needed:
            capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            if capturing:
                # Never cache graph-pool allocations onto self; return a transient graph-local buffer.
                ws_tmp = torch.zeros((needed,), dtype=torch.uint8, device=device)
                return (ws_tmp, vis_bucket)
            # Zero-initialized once upon allocation; E3 last_cta arrival flags self-reset.
            new_ws = torch.zeros((needed,), dtype=torch.uint8, device=device)
            if ws is not None:
                self._retired_buffers.append(ws)
            self._workspaces_by_flag_bytes[flag_bytes] = new_ws
            self._ws_dispatch_cache.clear()
            ws = new_ws
            if flag_bytes == 0:
                self._workspace = ws
        res = (ws, vis_bucket)
        self._ws_dispatch_cache[fast_key] = res
        return res

    def _pack_topk(
        self,
        topk_indices: torch.Tensor,
        num_rows: int,
        topk_generation: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = topk_indices.shape[-1]
        device = topk_indices.device
        ptr = topk_indices.data_ptr()
        if topk_generation is not None:
            if self._packed_topk_gen != topk_generation:
                self._packed_topk_gen = topk_generation
                self._packed_topk_slots.clear()
            slot = self._packed_topk_slots.get((ptr, num_rows))
            if (
                slot is not None
                and slot[0].device == device
                and slot[0].shape[0] == num_rows
                and slot[0].shape[1] == width
            ):
                return slot
            # Separate slot buffer when a second slice (e.g. Mixed prefill after decode)
            # hits the same generation so neither overwrites the other.
            if len(self._packed_topk_slots) == 0:
                need_topk_alloc = (
                    self._topk_positions is None
                    or self._topk_positions.device != device
                    or self._topk_positions.shape[0] < num_rows
                    or self._topk_positions.shape[1] != width
                )
                if need_topk_alloc:
                    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                        pos_view = torch.empty((num_rows, width), dtype=torch.int32, device=device)
                        cnt_view = torch.empty((num_rows,), dtype=torch.int32, device=device)
                    else:
                        cap = max(num_rows, 256)
                        if self._topk_positions is not None:
                            self._retired_buffers.append(self._topk_positions)
                        if self._topk_counts is not None:
                            self._retired_buffers.append(self._topk_counts)
                        self._topk_positions = torch.empty((cap, width), dtype=torch.int32, device=device)
                        self._topk_counts = torch.empty((cap,), dtype=torch.int32, device=device)
                        pos_view = self._topk_positions[:num_rows]
                        cnt_view = self._topk_counts[:num_rows]
                else:
                    assert self._topk_positions is not None and self._topk_counts is not None
                    pos_view = self._topk_positions[:num_rows]
                    cnt_view = self._topk_counts[:num_rows]
            else:
                pos_view = torch.empty((num_rows, width), dtype=torch.int32, device=device)
                cnt_view = torch.empty((num_rows,), dtype=torch.int32, device=device)
            ops.pack_indexer_topk(topk_indices[:num_rows], pos_view, cnt_view)
            self._packed_topk_slots[(ptr, num_rows)] = (pos_view, cnt_view)
            self._packed_topk_cache_key = (topk_generation, ptr, num_rows)
            return pos_view, cnt_view

        need_topk_alloc = (
            self._topk_positions is None
            or self._topk_positions.device != device
            or self._topk_positions.shape[0] < num_rows
            or self._topk_positions.shape[1] != width
        )
        if need_topk_alloc:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                pos_view = torch.empty((num_rows, width), dtype=torch.int32, device=device)
                cnt_view = torch.empty((num_rows,), dtype=torch.int32, device=device)
            else:
                cap = max(num_rows, 256)
                if self._topk_positions is not None:
                    self._retired_buffers.append(self._topk_positions)
                if self._topk_counts is not None:
                    self._retired_buffers.append(self._topk_counts)
                self._topk_positions = torch.empty(
                    (cap, width), dtype=torch.int32, device=device
                )
                self._topk_counts = torch.empty((cap,), dtype=torch.int32, device=device)
                pos_view = self._topk_positions[:num_rows]
                cnt_view = self._topk_counts[:num_rows]
        else:
            assert self._topk_positions is not None and self._topk_counts is not None
            pos_view = self._topk_positions[:num_rows]
            cnt_view = self._topk_counts[:num_rows]
        ops.pack_indexer_topk(topk_indices[:num_rows], pos_view, cnt_view)
        self._packed_topk_cache_key = None
        return pos_view, cnt_view

    def prepare(
        self,
        *,
        max_rows: int,
        max_visible: int,
        device: torch.device,
        num_layers: int = 40,
    ) -> None:
        """Warm all reachable Sparse MLA plan templates and pre-size reusable zeroed workspaces.

        Pre-warms every ``(mode, long_kv, row_breakpoint_interval, vis_breakpoint)`` plan up
        to ``max_rows`` (plus ``swap_mr`` fallback templates) before CUDA Graph capture so
        neither ``prepare_sparse_mla_template`` nor workspace allocation ever occurs inside
        stream capture.
        """
        max_rows_clamped = max(1, min(int(max_rows), 16640))
        # Always cover kFullLongVisible (1024) so long-context Decode/Prefill never forces
        # post-capture reallocation of _workspaces_by_flag_bytes or shared_scratch.
        max_vis_clamped = max(1024, int(max_visible))
        eff_layers = max(40, int(num_layers))
        needed_by_flag: dict[int, int] = {0: 256}
        for mode in (
            ops.MLA_MODE_DECODE,
            ops.MLA_MODE_VERIFY,
            ops.MLA_MODE_MTP,
            ops.MLA_MODE_PREFILL,
        ):
            long_kinds = (
                (ops.LONG_KV_NONE,)
                if mode == ops.MLA_MODE_MTP
                else (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2)
            )
            for lk in long_kinds:
                r_variants = (
                    (0, 6, 4, 3, 2)
                    if mode in (ops.MLA_MODE_VERIFY, ops.MLA_MODE_MTP)
                    else (0,)
                )
                for r_per_req in r_variants:
                    bp_key = (mode, lk, ops.CTX_BF16_RAW, r_per_req)
                    bps = self._breakpoints.get(bp_key)
                    if bps is None:
                        bps = _sparse_mla_breakpoints(
                            mode, lk, self.tp_size, ops.CTX_BF16_RAW, r_per_req
                        )
                        self._breakpoints[bp_key] = bps
                    row_bps, ctx_bps = bps
                    vis_buckets = [cv for cv in ctx_bps if cv <= max_vis_clamped] or [
                        ctx_bps[0] if ctx_bps else 1
                    ]

                    intervals: list[tuple[int, int]] = []
                    if row_bps:
                        for idx, start in enumerate(row_bps):
                            if start > max_rows_clamped:
                                break
                            end = (
                                min(max_rows_clamped, row_bps[idx + 1] - 1)
                                if idx + 1 < len(row_bps)
                                else max_rows_clamped
                            )
                            if end >= start:
                                intervals.append((start, end))
                    if not intervals:
                        intervals.append((1, max_rows_clamped))

                    for vb in vis_buckets:
                        for start, end in intervals:
                            row_bucket, _ = self._bucket_shape(
                                mode=mode,
                                long_kv=lk,
                                max_rows=end,
                                max_visible=vb,
                                ctx_form=ops.CTX_BF16_RAW,
                                rows_per_req=r_per_req,
                            )
                            q_reqs_list: list[int] = [0]
                            if r_per_req > 0 and row_bucket >= r_per_req:
                                qr_val = (row_bucket + r_per_req - 1) // r_per_req
                                if qr_val != 0:
                                    q_reqs_list = (
                                        [qr_val, 0]
                                        if row_bucket >= r_per_req * (r_per_req - 1) + 1
                                        else [0, qr_val]
                                    )
                            for q_reqs in q_reqs_list:
                                ragged_opts = (
                                    (False, True)
                                    if (mode == ops.MLA_MODE_VERIFY and r_per_req in (0, 2, 3, 4, 6))
                                    else (False,)
                                )
                                for ragged_flag in ragged_opts:
                                    warm_max_r = (
                                        (ops.DRAFT_BLOCK_SIZE + 1)
                                        if ragged_flag
                                        else (r_per_req if r_per_req > 0 else 0)
                                    )
                                    warm_bm64 = (
                                        os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "auto")
                                        if mode == ops.MLA_MODE_PREFILL
                                        else ""
                                    )
                                    key = (
                                        mode,
                                        lk,
                                        self.tp_size,
                                        row_bucket,
                                        vb,
                                        ops.CTX_BF16_RAW,
                                        q_reqs,
                                        ragged_flag,
                                        warm_max_r,
                                        warm_bm64,
                                    )
                                    nbytes, flag_stride = _sparse_mla_workspace_info(
                                        mode,
                                        lk,
                                        self.tp_size,
                                        row_bucket,
                                        vb,
                                        ops.CTX_BF16_RAW,
                                        q_reqs,
                                        ragged_verify=ragged_flag,
                                        max_rows_per_req=warm_max_r,
                                    )
                                    self._plan_bytes[key] = nbytes
                                    self._plan_flag_stride[key] = flag_stride
                                    if flag_stride > 0:
                                        for r in range(start, end + 1):
                                            fb = ((r * flag_stride + 255) // 256) * 256
                                            needed_by_flag[fb] = max(
                                                needed_by_flag.get(fb, 256), nbytes
                                            )
                                    else:
                                        needed_by_flag[0] = max(needed_by_flag.get(0, 256), nbytes)

                            # Warm swap_mr -> rows_s16 fallback templates & workspace sizes for
                            # over-packed Verify/MTP callers (num_rows > num_requests * 5).
                            if (
                                r_per_req == 0
                                and mode in (ops.MLA_MODE_VERIFY, ops.MLA_MODE_MTP)
                                and end >= 60
                            ):
                                fb_candidates = {end}
                                for anchor in (64, 320, 640):
                                    if start <= anchor <= end:
                                        fb_candidates.add(anchor)
                                for fb_rows in fb_candidates:
                                    fb_nbytes, fb_stride = _sparse_mla_workspace_info(
                                        mode, lk, self.tp_size, fb_rows, vb, ops.CTX_BF16_RAW, 1,
                                        ragged_verify=False,
                                    )
                                    fb_key = (
                                        mode, lk, self.tp_size, fb_rows, vb,
                                        ops.CTX_BF16_RAW, 1, False,
                                    )
                                    self._plan_bytes[fb_key] = fb_nbytes
                                    self._plan_flag_stride[fb_key] = fb_stride
                                    if fb_stride > 0:
                                        fb_flag = ((fb_rows * fb_stride + 255) // 256) * 256
                                        needed_by_flag[fb_flag] = max(
                                            needed_by_flag.get(fb_flag, 256), fb_nbytes
                                        )
                                    else:
                                        needed_by_flag[0] = max(
                                            needed_by_flag.get(0, 256), fb_nbytes
                                        )
        for fb, nbytes in needed_by_flag.items():
            if fb == 0 and self._shared_scratch_owner is not None:
                owner = self._shared_scratch_owner
                if _same_device(owner.device, device):
                    self._workspace = owner.ensure_shared_scratch(nbytes)
                    continue
            ws = self._workspaces_by_flag_bytes.get(fb)
            if ws is None or ws.device != device or ws.numel() < nbytes:
                new_ws = torch.zeros((nbytes,), dtype=torch.uint8, device=device)
                if ws is not None:
                    self._retired_buffers.append(ws)
                self._workspaces_by_flag_bytes[fb] = new_ws
        if 0 in self._workspaces_by_flag_bytes:
            self._workspace = self._workspaces_by_flag_bytes[0]
        self._ws_dispatch_cache.clear()
        if device.type == "cuda":
            topk_cap = max(max_rows_clamped, 256)
            if (
                self._topk_positions is None
                or self._topk_positions.device != device
                or self._topk_positions.shape[0] < topk_cap
                or self._topk_positions.shape[1] != 512
            ):
                if self._topk_positions is not None:
                    self._retired_buffers.append(self._topk_positions)
                if self._topk_counts is not None:
                    self._retired_buffers.append(self._topk_counts)
                self._topk_positions = torch.empty((topk_cap, 512), dtype=torch.int32, device=device)
                self._topk_counts = torch.empty((topk_cap,), dtype=torch.int32, device=device)
            if ops.has_native_batch_mla_views():
                # Reserve topk_cap + 1 (StaticGraphStepBuffers req_cap = bucket_reqs + 1)
                # with shared_curr=True so Prefill staging never triggers post-capture growth.
                batch_bytes = ops.mla_batch_views_bytes(
                    topk_cap + 1, eff_layers, shared_curr=True
                )
                if batch_bytes > 0:
                    for idx in range(len(self._batch_views_bufs)):
                        cur = self._batch_views_bufs[idx]
                        if cur is None or cur.device != device or cur.numel() < batch_bytes:
                            if cur is not None:
                                self._retired_buffers.append(cur)
                            self._batch_views_bufs[idx] = torch.empty(
                                (batch_bytes,), dtype=torch.uint8, device=device
                            )
        self._prepared_max_rows = max(self._prepared_max_rows, max_rows_clamped)
        self._prepared_max_visible = max(self._prepared_max_visible, max_vis_clamped)
        self._prepared_device = device
        self._prepare_decode_shadow_buffers(
            max_rows=max_rows_clamped,
            device=device,
        )

    def _prepare_decode_shadow_buffers(
        self,
        *,
        max_rows: int,
        device: torch.device,
        max_reqs: int | None = None,
        splits: int | None = None,
    ) -> bool:
        if self.tp_size != 4 or device.type != "cuda":
            return False
        env = os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "auto").strip().lower()
        if env == "0":
            return False
        ns = getattr(torch.ops, "keel_deepseek_v41", None)
        if ns is None or not hasattr(ns, "mla_gather_topk_union_shadow_kv"):
            return False
        if torch.cuda.is_current_stream_capturing():
            return self._decode_shadow_kv is not None
        if env != "1" and max_rows < 1:
            return False
        max_u = int(os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_MAX_U", "2560"))
        max_u = max(512, ((max_u + 63) // 64) * 64)
        # Verify graphs include a sentinel in addition to the live requests.
        req_cap = max(
            136, int(max_reqs) if max_reqs is not None else min(max_rows, 256) + 1
        )
        need_rows = req_cap * max_u
        if (
            self._decode_shadow_kv is None
            or self._decode_shadow_kv.device != device
            or self._decode_shadow_kv.shape[0] < need_rows
        ):
            if self._decode_shadow_kv is not None:
                self._retired_buffers.append(self._decode_shadow_kv)
            self._decode_shadow_kv = torch.empty(
                (need_rows, ops.HEAD_DIM), dtype=torch.float16, device=device
            )
        if (
            self._decode_shadow_counts is None
            or self._decode_shadow_counts.device != device
            or self._decode_shadow_counts.numel() < req_cap
        ):
            if self._decode_shadow_counts is not None:
                self._retired_buffers.append(self._decode_shadow_counts)
            self._decode_shadow_counts = torch.empty(
                (req_cap,), dtype=torch.int32, device=device
            )
        if (
            self._decode_shadow_masks is None
            or self._decode_shadow_masks.device != device
            or self._decode_shadow_masks.numel() < need_rows
        ):
            if self._decode_shadow_masks is not None:
                self._retired_buffers.append(self._decode_shadow_masks)
            self._decode_shadow_masks = torch.empty(
                (need_rows,), dtype=torch.uint8, device=device
            )
        # Size split workspace for worst-case rows * splits (bounded by <= 132*5 = 660 rows*splits,
        # plus explicit caller request if larger).
        eff_splits = int(splits) if splits is not None else 2
        ws_rows = max(min(max_rows, 660), 330)
        ws_bytes = max(
            int(ns.mla_decode_shadow_split_workspace_bytes(4, ws_rows, eff_splits)),
            int(ns.mla_decode_shadow_split_workspace_bytes(4, max(1, min(max_rows, 85)), 16)),
        )
        if (
            self._decode_shadow_split_ws is None
            or self._decode_shadow_split_ws.device != device
            or self._decode_shadow_split_ws.numel() < ws_bytes
        ):
            if self._decode_shadow_split_ws is not None:
                self._retired_buffers.append(self._decode_shadow_split_ws)
            self._decode_shadow_split_ws = torch.empty(
                (ws_bytes,), dtype=torch.uint8, device=device
            )
        return True

    @staticmethod
    def _resolve_decode_shadow_req_shape(
        *,
        mode: int,
        num_rows: int,
        num_requests: int,
        swa_metadata: Any,
    ) -> tuple[int, int]:
        """Return ``(plan_requests, max_span_rows)`` without GPU synchronization.

        Static Verify/Decode graph buffers include a sentinel request slot
        (``req_cap = bucket_reqs + 1``) with zeroed ``query_start_loc_cpu``, while
        eager Verify populates actual ragged prefix sums in ``query_start_loc_cpu``.
        """
        if mode == ops.MLA_MODE_DECODE:
            return min(num_rows, num_requests), 1
        qsl_cpu = getattr(swa_metadata, "query_start_loc_cpu", None)
        if isinstance(qsl_cpu, torch.Tensor) and not qsl_cpu.is_cuda and qsl_cpu.numel() >= 2:
            diffs = qsl_cpu[1:] - qsl_cpu[:-1]
            max_r = int(diffs.max().item()) if diffs.numel() > 0 else 0
            if max_r > 0:
                return int(qsl_cpu.numel()) - 1, max_r
        ragged_verify = bool(
            mode == ops.MLA_MODE_VERIFY and getattr(swa_metadata, "ragged_verify", False)
        )
        mvq = int(getattr(swa_metadata, "max_verify_qlen", 0) or 0)
        if num_requests > 1 and (num_rows % (num_requests - 1)) == 0:
            span = num_rows // (num_requests - 1)
            if 1 <= span <= ops.MAX_VERIFY_WIDTH:
                bound = max(span, mvq)
                if ragged_verify:
                    bound = max(bound, ops.MAX_VERIFY_WIDTH)
                return num_requests - 1, bound
        inferred = (num_rows + num_requests - 1) // num_requests
        bound = max(inferred, mvq)
        if ragged_verify:
            bound = max(bound, ops.MAX_VERIFY_WIDTH)
        return num_requests, bound

    def _select_decode_shadow_plan(
        self,
        *,
        mode: int,
        num_rows: int,
        num_requests: int,
        ragged_verify: bool,
        max_span_rows: int | None = None,
    ) -> tuple[int, int, int] | None:
        """Select (head_groups, splits, eff_max_r) for TP4 Decode/Verify shadow MLA, or None."""
        env = os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "auto").strip().lower()
        if env == "0":
            return None
        if num_requests <= 0 or num_rows <= 0 or num_rows > num_requests * 6:
            return None
        rows_per_req = (
            int(max_span_rows)
            if (max_span_rows is not None and max_span_rows > 0)
            else (num_rows + num_requests - 1) // num_requests
        )
        if rows_per_req > 6:
            return None
        eff_max_r = (
            max(ops.DRAFT_BLOCK_SIZE + 1, rows_per_req)
            if (ragged_verify and (max_span_rows is None or max_span_rows <= 0))
            else rows_per_req
        )

        hg_env = os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_HG", "auto").strip().lower()
        splits_env = os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", "").strip()
        cluster_env = os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_CLUSTER", "auto").strip().lower()

        if env != "1":
            if mode != ops.MLA_MODE_VERIFY:
                return None
            min_b_raw = os.environ.get("KEEL_DEEPSEEK_V41_MLA_SHADOW_MIN_B", "").strip()
            min_b = max(1, int(min_b_raw)) if min_b_raw else 67
            # Auto regimes (TP4):
            # - B in [min_b, 256], R in {4, 5}: HG=1 fused <16,4,false> (2 consumer WGs, K=3)
            #   or <16,5,false> (3 consumer WGs, K=4) with aux_stream gather overlap.
            # - B in [57, min_b - 1], R == 5: HG=2 fused <8,6> (114..132 CTAs = 1 full SM wave)
            #   beats 3-wave SwapS16 across all 38 long-KV layers once gather is amortized per group.
            # - B in 56..66, R == 6: HG=2 fused <8,6>.
            # - Other (B, R) points stay on baseline SwapS16/RowsS16.
            if min_b <= num_requests <= 256 and rows_per_req in (4, 5) and eff_max_r <= 5:
                head_groups = 1
                splits = 1
            elif (
                not min_b_raw
                and 57 <= num_requests < min_b
                and rows_per_req == 5
                and eff_max_r <= 5
            ):
                head_groups = 2
                splits = 1
            elif 56 <= num_requests <= 66 and rows_per_req == 6:
                head_groups = 2
                splits = 1
            elif cluster_env == "1" and 1 <= num_requests <= 16 and rows_per_req <= 6:
                head_groups = 2
                splits = 8 if num_requests <= 8 else 4
            else:
                return None
        else:
            if eff_max_r == 6 or hg_env == "2":
                head_groups = 2
            elif hg_env == "1":
                head_groups = 1
            elif num_requests <= 66:
                head_groups = 2
            else:
                head_groups = 1

            if splits_env:
                splits = max(1, min(16, int(splits_env)))
            elif head_groups == 2:
                if num_requests >= 40:
                    splits = 1
                elif num_requests >= 17:
                    splits = 2
                elif num_requests >= 9:
                    splits = 4
                else:
                    splits = 8
            elif num_requests <= 66:
                splits = max(1, min(16, 132 // num_requests))
            else:
                splits = 1

        if splits_env:
            splits = max(1, min(16, int(splits_env)))
        if hg_env == "2":
            head_groups = 2
        elif hg_env == "1" and eff_max_r <= 5:
            head_groups = 1

        return head_groups, splits, eff_max_r

    def _ensure_decode_shadow_kv(
        self,
        *,
        mode: int,
        long_kv: int,
        num_rows: int,
        num_requests: int,
        mla_cache: torch.Tensor | None,
        latent_page_stride_bytes: int,
        tokens_per_page: int,
        swa_metadata: Any,
        packed_pos: torch.Tensor | None,
        packed_cnt: torch.Tensor | None,
        topk_generation: int | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int] | None:
        if (
            self.tp_size != 4
            or mode not in (ops.MLA_MODE_DECODE, ops.MLA_MODE_VERIFY)
            or long_kv == ops.LONG_KV_NONE
            or mla_cache is None
            or not mla_cache.is_cuda
            or packed_pos is None
            or packed_cnt is None
            or num_requests <= 0
            or num_rows <= 0
            or num_rows > num_requests * 6
        ):
            return None
        ns = getattr(torch.ops, "keel_deepseek_v41", None)
        if ns is None or not hasattr(ns, "mla_gather_topk_union_shadow_kv"):
            return None
        pt = swa_metadata.page_table
        pc = swa_metadata.page_counts
        if pt is None or pc is None or pt.numel() == 0:
            return None

        ragged_verify = bool(
            mode == ops.MLA_MODE_VERIFY and getattr(swa_metadata, "ragged_verify", False)
        )
        plan_reqs, max_span_rows = self._resolve_decode_shadow_req_shape(
            mode=mode,
            num_rows=num_rows,
            num_requests=num_requests,
            swa_metadata=swa_metadata,
        )
        plan = self._select_decode_shadow_plan(
            mode=mode,
            num_rows=num_rows,
            num_requests=plan_reqs,
            ragged_verify=ragged_verify,
            max_span_rows=max_span_rows,
        )
        if plan is None:
            return None
        head_groups, splits, eff_max_r = plan

        max_u_env = int(os.environ.get("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_MAX_U", "2560"))
        eff_max_u = min(eff_max_r * 512, max(512, ((max_u_env + 63) // 64) * 64))
        need_rows = num_requests * eff_max_u
        ws_splits = 1 if head_groups == 2 else splits
        need_ws = int(ns.mla_decode_shadow_split_workspace_bytes(4, num_rows, ws_splits))

        if not torch.cuda.is_current_stream_capturing():
            if (
                self._decode_shadow_kv is None
                or self._decode_shadow_kv.device != device
                or self._decode_shadow_kv.shape[0] < need_rows
                or self._decode_shadow_counts is None
                or self._decode_shadow_counts.numel() < num_requests
                or self._decode_shadow_masks is None
                or self._decode_shadow_masks.numel() < need_rows
                or self._decode_shadow_split_ws is None
                or self._decode_shadow_split_ws.numel() < need_ws
            ):
                self._prepare_decode_shadow_buffers(
                    max_rows=max(num_rows, self._prepared_max_rows),
                    device=device,
                    max_reqs=max(num_requests, 136),
                    splits=ws_splits,
                )
        if (
            self._decode_shadow_kv is None
            or self._decode_shadow_kv.device != device
            or self._decode_shadow_kv.shape[0] < need_rows
            or self._decode_shadow_counts is None
            or self._decode_shadow_counts.numel() < num_requests
            or self._decode_shadow_masks is None
            or self._decode_shadow_masks.numel() < need_rows
            or self._decode_shadow_split_ws is None
            or self._decode_shadow_split_ws.numel() < need_ws
        ):
            return None

        sh_kv = self._decode_shadow_kv[:need_rows]
        sh_cnt = self._decode_shadow_counts[:num_requests]
        sh_msk = self._decode_shadow_masks[:need_rows]
        sh_ws = self._decode_shadow_split_ws[:need_ws]

        cr = 2 if long_kv == ops.LONG_KV_C2 else 1
        cache_key = (
            topk_generation,
            int(mla_cache.data_ptr()),
            id(swa_metadata),
            int(packed_pos.data_ptr()),
            num_rows,
            num_requests,
            cr,
            eff_max_u,
        )
        if topk_generation is None or self._active_decode_shadow_key != cache_key:
            pt_slot_ids = (
                swa_metadata.req_slot_ids
                if getattr(swa_metadata, "page_table_mla_is_slot_indexed", False)
                else None
            )
            ns.mla_gather_topk_union_shadow_kv(
                mla_cache,
                int(latent_page_stride_bytes),
                pt,
                pc,
                swa_metadata.committed_tokens,
                swa_metadata.query_spans,
                packed_pos,
                packed_cnt,
                int(tokens_per_page),
                int(cr),
                int(eff_max_u),
                sh_kv,
                sh_cnt,
                sh_msk,
                pt_slot_ids,
                swa_metadata.device_rows,
                swa_metadata.device_requests,
                int(num_rows),
            )
            self._active_decode_shadow_key = cache_key if topk_generation is not None else None

        return sh_kv, sh_cnt, sh_msk, sh_ws, splits, head_groups, eff_max_r

    def try_pregather_decode_shadow_kv(
        self,
        *,
        mode_str: str,
        compress_ratio: int,
        num_rows: int,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        packed_pos: torch.Tensor | None,
        packed_cnt: torch.Tensor | None,
        topk_generation: int,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> bool:
        """Launch gather_topk_union on aux_stream immediately after Indexer score_topk."""
        if mode_str == "verify":
            mode = ops.MLA_MODE_VERIFY
        elif mode_str == "decode":
            mode = ops.MLA_MODE_DECODE
        else:
            return False
        long_kv = _compress_ratio_to_long_kv(compress_ratio, mla_cache)
        if long_kv == ops.LONG_KV_NONE or mla_cache is None or packed_pos is None or packed_cnt is None:
            return False
        num_requests = int(swa_metadata.req_slot_ids.numel())
        tokens_per_page = int(
            mla_metadata.block_size
            if mla_metadata is not None
            else swa_metadata.tokens_per_page
        )
        latent_page_stride_bytes = (
            int(mla_cache.stride(0))
            if mla_cache.ndim == 2
            else int(mla_cache.shape[1] * mla_cache.shape[2])
        )
        res = self._ensure_decode_shadow_kv(
            mode=mode,
            long_kv=long_kv,
            num_rows=num_rows,
            num_requests=num_requests,
            mla_cache=mla_cache,
            latent_page_stride_bytes=latent_page_stride_bytes,
            tokens_per_page=tokens_per_page,
            swa_metadata=swa_metadata,
            packed_pos=packed_pos[:num_rows],
            packed_cnt=packed_cnt[:num_rows],
            topk_generation=topk_generation,
            device=device,
        )
        if res is None:
            return False
        sh_kv, sh_cnt, sh_msk, _, _, _, _ = res
        sh_kv.record_stream(stream)
        sh_cnt.record_stream(stream)
        sh_msk.record_stream(stream)
        mla_cache.record_stream(stream)
        if swa_metadata.page_table is not None:
            swa_metadata.page_table.record_stream(stream)
        if swa_metadata.page_counts is not None:
            swa_metadata.page_counts.record_stream(stream)
        if swa_metadata.query_spans is not None:
            swa_metadata.query_spans.record_stream(stream)
        return True

    def _resolve_valid_range(
        self, swa_metadata: Any, layer_group: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_group == "draft":
            return swa_metadata.swa_draft_valid_begin, swa_metadata.swa_draft_valid_end
        if layer_group == "late":
            return swa_metadata.swa_late_valid_begin, swa_metadata.swa_late_valid_end
        return swa_metadata.swa_early_valid_begin, swa_metadata.swa_early_valid_end

    def _dispatch(
        self,
        *,
        mode: int,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        attn_sink: torch.Tensor,
        output: torch.Tensor,
        rope: torch.Tensor | None,
        layer_group: str,
        use_prefill_staging: bool,
        topk_generation: int | None = None,
        topk_positions: torch.Tensor | None = None,
        topk_counts: torch.Tensor | None = None,
        fp8_only: bool | None = None,
        dense_causal_long: bool = False,
    ) -> None:
        num_rows = q.shape[0]
        if num_rows == 0:
            return
        assert rope is not None, "Sm90NativeSparseMlaBackend requires rotary cos_sin_cache"

        long_kv = _compress_ratio_to_long_kv(compress_ratio, mla_cache)
        hist_valid_begin, hist_valid_end = self._resolve_valid_range(
            swa_metadata, layer_group
        )

        swa_hist_rings = swa_cache
        swa_hist_slot_ids = swa_metadata.req_slot_ids
        swa_hist_cap = int(swa_metadata.swa_ring_cap)
        swa_hist_stride_bytes = int(swa_metadata.swa_ring_stride_bytes)

        if use_prefill_staging and swa_metadata.prefill_swa_staging_rings is not None:
            swa_curr_rings = swa_metadata.prefill_swa_staging_rings
            swa_curr_slot_ids = swa_metadata.prefill_swa_staging_slot_ids
            swa_curr_cap = int(swa_metadata.prefill_swa_staging_cap)
            swa_curr_stride_bytes = int(swa_metadata.prefill_swa_staging_stride_bytes)
        else:
            swa_curr_rings = swa_hist_rings
            swa_curr_slot_ids = swa_hist_slot_ids
            swa_curr_cap = swa_hist_cap
            swa_curr_stride_bytes = swa_hist_stride_bytes

        packed_pos: torch.Tensor | None = None
        packed_cnt: torch.Tensor | None = None
        if long_kv != ops.LONG_KV_NONE:
            if topk_positions is not None and topk_counts is not None:
                packed_pos = topk_positions[:num_rows]
                packed_cnt = topk_counts[:num_rows]
            elif topk_indices is not None:
                packed_pos, packed_cnt = self._pack_topk(
                    topk_indices, num_rows, topk_generation=topk_generation
                )

        tokens_per_page = int(
            mla_metadata.block_size
            if mla_metadata is not None
            else swa_metadata.tokens_per_page
        )
        if mla_cache is not None:
            latent_page_stride_bytes = (
                int(mla_cache.stride(0))
                if mla_cache.ndim == 2
                else int(mla_cache.shape[1] * mla_cache.shape[2])
            )
        else:
            latent_page_stride_bytes = 0

        max_visible = max(
            ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
            int(swa_metadata.max_visible_tokens),
        )
        num_requests = int(swa_metadata.req_slot_ids.numel())
        ragged_verify = bool(
            mode == ops.MLA_MODE_VERIFY and getattr(swa_metadata, "ragged_verify", False)
        )
        trusted_max_r = 0
        if mode == ops.MLA_MODE_VERIFY:
            qsl_cpu = getattr(swa_metadata, "query_start_loc_cpu", None)
            if isinstance(qsl_cpu, torch.Tensor) and not qsl_cpu.is_cuda and qsl_cpu.numel() >= 2:
                diffs = qsl_cpu[1:] - qsl_cpu[:-1]
                obs_max_r = int(diffs.max().item()) if diffs.numel() > 0 else 0
                if obs_max_r > 0:
                    trusted_max_r = obs_max_r
            if trusted_max_r == 0:
                mvq = int(getattr(swa_metadata, "max_verify_qlen", 0) or 0)
                if ragged_verify:
                    # Without CPU prefix sums, static ragged Verify spans can reach MAX_VERIFY_WIDTH.
                    trusted_max_r = max(ops.MAX_VERIFY_WIDTH, mvq)
                elif mvq > 0:
                    trusted_max_r = mvq
        plan_mode = mode
        if (
            mode == ops.MLA_MODE_VERIFY
            and trusted_max_r > ops.DRAFT_BLOCK_SIZE + 1
            and num_rows <= num_requests * ops.MAX_VERIFY_WIDTH
        ):
            plan_mode = ops.MLA_MODE_DECODE
        workspace, vis_bucket = self._ensure_workspace(
            mode=plan_mode,
            long_kv=long_kv,
            max_rows=num_rows,
            max_visible=max_visible,
            ctx_form=ops.CTX_BF16_RAW,
            device=q.device,
            num_requests=num_requests,
            ragged_verify=ragged_verify,
            max_rows_per_req=trusted_max_r,
        )

        precomputed_views: torch.Tensor | None = None
        view_layer_index = 0
        view_num_layers = 0
        view_shared_curr = False
        batch_entry = self._active_batch_views.get(id(swa_metadata))
        if batch_entry is not None:
            bv_buf, ptr_map, bv_nl, bv_sc = batch_entry
            lidx = ptr_map.get(swa_hist_rings.data_ptr())
            if lidx is not None and bv_sc == bool(
                use_prefill_staging and swa_metadata.prefill_swa_staging_rings is not None
            ):
                precomputed_views = bv_buf
                view_layer_index = lidx
                view_num_layers = bv_nl
                view_shared_curr = bv_sc

        if (
            use_prefill_staging
            and getattr(swa_metadata, "staging_runs", ())
            and precomputed_views is None
        ):
            raise RuntimeError("compact SWA staging requires prepared MLA views")

        min_dual_rows = 17 if self.tp_size == 4 else 65
        min_fp8_only_rows = 17 if self.tp_size == 4 else 65
        eff_fp8_only = (
            self.fp8_only
            if fp8_only is None
            else bool(fp8_only and self.fp8_wo_handoff)
        )
        base_blk128 = (
            self.tp_size in (4, 8)
            and output.is_cuda
            and output.dtype == torch.bfloat16
            and (
                output.is_contiguous()
                or (eff_fp8_only and output.dim() == 3 and output.stride() == (0, 0, 0))
            )
            and output.storage_offset() == 0
            and (output.data_ptr() % 16) == 0
            and output.shape[0] == num_rows
            and (num_rows <= 512 or not torch.cuda.is_current_stream_capturing())
        )
        if base_blk128 and eff_fp8_only and num_rows >= min_fp8_only_rows:
            eff_ctx_form = CTX_FP8_BLK128
        elif base_blk128 and self.fp8_wo_handoff and num_rows >= min_dual_rows:
            eff_ctx_form = CTX_BF16_AND_FP8_BLK128
        else:
            eff_ctx_form = ops.CTX_BF16_RAW

        if output.stride() == (0, 0, 0) and eff_ctx_form != CTX_FP8_BLK128:
            raise ValueError("zero-stride MLA output requires an FP8-only handoff")

        shadow_tuple = self._ensure_shadow_kv(
            mode=mode,
            long_kv=long_kv,
            num_rows=num_rows,
            num_requests=num_requests,
            mla_cache=mla_cache,
            latent_page_stride_bytes=latent_page_stride_bytes,
            tokens_per_page=tokens_per_page,
            swa_metadata=swa_metadata,
            device=q.device,
            dense_causal_long=dense_causal_long,
        )
        if shadow_tuple is not None:
            shadow_kv, shadow_scales, shadow_req_offsets, shadow_req_lens = shadow_tuple
        else:
            shadow_kv = shadow_scales = shadow_req_offsets = shadow_req_lens = None

        decode_shadow_tuple = (
            None
            if trusted_max_r > 6
            else self._ensure_decode_shadow_kv(
                mode=plan_mode,
                long_kv=long_kv,
                num_rows=num_rows,
                num_requests=num_requests,
                mla_cache=mla_cache,
                latent_page_stride_bytes=latent_page_stride_bytes,
                tokens_per_page=tokens_per_page,
                swa_metadata=swa_metadata,
                packed_pos=packed_pos,
                packed_cnt=packed_cnt,
                topk_generation=topk_generation,
                device=q.device,
            )
        )
        if decode_shadow_tuple is not None:
            dsh_kv, dsh_cnt, dsh_msk, dsh_ws, dsh_splits, dsh_hg, dsh_max_r = decode_shadow_tuple
        else:
            dsh_kv = dsh_cnt = dsh_msk = dsh_ws = None
            dsh_splits = 1
            dsh_hg = 0
            dsh_max_r = 0

        pt_slot_ids = (
            swa_metadata.req_slot_ids
            if getattr(swa_metadata, "page_table_mla_is_slot_indexed", False)
            else None
        )
        if q.is_cuda and self.tp_size in (4, 8) and (
            pt_slot_ids is not None
            or dsh_kv is not None
            or ragged_verify
            or trusted_max_r > 0
        ):
            torch.ops.keel_deepseek_v41.sparse_mla_forward(
                plan_mode,
                long_kv,
                self.tp_size,
                eff_ctx_form,
                num_rows,
                vis_bucket,
                q,
                attn_sink,
                rope,
                swa_metadata.query_spans,
                swa_metadata.row_requests,
                swa_hist_rings,
                swa_hist_slot_ids,
                hist_valid_begin,
                hist_valid_end,
                swa_curr_rings,
                swa_curr_slot_ids,
                swa_hist_cap,
                swa_curr_cap,
                swa_hist_stride_bytes,
                swa_curr_stride_bytes,
                swa_metadata.page_table,
                swa_metadata.page_counts,
                swa_metadata.committed_tokens,
                tokens_per_page,
                mla_cache,
                latent_page_stride_bytes,
                packed_pos,
                packed_cnt,
                swa_metadata.query_tiles if mode == ops.MLA_MODE_PREFILL else None,
                swa_metadata.device_rows,
                swa_metadata.device_requests,
                workspace,
                output,
                None,
                None,
                precomputed_views,
                view_layer_index,
                view_num_layers,
                view_shared_curr,
                shadow_kv,
                shadow_scales,
                shadow_req_offsets,
                shadow_req_lens,
                bool(dense_causal_long and shadow_kv is not None),
                pt_slot_ids,
                dsh_kv,
                dsh_cnt,
                dsh_msk,
                dsh_ws,
                int(dsh_splits),
                ragged_verify,
                int(dsh_hg),
                int(dsh_max_r),
                int(trusted_max_r),
            )
        else:
            ops.sparse_mla_forward(
                mode=plan_mode,
                long_kv=long_kv,
                tp=self.tp_size,
                ctx_form=eff_ctx_form,
                max_rows=num_rows,
                max_visible=vis_bucket,
                q=q,
                sink=attn_sink,
                rope=rope,
                query_spans=swa_metadata.query_spans,
                row_requests=swa_metadata.row_requests,
                swa_hist_rings=swa_hist_rings,
                swa_hist_slot_ids=swa_hist_slot_ids,
                swa_hist_valid_begin=hist_valid_begin,
                swa_hist_valid_end=hist_valid_end,
                swa_curr_rings=swa_curr_rings,
                swa_curr_slot_ids=swa_curr_slot_ids,
                swa_hist_cap=swa_hist_cap,
                swa_curr_cap=swa_curr_cap,
                swa_hist_stride_bytes=swa_hist_stride_bytes,
                swa_curr_stride_bytes=swa_curr_stride_bytes,
                page_table=swa_metadata.page_table,
                page_counts=swa_metadata.page_counts,
                committed_tokens=swa_metadata.committed_tokens,
                tokens_per_page=tokens_per_page,
                latent_cache=mla_cache,
                latent_page_stride_bytes=latent_page_stride_bytes,
                topk_positions=packed_pos,
                topk_counts=packed_cnt,
                query_tiles=swa_metadata.query_tiles if mode == ops.MLA_MODE_PREFILL else None,
                device_rows=swa_metadata.device_rows,
                device_requests=swa_metadata.device_requests,
                workspace=workspace,
                out_bf16=output,
                precomputed_views=precomputed_views,
                view_layer_index=view_layer_index,
                view_num_layers=view_num_layers,
                view_shared_curr=view_shared_curr,
                shadow_kv=shadow_kv,
                shadow_scales=shadow_scales,
                shadow_req_offsets=shadow_req_offsets,
                shadow_req_lens=shadow_req_lens,
                dense_causal_long=bool(dense_causal_long and shadow_kv is not None),
            )

    def forward_prefill(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        window_size: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        prefill_chunk_size: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
        topk_positions: torch.Tensor | None = None,
        topk_counts: torch.Tensor | None = None,
        fp8_only: bool | None = None,
        dense_causal_long: bool = False,
    ) -> None:
        _ = (window_size, scale, n_local_heads, prefill_chunk_size)
        self._dispatch(
            mode=ops.MLA_MODE_PREFILL,
            q=q,
            swa_cache=swa_cache,
            mla_cache=mla_cache,
            swa_metadata=swa_metadata,
            mla_metadata=mla_metadata,
            topk_indices=topk_indices,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            output=output,
            rope=rope,
            layer_group=layer_group,
            use_prefill_staging=True,
            topk_generation=topk_generation,
            topk_positions=topk_positions,
            topk_counts=topk_counts,
            fp8_only=fp8_only,
            dense_causal_long=dense_causal_long,
        )

    def forward_decode(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
        topk_positions: torch.Tensor | None = None,
        topk_counts: torch.Tensor | None = None,
        fp8_only: bool | None = None,
    ) -> None:
        _ = (scale, n_local_heads)
        self._dispatch(
            mode=ops.MLA_MODE_DECODE,
            q=q,
            swa_cache=swa_cache,
            mla_cache=mla_cache,
            swa_metadata=swa_metadata,
            mla_metadata=mla_metadata,
            topk_indices=topk_indices,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            output=output,
            rope=rope,
            layer_group=layer_group,
            use_prefill_staging=False,
            topk_generation=topk_generation,
            topk_positions=topk_positions,
            topk_counts=topk_counts,
            fp8_only=fp8_only,
        )

    def forward_verify(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
        topk_positions: torch.Tensor | None = None,
        topk_counts: torch.Tensor | None = None,
        fp8_only: bool | None = None,
    ) -> None:
        _ = (scale, n_local_heads)
        self._dispatch(
            mode=ops.MLA_MODE_VERIFY,
            q=q,
            swa_cache=swa_cache,
            mla_cache=mla_cache,
            swa_metadata=swa_metadata,
            mla_metadata=mla_metadata,
            topk_indices=topk_indices,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            output=output,
            rope=rope,
            layer_group=layer_group,
            use_prefill_staging=False,
            topk_generation=topk_generation,
            topk_positions=topk_positions,
            topk_counts=topk_counts,
            fp8_only=fp8_only,
        )

    def forward_mtp(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        swa_metadata: Any,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        fp8_only: bool | None = None,
    ) -> None:
        _ = (scale, n_local_heads)
        self._dispatch(
            mode=ops.MLA_MODE_MTP,
            q=q,
            swa_cache=swa_cache,
            mla_cache=None,
            swa_metadata=swa_metadata,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=0,
            attn_sink=attn_sink,
            output=output,
            rope=rope,
            layer_group="draft",
            use_prefill_staging=False,
            fp8_only=fp8_only,
        )


class Sm100NativeNvfp4MlaBackend(SparseMlaBackend):
    """SM100 native NVFP4/MXFP8 FlashMLA backend."""

    outputs_post_inv_rope: bool = False

    def forward_prefill(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        window_size: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        prefill_chunk_size: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        from vllm.models.deepseek_v41.common.ops import (
            combine_topk_swa_indices,
            dequantize_and_gather_k_cache,
        )
        from vllm.utils.math_utils import round_up
        from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

        _ = (rope, layer_group, topk_generation)
        swa_only = compress_ratio == 0 or mla_cache is None
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        prefill_token_base = int(query_start_loc_cpu[num_decodes])

        top_k = 0 if swa_only or topk_indices is None else topk_indices.shape[-1]
        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=compress_ratio,
            prefill_chunk_size=prefill_chunk_size,
            has_compressed=not swa_only,
        )
        prefill_heads = n_local_heads if n_local_heads in (8, 16, 32) else q.shape[1]
        combined_topk = round_up(top_k + window_size, 128)

        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = torch.empty(
                (chunk_size, chunk_M, q.shape[-1]), dtype=torch.bfloat16, device=q.device
            )
            if not swa_only:
                assert mla_metadata is not None and mla_cache is not None
                block_table = mla_metadata.block_table[num_decodes:]
                dequantize_and_gather_k_cache(
                    kv,
                    mla_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=mla_metadata.block_size // compress_ratio,
                    offset=0,
                )

            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv,
                swa_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
            )

            q_start = int(query_start_loc_cpu[num_decodes + chunk_start]) - prefill_token_base
            q_end = int(query_start_loc_cpu[num_decodes + chunk_end]) - prefill_token_base
            chunk_q_len = q_end - q_start
            combined_indices_out = torch.empty(
                (chunk_q_len, combined_topk), dtype=torch.int32, device=q.device
            )
            combined_lens_out = torch.empty(
                (chunk_q_len,), dtype=torch.int32, device=q.device
            )
            prefill_topk = (
                topk_indices[num_decode_tokens : num_decode_tokens + num_prefill_tokens]
                if not swa_only and topk_indices is not None
                else torch.empty((num_prefill_tokens, 0), dtype=torch.int32, device=q.device)
            )
            combined_indices, combined_lens = combine_topk_swa_indices(
                prefill_topk[q_start:q_end],
                query_start_loc[num_decodes + chunk_start : num_decodes + chunk_end + 1],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                window_size,
                compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
                out=(combined_indices_out, combined_lens_out),
            )
            flash_mla_sparse_fwd(
                q=q[q_start:q_end, :prefill_heads],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=combined_indices.unsqueeze(1),
                sm_scale=scale,
                attn_sink=attn_sink[:prefill_heads],
                topk_length=combined_lens,
                out=output[q_start:q_end, :prefill_heads],
            )

    def forward_decode(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        from vllm.models.deepseek_v41.common.ops import (
            compute_global_topk_indices_and_lens,
        )
        from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache

        _ = (n_local_heads, rope, layer_group, topk_generation)
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        if num_decode_tokens == 0:
            return
        swa_only = compress_ratio == 0 or mla_cache is None

        extra_indices = None
        extra_lens = None
        if not swa_only:
            assert mla_metadata is not None and topk_indices is not None
            mla_block_size = mla_metadata.block_size // compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            global_idx, extra_lens = compute_global_topk_indices_and_lens(
                topk_indices[:num_decode_tokens],
                swa_metadata.token_to_req_indices[:num_decode_tokens],
                mla_metadata.block_table[:num_decodes],
                mla_block_size,
                is_valid,
            )
            extra_indices = global_idx.view(num_decode_tokens, 1, -1)

        tile_metadata = {
            0: swa_metadata.tile_sched_swaonly,
            1: swa_metadata.tile_sched_c1a,
            2: swa_metadata.tile_sched_c2a,
        }[compress_ratio]

        flash_mla_with_kvcache(
            q=q[:num_decode_tokens].unsqueeze(1),
            k_cache=swa_cache.unsqueeze(-2),
            block_table=None,
            head_dim_v=512,
            tile_scheduler_metadata=tile_metadata,
            cache_seqlens=None,
            is_fp8_kvcache=True,
            indices=swa_metadata.decode_swa_indices,
            topk_length=swa_metadata.decode_swa_lens,
            softmax_scale=scale,
            attn_sink=attn_sink,
            extra_k_cache=mla_cache.unsqueeze(-2) if not swa_only else None,
            extra_indices_in_kvcache=extra_indices,
            extra_topk_length=extra_lens,
            out=output[:num_decode_tokens].unsqueeze(1),
        )

    def forward_verify(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        mla_cache: torch.Tensor | None,
        swa_metadata: Any,
        mla_metadata: Any | None,
        topk_indices: torch.Tensor | None,
        compress_ratio: int,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
        layer_group: str = "early",
        topk_generation: int | None = None,
    ) -> None:
        self.forward_decode(
            q=q,
            swa_cache=swa_cache,
            mla_cache=mla_cache,
            swa_metadata=swa_metadata,
            mla_metadata=mla_metadata,
            topk_indices=topk_indices,
            compress_ratio=compress_ratio,
            scale=scale,
            attn_sink=attn_sink,
            n_local_heads=n_local_heads,
            output=output,
            rope=rope,
            layer_group=layer_group,
            topk_generation=topk_generation,
        )

    def forward_mtp(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        swa_metadata: Any,
        scale: float,
        attn_sink: torch.Tensor,
        n_local_heads: int,
        output: torch.Tensor,
        rope: torch.Tensor | None = None,
    ) -> None:
        self.forward_decode(
            q=q,
            swa_cache=swa_cache,
            mla_cache=None,
            swa_metadata=swa_metadata,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=0,
            scale=scale,
            attn_sink=attn_sink,
            n_local_heads=n_local_heads,
            output=output,
            rope=rope,
            layer_group="draft",
        )


def select_sparse_mla_backend(tp_size: int = 1) -> SparseMlaBackend:
    """Pick the default FP4-KV Sparse MLA backend for the active GPU architecture."""
    if current_platform.is_device_capability_family(100):
        return Sm100NativeNvfp4MlaBackend()
    return Sm90NativeSparseMlaBackend(tp_size=tp_size)
