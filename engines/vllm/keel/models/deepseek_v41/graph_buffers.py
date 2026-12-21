# SPDX-License-Identifier: Apache-2.0
"""Fixed-address step buffers and host staging rings for CUDA Graph replay."""

from __future__ import annotations

import os
from itertools import chain
from typing import Any

import torch

from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

from . import ops
from .adaptive_verify import adaptive_verify_min_batch
from .config import DeepSeekV41Config
from .step_context import (
    GATHER_FLAG_ADAPTIVE_VERIFY,
    GATHER_FLAG_COMPUTE_CONF_MASS,
    GATHER_FLAG_DEPENDENT_POS,
    GATHER_FLAG_PAGE_TABLE,
    GATHER_FLAG_READONLY_KV,
    GATHER_FLAG_ZERO_COPY_IDX_PT,
    GATHER_FLAG_ZERO_COPY_MLA_PT,
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    KeelMlaSourceMetadata,
    KeelSwaStepMetadata,
    LayerStepMetadata,
    _gather_op_arg_names,
    _gather_op_supports_separate_idx,
    _get_native_kv_op,
    _indexer_op_supports_req_slot_ids,
    _mla_views_supports_pt_slot_ids,
    _normalize_mode,
    _valid_members,
    max_seq_for_context_regime,
)
from .workspace import KIND_INDEX_K, KIND_MLA_LATENT, DeepSeekV41Workspace


def verify_draft_temperatures(
    slots: list[int],
    qlens: list[int],
    by_slot: dict[int, torch.Tensor] | None,
    temperatures: list[float],
) -> list[float]:
    """A dense zero-filled row is padding, never a uniform proposal."""
    if not by_slot:
        return [0.0] * len(slots)
    result = temperatures
    for b, slot in enumerate(slots):
        src = by_slot.get(slot)
        if src is None or src.shape[0] < qlens[b] - 1:
            if result is temperatures:
                result = temperatures.copy()
            result[b] = 0.0
    return result


def _pack_draft_temperature(value: float) -> float:
    return -1.0 if value < 0.0 else ops.effective_temperature(value)


class StaticGraphStepBuffers:
    """Fixed-address GPU static buffers + pre-wired ``LayerStepMetadata`` for CUDA Graph buckets.

    Supports bucket padding: active requests ``[0, B)`` and active rows ``[0, T)``
    are populated before each replay, while padded requests/rows map to a sentinel
    request slot with ``req_slot_ids == -1``, ``page_table == -1``, ``positions == 0``,
    and ``idx_slot_mapping == -1`` so no KV/SWA/C2/RNG state is ever mutated for
    padded entries.
    """

    _pack_verify_b1_and_copy_op: Any = None
    _max_seqs: int = 0
    _has_ws_pt: bool = False
    _ws_mla_lens: Any = None
    _ws_idx_lens: Any = None
    has_adaptive_plan: bool = False

    def __init__(
        self,
        *,
        mode: str,
        bucket_reqs: int,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        ctx_regime: int = 0,
        stochastic: bool = False,
        local_vocab_width: int = 0,
        enable_engram: bool = False,
        engram_n_hash_cols: int = 0,
        engram_head_dim: int = 0,
        verify_width: int | None = None,
        zero_copy_idx_pt: bool | None = None,
        ragged_verify: bool = False,
    ) -> None:
        self.mode = _normalize_mode(mode)
        self.bucket_reqs = int(bucket_reqs)
        self.cfg = cfg
        self.workspace = workspace
        self.device = workspace.device
        self.ctx_regime = int(ctx_regime)
        self.stochastic = bool(stochastic)
        self.local_vocab_width = int(local_vocab_width)
        self.ragged_verify = bool(ragged_verify and self.mode == "verify")
        self.has_adaptive_plan: bool = False

        if self.mode == "verify":
            max_vw = ops.MAX_VERIFY_WIDTH
            vw = ops.DRAFT_BLOCK_SIZE if verify_width is None else int(verify_width)
            if vw < 1 or vw > max_vw:
                raise ValueError(
                    f"StaticGraphStepBuffers verify_width must be in [1, {max_vw}], got {vw}"
                )
            self.verify_width = vw
            self.draft_mat_stride = max(vw, ops.DRAFT_BLOCK_SIZE)
        else:
            self.verify_width = ops.DRAFT_BLOCK_SIZE
            self.draft_mat_stride = ops.DRAFT_BLOCK_SIZE

        if self.mode == "decode":
            self.req_cap = self.bucket_reqs + 1
            self.sentinel_req = self.bucket_reqs
            self.row_cap = self.bucket_reqs
        elif self.mode == "mtp":
            self.req_cap = self.bucket_reqs
            self.sentinel_req = max(0, self.bucket_reqs - 1)
            self.row_cap = self.bucket_reqs * ops.DRAFT_BLOCK_SIZE
        elif self.mode == "verify":
            self.req_cap = self.bucket_reqs + 1
            self.sentinel_req = self.bucket_reqs
            self.row_cap = self.bucket_reqs * self.verify_width
        else:
            raise ValueError(f"StaticGraphStepBuffers unsupported mode: {mode!r}")

        dev = self.device
        is_cuda = dev.type == "cuda"
        self._is_hopper = is_cuda and torch.cuda.get_device_capability(dev)[0] == 9
        self._use_sm90_native = self._is_hopper and ops.has_native_op("sparse_mla_forward")

        self.max_pages_cap = (
            0
            if self.mode == "mtp"
            else max(
                64,
                (cfg.max_position_embeddings + cfg.page_tokens - 1) // cfg.page_tokens,
                int(getattr(workspace, "max_pages_cap", 0) or 0),
            )
        )
        self._ws_pt_version: int = int(getattr(workspace, "_slot_pt_version", 0))
        self._max_seqs: int = int(workspace.max_seqs)
        self._has_ws_pt: bool = hasattr(workspace, "slot_page_table_mla")
        self._ws_mla_lens = getattr(workspace, "_slot_mla_len", None)
        self._ws_idx_lens = getattr(workspace, "_slot_idx_len", None)

        # Core fixed-address GPU inputs & descriptors backed by ONE contiguous i32 buffer
        # and ONE contiguous i64 buffer so populate_* executes a single async H2D copy each.
        self.unique_crs: list[int] = []
        if self.mode != "mtp":
            for src_lid in cfg.kv_source_layer_ids:
                cr = cfg.layer_compress_ratio(src_lid)
                if cr not in self.unique_crs:
                    self.unique_crs.append(cr)

        self._bind_gather_ops(
            _get_native_kv_op("gather_step_workspace_state") if is_cuda else None,
            _get_native_kv_op("compute_adaptive_verify_plan")
            if is_cuda and self.mode == "verify" and self.req_cap <= 513
            else None,
        )
        self._pack_decode_op = _get_native_kv_op("pack_decode_pinned")
        self._pack_verify_op = _get_native_kv_op("pack_verify_pinned")
        self._pack_verify_b1_and_copy_op = (
            _get_native_kv_op("pack_verify_b1_and_copy") if is_cuda else None
        )
        self._pack_mtp_op = _get_native_kv_op("pack_mtp_pinned")
        self._write_pages_op = _get_native_kv_op("write_slot_pages_pinned")
        self._copy_and_record_op = (
            _get_native_kv_op("cuda_copy_and_record") if is_cuda else None
        )
        self._pack_mtp_supports_gather_flags = (
            "gather_flags" in _gather_op_arg_names(self._pack_mtp_op)
        )
        # Never share a single page_table across MLA and Indexer unless the active path
        # populates a dedicated Indexer page table (`page_table_idx`).
        self._supports_separate_idx_pt = (
            (not self._use_gpu_gather) or self._gather_supports_separate_idx
        )
        env_zc = os.environ.get("KEEL_DEEPSEEK_V41_ZERO_COPY_PT", "1").strip().lower()
        want_zc = (
            bool(zero_copy_idx_pt)
            if zero_copy_idx_pt is not None
            else (self.ctx_regime >= 1 and env_zc not in ("0", "false", "off"))
        )
        self._zero_copy_idx_pt = (
            want_zc
            and self.mode in ("decode", "verify")
            and self._use_gpu_gather
            and self._gather_supports_separate_idx
            and hasattr(workspace, "slot_page_table_idx")
            and workspace.slot_page_table_idx.shape[0] >= self.req_cap
            and _indexer_op_supports_req_slot_ids()
        )
        self._zero_copy_mla_pt = (
            want_zc
            and self.mode in ("decode", "verify")
            and self._use_gpu_gather
            and self._supports_separate_idx_pt
            and hasattr(workspace, "slot_page_table_mla")
            and workspace.slot_page_table_mla.shape[0] >= self.req_cap
            and _mla_views_supports_pt_slot_ids()
        )

        # Lay out contiguous int32 input slab:
        # [input_ids(row_cap), positions_i32(row_cap), row_requests(row_cap),
        #  req_slot_ids(req_cap), committed_tokens(req_cap), seq_lens(req_cap),
        #  new_ends(req_cap), page_counts(req_cap), query_spans(req_cap*3),
        #  query_start_loc(req_cap+1), device_rows(1), device_requests(1),
        #  gather_flags(1), input_source_flags(req_cap),
        #  mode_extra_i32, comp_seq_lens_by_cr(len(unique_crs)*req_cap)]
        mode_extra_i32 = (
            self.req_cap * 2
            if self.mode == "mtp"
            else (self.req_cap * self.draft_mat_stride if self.mode == "verify" else 0)
        )
        verify_anchors_i32 = self.req_cap if self.mode == "verify" else 0
        self._total_i32 = (
            self.row_cap * 3
            + self.req_cap * 5
            + self.req_cap * 3
            + (self.req_cap + 1)
            + 3
            + self.req_cap
            + mode_extra_i32
            + len(self.unique_crs) * self.req_cap
            + verify_anchors_i32
        )
        # Preserve the native packer's exact input sizes while sharing one DMA.
        metadata_words = self._total_i32 + 2 * self.req_cap + 2
        self._metadata = torch.zeros(metadata_words, dtype=torch.int32, device=dev)
        self._dev_i32 = self._metadata[:self._total_i32]
        o32 = 0
        self.input_ids = self._dev_i32[o32 : o32 + self.row_cap]
        o32 += self.row_cap
        self.positions_i32 = self._dev_i32[o32 : o32 + self.row_cap]
        o32 += self.row_cap
        self.row_requests = self._dev_i32[o32 : o32 + self.row_cap]
        self.row_requests.fill_(self.sentinel_req)
        o32 += self.row_cap
        self.req_slot_ids = self._dev_i32[o32 : o32 + self.req_cap]
        self.req_slot_ids.fill_(-1)
        o32 += self.req_cap
        self.committed_tokens = self._dev_i32[o32 : o32 + self.req_cap]
        o32 += self.req_cap
        self.seq_lens = self._dev_i32[o32 : o32 + self.req_cap]
        o32 += self.req_cap
        self.new_ends = self._dev_i32[o32 : o32 + self.req_cap]
        o32 += self.req_cap
        self.page_counts = self._dev_i32[o32 : o32 + self.req_cap]
        o32 += self.req_cap
        self.query_spans = self._dev_i32[o32 : o32 + self.req_cap * 3].view(self.req_cap, 3)
        o32 += self.req_cap * 3
        self.query_start_loc = self._dev_i32[o32 : o32 + self.req_cap + 1]
        o32 += self.req_cap + 1
        self.device_rows = self._dev_i32[o32 : o32 + 1]
        self.device_requests = self._dev_i32[o32 + 1 : o32 + 2]
        self.gather_flags = self._dev_i32[o32 + 2 : o32 + 3]
        o32 += 3
        self.input_source_flags = self._dev_i32[o32 : o32 + self.req_cap]
        o32 += self.req_cap
        if self.mode == "mtp":
            self.anchors: torch.Tensor | None = self._dev_i32[o32 : o32 + self.req_cap]
            o32 += self.req_cap
            self.anchor_positions: torch.Tensor | None = self._dev_i32[
                o32 : o32 + self.req_cap
            ]
            o32 += self.req_cap
            self.draft_mat: torch.Tensor | None = None
        elif self.mode == "verify":
            self.anchors = None
            self.anchor_positions = None
            self.draft_mat = self._dev_i32[
                o32 : o32 + self.req_cap * self.draft_mat_stride
            ].view(self.req_cap, self.draft_mat_stride)
            o32 += self.req_cap * self.draft_mat_stride
        else:
            self.anchors = None
            self.anchor_positions = None
            self.draft_mat = None

        self.comp_seq_lens_by_cr: dict[int, torch.Tensor] = {}
        for cr in self.unique_crs:
            self.comp_seq_lens_by_cr[cr] = self._dev_i32[o32 : o32 + self.req_cap]
            o32 += self.req_cap
        if self.mode == "verify":
            self.anchors = self._dev_i32[o32 : o32 + self.req_cap]
            o32 += self.req_cap
        assert o32 == self._total_i32

        # Fixed-address per-row int32 causal limits `(pos + 1) // cr` (0 on padded rows),
        # eliminating cross-step workspace caching (CUDA Graph UAF & stale pointer hazards).
        # - Decode: `comp_seq_lens_by_cr[cr][:row_cap]` is already exact with 0 on padded rows.
        # - Verify: fixed-address slab updated in-place inside `gather_workspace_state()`.
        self._verify_causal_limits_slab: torch.Tensor | None = None
        self.row_causal_limits_by_cr: dict[int, torch.Tensor] = {}
        if self.mode == "decode":
            for cr in self.unique_crs:
                self.row_causal_limits_by_cr[cr] = self.comp_seq_lens_by_cr[cr][: self.row_cap]
        elif self.mode == "verify" and self.unique_crs:
            self._verify_causal_limits_slab = torch.zeros(
                (len(self.unique_crs) * self.row_cap,), dtype=torch.int32, device=dev
            )
            for idx_cr, cr in enumerate(self.unique_crs):
                off_cr = idx_cr * self.row_cap
                self.row_causal_limits_by_cr[cr] = self._verify_causal_limits_slab[
                    off_cr : off_cr + self.row_cap
                ]

        # Fixed-address per-step adaptive Verify control & remap buffers (mode == "verify").
        if self.mode == "verify":
            self.adaptive_row_budget = self._metadata[-2:-1].fill_(self.row_cap)
            self.adaptive_min_survival = self._metadata[-1:].view(torch.float32)
            self.adaptive_engram_row_map: torch.Tensor | None = torch.arange(
                self.row_cap, dtype=torch.int32, device=dev
            )
            self._verify_out_slab: torch.Tensor | None = torch.zeros(
                (3 * self.req_cap + 2,), dtype=torch.int32, device=dev
            )
            self.verify_out: torch.Tensor | None = self._verify_out_slab[
                : 2 * self.req_cap
            ].view(2, self.req_cap)
            self.adaptive_selected_k: torch.Tensor | None = self._verify_out_slab[
                2 * self.req_cap : 3 * self.req_cap
            ]
            self.confidence_mass_out: torch.Tensor | None = self._verify_out_slab[
                3 * self.req_cap : 3 * self.req_cap + 2
            ]
        else:
            self.adaptive_row_budget = None
            self.adaptive_min_survival = None
            self.adaptive_engram_row_map = None
            self._verify_out_slab = None
            self.verify_out = None
            self.adaptive_selected_k = None
            self.confidence_mass_out = None

        # Contiguous int64 buffer populated on GPU inside gather_step_workspace_state
        # (or via H2D fallback on CPU / non-native builds).
        self._total_i64 = self.row_cap + self.req_cap + len(self.unique_crs) * self.row_cap
        self._dev_i64 = torch.zeros((self._total_i64,), dtype=torch.int64, device=dev)
        o64 = 0
        self.positions = self._dev_i64[o64 : o64 + self.row_cap]
        o64 += self.row_cap
        self.safe_slot_idx = self._dev_i64[o64 : o64 + self.req_cap]
        o64 += self.req_cap
        self.idx_slot_mapping_by_cr: dict[int, torch.Tensor] = {}
        for cr in self.unique_crs:
            view = self._dev_i64[o64 : o64 + self.row_cap]
            view.fill_(-1)
            self.idx_slot_mapping_by_cr[cr] = view
            o64 += self.row_cap
        assert o64 == self._total_i64

        self._cr1 = self.unique_crs[0] if len(self.unique_crs) >= 1 else 0
        self._cr2 = self.unique_crs[1] if len(self.unique_crs) >= 2 else 0
        self._idx_map_1 = self.idx_slot_mapping_by_cr[self._cr1] if self._cr1 else None
        self._idx_map_2 = self.idx_slot_mapping_by_cr[self._cr2] if self._cr2 else None

        if self.mode == "mtp":
            self.page_table = torch.empty((self.req_cap, 0), dtype=torch.int32, device=dev)
            self.page_table_idx = self.page_table
            self.page_counts_idx: torch.Tensor | None = None
        else:
            if self._zero_copy_mla_pt:
                # Zero-copy direct workspace MLA page table indexed by `req_slot_ids[req]`.
                self.page_table = workspace.slot_page_table_mla
            elif hasattr(workspace, "get_graph_page_table"):
                self.page_table = workspace.get_graph_page_table(
                    self.req_cap, self.max_pages_cap
                )
            else:
                self.page_table = torch.full(
                    (self.req_cap, self.max_pages_cap), -1, dtype=torch.int32, device=dev
                )
            if self._zero_copy_idx_pt:
                # Zero-copy direct workspace Indexer page table indexed by `req_slot_ids[req]`.
                self.page_table_idx = workspace.slot_page_table_idx
                self.page_counts_idx = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
            elif self._supports_separate_idx_pt:
                if hasattr(workspace, "get_graph_page_table_idx"):
                    self.page_table_idx = workspace.get_graph_page_table_idx(
                        self.req_cap, self.max_pages_cap
                    )
                else:
                    self.page_table_idx = torch.full(
                        (self.req_cap, self.max_pages_cap), -1, dtype=torch.int32, device=dev
                    )
                self.page_counts_idx = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
            else:
                self.page_table_idx = self.page_table
                self.page_counts_idx = None
        self.query_start_loc_cpu = torch.zeros((self.req_cap + 1,), dtype=torch.int32)
        self.is_valid = torch.ones((self.row_cap,), dtype=torch.bool, device=dev)

        self.engram_rows: torch.Tensor | None = None
        self.engram_mask: torch.Tensor | None = None
        if enable_engram and cfg.engram_layer_ids and engram_n_hash_cols > 0 and engram_head_dim > 0:
            engram_flat_dim = engram_n_hash_cols * engram_head_dim
            if hasattr(workspace, "get_graph_engram_rows"):
                self.engram_rows = workspace.get_graph_engram_rows(
                    len(cfg.engram_layer_ids), self.row_cap, engram_flat_dim
                )
            else:
                self.engram_rows = torch.zeros(
                    (len(cfg.engram_layer_ids), self.row_cap, engram_flat_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
            self.engram_mask = torch.zeros((self.row_cap,), dtype=torch.bool, device=dev)

        # Gathered inside graph from workspace via torch.index_select(..., out=...).
        self.swa_early_valid_begin = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        self.swa_early_valid_end = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        self.swa_late_valid_begin = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        self.swa_late_valid_end = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        self.swa_draft_valid_begin = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        self.swa_draft_valid_end = torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
        # Fixed-address prefix write-protection watermark (all zeros in normal serving;
        # filled with 0x3FFFFFFF during lossless CUDA Graph precapture so no KV page is written).
        self.req_cached_tokens: torch.Tensor | None = (
            torch.zeros((self.req_cap,), dtype=torch.int32, device=dev)
            if self.mode in ("decode", "verify")
            else None
        )
        self._req_cached_nonzero: bool = False

        # Sampling & output buffers (contiguous f32 slab for temperatures + draft_temperatures).
        self._dev_f32 = self._metadata[self._total_i32:-2].view(torch.float32)
        self.temperatures = self._dev_f32[: self.req_cap]
        self.draft_temperatures = self._dev_f32[self.req_cap :]
        self.rng_seed = torch.zeros((self.req_cap,), dtype=torch.int64, device=dev)
        self.rng_counter = torch.zeros((self.req_cap,), dtype=torch.int64, device=dev)

        # Fixed-address per-request draft sampling filters (mode == "mtp" & stochastic).
        if self.mode == "mtp" and self.stochastic:
            self._draft_filt_slab: torch.Tensor | None = torch.zeros(
                (3, self.req_cap), dtype=torch.int32, device=dev
            )
            self.draft_top_k: torch.Tensor | None = self._draft_filt_slab[0]
            self.draft_top_p: torch.Tensor | None = self._draft_filt_slab[1].view(
                torch.float32
            )
            self.draft_min_p: torch.Tensor | None = self._draft_filt_slab[2].view(
                torch.float32
            )
            self.draft_top_p.fill_(1.0)
            self._pin_draft_filt_ring: list[torch.Tensor] | None = [
                torch.zeros((3, self.req_cap), dtype=torch.int32, pin_memory=is_cuda)
                for _ in range(2)
            ]
            for _pf in self._pin_draft_filt_ring:
                _pf[1].view(torch.float32).fill_(1.0)
            self._draft_filt_dirty: bool = False
        else:
            self._draft_filt_slab = None
            self.draft_top_k = None
            self.draft_top_p = None
            self.draft_min_p = None
            self._pin_draft_filt_ring = None
            self._draft_filt_dirty = False

        self.tokens_out = (
            torch.zeros((self.row_cap,), dtype=torch.int32, device=dev)
            if self.mode == "decode"
            else None
        )
        self.draft_tokens_out = (
            torch.zeros((self.req_cap, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=dev)
            if self.mode == "mtp"
            else None
        )
        self.q_stats_out = (
            torch.zeros(
                (self.req_cap, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=dev
            )
            if self.mode == "mtp"
            else None
        )
        self.q_logits_out = (
            torch.empty(
                (self.row_cap, self.local_vocab_width), dtype=torch.float32, device=dev
            )
            if (self.mode == "mtp" and self.stochastic and self.local_vocab_width > 0)
            else None
        )

        self.q_stats = (
            torch.zeros(
                (self.req_cap, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=dev
            )
            if self.mode == "verify"
            else None
        )
        self.q_logits = (
            torch.zeros(
                (self.row_cap, self.local_vocab_width), dtype=torch.float32, device=dev
            )
            if (self.mode == "verify" and self.stochastic and self.local_vocab_width > 0)
            else None
        )
        self.q_logits_3d = (
            self.q_logits.view(self.bucket_reqs, self.verify_width, self.local_vocab_width)
            if self.q_logits is not None
            else None
        )

        # Pre-wire LayerStepMetadata once pointing directly to these fixed-address tensors.
        swa_ring_cap = int(getattr(workspace, "swa_ring_cap", cfg.swa_ring_capacity))
        swa_ring_stride = int(
            getattr(
                workspace,
                "swa_ring_stride_bytes",
                ops.align_up(swa_ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN),
            )
        )
        max_visible_tokens = max(
            ops.SLIDING_WINDOW + ops.MAX_VERIFY_SPEC_TOKENS,
            cfg.index_topk + cfg.sliding_window + ops.MAX_VERIFY_SPEC_TOKENS,
        )
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=dev)

        swa_meta = KeelSwaStepMetadata(
            query_spans=self.query_spans,
            row_requests=self.row_requests,
            req_slot_ids=self.req_slot_ids,
            page_table=self.page_table,
            page_counts=self.page_counts,
            committed_tokens=self.committed_tokens,
            tokens_per_page=cfg.page_tokens,
            device_rows=self.device_rows,
            device_requests=self.device_requests,
            swa_ring_cap=swa_ring_cap,
            swa_ring_stride_bytes=swa_ring_stride,
            swa_early_valid_begin=self.swa_early_valid_begin,
            swa_early_valid_end=self.swa_early_valid_end,
            swa_late_valid_begin=self.swa_late_valid_begin,
            swa_late_valid_end=self.swa_late_valid_end,
            swa_draft_valid_begin=self.swa_draft_valid_begin,
            swa_draft_valid_end=self.swa_draft_valid_end,
            max_visible_tokens=max_visible_tokens,
            req_cached_tokens=self.req_cached_tokens,
            slot_mapping=empty_i64,
            num_decodes=self.req_cap,
            num_decode_tokens=self.row_cap,
            num_prefill_tokens=0,
            seq_lens=self.seq_lens,
            query_start_loc=self.query_start_loc,
            query_start_loc_cpu=self.query_start_loc_cpu,
            is_valid_token=self.is_valid,
            token_to_req_indices=self.row_requests,
            page_table_idx_is_slot_indexed=self._zero_copy_idx_pt,
            page_table_mla_is_slot_indexed=self._zero_copy_mla_pt,
            ragged_verify=self.ragged_verify,
            max_verify_qlen=(
                ops.MAX_VERIFY_WIDTH
                if self.ragged_verify
                else (self.verify_width if self.mode == "verify" else 0)
            ),
        )

        mla_by_src: dict[int, KeelMlaSourceMetadata] = {}
        idx_by_src: dict[int, DeepseekV32IndexerMetadata] = {}
        rep_max_seq = max_seq_for_context_regime(cfg, self.ctx_regime)
        if self.mode != "mtp":
            for src_lid in cfg.kv_source_layer_ids:
                cr = cfg.layer_compress_ratio(src_lid)
                mla_by_src[src_lid] = KeelMlaSourceMetadata(
                    block_table=self.page_table,
                    slot_mapping=empty_i64,
                    block_size=cfg.page_tokens,
                )
                idx_by_src[src_lid] = DeepseekV32IndexerMetadata(
                    seq_lens=self.comp_seq_lens_by_cr[cr],
                    max_seq_len=rep_max_seq,
                    slot_mapping=self.idx_slot_mapping_by_cr[cr],
                    num_decodes=self.req_cap,
                    num_decode_tokens=self.row_cap,
                    num_prefills=0,
                    num_prefill_tokens=0,
                    decode=None,
                    prefill=None,
                    positions=self.positions_i32,
                    block_table=self.page_table_idx,
                )

        step_meta_causal_limits: dict[int, torch.Tensor] | None = None
        if self.mode == "decode" and self.row_causal_limits_by_cr:
            step_meta_causal_limits = dict(self.row_causal_limits_by_cr)
        elif self.mode == "verify" and self.row_causal_limits_by_cr and self.ctx_regime >= 1:
            if self.ctx_regime == 1:
                lim1 = self.row_causal_limits_by_cr.get(1)
                step_meta_causal_limits = {1: lim1} if lim1 is not None else None
            else:
                step_meta_causal_limits = dict(self.row_causal_limits_by_cr)

        self.step_meta = LayerStepMetadata(
            mode=self.mode,
            swa_metadata=swa_meta,
            mla_metadata_by_source=mla_by_src,
            compressor_metadata_by_source={},
            indexer_metadata_by_source=idx_by_src,
            prefill_plan=None,
            row_causal_limits_by_cr=step_meta_causal_limits,
        )
        self.indexer_attn_meta: dict[str, Any] = {
            f"layers.{src_lid}.attn.indexer.k_cache": meta
            for src_lid, meta in idx_by_src.items()
        }

        # 2-slot double-buffered pinned H2D staging ring + double-buffered pinned D2H outputs.
        self._pin_ring_size = 2
        self._pin_ring_idx = 0
        self._h2d_evs: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if is_cuda else None for _ in range(self._pin_ring_size)
        ]
        self._pin_metadata = [
            torch.zeros(metadata_words, dtype=torch.int32, pin_memory=is_cuda)
            for _ in range(self._pin_ring_size)
        ]
        self._pin_i32_ring = [buf[:self._total_i32] for buf in self._pin_metadata]
        self._pin_i64_ring = [
            torch.empty((self._total_i64,), dtype=torch.int64, pin_memory=is_cuda)
            for _ in range(self._pin_ring_size)
        ]
        self._pin_f32_ring = [
            buf[self._total_i32:-2].view(torch.float32) for buf in self._pin_metadata
        ]
        # Keep both ends of the contiguous metadata DMA fixed across replays.
        words = self._total_i32 + self.req_cap * (2 if self.mode == "mtp" else 1)
        self._sample_metadata = self._metadata[:words]
        self._pin_sample_metadata = [buf[:words] for buf in self._pin_metadata]
        self._metadata_views = [buf.numpy() for buf in self._pin_metadata]
        self._metadata_views_f32 = [v.view("float32") for v in self._metadata_views]
        self._pin_pt_ring: list[torch.Tensor | None] = [None] * self._pin_ring_size
        self._pin_pt_idx_ring: list[torch.Tensor | None] = [None] * self._pin_ring_size
        self._pin_pc_idx_ring: list[torch.Tensor] = [
            torch.zeros((self.req_cap,), dtype=torch.int32, pin_memory=is_cuda)
            for _ in range(self._pin_ring_size)
        ]
        self._d2h_idx = 0
        self._h2d_ev_ptrs: list[int] = [0] * self._pin_ring_size
        self._d2h_evs: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if is_cuda else None for _ in range(self._pin_ring_size)
        ]
        self._d2h_ev_ptrs: list[int] = [0] * self._pin_ring_size
        self._pin_tokens_out_ring = (
            [
                torch.empty((self.row_cap,), dtype=torch.int32, pin_memory=is_cuda)
                for _ in range(self._pin_ring_size)
            ]
            if self.mode == "decode"
            else None
        )
        self._pin_verify_out_slab_ring = (
            [
                torch.empty((3 * self.req_cap + 2,), dtype=torch.int32, pin_memory=is_cuda)
                for _ in range(self._pin_ring_size)
            ]
            if self.mode == "verify"
            else None
        )
        self._pin_verify_out_ring = (
            [
                buf[: 2 * self.req_cap].view(2, self.req_cap)
                for buf in self._pin_verify_out_slab_ring
            ]
            if self._pin_verify_out_slab_ring is not None
            else None
        )
        self._pin_draft_out_ring = (
            [
                torch.empty(
                    (self.req_cap, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, pin_memory=is_cuda
                )
                for _ in range(self._pin_ring_size)
            ]
            if self.mode == "mtp"
            else None
        )

        self._temps_all_zero: bool = True

    def _acquire_h2d_slot(self) -> int:
        slot = self._pin_ring_idx
        self._pin_ring_idx = (slot + 1) % self._pin_ring_size
        ev = self._h2d_evs[slot]
        if ev is not None and not ev.query():
            ev.synchronize()
        return slot

    def _copy_and_record_event(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        ev: torch.cuda.Event | None,
        ev_ptrs: list[int],
        slot: int,
    ) -> None:
        op = self._copy_and_record_op
        if op is not None and ev is not None:
            ptr = ev_ptrs[slot]
            if ptr != 0:
                op(dst, src, ptr)
                return
            op(dst, src, 0)
            ev.record(torch.cuda.current_stream(self.device))
            ev_ptrs[slot] = int(ev.cuda_event)
            return
        dst.copy_(src, non_blocking=True)
        if ev is not None:
            ev.record(torch.cuda.current_stream(self.device))

    def _record_h2d_slot(self, slot: int) -> None:
        ev = self._h2d_evs[slot]
        if ev is not None:
            ev.record(torch.cuda.current_stream(self.device))
            if self._h2d_ev_ptrs[slot] == 0:
                self._h2d_ev_ptrs[slot] = int(ev.cuda_event)

    def enqueue_d2h_tokens(
        self, num_reqs: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """Enqueue async pinned D2H of Decode ``tokens_out[:num_reqs]`` into the 2-slot ring."""
        assert self.tokens_out is not None and self._pin_tokens_out_ring is not None
        slot = self._d2h_idx
        self._d2h_idx = (slot + 1) % self._pin_ring_size
        ev = self._d2h_evs[slot]
        pin_out = self._pin_tokens_out_ring[slot][:num_reqs]
        self._copy_and_record_event(
            pin_out, self.tokens_out[:num_reqs], ev, self._d2h_ev_ptrs, slot
        )
        return pin_out, ev

    def enqueue_d2h_verify(
        self, num_reqs: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """Enqueue async pinned D2H of Verify ``verify_out[:, :num_reqs]`` into the 2-slot ring."""
        assert self.verify_out is not None and self._pin_verify_out_ring is not None
        slot = self._d2h_idx
        self._d2h_idx = (slot + 1) % self._pin_ring_size
        ev = self._d2h_evs[slot]
        # Copy the full contiguous (2, req_cap) slab (<= 1 KB) so PyTorch uses a
        # single async cudaMemcpyAsync; slicing [:, :num_reqs] before copy_ creates
        # a non-contiguous 2D view that falls back to a stream-synchronizing path.
        full_pin = self._pin_verify_out_ring[slot]
        self._copy_and_record_event(
            full_pin, self.verify_out, ev, self._d2h_ev_ptrs, slot
        )
        pin_out = full_pin[:, :num_reqs]
        return pin_out, ev

    def enqueue_d2h_verify_with_telemetry(
        self, num_reqs: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """Enqueue one contiguous async pinned D2H of verify_out + selected_k + confidence_mass."""
        assert (
            self._verify_out_slab is not None
            and self._pin_verify_out_slab_ring is not None
        )
        slot = self._d2h_idx
        self._d2h_idx = (slot + 1) % self._pin_ring_size
        ev = self._d2h_evs[slot]
        pin_slab = self._pin_verify_out_slab_ring[slot]
        self._copy_and_record_event(
            pin_slab, self._verify_out_slab, ev, self._d2h_ev_ptrs, slot
        )
        return pin_slab, ev

    def enqueue_d2h_draft(
        self, num_reqs: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """Enqueue async pinned D2H of MTP ``draft_tokens_out[:num_reqs]`` into the 2-slot ring."""
        assert self.draft_tokens_out is not None and self._pin_draft_out_ring is not None
        slot = self._d2h_idx
        self._d2h_idx = (slot + 1) % self._pin_ring_size
        ev = self._d2h_evs[slot]
        pin_out = self._pin_draft_out_ring[slot][:num_reqs]
        self._copy_and_record_event(
            pin_out, self.draft_tokens_out[:num_reqs], ev, self._d2h_ev_ptrs, slot
        )
        return pin_out, ev

    def enqueue_d2h_draft_no_event(self, num_reqs: int) -> torch.Tensor:
        """Enqueue async pinned D2H of MTP ``draft_tokens_out[:num_reqs]`` sharing a downstream event."""
        assert self.draft_tokens_out is not None and self._pin_draft_out_ring is not None
        slot = self._d2h_idx
        self._d2h_idx = (slot + 1) % self._pin_ring_size
        pin_out = self._pin_draft_out_ring[slot][:num_reqs]
        pin_out.copy_(self.draft_tokens_out[:num_reqs], non_blocking=True)
        return pin_out

    def refresh_comp_seq_lens(self) -> None:
        """Re-derive compressed Indexer sequence lengths from ``self.seq_lens`` on device."""
        for cr, c_t in self.comp_seq_lens_by_cr.items():
            if cr == 1:
                c_t.copy_(self.seq_lens)
            elif cr == 2:
                torch.bitwise_right_shift(self.seq_lens, 1, out=c_t)
            else:
                torch.div(self.seq_lens, cr, rounding_mode="trunc", out=c_t)

    def buffer_bytes(self) -> int:
        """Deterministic device byte footprint of this bucket's static graph buffers."""
        total = 0
        for t in (
            self._metadata,
            self._verify_causal_limits_slab,
            self._dev_i64,
            self.is_valid,
            self.engram_rows,
            self.engram_mask,
            self.swa_early_valid_begin,
            self.swa_early_valid_end,
            self.swa_late_valid_begin,
            self.swa_late_valid_end,
            self.swa_draft_valid_begin,
            self.swa_draft_valid_end,
            self.req_cached_tokens,
            self.page_counts_idx,
            self.rng_seed,
            self.rng_counter,
            self.tokens_out,
            self.draft_tokens_out,
            self.q_stats_out,
            self.q_logits_out,
            self.q_stats,
            self.q_logits,
            self._verify_out_slab,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def _sync_precapture_kv_guard(self) -> None:
        if self.req_cached_tokens is None:
            return
        if getattr(self.workspace, "_precapture_readonly_kv", False):
            if not self._req_cached_nonzero:
                self.req_cached_tokens.fill_(0x3FFF_FFFF)
                self._req_cached_nonzero = True
        elif self._req_cached_nonzero:
            self.req_cached_tokens.zero_()
            self._req_cached_nonzero = False

    def _copy_page_tables(
        self,
        member_slots: list[int],
        page_tables: dict[tuple[int, int], list[int]],
        *,
        ring_slot: int = 0,
    ) -> tuple[bool, list[int]]:
        """Populate active rows of ``self.page_table`` (and ``self.page_table_idx``) from explicit dict."""
        supports_sep = bool(getattr(self, "_supports_separate_idx_pt", False))
        readonly_kv = bool(getattr(self.workspace, "_precapture_readonly_kv", False))
        mla_rows = [page_tables.get((s, KIND_MLA_LATENT), []) for s in member_slots]
        idx_rows = [page_tables.get((s, KIND_INDEX_K), []) for s in member_slots]
        if not supports_sep and mla_rows != idx_rows and not readonly_kv:
            return False, []
        page_counts = [len(r) for r in mla_rows]
        idx_counts = [len(r) for r in idx_rows]
        width = max(page_counts, default=0)
        width_idx = max(idx_counts, default=0)
        if width > self.max_pages_cap or (supports_sep and width_idx > self.max_pages_cap):
            return False, []
        num_reqs = len(member_slots)
        # Explicit tables share graph slabs across buckets. The Indexer receives
        # the full row stride, including columns beyond the new live prefix.
        self.page_table.fill_(-1)
        if supports_sep and self.page_table_idx is not self.page_table:
            self.page_table_idx.fill_(-1)
        write_op = self._write_pages_op
        if width > 0 and num_reqs > 0:
            needed = num_reqs * width
            pin_pt = self._pin_pt_ring[ring_slot]
            if pin_pt is None or pin_pt.numel() < needed:
                pin_pt = torch.empty(
                    (max(needed, 256),),
                    dtype=torch.int32,
                    pin_memory=(self.device.type == "cuda"),
                )
                self._pin_pt_ring[ring_slot] = pin_pt
            pt_view = pin_pt[:needed].view(num_reqs, width)
            pt_view.fill_(-1)
            for i, pages in enumerate(mla_rows):
                if pages:
                    if write_op is not None:
                        write_op(pt_view[i], 0, pages)
                    else:
                        pt_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
            self.page_table[:num_reqs, :width].copy_(pt_view, non_blocking=True)

        if supports_sep and self.page_table_idx is not self.page_table:
            eff_idx_rows = (
                mla_rows
                if (readonly_kv and width_idx == 0 and width > 0)
                else idx_rows
            )
            eff_idx_counts = [len(r) for r in eff_idx_rows]
            eff_width_idx = max(eff_idx_counts, default=0)
            if eff_width_idx > 0 and num_reqs > 0:
                needed_idx = num_reqs * eff_width_idx
                pin_pt_idx = self._pin_pt_idx_ring[ring_slot]
                if pin_pt_idx is None or pin_pt_idx.numel() < needed_idx:
                    pin_pt_idx = torch.empty(
                        (max(needed_idx, 256),),
                        dtype=torch.int32,
                        pin_memory=(self.device.type == "cuda"),
                    )
                    self._pin_pt_idx_ring[ring_slot] = pin_pt_idx
                pt_idx_view = pin_pt_idx[:needed_idx].view(num_reqs, eff_width_idx)
                pt_idx_view.fill_(-1)
                for i, pages in enumerate(eff_idx_rows):
                    if pages:
                        if write_op is not None:
                            write_op(pt_idx_view[i], 0, pages)
                        else:
                            pt_idx_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
                self.page_table_idx[:num_reqs, :eff_width_idx].copy_(
                    pt_idx_view, non_blocking=True
                )
            if self.page_counts_idx is not None:
                pin_pc_idx = self._pin_pc_idx_ring[ring_slot]
                pin_pc_idx.zero_()
                if eff_idx_counts:
                    pin_pc_idx[:num_reqs] = torch.tensor(eff_idx_counts, dtype=torch.int32)
                self.page_counts_idx.copy_(pin_pc_idx, non_blocking=True)

        return True, page_counts

    def _bind_gather_ops(self, gather, plan) -> None:
        self._gather_op = gather
        self._adaptive_plan_op = plan
        plan_args = _gather_op_arg_names(plan)
        self._adaptive_plan_supports_mass = {
            "input_source_flags", "out_conf_mass"
        } <= plan_args
        self._adaptive_plan_supports_draft_end = "ws_draft_ve" in plan_args
        self._use_gpu_gather = gather is not None and len(self.unique_crs) <= 2
        self._gather_supports_separate_idx = _gather_op_supports_separate_idx(gather)
        args = _gather_op_arg_names(gather)
        self._gather_supports_causal_limits = {
            "out_causal_lim_1", "out_causal_lim_2", "sentinel_req"
        } <= args
        self._gather_supports_dependent_pos = {
            "out_committed_tokens", "out_seq_lens", "out_anchor_positions", "vocab_size"
        } <= args
        self._gather_supports_lengths = {
            "out_new_ends", "out_comp_seq_lens_c1", "out_comp_seq_lens_c2"
        } <= args

    def gather_workspace_state(self, *, gather_q_stats: bool = False) -> None:
        """Graph-capturable fused device gather of SWA ranges, RNG, page tables, and GPU-resident inputs."""
        ws = self.workspace
        if self._use_gpu_gather and self._gather_op is not None:
            is_mtp = self.mode == "mtp"
            ws_conf = getattr(ws, "draft_confidence_probs", None)
            ran_adaptive_plan = bool(
                self.mode == "verify"
                and self._adaptive_plan_op is not None
                and ws_conf is not None
                and self.adaptive_row_budget is not None
                and self.adaptive_min_survival is not None
                and (
                    self.ragged_verify
                    or self.bucket_reqs >= 5
                    or adaptive_verify_min_batch() <= self.bucket_reqs
                )
            )
            self.has_adaptive_plan = ran_adaptive_plan
            if ran_adaptive_plan:
                plan_args: list[Any] = [
                    self.req_slot_ids,
                    self.device_requests,
                    self.gather_flags,
                    ws_conf,
                    self.committed_tokens,
                    self.adaptive_row_budget,
                    self.adaptive_min_survival,
                    self.query_spans,
                    self.row_requests,
                    self.positions_i32,
                    self.device_rows,
                    self.seq_lens,
                    self.new_ends,
                    self.query_start_loc,
                    self.comp_seq_lens_by_cr.get(1),
                    self.comp_seq_lens_by_cr.get(2),
                    self.adaptive_engram_row_map,
                    self.adaptive_selected_k,
                    int(self.sentinel_req),
                ]
                if self._adaptive_plan_supports_mass:
                    plan_args.extend(
                        (
                            self.input_source_flags,
                            self.confidence_mass_out,
                        )
                    )
                    if self._adaptive_plan_supports_draft_end:
                        plan_args.append(ws.swa_draft_valid_end)
                self._adaptive_plan_op(*plan_args)
            fused_lim1 = (
                self.row_causal_limits_by_cr.get(1)
                if (
                    self._gather_supports_causal_limits
                    and self.mode == "verify"
                    and self.ctx_regime >= 1
                    and self.row_causal_limits_by_cr
                )
                else None
            )
            fused_lim2 = (
                self.row_causal_limits_by_cr.get(2)
                if (
                    self._gather_supports_causal_limits
                    and self.mode == "verify"
                    and self.ctx_regime >= 2
                    and self.row_causal_limits_by_cr
                )
                else None
            )
            gather_args: list[Any] = [
                self.req_slot_ids,
                self.positions_i32,
                self.row_requests,
                self.query_spans,
                self.device_rows,
                self.device_requests,
                self.gather_flags,
                self.input_source_flags,
                None if is_mtp else ws.swa_early_valid_begin,
                None if is_mtp else ws.swa_early_valid_end,
                None if is_mtp else ws.swa_late_valid_begin,
                None if is_mtp else ws.swa_late_valid_end,
                ws.swa_draft_valid_begin,
                ws.swa_draft_valid_end,
                ws.rng_seed if (not is_mtp or self.stochastic) else None,
                ws.rng_counter if (not is_mtp or self.stochastic) else None,
                ws.draft_q_stats if (gather_q_stats and self.q_stats is not None) else None,
                ws.last_sampled_tokens,
                ws.draft_tokens,
                None if is_mtp else getattr(ws, "slot_page_table_mla", None),
                None if is_mtp else getattr(ws, "slot_page_table_idx", None),
                None if is_mtp else getattr(ws, "slot_page_counts", None),
                None if is_mtp else getattr(ws, "slot_page_counts_idx", None),
                self.safe_slot_idx,
                self.positions,
                self.input_ids,
                self.anchors,
                self.draft_mat,
                None if is_mtp else self.swa_early_valid_begin,
                None if is_mtp else self.swa_early_valid_end,
                None if is_mtp else self.swa_late_valid_begin,
                None if is_mtp else self.swa_late_valid_end,
                self.swa_draft_valid_begin,
                self.swa_draft_valid_end,
                self.rng_seed if (not is_mtp or self.stochastic) else None,
                self.rng_counter if (not is_mtp or self.stochastic) else None,
                self.q_stats if (gather_q_stats and self.q_stats is not None) else None,
                None if is_mtp else self.page_table,
                None if is_mtp else self.page_counts,
                None if is_mtp else self._idx_map_1,
                int(self._cr1),
                None if is_mtp else self._idx_map_2,
                int(self._cr2),
                int(self.cfg.page_tokens),
            ]
            if self._gather_supports_separate_idx:
                gather_args.extend(
                    (
                        None if is_mtp else self.page_table_idx,
                        None if is_mtp else self.page_counts_idx,
                    )
                )
            if self._gather_supports_causal_limits:
                gather_args.extend(
                    (
                        fused_lim1,
                        fused_lim2,
                        int(self.sentinel_req),
                    )
                )
            if self._gather_supports_dependent_pos:
                gather_args.extend(
                    (
                        self.committed_tokens if (is_mtp or self.mode == "verify") else None,
                        self.seq_lens if (is_mtp or self.mode == "verify") else None,
                        self.anchor_positions if is_mtp else None,
                        int(self.cfg.vocab_size),
                    )
                )
                if self._gather_supports_lengths:
                    gather_args.extend((
                        None if is_mtp else self.new_ends,
                        None if is_mtp else self.comp_seq_lens_by_cr.get(1),
                        None if is_mtp else self.comp_seq_lens_by_cr.get(2),
                    ))
            self._gather_op(*gather_args)
            if not self._gather_supports_causal_limits:
                self._refresh_verify_causal_limits()
            elif (
                self.mode == "verify"
                and self.ctx_regime >= 2
                and self.row_causal_limits_by_cr
                and any(cr not in (1, 2) for cr in self.row_causal_limits_by_cr)
            ):
                self._refresh_verify_causal_limits(skip_cr12=True)
            return

        # Fallback path for CPU or builds without native gather_step_workspace_state.
        idx = self.safe_slot_idx
        if self.mode == "mtp":
            torch.index_select(ws.swa_draft_valid_begin, 0, idx, out=self.swa_draft_valid_begin)
            torch.index_select(ws.swa_draft_valid_end, 0, idx, out=self.swa_draft_valid_end)
            if self.stochastic:
                torch.index_select(ws.rng_seed, 0, idx, out=self.rng_seed)
                torch.index_select(ws.rng_counter, 0, idx, out=self.rng_counter)
            return

        torch.index_select(ws.swa_early_valid_begin, 0, idx, out=self.swa_early_valid_begin)
        torch.index_select(ws.swa_early_valid_end, 0, idx, out=self.swa_early_valid_end)
        torch.index_select(ws.swa_late_valid_begin, 0, idx, out=self.swa_late_valid_begin)
        torch.index_select(ws.swa_late_valid_end, 0, idx, out=self.swa_late_valid_end)
        torch.index_select(ws.swa_draft_valid_begin, 0, idx, out=self.swa_draft_valid_begin)
        torch.index_select(ws.swa_draft_valid_end, 0, idx, out=self.swa_draft_valid_end)
        torch.index_select(ws.rng_seed, 0, idx, out=self.rng_seed)
        torch.index_select(ws.rng_counter, 0, idx, out=self.rng_counter)
        if gather_q_stats and self.q_stats is not None:
            torch.index_select(ws.draft_q_stats, 0, idx, out=self.q_stats)
        self._refresh_verify_causal_limits()

    def _refresh_verify_causal_limits(self, *, skip_cr12: bool = False) -> None:
        """Update fixed-address Verify per-row causal limits in-graph (0 for padded rows)."""
        if self.mode != "verify" or self.ctx_regime < 1 or not self.row_causal_limits_by_cr:
            return
        lim1 = self.row_causal_limits_by_cr.get(1)
        if not skip_cr12 and lim1 is not None:
            torch.add(self.positions_i32, 1, out=lim1)
            lim1.clamp_min_(0)
            lim1.masked_fill_(self.row_requests.eq(self.sentinel_req), 0)
        if self.ctx_regime >= 2:
            lim2 = self.row_causal_limits_by_cr.get(2)
            if not skip_cr12 and lim2 is not None:
                if lim1 is not None:
                    torch.bitwise_right_shift(lim1, 1, out=lim2)
                else:
                    torch.add(self.positions_i32, 1, out=lim2)
                    lim2.clamp_min_(0)
                    lim2.masked_fill_(self.row_requests.eq(self.sentinel_req), 0)
                    lim2.bitwise_right_shift_(1)
            for cr, dst in self.row_causal_limits_by_cr.items():
                if cr in (1, 2):
                    continue
                if lim1 is not None:
                    torch.div(lim1, cr, rounding_mode="trunc", out=dst)
                else:
                    torch.add(self.positions_i32, 1, out=dst)
                    dst.clamp_min_(0)
                    dst.masked_fill_(self.row_requests.eq(self.sentinel_req), 0)
                    torch.div(dst, cr, rounding_mode="trunc", out=dst)

    def populate_decode(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        flat_tokens: list[int],
        temperatures: list[float],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        input_source_flags: list[int] | None = None,
    ) -> bool:
        """Populate fixed-address Decode buffers via a single coalesced pinned H2D copy."""
        self.decode_rejection: str | None = None
        num_reqs = len(member_slots)
        if num_reqs > self.bucket_reqs:
            self.decode_rejection = "decode_batch_capacity"
            return False
        if not _valid_members(
            self.workspace.max_seqs, member_slots, member_positions,
            temperatures, input_source_flags,
        ):
            self.decode_rejection = "decode_member_layout"
            return False
        ws = self.workspace
        readonly_kv = bool(getattr(ws, "_precapture_readonly_kv", False))
        supports_sep = bool(getattr(self, "_supports_separate_idx_pt", False))
        use_ws_pt = (
            page_tables is None
            and self._use_gpu_gather
            and hasattr(ws, "slot_page_table_mla")
        )
        if use_ws_pt:
            if not supports_sep and not (
                ws.slots_have_identical_mla_idx(member_slots)
                or readonly_kv
            ):
                self.decode_rejection = "decode_mla_index_mismatch"
                return False
            if ws.max_slot_pages(member_slots) > self.max_pages_cap:
                self.decode_rejection = "decode_page_capacity"
                return False
            if int(getattr(ws, "_slot_pt_version", 0)) != int(
                getattr(self, "_ws_pt_version", 0)
            ):
                self.decode_rejection = "decode_page_table_reallocated"
                return False
        if (self._zero_copy_idx_pt or self._zero_copy_mla_pt) and not use_ws_pt:
            self.decode_rejection = "decode_zero_copy_requires_ws_pt"
            return False
        self._sync_precapture_kv_guard()

        ring_slot = self._acquire_h2d_slot()
        pin_i32 = self._pin_i32_ring[ring_slot]
        pin_f32 = self._pin_f32_ring[ring_slot]

        gather_flags = (
            (GATHER_FLAG_PAGE_TABLE if use_ws_pt else 0)
            | (GATHER_FLAG_READONLY_KV if readonly_kv else 0)
            | (GATHER_FLAG_ZERO_COPY_IDX_PT if (use_ws_pt and self._zero_copy_idx_pt) else 0)
            | (GATHER_FLAG_ZERO_COPY_MLA_PT if (use_ws_pt and self._zero_copy_mla_pt) else 0)
        )
        page_counts_arg: list[int] = []
        if not use_ws_pt:
            if page_tables is None:
                page_tables = {}
                if hasattr(ws, "_pin_slot_pt_mla"):
                    for s in member_slots:
                        nm = ws._slot_mla_len[s]
                        ni = ws._slot_idx_len[s]
                        page_tables[(s, KIND_MLA_LATENT)] = (
                            ws._pin_slot_pt_mla[s, :nm].tolist() if nm > 0 else []
                        )
                        page_tables[(s, KIND_INDEX_K)] = (
                            ws._pin_slot_pt_idx[s, :ni].tolist() if ni > 0 else []
                        )
            ok, page_counts_arg = self._copy_page_tables(
                member_slots, page_tables, ring_slot=ring_slot
            )
            if not ok:
                self.decode_rejection = "decode_explicit_page_table"
                return False

        req_cap = self.req_cap
        row_cap = self.row_cap
        sent = self.sentinel_req
        src_flags_arg = input_source_flags if input_source_flags is not None else []
        all_zero_temps = all(t == 0.0 for t in temperatures)
        need_f32 = not (all_zero_temps and self._temps_all_zero)

        if self._pack_decode_op is not None and self._use_gpu_gather:
            self._pack_decode_op(
                pin_i32,
                pin_f32 if need_f32 else None,
                member_slots,
                member_positions,
                flat_tokens,
                temperatures,
                src_flags_arg,
                self.unique_crs,
                req_cap,
                row_cap,
                sent,
                gather_flags,
                page_counts_arg,
            )
            if need_f32:
                self._copy_and_record_event(
                    self._sample_metadata,
                    self._pin_sample_metadata[ring_slot],
                    self._h2d_evs[ring_slot],
                    self._h2d_ev_ptrs,
                    ring_slot,
                )
                self._temps_all_zero = all_zero_temps
            else:
                self._copy_and_record_event(
                    self._dev_i32,
                    pin_i32,
                    self._h2d_evs[ring_slot],
                    self._h2d_ev_ptrs,
                    ring_slot,
                )
            return True

        # Python fallback (CPU / non-native builds).
        pad_rows = row_cap - num_reqs
        pad_reqs = req_cap - num_reqs
        pos_h = list(member_positions) + [0] * pad_rows
        seq_lens_h = [p + 1 for p in member_positions] + [0] * pad_reqs
        qsl_h = list(range(num_reqs + 1)) + [num_reqs] * pad_reqs

        flat_i32: list[int] = []
        flat_i32.extend(flat_tokens)
        flat_i32.extend([0] * pad_rows)
        flat_i32.extend(pos_h)
        flat_i32.extend(range(num_reqs))
        flat_i32.extend([sent] * pad_rows)
        flat_i32.extend(member_slots)
        flat_i32.extend([-1] * pad_reqs)
        flat_i32.extend(member_positions)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(seq_lens_h)
        flat_i32.extend(seq_lens_h)
        flat_i32.extend(page_counts_arg if page_counts_arg else [0] * num_reqs)
        flat_i32.extend([0] * pad_reqs)
        for b in range(num_reqs):
            flat_i32.extend((b, 1, member_positions[b]))
        flat_i32.extend([0] * (3 * pad_reqs))
        flat_i32.extend(qsl_h)
        flat_i32.append(num_reqs)
        flat_i32.append(num_reqs)
        flat_i32.append(gather_flags)
        flat_i32.extend(src_flags_arg if len(src_flags_arg) == num_reqs else [0] * num_reqs)
        flat_i32.extend([0] * pad_reqs)
        for cr in self.unique_crs:
            flat_i32.extend((p + 1) // cr for p in member_positions)
            flat_i32.extend([0] * pad_reqs)

        pin_i32.copy_(torch.tensor(flat_i32, dtype=torch.int32))
        self._dev_i32.copy_(pin_i32, non_blocking=True)

        pin_i64 = self._pin_i64_ring[ring_slot]
        flat_i64: list[int] = list(pos_h)
        flat_i64.extend(member_slots)
        flat_i64.extend([0] * pad_reqs)
        assert page_tables is not None
        for cr in self.unique_crs:
            rpp = self.cfg.page_tokens // cr
            for s, p in zip(member_slots, member_positions, strict=True):
                if readonly_kv or (p + 1) % cr != 0:
                    flat_i64.append(-1)
                    continue
                pages = page_tables.get((s, KIND_INDEX_K), [])
                comp_pos = p // cr
                p_idx = comp_pos // rpp
                if p_idx < len(pages) and pages[p_idx] >= 0:
                    flat_i64.append(pages[p_idx] * rpp + (comp_pos % rpp))
                else:
                    flat_i64.append(-1)
            flat_i64.extend([-1] * pad_rows)
        pin_i64.copy_(torch.tensor(flat_i64, dtype=torch.int64))
        self._dev_i64.copy_(pin_i64, non_blocking=True)

        pin_f32[:req_cap].copy_(
            torch.tensor(
                [ops.effective_temperature(t) for t in temperatures] + [0.0] * pad_reqs,
                dtype=torch.float32,
            )
        )
        self.temperatures.copy_(pin_f32[:req_cap], non_blocking=True)
        self._temps_all_zero = all_zero_temps
        self._record_h2d_slot(ring_slot)
        return True

    def populate_mtp(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        anchor_tokens: list[int],
        flat_ids: list[int],
        temperatures: list[float],
        draft_temperatures: list[float],
        input_source_flags: list[int] | None = None,
        dependent_pos: bool | None = None,
        top_k: list[int] | None = None,
        top_p: list[float] | None = None,
        min_p: list[float] | None = None,
    ) -> bool:
        """Populate fixed-address MTP buffers via a single coalesced pinned H2D copy."""
        num_reqs = len(member_slots)
        if num_reqs > self.bucket_reqs or not _valid_members(
            self.workspace.max_seqs, member_slots, member_positions,
            anchor_tokens, temperatures, draft_temperatures, input_source_flags,
        ):
            return False
        ring_slot = self._acquire_h2d_slot()
        pin_i32 = self._pin_i32_ring[ring_slot]
        pin_f32 = self._pin_f32_ring[ring_slot]

        block_size = ops.DRAFT_BLOCK_SIZE
        req_cap = self.req_cap
        row_cap = self.row_cap
        src_flags_arg = input_source_flags if input_source_flags is not None else []
        use_dep_pos = (
            bool(dependent_pos)
            if dependent_pos is not None
            else bool(getattr(self.workspace, "_mtp_dependent_pos", False))
        )
        mtp_gather_flags = (
            GATHER_FLAG_DEPENDENT_POS
            if (use_dep_pos and self._gather_supports_dependent_pos)
            else 0
        )

        if self._pack_mtp_op is not None and self._use_gpu_gather:
            if self._pack_mtp_supports_gather_flags:
                self._pack_mtp_op(
                    pin_i32,
                    pin_f32 if self.stochastic else None,
                    member_slots,
                    member_positions,
                    anchor_tokens,
                    flat_ids,
                    temperatures,
                    draft_temperatures,
                    src_flags_arg,
                    int(ops.DSPARK_NOISE_TOKEN_ID),
                    block_size,
                    req_cap,
                    row_cap,
                    self.sentinel_req,
                    self.stochastic,
                    mtp_gather_flags,
                )
            else:
                self._pack_mtp_op(
                    pin_i32,
                    pin_f32 if self.stochastic else None,
                    member_slots,
                    member_positions,
                    anchor_tokens,
                    flat_ids,
                    temperatures,
                    draft_temperatures,
                    src_flags_arg,
                    int(ops.DSPARK_NOISE_TOKEN_ID),
                    block_size,
                    req_cap,
                    row_cap,
                    self.sentinel_req,
                    self.stochastic,
                )
                if mtp_gather_flags:
                    gflags_off = (
                        row_cap * 3 + req_cap * 5 + req_cap * 3 + (req_cap + 1) + 2
                    )
                    pin_i32[gflags_off] = mtp_gather_flags
            # Enqueue draft filter updates before the final metadata H2D so the
            # single fused slot event covers both transfers on the active stream.
            self._sync_draft_filters(ring_slot, num_reqs, top_k, top_p, min_p)
            if self.stochastic:
                self._copy_and_record_event(
                    self._sample_metadata,
                    self._pin_sample_metadata[ring_slot],
                    self._h2d_evs[ring_slot],
                    self._h2d_ev_ptrs,
                    ring_slot,
                )
            else:
                self._copy_and_record_event(
                    self._dev_i32,
                    pin_i32,
                    self._h2d_evs[ring_slot],
                    self._h2d_ev_ptrs,
                    ring_slot,
                )
            return True

        # Python fallback (CPU / non-native builds).
        num_rows = num_reqs * block_size
        pad_rows = row_cap - num_rows
        pad_reqs = req_cap - num_reqs
        pad_req = num_reqs if num_reqs < req_cap else self.sentinel_req

        pos_h: list[int] = []
        row_reqs_h: list[int] = []
        spans_h: list[int] = []
        for b, pos0 in enumerate(member_positions):
            spans_h.extend((b * block_size, block_size, pos0))
            pos_h.extend(range(pos0, pos0 + block_size))
            row_reqs_h.extend([b] * block_size)
        spans_h.extend([0] * (3 * pad_reqs))
        pos_h.extend([0] * pad_rows)
        row_reqs_h.extend([pad_req] * pad_rows)

        qsl_h = [b * block_size for b in range(num_reqs + 1)] + [num_rows] * pad_reqs
        seq_lens_h = [p + block_size for p in member_positions] + [0] * pad_reqs

        flat_i32: list[int] = []
        flat_i32.extend(flat_ids)
        flat_i32.extend([0] * pad_rows)
        flat_i32.extend(pos_h)
        flat_i32.extend(row_reqs_h)
        flat_i32.extend(member_slots)
        flat_i32.extend([-1] * pad_reqs)
        flat_i32.extend(member_positions)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(seq_lens_h)
        flat_i32.extend([0] * req_cap)
        flat_i32.extend([0] * req_cap)
        flat_i32.extend(spans_h)
        flat_i32.extend(qsl_h)
        flat_i32.append(num_rows)
        flat_i32.append(num_reqs)
        flat_i32.append(mtp_gather_flags)
        flat_i32.extend(src_flags_arg if len(src_flags_arg) == num_reqs else [0] * num_reqs)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(int(a) for a in anchor_tokens)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(member_positions)
        flat_i32.extend([0] * pad_reqs)

        pin_i32.copy_(torch.tensor(flat_i32, dtype=torch.int32))
        self._dev_i32.copy_(pin_i32, non_blocking=True)

        pin_i64 = self._pin_i64_ring[ring_slot]
        flat_i64: list[int] = list(pos_h)
        flat_i64.extend(member_slots)
        flat_i64.extend([0] * pad_reqs)
        pin_i64.copy_(torch.tensor(flat_i64, dtype=torch.int64))
        self._dev_i64.copy_(pin_i64, non_blocking=True)

        if self.stochastic:
            flat_f32 = (
                [max(float(t), ops.MIN_TEMPERATURE) if float(t) > 0.0 else float(t) for t in temperatures]
                + [0.0] * pad_reqs
                + [_pack_draft_temperature(dt) for dt in draft_temperatures]
                + [0.0] * pad_reqs
            )
            pin_f32.copy_(torch.tensor(flat_f32, dtype=torch.float32))
            self._dev_f32.copy_(pin_f32, non_blocking=True)

        self._sync_draft_filters(ring_slot, num_reqs, top_k, top_p, min_p)
        self._record_h2d_slot(ring_slot)
        return True

    def _sync_draft_filters(
        self,
        ring_slot: int,
        num_reqs: int,
        top_k: list[int] | None,
        top_p: list[float] | None,
        min_p: list[float] | None,
    ) -> None:
        if self._draft_filt_slab is None or self._pin_draft_filt_ring is None:
            return
        vocab = int(self.cfg.vocab_size)
        any_active = False
        if top_k is not None:
            for v in top_k[:num_reqs]:
                if 0 < int(v) < vocab:
                    any_active = True
                    break
        if not any_active and top_p is not None:
            for v in top_p[:num_reqs]:
                if 0.0 < float(v) < 1.0:
                    any_active = True
                    break
        if not any_active and min_p is not None:
            for v in min_p[:num_reqs]:
                if 0.0 < float(v) < 1.0:
                    any_active = True
                    break
        if not any_active and not self._draft_filt_dirty:
            return
        pin = self._pin_draft_filt_ring[ring_slot]
        pin[0].zero_()
        pin[1].view(torch.float32).fill_(1.0)
        pin[2].view(torch.float32).zero_()
        if any_active:
            if top_k is not None:
                pin[0, :num_reqs].copy_(
                    torch.tensor(top_k[:num_reqs], dtype=torch.int32)
                )
            if top_p is not None:
                pin[1].view(torch.float32)[:num_reqs].copy_(
                    torch.tensor(top_p[:num_reqs], dtype=torch.float32)
                )
            if min_p is not None:
                pin[2].view(torch.float32)[:num_reqs].copy_(
                    torch.tensor(min_p[:num_reqs], dtype=torch.float32)
                )
        self._draft_filt_slab.copy_(pin, non_blocking=True)
        self._draft_filt_dirty = any_active

    def _copy_verify_logits(
        self, slots: list[int], by_slot: dict[int, torch.Tensor] | None,
        qlens: list[int], draft_temperatures: list[float],
        temperatures: list[float] | None = None,
    ) -> None:
        # A dense row can change owner or become greedy between replays.
        assert self.q_logits_3d is not None
        if not by_slot:
            self.q_logits_3d.zero_()
            return
        self.q_logits_3d[len(slots):].zero_()
        for row, slot in enumerate(slots):
            dst = self.q_logits_3d[row]
            req_t = temperatures[row] if (temperatures is not None and row < len(temperatures)) else 0.0
            eff_dt = ops.effective_temperature(req_t, draft_temperatures[row])
            src = by_slot.get(slot) if eff_dt > 0.0 else None
            n = min(len(src), len(dst), qlens[row] - 1) if src is not None else 0
            if n:
                dst[:n].copy_(src[:n], non_blocking=True)
            if n < len(dst):
                dst[n:].zero_()

    def populate_verify(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        member_tokens: list[list[int]] | None,
        temperatures: list[float],
        draft_temperatures: list[float],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        q_logits_by_slot: dict[int, torch.Tensor] | None = None,
        gather_q_from_slab: bool = False,
        input_source_flags: list[int] | None = None,
        member_qlens: list[int] | None = None,
        adaptive_verify: bool = False,
        adaptive_row_budget: int | None = None,
        adaptive_min_survival: float = 0.0,
        compute_conf_mass: bool = False,
        dependent_pos: bool = False,
    ) -> bool:
        """Populate fixed-address Verify buffers via a single coalesced pinned H2D copy."""
        self.verify_rejection: str | None = None
        num_reqs = len(member_slots)
        if num_reqs > self.bucket_reqs:
            self.verify_rejection = "verify_batch_capacity"
            return False
        if (
            num_reqs == 1
            and not adaptive_verify
            and page_tables is None
            and member_qlens is None
            and self._use_gpu_gather
            and self._pack_verify_b1_and_copy_op is not None
            and (self.q_logits is None or gather_q_from_slab)
            and member_tokens is not None
            and len(member_positions) == 1
            and len(member_tokens) == 1
            and len(temperatures) == 1
            and len(draft_temperatures) == 1
            and (input_source_flags is None or len(input_source_flags) == 1)
        ):
            ws = self.workspace
            s0 = member_slots[0]
            p0 = member_positions[0]
            toks0 = member_tokens[0]
            q0 = len(toks0)
            if (
                0 <= s0 < self._max_seqs
                and 0 <= p0 < 2147483648
                and 0 < q0 <= self.verify_width
                and q0 <= self.row_cap
                and self._has_ws_pt
            ):
                readonly_kv = bool(getattr(ws, "_precapture_readonly_kv", False))
                mla_lens = self._ws_mla_lens
                idx_lens = self._ws_idx_lens
                pages_ok = (
                    (mla_lens[s0] <= self.max_pages_cap and idx_lens[s0] <= self.max_pages_cap)
                    if (mla_lens is not None and idx_lens is not None)
                    else (ws.max_slot_pages(member_slots) <= self.max_pages_cap)
                )
                if (
                    pages_ok
                    and (self._supports_separate_idx_pt or readonly_kv or ws.slots_have_identical_mla_idx(member_slots))
                    and getattr(ws, "_slot_pt_version", 0) == self._ws_pt_version
                ):
                    ring_slot = self._pin_ring_idx
                    ev_ptr = self._h2d_ev_ptrs[ring_slot]
                    if ev_ptr == 0 and not torch.cuda.is_current_stream_capturing():
                        ev = self._h2d_evs[ring_slot]
                        if ev is not None:
                            ev.record(torch.cuda.current_stream(self.device))
                            ev_ptr = int(ev.cuda_event)
                            self._h2d_ev_ptrs[ring_slot] = ev_ptr
                    if ev_ptr != 0:
                        self._sync_precapture_kv_guard()
                        self._pin_ring_idx = (ring_slot + 1) % self._pin_ring_size
                        gather_flags = (
                            GATHER_FLAG_PAGE_TABLE
                            | (GATHER_FLAG_READONLY_KV if readonly_kv else 0)
                            | (GATHER_FLAG_ZERO_COPY_IDX_PT if self._zero_copy_idx_pt else 0)
                            | (GATHER_FLAG_ZERO_COPY_MLA_PT if self._zero_copy_mla_pt else 0)
                            | (GATHER_FLAG_DEPENDENT_POS if (dependent_pos and self._gather_supports_dependent_pos) else 0)
                            | (GATHER_FLAG_COMPUTE_CONF_MASS if compute_conf_mass else 0)
                        )
                        sflag = input_source_flags[0] if input_source_flags else 0
                        flat_toks = () if sflag == INPUT_SRC_DRAFT_BUFFER else toks0
                        self._pack_verify_b1_and_copy_op(
                            self._metadata,
                            self._pin_metadata[ring_slot],
                            self._pin_i32_ring[ring_slot],
                            self._pin_f32_ring[ring_slot] if self.stochastic else None,
                            ev_ptr,
                            s0,
                            p0,
                            q0,
                            temperatures[0],
                            draft_temperatures[0],
                            sflag,
                            flat_toks,
                            self.unique_crs,
                            self.draft_mat_stride,
                            self.req_cap,
                            self.row_cap,
                            self.sentinel_req,
                            gather_flags,
                            0,
                            self.stochastic,
                            self.row_cap,
                            0.0,
                        )
                        return True
        if not _valid_members(
            self.workspace.max_seqs, member_slots, member_positions,
            member_tokens, member_qlens,
            temperatures, draft_temperatures, input_source_flags,
        ):
            self.verify_rejection = "verify_member_layout"
            return False
        block_size = self.verify_width
        draft_stride = self.draft_mat_stride
        if member_qlens is not None:
            if member_tokens is not None and member_qlens != [
                len(tokens) for tokens in member_tokens
            ]:
                self.verify_rejection = "verify_token_boundaries"
                return False
            qlens = member_qlens
        elif member_tokens is not None:
            qlens = [len(member_tokens[0])] if num_reqs == 1 else [len(t) for t in member_tokens]
        else:
            self.verify_rejection = "verify_missing_tokens"
            return False
        num_rows = 0
        max_allowed_q = ops.DRAFT_BLOCK_SIZE if adaptive_verify else block_size
        for q in qlens:
            if q <= 0 or q > max_allowed_q:
                self.verify_rejection = "verify_width_capacity"
                return False
            num_rows += q
        if not adaptive_verify and num_rows > self.row_cap:
            self.verify_rejection = "verify_row_capacity"
            return False
        if adaptive_verify and (self._adaptive_plan_op is None or not self._use_gpu_gather):
            self.verify_rejection = "verify_adaptive_unavailable"
            return False

        ws = self.workspace
        readonly_kv = bool(getattr(ws, "_precapture_readonly_kv", False))
        supports_sep = bool(getattr(self, "_supports_separate_idx_pt", False))
        use_ws_pt = (
            page_tables is None
            and self._use_gpu_gather
            and hasattr(ws, "slot_page_table_mla")
        )
        if use_ws_pt:
            if not supports_sep and not (
                ws.slots_have_identical_mla_idx(member_slots)
                or readonly_kv
            ):
                self.verify_rejection = "verify_mla_index_mismatch"
                return False
            if ws.max_slot_pages(member_slots) > self.max_pages_cap:
                self.verify_rejection = "verify_page_capacity"
                return False
            if int(getattr(ws, "_slot_pt_version", 0)) != int(
                getattr(self, "_ws_pt_version", 0)
            ):
                self.verify_rejection = "verify_page_table_reallocated"
                return False
        if (self._zero_copy_idx_pt or self._zero_copy_mla_pt) and not use_ws_pt:
            self.verify_rejection = "verify_zero_copy_requires_ws_pt"
            return False
        self._sync_precapture_kv_guard()

        if self.q_logits is not None and not gather_q_from_slab:
            draft_temperatures = verify_draft_temperatures(
                member_slots, qlens, q_logits_by_slot, draft_temperatures
            )
        gather_flags = (
            (GATHER_FLAG_PAGE_TABLE if use_ws_pt else 0)
            | (GATHER_FLAG_READONLY_KV if readonly_kv else 0)
            | (GATHER_FLAG_ZERO_COPY_IDX_PT if (use_ws_pt and self._zero_copy_idx_pt) else 0)
            | (GATHER_FLAG_ZERO_COPY_MLA_PT if (use_ws_pt and self._zero_copy_mla_pt) else 0)
            | (GATHER_FLAG_DEPENDENT_POS if (dependent_pos and self._gather_supports_dependent_pos) else 0)
            | (GATHER_FLAG_ADAPTIVE_VERIFY if adaptive_verify else 0)
            | (GATHER_FLAG_COMPUTE_CONF_MASS if compute_conf_mass else 0)
        )

        ring_slot = self._acquire_h2d_slot()
        pin_i32 = self._pin_i32_ring[ring_slot]
        pin_f32 = self._pin_f32_ring[ring_slot]

        host = self._metadata_views[ring_slot]
        host[-2] = (
            self.row_cap if not adaptive_verify or adaptive_row_budget is None
            else max(num_reqs, min(int(adaptive_row_budget), self.row_cap))
        )
        self._metadata_views_f32[ring_slot][-1] = (
            max(0.0, min(float(adaptive_min_survival), 1.0)) if adaptive_verify else 0.0
        )
        page_counts_arg: list[int] = []
        if not use_ws_pt:
            if page_tables is None:
                page_tables = {}
                if hasattr(ws, "_pin_slot_pt_mla"):
                    for s in member_slots:
                        nm = ws._slot_mla_len[s]
                        ni = ws._slot_idx_len[s]
                        page_tables[(s, KIND_MLA_LATENT)] = (
                            ws._pin_slot_pt_mla[s, :nm].tolist() if nm > 0 else []
                        )
                        page_tables[(s, KIND_INDEX_K)] = (
                            ws._pin_slot_pt_idx[s, :ni].tolist() if ni > 0 else []
                        )
            ok, page_counts_arg = self._copy_page_tables(
                member_slots, page_tables, ring_slot=ring_slot
            )
            if not ok:
                self.verify_rejection = "verify_explicit_page_table"
                return False

        req_cap = self.req_cap
        row_cap = self.row_cap
        sent = self.sentinel_req
        src_flags_arg = input_source_flags if input_source_flags is not None else []
        if self._pack_verify_op is not None and self._use_gpu_gather:
            mixed = INPUT_SRC_DRAFT_BUFFER in src_flags_arg
            flat_tokens_arg = (
                [] if mixed or member_tokens is None
                else (member_tokens[0] if num_reqs == 1 else list(chain.from_iterable(member_tokens)))
            )
            self._pack_verify_op(
                pin_i32,
                pin_f32 if self.stochastic else None,
                member_slots,
                member_positions,
                flat_tokens_arg,
                qlens,
                temperatures,
                draft_temperatures,
                src_flags_arg,
                self.unique_crs,
                draft_stride,
                req_cap,
                row_cap,
                sent,
                gather_flags,
                page_counts_arg,
                self.stochastic,
            )
            # The packer indexes tokens by absolute row. In a mixed batch it
            # initializes empty rows; patch only explicit tokens at their offsets.
            if (
                mixed and member_tokens is not None
                and INPUT_SRC_TOKENS in src_flags_arg
            ):
                draft_base = self.draft_mat.storage_offset()
                anchor_base = self.anchors.storage_offset()
                row = 0
                for b, flag in enumerate(src_flags_arg):
                    qlen = qlens[b]
                    if flag == INPUT_SRC_TOKENS:
                        tokens = member_tokens[b]
                        if not adaptive_verify:
                            host[row:row + qlen] = tokens
                        host[anchor_base + b] = tokens[0]
                        start = draft_base + b * draft_stride
                        host[start:start + qlen - 1] = tokens[1:]
                    row += qlen
            self._copy_and_record_event(
                self._metadata,
                self._pin_metadata[ring_slot],
                self._h2d_evs[ring_slot],
                self._h2d_ev_ptrs,
                ring_slot,
            )
            if self.stochastic and self.q_logits is not None and not gather_q_from_slab:
                self._copy_verify_logits(
                    member_slots, q_logits_by_slot, qlens, draft_temperatures, temperatures
                )
            return True

        # Python fallback (CPU / non-native builds).
        assert member_tokens is not None
        pad_rows = row_cap - num_rows
        pad_reqs = req_cap - num_reqs

        ids_h: list[int] = []
        pos_h: list[int] = []
        row_reqs_h: list[int] = []
        spans_h: list[int] = []
        qsl_h = [0]
        seq_lens_h: list[int] = []
        draft_mat_h: list[int] = []
        row_cursor = 0

        for b, (pos0, toks) in enumerate(zip(member_positions, member_tokens, strict=True)):
            qlen = len(toks)
            ids_h.extend(toks)
            pos_h.extend(range(pos0, pos0 + qlen))
            row_reqs_h.extend([b] * qlen)
            spans_h.extend((row_cursor, qlen, pos0))
            row_cursor += qlen
            qsl_h.append(row_cursor)
            seq_lens_h.append(pos0 + qlen)
            drafts = toks[1:]
            draft_mat_h.extend(drafts)
            draft_mat_h.extend([0] * (draft_stride - len(drafts)))

        spans_h.extend([0] * (3 * pad_reqs))
        qsl_h.extend([row_cursor] * pad_reqs)
        seq_lens_h.extend([0] * pad_reqs)
        draft_mat_h.extend([0] * (draft_stride * pad_reqs))
        ids_h.extend([0] * pad_rows)
        pos_h.extend([0] * pad_rows)
        row_reqs_h.extend([sent] * pad_rows)

        flat_i32: list[int] = []
        flat_i32.extend(ids_h)
        flat_i32.extend(pos_h)
        flat_i32.extend(row_reqs_h)
        flat_i32.extend(member_slots)
        flat_i32.extend([-1] * pad_reqs)
        flat_i32.extend(member_positions)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(seq_lens_h)
        flat_i32.extend(seq_lens_h)
        flat_i32.extend(page_counts_arg if page_counts_arg else [0] * num_reqs)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(spans_h)
        flat_i32.extend(qsl_h)
        flat_i32.append(num_rows)
        flat_i32.append(num_reqs)
        flat_i32.append(gather_flags)
        flat_i32.extend(src_flags_arg if len(src_flags_arg) == num_reqs else [0] * num_reqs)
        flat_i32.extend([0] * pad_reqs)
        flat_i32.extend(draft_mat_h)
        for cr in self.unique_crs:
            flat_i32.extend(s // cr for s in seq_lens_h)
        flat_i32.extend(toks[0] for toks in member_tokens)
        flat_i32.extend([0] * pad_reqs)

        pin_i32.copy_(torch.tensor(flat_i32, dtype=torch.int32))

        pin_i64 = self._pin_i64_ring[ring_slot]
        flat_i64: list[int] = list(pos_h)
        flat_i64.extend(member_slots)
        flat_i64.extend([0] * pad_reqs)
        assert page_tables is not None
        for cr in self.unique_crs:
            rpp = self.cfg.page_tokens // cr
            for s, pos0, toks in zip(member_slots, member_positions, member_tokens, strict=True):
                pages = page_tables.get((s, KIND_INDEX_K), [])
                for k in range(len(toks)):
                    p = pos0 + k
                    if readonly_kv or (p + 1) % cr != 0:
                        flat_i64.append(-1)
                        continue
                    comp_pos = p // cr
                    p_idx = comp_pos // rpp
                    if p_idx < len(pages) and pages[p_idx] >= 0:
                        flat_i64.append(pages[p_idx] * rpp + (comp_pos % rpp))
                    else:
                        flat_i64.append(-1)
            flat_i64.extend([-1] * pad_rows)
        pin_i64.copy_(torch.tensor(flat_i64, dtype=torch.int64))
        self._dev_i64.copy_(pin_i64, non_blocking=True)

        if self.stochastic:
            flat_f32 = (
                [max(float(t), ops.MIN_TEMPERATURE) if float(t) > 0.0 else float(t) for t in temperatures]
                + [0.0] * pad_reqs
                + [_pack_draft_temperature(dt) for dt in draft_temperatures]
                + [0.0] * pad_reqs
            )
            pin_f32.copy_(torch.tensor(flat_f32, dtype=torch.float32))
        self._metadata.copy_(self._pin_metadata[ring_slot], non_blocking=True)
        self._record_h2d_slot(ring_slot)
        if self.stochastic and self.q_logits is not None and not gather_q_from_slab:
            self._copy_verify_logits(
                member_slots, q_logits_by_slot, qlens, draft_temperatures, temperatures
            )
        return True
