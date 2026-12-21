# SPDX-License-Identifier: Apache-2.0
"""Build DeepSeek V4.1 native SM90 attention/compressor/indexer metadata from Keel StepBatch.

Constructs explicit per-step descriptors (`query_spans`, `row_requests`, `req_slot_ids`,
`page_table`, `page_counts`, `committed_tokens`, `query_tiles`, per-group SWA valid
ranges, and Prefill temporary SWA staging rings) plus vLLM `DeepseekV32IndexerMetadata`
for the Lightning Indexer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import torch

from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata, has_deep_gemm
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)

from . import ops
from .config import DeepSeekV41Config, SWA_BLOCK_SIZE
from .workspace import DeepSeekV41Workspace, KIND_INDEX_K, KIND_MLA_LATENT

PREFILL_QUERY_TILE_ROWS = 64
DEFAULT_PREFILL_LATE_TAIL_TOKENS = 140
DEFAULT_PREFILL_DRAFT_SEED_TAIL_TOKENS = 140

GATHER_FLAG_PAGE_TABLE = 1
GATHER_FLAG_READONLY_KV = 1 << 1
GATHER_FLAG_ZERO_COPY_IDX_PT = 1 << 2
GATHER_FLAG_ZERO_COPY_MLA_PT = 1 << 3
GATHER_FLAG_DEPENDENT_POS = 1 << 4
GATHER_FLAG_ADAPTIVE_VERIFY = 1 << 5
GATHER_FLAG_COMPUTE_CONF_MASS = 1 << 6
INPUT_SRC_TOKENS = 0
INPUT_SRC_LAST_SAMPLED = 1
INPUT_SRC_DRAFT_BUFFER = 2

_KV_OP_CACHE: dict[str, Any] = {}


def _get_native_kv_op(name: str) -> Any | None:
    if name in _KV_OP_CACHE:
        return _KV_OP_CACHE[name]
    ops._try_load_native()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    fn = getattr(ns, name, None) if (ns is not None and hasattr(ns, name)) else None
    if fn is not None:
        _KV_OP_CACHE[name] = fn
    return fn


def _gather_op_arg_names(op: Any | None) -> set[str]:
    schema = getattr(getattr(op, "default", op), "_schema", None)
    return {arg.name for arg in getattr(schema, "arguments", ())}


def _gather_op_supports_separate_idx(gather_op: Any | None = None) -> bool:
    """Return True when native ``gather_step_workspace_state`` supports separate Indexer page tables."""
    if gather_op is not None:
        return _has_separate_idx_args(gather_op)
    op = _get_native_kv_op("gather_step_workspace_state")
    if op is None:
        return False
    return _native_separate_idx(op)


@lru_cache(maxsize=1)
def _native_separate_idx(op: Any) -> bool:
    return _has_separate_idx_args(op)


def _has_separate_idx_args(op: Any) -> bool:
    schemas: list[Any] = []
    default_ov = getattr(op, "default", None)
    if default_ov is not None:
        s = getattr(default_ov, "_schema", None)
        if s is not None:
            schemas.append(s)
    if not schemas:
        s = getattr(op, "_schema", None)
        if s is not None:
            schemas.append(s)
    if not schemas:
        raw_schemas = getattr(op, "_schemas", None)
        if isinstance(raw_schemas, dict):
            schemas.extend(raw_schemas.values())
    for schema in schemas:
        arg_names = {a.name for a in getattr(schema, "arguments", ())}
        if "out_page_table_idx" in arg_names and "out_page_counts_idx" in arg_names:
            return True
    return False


def _indexer_op_supports_req_slot_ids() -> bool:
    # All reachable consumers must agree on the table's row space. Full scan
    # passes slot IDs in its extended (envelope) signature only.
    for name in (
        "indexer_full_scan",
        "indexer_full_scan_tp_sharded",
        "indexer_c1_rescore",
        "indexer_c1_rescore_tp_sharded",
    ):
        op = _get_native_kv_op(name)
        if op is None and name.endswith("_tp_sharded"):
            continue
        args = _gather_op_arg_names(op)
        if "req_slot_ids" not in args:
            return False
        if name.startswith("indexer_full_scan") and "env_mode" not in args:
            return False
    return True


def _mla_views_supports_pt_slot_ids() -> bool:
    op = _get_native_kv_op("build_mla_views_batch")
    if op is None:
        return False
    return "page_table_slot_ids" in _gather_op_arg_names(op)


@dataclass
class PrefillStagePlan:
    """Half-Prefill pruning plan: Early (0..cut_layer long-KV) -> Late -> DraftSeed.

    When ``draft_seed_matches_late`` is True (the default when MTP warmup matches
    the Layer 21-40 tail), Late and DraftSeed share one pass
    without an intermediate ``index_select`` copy or graph split.
    """

    cut_layer: int
    late_row_indices: torch.Tensor  # int64 [T_late] into full Early batch
    late_positions: torch.Tensor | None
    late_step_meta: Any | None  # LayerStepMetadata | None
    late_request_last_row: dict[int, int]  # orig_req_idx -> row in late output
    late_req_spans: list[tuple[int, int, int]]  # (slot, late_first_pos, late_end_pos)
    draft_seed_late_indices: torch.Tensor | None  # int64 [T_seed] into Late output (None when matches_late)
    draft_seed_positions: torch.Tensor | None  # int64 [T_seed]
    draft_seed_row_requests: torch.Tensor | None  # int32 [T_seed]
    draft_seed_req_slot_ids: torch.Tensor | None  # int32 [B_seed]
    draft_seed_spans: list[tuple[int, int, int]]  # (slot, seed_first_pos, seed_end_pos)
    draft_seed_matches_late: bool = False
    draft_seed_min_write_pos: torch.Tensor | None = None  # int32 [B_seed], race-free ring tail guard
    late_row_ranges: tuple[tuple[int, int], ...] = ()  # sorted Early row ranges in Late


@dataclass
class LayerStepMetadata:
    """Explicit per-step metadata passed directly into ``KeelDeepSeekV41Attention``."""

    mode: str  # "prefill" | "decode" | "verify" | "mtp" | "mixed"
    swa_metadata: KeelSwaStepMetadata
    mla_metadata_by_source: dict[int, KeelMlaSourceMetadata]
    compressor_metadata_by_source: dict[int, KeelCompressorStepMetadata]
    indexer_metadata_by_source: dict[int, DeepseekV32IndexerMetadata]
    prefill_plan: PrefillStagePlan | None = None
    row_causal_limits_by_cr: dict[int, torch.Tensor] | None = None
    indexer_rows: slice | None = None
    topk_generation: int | None = None
    topk_packed: bool = False
    topk_dense_causal: bool = False

    def indexer_view(self, buf: torch.Tensor) -> torch.Tensor:
        """Keep cross-layer Top-K and candidates in each half's original rows."""
        return buf if self.indexer_rows is None else buf[self.indexer_rows]


@dataclass(frozen=True)
class PrefillStagingRun:
    """Adjacent requests sharing one native planar ring stride."""

    requests: slice
    rows: slice
    rings: torch.Tensor
    cap: int
    byte_offset: int = 0

    @property
    def stride(self) -> int:
        return self.rings.shape[1]


def build_prefill_staging_req_table(
    runs: tuple[PrefillStagingRun, ...],
    num_reqs: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-request ``(byte_offsets [B] int64, caps [B] int32)`` for ragged staging runs."""
    offs = [-1] * num_reqs
    caps = [0] * num_reqs
    for run in runs:
        lo = 0 if run.requests.start is None else int(run.requests.start)
        hi = num_reqs if run.requests.stop is None else int(run.requests.stop)
        stride = int(run.stride)
        cap = int(run.cap)
        base_off = int(run.byte_offset)
        for idx, req in enumerate(range(lo, hi)):
            offs[req] = base_off + idx * stride
            caps[req] = cap
    return (
        torch.tensor(offs, dtype=torch.int64, device=device),
        torch.tensor(caps, dtype=torch.int32, device=device),
    )


@dataclass
class KeelSwaStepMetadata:
    """Native SM90 planar SWA + MLA batch descriptors."""

    # Native SM90 descriptors
    query_spans: torch.Tensor  # [B, 3] int32: (row_begin, row_count, first_position)
    row_requests: torch.Tensor  # [T] int32
    req_slot_ids: torch.Tensor  # [B] int32
    page_table: torch.Tensor  # [B, max_pages] int32
    page_counts: torch.Tensor  # [B] int32
    committed_tokens: torch.Tensor  # [B] int32
    tokens_per_page: int
    device_rows: torch.Tensor  # [1] int32
    device_requests: torch.Tensor  # [1] int32
    swa_ring_cap: int
    swa_ring_stride_bytes: int
    swa_early_valid_begin: torch.Tensor  # [B] int32
    swa_early_valid_end: torch.Tensor  # [B] int32
    swa_late_valid_begin: torch.Tensor  # [B] int32
    swa_late_valid_end: torch.Tensor  # [B] int32
    swa_draft_valid_begin: torch.Tensor  # [B] int32
    swa_draft_valid_end: torch.Tensor  # [B] int32
    max_visible_tokens: int
    query_tiles: torch.Tensor | None = None  # [num_tiles, 3] int32 (Prefill)
    req_cached_tokens: torch.Tensor | None = None  # [B] int32 prefix write-protection watermark

    # Prefill temporary SWA staging ring binding (avoids overwriting history before MLA).
    # Rectangular [B_pf, stride] or flat storage shared by staging_runs.
    prefill_swa_staging_rings: torch.Tensor | None = None
    prefill_swa_staging_slot_ids: torch.Tensor | None = None  # [B_pf] int32
    prefill_swa_staging_cap: int = 0
    prefill_swa_staging_stride_bytes: int = 0
    staging_runs: tuple[PrefillStagingRun, ...] = ()
    prefill_swa_staging_req_byte_offsets: torch.Tensor | None = None  # [B_pf] int64 (ragged K5+SWA)
    prefill_swa_staging_req_caps: torch.Tensor | None = None  # [B_pf] int32 (ragged K5+SWA)
    prefill_query_spans_cpu: tuple[tuple[int, int, int], ...] | None = None

    # Mixed-batch sub-views (splitting leading decode & trailing prefill sub-ranges).
    decode_view: KeelSwaStepMetadata | None = None
    prefill_view: KeelSwaStepMetadata | None = None

    # Shared / SM100 compatibility metadata
    block_table: torch.Tensor | None = None
    slot_mapping: torch.Tensor | None = None
    block_size: int = SWA_BLOCK_SIZE
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0
    seq_lens: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None
    query_start_loc_cpu: torch.Tensor | None = None
    is_valid_token: torch.Tensor | None = None
    token_to_req_indices: torch.Tensor | None = None
    decode_swa_indices: torch.Tensor | None = None
    decode_swa_lens: torch.Tensor | None = None
    prefill_seq_lens: torch.Tensor | None = None
    prefill_gather_lens: torch.Tensor | None = None
    tile_sched_swaonly: Any = None
    tile_sched_c1a: Any = None
    tile_sched_c2a: Any = None
    captured_mla_views: torch.Tensor | None = None
    page_table_idx_is_slot_indexed: bool = False
    page_table_mla_is_slot_indexed: bool = False
    ragged_verify: bool = False
    max_verify_qlen: int = 0

    def get_prefill_chunk_plan(
        self,
        *,
        compress_ratio: int,
        prefill_chunk_size: int,
        has_compressed: bool,
    ) -> list[tuple[int, int, int, int]]:
        if self.prefill_seq_lens is None or self.prefill_gather_lens is None:
            return []
        num_prefills = self.prefill_seq_lens.shape[0]
        plan: list[tuple[int, int, int, int]] = []
        seq_cpu = self.prefill_seq_lens.cpu().tolist()
        gather_cpu = self.prefill_gather_lens.cpu().tolist()
        for start in range(0, num_prefills, prefill_chunk_size):
            end = min(start + prefill_chunk_size, num_prefills)
            max_n = (
                max(s // compress_ratio for s in seq_cpu[start:end])
                if has_compressed and compress_ratio > 0
                else 0
            )
            max_g = max(gather_cpu[start:end])
            plan.append((start, end, max_n, max_n + max_g))
        return plan


@dataclass
class KeelMlaSourceMetadata:
    """Per-KV-source compressed MLA latent metadata."""

    block_table: torch.Tensor  # [num_reqs, max_pages] int32
    slot_mapping: torch.Tensor  # [num_tokens] int64 (-1 on non-closing C2 positions)
    block_size: int  # logical page_tokens


@dataclass
class KeelCompressorStepMetadata:
    """Per-C2-source compressor metadata."""

    slot_mapping: torch.Tensor  # [num_tokens] int64
    query_start_loc: torch.Tensor  # [num_reqs + 1] int32
    token_to_req_indices: torch.Tensor  # [num_tokens] int32


KeelIndexerStepMetadata = DeepseekV32IndexerMetadata


def _normalize_mode(mode: str) -> str:
    if mode == "draft":
        return "mtp"
    if mode not in ("prefill", "decode", "verify", "mtp", "mixed"):
        raise ValueError(f"Unsupported step mode: {mode!r}")
    return mode


def _valid_members(
    max_seqs: int, slots: list[int], positions: list[int], *columns: list | None
) -> bool:
    n = len(slots)
    if len(positions) != n:
        return False
    if n == 1:
        if not (0 <= positions[0] < 2147483648 and 0 <= slots[0] < max_seqs):
            return False
        for col in columns:
            if col is not None and len(col) != 1:
                return False
        return True
    return (
        all(0 <= pos < 2147483648 for pos in positions)
        and all(col is None or len(col) == n for col in columns)
        and len(set(slots)) == n
        and all(0 <= s < max_seqs for s in slots)
    )


class DeepSeekV41StepMetadataBuilder:
    """Constructs all per-step GPU tensors from Keel's ``StepBatch`` member list."""

    def __init__(self, cfg: DeepSeekV41Config, workspace: DeepSeekV41Workspace) -> None:
        self.cfg = cfg
        self.workspace = workspace
        self.device = workspace.device
        self._num_sms = (
            torch.cuda.get_device_properties(self.device).multi_processor_count
            if self.device.type == "cuda"
            else 1
        )
        self._is_hopper = (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] == 9
        )
        self._use_sm90_native = self._is_hopper and ops.has_native_op(
            "sparse_mla_forward"
        )
        # Reusable Prefill temporary SWA staging buffer (grown lazily).
        self._staging_buf: torch.Tensor | None = None
        # Ring of pinned CPU staging buffers + completion events for coalesced async H2D.
        self._pin_ring_size = 16
        self._pin_ring_idx = 0
        self._pin_i32_ring: list[torch.Tensor | None] = [None] * self._pin_ring_size
        self._pin_i64_ring: list[torch.Tensor | None] = [None] * self._pin_ring_size
        self._pin_events: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if self.device.type == "cuda" else None
            for _ in range(self._pin_ring_size)
        ]
        self._ones_bool_buf: torch.Tensor | None = None
        self._empty_i64_buf: torch.Tensor | None = None
        self._arange_i32: torch.Tensor | None = None

    def _get_arange_i32(self, n: int) -> torch.Tensor:
        if (
            self._arange_i32 is None
            or self._arange_i32.device != self.device
            or self._arange_i32.numel() < n
        ):
            self._arange_i32 = torch.arange(
                max(n, 256), dtype=torch.int32, device=self.device
            )
        return self._arange_i32[:n]

    def _acquire_pinned_buffers(
        self, n_i32: int, n_i64: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]:
        idx = self._pin_ring_idx
        self._pin_ring_idx = (idx + 1) % self._pin_ring_size
        ev = self._pin_events[idx]
        if ev is not None:
            ev.synchronize()
        p32 = self._pin_i32_ring[idx]
        if p32 is None or p32.numel() < n_i32:
            cap = max(n_i32, 4096)
            with torch.inference_mode(False):
                p32 = torch.empty((cap,), dtype=torch.int32, pin_memory=(self.device.type == "cuda"))
            self._pin_i32_ring[idx] = p32
        p64 = self._pin_i64_ring[idx]
        if p64 is None or p64.numel() < n_i64:
            cap = max(n_i64, 4096)
            with torch.inference_mode(False):
                p64 = torch.empty((cap,), dtype=torch.int64, pin_memory=(self.device.type == "cuda"))
            self._pin_i64_ring[idx] = p64
        return p32, p64, ev

    def _get_true_mask(self, n: int) -> torch.Tensor:
        if (
            self._ones_bool_buf is None
            or self._ones_bool_buf.device != self.device
            or self._ones_bool_buf.numel() < n
        ):
            self._ones_bool_buf = torch.ones(
                (max(n, 256),), dtype=torch.bool, device=self.device
            )
        return self._ones_bool_buf[:n]

    def _get_empty_i64(self) -> torch.Tensor:
        if self._empty_i64_buf is None or self._empty_i64_buf.device != self.device:
            self._empty_i64_buf = torch.empty((0,), dtype=torch.int64, device=self.device)
        return self._empty_i64_buf

    def build_page_table_tensors(
        self,
        member_slots: list[int],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build GPU ``(mla_bt, mla_page_counts, idx_bt)`` once for reuse across Half-Prefill stages."""
        ws = self.workspace
        if page_tables is None and hasattr(ws, "slot_page_table_mla"):
            num_reqs = len(member_slots)
            same_bt = ws.slots_have_identical_mla_idx(member_slots)
            mla_w = max(1, max((ws._slot_mla_len[s] for s in member_slots), default=1))
            idx_w = (
                mla_w
                if same_bt
                else max(1, max((ws._slot_idx_len[s] for s in member_slots), default=1))
            )
            if self.device.type == "cuda":
                p32, p64, ev = self._acquire_pinned_buffers(1, max(1, num_reqs))
                for i, s in enumerate(member_slots):
                    p64[i] = s
                sel = p64[:num_reqs].to(self.device, non_blocking=True)
                if ev is not None:
                    ev.record(torch.cuda.current_stream(self.device))
            else:
                sel = torch.tensor(member_slots, dtype=torch.long, device=self.device)
            mla_counts = ws.slot_page_counts.index_select(0, sel)
            mla_bt = ws.slot_page_table_mla[:, :mla_w].index_select(0, sel)
            idx_bt = (
                mla_bt
                if same_bt
                else ws.slot_page_table_idx[:, :idx_w].index_select(0, sel)
            )
            return list(member_slots), mla_bt, mla_counts, idx_bt

        assert page_tables is not None
        mla_rows = [page_tables.get((s, KIND_MLA_LATENT), []) for s in member_slots]
        idx_rows = [page_tables.get((s, KIND_INDEX_K), []) for s in member_slots]
        same_bt = mla_rows == idx_rows
        num_reqs = len(member_slots)
        mla_w = max(1, max((len(r) for r in mla_rows), default=1))
        idx_w = mla_w if same_bt else max(1, max((len(r) for r in idx_rows), default=1))

        if self.device.type == "cuda":
            n_i32 = num_reqs + num_reqs * mla_w + (0 if same_bt else num_reqs * idx_w)
            p32, _, ev = self._acquire_pinned_buffers(max(1, n_i32), 1)
            cur = 0
            cnt_view = p32[cur : cur + num_reqs]
            cur += num_reqs
            mla_view = p32[cur : cur + num_reqs * mla_w].view(num_reqs, mla_w)
            mla_view.zero_()
            cur += num_reqs * mla_w
            write_op = _get_native_kv_op("write_slot_pages_pinned")
            for i, pages in enumerate(mla_rows):
                cnt_view[i] = len(pages)
                if pages:
                    if write_op is not None:
                        write_op(mla_view[i], 0, pages)
                    else:
                        mla_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
            if not same_bt:
                idx_view = p32[cur : cur + num_reqs * idx_w].view(num_reqs, idx_w)
                idx_view.zero_()
                for i, pages in enumerate(idx_rows):
                    if pages:
                        if write_op is not None:
                            write_op(idx_view[i], 0, pages)
                        else:
                            idx_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
            dev_buf = p32[:n_i32].to(self.device, non_blocking=True)
            if ev is not None:
                ev.record(torch.cuda.current_stream(self.device))
            d_cur = 0
            mla_counts = dev_buf[d_cur : d_cur + num_reqs]
            d_cur += num_reqs
            mla_bt = dev_buf[d_cur : d_cur + num_reqs * mla_w].view(num_reqs, mla_w)
            d_cur += num_reqs * mla_w
            idx_bt = (
                mla_bt
                if same_bt
                else dev_buf[d_cur : d_cur + num_reqs * idx_w].view(num_reqs, idx_w)
            )
            return list(member_slots), mla_bt, mla_counts, idx_bt

        mla_bt, mla_counts = self._build_block_table_and_counts(
            member_slots, KIND_MLA_LATENT, page_tables
        )
        idx_bt = (
            mla_bt
            if same_bt
            else self._build_block_table_and_counts(
                member_slots, KIND_INDEX_K, page_tables
            )[0]
        )
        return list(member_slots), mla_bt, mla_counts, idx_bt

    def _ws_ring_cap(self) -> int:
        return int(getattr(self.workspace, "swa_ring_cap", self.cfg.swa_ring_capacity))

    def _ws_ring_stride_bytes(self) -> int:
        cap = self._ws_ring_cap()
        return int(
            getattr(
                self.workspace,
                "swa_ring_stride_bytes",
                ops.align_up(cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN),
            )
        )

    def _ws_valid_range_for_group(
        self,
        group: str,
        req_slot_ids: torch.Tensor,
        committed_tokens: torch.Tensor,
        *,
        slot_idx_i64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_attr = f"swa_{group}_valid_begin"
        e_attr = f"swa_{group}_valid_end"
        idx = slot_idx_i64 if slot_idx_i64 is not None else req_slot_ids.to(torch.long)
        if hasattr(self.workspace, b_attr) and hasattr(self.workspace, e_attr):
            vb_src = getattr(self.workspace, b_attr)
            ve_src = getattr(self.workspace, e_attr)
            vb = vb_src.index_select(0, idx)
            ve = ve_src.index_select(0, idx)
            if vb.dtype != torch.int32:
                vb = vb.to(torch.int32)
            if ve.dtype != torch.int32:
                ve = ve.to(torch.int32)
            return vb, ve
        # A partial workspace may expose only a shared start. Bound the
        # visible range by the committed prefix without reversing an empty range.
        ws_start = getattr(self.workspace, "swa_valid_start", None)
        if ws_start is not None:
            vb = ws_start.index_select(0, idx).to(torch.int32)
        else:
            vb = torch.zeros_like(committed_tokens)
        ve = torch.maximum(vb, committed_tokens)
        return vb, ve

    def _ws_valid_ranges_all(
        self,
        req_slot_ids: torch.Tensor,
        committed_tokens: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gather all 3 SWA group valid ranges once without redundant casts or contiguous copies."""
        ws = self.workspace
        idx = req_slot_ids.to(torch.long)
        if (
            hasattr(ws, "swa_early_valid_begin")
            and hasattr(ws, "swa_late_valid_begin")
            and hasattr(ws, "swa_draft_valid_begin")
        ):
            return (
                ws.swa_early_valid_begin.index_select(0, idx),
                ws.swa_early_valid_end.index_select(0, idx),
                ws.swa_late_valid_begin.index_select(0, idx),
                ws.swa_late_valid_end.index_select(0, idx),
                ws.swa_draft_valid_begin.index_select(0, idx),
                ws.swa_draft_valid_end.index_select(0, idx),
            )
        eb, ee = self._ws_valid_range_for_group("early", req_slot_ids, committed_tokens, slot_idx_i64=idx)
        lb, le = self._ws_valid_range_for_group("late", req_slot_ids, committed_tokens, slot_idx_i64=idx)
        db, de = self._ws_valid_range_for_group("draft", req_slot_ids, committed_tokens, slot_idx_i64=idx)
        return eb, ee, lb, le, db, de

    def _alloc_prefill_staging(
        self, lengths: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, tuple[PrefillStagingRun, ...]]:
        # Attention reads all current rows before commit copies the trailing
        # window. Keep similar lengths together to limit per-layer launches.
        caps = [max(ops.SLIDING_WINDOW, ops.align_up(n, 32)) for n in lengths]
        peak = max(caps)
        groups = []
        if len(caps) * peak > 2 * sum(caps) and (
            self.device.type == "cpu"
            or (
                self._use_sm90_native
                and ops.has_native_batch_mla_views()
                and not torch.cuda.is_current_stream_capturing()
            )
        ):
            first = 0
            low = high = caps[0]
            for i, cap in enumerate(caps):
                if max(high, cap) > 2 * min(low, cap):
                    groups.append((first, i, high))
                    first = i
                    low = high = cap
                low, high = min(low, cap), max(high, cap)
            groups.append((first, len(caps), high))
        if not groups:
            groups = [(0, len(caps), peak)]

        # 32 rows of planar data and scales are a multiple of SWA_RING_ALIGN.
        needed = sum((hi - lo) * cap for lo, hi, cap in groups) * ops.SWA_ROW_BYTES
        if (
            self._staging_buf is None
            or self._staging_buf.device != self.device
            or self._staging_buf.numel() < needed
        ):
            self._staging_buf = torch.empty(
                ops.align_up(needed, 256 * 1024), dtype=torch.uint8, device=self.device
            )
        slab = self._staging_buf[:needed]
        ids = self._get_arange_i32(len(lengths))
        if len(groups) == 1:
            stride = peak * ops.SWA_ROW_BYTES
            return slab.view(len(lengths), stride), ids, peak, stride, ()

        runs = []
        offset = row = 0
        for lo, hi, cap in groups:
            stride = cap * ops.SWA_ROW_BYTES
            end = offset + (hi - lo) * stride
            next_row = row + sum(lengths[lo:hi])
            rings = slab[offset:end].view(hi - lo, stride)
            runs.append(
                PrefillStagingRun(slice(lo, hi), slice(row, next_row), rings, cap, offset)
            )
            offset, row = end, next_row
        # Insert uses batch-global row_requests and run-local slot numbers.
        local_ids = torch.cat([ids[: hi - lo] for lo, hi, _ in groups])
        # The native view builder starts with valid placeholders. Each run
        # replaces its current-ring views before the first attention read.
        cap = ops.SLIDING_WINDOW
        return slab, local_ids, cap, cap * ops.SWA_ROW_BYTES, tuple(runs)

    def build_with_input_ids(
        self,
        *,
        mode: str,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        flat_tokens: list[int],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        num_decodes_override: int | None = None,
        prefill_plan: PrefillStagePlan | None = None,
        member_cached_tokens: list[int] | None = None,
        precomputed_page_tables: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LayerStepMetadata]:
        """Build flat ``(input_ids [T], positions [T], LayerStepMetadata)`` in one coalesced H2D."""
        out = self._build_impl(
            mode=mode,
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=member_query_lens,
            page_tables=page_tables,
            num_decodes_override=num_decodes_override,
            prefill_plan=prefill_plan,
            member_cached_tokens=member_cached_tokens,
            precomputed_page_tables=precomputed_page_tables,
            flat_tokens=flat_tokens,
        )
        assert out[0] is not None
        return out[0], out[1], out[2]

    def build(
        self,
        *,
        mode: str,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        num_decodes_override: int | None = None,
        prefill_plan: PrefillStagePlan | None = None,
        member_cached_tokens: list[int] | None = None,
        precomputed_page_tables: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
    ) -> tuple[torch.Tensor, LayerStepMetadata]:
        """Build flat ``positions [T]`` and ``LayerStepMetadata`` for one Keel step."""
        _, positions, step_meta = self._build_impl(
            mode=mode,
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=member_query_lens,
            page_tables=page_tables,
            num_decodes_override=num_decodes_override,
            prefill_plan=prefill_plan,
            member_cached_tokens=member_cached_tokens,
            precomputed_page_tables=precomputed_page_tables,
            flat_tokens=None,
        )
        return positions, step_meta

    def _build_impl(
        self,
        *,
        mode: str,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        page_tables: dict[tuple[int, int], list[int]] | None,
        num_decodes_override: int | None,
        prefill_plan: PrefillStagePlan | None,
        member_cached_tokens: list[int] | None,
        precomputed_page_tables: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]
        | None,
        flat_tokens: list[int] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, LayerStepMetadata]:
        norm_mode = _normalize_mode(mode)
        num_reqs = len(member_slots)
        if not member_cached_tokens:
            member_cached_tokens = None
        if (
            not _valid_members(
                self.workspace.max_seqs,
                member_slots,
                member_positions,
                member_query_lens,
                member_cached_tokens,
            )
            or any(n <= 0 for n in member_query_lens)
            or (flat_tokens is not None and len(flat_tokens) != sum(member_query_lens))
        ):
            raise ValueError("invalid packed member layout")

        if norm_mode in ("decode", "verify", "mtp"):
            num_decodes = num_reqs
        elif norm_mode == "mixed":
            if num_decodes_override is not None:
                num_decodes = num_decodes_override
            else:
                num_decodes = 0
                for qlen in member_query_lens:
                    if qlen == 1:
                        num_decodes += 1
                    else:
                        break
        else:
            num_decodes = 0
        if not 0 <= num_decodes <= num_reqs:
            raise ValueError("invalid decode count in packed batch")
        num_prefills = num_reqs - num_decodes

        swa_ring_cap = self._ws_ring_cap()
        swa_ring_stride = self._ws_ring_stride_bytes()

        # Resolve unique compress ratios so shared KV sources reuse index slot mappings & seq_lens.
        unique_crs: list[int] = []
        if norm_mode != "mtp":
            for src_lid in self.cfg.kv_source_layer_ids:
                cr = self.cfg.layer_compress_ratio(src_lid)
                if cr not in unique_crs:
                    unique_crs.append(cr)

        # Check whether page tables can be reused from precomputed GPU tensors (e.g. Half-Prefill).
        reused_pt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if norm_mode != "mtp" and precomputed_page_tables is not None:
            pt_slots, pt_mla, pt_cnt, pt_idx = precomputed_page_tables
            if pt_slots == member_slots:
                reused_pt = (pt_mla, pt_cnt, pt_idx)
            else:
                slot_to_pos = {s: i for i, s in enumerate(pt_slots)}
                if all(s in slot_to_pos for s in member_slots):
                    sel = torch.tensor(
                        [slot_to_pos[s] for s in member_slots],
                        dtype=torch.long,
                        device=self.device,
                    )
                    mla_sel = pt_mla.index_select(0, sel).contiguous()
                    cnt_sel = pt_cnt.index_select(0, sel).contiguous()
                    idx_sel = (
                        mla_sel
                        if pt_idx.data_ptr() == pt_mla.data_ptr()
                        else pt_idx.index_select(0, sel).contiguous()
                    )
                    reused_pt = (mla_sel, cnt_sel, idx_sel)

        has_cached = member_cached_tokens is not None and any(
            c > 0 for c in member_cached_tokens
        )
        cached_list = (
            [max(0, int(c)) for c in member_cached_tokens]
            if (has_cached and member_cached_tokens is not None)
            else None
        )

        # Fast C++ pinned-slab path on CUDA + SM90 native (eliminates per-token Python loops).
        pack_pf_op = (
            _get_native_kv_op("pack_prefill_pinned")
            if (self.device.type == "cuda" and self._use_sm90_native)
            else None
        )
        input_ids_out: torch.Tensor | None = None
        comp_seq_lens_by_cr: dict[int, torch.Tensor] = {}
        idx_slots_by_cr: dict[int, torch.Tensor] = {}
        mla_slots_by_cr: dict[int, torch.Tensor] = {}
        positions_i32: torch.Tensor | None = None

        if pack_pf_op is not None:
            ws = self.workspace
            use_ws_pt = (page_tables is None) and hasattr(ws, "slot_page_table_mla")
            if norm_mode != "mtp" and reused_pt is None and use_ws_pt:
                _, mla_bt_ws, mla_cnt_ws, idx_bt_ws = self.build_page_table_tensors(
                    member_slots, None
                )
                reused_pt = (mla_bt_ws, mla_cnt_ws, idx_bt_ws)

            num_tokens = sum(member_query_lens)
            num_tiles_est = 0
            if num_prefills > 0:
                start_r = num_decodes if norm_mode == "mixed" else 0
                for qlen in member_query_lens[start_r:]:
                    num_tiles_est += (qlen + PREFILL_QUERY_TILE_ROWS - 1) // PREFILL_QUERY_TILE_ROWS

            mla_rows_c: list[list[int]] = []
            idx_rows_c: list[list[int]] = []
            same_bt_c = True
            mla_w_c = 0
            idx_w_c = 0
            if norm_mode != "mtp" and reused_pt is None:
                assert page_tables is not None
                mla_rows_c = [page_tables.get((s, KIND_MLA_LATENT), []) for s in member_slots]
                idx_rows_c = [page_tables.get((s, KIND_INDEX_K), []) for s in member_slots]
                same_bt_c = mla_rows_c == idx_rows_c
                mla_w_c = max(1, max((len(r) for r in mla_rows_c), default=1))
                idx_w_c = mla_w_c if same_bt_c else max(1, max((len(r) for r in idx_rows_c), default=1))

            include_ids = flat_tokens is not None
            n_i32_est = (
                num_reqs * 3
                + num_tokens
                + num_reqs
                + num_reqs
                + 2
                + (num_reqs + 1)
                + num_reqs
                + num_tokens
                + num_tiles_est * 3
                + (num_reqs if cached_list is not None else 0)
                + len(unique_crs) * num_reqs
                + (num_tokens if include_ids else 0)
                + (
                    num_reqs + num_reqs * mla_w_c + (0 if same_bt_c else num_reqs * idx_w_c)
                    if (norm_mode != "mtp" and reused_pt is None)
                    else 0
                )
            )
            n_i64_est = num_tokens + len(unique_crs) * num_tokens
            p32, p64, ev = self._acquire_pinned_buffers(max(1, n_i32_est), max(1, n_i64_est))

            pin_pt_idx_arg = ws._pin_slot_pt_idx if use_ws_pt else None
            pt_idx_lens_arg = ws._slot_idx_len if use_ws_pt else []
            meta_stats = pack_pf_op(
                p32,
                p64,
                member_slots,
                member_positions,
                member_query_lens,
                flat_tokens if include_ids else [],
                cached_list if cached_list is not None else [],
                unique_crs,
                int(self.cfg.page_tokens),
                int(PREFILL_QUERY_TILE_ROWS),
                int(num_decodes),
                norm_mode == "mixed",
                include_ids,
                pin_pt_idx_arg,
                pt_idx_lens_arg,
            )
            base_i32_len = int(meta_stats[0])
            cur64 = int(meta_stats[1])
            n_tiles = int(meta_stats[2])
            max_seq = int(meta_stats[3])
            num_tokens = int(meta_stats[4])
            num_decode_tokens = int(meta_stats[5])
            num_prefill_tokens = num_tokens - num_decode_tokens
            seq_lens_list = [p + q for p, q in zip(member_positions, member_query_lens, strict=True)]

            cur32 = base_i32_len
            if norm_mode != "mtp" and reused_pt is None:
                cnt_view = p32[cur32 : cur32 + num_reqs]
                cur32 += num_reqs
                mla_view = p32[cur32 : cur32 + num_reqs * mla_w_c].view(num_reqs, mla_w_c)
                mla_view.zero_()
                cur32 += num_reqs * mla_w_c
                write_op = _get_native_kv_op("write_slot_pages_pinned")
                for i, pages in enumerate(mla_rows_c):
                    cnt_view[i] = len(pages)
                    if pages:
                        if write_op is not None:
                            write_op(mla_view[i], 0, pages)
                        else:
                            mla_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
                if not same_bt_c:
                    idx_view = p32[cur32 : cur32 + num_reqs * idx_w_c].view(num_reqs, idx_w_c)
                    idx_view.zero_()
                    cur32 += num_reqs * idx_w_c
                    for i, pages in enumerate(idx_rows_c):
                        if pages:
                            if write_op is not None:
                                write_op(idx_view[i], 0, pages)
                            else:
                                idx_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)

            if not use_ws_pt and unique_crs:
                assert page_tables is not None
                for cr in unique_crs:
                    rpp = self.cfg.page_tokens // cr
                    lst = self._compute_compressed_slot_mapping_list(
                        member_slots,
                        member_positions,
                        member_query_lens,
                        KIND_INDEX_K,
                        page_tables,
                        cr,
                        rpp,
                        member_cached_tokens=member_cached_tokens,
                    )
                    if lst:
                        p64[cur64 : cur64 + len(lst)] = torch.tensor(lst, dtype=torch.int64)
                        cur64 += len(lst)

            # Copy query_start_loc to CPU tensor directly from pinned slab before async H2D.
            qsl_off = num_reqs * 3 + num_tokens + num_reqs * 2 + 2
            query_start_loc_cpu = p32[qsl_off : qsl_off + num_reqs + 1].clone()

            dev32 = p32[:cur32].to(self.device, non_blocking=True)
            dev64 = (
                p64[:cur64].to(self.device, non_blocking=True)
                if cur64 > 0
                else torch.empty((0,), dtype=torch.int64, device=self.device)
            )
            if ev is not None:
                ev.record(torch.cuda.current_stream(self.device))

            o = 0
            query_spans = (
                dev32[o : o + num_reqs * 3].view(num_reqs, 3)
                if num_reqs > 0
                else torch.empty((0, 3), dtype=torch.int32, device=self.device)
            )
            o += num_reqs * 3
            row_requests = dev32[o : o + num_tokens]
            o += num_tokens
            req_slot_ids = dev32[o : o + num_reqs]
            o += num_reqs
            committed_tokens = dev32[o : o + num_reqs]
            o += num_reqs
            device_rows = dev32[o : o + 1]
            device_requests = dev32[o + 1 : o + 2]
            o += 2
            query_start_loc = dev32[o : o + num_reqs + 1]
            o += num_reqs + 1
            seq_lens = dev32[o : o + num_reqs]
            o += num_reqs
            positions_i32 = dev32[o : o + num_tokens]
            o += num_tokens
            if num_prefills > 0:
                query_tiles = (
                    dev32[o : o + n_tiles * 3].view(n_tiles, 3)
                    if n_tiles > 0
                    else torch.empty((0, 3), dtype=torch.int32, device=self.device)
                )
                o += n_tiles * 3
            else:
                query_tiles = None
            req_cached_tokens_t = None
            if cached_list is not None:
                req_cached_tokens_t = dev32[o : o + num_reqs]
                o += num_reqs
            for cr in unique_crs:
                comp_seq_lens_by_cr[cr] = dev32[o : o + num_reqs]
                o += num_reqs
            if include_ids:
                input_ids_out = dev32[o : o + num_tokens]
                o += num_tokens
            if norm_mode == "mtp":
                mla_bt = torch.empty((num_reqs, 0), dtype=torch.int32, device=self.device)
                mla_page_counts = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
                idx_bt = mla_bt
            elif reused_pt is not None:
                mla_bt, mla_page_counts, idx_bt = reused_pt
            else:
                mla_page_counts = dev32[o : o + num_reqs]
                o += num_reqs
                mla_bt = dev32[o : o + num_reqs * mla_w_c].view(num_reqs, mla_w_c)
                o += num_reqs * mla_w_c
                idx_bt = (
                    mla_bt
                    if same_bt_c
                    else dev32[o : o + num_reqs * idx_w_c].view(num_reqs, idx_w_c)
                )

            o64 = 0
            positions = dev64[o64 : o64 + num_tokens]
            o64 += num_tokens
            swa_slot_mapping = self._get_empty_i64()
            for cr in unique_crs:
                idx_slots_by_cr[cr] = dev64[o64 : o64 + num_tokens]
                o64 += num_tokens
            is_valid = self._get_true_mask(num_tokens)
        else:
            if flat_tokens is not None:
                input_ids_out = torch.tensor(flat_tokens, dtype=torch.int32, device=self.device)
            if page_tables is None:
                ws = self.workspace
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

            q_starts = [0]
            query_spans_list: list[tuple[int, int, int]] = []
            positions_list: list[int] = []
            tok_to_req_list: list[int] = []
            swa_slots_list: list[int] = []
            seq_lens_list = []
            committed_list: list[int] = []
            need_swa_slots = not self._use_sm90_native

            for r_idx, (slot, pos0, qlen) in enumerate(
                zip(member_slots, member_positions, member_query_lens, strict=True)
            ):
                row_begin = q_starts[-1]
                q_starts.append(row_begin + qlen)
                query_spans_list.append((row_begin, qlen, pos0))
                seq_lens_list.append(pos0 + qlen)
                committed_list.append(pos0)
                if need_swa_slots:
                    base_swa_slot = slot * swa_ring_cap
                    for k in range(qlen):
                        p = pos0 + k
                        positions_list.append(p)
                        tok_to_req_list.append(r_idx)
                        swa_slots_list.append(base_swa_slot + (p % swa_ring_cap))
                elif qlen == 1:
                    positions_list.append(pos0)
                    tok_to_req_list.append(r_idx)
                else:
                    positions_list.extend(range(pos0, pos0 + qlen))
                    tok_to_req_list.extend([r_idx] * qlen)

            num_tokens = len(positions_list)
            num_decode_tokens = q_starts[num_decodes]
            num_prefill_tokens = num_tokens - num_decode_tokens
            max_seq = max(seq_lens_list, default=0)

            pf_tiles_list: list[tuple[int, int, int]] = []
            if num_prefills > 0:
                src_spans = (
                    [
                        (rb - num_decode_tokens, rc, fp)
                        for (rb, rc, fp) in query_spans_list[num_decodes:]
                    ]
                    if norm_mode == "mixed"
                    else query_spans_list
                )
                for req_idx, (row_begin, row_count, _first_pos) in enumerate(src_spans):
                    for off in range(0, row_count, PREFILL_QUERY_TILE_ROWS):
                        pf_tiles_list.append(
                            (req_idx, row_begin + off, min(PREFILL_QUERY_TILE_ROWS, row_count - off))
                        )

            if self.device.type == "cuda":
                mla_rows: list[list[int]] = []
                idx_rows: list[list[int]] = []
                same_bt = True
                mla_w = 0
                idx_w = 0
                if norm_mode != "mtp" and reused_pt is None:
                    mla_rows = [page_tables.get((s, KIND_MLA_LATENT), []) for s in member_slots]
                    idx_rows = [page_tables.get((s, KIND_INDEX_K), []) for s in member_slots]
                    same_bt = mla_rows == idx_rows
                    mla_w = max(1, max((len(r) for r in mla_rows), default=1))
                    idx_w = mla_w if same_bt else max(1, max((len(r) for r in idx_rows), default=1))

                idx_slots_host_by_cr: dict[int, list[int]] = {}
                mla_slots_host_by_cr: dict[int, list[int]] = {}
                for cr in unique_crs:
                    rpp = self.cfg.page_tokens // cr
                    idx_slots_host_by_cr[cr] = self._compute_compressed_slot_mapping_list(
                        member_slots,
                        member_positions,
                        member_query_lens,
                        KIND_INDEX_K,
                        page_tables,
                        cr,
                        rpp,
                        member_cached_tokens=member_cached_tokens,
                    )
                    if not self._use_sm90_native:
                        mla_slots_host_by_cr[cr] = self._compute_compressed_slot_mapping_list(
                            member_slots,
                            member_positions,
                            member_query_lens,
                            KIND_MLA_LATENT,
                            page_tables,
                            cr,
                            rpp,
                            member_cached_tokens=member_cached_tokens,
                        )

                n_i32 = (
                    num_reqs * 3
                    + num_tokens
                    + num_reqs
                    + num_reqs
                    + 2
                    + (num_reqs + 1)
                    + num_reqs
                    + num_tokens
                    + len(pf_tiles_list) * 3
                    + (num_reqs if cached_list is not None else 0)
                    + len(unique_crs) * num_reqs
                    + (
                        num_reqs + num_reqs * mla_w + (0 if same_bt else num_reqs * idx_w)
                        if (norm_mode != "mtp" and reused_pt is None)
                        else 0
                    )
                )
                n_i64 = (
                    num_tokens
                    + (num_tokens if need_swa_slots else 0)
                    + len(unique_crs) * num_tokens
                    + (len(unique_crs) * num_tokens if not self._use_sm90_native else 0)
                )
                p32, p64, ev = self._acquire_pinned_buffers(max(1, n_i32), max(1, n_i64))

                flat_i32: list[int] = []
                for rb, rc, fp in query_spans_list:
                    flat_i32.extend((rb, rc, fp))
                flat_i32.extend(tok_to_req_list)
                flat_i32.extend(member_slots)
                flat_i32.extend(committed_list)
                flat_i32.append(num_tokens)
                flat_i32.append(num_reqs)
                flat_i32.extend(q_starts)
                flat_i32.extend(seq_lens_list)
                flat_i32.extend(positions_list)
                for tile in pf_tiles_list:
                    flat_i32.extend(tile)
                if cached_list is not None:
                    flat_i32.extend(cached_list)
                for cr in unique_crs:
                    flat_i32.extend(s // cr for s in seq_lens_list)
                base_i32_len = len(flat_i32)
                if base_i32_len > 0:
                    p32[:base_i32_len] = torch.tensor(flat_i32, dtype=torch.int32)
                cur32 = base_i32_len
                if norm_mode != "mtp" and reused_pt is None:
                    cnt_view = p32[cur32 : cur32 + num_reqs]
                    cur32 += num_reqs
                    mla_view = p32[cur32 : cur32 + num_reqs * mla_w].view(num_reqs, mla_w)
                    mla_view.zero_()
                    cur32 += num_reqs * mla_w
                    for i, pages in enumerate(mla_rows):
                        cnt_view[i] = len(pages)
                        if pages:
                            mla_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
                    if not same_bt:
                        idx_view = p32[cur32 : cur32 + num_reqs * idx_w].view(num_reqs, idx_w)
                        idx_view.zero_()
                        cur32 += num_reqs * idx_w
                        for i, pages in enumerate(idx_rows):
                            if pages:
                                idx_view[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)

                flat_i64: list[int] = list(positions_list)
                if need_swa_slots:
                    flat_i64.extend(swa_slots_list)
                for cr in unique_crs:
                    flat_i64.extend(idx_slots_host_by_cr[cr])
                if not self._use_sm90_native:
                    for cr in unique_crs:
                        flat_i64.extend(mla_slots_host_by_cr[cr])
                cur64 = len(flat_i64)
                if cur64 > 0:
                    p64[:cur64] = torch.tensor(flat_i64, dtype=torch.int64)

                dev32 = p32[:cur32].to(self.device, non_blocking=True)
                dev64 = (
                    p64[:cur64].to(self.device, non_blocking=True)
                    if cur64 > 0
                    else torch.empty((0,), dtype=torch.int64, device=self.device)
                )
                if ev is not None:
                    ev.record(torch.cuda.current_stream(self.device))

                o = 0
                query_spans = (
                    dev32[o : o + num_reqs * 3].view(num_reqs, 3)
                    if num_reqs > 0
                    else torch.empty((0, 3), dtype=torch.int32, device=self.device)
                )
                o += num_reqs * 3
                row_requests = dev32[o : o + num_tokens]
                o += num_tokens
                req_slot_ids = dev32[o : o + num_reqs]
                o += num_reqs
                committed_tokens = dev32[o : o + num_reqs]
                o += num_reqs
                device_rows = dev32[o : o + 1]
                device_requests = dev32[o + 1 : o + 2]
                o += 2
                query_start_loc = dev32[o : o + num_reqs + 1]
                o += num_reqs + 1
                seq_lens = dev32[o : o + num_reqs]
                o += num_reqs
                positions_i32 = dev32[o : o + num_tokens]
                o += num_tokens
                if num_prefills > 0:
                    n_tiles = len(pf_tiles_list)
                    query_tiles = (
                        dev32[o : o + n_tiles * 3].view(n_tiles, 3)
                        if n_tiles > 0
                        else torch.empty((0, 3), dtype=torch.int32, device=self.device)
                    )
                    o += n_tiles * 3
                else:
                    query_tiles = None
                req_cached_tokens_t = None
                if cached_list is not None:
                    req_cached_tokens_t = dev32[o : o + num_reqs]
                    o += num_reqs
                for cr in unique_crs:
                    comp_seq_lens_by_cr[cr] = dev32[o : o + num_reqs]
                    o += num_reqs
                if norm_mode == "mtp":
                    mla_bt = torch.empty((num_reqs, 0), dtype=torch.int32, device=self.device)
                    mla_page_counts = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
                    idx_bt = mla_bt
                elif reused_pt is not None:
                    mla_bt, mla_page_counts, idx_bt = reused_pt
                else:
                    mla_page_counts = dev32[o : o + num_reqs]
                    o += num_reqs
                    mla_bt = dev32[o : o + num_reqs * mla_w].view(num_reqs, mla_w)
                    o += num_reqs * mla_w
                    idx_bt = (
                        mla_bt
                        if same_bt
                        else dev32[o : o + num_reqs * idx_w].view(num_reqs, idx_w)
                    )

                o64 = 0
                positions = dev64[o64 : o64 + num_tokens]
                o64 += num_tokens
                if need_swa_slots:
                    swa_slot_mapping = dev64[o64 : o64 + num_tokens]
                    o64 += num_tokens
                else:
                    swa_slot_mapping = self._get_empty_i64()
                for cr in unique_crs:
                    idx_slots_by_cr[cr] = dev64[o64 : o64 + num_tokens]
                    o64 += num_tokens
                if not self._use_sm90_native:
                    for cr in unique_crs:
                        mla_slots_by_cr[cr] = dev64[o64 : o64 + num_tokens]
                        o64 += num_tokens

                query_start_loc_cpu = torch.tensor(q_starts, dtype=torch.int32)
                is_valid = self._get_true_mask(num_tokens)
            else:
                positions = torch.tensor(positions_list, dtype=torch.int64, device=self.device)
                positions_i32 = positions.to(torch.int32)
                query_spans = (
                    torch.tensor(query_spans_list, dtype=torch.int32, device=self.device)
                    if query_spans_list
                    else torch.empty((0, 3), dtype=torch.int32, device=self.device)
                )
                row_requests = torch.tensor(tok_to_req_list, dtype=torch.int32, device=self.device)
                req_slot_ids = torch.tensor(member_slots, dtype=torch.int32, device=self.device)
                committed_tokens = torch.tensor(committed_list, dtype=torch.int32, device=self.device)
                device_rows = torch.tensor([num_tokens], dtype=torch.int32, device=self.device)
                device_requests = torch.tensor([num_reqs], dtype=torch.int32, device=self.device)

                query_start_loc_cpu = torch.tensor(q_starts, dtype=torch.int32)
                query_start_loc = query_start_loc_cpu.to(self.device)
                seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=self.device)
                is_valid = torch.ones(num_tokens, dtype=torch.bool, device=self.device)
                swa_slot_mapping = torch.tensor(swa_slots_list, dtype=torch.int64, device=self.device)

                if norm_mode == "mtp":
                    mla_bt = torch.empty((num_reqs, 0), dtype=torch.int32, device=self.device)
                    mla_page_counts = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
                    idx_bt = mla_bt
                elif reused_pt is not None:
                    mla_bt, mla_page_counts, idx_bt = reused_pt
                else:
                    mla_bt, mla_page_counts = self._build_block_table_and_counts(
                        member_slots, KIND_MLA_LATENT, page_tables
                    )
                    idx_bt, _ = self._build_block_table_and_counts(
                        member_slots, KIND_INDEX_K, page_tables
                    )

                query_tiles = None
                if num_prefills > 0:
                    query_tiles = (
                        torch.tensor(pf_tiles_list, dtype=torch.int32, device=self.device)
                        if pf_tiles_list
                        else torch.empty((0, 3), dtype=torch.int32, device=self.device)
                    )
                req_cached_tokens_t = (
                    torch.tensor(cached_list, dtype=torch.int32, device=self.device)
                    if cached_list is not None
                    else None
                )

        # Per-group SWA valid ranges [B].
        early_vb, early_ve, late_vb, late_ve, draft_vb, draft_ve = (
            self._ws_valid_ranges_all(req_slot_ids, committed_tokens)
        )

        # SM100 and fallback backends consume block tables and decode SWA indices.
        ws_swa_bt = getattr(self.workspace, "swa_block_table", None)
        swa_block_table = (
            ws_swa_bt[req_slot_ids.to(torch.long)] if ws_swa_bt is not None else None
        )

        if self._use_sm90_native:
            decode_swa_indices = None
            decode_swa_lens = None
            prefill_seq_lens = seq_lens[num_decodes:] if num_prefills > 0 else None
            prefill_gather_lens = None
        else:
            valid_starts_cpu = (
                draft_vb.cpu().tolist() if norm_mode == "mtp" else early_vb.cpu().tolist()
            )
            swa_width = self.cfg.sliding_window + (
                ops.DRAFT_BLOCK_SIZE if norm_mode == "mtp" else 0
            )
            if num_decode_tokens > 0:
                idx_rows = torch.full(
                    (num_decode_tokens, swa_width), -1, dtype=torch.int32, device="cpu"
                )
                len_rows = torch.zeros(num_decode_tokens, dtype=torch.int32, device="cpu")
                tok_cursor = 0
                for r_idx in range(num_decodes):
                    slot = member_slots[r_idx]
                    pos0 = member_positions[r_idx]
                    qlen = member_query_lens[r_idx]
                    base_swa_slot = slot * swa_ring_cap
                    v_start = valid_starts_cpu[r_idx]
                    for k in range(qlen):
                        p = pos0 + k
                        win_end = (pos0 + qlen - 1) if norm_mode == "mtp" else p
                        win_begin = max(v_start, p - self.cfg.sliding_window + 1)
                        count = max(0, min(swa_width, win_end - win_begin + 1))
                        len_rows[tok_cursor] = count
                        if count > 0:
                            ring_pos = [
                                base_swa_slot + ((win_begin + j) % swa_ring_cap)
                                for j in range(count)
                            ]
                            idx_rows[tok_cursor, :count] = torch.tensor(
                                ring_pos, dtype=torch.int32
                            )
                        tok_cursor += 1
                decode_swa_indices = idx_rows.to(self.device)
                decode_swa_lens = len_rows.to(self.device)
            else:
                decode_swa_indices = torch.empty(
                    (0, swa_width), dtype=torch.int32, device=self.device
                )
                decode_swa_lens = torch.empty(
                    (0,), dtype=torch.int32, device=self.device
                )

            prefill_seq_lens = seq_lens[num_decodes:] if num_prefills > 0 else None
            prefill_gather_lens = (
                torch.tensor(
                    [
                        min(
                            member_positions[num_decodes + i]
                            + member_query_lens[num_decodes + i]
                            - valid_starts_cpu[num_decodes + i],
                            member_query_lens[num_decodes + i] + self.cfg.sliding_window,
                        )
                        for i in range(num_prefills)
                    ],
                    dtype=torch.int32,
                    device=self.device,
                )
                if num_prefills > 0
                else None
            )

        # Prefill temporary SWA staging ring binding.
        staging_rings: torch.Tensor | None = None
        staging_slot_ids: torch.Tensor | None = None
        staging_cap = 0
        staging_stride = 0
        staging_runs: tuple[PrefillStagingRun, ...] = ()
        staging_req_byte_offsets: torch.Tensor | None = None
        staging_req_caps: torch.Tensor | None = None
        if num_prefills > 0:
            (
                staging_rings,
                staging_slot_ids,
                staging_cap,
                staging_stride,
                staging_runs,
            ) = self._alloc_prefill_staging(member_query_lens[num_decodes:])
            if staging_runs:
                staging_req_byte_offsets, staging_req_caps = (
                    build_prefill_staging_req_table(
                        staging_runs, num_prefills, self.device
                    )
                )

        prefill_query_spans_cpu: tuple[tuple[int, int, int], ...] | None = None
        if norm_mode == "prefill" and num_reqs > 0:
            _rb = 0
            _spans_cpu: list[tuple[int, int, int]] = []
            for _p0, _ql in zip(member_positions, member_query_lens, strict=True):
                _spans_cpu.append((_rb, int(_ql), int(_p0)))
                _rb += int(_ql)
            prefill_query_spans_cpu = tuple(_spans_cpu)

        max_visible_tokens = max(
            ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
            min(max_seq, self.cfg.index_topk + self.cfg.sliding_window + ops.DRAFT_BLOCK_SIZE),
        )

        # Build clean sub-views when mode == "mixed" so decode and prefill dispatch cleanly.
        decode_view: KeelSwaStepMetadata | None = None
        prefill_view: KeelSwaStepMetadata | None = None
        if norm_mode == "mixed":
            if num_decodes > 0:
                decode_view = KeelSwaStepMetadata(
                    query_spans=query_spans[:num_decodes].contiguous(),
                    row_requests=row_requests[:num_decode_tokens].contiguous(),
                    req_slot_ids=req_slot_ids[:num_decodes].contiguous(),
                    page_table=mla_bt[:num_decodes].contiguous(),
                    page_counts=mla_page_counts[:num_decodes].contiguous(),
                    committed_tokens=committed_tokens[:num_decodes].contiguous(),
                    tokens_per_page=self.cfg.page_tokens,
                    device_rows=torch.tensor(
                        [num_decode_tokens], dtype=torch.int32, device=self.device
                    ),
                    device_requests=torch.tensor(
                        [num_decodes], dtype=torch.int32, device=self.device
                    ),
                    swa_ring_cap=swa_ring_cap,
                    swa_ring_stride_bytes=swa_ring_stride,
                    swa_early_valid_begin=early_vb[:num_decodes].contiguous(),
                    swa_early_valid_end=early_ve[:num_decodes].contiguous(),
                    swa_late_valid_begin=late_vb[:num_decodes].contiguous(),
                    swa_late_valid_end=late_ve[:num_decodes].contiguous(),
                    swa_draft_valid_begin=draft_vb[:num_decodes].contiguous(),
                    swa_draft_valid_end=draft_ve[:num_decodes].contiguous(),
                    max_visible_tokens=max_visible_tokens,
                    req_cached_tokens=(
                        req_cached_tokens_t[:num_decodes].contiguous()
                        if req_cached_tokens_t is not None
                        else None
                    ),
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    num_prefill_tokens=0,
                )
            if num_prefills > 0:
                pf_spans_t = query_spans[num_decodes:].clone()
                pf_spans_t[:, 0] -= num_decode_tokens
                pf_row_reqs = (row_requests[num_decode_tokens:] - num_decodes).contiguous()
                prefill_view = KeelSwaStepMetadata(
                    query_spans=pf_spans_t.contiguous(),
                    row_requests=pf_row_reqs,
                    req_slot_ids=req_slot_ids[num_decodes:].contiguous(),
                    page_table=mla_bt[num_decodes:].contiguous(),
                    page_counts=mla_page_counts[num_decodes:].contiguous(),
                    committed_tokens=committed_tokens[num_decodes:].contiguous(),
                    tokens_per_page=self.cfg.page_tokens,
                    device_rows=torch.tensor(
                        [num_prefill_tokens], dtype=torch.int32, device=self.device
                    ),
                    device_requests=torch.tensor(
                        [num_prefills], dtype=torch.int32, device=self.device
                    ),
                    swa_ring_cap=swa_ring_cap,
                    swa_ring_stride_bytes=swa_ring_stride,
                    swa_early_valid_begin=early_vb[num_decodes:].contiguous(),
                    swa_early_valid_end=early_ve[num_decodes:].contiguous(),
                    swa_late_valid_begin=late_vb[num_decodes:].contiguous(),
                    swa_late_valid_end=late_ve[num_decodes:].contiguous(),
                    swa_draft_valid_begin=draft_vb[num_decodes:].contiguous(),
                    swa_draft_valid_end=draft_ve[num_decodes:].contiguous(),
                    max_visible_tokens=max_visible_tokens,
                    query_tiles=query_tiles,
                    req_cached_tokens=(
                        req_cached_tokens_t[num_decodes:].contiguous()
                        if req_cached_tokens_t is not None
                        else None
                    ),
                    prefill_swa_staging_rings=staging_rings,
                    prefill_swa_staging_slot_ids=staging_slot_ids,
                    prefill_swa_staging_cap=staging_cap,
                    prefill_swa_staging_stride_bytes=staging_stride,
                    staging_runs=staging_runs,
                    prefill_swa_staging_req_byte_offsets=staging_req_byte_offsets,
                    prefill_swa_staging_req_caps=staging_req_caps,
                    num_decodes=0,
                    num_decode_tokens=0,
                    num_prefill_tokens=num_prefill_tokens,
                )

        max_verify_qlen = (
            max(member_query_lens, default=0) if norm_mode == "verify" else 0
        )
        swa_meta = KeelSwaStepMetadata(
            max_verify_qlen=max_verify_qlen,
            ragged_verify=(
                self._use_sm90_native
                and 0 < max_verify_qlen <= ops.DRAFT_BLOCK_SIZE
                and min(member_query_lens) < max_verify_qlen
            ),
            query_spans=query_spans,
            row_requests=row_requests,
            req_slot_ids=req_slot_ids,
            page_table=mla_bt,
            page_counts=mla_page_counts,
            committed_tokens=committed_tokens,
            tokens_per_page=self.cfg.page_tokens,
            device_rows=device_rows,
            device_requests=device_requests,
            swa_ring_cap=swa_ring_cap,
            swa_ring_stride_bytes=swa_ring_stride,
            swa_early_valid_begin=early_vb,
            swa_early_valid_end=early_ve,
            swa_late_valid_begin=late_vb,
            swa_late_valid_end=late_ve,
            swa_draft_valid_begin=draft_vb,
            swa_draft_valid_end=draft_ve,
            max_visible_tokens=max_visible_tokens,
            query_tiles=query_tiles,
            req_cached_tokens=req_cached_tokens_t,
            prefill_swa_staging_rings=staging_rings,
            prefill_swa_staging_slot_ids=staging_slot_ids,
            prefill_swa_staging_cap=staging_cap,
            prefill_swa_staging_stride_bytes=staging_stride,
            staging_runs=staging_runs,
            prefill_swa_staging_req_byte_offsets=staging_req_byte_offsets,
            prefill_swa_staging_req_caps=staging_req_caps,
            prefill_query_spans_cpu=prefill_query_spans_cpu,
            decode_view=decode_view,
            prefill_view=prefill_view,
            block_table=swa_block_table,
            slot_mapping=swa_slot_mapping,
            block_size=SWA_BLOCK_SIZE,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            is_valid_token=is_valid,
            token_to_req_indices=row_requests,
            decode_swa_indices=decode_swa_indices,
            decode_swa_lens=decode_swa_lens,
            prefill_seq_lens=prefill_seq_lens,
            prefill_gather_lens=prefill_gather_lens,
        )

        # Build shared compressed MLA latent & Indexer K metadata (skipped for SWA-only MTP).
        mla_by_src: dict[int, KeelMlaSourceMetadata] = {}
        comp_by_src: dict[int, KeelCompressorStepMetadata] = {}
        idx_by_src: dict[int, DeepseekV32IndexerMetadata] = {}
        comp_cap = self.cfg.compressor_ring_capacity

        if norm_mode != "mtp":
            empty_slots = self._get_empty_i64() if self._use_sm90_native else None
            idx_meta_cache_by_cr: dict[int, DeepseekV32IndexerMetadata] = {}
            mla_meta_cache_by_cr: dict[int, KeelMlaSourceMetadata] = {}
            c2_comp_meta: KeelCompressorStepMetadata | None = None
            for src_lid in self.cfg.kv_source_layer_ids:
                cr = self.cfg.layer_compress_ratio(src_lid)
                rows_per_page = self.cfg.page_tokens // cr
                if cr not in mla_meta_cache_by_cr:
                    if empty_slots is not None:
                        mla_slots = empty_slots
                    elif cr in mla_slots_by_cr:
                        mla_slots = mla_slots_by_cr[cr]
                    else:
                        mla_slots = self._build_compressed_slot_mapping(
                            member_slots,
                            member_positions,
                            member_query_lens,
                            KIND_MLA_LATENT,
                            page_tables,
                            cr,
                            rows_per_page,
                            member_cached_tokens=member_cached_tokens,
                        )
                    mla_meta_cache_by_cr[cr] = KeelMlaSourceMetadata(
                        block_table=mla_bt,
                        slot_mapping=mla_slots,
                        block_size=self.cfg.page_tokens,
                    )
                mla_by_src[src_lid] = mla_meta_cache_by_cr[cr]

                if cr not in idx_meta_cache_by_cr:
                    idx_slots = (
                        idx_slots_by_cr[cr]
                        if cr in idx_slots_by_cr
                        else self._build_compressed_slot_mapping(
                            member_slots,
                            member_positions,
                            member_query_lens,
                            KIND_INDEX_K,
                            page_tables,
                            cr,
                            rows_per_page,
                            member_cached_tokens=member_cached_tokens,
                        )
                    )
                    idx_meta_cache_by_cr[cr] = self._build_indexer_metadata(
                        idx_bt=idx_bt,
                        idx_slots=idx_slots,
                        seq_lens_list=seq_lens_list,
                        member_positions=member_positions,
                        member_query_lens=member_query_lens,
                        num_decodes=num_decodes,
                        num_decode_tokens=num_decode_tokens,
                        num_prefills=num_prefills,
                        num_prefill_tokens=num_prefill_tokens,
                        positions=positions,
                        compress_ratio=cr,
                        rows_per_page=rows_per_page,
                        max_seq=max_seq,
                        positions_i32=positions_i32,
                        comp_seq_lens=comp_seq_lens_by_cr.get(cr),
                    )
                idx_by_src[src_lid] = idx_meta_cache_by_cr[cr]
                if cr == 2 and not self._use_sm90_native:
                    if c2_comp_meta is None:
                        c2_slots = [
                            slot * comp_cap + ((pos0 + k) % comp_cap)
                            for slot, pos0, qlen in zip(
                                member_slots, member_positions, member_query_lens, strict=True
                            )
                            for k in range(qlen)
                        ]
                        c2_comp_meta = KeelCompressorStepMetadata(
                            slot_mapping=torch.tensor(
                                c2_slots, dtype=torch.int64, device=self.device
                            ),
                            query_start_loc=query_start_loc,
                            token_to_req_indices=row_requests,
                        )
                    comp_by_src[src_lid] = c2_comp_meta

        row_causal_limits_by_cr: dict[int, torch.Tensor] | None = None
        if norm_mode != "mtp" and unique_crs and num_tokens > 0:
            pos32 = positions_i32 if positions_i32 is not None else positions.to(torch.int32)
            pos_p1 = (pos32[:num_tokens] + 1).clamp_min(0)
            limits_map: dict[int, torch.Tensor] = {}
            for cr in unique_crs:
                if cr == 1:
                    limits_map[1] = pos_p1
                elif cr == 2:
                    limits_map[2] = torch.bitwise_right_shift(pos_p1, 1)
                else:
                    limits_map[cr] = torch.div(pos_p1, cr, rounding_mode="trunc")
            row_causal_limits_by_cr = limits_map

        step_meta = LayerStepMetadata(
            mode=norm_mode,
            swa_metadata=swa_meta,
            mla_metadata_by_source=mla_by_src,
            compressor_metadata_by_source=comp_by_src,
            indexer_metadata_by_source=idx_by_src,
            prefill_plan=prefill_plan,
            row_causal_limits_by_cr=row_causal_limits_by_cr,
        )
        return input_ids_out, positions, step_meta

    def build_prefill_stage_plan(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        member_wants_sample: list[bool],
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        late_tail_tokens: int | None = DEFAULT_PREFILL_LATE_TAIL_TOKENS,
        draft_seed_tail_tokens: int | None = DEFAULT_PREFILL_DRAFT_SEED_TAIL_TOKENS,
        member_late_keep_lens: list[int] | None = None,
        member_late_from: list[int | None] | None = None,
        member_seed_from: list[int | None] | None = None,
        member_cached_tokens: list[int] | None = None,
        enable_draft_seed: bool = True,
        precomputed_page_tables: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
    ) -> PrefillStagePlan | None:
        """Build Half-Prefill pruning plan (Early -> Late + DraftSeed).

        - **Early** runs layers ``0 .. cut_layer - 1`` plus ``cut_layer`` long-KV/Index-K
          write over all ``T`` rows.
        - **Late** runs layers ``cut_layer .. num_hidden_layers - 1`` over the tail
          window starting at ``late_from`` (explicit per-member across chunks, or
          defaulting to the last ``140`` rows for sampling chunks and empty otherwise).
        - **DraftSeed** defaults to the exact same ``140``-row window as Late
          (``seed_from == late_from``); when identical across all late requests,
          ``draft_seed_matches_late`` lets Late and DraftSeed run in one
          unified pass without an extra ``index_select`` or CUDA Graph split.
        """
        cut_layer = self.cfg.last_kv_source_layer_id
        if cut_layer < 0 or cut_layer >= self.cfg.num_hidden_layers:
            return None

        ring_cap = self._ws_ring_cap()
        max_ring_write = min(ring_cap, ops.SLIDING_WINDOW)

        late_row_indices_list: list[int] = []
        late_row_ranges_list: list[tuple[int, int]] = []
        late_slots: list[int] = []
        late_positions_first: list[int] = []
        late_qlens: list[int] = []
        late_cached_list: list[int] = []
        late_request_last_row: dict[int, int] = {}
        late_req_spans: list[tuple[int, int, int]] = []

        # Defer per-token DraftSeed expansion until we know `all_seed_match_late == False`.
        seed_records: list[tuple[int, int, int, int, int]] = []
        draft_seed_slots: list[int] = []
        draft_seed_spans: list[tuple[int, int, int]] = []
        draft_seed_min_write_list: list[int] = []

        draft_enabled = bool(enable_draft_seed and self.cfg.num_draft_layers > 0)
        all_seed_match_late = draft_enabled

        early_cursor = 0
        late_cursor = 0
        for r_idx, (slot, pos0, qlen, wants_sample) in enumerate(
            zip(
                member_slots,
                member_positions,
                member_query_lens,
                member_wants_sample,
                strict=True,
            )
        ):
            chunk_end = pos0 + qlen
            explicit_late_from = (
                member_late_from[r_idx]
                if (member_late_from is not None and r_idx < len(member_late_from))
                else None
            )
            explicit_seed_from = (
                member_seed_from[r_idx]
                if (member_seed_from is not None and r_idx < len(member_seed_from))
                else None
            )
            req_cached = (
                int(member_cached_tokens[r_idx])
                if (member_cached_tokens is not None and r_idx < len(member_cached_tokens))
                else 0
            )

            if explicit_late_from is not None:
                late_start = max(pos0, int(explicit_late_from))
                keep = max(0, chunk_end - late_start)
            elif member_late_keep_lens is not None:
                keep = max(0, min(qlen, int(member_late_keep_lens[r_idx])))
            elif not wants_sample:
                keep = 0
            elif late_tail_tokens is None or late_tail_tokens <= 0:
                keep = qlen
            else:
                keep = min(qlen, int(late_tail_tokens))

            if keep > 0:
                drop = qlen - keep
                row_start = early_cursor + drop
                late_first_pos = pos0 + drop
                late_end_pos = chunk_end
                late_row_indices_list.extend(range(row_start, early_cursor + qlen))
                late_row_ranges_list.append((row_start, early_cursor + qlen))
                late_slots.append(slot)
                late_positions_first.append(late_first_pos)
                late_qlens.append(keep)
                late_cached_list.append(req_cached)
                late_request_last_row[r_idx] = late_cursor + keep - 1
                late_req_spans.append((slot, late_first_pos, late_end_pos))

                if draft_enabled:
                    if explicit_seed_from is not None:
                        seed_start = max(late_first_pos, int(explicit_seed_from))
                        seed_len = max(0, late_end_pos - seed_start)
                    elif (
                        draft_seed_tail_tokens is None
                        or draft_seed_tail_tokens <= 0
                        or draft_seed_tail_tokens == late_tail_tokens
                    ):
                        # Default: MTP warmup matches Layer 21-40 exactly (no graph split).
                        seed_start = late_first_pos
                        seed_len = keep
                    else:
                        seed_len = min(keep, int(draft_seed_tail_tokens))
                        seed_start = late_end_pos - seed_len

                    if seed_len != keep or seed_start != late_first_pos:
                        all_seed_match_late = False

                    if seed_len > 0:
                        seed_off = seed_start - late_first_pos
                        seed_req_idx = len(draft_seed_slots)
                        draft_seed_slots.append(slot)
                        draft_seed_spans.append((slot, seed_start, late_end_pos))
                        draft_seed_min_write_list.append(
                            max(seed_start, late_end_pos - max_ring_write)
                        )
                        seed_records.append(
                            (seed_req_idx, late_cursor + seed_off, seed_start, seed_len, slot)
                        )

                late_cursor += keep
            early_cursor += qlen

        if late_cursor == 0:
            return PrefillStagePlan(
                cut_layer=cut_layer,
                late_row_indices=torch.empty((0,), dtype=torch.int64, device=self.device),
                late_positions=None,
                late_step_meta=None,
                late_request_last_row={},
                late_req_spans=[],
                draft_seed_late_indices=None,
                draft_seed_positions=None,
                draft_seed_row_requests=None,
                draft_seed_req_slot_ids=None,
                draft_seed_spans=[],
                draft_seed_matches_late=False,
                draft_seed_min_write_pos=None,
            )

        late_positions, late_step_meta = self.build(
            mode="prefill",
            member_slots=late_slots,
            member_positions=late_positions_first,
            member_query_lens=late_qlens,
            page_tables=page_tables,
            member_cached_tokens=late_cached_list if any(c > 0 for c in late_cached_list) else None,
            precomputed_page_tables=precomputed_page_tables,
        )

        # Coalesce late_row_indices and draft_seed tensors via pinned H2D on CUDA.
        n_late = len(late_row_indices_list)
        if draft_seed_slots:
            if all_seed_match_late:
                if self.device.type == "cuda":
                    n_min = len(draft_seed_min_write_list)
                    p32, p64, ev = self._acquire_pinned_buffers(max(1, n_min), max(1, n_late))
                    write_op = _get_native_kv_op("write_slot_pages_pinned")
                    if write_op is not None:
                        write_op(p32, 0, draft_seed_min_write_list)
                    else:
                        p32[:n_min] = torch.tensor(draft_seed_min_write_list, dtype=torch.int32)
                    p64[:n_late] = torch.tensor(late_row_indices_list, dtype=torch.int64)
                    draft_seed_min_write_pos = p32[:n_min].to(self.device, non_blocking=True)
                    late_row_indices = p64[:n_late].to(self.device, non_blocking=True)
                    if ev is not None:
                        ev.record(torch.cuda.current_stream(self.device))
                else:
                    late_row_indices = torch.tensor(
                        late_row_indices_list, dtype=torch.int64, device=self.device
                    )
                    draft_seed_min_write_pos = torch.tensor(
                        draft_seed_min_write_list, dtype=torch.int32, device=self.device
                    )
                draft_seed_late_indices = None
                draft_seed_positions = late_positions
                draft_seed_row_requests = late_step_meta.swa_metadata.row_requests
                draft_seed_req_slot_ids = late_step_meta.swa_metadata.req_slot_ids
            else:
                draft_seed_late_indices_list: list[int] = []
                draft_seed_positions_list: list[int] = []
                draft_seed_row_reqs_list: list[int] = []
                for seed_req_idx, l_base, s_start, s_len, _slot in seed_records:
                    draft_seed_late_indices_list.extend(range(l_base, l_base + s_len))
                    draft_seed_positions_list.extend(range(s_start, s_start + s_len))
                    draft_seed_row_reqs_list.extend([seed_req_idx] * s_len)
                if self.device.type == "cuda":
                    n_min = len(draft_seed_min_write_list)
                    n_sr = len(draft_seed_row_reqs_list)
                    n_ss = len(draft_seed_slots)
                    n_sl = len(draft_seed_late_indices_list)
                    n_sp = len(draft_seed_positions_list)
                    p32, p64, ev = self._acquire_pinned_buffers(
                        max(1, n_min + n_sr + n_ss),
                        max(1, n_late + n_sl + n_sp),
                    )
                    p32[:n_min] = torch.tensor(draft_seed_min_write_list, dtype=torch.int32)
                    p32[n_min : n_min + n_sr] = torch.tensor(
                        draft_seed_row_reqs_list, dtype=torch.int32
                    )
                    p32[n_min + n_sr : n_min + n_sr + n_ss] = torch.tensor(
                        draft_seed_slots, dtype=torch.int32
                    )
                    p64[:n_late] = torch.tensor(late_row_indices_list, dtype=torch.int64)
                    p64[n_late : n_late + n_sl] = torch.tensor(
                        draft_seed_late_indices_list, dtype=torch.int64
                    )
                    p64[n_late + n_sl : n_late + n_sl + n_sp] = torch.tensor(
                        draft_seed_positions_list, dtype=torch.int64
                    )
                    d32 = p32[: n_min + n_sr + n_ss].to(self.device, non_blocking=True)
                    d64 = p64[: n_late + n_sl + n_sp].to(self.device, non_blocking=True)
                    if ev is not None:
                        ev.record(torch.cuda.current_stream(self.device))
                    draft_seed_min_write_pos = d32[:n_min]
                    draft_seed_row_requests = d32[n_min : n_min + n_sr]
                    draft_seed_req_slot_ids = d32[n_min + n_sr :]
                    late_row_indices = d64[:n_late]
                    draft_seed_late_indices = d64[n_late : n_late + n_sl]
                    draft_seed_positions = d64[n_late + n_sl :]
                else:
                    late_row_indices = torch.tensor(
                        late_row_indices_list, dtype=torch.int64, device=self.device
                    )
                    draft_seed_min_write_pos = torch.tensor(
                        draft_seed_min_write_list, dtype=torch.int32, device=self.device
                    )
                    draft_seed_late_indices = torch.tensor(
                        draft_seed_late_indices_list, dtype=torch.int64, device=self.device
                    )
                    draft_seed_positions = torch.tensor(
                        draft_seed_positions_list, dtype=torch.int64, device=self.device
                    )
                    draft_seed_row_requests = torch.tensor(
                        draft_seed_row_reqs_list, dtype=torch.int32, device=self.device
                    )
                    draft_seed_req_slot_ids = torch.tensor(
                        draft_seed_slots, dtype=torch.int32, device=self.device
                    )
        else:
            all_seed_match_late = False
            if self.device.type == "cuda":
                _, p64, ev = self._acquire_pinned_buffers(1, max(1, n_late))
                p64[:n_late] = torch.tensor(late_row_indices_list, dtype=torch.int64)
                late_row_indices = p64[:n_late].to(self.device, non_blocking=True)
                if ev is not None:
                    ev.record(torch.cuda.current_stream(self.device))
            else:
                late_row_indices = torch.tensor(
                    late_row_indices_list, dtype=torch.int64, device=self.device
                )
            draft_seed_late_indices = None
            draft_seed_positions = None
            draft_seed_row_requests = None
            draft_seed_req_slot_ids = None
            draft_seed_min_write_pos = None

        return PrefillStagePlan(
            cut_layer=cut_layer,
            late_row_indices=late_row_indices,
            late_positions=late_positions,
            late_step_meta=late_step_meta,
            late_request_last_row=late_request_last_row,
            late_req_spans=late_req_spans,
            draft_seed_late_indices=draft_seed_late_indices,
            draft_seed_positions=draft_seed_positions,
            draft_seed_row_requests=draft_seed_row_requests,
            draft_seed_req_slot_ids=draft_seed_req_slot_ids,
            draft_seed_spans=draft_seed_spans,
            draft_seed_matches_late=all_seed_match_late,
            draft_seed_min_write_pos=draft_seed_min_write_pos,
            late_row_ranges=tuple(late_row_ranges_list),
        )

    def _build_indexer_metadata(
        self,
        *,
        idx_bt: torch.Tensor,
        idx_slots: torch.Tensor,
        seq_lens_list: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        num_decodes: int,
        num_decode_tokens: int,
        num_prefills: int,
        num_prefill_tokens: int,
        positions: torch.Tensor,
        compress_ratio: int,
        rows_per_page: int,
        max_seq: int,
        positions_i32: torch.Tensor | None = None,
        comp_seq_lens: torch.Tensor | None = None,
    ) -> DeepseekV32IndexerMetadata:
        comp_seq_lens_list = [s // compress_ratio for s in seq_lens_list]
        if comp_seq_lens is None:
            comp_seq_lens = torch.tensor(
                comp_seq_lens_list, dtype=torch.int32, device=self.device
            )
        pos32 = positions_i32 if positions_i32 is not None else positions.to(torch.int32)

        # Hopper SM90 uses native indexer kernels and does not consume DeepGEMM decode/prefill metadata.
        if self._is_hopper:
            return DeepseekV32IndexerMetadata(
                seq_lens=comp_seq_lens,
                max_seq_len=max_seq,
                slot_mapping=idx_slots,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                num_prefills=num_prefills,
                num_prefill_tokens=num_prefill_tokens,
                decode=None,
                prefill=None,
                positions=pos32,
                block_table=idx_bt,
            )

        decode_meta: DeepSeekV32IndexerDecodeMetadata | None = None
        if num_decodes > 0:
            dec_qlens = member_query_lens[:num_decodes]
            is_uniform = len(set(dec_qlens)) <= 1
            max_q = max(dec_qlens)
            if is_uniform and max_q > 1:
                dec_seq_rows = [
                    [
                        (member_positions[r] + k + 1) // compress_ratio
                        for k in range(max_q)
                    ]
                    for r in range(num_decodes)
                ]
                dec_seq_lens = torch.tensor(
                    dec_seq_rows, dtype=torch.int32, device=self.device
                )
            else:
                dec_seq_lens = comp_seq_lens[:num_decodes].unsqueeze(-1).contiguous()
            decode_lens = torch.tensor(dec_qlens, dtype=torch.int32, device=self.device)
            if self.device.type == "cuda" and has_deep_gemm():
                sched_meta = get_paged_mqa_logits_metadata(
                    dec_seq_lens, rows_per_page, self._num_sms
                )
            else:
                sched_meta = torch.empty((0,), dtype=torch.int32, device=self.device)
            decode_meta = DeepSeekV32IndexerDecodeMetadata(
                block_table=idx_bt[:num_decodes],
                seq_lens=dec_seq_lens,
                decode_lens=decode_lens,
                requires_padding=not is_uniform,
                schedule_metadata=sched_meta,
                global_seq_lens=dec_seq_lens,
                per_req_decode_lens=decode_lens,
                decode_is_uniform=is_uniform,
                write_max_decode_len=max_q,
            )

        prefill_meta: DeepseekV32IndexerPrefillMetadata | None = None
        if num_prefills > 0:
            pf_comp_lens = comp_seq_lens_list[num_decodes:]
            cu_list = [0]
            for cl in pf_comp_lens:
                cu_list.append(cu_list[-1] + cl)
            total_comp = cu_list[-1]
            ks_list: list[int] = []
            ke_list: list[int] = []
            tok_to_seq_list: list[int] = []
            for p_idx in range(num_prefills):
                r_idx = num_decodes + p_idx
                row_start = cu_list[p_idx]
                pos0 = member_positions[r_idx]
                qlen = member_query_lens[r_idx]
                for k in range(qlen):
                    ks_list.append(row_start)
                    ke_list.append(row_start + (pos0 + k + 1) // compress_ratio)
                tok_to_seq_list.extend([p_idx] * pf_comp_lens[p_idx])

            cu_seq_lens = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
            chunk = DeepseekV32IndexerPrefillChunkMetadata(
                block_table=idx_bt[num_decodes:],
                cu_seqlen_ks=torch.tensor(ks_list, dtype=torch.int32, device=self.device),
                cu_seqlen_ke=torch.tensor(ke_list, dtype=torch.int32, device=self.device),
                cu_seq_lens=cu_seq_lens,
                token_to_seq=torch.tensor(
                    tok_to_seq_list, dtype=torch.int32, device=self.device
                ),
                total_seq_lens=total_comp,
                max_seqlen_k=max(pf_comp_lens, default=0),
                token_start=num_decode_tokens,
                token_end=num_decode_tokens + num_prefill_tokens,
                num_reqs=num_prefills,
                skip_kv_gather=False,
                local_cu_seq_lens=cu_seq_lens,
                local_total_seq_lens=total_comp,
                max_local_total_seq_lens=total_comp,
            )
            prefill_meta = DeepseekV32IndexerPrefillMetadata(
                chunks=[chunk],
                max_prefill_seq_len=max(pf_comp_lens, default=0),
            )

        return DeepseekV32IndexerMetadata(
            seq_lens=comp_seq_lens,
            max_seq_len=max_seq,
            slot_mapping=idx_slots,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            decode=decode_meta,
            prefill=prefill_meta,
            positions=positions.to(torch.int32),
            block_table=idx_bt,
        )

    def _build_block_table_and_counts(
        self,
        member_slots: list[int],
        kind_id: int,
        page_tables: dict[tuple[int, int], list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [page_tables.get((s, kind_id), []) for s in member_slots]
        width = max(1, max((len(r) for r in rows), default=1))
        table = torch.zeros((len(member_slots), width), dtype=torch.int32)
        counts = torch.zeros((len(member_slots),), dtype=torch.int32)
        for i, pages in enumerate(rows):
            counts[i] = len(pages)
            if pages:
                table[i, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
        return table.to(self.device), counts.to(self.device)

    def _compute_compressed_slot_mapping_list(
        self,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        kind_id: int,
        page_tables: dict[tuple[int, int], list[int]],
        compress_ratio: int,
        rows_per_page: int,
        *,
        member_cached_tokens: list[int] | None = None,
    ) -> list[int]:
        out: list[int] = []
        for r_idx, (slot, pos0, qlen) in enumerate(
            zip(member_slots, member_positions, member_query_lens, strict=True)
        ):
            pages = page_tables.get((slot, kind_id), [])
            req_cached = (
                int(member_cached_tokens[r_idx])
                if (member_cached_tokens is not None and r_idx < len(member_cached_tokens))
                else 0
            )
            for k in range(qlen):
                p = pos0 + k
                if p < req_cached or (p + 1) % compress_ratio != 0:
                    out.append(-1)
                    continue
                comp_pos = p // compress_ratio
                page_idx = comp_pos // rows_per_page
                in_page = comp_pos % rows_per_page
                if page_idx < len(pages) and pages[page_idx] >= 0:
                    out.append(pages[page_idx] * rows_per_page + in_page)
                else:
                    out.append(-1)
        return out

    def _build_compressed_slot_mapping(
        self,
        member_slots: list[int],
        member_positions: list[int],
        member_query_lens: list[int],
        kind_id: int,
        page_tables: dict[tuple[int, int], list[int]],
        compress_ratio: int,
        rows_per_page: int,
        *,
        member_cached_tokens: list[int] | None = None,
    ) -> torch.Tensor:
        out = self._compute_compressed_slot_mapping_list(
            member_slots,
            member_positions,
            member_query_lens,
            kind_id,
            page_tables,
            compress_ratio,
            rows_per_page,
            member_cached_tokens=member_cached_tokens,
        )
        return torch.tensor(out, dtype=torch.int64, device=self.device)


def context_regime_for_max_seq(cfg: DeepSeekV41Config, max_seq: int) -> int:
    """Classify ``max_seq`` into indexer short-context bypass regime for CUDA Graph keying.

    - ``0``: ``max_seq <= index_topk`` (all C1 & C2 indexers take short-context bypass)
    - ``1``: ``index_topk < max_seq <= 2 * index_topk`` (C1 scores, C2 bypasses)
    - ``2``: ``max_seq > 2 * index_topk`` (all C1 & C2 indexers score)
    """
    topk = max(1, int(cfg.index_topk))
    if max_seq <= topk:
        return 0
    if max_seq <= 2 * topk:
        return 1
    return 2


def max_seq_for_context_regime(cfg: DeepSeekV41Config, regime: int) -> int:
    """Representative ``max_seq_len`` matching ``context_regime_for_max_seq``."""
    topk = max(1, int(cfg.index_topk))
    if regime == 0:
        return topk
    if regime == 1:
        return 2 * topk
    return int(cfg.max_position_embeddings)


def _alloc_tbo_staging_layout(
    lengths: list[int],
    buf_holder: list[torch.Tensor | None],
    slot_idx: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    tuple[PrefillStagingRun, ...],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Allocate compact SWA staging rings for one Early Prefill TBO microbatch."""
    caps = [max(ops.SLIDING_WINDOW, ops.align_up(n, 32)) for n in lengths]
    peak = max(caps)
    groups: list[tuple[int, int, int]] = []
    if (
        len(caps) * peak > 2 * sum(caps)
        and (device.type == "cpu" or ops.has_native_batch_mla_views())
    ):
        first = 0
        low = high = caps[0]
        for i, cap in enumerate(caps):
            if max(high, cap) > 2 * min(low, cap):
                groups.append((first, i, high))
                first = i
                low = high = cap
            low, high = min(low, cap), max(high, cap)
        groups.append((first, len(caps), high))
    if not groups:
        groups = [(0, len(caps), peak)]

    needed = sum((hi - lo) * cap for lo, hi, cap in groups) * ops.SWA_ROW_BYTES
    buf = buf_holder[slot_idx]
    if buf is None or buf.device != device or buf.numel() < needed:
        buf = torch.empty(
            ops.align_up(needed, 256 * 1024), dtype=torch.uint8, device=device
        )
        buf_holder[slot_idx] = buf
    slab = buf[:needed]
    ids = torch.arange(len(lengths), dtype=torch.int32, device=device)
    if len(groups) == 1:
        stride = peak * ops.SWA_ROW_BYTES
        return slab.view(len(lengths), stride), ids, peak, stride, (), None, None

    runs: list[PrefillStagingRun] = []
    offset = row = 0
    for lo, hi, cap in groups:
        stride = cap * ops.SWA_ROW_BYTES
        end = offset + (hi - lo) * stride
        next_row = row + sum(lengths[lo:hi])
        rings = slab[offset:end].view(hi - lo, stride)
        runs.append(PrefillStagingRun(slice(lo, hi), slice(row, next_row), rings, cap, offset))
        offset, row = end, next_row
    local_ids = torch.cat([ids[: hi - lo] for lo, hi, _ in groups])
    cap = ops.SLIDING_WINDOW
    runs_t = tuple(runs)
    req_offs, req_caps = build_prefill_staging_req_table(runs_t, len(lengths), device)
    return slab, local_ids, cap, cap * ops.SWA_ROW_BYTES, runs_t, req_offs, req_caps


def choose_prefill_tbo_split(
    spans_cpu: tuple[tuple[int, int, int], ...],
    total_rows: int,
    *,
    min_half_rows: int = 128,
) -> int | None:
    """Deterministically choose microbatch split row ``T_a`` for Early Prefill TBO.

    Every TP rank receives identical ``spans_cpu`` and ``total_rows``, guaranteeing
    identical split decisions across ranks with zero collective synchronization:
    1. Prefer an exact request boundary within ``[0.35 * T, 0.65 * T]`` closest to ``T / 2``.
    2. Otherwise split inside the request spanning ``T / 2`` at an even (ideally
       64-token-aligned) sequence position so C2 compression pairs close cleanly on
       microbatch A and SWA commit transfers the exact 128-token boundary to B.
    """
    if not spans_cpu or total_rows < 2 * min_half_rows:
        return None
    target = total_rows // 2
    lo_bound = max(min_half_rows, int(0.35 * total_rows))
    hi_bound = min(total_rows - min_half_rows, int(0.65 * total_rows))

    best_boundary: int | None = None
    best_dist = total_rows + 1
    for rb, _rc, _fp in spans_cpu[1:]:
        if lo_bound <= rb <= hi_bound:
            dist = abs(rb - target)
            if dist < best_dist:
                best_dist = dist
                best_boundary = rb
    if best_boundary is not None:
        return best_boundary

    # Mid-request split inside the request containing target.
    for rb, rc, fp in spans_cpu:
        re = rb + rc
        if rb <= target < re:
            p_end = fp + rc
            # Align split sequence position to 64 (even & page-friendly), fallback to even.
            raw_pos = fp + (target - rb)
            for align in (64, 32, 2):
                cand_pos = (raw_pos // align) * align
                if cand_pos - fp < ops.SLIDING_WINDOW:
                    cand_pos = ((fp + ops.SLIDING_WINDOW + align - 1) // align) * align
                split_row = rb + (cand_pos - fp)
                if (
                    cand_pos % 2 == 0
                    and cand_pos - fp >= ops.SLIDING_WINDOW
                    and p_end - cand_pos >= ops.SLIDING_WINDOW
                    and split_row >= min_half_rows
                    and total_rows - split_row >= min_half_rows
                ):
                    return split_row
            return None
    return None


def split_prefill_step_metadata(
    step_meta: LayerStepMetadata,
    cfg: DeepSeekV41Config,
    split_row: int,
    staging_bufs: list[torch.Tensor | None],
) -> tuple[LayerStepMetadata, LayerStepMetadata] | None:
    """Split a Early Prefill ``LayerStepMetadata`` into ``A = [0, split_row)`` and ``B = [split_row, T)``.

    Preserves exact causal semantics for both disjoint packed batches and mid-request
    splits (single-request 8K/16K, chunked 16K @ prefix) without any GPU-to-CPU sync.
    """
    if step_meta.mode != "prefill" or step_meta.compressor_metadata_by_source:
        return None
    swa = step_meta.swa_metadata
    spans_cpu = swa.prefill_query_spans_cpu
    if not spans_cpu:
        return None
    total_rows = sum(rc for _, rc, _ in spans_cpu)
    if not (0 < split_row < total_rows):
        return None
    device = swa.query_spans.device

    spans_a: list[tuple[int, int, int, int]] = []
    spans_b: list[tuple[int, int, int, int]] = []
    mid_split_req: int | None = None
    mid_split_pos = 0
    rb_a = 0
    rb_b = 0
    for r_idx, (rb, rc, fp) in enumerate(spans_cpu):
        re = rb + rc
        if re <= split_row:
            spans_a.append((r_idx, rb_a, rc, fp))
            rb_a += rc
        elif rb >= split_row:
            spans_b.append((r_idx, rb_b, rc, fp))
            rb_b += rc
        else:
            rc_a = split_row - rb
            rc_b = re - split_row
            p_mid = fp + rc_a
            if p_mid % 2 != 0 or rc_a < ops.SLIDING_WINDOW or rc_b <= 0:
                return None
            mid_split_req = r_idx
            mid_split_pos = p_mid
            spans_a.append((r_idx, rb_a, rc_a, fp))
            rb_a += rc_a
            spans_b.append((r_idx, rb_b, rc_b, p_mid))
            rb_b += rc_b

    if not spans_a or not spans_b:
        return None
    t_a = rb_a
    t_b = rb_b
    if t_a != split_row or t_a + t_b != total_rows:
        return None

    req_hi_a = spans_a[-1][0] + 1
    req_lo_b = spans_b[0][0]
    b_a = len(spans_a)
    b_b = len(spans_b)

    qs_a_list = [(rb, rc, fp) for _, rb, rc, fp in spans_a]
    qs_b_list = [(rb, rc, fp) for _, rb, rc, fp in spans_b]
    qsl_a_list = [0]
    for _, _, rc, _ in spans_a:
        qsl_a_list.append(qsl_a_list[-1] + rc)
    qsl_b_list = [0]
    for _, _, rc, _ in spans_b:
        qsl_b_list.append(qsl_b_list[-1] + rc)

    tiles_a_list: list[int] = []
    for req_i, (_, rb, rc, _) in enumerate(spans_a):
        for off in range(0, rc, PREFILL_QUERY_TILE_ROWS):
            tiles_a_list.extend((req_i, rb + off, min(PREFILL_QUERY_TILE_ROWS, rc - off)))
    tiles_b_list: list[int] = []
    for req_i, (_, rb, rc, _) in enumerate(spans_b):
        for off in range(0, rc, PREFILL_QUERY_TILE_ROWS):
            tiles_b_list.extend((req_i, rb + off, min(PREFILL_QUERY_TILE_ROWS, rc - off)))

    # Coalesce all tiny int32 host descriptors into one H2D transfer.
    pack_i32: list[int] = []
    for rb, rc, fp in qs_a_list:
        pack_i32.extend((rb, rc, fp))
    for rb, rc, fp in qs_b_list:
        pack_i32.extend((rb, rc, fp))
    pack_i32.extend(tiles_a_list)
    pack_i32.extend(tiles_b_list)
    pack_i32.extend(qsl_a_list)
    pack_i32.extend(qsl_b_list)
    pack_i32.extend((t_a, b_a, t_b, b_b))
    dev_i32 = torch.tensor(pack_i32, dtype=torch.int32, device=device)

    o = 0
    query_spans_a = dev_i32[o : o + b_a * 3].view(b_a, 3)
    o += b_a * 3
    query_spans_b = dev_i32[o : o + b_b * 3].view(b_b, 3)
    o += b_b * 3
    n_ta = len(tiles_a_list) // 3
    query_tiles_a = dev_i32[o : o + n_ta * 3].view(n_ta, 3)
    o += n_ta * 3
    n_tb = len(tiles_b_list) // 3
    query_tiles_b = dev_i32[o : o + n_tb * 3].view(n_tb, 3)
    o += n_tb * 3
    qsl_a = dev_i32[o : o + b_a + 1]
    o += b_a + 1
    qsl_b = dev_i32[o : o + b_b + 1]
    o += b_b + 1
    dev_rows_a = dev_i32[o : o + 1]
    dev_reqs_a = dev_i32[o + 1 : o + 2]
    dev_rows_b = dev_i32[o + 2 : o + 3]
    dev_reqs_b = dev_i32[o + 3 : o + 4]

    row_reqs_a = swa.row_requests[:t_a]
    row_reqs_b = (
        swa.row_requests[t_a:]
        if req_lo_b == 0
        else (swa.row_requests[t_a:] - req_lo_b).contiguous()
    )

    committed_a = swa.committed_tokens[:req_hi_a]
    if mid_split_req is not None:
        committed_b = swa.committed_tokens[req_lo_b:].clone()
        committed_b[0] = mid_split_pos
    else:
        committed_b = swa.committed_tokens[req_lo_b:]

    if swa.seq_lens is not None:
        if mid_split_req is not None:
            seq_lens_a = swa.seq_lens[:req_hi_a].clone()
            seq_lens_a[-1] = mid_split_pos
        else:
            seq_lens_a = swa.seq_lens[:req_hi_a]
        seq_lens_b = swa.seq_lens[req_lo_b:]
    else:
        seq_lens_a = seq_lens_b = None

    early_vb_a = swa.swa_early_valid_begin[:req_hi_a]
    early_ve_a = swa.swa_early_valid_end[:req_hi_a]
    if mid_split_req is not None:
        # Microbatch A commits its trailing SLIDING_WINDOW positions [p_mid - 128, p_mid)
        # into the persistent SWA ring before microbatch B runs attention on each layer.
        early_vb_b = swa.swa_early_valid_begin[req_lo_b:].clone()
        early_ve_b = swa.swa_early_valid_end[req_lo_b:].clone()
        early_vb_b[0] = max(0, mid_split_pos - ops.SLIDING_WINDOW)
        early_ve_b[0] = mid_split_pos
    else:
        early_vb_b = swa.swa_early_valid_begin[req_lo_b:]
        early_ve_b = swa.swa_early_valid_end[req_lo_b:]

    if swa.prefill_swa_staging_rings is not None:
        (
            st_rings_a,
            st_ids_a,
            st_cap_a,
            st_stride_a,
            st_runs_a,
            st_offs_a,
            st_rcaps_a,
        ) = _alloc_tbo_staging_layout(
            [rc for _, _, rc, _ in spans_a], staging_bufs, 0, device
        )
        (
            st_rings_b,
            st_ids_b,
            st_cap_b,
            st_stride_b,
            st_runs_b,
            st_offs_b,
            st_rcaps_b,
        ) = _alloc_tbo_staging_layout(
            [rc for _, _, rc, _ in spans_b], staging_bufs, 1, device
        )
    else:
        st_rings_a = st_ids_a = st_offs_a = st_rcaps_a = None
        st_rings_b = st_ids_b = st_offs_b = st_rcaps_b = None
        st_cap_a = st_stride_a = st_cap_b = st_stride_b = 0
        st_runs_a = st_runs_b = ()

    max_seq_a = max(fp + rc for _, _, rc, fp in spans_a)
    max_seq_b = max(fp + rc for _, _, rc, fp in spans_b)
    max_vis_a = max(
        ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
        min(max_seq_a, cfg.index_topk + cfg.sliding_window + ops.DRAFT_BLOCK_SIZE),
    )
    max_vis_b = max(
        ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
        min(max_seq_b, cfg.index_topk + cfg.sliding_window + ops.DRAFT_BLOCK_SIZE),
    )

    swa_a = KeelSwaStepMetadata(
        query_spans=query_spans_a,
        row_requests=row_reqs_a,
        req_slot_ids=swa.req_slot_ids[:req_hi_a],
        page_table=swa.page_table[:req_hi_a],
        page_counts=swa.page_counts[:req_hi_a],
        committed_tokens=committed_a,
        tokens_per_page=swa.tokens_per_page,
        device_rows=dev_rows_a,
        device_requests=dev_reqs_a,
        swa_ring_cap=swa.swa_ring_cap,
        swa_ring_stride_bytes=swa.swa_ring_stride_bytes,
        swa_early_valid_begin=early_vb_a,
        swa_early_valid_end=early_ve_a,
        swa_late_valid_begin=swa.swa_late_valid_begin[:req_hi_a],
        swa_late_valid_end=swa.swa_late_valid_end[:req_hi_a],
        swa_draft_valid_begin=swa.swa_draft_valid_begin[:req_hi_a],
        swa_draft_valid_end=swa.swa_draft_valid_end[:req_hi_a],
        max_visible_tokens=max_vis_a,
        query_tiles=query_tiles_a,
        req_cached_tokens=(
            swa.req_cached_tokens[:req_hi_a] if swa.req_cached_tokens is not None else None
        ),
        prefill_swa_staging_rings=st_rings_a,
        prefill_swa_staging_slot_ids=st_ids_a,
        prefill_swa_staging_cap=st_cap_a,
        prefill_swa_staging_stride_bytes=st_stride_a,
        staging_runs=st_runs_a,
        prefill_swa_staging_req_byte_offsets=st_offs_a,
        prefill_swa_staging_req_caps=st_rcaps_a,
        prefill_query_spans_cpu=tuple(qs_a_list),
        block_table=swa.block_table[:req_hi_a] if swa.block_table is not None else None,
        slot_mapping=(
            swa.slot_mapping[:t_a]
            if (swa.slot_mapping is not None and swa.slot_mapping.numel() >= t_a)
            else swa.slot_mapping
        ),
        block_size=swa.block_size,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefill_tokens=t_a,
        seq_lens=seq_lens_a,
        query_start_loc=qsl_a,
        query_start_loc_cpu=torch.tensor(qsl_a_list, dtype=torch.int32),
        is_valid_token=(
            swa.is_valid_token[:t_a] if swa.is_valid_token is not None else None
        ),
        token_to_req_indices=row_reqs_a,
        prefill_seq_lens=seq_lens_a,
        page_table_idx_is_slot_indexed=swa.page_table_idx_is_slot_indexed,
    )

    swa_b = KeelSwaStepMetadata(
        query_spans=query_spans_b,
        row_requests=row_reqs_b,
        req_slot_ids=swa.req_slot_ids[req_lo_b:],
        page_table=swa.page_table[req_lo_b:],
        page_counts=swa.page_counts[req_lo_b:],
        committed_tokens=committed_b,
        tokens_per_page=swa.tokens_per_page,
        device_rows=dev_rows_b,
        device_requests=dev_reqs_b,
        swa_ring_cap=swa.swa_ring_cap,
        swa_ring_stride_bytes=swa.swa_ring_stride_bytes,
        swa_early_valid_begin=early_vb_b,
        swa_early_valid_end=early_ve_b,
        swa_late_valid_begin=swa.swa_late_valid_begin[req_lo_b:],
        swa_late_valid_end=swa.swa_late_valid_end[req_lo_b:],
        swa_draft_valid_begin=swa.swa_draft_valid_begin[req_lo_b:],
        swa_draft_valid_end=swa.swa_draft_valid_end[req_lo_b:],
        max_visible_tokens=max_vis_b,
        query_tiles=query_tiles_b,
        req_cached_tokens=(
            swa.req_cached_tokens[req_lo_b:] if swa.req_cached_tokens is not None else None
        ),
        prefill_swa_staging_rings=st_rings_b,
        prefill_swa_staging_slot_ids=st_ids_b,
        prefill_swa_staging_cap=st_cap_b,
        prefill_swa_staging_stride_bytes=st_stride_b,
        staging_runs=st_runs_b,
        prefill_swa_staging_req_byte_offsets=st_offs_b,
        prefill_swa_staging_req_caps=st_rcaps_b,
        prefill_query_spans_cpu=tuple(qs_b_list),
        block_table=swa.block_table[req_lo_b:] if swa.block_table is not None else None,
        slot_mapping=(
            swa.slot_mapping[t_a:]
            if (swa.slot_mapping is not None and swa.slot_mapping.numel() >= total_rows)
            else swa.slot_mapping
        ),
        block_size=swa.block_size,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefill_tokens=t_b,
        seq_lens=seq_lens_b,
        query_start_loc=qsl_b,
        query_start_loc_cpu=torch.tensor(qsl_b_list, dtype=torch.int32),
        is_valid_token=(
            swa.is_valid_token[t_a:] if swa.is_valid_token is not None else None
        ),
        token_to_req_indices=row_reqs_b,
        prefill_seq_lens=seq_lens_b,
        page_table_idx_is_slot_indexed=swa.page_table_idx_is_slot_indexed,
    )

    mla_a: dict[int, KeelMlaSourceMetadata] = {}
    mla_b: dict[int, KeelMlaSourceMetadata] = {}
    for src_lid, mm in step_meta.mla_metadata_by_source.items():
        has_slots = mm.slot_mapping.numel() >= total_rows
        mla_a[src_lid] = KeelMlaSourceMetadata(
            block_table=mm.block_table[:req_hi_a],
            slot_mapping=mm.slot_mapping[:t_a] if has_slots else mm.slot_mapping,
            block_size=mm.block_size,
        )
        mla_b[src_lid] = KeelMlaSourceMetadata(
            block_table=mm.block_table[req_lo_b:],
            slot_mapping=mm.slot_mapping[t_a:] if has_slots else mm.slot_mapping,
            block_size=mm.block_size,
        )

    idx_a: dict[int, DeepseekV32IndexerMetadata] = {}
    idx_b: dict[int, DeepseekV32IndexerMetadata] = {}
    for src_lid, im in step_meta.indexer_metadata_by_source.items():
        cr = cfg.layer_compress_ratio(src_lid)
        if mid_split_req is not None:
            sl_a = im.seq_lens[:req_hi_a].clone()
            sl_a[-1] = mid_split_pos // cr
        else:
            sl_a = im.seq_lens[:req_hi_a]
        sl_b = im.seq_lens[req_lo_b:]
        idx_a[src_lid] = DeepseekV32IndexerMetadata(
            seq_lens=sl_a,
            max_seq_len=max_seq_a,
            slot_mapping=im.slot_mapping[:t_a],
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=b_a,
            num_prefill_tokens=t_a,
            decode=None,
            prefill=None,
            positions=im.positions[:t_a] if im.positions is not None else None,
            block_table=im.block_table[:req_hi_a] if im.block_table is not None else None,
        )
        idx_b[src_lid] = DeepseekV32IndexerMetadata(
            seq_lens=sl_b,
            max_seq_len=max_seq_b,
            slot_mapping=im.slot_mapping[t_a:],
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=b_b,
            num_prefill_tokens=t_b,
            decode=None,
            prefill=None,
            positions=im.positions[t_a:] if im.positions is not None else None,
            block_table=im.block_table[req_lo_b:] if im.block_table is not None else None,
        )

    lim_a = (
        {cr: v[:t_a] for cr, v in step_meta.row_causal_limits_by_cr.items()}
        if step_meta.row_causal_limits_by_cr is not None
        else None
    )
    lim_b = (
        {cr: v[t_a:] for cr, v in step_meta.row_causal_limits_by_cr.items()}
        if step_meta.row_causal_limits_by_cr is not None
        else None
    )

    meta_a = LayerStepMetadata(
        mode="prefill",
        swa_metadata=swa_a,
        mla_metadata_by_source=mla_a,
        compressor_metadata_by_source={},
        indexer_metadata_by_source=idx_a,
        prefill_plan=None,
        row_causal_limits_by_cr=lim_a,
        indexer_rows=slice(0, t_a),
    )
    meta_b = LayerStepMetadata(
        mode="prefill",
        swa_metadata=swa_b,
        mla_metadata_by_source=mla_b,
        compressor_metadata_by_source={},
        indexer_metadata_by_source=idx_b,
        prefill_plan=None,
        row_causal_limits_by_cr=lim_b,
        indexer_rows=slice(t_a, total_rows),
    )
    return meta_a, meta_b


if TYPE_CHECKING:
    from .graph_buffers import StaticGraphStepBuffers as StaticGraphStepBuffers


def __getattr__(name: str) -> Any:
    # Resolve the re-export lazily because graph_buffers imports this module.
    if name == "StaticGraphStepBuffers":
        from .graph_buffers import StaticGraphStepBuffers

        return StaticGraphStepBuffers
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
