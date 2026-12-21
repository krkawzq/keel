# SPDX-License-Identifier: Apache-2.0
"""CUDA Graphs for text Prefill and the independent Late + DraftSeed suffix.

Whole-trunk graphs retain exact token counts because changing GEMM shapes can
change routed experts and persisted KV. Request counts and context widths are
bucketed independently. Media injection and uncommon layouts stay eager.

On packed short-incremental multi-turn Prefill batches (e.g. 14x256 to 32x256,
T_late = 140..4096), Stage 2 executes 20 trunk decoder layers plus 3 DSpark
DraftSeed layers (~850 CUDA kernel launches) in eager Python, where pure CPU
dispatch overhead becomes significant.

This module captures Stage 2 + Stage 3 into a fixed-shape CUDA Graph keyed by
``(bucket_t, ctx_regime, ...)`` backed by a single shared static GPU slab:
- Padded tokens ``[T_live, T_bucket)`` map to ``positions = 0`` and an immutable
  sentinel request slot (``req_slot_ids = -1``, ``staging_slot_ids = -1``,
  ``page_table = -1``, ``query_spans = 0``) so zero SWA/MLA/Indexer/Draft KV
  state is ever mutated for padded rows or padded requests.
- Capture warmup runs strictly read-only (``device_rows = 0``,
  ``device_requests = 0``, all slots ``-1``, all positions ``0``) so lazy
  mid-serving capture never corrupts live workspace rings or KV pages.
- Separate ``mla_page_table`` and ``idx_page_table`` buffers preserve exact
  ``KIND_MLA_LATENT`` vs ``KIND_INDEX_K`` physical page mappings.
- KV cache base-pointer fingerprinting plus explicit ``clear()`` on VMM pool
  rebind guarantees captured graphs can never replay into unmapped GPU memory.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import torch

from vllm.keel.runtime.diagnostics import (
    attach_graph_diag_context,
    emit_failure_diagnostic,
    sample_cuda_memory_safe,
)
from vllm.keel.runtime.tracing import current_step_trace
from vllm.keel.runtime.vmm_offload import (
    CaptureCleanupError,
    GraphReloadOomError,
    RoleVmmManager,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

from . import ops
from .config import DeepSeekV41Config, strict_no_runtime_cg_enabled
from .mhc import (
    MhcPingPongBuffers,
    has_native_mhc_final_collapse_tp_step_combine,
    has_native_mhc_junction_tp_step_combine,
    mhc_final_collapse,
)
from .mla_kernels import Sm90NativeSparseMlaBackend
from .step_context import (
    DEFAULT_PREFILL_LATE_TAIL_TOKENS,
    KeelMlaSourceMetadata,
    KeelSwaStepMetadata,
    LayerStepMetadata,
    PrefillStagePlan,
)

logger = logging.getLogger(__name__)

STAGE2_T_BUCKETS: tuple[int, ...] = (
    32,
    64,
    96,
    128,
    140,
    160,
    192,
    224,
    256,
    280,
    320,
    384,
    420,
    448,
    512,
    560,
    700,
    768,
    840,
    980,
    1024,
    1120,
    1260,
    1280,
    1400,
    1536,
    1540,
    1680,
    1820,
    1960,
    2048,
    2240,
    2560,
    3072,
    4096,
)
STAGE2_DEFAULT_MAX_T: int = 512
PREFILL_TRUNK_DEFAULT_MAX_T: int = 512
STAGE2_MAX_T: int = STAGE2_T_BUCKETS[-1]
STAGE2_MAX_B: int = 64
STAGE2_STAGING_CAP: int = 160
STAGE2_COMPACT_STAGING_CAP: int = 128
STAGE2_CAPTURE_MIN_FREE_BYTES: int = 4 * 1024**3


def stage2_cuda_graph_enabled() -> bool:
    """Return True when Stage-2 Prefill CUDA Graph capture/replay is enabled."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH", "1").strip().lower()
    # Strict runs require all context regimes to be certified at startup.
    return raw not in ("0", "false", "no", "off") and not strict_no_runtime_cg_enabled()


def _supports_stage2_staging(
    swa: KeelSwaStepMetadata, plan: PrefillStagePlan, rows: int, max_seqs: int
) -> bool:
    # Segmented staging restarts slot numbering in each run. Copying those
    # IDs into a rectangular slab would alias independent requests.
    ids = swa.prefill_swa_staging_slot_ids
    rings = swa.prefill_swa_staging_rings
    b = len(plan.late_req_spans)
    if (
        swa.staging_runs
        or not 0 < b <= STAGE2_MAX_B
        or rings is None
        or rings.ndim != 2
        or rings.shape[0] != b
        or ids is None
        or ids.shape != (b,)
        or swa.req_slot_ids.shape != (b,)
        or swa.query_spans.shape != (b, 3)
        or swa.row_requests.shape != (rows,)
        or not 0 < swa.prefill_swa_staging_cap <= STAGE2_STAGING_CAP
    ):
        return False
    # The builder retains the host spans, so checking slot and query bounds
    # requires no device synchronization.
    total = 0
    for slot, start, end in plan.late_req_spans:
        if not 0 <= slot < max_seqs or not 0 < end - start <= min(
            DEFAULT_PREFILL_LATE_TAIL_TOKENS, swa.prefill_swa_staging_cap
        ):
            return False
        total += end - start
    return total == rows


def stage2_cuda_graph_max_t() -> int:
    """Maximum ``T_late`` eligible for Stage-2 CUDA Graph capture (default 512).

    - T <= 512 is CPU launch-bound: eager dispatch overhead dominates, so graph
      replay wins with zero padding waste on exact 140-multiples and full static
      `fp8_only` handoff (<= 512).
    - Larger ceilings (up to 4096) remain opt-in via
      ``KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T`` and stay decoupled from
      whole-trunk Prefill graph capture limits.
    """
    raw = os.environ.get("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T")
    if raw is None or not raw.strip():
        return STAGE2_DEFAULT_MAX_T
    try:
        val = int(raw.strip())
    except ValueError:
        return STAGE2_DEFAULT_MAX_T
    return max(0, min(val, STAGE2_MAX_T))


def prefill_trunk_cuda_graph_max_t() -> int:
    """Maximum token rows eligible for whole-trunk Prefill CUDA Graph capture.

    Decoupled from ``stage2_cuda_graph_max_t()`` so raising Stage-2 capture
    coverage for packed fragmented batches (up to 4096 Late rows) does not
    expand whole-trunk graph slab memory or capture large trunk shapes.
    """
    raw = os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_TRUNK_CUDA_GRAPH_MAX_T")
    if raw is None or not raw.strip():
        return min(PREFILL_TRUNK_DEFAULT_MAX_T, stage2_cuda_graph_max_t())
    try:
        val = int(raw.strip())
    except ValueError:
        return min(PREFILL_TRUNK_DEFAULT_MAX_T, stage2_cuda_graph_max_t())
    return max(0, min(val, STAGE2_MAX_T))


def stage2_precapture_max_t() -> int:
    """Maximum ``T_late`` bucket pre-captured at startup for Stage-2 graphs."""
    cap = stage2_cuda_graph_max_t()
    raw = os.environ.get("KEEL_DEEPSEEK_V41_STAGE2_PRECAPTURE_MAX_T")
    if raw is None or not raw.strip():
        return cap
    try:
        val = int(raw.strip())
    except ValueError:
        return cap
    return max(0, min(val, cap))


def select_stage2_bucket(late_rows: int, *, max_t: int | None = None) -> int | None:
    """Select the smallest Stage-2 token bucket >= ``late_rows``, or None."""
    eff_max = stage2_cuda_graph_max_t() if max_t is None else int(max_t)
    if late_rows <= 0 or late_rows > eff_max:
        return None
    for b in STAGE2_T_BUCKETS:
        if b > eff_max:
            return None
        if late_rows <= b:
            return b
    return None


def _stage2_slab_rows(max_batch_tokens: int) -> int:
    limit = min(max_batch_tokens, stage2_cuda_graph_max_t())
    rounded = select_stage2_bucket(limit)
    stage2_rows = (
        rounded
        if rounded is not None
        else max((t for t in STAGE2_T_BUCKETS if t <= limit), default=0)
    )
    trunk_rows = min(max_batch_tokens, prefill_trunk_cuda_graph_max_t())
    return max(stage2_rows, trunk_rows)


def stage2_slab_bytes(cfg: DeepSeekV41Config, max_batch_tokens: int, tp: int) -> int:
    """Persistent BF16 slab and both page tables for each context regime."""
    rows = _stage2_slab_rows(max_batch_tokens)
    if not rows or tp not in (4, 8) or not stage2_cuda_graph_enabled():
        return 0
    hc = cfg.hc_mult
    # Hidden input, residual, output, auxiliary states, FP32 mixes and row IDs.
    row_bytes = 2 * cfg.hidden_size * (hc + 2 + len(cfg.dspark_target_layer_ids))
    row_bytes += 4 * (hc * hc + 2 * hc) + 28
    stride = ops.align_up(STAGE2_STAGING_CAP * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    page = cfg.page_tokens
    columns = {16, 512, 2048, 32768 * tp // page}
    columns.add(max(16385, (cfg.max_position_embeddings + page - 1) // page))
    request_bytes = 4 * (17 + 2 * sum(columns))
    return (
        rows * row_bytes
        + STAGE2_MAX_B * stride
        + (STAGE2_MAX_B + 1) * request_bytes
        + 8
    )


def stage2_context_regime(
    cfg: DeepSeekV41Config,
    live_max_seq: int,
    live_pt_cols: int,
    tokens_per_page: int,
    *,
    tp_size: int = 4,
) -> tuple[int, int, int]:
    """Classify Stage-2 context into ``(ctx_regime, rep_max_seq, slab_pt_cols)``."""
    topk = max(1, int(cfg.index_topk))
    tpp = max(1, int(tokens_per_page))
    if live_max_seq <= topk and live_pt_cols <= 16:
        return 0, topk, 16
    if live_max_seq <= 32768 and live_pt_cols <= 512:
        return 1, 32768, 512
    if live_max_seq <= 131072 and live_pt_cols <= 2048:
        return 2, 131072, 2048
    # C1 full scan switches to FP16 score storage above 32768 rows per
    # rank, based on table capacity. Keep TP8's FP32 range intact.
    fp32_limit = 32768 * tp_size
    if live_max_seq <= fp32_limit and live_pt_cols <= fp32_limit // tpp:
        return 3, fp32_limit, fp32_limit // tpp
    max_pos = max(int(cfg.max_position_embeddings), int(live_max_seq))
    max_cols = max(16385, (max_pos + tpp - 1) // tpp, int(live_pt_cols))
    return 3, max_pos, max_cols


class _Stage2StaticSlab:
    """Single shared fixed-address GPU input/metadata/output slab for Stage-2 graphs."""

    def __init__(
        self,
        *,
        cfg: DeepSeekV41Config,
        device: torch.device,
        dtype: torch.dtype,
        max_t: int = STAGE2_MAX_T,
        max_b: int = STAGE2_MAX_B,
        staging_cap: int = STAGE2_STAGING_CAP,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.max_t = int(max_t)
        self.max_b = int(max_b)
        self.sentinel_req = self.max_b
        self.num_req_slots = self.max_b + 1
        self.staging_cap = int(staging_cap)
        self.staging_stride = ops.align_up(
            self.staging_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN
        )

        h = int(cfg.hidden_size)
        hc = int(cfg.hc_mult)
        n_aux = len(cfg.dspark_target_layer_ids)

        # Row-indexed inputs (zero-initialized once so padded rows are always finite).
        self.hidden_states = torch.zeros((self.max_t, h), dtype=dtype, device=device)
        self.residual = torch.zeros((self.max_t, hc, h), dtype=dtype, device=device)
        self.post_mix = torch.zeros((self.max_t, hc), dtype=torch.float32, device=device)
        self.res_mix = torch.zeros((self.max_t, hc, hc), dtype=torch.float32, device=device)
        self.pre_mix = torch.zeros((self.max_t, hc), dtype=torch.float32, device=device)
        self.positions = torch.zeros((self.max_t,), dtype=torch.int64, device=device)
        self.positions_i32 = torch.zeros((self.max_t,), dtype=torch.int32, device=device)
        self.causal_limits_c1 = torch.ones((self.max_t,), dtype=torch.int32, device=device)
        self.row_requests = torch.full(
            (self.max_t,), self.sentinel_req, dtype=torch.int32, device=device
        )
        self.dummy_slot_mapping = torch.full(
            (self.max_t,), -1, dtype=torch.int64, device=device
        )

        # Request-indexed metadata ([max_b + 1], last index is immutable sentinel).
        n_req = self.num_req_slots
        self.query_spans = torch.zeros((n_req, 3), dtype=torch.int32, device=device)
        self.req_slot_ids = torch.full((n_req,), -1, dtype=torch.int32, device=device)
        self.prefill_swa_staging_slot_ids = torch.full(
            (n_req,), -1, dtype=torch.int32, device=device
        )
        self.page_counts = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.committed_tokens = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_early_valid_begin = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_early_valid_end = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_late_valid_begin = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_late_valid_end = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_draft_valid_begin = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.swa_draft_valid_end = torch.zeros((n_req,), dtype=torch.int32, device=device)
        self.req_cached_tokens = torch.full(
            (n_req,), 0x3FFFFFFF, dtype=torch.int32, device=device
        )
        self.draft_seed_req_slot_ids = torch.full(
            (n_req,), -1, dtype=torch.int32, device=device
        )
        self.draft_seed_min_write_pos = torch.full(
            (n_req,), 0x3FFFFFFF, dtype=torch.int32, device=device
        )
        self.device_rows = torch.zeros((1,), dtype=torch.int32, device=device)
        self.device_requests = torch.zeros((1,), dtype=torch.int32, device=device)

        # Shared Prefill temporary SWA staging ring for up to max_b requests.
        self.prefill_swa_staging_rings = torch.empty(
            (self.max_b, self.staging_stride), dtype=torch.uint8, device=device
        )
        self.compact_staging_cap = STAGE2_COMPACT_STAGING_CAP
        self.compact_staging_stride = ops.align_up(
            self.compact_staging_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN
        )

        # Separate MLA and Indexer page tables keyed lazily by pt_cols.
        self._pt_by_cols: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._live_counts: dict[int, int] = {}

        # Static output buffers.
        self.out = torch.empty((self.max_t, h), dtype=dtype, device=device)
        self.dspark_aux: torch.Tensor | None = (
            torch.empty((self.max_t, n_aux * h), dtype=dtype, device=device)
            if n_aux > 0
            else None
        )

    @property
    def prefill_swa_staging_rings_compact(self) -> torch.Tensor:
        """Zero-extra-VRAM power-of-2 view for opt-in late_tail <= 128."""
        return self.prefill_swa_staging_rings.view(-1)[
            : self.max_b * self.compact_staging_stride
        ].view(self.max_b, self.compact_staging_stride)

    def get_page_tables(self, pt_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._pt_by_cols.get(pt_cols)
        if pair is None:
            mla_pt = torch.full(
                (self.num_req_slots, pt_cols), -1, dtype=torch.int32, device=self.device
            )
            idx_pt = torch.full(
                (self.num_req_slots, pt_cols), -1, dtype=torch.int32, device=self.device
            )
            pair = (mla_pt, idx_pt)
            self._pt_by_cols[pt_cols] = pair
        return pair

    def reset_for_readonly_capture(self, bucket_t: int, pt_cols: int) -> None:
        """Populate strictly read-only dummy state for zero-side-effect warmup & capture."""
        mla_pt, idx_pt = self.get_page_tables(pt_cols)
        self.hidden_states[:bucket_t].zero_()
        self.residual[:bucket_t].zero_()
        self.post_mix[:bucket_t].zero_()
        self.res_mix[:bucket_t].zero_()
        self.pre_mix[:bucket_t].zero_()
        self.positions[:bucket_t].zero_()
        self.positions_i32[:bucket_t].zero_()
        self.causal_limits_c1[:bucket_t].fill_(1)
        self.row_requests[:bucket_t].fill_(self.sentinel_req)
        self.query_spans.zero_()
        self.req_slot_ids.fill_(-1)
        self.prefill_swa_staging_slot_ids.fill_(-1)
        self.page_counts.zero_()
        self.committed_tokens.zero_()
        self.seq_lens.zero_()
        self.swa_early_valid_begin.zero_()
        self.swa_early_valid_end.zero_()
        self.swa_late_valid_begin.zero_()
        self.swa_late_valid_end.zero_()
        self.swa_draft_valid_begin.zero_()
        self.swa_draft_valid_end.zero_()
        self.req_cached_tokens.fill_(0x3FFFFFFF)
        self.draft_seed_req_slot_ids.fill_(-1)
        self.draft_seed_min_write_pos.fill_(0x3FFFFFFF)
        self.device_rows.zero_()
        self.device_requests.zero_()
        mla_pt.fill_(-1)
        idx_pt.fill_(-1)
        self._live_counts[pt_cols] = 0

    def build_static_step_metadata(
        self,
        *,
        bucket_t: int,
        pt_cols: int,
        rep_max_seq: int,
        tokens_per_page: int,
        swa_ring_cap: int,
        swa_ring_stride_bytes: int,
        mla_source_ids: tuple[int, ...],
        idx_source_ids: tuple[int, ...],
        staging_cap: int = STAGE2_STAGING_CAP,
    ) -> LayerStepMetadata:
        """Construct fixed-address ``LayerStepMetadata`` for graph capture."""
        mla_pt, idx_pt = self.get_page_tables(pt_cols)
        pos_i32_view = self.positions_i32[:bucket_t]
        c1_limits_view = self.causal_limits_c1[:bucket_t]
        slot_map_view = self.dummy_slot_mapping[:bucket_t]
        use_compact_staging = staging_cap <= self.compact_staging_cap
        eff_staging_rings = (
            self.prefill_swa_staging_rings_compact
            if use_compact_staging
            else self.prefill_swa_staging_rings
        )
        eff_staging_cap = (
            self.compact_staging_cap if use_compact_staging else self.staging_cap
        )
        eff_staging_stride = (
            self.compact_staging_stride if use_compact_staging else self.staging_stride
        )

        swa_meta = KeelSwaStepMetadata(
            query_spans=self.query_spans,
            row_requests=self.row_requests[:bucket_t],
            req_slot_ids=self.req_slot_ids,
            page_table=mla_pt,
            page_counts=self.page_counts,
            committed_tokens=self.committed_tokens,
            tokens_per_page=int(tokens_per_page),
            device_rows=self.device_rows,
            device_requests=self.device_requests,
            swa_ring_cap=int(swa_ring_cap),
            swa_ring_stride_bytes=int(swa_ring_stride_bytes),
            swa_early_valid_begin=self.swa_early_valid_begin,
            swa_early_valid_end=self.swa_early_valid_end,
            swa_late_valid_begin=self.swa_late_valid_begin,
            swa_late_valid_end=self.swa_late_valid_end,
            swa_draft_valid_begin=self.swa_draft_valid_begin,
            swa_draft_valid_end=self.swa_draft_valid_end,
            max_visible_tokens=int(rep_max_seq),
            query_tiles=None,
            req_cached_tokens=self.req_cached_tokens,
            prefill_swa_staging_rings=eff_staging_rings,
            prefill_swa_staging_slot_ids=self.prefill_swa_staging_slot_ids,
            prefill_swa_staging_cap=eff_staging_cap,
            prefill_swa_staging_stride_bytes=eff_staging_stride,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefill_tokens=bucket_t,
            seq_lens=self.seq_lens,
        )

        mla_meta_by_src = {
            src_lid: KeelMlaSourceMetadata(
                block_table=mla_pt,
                slot_mapping=slot_map_view,
                block_size=int(tokens_per_page),
            )
            for src_lid in mla_source_ids
        }
        idx_meta_by_src = {
            src_lid: DeepseekV32IndexerMetadata(
                seq_lens=self.seq_lens,
                max_seq_len=int(rep_max_seq),
                slot_mapping=slot_map_view,
                num_decodes=0,
                num_decode_tokens=0,
                num_prefills=self.max_b,
                num_prefill_tokens=bucket_t,
                decode=None,
                prefill=None,
                positions=pos_i32_view,
                block_table=idx_pt,
            )
            for src_lid in idx_source_ids
        }
        return LayerStepMetadata(
            mode="prefill",
            swa_metadata=swa_meta,
            mla_metadata_by_source=mla_meta_by_src,
            compressor_metadata_by_source={},
            indexer_metadata_by_source=idx_meta_by_src,
            prefill_plan=None,
            row_causal_limits_by_cr={1: c1_limits_view},
        )

    def populate_from_live(
        self,
        *,
        bucket_t: int,
        pt_cols: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        late_positions: torch.Tensor,
        late_meta: LayerStepMetadata,
        live_idx_pt: torch.Tensor | None,
        plan: PrefillStagePlan,
        run_draft_seed: bool,
    ) -> None:
        """Async D2D copy of live Stage-2 inputs & metadata into static slab (zero host sync)."""
        t_live = int(residual.shape[0])

        # Row-indexed inputs.
        self.hidden_states[:t_live].copy_(hidden_states)
        self.residual[:t_live].copy_(residual)
        self.post_mix[:t_live].copy_(post_mix)
        self.res_mix[:t_live].copy_(res_mix)
        self.pre_mix[:t_live].copy_(pre_mix)
        self.populate_metadata(
            bucket_t, pt_cols, late_positions, late_meta, live_idx_pt,
            plan if run_draft_seed else None,
        )

    def populate_metadata(
        self,
        bucket_t: int,
        pt_cols: int,
        late_positions: torch.Tensor,
        late_meta: LayerStepMetadata,
        live_idx_pt: torch.Tensor | None,
        plan: PrefillStagePlan | None,
    ) -> None:
        t_live = late_positions.numel()
        live_swa = late_meta.swa_metadata
        b_live = live_swa.req_slot_ids.numel()
        mla_pt, idx_pt = self.get_page_tables(pt_cols)
        self.positions[:t_live].copy_(late_positions)
        self.row_requests[:t_live].copy_(live_swa.row_requests)
        if t_live < bucket_t:
            self.positions[t_live:bucket_t].zero_()
            self.row_requests[t_live:bucket_t].fill_(self.sentinel_req)

        # Request-indexed metadata.
        self.query_spans[:b_live].copy_(live_swa.query_spans)
        self.req_slot_ids[:b_live].copy_(live_swa.req_slot_ids)
        assert live_swa.prefill_swa_staging_slot_ids is not None
        self.prefill_swa_staging_slot_ids[:b_live].copy_(
            live_swa.prefill_swa_staging_slot_ids
        )
        self.page_counts[:b_live].copy_(live_swa.page_counts)
        self.committed_tokens[:b_live].copy_(live_swa.committed_tokens)
        if live_swa.seq_lens is not None:
            self.seq_lens[:b_live].copy_(live_swa.seq_lens)
        else:
            self.seq_lens[:b_live].zero_()
        self.swa_early_valid_begin[:b_live].copy_(live_swa.swa_early_valid_begin)
        self.swa_early_valid_end[:b_live].copy_(live_swa.swa_early_valid_end)
        self.swa_late_valid_begin[:b_live].copy_(live_swa.swa_late_valid_begin)
        self.swa_late_valid_end[:b_live].copy_(live_swa.swa_late_valid_end)
        self.swa_draft_valid_begin[:b_live].copy_(live_swa.swa_draft_valid_begin)
        self.swa_draft_valid_end[:b_live].copy_(live_swa.swa_draft_valid_end)
        if live_swa.req_cached_tokens is not None:
            self.req_cached_tokens[:b_live].copy_(live_swa.req_cached_tokens)
        else:
            self.req_cached_tokens[:b_live].zero_()

        live_mla_pt = live_swa.page_table
        live_mla_cols = int(live_mla_pt.shape[1])
        mla_pt[:b_live, :live_mla_cols].copy_(live_mla_pt)
        if live_mla_cols < pt_cols:
            mla_pt[:b_live, live_mla_cols:].fill_(-1)

        eff_idx_pt = live_idx_pt if live_idx_pt is not None else live_mla_pt
        live_idx_cols = int(eff_idx_pt.shape[1])
        idx_pt[:b_live, :live_idx_cols].copy_(eff_idx_pt)
        if live_idx_cols < pt_cols:
            idx_pt[:b_live, live_idx_cols:].fill_(-1)

        # A context regime can be reused after other regimes have run.
        previous = self._live_counts.get(pt_cols, 0)
        if previous > b_live:
            mla_pt[b_live:previous].fill_(-1)
            idx_pt[b_live:previous].fill_(-1)
        self._live_counts[pt_cols] = b_live

        if b_live < self.max_b:
            self.query_spans[b_live : self.max_b].zero_()
            self.req_slot_ids[b_live : self.max_b].fill_(-1)
            self.prefill_swa_staging_slot_ids[b_live : self.max_b].fill_(-1)
            self.page_counts[b_live : self.max_b].zero_()
            self.committed_tokens[b_live : self.max_b].zero_()
            self.seq_lens[b_live : self.max_b].zero_()
            self.req_cached_tokens[b_live : self.max_b].fill_(0x3FFFFFFF)
            self.swa_early_valid_begin[b_live : self.max_b].zero_()
            self.swa_early_valid_end[b_live : self.max_b].zero_()
            self.swa_late_valid_begin[b_live : self.max_b].zero_()
            self.swa_late_valid_end[b_live : self.max_b].zero_()
            self.swa_draft_valid_begin[b_live : self.max_b].zero_()
            self.swa_draft_valid_end[b_live : self.max_b].zero_()

        if plan is not None and plan.draft_seed_req_slot_ids is not None:
            b_seed = int(plan.draft_seed_req_slot_ids.numel())
            self.draft_seed_req_slot_ids[:b_seed].copy_(plan.draft_seed_req_slot_ids)
            if b_seed < self.max_b:
                self.draft_seed_req_slot_ids[b_seed : self.max_b].fill_(-1)
            if plan.draft_seed_min_write_pos is not None:
                self.draft_seed_min_write_pos[:b_seed].copy_(
                    plan.draft_seed_min_write_pos
                )
            else:
                self.draft_seed_min_write_pos[:b_seed].zero_()
            if b_seed < self.max_b:
                self.draft_seed_min_write_pos[b_seed : self.max_b].fill_(0x3FFFFFFF)

        self.device_rows.copy_(live_swa.device_rows)
        self.device_requests.copy_(live_swa.device_requests)


def _prefill_context(meta: LayerStepMetadata, topk: int) -> int:
    # Keep dense C1/C2 bypass and sharded full-scan boundaries intact. In
    # particular, floor((2 * topk + 1) / 2) is still a dense C2 context.
    idx = next(iter(meta.indexer_metadata_by_source.values()))
    length = max(meta.swa_metadata.max_visible_tokens, idx.max_seq_len)
    if length <= 2 * topk + 1:
        return length
    return min(32768, (1 << length.bit_length()) - 1)


class _PrefillMla(Sm90NativeSparseMlaBackend):
    """Build dense-causal shadows on the capture stream in graph-owned storage."""

    def __init__(self, model: Any) -> None:
        base = model.mla_backend
        super().__init__(
            tp_size=base.tp_size,
            fp8_wo_handoff=base.fp8_wo_handoff,
            fp8_only=base.fp8_only,
        )
        self.bind_shared_scratch(model.workspace)
        self.shadow_capacity = STAGE2_MAX_B * ops.align_up(model.cfg.index_topk, 64)
        self.shadows: dict[int, tuple[torch.Tensor, ...]] = {}

    def clear_step_views(self) -> None:
        self.shadows.clear()
        super().clear_step_views()

    def _ensure_shadow_kv(
        self,
        *,
        mode,
        long_kv,
        num_rows,
        num_requests,
        mla_cache,
        latent_page_stride_bytes,
        tokens_per_page,
        swa_metadata,
        device,
        dense_causal_long=False,
    ):
        if (
            mode != ops.MLA_MODE_PREFILL
            or not dense_causal_long
            or num_rows < 256
            or mla_cache is None
            or not ops.has_native_mla_fp8_shadow()
            or os.getenv("KEEL_DEEPSEEK_V41_MLA_FP8_SHADOW", "auto") == "0"
        ):
            return None
        key = mla_cache.data_ptr()
        if key not in self.shadows:
            cr = 2 if long_kv == ops.LONG_KV_C2 else 1
            # Each dense request has at most index_topk compressed rows.
            capacity = self.shadow_capacity
            kv = torch.empty((capacity, 1024), device=device, dtype=torch.uint8)
            scales = torch.empty(capacity, device=device, dtype=torch.float32)
            offsets = torch.empty(num_requests, device=device, dtype=torch.int32)
            lengths = torch.empty_like(offsets)
            ops.mla_build_fp8_shadow_kv(
                latent_cache=mla_cache,
                latent_page_stride_bytes=latent_page_stride_bytes,
                page_table=swa_metadata.page_table,
                page_counts=swa_metadata.page_counts,
                committed_tokens=swa_metadata.committed_tokens,
                query_spans=swa_metadata.query_spans,
                tokens_per_page=tokens_per_page,
                compress_ratio=cr,
                shadow_kv_out=kv,
                shadow_scales_out=scales,
                req_offsets_out=offsets,
                req_lens_out=lengths,
            )
            self.shadows[key] = kv, scales, offsets, lengths
        return self.shadows[key]


class _PrefillSlab(_Stage2StaticSlab):
    """Static Early inputs shared by full, tail-pruned and non-sampling steps."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        device: torch.device,
        rows: int,
        engram_shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            device=device,
            dtype=torch.bfloat16,
            max_t=rows,
            staging_cap=max(ops.SLIDING_WINDOW, ops.align_up(rows, 32)),
        )
        self.mla: _PrefillMla | None = None
        self.ids = torch.zeros(rows, dtype=torch.int32, device=device)
        self.late_indices = torch.arange(rows, dtype=torch.long, device=device)
        self.staging_ids = torch.arange(self.max_b, dtype=torch.int32, device=device)
        self.index_slots = {
            cfg.layer_compress_ratio(src): torch.full_like(self.positions, -1)
            for src in cfg.kv_source_layer_ids
        }
        self.engram = None
        if engram_shape is not None:
            layers, width = engram_shape
            self.engram = (
                torch.zeros(
                    (layers, rows, width),
                    dtype=self.dtype,
                    device=device,
                ),
                torch.zeros(rows, dtype=torch.bool, device=device),
            )

    def engram_inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.engram is None:
            return None
        bank, mask = self.engram
        layers, _, width = bank.shape
        packed = bank.view(-1, width)[: layers * rows]
        return packed.view(layers, rows, width), mask[:rows]

    def bind(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        meta: LayerStepMetadata,
        bucket: int,
        cols: int,
    ) -> None:
        n = ids.numel()
        self.ids[:n].copy_(ids)
        idx = meta.indexer_metadata_by_source
        self.populate_metadata(
            bucket, cols, positions, meta, next(iter(idx.values())).block_table, None
        )
        # Each run numbers its rings from zero. The static slab has a single
        # rectangular layout, so all requests must have distinct staging slots.
        b = meta.swa_metadata.req_slot_ids.numel()
        self.prefill_swa_staging_slot_ids[:b].copy_(self.staging_ids[:b])
        for cr, slots in self.index_slots.items():
            src = next(s for s in idx if self.cfg.layer_compress_ratio(s) == cr)
            slots[:n].copy_(idx[src].slot_mapping)

    def reset_for_readonly_capture(self, bucket_t: int, pt_cols: int) -> None:
        super().reset_for_readonly_capture(bucket_t, pt_cols)
        self.ids[:bucket_t].zero_()
        torch.arange(bucket_t, out=self.late_indices[:bucket_t])
        for slots in self.index_slots.values():
            slots[:bucket_t].fill_(-1)
        if self.engram is not None:
            for buf in self.engram:
                buf.zero_()


class Stage2PrefillCudaGraphRunner:
    """Own whole-trunk and Late + DraftSeed graphs in one serial replay pool."""

    def __init__(self, model: Any, *, vmm: RoleVmmManager | None = None) -> None:
        self.vmm = vmm or RoleVmmManager(enabled=False)
        self.resident = True
        self._model = model
        self._early: _PrefillSlab | None = None
        self._prefill_candidates: dict[tuple[Any, ...], None] = {}
        self._capturing_prefill = False
        self._slab: _Stage2StaticSlab | None = None
        self._graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._meta_refs: dict[tuple[Any, ...], LayerStepMetadata] = {}
        self._failed_keys: set[tuple[Any, ...]] = set()
        self._graph_pool: Any = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._kv_ptr_fingerprint: tuple[tuple[int, int], ...] | None = None
        self.capture_count: int = 0
        self.replay_count: int = 0
        self.startup_capture_count = 0
        self.capture_miss_count = 0
        self.eager_fallback_count = 0
        self.graph_reload_count = 0

    @property
    def runtime_capture_count(self) -> int:
        return self.capture_count - self.startup_capture_count

    def graph_stats(self) -> dict[str, int]:
        return {
            "startup_capture_count": self.startup_capture_count,
            "runtime_capture_count": self.runtime_capture_count,
            "capture_miss_count": self.capture_miss_count,
            "eager_fallback_count": self.eager_fallback_count,
            "graph_replay_count": self.replay_count,
            "graph_reload_count": self.graph_reload_count,
            "cached_graph_count": len(self._graphs),
        }

    def offload_to_host(self):
        if not self.vmm.enabled:
            return
        self.vmm.fence_offload()
        self.resident = False
        for graph in self._graphs.values():
            self.vmm.untrack_graph(graph)
            graph.offload()
        self.vmm.sleep_tag("prefill_graph")
        # The slab includes sentinel rows and lazily allocated page tables.
        self.vmm.sleep_tag("prefill_static", offload=True)

    def reload_from_host(self, stream=None):
        if self.vmm.enabled:
            with self.vmm.restoring("prefill_static"):
                self.vmm.wake_tag("prefill_graph")
            if not self.vmm._defer_instantiate and not self.vmm.lazy_graph_reload:
                for key, graph in self._graphs.items():
                    offloaded = getattr(graph, "is_offloaded", False)
                    graph.reload(stream)
                    self.vmm.touch_graph(graph, key=("stage2_runner", key))
                    if offloaded:
                        self.graph_reload_count += 1
        self.resident = True

    @property
    def has_graphs(self) -> bool:
        return bool(self._graphs)

    @property
    def captured_keys(self) -> list[tuple[Any, ...]]:
        return list(self._graphs.keys())

    def clear(self) -> None:
        """Release all captured Stage-2 graphs and metadata references safely."""
        if self._graphs:
            try:
                if torch.cuda.is_available() and self._slab is not None:
                    torch.cuda.synchronize(self._slab.device)
            except Exception:
                pass
            for graph in self._graphs.values():
                self.vmm.untrack_graph(graph)
        self._graphs.clear()
        self._early = None
        self._prefill_candidates.clear()
        self._meta_refs.clear()
        self._failed_keys.clear()
        self._graph_pool = None
        self._kv_ptr_fingerprint = None

    def _compute_kv_fingerprint(
        self, mla_source_ids: tuple[int, ...], idx_source_ids: tuple[int, ...]
    ) -> tuple[tuple[int, int], ...]:
        ws = self._model.workspace
        mla_caches = getattr(ws, "mla_latent_caches", None) or {}
        idx_caches = getattr(ws, "index_k_caches", None) or {}
        src_ids = sorted(set(mla_source_ids) | set(idx_source_ids))
        fp: list[tuple[int, int]] = []
        for sid in src_ids:
            mt = mla_caches.get(sid)
            it = idx_caches.get(sid)
            fp.append(
                (
                    int(mt.data_ptr()) if isinstance(mt, torch.Tensor) else 0,
                    int(it.data_ptr()) if isinstance(it, torch.Tensor) else 0,
                )
            )
        return tuple(fp)

    def _ensure_slab(
        self, device: torch.device, dtype: torch.dtype, min_max_t: int
    ) -> _Stage2StaticSlab:
        # Size once for all eligible buckets so a larger replay cannot evict
        # smaller graphs or transiently require two slabs.
        target_max_t = max(
            min_max_t, _stage2_slab_rows(self._model.workspace.max_batch_tokens)
        )
        if (
            self._slab is None
            or self._slab.device != device
            or self._slab.dtype != dtype
            or self._slab.max_t < target_max_t
        ):
            self.clear()
            with self.vmm.use_pool("prefill_static"):
                self._slab = _Stage2StaticSlab(
                    cfg=self._model.cfg,
                    device=device,
                    dtype=dtype,
                    max_t=target_max_t,
                )
        return self._slab

    def _stage2_diag_context(
        self, graph: Any, path: str, bucket: int, *, was_offloaded: bool
    ) -> dict[str, Any]:
        try:
            dev = self._slab.device if self._slab is not None else None
            mem = sample_cuda_memory_safe(dev)
            vmm_tags = None
            if hasattr(self.vmm, "tag_stats"):
                try:
                    vmm_tags = self.vmm.tag_stats()
                except BaseException:
                    vmm_tags = None
            return {
                "mode": "PREFILL",
                "bucket_rows": int(bucket),
                "graph_family": path,
                "was_offloaded": bool(was_offloaded),
                "exec_resident": not bool(getattr(graph, "is_offloaded", False)),
                "free_bytes": mem.get("free_bytes"),
                "total_bytes": mem.get("total_bytes"),
                "torch_allocated_bytes": mem.get("torch_allocated_bytes"),
                "torch_reserved_bytes": mem.get("torch_reserved_bytes"),
                "vmm_tag_stats": vmm_tags,
                "captured_graphs": len(self._graphs),
                "instantiated_graphs": sum(
                    1
                    for g in self._graphs.values()
                    if not getattr(g, "is_offloaded", False)
                ),
                "device": dev,
            }
        except BaseException:
            return {"mode": "PREFILL", "graph_family": path}

    def _ensure_ready(
        self, graph: Any, key: Any, path: str, bucket: int
    ) -> bool:
        """Reload an offloaded prefill/stage2 graph before mutating static slabs."""
        if not hasattr(graph, "is_offloaded") or not hasattr(graph, "reload"):
            return True
        lru_key = ("stage2_runner", key)
        if getattr(graph, "_lru_key", None) is None:
            graph._lru_key = lru_key
        was_offloaded = bool(graph.is_offloaded)
        try:
            self.vmm.ensure_replay_ready(graph)
        except GraphReloadOomError as exc:
            ctx = self._stage2_diag_context(
                graph, path, bucket, was_offloaded=was_offloaded
            )
            attach_graph_diag_context(exc, ctx)
            emit_failure_diagnostic(
                exc,
                event="engine.cuda_graph_reload_oom_fallback",
                graph_context=ctx,
            )
            return False
        except BaseException as exc:
            ctx = self._stage2_diag_context(
                graph, path, bucket, was_offloaded=was_offloaded
            )
            attach_graph_diag_context(exc, ctx)
            emit_failure_diagnostic(
                exc,
                event="engine.cuda_graph_failed",
                graph_context=ctx,
            )
            raise
        if was_offloaded:
            self.graph_reload_count += 1
        return True

    def _replay(self, graph: Any, path: str, bucket: int) -> None:
        offloaded = bool(getattr(graph, "is_offloaded", False))
        if hasattr(graph, "is_offloaded") and hasattr(graph, "reload"):
            self.vmm.ensure_replay_ready(graph)
        if offloaded:
            self.graph_reload_count += 1
        trace = current_step_trace.get()
        if trace is None:
            graph.replay()
        else:
            trace.metrics.update(exec_path=path, prefill_bucket_tokens=bucket)
            trace.replay(graph)
        if hasattr(graph, "record_replay_event") and self._slab is not None:
            graph.record_replay_event(
                torch.cuda.current_stream(self._slab.device)
                if self._slab.device.type == "cuda" and torch.cuda.is_available()
                else None
            )
        self.replay_count += 1

    def _has_capture_vram_headroom(
        self,
        device: torch.device,
        min_free_bytes: int = STAGE2_CAPTURE_MIN_FREE_BYTES,
    ) -> bool:
        """TP-consistent free VRAM admission check before slab/graph capture."""
        if device.type != "cuda":
            return True
        free_bytes, _ = torch.cuda.mem_get_info(device)
        ok = int(free_bytes >= min_free_bytes)
        if self.vmm.tp_cpu_group is not None:
            return bool(self.vmm.tp_min(ok))
        mla_tp = getattr(getattr(self._model, "mla_backend", None), "tp_size", 1) or 1
        if mla_tp > 1:
            import torch.distributed as dist

            from vllm.distributed.parallel_state import get_tp_group

            with torch.inference_mode(False):
                vote = torch.tensor(ok, device="cpu")
                dist.all_reduce(
                    vote, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group
                )
                return bool(vote.item())
        return bool(ok)

    def _admit_prefill(self, key: tuple[Any, ...], device: torch.device) -> bool:
        # A one-off length should neither delay the ticket with capture nor
        # consume a permanent executable. Bound both histories on all ranks.
        if sum(k[2] == "prefill" for k in self._graphs) >= 32:
            return False
        if key not in self._prefill_candidates:
            if len(self._prefill_candidates) >= 512:
                self._prefill_candidates.pop(next(iter(self._prefill_candidates)))
            self._prefill_candidates[key] = None
            return False
        self._prefill_candidates.pop(key)
        # Reserve space for concurrent vision and 16K eager scratch. A local
        # memory decision would send TP peers down different collective paths.
        return self._has_capture_vram_headroom(device, min_free_bytes=10 * 1024**3)

    def try_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        capture_dspark_aux: bool,
        apply_final_norm: bool = True,
        engram_ref: Any = None,
        engram_staging: Any = None,
        engram_row_indices: list[int] | torch.Tensor | None = None,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        member_media_spans: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Replay the whole text trunk. The caller retains sampling and SWA advance."""
        if (
            step_meta.mode != "prefill"
            or not self.resident
            or not stage2_cuda_graph_enabled()
            or not input_ids.is_cuda
            or static_engram_inputs is not None
            or (member_media_spans and any(member_media_spans))
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        model = self._model
        ws = model.workspace
        tp = getattr(model.mla_backend, "tp_size", None)
        n = input_ids.numel()
        bucket = n
        trunk_max_t = min(ws.max_batch_tokens, prefill_trunk_cuda_graph_max_t())
        if (
            not 0 < n <= trunk_max_t
            or tp != 4
            or not isinstance(model.mla_backend, Sm90NativeSparseMlaBackend)
            or os.getenv("KEEL_DEEPSEEK_V41_MLA_FP8_SHADOW", "auto")
            not in ("auto", "0")
            or os.getenv("KEEL_DEEPSEEK_V41_MLA_SHADOW_FMT", "fp16") != "fp16"
            or ws._precapture_readonly_kv
            or self.vmm._defer_instantiate
            or not step_meta.indexer_metadata_by_source
            or step_meta.compressor_metadata_by_source
        ):
            return None
        plan = step_meta.prefill_plan
        late = plan.late_row_indices.numel() if plan else n
        seed = bool(plan and plan.draft_seed_positions is not None)
        if plan and (
            (seed and (not plan.draft_seed_matches_late or not plan.draft_seed_spans))
            or late > n
            or (
                late
                and (
                    plan.late_step_meta is None
                    or plan.late_positions is None
                    or not _supports_stage2_staging(
                        plan.late_step_meta.swa_metadata, plan, late, ws.max_seqs
                    )
                )
            )
        ):
            return None
        swa = step_meta.swa_metadata
        idx = step_meta.indexer_metadata_by_source
        mla_ids = tuple(sorted(step_meta.mla_metadata_by_source))
        idx_ids = tuple(sorted(idx))
        if (
            not 0 < swa.req_slot_ids.numel() <= STAGE2_MAX_B
            or swa.prefill_swa_staging_slot_ids is None
            or swa.page_table_idx_is_slot_indexed
            or swa.page_table_mla_is_slot_indexed
            or any(x.slot_mapping.numel() != n for x in idx.values())
        ):
            return None
        max_seq = max(swa.max_visible_tokens, idx[idx_ids[0]].max_seq_len)
        width = max(swa.page_table.size(1), idx[idx_ids[0]].block_table.size(1))
        if max_seq > 32768 or width > 512:
            return None
        rep = _prefill_context(step_meta, model.cfg.index_topk)
        late_rep = (
            _prefill_context(plan.late_step_meta, model.cfg.index_topk)
            if plan and late
            else 0
        )
        cols = max(16, 1 << (width - 1).bit_length())
        key = (
            bucket,
            rep,
            "prefill",
            cols,
            plan.cut_layer if plan else None,
            late if plan else None,
            seed,
            capture_dspark_aux,
            apply_final_norm,
            model._mhc_comm_handle,
            mla_ids,
            idx_ids,
            late_rep,
        )
        fp = self._compute_kv_fingerprint(mla_ids, idx_ids)
        if self._kv_ptr_fingerprint is not None and self._kv_ptr_fingerprint != fp:
            self.clear()
        if key in self._failed_keys:
            return None
        graph = self._graphs.get(key)
        if graph is None:
            if not self._admit_prefill(key, input_ids.device):
                return None
            self.capture_miss_count += 1
            with self.vmm.tp_phase("prefill slab"):
                tail = self._ensure_slab(input_ids.device, torch.bfloat16, bucket)
                with self.vmm.use_pool("prefill_static"):
                    early_rows = max(bucket, trunk_max_t)
                    if self._early is None or self._early.max_t < early_rows:
                        eg = model.engram
                        shape = (
                            (len(eg.layer_ids), eg.n_hash_cols * eg.head_dim)
                            if eg.enabled
                            else None
                        )
                        self._early = _PrefillSlab(
                            model.cfg, input_ids.device, early_rows, shape
                        )
                        self._early.mla = _PrefillMla(model)
                    early = self._early
                    early.get_page_tables(cols)
                    if plan and late:
                        tail.get_page_tables(cols)
            graph = self._capture_prefill(
                key, early, tail, step_meta, fp, capture_dspark_aux, apply_final_norm
            )
            if graph is None:
                self.eager_fallback_count += 1
                return None
        if not self._ensure_ready(graph, key, "prefill_cg", bucket):
            self.eager_fallback_count += 1
            return None
        early = self._early
        tail = self._slab
        assert early is not None and tail is not None
        early.bind(input_ids, positions, step_meta, bucket, cols)
        if plan and late:
            early.late_indices[:late].copy_(plan.late_row_indices)
            lm = plan.late_step_meta
            tail.populate_metadata(
                late,
                cols,
                plan.late_positions,
                lm,
                lm.indexer_metadata_by_source[idx_ids[0]].block_table,
                plan,
            )
        inputs = early.engram_inputs(bucket)
        if inputs is not None:
            rows, mask = inputs
            if (
                engram_ref is not None
                and engram_staging is not None
                and engram_ref.num_tokens
            ):
                model.engram.copy_into_static_buffers(
                    engram_ref,
                    engram_staging,
                    rows[:, :bucket],
                    mask[:bucket],
                    num_reqs=n,
                    row_indices=engram_row_indices,
                    async_h2d=False,
                )
            else:
                rows[:, :bucket].zero_()
                mask[:bucket].zero_()
        self._replay(graph, "prefill_cg", bucket)
        aux = early.dspark_aux
        return early.out[:late].clone(), (
            aux[:late].clone()
            if capture_dspark_aux and aux is not None and late
            else None
        )

    def _capture_prefill(
        self,
        key: tuple[Any, ...],
        early: _PrefillSlab,
        tail: _Stage2StaticSlab,
        live: LayerStepMetadata,
        fp: tuple[tuple[int, int], ...],
        capture_aux: bool,
        final_norm: bool,
    ) -> torch.cuda.CUDAGraph | None:
        from vllm.forward_context import set_forward_context

        bucket, rep, _, cols, cut, late, seed = key[:7]
        model = self._model
        swa = live.swa_metadata

        def metadata(slab: _Stage2StaticSlab, rows: int) -> LayerStepMetadata:
            return slab.build_static_step_metadata(
                bucket_t=rows,
                pt_cols=cols,
                rep_max_seq=rep,
                tokens_per_page=swa.tokens_per_page,
                swa_ring_cap=swa.swa_ring_cap,
                swa_ring_stride_bytes=swa.swa_ring_stride_bytes,
                mla_source_ids=tuple(live.mla_metadata_by_source),
                idx_source_ids=tuple(live.indexer_metadata_by_source),
                staging_cap=slab.staging_cap,
            )

        meta = metadata(early, bucket)
        meta.swa_metadata.max_visible_tokens = swa.max_visible_tokens
        for src, idx in meta.indexer_metadata_by_source.items():
            cr = model.cfg.layer_compress_ratio(src)
            idx.slot_mapping = early.index_slots[cr][:bucket]
        if cut is not None:
            assert live.prefill_plan is not None
            lm = metadata(tail, late) if late else None
            if lm is not None:
                lm.swa_metadata.max_visible_tokens = (
                    live.prefill_plan.late_step_meta.swa_metadata.max_visible_tokens
                )
                for index in lm.indexer_metadata_by_source.values():
                    index.max_seq_len = key[-1]
                tail.reset_for_readonly_capture(late, cols)
            # No CPU query offsets: the gather must read the current row map.
            meta.prefill_plan = replace(
                live.prefill_plan,
                late_row_indices=early.late_indices[:late],
                late_positions=tail.positions[:late] if late else None,
                late_step_meta=lm,
                late_request_last_row={},
                late_req_spans=[],
                draft_seed_positions=tail.positions[:late] if seed else None,
                draft_seed_req_slot_ids=tail.draft_seed_req_slot_ids if seed else None,
                draft_seed_row_requests=tail.row_requests[:late] if seed else None,
                draft_seed_min_write_pos=tail.draft_seed_min_write_pos
                if seed
                else None,
                draft_seed_late_indices=None,
            )
        attn = {
            f"layers.{src}.attn.indexer.k_cache": x
            for src, x in meta.indexer_metadata_by_source.items()
        }
        eg = early.engram_inputs(bucket)

        def body() -> None:
            for slab, count in ((early, bucket), (tail, late)):
                if count:
                    pos = slab.positions_i32[:count]
                    pos.copy_(slab.positions[:count])
                    torch.add(pos, 1, out=slab.causal_limits_c1[:count])
            with set_forward_context(attn_metadata=attn, vllm_config=model.vllm_config):
                out, aux = model.forward_trunk(
                    early.ids[:bucket],
                    early.positions[:bucket],
                    meta,
                    capture_dspark_aux=capture_aux,
                    apply_final_norm=final_norm,
                    static_engram_inputs=eg,
                )
                early.out[: out.size(0)].copy_(out)
                if aux is not None:
                    assert early.dspark_aux is not None
                    early.dspark_aux[: aux.size(0)].copy_(aux)

        # Capture is serialized by the engine. Only the captured kernels use
        # graph-owned shadows. Restore the eager backend even on capture failure.
        assert early.mla is not None
        users = [model, *(layer.attn for layer in model.layers)]
        original = [user.mla_backend for user in users]
        self._capturing_prefill = True
        try:
            for user in users:
                user.mla_backend = early.mla
            return self._capture_body(key, early, bucket, cols, meta, fp, body)
        finally:
            for user, backend in zip(users, original, strict=True):
                user.mla_backend = backend
            self._capturing_prefill = False

    def try_run(
        self,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        late_positions: torch.Tensor,
        late_meta: LayerStepMetadata,
        plan: PrefillStagePlan,
        cut_layer: int,
        capture_dspark_aux: bool,
        apply_final_norm: bool,
        use_split_mixes: bool,
        use_mhc_cut_boundary: bool,
        late_image_mask: torch.Tensor | None,
        engram_enabled: bool,
        engram_set: set[int] | frozenset[int],
        target_aux_slot: dict[int, int],
        decoder_layer_cls: type,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Execute Stage 2 + Stage 3 via CUDA Graph if eligible, else return None."""
        if (
            self._capturing_prefill
            or not self.resident
            or not stage2_cuda_graph_enabled()
        ):
            return None
        if (
            not isinstance(hidden_states, torch.Tensor)
            or not hidden_states.is_cuda
            or not residual.is_cuda
            or not late_positions.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            return None

        model = self._model
        cfg = model.cfg
        ws = model.workspace
        mla_backend = getattr(model, "mla_backend", None)
        if (
            not getattr(mla_backend, "outputs_post_inv_rope", False)
            or getattr(mla_backend, "tp_size", None) not in (4, 8)
        ):
            return None
        if late_image_mask is not None:
            return None
        if late_meta.mode != "prefill":
            return None

        late_rows = int(residual.shape[0])
        bucket_t = select_stage2_bucket(late_rows)
        if bucket_t is None:
            return None
        if (
            residual.ndim != 3
            or int(residual.shape[1]) != int(cfg.hc_mult)
            or int(residual.shape[2]) != int(cfg.hidden_size)
        ):
            return None

        num_total = len(model.layers)
        if cut_layer < 0 or cut_layer >= num_total:
            return None
        if engram_enabled and any(i in engram_set for i in range(cut_layer, num_total)):
            return None
        for idx in range(cut_layer, num_total):
            if not isinstance(model.layers[idx], decoder_layer_cls):
                return None

        live_swa = late_meta.swa_metadata
        if not _supports_stage2_staging(live_swa, plan, late_rows, ws.max_seqs):
            return None

        topk_buf = getattr(ws, "topk_indices_buffer", None)
        if not isinstance(topk_buf, torch.Tensor) or int(topk_buf.shape[0]) < bucket_t:
            return None
        cand_buf = getattr(ws, "candidate_block_buffer", None)
        if isinstance(cand_buf, torch.Tensor) and int(cand_buf.shape[0]) < bucket_t:
            return None

        want_aux = bool(capture_dspark_aux and bool(target_aux_slot))
        run_draft_seed = bool(
            model.draft is not None
            and want_aux
            and plan.draft_seed_positions is not None
            and plan.draft_seed_req_slot_ids is not None
            and plan.draft_seed_row_requests is not None
            and int(plan.draft_seed_positions.numel()) > 0
        )
        run_draft_advance = False
        if run_draft_seed:
            if not plan.draft_seed_matches_late:
                return None
            if int(plan.draft_seed_req_slot_ids.numel()) > STAGE2_MAX_B:
                return None
            if plan.draft_seed_spans:
                if (
                    not hasattr(ws, "advance_swa_ranges_batch")
                    or live_swa.seq_lens is None
                ):
                    return None
                run_draft_advance = True

        mla_source_ids = tuple(sorted(late_meta.mla_metadata_by_source.keys()))
        idx_source_ids = tuple(sorted(late_meta.indexer_metadata_by_source.keys()))

        # Check physical KV cache pointers so VMM rebinds invalidate stale graphs automatically.
        kv_fp = self._compute_kv_fingerprint(mla_source_ids, idx_source_ids)
        if self._kv_ptr_fingerprint is not None and kv_fp != self._kv_ptr_fingerprint:
            self.clear()

        live_idx_meta = (
            late_meta.indexer_metadata_by_source.get(idx_source_ids[0])
            if idx_source_ids
            else None
        )
        live_idx_pt = (
            getattr(live_idx_meta, "block_table", None)
            if live_idx_meta is not None
            else None
        )
        if idx_source_ids and not isinstance(live_idx_pt, torch.Tensor):
            return None
        live_max_seq = max(
            int(live_swa.max_visible_tokens),
            int(getattr(live_idx_meta, "max_seq_len", 0) or 0),
        )
        live_pt_cols = max(
            int(live_swa.page_table.shape[1]),
            int(live_idx_pt.shape[1]) if isinstance(live_idx_pt, torch.Tensor) else 0,
        )
        ctx_regime, rep_max_seq, pt_cols = stage2_context_regime(
            cfg,
            live_max_seq,
            live_pt_cols,
            int(live_swa.tokens_per_page),
            tp_size=mla_backend.tp_size,
        )
        if isinstance(live_idx_pt, torch.Tensor):
            fp32_cols = (32768 * mla_backend.tp_size) // live_swa.tokens_per_page
            if live_idx_pt.shape[1] <= fp32_cols < pt_cols:
                return None

        mhc_comm_handle = int(getattr(model, "_mhc_comm_handle", -1))
        reduce_cut_attn_entry = not (
            mhc_comm_handle >= 0 and not use_mhc_cut_boundary
        )
        eff_staging_cap = (
            STAGE2_COMPACT_STAGING_CAP
            if int(live_swa.prefill_swa_staging_cap) <= STAGE2_COMPACT_STAGING_CAP
            else STAGE2_STAGING_CAP
        )
        key = (
            bucket_t,
            ctx_regime,
            pt_cols,
            rep_max_seq,
            cut_layer,
            reduce_cut_attn_entry,
            want_aux,
            bool(apply_final_norm),
            bool(use_split_mixes),
            run_draft_seed,
            run_draft_advance,
            mhc_comm_handle,
            int(residual.dtype == torch.bfloat16),
            mla_source_ids,
            idx_source_ids,
            eff_staging_cap,
        )
        if key in self._failed_keys:
            self.capture_miss_count += 1
            self.eager_fallback_count += 1
            return None

        device = residual.device
        if self._slab is not None and (
            self._slab.device != device or self._slab.dtype != residual.dtype
        ):
            self.clear()
        graph = self._graphs.get(key)
        if graph is None:
            self.capture_miss_count += 1
            if not self._has_capture_vram_headroom(device):
                self.eager_fallback_count += 1
                return None
            with self.vmm.tp_phase("prefill slab"):
                slab = self._ensure_slab(device, residual.dtype, bucket_t)
                if pt_cols not in slab._pt_by_cols:
                    with self.vmm.use_pool("prefill_static"):
                        slab.get_page_tables(pt_cols)
            graph = self._capture_key(
                key=key,
                slab=slab,
                bucket_t=bucket_t,
                pt_cols=pt_cols,
                rep_max_seq=rep_max_seq,
                tokens_per_page=int(live_swa.tokens_per_page),
                swa_ring_cap=int(live_swa.swa_ring_cap),
                swa_ring_stride_bytes=int(live_swa.swa_ring_stride_bytes),
                mla_source_ids=mla_source_ids,
                idx_source_ids=idx_source_ids,
                cut_layer=cut_layer,
                want_aux=want_aux,
                apply_final_norm=apply_final_norm,
                use_split_mixes=use_split_mixes,
                use_mhc_cut_boundary=use_mhc_cut_boundary,
                run_draft_seed=run_draft_seed,
                run_draft_advance=run_draft_advance,
                target_aux_slot=target_aux_slot,
                decoder_layer_cls=decoder_layer_cls,
                kv_fp=kv_fp,
                staging_cap=eff_staging_cap,
            )
            if graph is None:
                self.eager_fallback_count += 1
                return None
        else:
            slab = self._slab
            assert slab is not None

        if self.vmm._defer_instantiate:
            # Keep the captured key and compute the warmup outputs eagerly.
            return None
        if not self._ensure_ready(graph, key, "stage2_cg", bucket_t):
            self.eager_fallback_count += 1
            return None
        slab.populate_from_live(
            bucket_t=bucket_t,
            pt_cols=pt_cols,
            hidden_states=hidden_states,
            residual=residual,
            post_mix=post_mix,
            res_mix=res_mix,
            pre_mix=pre_mix,
            late_positions=late_positions,
            late_meta=late_meta,
            live_idx_pt=live_idx_pt if isinstance(live_idx_pt, torch.Tensor) else None,
            plan=plan,
            run_draft_seed=run_draft_seed,
        )
        self._replay(graph, "stage2_cg", bucket_t)

        out_live = slab.out[:late_rows].clone()
        aux_live = (
            slab.dspark_aux[:late_rows].clone()
            if (want_aux and slab.dspark_aux is not None)
            else None
        )
        return out_live, aux_live

    def _capture_key(
        self,
        *,
        key: tuple[Any, ...],
        slab: _Stage2StaticSlab,
        bucket_t: int,
        pt_cols: int,
        rep_max_seq: int,
        tokens_per_page: int,
        swa_ring_cap: int,
        swa_ring_stride_bytes: int,
        mla_source_ids: tuple[int, ...],
        idx_source_ids: tuple[int, ...],
        cut_layer: int,
        want_aux: bool,
        apply_final_norm: bool,
        use_split_mixes: bool,
        use_mhc_cut_boundary: bool,
        run_draft_seed: bool,
        run_draft_advance: bool,
        target_aux_slot: dict[int, int],
        decoder_layer_cls: type,
        kv_fp: tuple[tuple[int, int], ...],
        staging_cap: int = STAGE2_STAGING_CAP,
    ) -> torch.cuda.CUDAGraph | None:
        model = self._model
        cfg = model.cfg
        ws = model.workspace
        mla_backend = model.mla_backend
        device = slab.device
        num_total = len(model.layers)
        hidden_size = int(cfg.hidden_size)
        mhc_comm_handle = int(getattr(model, "_mhc_comm_handle", -1))
        can_junc_comb = (
            mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        )
        reduce_final = mhc_comm_handle >= 0 and not getattr(
            getattr(model.layers[-1], "ffn", None), "reduce_results", True
        )
        can_fc_comb = reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        split_kw = {"split_mixes": True} if use_split_mixes else {}

        static_meta = slab.build_static_step_metadata(
            bucket_t=bucket_t,
            pt_cols=pt_cols,
            rep_max_seq=rep_max_seq,
            tokens_per_page=tokens_per_page,
            swa_ring_cap=swa_ring_cap,
            swa_ring_stride_bytes=swa_ring_stride_bytes,
            mla_source_ids=mla_source_ids,
            idx_source_ids=idx_source_ids,
            staging_cap=staging_cap,
        )
        static_positions = slab.positions[:bucket_t]
        static_pos_i32 = slab.positions_i32[:bucket_t]
        static_c1_limits = slab.causal_limits_c1[:bucket_t]
        static_out = slab.out[:bucket_t]
        static_aux = (
            slab.dspark_aux[:bucket_t]
            if (want_aux and slab.dspark_aux is not None)
            else None
        )

        if static_meta.indexer_metadata_by_source and model.vllm_config is not None:
            from vllm.forward_context import set_forward_context

            idx_attn_meta = {
                f"layers.{src_lid}.attn.indexer.k_cache": meta
                for src_lid, meta in static_meta.indexer_metadata_by_source.items()
            }

            def _make_ctx() -> Any:
                return set_forward_context(
                    attn_metadata=idx_attn_meta,
                    vllm_config=model.vllm_config,
                )
        else:
            def _make_ctx() -> Any:
                return nullcontext()

        def _run_stage2_body() -> None:
            # Refresh int32 positions & C1 causal limits on-device from live positions.
            static_pos_i32.copy_(static_positions)
            torch.add(static_pos_i32, 1, out=static_c1_limits)

            model._prepare_trunk_mla_views(
                static_meta,
                layer_start=cut_layer,
                layer_end=num_total,
                layer_group_override="late",
            )
            late_mhc_pool: MhcPingPongBuffers | None = (
                MhcPingPongBuffers(
                    bucket_t,
                    device,
                    hidden_size=hidden_size,
                    hc_mult=int(cfg.hc_mult),
                    dtype=slab.dtype,
                )
                if (
                    use_split_mixes
                    and hidden_size == ops.HIDDEN_SIZE
                    and int(cfg.hc_mult) == 4
                )
                else None
            )

            h_cur: Any = slab.hidden_states[:bucket_t]
            res_cur = slab.residual[:bucket_t]
            post_cur = slab.post_mix[:bucket_t]
            rmix_cur = slab.res_mix[:bucket_t]
            pre_cur = slab.pre_mix[:bucket_t]

            with _make_ctx():
                try:
                    for idx in range(cut_layer, num_total):
                        layer = model.layers[idx]
                        aux_slot = (
                            target_aux_slot.get(idx) if static_aux is not None else None
                        )
                        aux_view = (
                            static_aux[
                                :,
                                aux_slot * hidden_size : (aux_slot + 1) * hidden_size,
                            ]
                            if aux_slot is not None and static_aux is not None
                            else None
                        )
                        aux_kw = {"aux_out": aux_view} if aux_view is not None else {}
                        cut_attn_kw: dict[str, Any] = (
                            {"reduce_attn_entry": False}
                            if (
                                idx == cut_layer
                                and mhc_comm_handle >= 0
                                and not use_mhc_cut_boundary
                            )
                            else {}
                        )
                        if late_mhc_pool is not None:
                            cut_attn_kw["mhc_ping_pong"] = late_mhc_pool
                        if idx + 1 < num_total:
                            nxt = model.layers[idx + 1]
                            if (
                                can_junc_comb
                                and isinstance(nxt, decoder_layer_cls)
                                and nxt.mhc_comm_handle >= 0
                                and nxt.mhc_reduce_attn_entry
                            ):
                                cut_attn_kw["allow_uncombined_ffn"] = True
                        elif can_fc_comb:
                            cut_attn_kw["allow_uncombined_ffn"] = True
                        if isinstance(h_cur, tuple):
                            cur_x = None
                            cut_attn_kw["combine_inputs"] = h_cur
                        else:
                            cur_x = h_cur
                        h_cur, res_cur, post_cur, rmix_cur, pre_cur, _ = layer(
                            cur_x,
                            static_positions,
                            static_meta,
                            pre_mix=pre_cur,
                            post_mix=post_cur,
                            res_mix=rmix_cur,
                            residual=res_cur,
                            engram_fn=None,
                            capture_previous_aux=(aux_view is not None),
                            skip_long_kv_write=(idx == cut_layer),
                            **aux_kw,
                            **cut_attn_kw,
                            **split_kw,
                        )
                finally:
                    if hasattr(mla_backend, "clear_step_views"):
                        mla_backend.clear_step_views()

                last_slot = (
                    target_aux_slot.get(cfg.num_hidden_layers)
                    if static_aux is not None
                    else None
                )
                last_aux_view = (
                    static_aux[
                        :,
                        last_slot * hidden_size : (last_slot + 1) * hidden_size,
                    ]
                    if last_slot is not None and static_aux is not None
                    else None
                )
                final_comb = h_cur if isinstance(h_cur, tuple) else None
                final_x = None if final_comb is not None else h_cur
                if last_aux_view is not None:
                    collapsed, _ = mhc_final_collapse(
                        final_x,
                        res_cur,
                        post_cur,
                        rmix_cur,
                        pre_cur,
                        capture_aux=True,
                        aux_out=last_aux_view,
                        reduce_results=reduce_final,
                        mhc_comm_handle=mhc_comm_handle,
                        combine_inputs=final_comb,
                    )
                elif reduce_final:
                    collapsed, _ = mhc_final_collapse(
                        final_x,
                        res_cur,
                        post_cur,
                        rmix_cur,
                        pre_cur,
                        capture_aux=False,
                        reduce_results=True,
                        mhc_comm_handle=mhc_comm_handle,
                        combine_inputs=final_comb,
                    )
                else:
                    fc_kw = {"combine_inputs": final_comb} if final_comb is not None else {}
                    collapsed, _ = mhc_final_collapse(
                        final_x,
                        res_cur,
                        post_cur,
                        rmix_cur,
                        pre_cur,
                        capture_aux=False,
                        **fc_kw,
                    )

                out_t = model.norm(collapsed) if apply_final_norm else collapsed
                static_out.copy_(out_t)

                if run_draft_seed and model.draft is not None and static_aux is not None:
                    main_x = model.draft.combine_target_aux(static_aux)
                    model.draft.seed_context_kv_planar(
                        main_x,
                        static_positions,
                        slab.draft_seed_req_slot_ids,
                        slab.row_requests[:bucket_t],
                        req_min_write_pos=slab.draft_seed_min_write_pos,
                    )
                    if run_draft_advance:
                        ws.advance_swa_ranges_batch(
                            slab.req_slot_ids,
                            slab.committed_tokens,
                            slab.seq_lens,
                            groups=("draft",),
                            device_req_count=slab.device_requests,
                        )

        return self._capture_body(
            key, slab, bucket_t, pt_cols, static_meta, kv_fp, _run_stage2_body
        )

    def _capture_body(
        self,
        key: tuple[Any, ...],
        slab: _Stage2StaticSlab,
        bucket_t: int,
        pt_cols: int,
        static_meta: LayerStepMetadata,
        kv_fp: tuple[tuple[int, int], ...],
        body: Callable[[], None],
    ) -> torch.cuda.CUDAGraph | None:
        device = slab.device
        ws = self._model.workspace
        try:
            with self.vmm.tp_phase("prefill capture prep"):
                if self._graph_pool is None and not self.vmm.enabled:
                    self._graph_pool = torch.cuda.graphs.graph_pool_handle()
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(device=device)
                cap_stream = self._capture_stream
                cur_stream = torch.cuda.current_stream(device)

            aux_streams = [
                s
                for s in (getattr(self._model, "aux_streams", None) or ())
                if s is not None
            ]

            def _drain_prefill_streams() -> None:
                cur_stream.wait_stream(cap_stream)
                for aux in aux_streams:
                    cur_stream.wait_stream(aux)
                cap_stream.synchronize()
                for aux in aux_streams:
                    aux.synchronize()

            # Strictly read-only warmup on cap_stream initializes SMEM attrs, MLA
            # views, Indexer TP handle, and allocator blocks without mutating live KV.
            with self.vmm.tp_phase("prefill warmup"):
                try:
                    cap_stream.wait_stream(cur_stream)
                    with torch.cuda.stream(cap_stream):
                        slab.reset_for_readonly_capture(bucket_t, pt_cols)
                        body()
                        slab.reset_for_readonly_capture(bucket_t, pt_cols)
                    _drain_prefill_streams()
                    torch.cuda.synchronize(device)
                except BaseException:
                    try:
                        _drain_prefill_streams()
                    except BaseException as drain_exc:
                        raise CaptureCleanupError(
                            "failed to drain CUDA streams after prefill warmup failure"
                        ) from drain_exc
                    try:
                        slab.reset_for_readonly_capture(bucket_t, pt_cols)
                    except BaseException as reset_exc:
                        raise CaptureCleanupError(
                            "failed to reset prefill slab after warmup failure"
                        ) from reset_exc
                    raise

            import torch.distributed as dist

            if (
                dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                dist.barrier()

            lru_key = ("stage2_runner", key)
            with self.vmm.tp_phase("prefill capture"):
                graph = self.vmm.new_graph()
                if hasattr(graph, "_lru_key"):
                    graph._lru_key = lru_key
                try:
                    from vllm.distributed import (
                        graph_capture,
                        model_parallel_is_initialized,
                    )

                    use_vllm_gc = model_parallel_is_initialized()
                except Exception:
                    use_vllm_gc = False

                scope = (
                    graph_capture(device, stream=cap_stream)
                    if use_vllm_gc
                    else nullcontext()
                )
                with (
                    scope as gc_ctx,
                    self.vmm.capture(
                        graph,
                        tag="prefill_graph",
                        pool=self._graph_pool,
                        stream=gc_ctx.stream if gc_ctx is not None else cap_stream,
                    ),
                ):
                    body()

                cur_stream.wait_stream(cap_stream)
            self._graphs[key] = graph
            self.vmm.touch_graph(graph, key=lru_key)
            self._meta_refs[key] = static_meta
            self._kv_ptr_fingerprint = kv_fp
            self.capture_count += 1
            # Both prefill warmup paths protect the attached KV pages.
            if getattr(ws, "_precapture_readonly_kv", False):
                self.startup_capture_count += 1
            return graph
        except CaptureCleanupError:
            raise
        except Exception as exc:
            if (
                self._capture_stream is not None
                and device.type == "cuda"
                and torch.cuda.is_available()
            ):
                try:
                    cur_s = torch.cuda.current_stream(device)
                    cur_s.wait_stream(self._capture_stream)
                    for aux in getattr(self._model, "aux_streams", None) or ():
                        if aux is not None:
                            cur_s.wait_stream(aux)
                    self._capture_stream.synchronize()
                    for aux in getattr(self._model, "aux_streams", None) or ():
                        if aux is not None:
                            aux.synchronize()
                except BaseException as drain_exc:
                    raise CaptureCleanupError(
                        "failed to drain prefill capture streams after failure"
                    ) from drain_exc
            self._failed_keys.add(key)
            logger.warning(
                "Prefill CUDA Graph capture failed for T=%d context=%d (%s); "
                "falling back to eager for this bucket.",
                bucket_t,
                key[1],
                type(exc).__name__,
            )
            return None
