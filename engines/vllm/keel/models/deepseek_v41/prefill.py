# SPDX-License-Identifier: Apache-2.0
"""Batch slot operations and pack Prefill metadata.

Page-table and RNG updates share transfers across nearby slots. The standalone
metadata packer provides a NumPy reference for validating packed batches.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.keel.ipc.codec import AcquireOp, MapPagesOp, ReleaseOp
from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping

from .kernel_types import EvictMediaOp, OpFault, PrefetchMediaOp
from .workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    _PageEquality,
    _require_eager_mirror,
    check_page_ids,
    copy_host_mirror,
)

FAULT_INVALID_SLOT = 1
FAULT_INVALID_POOL = 2
FAULT_MISSING_MEDIA = 6

logger = logging.getLogger(__name__)


def _u64_to_i64(val: int) -> int:
    v = int(val) & 0xFFFF_FFFF_FFFF_FFFF
    return v - 0x1_0000_0000_0000_0000 if v >= 0x8000_0000_0000_0000 else v


def coalesce_slot_spans(
    slots: Sequence[int], *, max_gap: int = 8
) -> list[tuple[int, int]]:
    """Group sorted slot IDs into half-open ``[start, end)`` spans bridging gaps <= ``max_gap``."""
    if not slots:
        return []
    uniq = sorted(set(int(s) for s in slots))
    spans: list[tuple[int, int]] = []
    s0 = uniq[0]
    s1 = s0 + 1
    for s in uniq[1:]:
        if s - s1 <= max_gap:
            s1 = s + 1
        else:
            spans.append((s0, s1))
            s0 = s
            s1 = s + 1
    spans.append((s0, s1))
    return spans


def apply_set_page_table_batch(
    workspace: Any,
    updates: Sequence[tuple[int, int, int, Sequence[int]]],
    *,
    max_slot_gap: int = 8,
) -> int:
    """Coalesce multiple ``(slot, kind_id, first_page, pages)`` updates into minimal pinned H2D copies.

    Preserves exact semantics of ``DeepSeekV41Workspace.set_slot_pages`` (including
    dynamic capacity growth, ``_slot_mla_len`` / ``_slot_idx_len`` tracking, and
    ``_slot_mla_eq_idx`` host mirror parity) while replacing ``2 * len(updates)``
    individual H2D copies with copies grouped by compatible row and column spans.

    Returns the number of device H2D copy operations issued.
    """
    if not updates:
        return 0

    max_seqs = int(workspace.max_seqs)
    max_end = 0
    mla_ops: list[tuple[int, int, Sequence[int]]] = []
    idx_ops: list[tuple[int, int, Sequence[int]]] = []

    for slot, kind_id, first_page, pages in updates:
        n_pages = len(pages)
        if n_pages == 0 or slot < 0 or slot >= max_seqs:
            continue
        if kind_id == KIND_MLA_LATENT:
            mla_ops.append((slot, first_page, pages))
        elif kind_id == KIND_INDEX_K:
            idx_ops.append((slot, first_page, pages))
        else:
            continue
        if first_page < 0:
            raise ValueError("first_page must be nonnegative")
        check_page_ids(workspace, pages)
        end_p = first_page + n_pages
        if end_p > max_end:
            max_end = end_p

    if not mla_ops and not idx_ops:
        return 0

    _require_eager_mirror(workspace.slot_page_table_mla)
    if max_end > int(workspace.max_pages_cap):
        workspace._grow_slot_page_tables(max_end)

    h2d_copies = 0
    equality = _PageEquality(workspace)

    for is_mla, group_ops in ((True, mla_ops), (False, idx_ops)):
        if not group_ops:
            continue
        pin_tbl: torch.Tensor = (
            workspace._pin_slot_pt_mla if is_mla else workspace._pin_slot_pt_idx
        )
        dev_tbl: torch.Tensor = (
            workspace.slot_page_table_mla if is_mla else workspace.slot_page_table_idx
        )
        pin_cnt: torch.Tensor = (
            workspace._pin_slot_pt_counts_mla
            if is_mla
            else workspace._pin_slot_pt_counts_idx
        )
        dev_cnt: torch.Tensor = (
            workspace.slot_page_counts if is_mla else workspace.slot_page_counts_idx
        )
        lens_list: list[int] = (
            workspace._slot_mla_len if is_mla else workspace._slot_idx_len
        )

        pin_tbl_np = pin_tbl.numpy()
        pin_cnt_np = pin_cnt.numpy()

        # Count changes can be merged independently of the table columns.
        dirty: dict[int, list[tuple[int, int]]] = {}
        count_changed_slots: list[int] = []

        for slot, first_page, pages in group_ops:
            n_pages = len(pages)
            end_page = first_page + n_pages
            old = equality.before(slot, first_page, end_page)
            pin_tbl_np[slot, first_page:end_page] = np.asarray(pages, dtype=np.int32)
            dirty.setdefault(slot, []).append((first_page, end_page))
            if end_page > lens_list[slot]:
                lens_list[slot] = end_page
                pin_cnt_np[slot] = end_page
                count_changed_slots.append(slot)
            equality.after(slot, first_page, end_page, old)

        # Publish only after applying the journal in order. Fragmented page
        # grants for one chunk must not exhaust the pinned transfer ring.
        column_slots: dict[tuple[int, int], list[int]] = {}
        for slot, intervals in dirty.items():
            intervals.sort()
            lo, hi = intervals[0]
            for start, end in intervals[1:]:
                if start > hi:
                    column_slots.setdefault((lo, hi), []).append(slot)
                    lo, hi = start, end
                else:
                    hi = max(hi, end)
            column_slots.setdefault((lo, hi), []).append(slot)

        for (lo, hi), slots in column_slots.items():
            # Bridge at most 4 KiB of untouched table data per gap. Small
            # suffix updates and counts still amortize launch cost across slots.
            gap = min(max_slot_gap, 1024 // (hi - lo))
            for s0, s1 in coalesce_slot_spans(slots, max_gap=gap):
                copy_host_mirror(dev_tbl[s0:s1, lo:hi], pin_tbl[s0:s1, lo:hi])
                h2d_copies += 1

        # Coalesce count H2D transfers across contiguous/nearby slot spans.
        if count_changed_slots:
            for s0, s1 in coalesce_slot_spans(count_changed_slots, max_gap=max_slot_gap):
                copy_host_mirror(dev_cnt[s0:s1], pin_cnt[s0:s1])
                h2d_copies += 1

    # Unconditionally invalidate newly mapped index-K physical page envelopes so
    # reused/RDMA-overwritten/restored pages can never prune with stale bounds.
    if idx_ops and getattr(workspace, "index_k_envelopes", None):
        mapped_idx_pages: list[int] = []
        for _, _, pages in idx_ops:
            mapped_idx_pages.extend(int(p) for p in pages if int(p) >= 0)
        if mapped_idx_pages:
            workspace.invalidate_index_k_envelopes(pages=mapped_idx_pages)

    return h2d_copies


def apply_acquire_rng_batch(
    workspace: Any,
    clean_slot_seeds: Sequence[tuple[int, int]],
    dirty_slot_seeds: Sequence[tuple[int, int]],
    *,
    max_slot_gap: int = 8,
) -> int:
    """Coalesce AcquireOp workspace resets and RNG seed/counter writes across a batch.

    Returns the number of batched device updates issued.
    """
    device_ops = 0

    # 1. Batch-reset dirty slots once instead of per-slot `reset_slot`.
    if dirty_slot_seeds:
        dirty_slots = [s for s, _ in dirty_slot_seeds]
        if hasattr(workspace, "reset_slots_batch"):
            workspace.reset_slots_batch(dirty_slots, valid_start=0, reset_page_tables=True)
            device_ops += 1
        else:
            for s, seed_i64 in dirty_slot_seeds:
                workspace.reset_slot(s, valid_start=0, init_rng_seed=seed_i64)
                device_ops += 1
            dirty_slot_seeds = ()

    # 2. Coalesce all RNG seed + counter writes (clean + batch-reset dirty slots).
    all_seeds: list[tuple[int, int]] = list(clean_slot_seeds) + list(dirty_slot_seeds)
    if not all_seeds or not hasattr(workspace, "rng_seed"):
        return device_ops

    seed_by_slot: dict[int, int] = {}
    for s, seed_i64 in all_seeds:
        seed_by_slot[int(s)] = int(seed_i64)

    rng_seed: torch.Tensor = workspace.rng_seed
    rng_counter: torch.Tensor = workspace.rng_counter

    # Coalesce contiguous runs to preserve untouched slots.
    for s0, s1 in coalesce_slot_spans(list(seed_by_slot.keys()), max_gap=0):
        n = s1 - s0
        if n == 1:
            rng_seed[s0 : s0 + 1].fill_(seed_by_slot[s0])
            rng_counter[s0 : s0 + 1].zero_()
            device_ops += 2
            continue
        vals = [seed_by_slot[s] for s in range(s0, s1)]
        copy_host_mirror(rng_seed[s0:s1], torch.tensor(vals, dtype=rng_seed.dtype))
        rng_counter[s0:s1].zero_()
        device_ops += 2

    return device_ops


def apply_ops_vectorized(
    engine: Any,
    ops: list[AcquireOp | MapPagesOp | ReleaseOp | PrefetchMediaOp | EvictMediaOp],
) -> list[OpFault]:
    """Drop-in vectorized replacement for ``DeepSeekV41KeelEngine.apply_ops``.

    Coalesces both grouped (``[Acquire*B, SetPT*2B]``) and interleaved
    (``[Acquire(s), SetPT(s, MLA), SetPT(s, IDX)] * B``) admission batches into
    minimal pinned H2D transfers while preserving 100% exact op ordering and fault
    semantics.
    """
    assert engine.workspace is not None
    if not ops:
        return []

    faults: list[OpFault] = []
    ws = engine.workspace

    pending_clean_acq: list[tuple[int, int]] = []
    pending_dirty_acq: list[tuple[int, int]] = []
    pending_pt: list[tuple[int, int, int, Sequence[int]]] = []
    pending_acq_pt_slots: set[int] = set()
    pending_releases: list[int] = []
    pending_release_set: set[int] = set()

    def _flush_releases() -> None:
        if not pending_releases:
            return
        if hasattr(ws, "reset_slots_batch"):
            ws.reset_slots_batch(pending_releases, valid_start=0)
        else:
            for s in pending_releases:
                ws.reset_slot(s, valid_start=0)
        pending_releases.clear()
        pending_release_set.clear()

    def _flush_acq_pt() -> None:
        if pending_clean_acq or pending_dirty_acq:
            apply_acquire_rng_batch(ws, pending_clean_acq, pending_dirty_acq)
            pending_clean_acq.clear()
            pending_dirty_acq.clear()
        if pending_pt:
            apply_set_page_table_batch(ws, pending_pt)
            pending_pt.clear()
        pending_acq_pt_slots.clear()

    def _flush_pending() -> None:
        _flush_releases()
        _flush_acq_pt()

    for idx, op in enumerate(ops):
        if isinstance(op, AcquireOp):
            slot = op.slot_ref.slot
            if slot in pending_release_set:
                _flush_releases()
            target = (
                pending_clean_acq if engine._slot_clean[slot] else pending_dirty_acq
            )
            target.append((slot, _u64_to_i64(op.spec.seed)))
            pending_acq_pt_slots.add(slot)
            engine._slot_clean[slot] = False
            engine._slot_gpu_last_sampled[slot] = engine._slot_gpu_draft_valid[slot] = (
                False
            )
            if engine.mtp_executor is not None:
                engine.mtp_executor.clear_slot(slot)
        elif isinstance(op, MapPagesOp):
            slot = op.slot_ref.slot
            if slot in pending_release_set:
                _flush_releases()
            pending_pt.append((slot, op.kind, op.first_page, op.pages))
            pending_acq_pt_slots.add(slot)
        elif isinstance(op, ReleaseOp):
            slot = op.slot_ref.slot
            if slot in pending_acq_pt_slots:
                _flush_acq_pt()
            if slot in pending_release_set:
                _flush_releases()
            pending_releases.append(slot)
            pending_release_set.add(slot)
            engine._slot_clean[slot] = True
            engine._slot_gpu_last_sampled[slot] = engine._slot_gpu_draft_valid[slot] = (
                False
            )
            if engine.mtp_executor is not None:
                engine.mtp_executor.clear_slot(slot)
        elif isinstance(op, PrefetchMediaOp) and op.flags & 1:
            _flush_pending()
            previous = ops[idx - 1] if idx else None
            if isinstance(previous, PrefetchMediaOp) and previous.flags & 1:
                continue
            vis = engine._active_vision()
            fault_op_idx = idx
            items: list[tuple[PrefetchMediaOp, AuxSharedBufferMapping]] = []
            try:
                if vis is None:
                    raise ValueError("vision tower unavailable")
                for rel_idx, item in enumerate(ops[idx:]):
                    if not isinstance(item, PrefetchMediaOp) or not item.flags & 1:
                        break
                    if item.buf_id not in engine._aux_buffers:
                        fault_op_idx = idx + rel_idx
                        raise KeyError(f"missing media aux buffer {item.buf_id}")
                    items.append((item, engine._aux_buffers[item.buf_id][1]))
                if engine._vision_prepare_accepts_lru_flag is None:
                    try:
                        sig = inspect.signature(vis.prepare_batch)
                        engine._vision_prepare_accepts_lru_flag = (
                            "allow_lru_eviction" in sig.parameters
                        )
                    except (TypeError, ValueError):
                        engine._vision_prepare_accepts_lru_flag = False
                if engine._vision_prepare_accepts_lru_flag:
                    vis.prepare_batch(items, allow_lru_eviction=False)
                else:
                    vis.prepare_batch(items)
            except Exception as exc:
                exc_op_idx = getattr(exc, "op_index", None)
                is_vision_reject = (
                    isinstance(exc, (KeyError, ValueError))
                    or exc_op_idx is not None
                    or type(exc).__name__ in ("VisionBatchOpError", "MediaCacheFullError")
                )
                if not is_vision_reject:
                    raise
                if exc_op_idx is not None:
                    rel = max(0, min(int(exc_op_idx), max(0, len(items) - 1)))
                    fault_op_idx = idx + rel
                logger.warning("Vision round rejected at op_index=%d: %s", fault_op_idx, exc)
                faults.append(OpFault(fault_op_idx, 0xFFFFFFFF, FAULT_MISSING_MEDIA))

        elif isinstance(op, PrefetchMediaOp):
            _flush_pending()
            vis = engine._active_vision()
            buf_entry = engine._aux_buffers.get(op.buf_id)
            if vis is None or buf_entry is None:
                faults.append(OpFault(idx, 0, FAULT_INVALID_POOL))
            else:
                try:
                    vis.prefetch_media(
                        op.media_id,
                        buf_entry[1],
                        offset=op.offset,
                        byte_len=op.byte_len,
                        width=op.width,
                        height=op.height,
                        grid_h=op.grid_h,
                        grid_w=op.grid_w,
                    )
                except Exception as exc:
                    is_vision_reject = (
                        isinstance(exc, (KeyError, ValueError))
                        or getattr(exc, "op_index", None) is not None
                        or type(exc).__name__ in ("VisionBatchOpError", "MediaCacheFullError")
                    )
                    if not is_vision_reject:
                        raise
                    logger.warning(
                        "Single PrefetchMedia rejected at op_index=%d: %s", idx, exc
                    )
                    faults.append(OpFault(idx, 0xFFFFFFFF, FAULT_MISSING_MEDIA))

        elif isinstance(op, EvictMediaOp):
            _flush_pending()
            vis = engine._active_vision()
            if vis is not None:
                vis.evict_media(op.media_id)

        else:
            _flush_pending()
            faults.append(OpFault(idx, 0, FAULT_INVALID_SLOT))

    _flush_pending()

    return faults


@dataclass(frozen=True, slots=True)
class PackedPrefillBatch:
    """Coalesced Prefill metadata tensors sliced from a single device H2D transfer."""

    num_tokens: int
    num_reqs: int
    input_ids: torch.Tensor  # [T] int32
    positions: torch.Tensor  # [T] int32
    token_req_idx: torch.Tensor  # [T] int32
    causal_limits: torch.Tensor  # [T] int32
    query_start_loc: torch.Tensor  # [B + 1] int32
    req_slot_ids: torch.Tensor  # [B] int32
    seq_lens: torch.Tensor  # [B] int32
    committed_tokens: torch.Tensor  # [B] int32
    new_ends: torch.Tensor  # [B] int32
    query_start_loc_cpu: torch.Tensor  # [B + 1] int32 (CPU view, zero sync)
    block_table: torch.Tensor | None  # [B, max_pages] int32 (optional)
    h2d_copy_count: int


class PrefillMetadataPacker:
    """Pack nine int32 arrays into one slab and transfer the block table separately."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        initial_slab_ints: int = 4 * 8192 + 6 * 512,
        num_ring_slots: int = 2,
    ) -> None:
        self.device = torch.device(device)
        self._is_cuda = self.device.type == "cuda"
        self._num_slots = max(1, int(num_ring_slots))
        self._slot_cursor = 0
        initial_capacity = max(256, int(initial_slab_ints))
        self._pin_slabs: list[torch.Tensor] = [
            torch.empty((initial_capacity,), dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(self._num_slots)
        ]
        self._dev_slabs: list[torch.Tensor] = [
            torch.empty((initial_capacity,), dtype=torch.int32, device=self.device)
            if self._is_cuda
            else self._pin_slabs[i]
            for i in range(self._num_slots)
        ]
        self._events: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if self._is_cuda else None for _ in range(self._num_slots)
        ]
        self._events_recorded: list[bool] = [False] * self._num_slots

    def _acquire_slab(self, needed: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        slot = self._slot_cursor
        self._slot_cursor = (slot + 1) % self._num_slots
        ev = self._events[slot]
        if ev is not None and self._events_recorded[slot]:
            ev.synchronize()
            self._events_recorded[slot] = False
        if needed > self._pin_slabs[slot].numel():
            new_cap = max(needed, self._pin_slabs[slot].numel() * 2)
            self._pin_slabs[slot] = torch.empty(
                (new_cap,), dtype=torch.int32, pin_memory=self._is_cuda
            )
            self._dev_slabs[slot] = (
                torch.empty((new_cap,), dtype=torch.int32, device=self.device)
                if self._is_cuda
                else self._pin_slabs[slot]
            )
        return slot, self._pin_slabs[slot], self._dev_slabs[slot]

    def _pack_block_table(
        self,
        member_slots: np.ndarray,
        page_tables: dict[tuple[int, int], Sequence[int]] | None,
        workspace: Any | None,
        kind_id: int = KIND_MLA_LATENT,
    ) -> tuple[torch.Tensor | None, int]:
        num_reqs = int(member_slots.shape[0])
        if num_reqs == 0:
            return None, 0

        if workspace is not None and (
            member_slots.min() < 0 or member_slots.max() >= workspace.max_seqs
        ):
            raise ValueError("invalid prefill slot")
        if page_tables is not None:
            per_req = [page_tables.get((int(s), kind_id), ()) for s in member_slots]
            max_pages = max((len(p) for p in per_req), default=0)
            if max_pages == 0:
                return None, 0
            # Each returned batch owns its table, including while a later
            # batch is being packed on the host.
            bt_pin = torch.empty(
                (num_reqs, max_pages), dtype=torch.int32, device="cpu", pin_memory=self._is_cuda
            )
            bt_np = bt_pin.numpy()
            bt_np.fill(-1)
            for i, pages in enumerate(per_req):
                if len(pages):
                    check_page_ids(workspace, pages)
                    bt_np[i, : len(pages)] = np.asarray(pages, dtype=np.int32)
            if self._is_cuda:
                return bt_pin.to(self.device, non_blocking=True), 1
            return bt_pin, 0

        if workspace is not None:
            lens = (
                workspace._slot_mla_len
                if kind_id == KIND_MLA_LATENT
                else workspace._slot_idx_len
            )
            max_pages = max((int(lens[int(s)]) for s in member_slots), default=0)
            if max_pages == 0:
                return None, 0
            dev_tbl = (
                workspace.slot_page_table_mla
                if kind_id == KIND_MLA_LATENT
                else workspace.slot_page_table_idx
            )
            # Zero-H2D device gather directly from persistent workspace page table.
            slot_idx = torch.as_tensor(member_slots, dtype=torch.long, device=self.device)
            return dev_tbl.index_select(0, slot_idx)[:, :max_pages].contiguous(), 0

        return None, 0

    def pack(
        self,
        *,
        member_slots: Sequence[int] | np.ndarray,
        member_positions: Sequence[int] | np.ndarray,
        member_query_lens: Sequence[int] | np.ndarray,
        flat_tokens: Sequence[int] | np.ndarray,
        page_tables: dict[tuple[int, int], Sequence[int]] | None = None,
        workspace: Any | None = None,
        kind_id: int = KIND_MLA_LATENT,
        causal_mode: str = "token",
    ) -> PackedPrefillBatch:
        """Pack Prefill metadata arrays in vectorized NumPy with 1 coalesced H2D copy.

        Args:
            causal_mode: ``"token"`` sets ``causal_limits[t] = positions[t] + 1``
                (strict autoregressive causal limit); ``"request"`` sets
                ``causal_limits[t] = req_end[req(t)]``.
        """
        slots_np = np.asarray(member_slots, dtype=np.int32)
        pos0_np = np.asarray(member_positions, dtype=np.int32)
        qlens_np = np.asarray(member_query_lens, dtype=np.int32)
        toks_np = np.asarray(flat_tokens, dtype=np.int32)

        if any(arr.ndim != 1 for arr in (slots_np, pos0_np, qlens_np, toks_np)):
            raise ValueError("expected flat prefill inputs")
        num_reqs = int(slots_np.shape[0])
        num_tokens = int(toks_np.shape[0])
        if pos0_np.shape[0] != num_reqs or qlens_np.shape[0] != num_reqs:
            raise ValueError("member_slots, member_positions, and member_query_lens length mismatch")
        if num_reqs and (
            slots_np.min() < 0 or pos0_np.min() < 0 or qlens_np.min() < 0
            or (pos0_np.astype(np.int64) + qlens_np >= 2**31).any()
        ):
            raise ValueError("invalid prefill slot or position")
        if int(qlens_np.sum()) != num_tokens:
            raise ValueError(
                f"sum(member_query_lens)={int(qlens_np.sum())} != len(flat_tokens)={num_tokens}"
            )

        # Layout inside contiguous int32 slab:
        #   [0 .. T)                 : input_ids
        #   [T .. 2T)                : positions
        #   [2T .. 3T)               : token_req_idx
        #   [3T .. 4T)               : causal_limits
        #   [4T .. 4T + B + 1)       : query_start_loc
        #   [4T+B+1 .. 4T+2B+1)      : req_slot_ids
        #   [4T+2B+1 .. 4T+3B+1)     : seq_lens (== new_ends == pos0 + qlen)
        #   [4T+3B+1 .. 4T+4B+1)     : committed_tokens (== pos0)
        #   [4T+4B+1 .. 4T+5B+1)     : new_ends (== pos0 + qlen)
        o_tok = 0
        o_pos = o_tok + num_tokens
        o_ridx = o_pos + num_tokens
        o_clim = o_ridx + num_tokens
        o_qsl = o_clim + num_tokens
        o_slot = o_qsl + (num_reqs + 1)
        o_seq = o_slot + num_reqs
        o_comm = o_seq + num_reqs
        o_nend = o_comm + num_reqs
        total_ints = o_nend + num_reqs

        ring_slot, pin_slab, dev_slab = self._acquire_slab(total_ints)
        slab_np = pin_slab[:total_ints].numpy()

        # Vectorized per-request arrays
        qsl_np = slab_np[o_qsl : o_qsl + num_reqs + 1]
        qsl_np[0] = 0
        if num_reqs > 0:
            np.cumsum(qlens_np, dtype=np.int32, out=qsl_np[1:])
        new_ends_np = pos0_np + qlens_np
        slab_np[o_slot : o_slot + num_reqs] = slots_np
        slab_np[o_seq : o_seq + num_reqs] = new_ends_np
        slab_np[o_comm : o_comm + num_reqs] = pos0_np
        slab_np[o_nend : o_nend + num_reqs] = new_ends_np

        # Vectorized per-token arrays
        if num_tokens > 0:
            slab_np[o_tok : o_tok + num_tokens] = toks_np
            tok_req_np = np.repeat(np.arange(num_reqs, dtype=np.int32), qlens_np)
            slab_np[o_ridx : o_ridx + num_tokens] = tok_req_np
            # positions[t] = pos0[r] + (t - qsl[r]) = (pos0[r] - qsl[r]) + t
            base_offsets = pos0_np - qsl_np[:-1]
            pos_vec = np.repeat(base_offsets, qlens_np) + np.arange(num_tokens, dtype=np.int32)
            slab_np[o_pos : o_pos + num_tokens] = pos_vec
            if causal_mode == "request":
                slab_np[o_clim : o_clim + num_tokens] = np.repeat(new_ends_np, qlens_np)
            else:
                slab_np[o_clim : o_clim + num_tokens] = pos_vec + 1

        qsl_cpu = pin_slab[o_qsl : o_qsl + num_reqs + 1].clone()
        h2d_copies = 0
        if self._is_cuda:
            dev_slab[:total_ints].copy_(pin_slab[:total_ints], non_blocking=True)
            h2d_copies += 1
            ev = self._events[ring_slot]
            if ev is not None:
                ev.record(torch.cuda.current_stream(self.device))
                self._events_recorded[ring_slot] = True
            view_src = dev_slab
        else:
            view_src = pin_slab[:total_ints].clone()

        block_table, bt_copies = self._pack_block_table(
            slots_np, page_tables, workspace, kind_id=kind_id
        )
        h2d_copies += bt_copies

        return PackedPrefillBatch(
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            input_ids=view_src[o_tok : o_tok + num_tokens],
            positions=view_src[o_pos : o_pos + num_tokens],
            token_req_idx=view_src[o_ridx : o_ridx + num_tokens],
            causal_limits=view_src[o_clim : o_clim + num_tokens],
            query_start_loc=view_src[o_qsl : o_qsl + num_reqs + 1],
            req_slot_ids=view_src[o_slot : o_slot + num_reqs],
            seq_lens=view_src[o_seq : o_seq + num_reqs],
            committed_tokens=view_src[o_comm : o_comm + num_reqs],
            new_ends=view_src[o_nend : o_nend + num_reqs],
            query_start_loc_cpu=qsl_cpu,
            block_table=block_table,
            h2d_copy_count=h2d_copies,
        )
