# SPDX-License-Identifier: Apache-2.0
"""Keel KV pool declarations and bounded Engine-owned planar SWA/C2 workspaces.

Ownership split:
- Keel Master owns and shares (via CUDA VMM LayerMajor pools):
    * KindId(0) ``mla_latent``: Planar B1 NVFP4 compressed long-range KV (288 B/row)
      for KV source layers, viewed as 2D ``[num_pages, rows_per_page * 288]`` uint8.
    * KindId(1) ``index_k``: MXFP4 Lightning Indexer K cache (68 B/row) for KV source
      layers, viewed as 3D ``[num_pages, rows_per_page, 68]`` uint8.
    * KindId(2) ``swa_state``: Handoff/Boundary snapshot slots storing planar SWA rings,
      per-group valid ranges, C2 compressor pending state, RNG counter, and Engram
      lookback history across preemption or PD handoff.
- Engine Slave owns only bounded-concurrency device workspaces sized by ``max_seqs``:
    * Planar SWA working ring per active slot (all main + draft layers), laid out as
      ``[max_seqs, swa_ring_stride_bytes]`` uint8 where data plane ``[0, ring_cap * 512)``
      precedes scale plane ``[ring_cap * 512, ring_cap * 528)``.
    * Per-group SWA valid history ranges ``[valid_begin, valid_end)`` for early, late,
      and draft layer groups.
    * Non-aliasing C2 compressor pending state, scratch pending state, and Verify
      per-row checkpoint buffers for each C2 KV source layer.
    * Per-slot Engram lookback, Lookahead ``last_sampled_tokens``, Spec draft buffers,
      ``draft_q_stats``, and per-slot Philox ``rng_seed`` / ``rng_counter``.
"""

from __future__ import annotations

import os
import struct
import threading
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import pybase64
import torch

from . import ops
from .config import DeepSeekV41Config, KV_PAGE_ALIGNMENT

KIND_MLA_LATENT = 0
KIND_INDEX_K = 1
KIND_SWA_STATE = 2

MIN_SWA_RING_CAPACITY = 160  # >= 140 warmup tail + rollback margin

# Snapshot header:
# (position: u64,
#  early_begin: u32, early_end: u32,
#  late_begin: u32, late_end: u32,
#  draft_begin: u32, draft_end: u32,
#  rng_counter: i64,
#  lookback_len: u32, reserved: u32)
_STATE_HEADER_FMT = "<QIIIIIIqII"
_STATE_HEADER_BYTES = struct.calcsize(_STATE_HEADER_FMT)
_STATE_ALIGN = 64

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


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def compute_frontier_group_bounds(
    *,
    cut_pos: int,
    prompt_len: int,
    saved_early: tuple[int, int],
    saved_late: tuple[int, int],
    saved_draft: tuple[int, int],
    source_matches: bool = True,
    sliding_window: int = ops.SLIDING_WINDOW,
    late_tail_tokens: int = 140,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute host-validated per-group half-open SWA intervals for frontier restore.

    Implements the DEEPSEEK_V41 frontier selection rule:
    - ``N = prompt_len - cut_pos``, ``L = max(cut_pos, prompt_len - late_tail_tokens)``.
    - Early is eligible whenever ``source_matches`` and ``saved_beg < cut_pos <= saved_end``.
    - Late and Draft are eligible only when ``N <= late_tail_tokens`` and the same
      contiguity check holds; otherwise they initialize empty at ``[L, L)`` (never
      bridging a gap ``[C, L)``).
    """
    c = max(0, int(cut_pos))
    p = max(c, int(prompt_len))
    n = p - c
    late_start = max(c, p - int(late_tail_tokens))
    win = max(1, int(sliding_window))

    def _clip(
        saved: tuple[int, int], allowed: bool, empty_anchor: int
    ) -> tuple[int, int]:
        sb, se = int(saved[0]), int(saved[1])
        if allowed and source_matches and sb < c <= se:
            beg = max(0, sb, c - win)
            if beg < c:
                return (beg, c)
        return (empty_anchor, empty_anchor)

    early = _clip(saved_early, True, c)
    late_allowed = n <= int(late_tail_tokens)
    late = _clip(saved_late, late_allowed, late_start)
    draft = _clip(saved_draft, late_allowed, late_start)
    return early, late, draft


_mirror_state = threading.local()


_MIRROR_RING_BASE_CAP = 2048


class _MirrorRing:
    """One producer thread per ring. Events fence all streams on the device.

    Pre-allocates a single contiguous pinned arena for all ring slots so steady-state
    transfers up to ``base_cap`` elements never trigger runtime ``cudaHostAlloc`` or
    ``cudaFreeHost`` calls while CUDA Graphs are in flight.
    """

    def __init__(
        self,
        size: int = 128,
        *,
        dtype: torch.dtype | None = None,
        base_cap: int = _MIRROR_RING_BASE_CAP,
        pin_memory: bool = True,
    ) -> None:
        self.size = int(size)
        self.base_cap = int(base_cap)
        self._pin_memory = bool(pin_memory)
        self.cursor = 0
        self._arena: torch.Tensor | None = None
        self.slots: list[tuple[torch.Tensor, torch.cuda.Event] | None] = [None] * self.size
        if dtype is not None and self.base_cap > 0:
            with torch.inference_mode(False):
                self._arena = torch.empty(
                    (self.size, self.base_cap),
                    dtype=dtype,
                    device="cpu",
                    pin_memory=self._pin_memory,
                )
            for i in range(self.size):
                self.slots[i] = (
                    self._arena[i],
                    torch.cuda.Event() if self._pin_memory else None,  # type: ignore[arg-type]
                )

    def publish(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        index = self.cursor
        slot = self.slots[index]
        if slot is not None and slot[1] is not None and not slot[1].query():
            slot[1].synchronize()
        if slot is None or slot[0].numel() < src.numel():
            # The same ring may also be used outside inference mode.
            cap = 1 << (max(self.base_cap, src.numel(), 64) - 1).bit_length()
            with torch.inference_mode(False):
                slab = torch.empty(
                    cap,
                    dtype=src.dtype,
                    device="cpu",
                    pin_memory=self._pin_memory,
                )
            done = (
                slot[1]
                if (slot is not None and slot[1] is not None)
                else (torch.cuda.Event() if self._pin_memory else None)
            )
        else:
            slab, done = slot
        snapshot = slab[: src.numel()].view(src.shape)
        snapshot.copy_(src)
        # If enqueue or event recording fails, retire the slab via the allocator.
        self.slots[index] = None
        dst.copy_(snapshot, non_blocking=self._pin_memory)
        if done is not None:
            done.record(torch.cuda.current_stream(dst.device))
        self.slots[index] = slab, done  # type: ignore[assignment]
        self.cursor = (index + 1) % self.size


def _require_eager_mirror(dst: torch.Tensor) -> None:
    if not dst.is_cuda:
        return
    # Replay would keep the host address after the ring reuses its slab.
    if dst.device.index == torch.cuda.current_device():
        capturing = torch.cuda.is_current_stream_capturing()
    else:
        with torch.cuda.device(dst.device):
            capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        raise RuntimeError("publish mutable host mirrors before CUDA graph capture")


class _LazyLookbackHostList(list):
    """Host mirror list that lazily materializes deferred async handoff lookbacks."""

    __slots__ = ("_ws",)

    def __init__(self, ws: Any, rows: list[list[int]]) -> None:
        super().__init__(rows)
        self._ws = weakref.proxy(ws)

    def __iter__(self):
        for slot in range(len(self)):
            yield self[slot]

    def __getitem__(self, idx: Any) -> Any:
        pending = self._ws._engram_lookback_pending_d2h
        if pending:
            if isinstance(idx, int):
                slot = idx if idx >= 0 else len(self) + idx
                if slot in pending:
                    self._ws._materialize_engram_lookback_host(slot)
            elif isinstance(idx, slice):
                for slot in range(*idx.indices(len(self))):
                    if slot in pending:
                        self._ws._materialize_engram_lookback_host(slot)
        return super().__getitem__(idx)

    def __setitem__(self, idx: Any, value: Any) -> None:
        pending = self._ws._engram_lookback_pending_d2h
        if pending:
            if isinstance(idx, int):
                slot = idx if idx >= 0 else len(self) + idx
                pending.pop(slot, None)
            elif isinstance(idx, slice):
                for slot in range(*idx.indices(len(self))):
                    pending.pop(slot, None)
        super().__setitem__(idx, value)


def copy_host_mirror(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Publish one immutable slice of a mutable CPU mirror to a device stream."""
    if not dst.is_cuda:
        dst.copy_(src)
        return
    _require_eager_mirror(dst)
    if not hasattr(_mirror_state, "rings"):
        _mirror_state.rings = {}
    rings = _mirror_state.rings
    key = (dst.device, src.dtype)
    if key not in rings:
        rings[key] = _MirrorRing(dtype=src.dtype)
    rings[key].publish(dst, src)


def check_page_ids(workspace, pages):
    active = getattr(workspace, "active_num_pages", None)
    limit = 2**31 if active is None else min(active, 2**31)
    if len(pages) and (min(pages) < 0 or max(pages) >= limit):
        raise ValueError("page outside active KV extent")


class _PageEquality:
    """Track the mismatch count over the live intersection of both page tables."""

    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.mla = ws._pin_slot_pt_mla.numpy()
        self.idx = ws._pin_slot_pt_idx.numpy()
        if not hasattr(ws, "_slot_eq_counts"):
            ws._slot_eq_counts = [(0, 0)] * ws.max_seqs

    def _diff(self, slot: int, lo: int, hi: int) -> int:
        if hi <= lo:
            return 0
        return int(np.count_nonzero(self.mla[slot, lo:hi] != self.idx[slot, lo:hi]))

    def before(self, slot: int, lo: int, hi: int) -> tuple[int, int]:
        ws = self.ws
        common = min(ws._slot_mla_len[slot], ws._slot_idx_len[slot])
        known, count = ws._slot_eq_counts[slot]
        if ws._slot_mla_eq_idx[slot]:
            count = 0
        elif known != common:
            # A restore can truncate the mirrors outside the mapping path.
            count = self._diff(slot, 0, common)
        if count:
            count -= self._diff(slot, lo, min(common, hi))
        return common, count

    def after(self, slot: int, lo: int, hi: int, old: tuple[int, int]) -> None:
        ws = self.ws
        mla, idx = ws._slot_mla_len[slot], ws._slot_idx_len[slot]
        common = min(mla, idx)
        previous, count = old
        # Include newly visible gaps when one table catches up with the other.
        count += self._diff(slot, min(previous, lo), min(common, hi))
        ws._slot_eq_counts[slot] = (common, count)
        ws._slot_mla_eq_idx[slot] = mla == idx and count == 0


def copy_planar_page_prefix(
    src_page_bytes: torch.Tensor,
    dst_page_bytes: torch.Tensor,
    *,
    rows_per_page: int,
    valid_rows: int,
    data_bytes_per_row: int,
    scale_bytes_per_row: int,
    zero_unused: bool = False,
) -> None:
    """Copy the valid row prefix of a planar KV page (data plane + scale plane).

    Planar layout for capacity ``q = rows_per_page``:
    - Data plane:  ``[0, q * data_bytes_per_row)``
    - Scale plane: ``[q * data_bytes_per_row, q * (data_bytes_per_row + scale_bytes_per_row))``

    Copies only ``[0, valid_rows)`` from each plane without touching ``src_page_bytes``.
    When ``zero_unused=True``, zeros all remaining unused bytes in both planes.
    """
    q = int(rows_per_page)
    rows = max(0, min(q, int(valid_rows)))
    d_row = int(data_bytes_per_row)
    s_row = int(scale_bytes_per_row)
    scale_base = q * d_row
    total_bytes = scale_base + q * s_row
    if src_page_bytes.numel() < total_bytes or dst_page_bytes.numel() < total_bytes:
        raise ValueError(
            f"Planar page buffer too small: need {total_bytes} B, "
            f"got src={src_page_bytes.numel()} B, dst={dst_page_bytes.numel()} B"
        )
    if rows > 0:
        dst_page_bytes[: rows * d_row].copy_(
            src_page_bytes[: rows * d_row], non_blocking=True
        )
        dst_page_bytes[scale_base : scale_base + rows * s_row].copy_(
            src_page_bytes[scale_base : scale_base + rows * s_row], non_blocking=True
        )
    if zero_unused and rows < q:
        dst_page_bytes[rows * d_row : scale_base].zero_()
        dst_page_bytes[scale_base + rows * s_row : total_bytes].zero_()


@dataclass(frozen=True)
class SwaSnapshotLayout:
    """Compact 128-row-per-layer byte layout of one ``KindId(2)`` (``swa_state``) slot.

    Decoupled from runtime ``swa_ring_cap`` so P/D replicas with different ring
    capacities exchange snapshots directly without re-packing.
    """

    num_swa_layers: int
    swa_ring_cap: int  # compact snapshot rows per layer (== sliding_window, i.e. 128)
    swa_layer_bytes: int  # aligned planar stride: align_up(compact_rows * 528, 512)
    num_c2_layers: int
    c2_latent_bytes: int  # head_dim * 4 (FP32)
    c2_gate_bytes: int  # head_dim * 4 (FP32)
    c2_layer_bytes: int  # align_up(latent + gate + pos_i32, 64)
    lookback_depth: int

    header_offset: int
    swa_offset: int
    c2_offset: int
    lookback_offset: int
    total_bytes: int

    @classmethod
    def from_config(
        cls,
        cfg: DeepSeekV41Config,
        *,
        include_draft: bool = True,
        lookback_depth: int = 3,
    ) -> SwaSnapshotLayout:
        num_swa_layers = cfg.total_layers if include_draft else cfg.num_hidden_layers
        swa_ring_cap = max(1, int(cfg.sliding_window))
        swa_layer_bytes = _align_up(
            swa_ring_cap * cfg.swa_bytes_per_token, KV_PAGE_ALIGNMENT
        )
        num_c2_layers = len(cfg.c2_kv_source_layer_ids)
        c2_latent_bytes = cfg.head_dim * 4
        c2_gate_bytes = cfg.head_dim * 4
        c2_layer_bytes = _align_up(c2_latent_bytes + c2_gate_bytes + 4, _STATE_ALIGN)

        header_offset = 0
        swa_offset = _align_up(_STATE_HEADER_BYTES, _STATE_ALIGN)
        c2_offset = _align_up(
            swa_offset + num_swa_layers * swa_layer_bytes, _STATE_ALIGN
        )
        lookback_offset = _align_up(
            c2_offset + num_c2_layers * c2_layer_bytes, _STATE_ALIGN
        )
        total_bytes = _align_up(lookback_offset + lookback_depth * 4, _STATE_ALIGN)
        return cls(
            num_swa_layers=num_swa_layers,
            swa_ring_cap=swa_ring_cap,
            swa_layer_bytes=swa_layer_bytes,
            num_c2_layers=num_c2_layers,
            c2_latent_bytes=c2_latent_bytes,
            c2_gate_bytes=c2_gate_bytes,
            c2_layer_bytes=c2_layer_bytes,
            lookback_depth=lookback_depth,
            header_offset=header_offset,
            swa_offset=swa_offset,
            c2_offset=c2_offset,
            lookback_offset=lookback_offset,
            total_bytes=total_bytes,
        )


def build_kv_kind_specs(
    cfg: DeepSeekV41Config,
    *,
    ranks: list[dict[str, Any]],
    include_draft: bool = True,
    lookback_depth: int = 3,
) -> list[dict[str, Any]]:
    """Build Keel ``Capabilities.kv_kinds`` JSON specs for DeepSeek V4.1.

    ``ranks`` provides per-rank device metadata dicts with keys:
    ``rank``, ``gpu_ordinal`` (optional), ``gpu_uuid`` (optional), ``numa`` (optional).
    """
    mla_parts: list[dict[str, int]] = []
    index_parts: list[dict[str, int]] = []
    mla_slot_bytes = 0
    index_slot_bytes = 0

    for layer_id in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(layer_id)
        rows_per_page = cfg.page_tokens // cr
        # Exact packed planar page byte length (multiple of 256B for page_tokens=64/128).
        mla_len = rows_per_page * cfg.mla_bytes_per_token
        idx_len = rows_per_page * cfg.index_k_bytes_per_token
        mla_parts.append({"offset": mla_slot_bytes, "len": mla_len})
        index_parts.append({"offset": index_slot_bytes, "len": idx_len})
        mla_slot_bytes += mla_len
        index_slot_bytes += idx_len

    snap_layout = SwaSnapshotLayout.from_config(
        cfg, include_draft=include_draft, lookback_depth=lookback_depth
    )
    snap_parts = [{"offset": 0, "len": snap_layout.total_bytes}]

    def _rank_entry(
        base: dict[str, Any],
        slot_bytes: int,
        parts: list[dict[str, int]],
        layout: str,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "rank": int(base["rank"]),
            "slot_bytes": slot_bytes,
            "parts": parts,
            "layout": layout,
        }
        if base.get("gpu_uuid") is not None:
            entry["gpu_uuid"] = base["gpu_uuid"]
        if base.get("gpu_ordinal") is not None:
            entry["gpu_ordinal"] = int(base["gpu_ordinal"])
        if base.get("numa") is not None:
            entry["numa"] = int(base["numa"])
        return entry

    kinds: list[dict[str, Any]] = []
    if mla_parts:
        kinds.append(
            {
                "id": KIND_MLA_LATENT,
                "name": "mla_latent",
                "coverage": "every_page",
                "ranks": [
                    _rank_entry(r, mla_slot_bytes, mla_parts, "layer_major")
                    for r in ranks
                ],
            }
        )
        kinds.append(
            {
                "id": KIND_INDEX_K,
                "name": "index_k",
                "coverage": "every_page",
                "ranks": [
                    _rank_entry(
                        r, index_slot_bytes, index_parts, "layer_major"
                    )
                    for r in ranks
                ],
            }
        )
    kinds.append(
        {
            "id": KIND_SWA_STATE,
            "name": "swa_state",
            "coverage": "handoff",
            "ranks": [
                _rank_entry(r, snap_layout.total_bytes, snap_parts, "slot_major")
                for r in ranks
            ],
        }
    )
    kv_heads = int((cfg.raw_text_config or {}).get("num_key_value_heads", 1))
    for kind in kinds:
        schema: dict[str, Any] = {"storage": "fixed", "align": 4}
        if kind["coverage"] == "every_page" and kv_heads == 1:
            # DeepSeek V4.1 MLA latent (288 B/row) and Lightning Indexer K (68 B/row)
            # are single-KV-head (num_key_value_heads == 1) and bit-identical across all
            # TP ranks. Mark them replicated so Host/L3 persistent, staging, and frontier
            # pools store one canonical copy instead of TP copies, while swa_state remains
            # rank-specific.
            schema["replicated"] = True
        kind["schema"] = schema
        for row in kind["ranks"]:
            ids = (
                cfg.kv_source_layer_ids
                if kind["coverage"] == "every_page"
                else ["state"]
            )
            row["part_ids"] = [f"{kind['name']}.{i}" for i in ids]
            row["dtype"] = "uint8"
            row["packing"] = ["nvfp4_b1_planar_288b", "mxfp4_68b", "swa_c2_v1"][
                kind["id"]
            ]
    return kinds


class DeepSeekV41Workspace:
    """Engine-owned bounded device workspaces for active sequence slots.

    Sized strictly by ``max_seqs`` and ``max_batch_tokens``; persistent long-range
    KV pools and SWA handoff/boundary snapshots live in Keel Master's shared pools.
    """

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        *,
        max_seqs: int,
        max_batch_tokens: int,
        device: torch.device,
        include_draft: bool = True,
        lookback_depth: int = 3,
    ) -> None:
        self.cfg = cfg
        self.max_seqs = max_seqs
        self.max_batch_tokens = max_batch_tokens
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.include_draft = include_draft
        self.lookback_depth = lookback_depth
        self.snapshot_layout = SwaSnapshotLayout.from_config(
            cfg, include_draft=include_draft, lookback_depth=lookback_depth
        )

        # Boundary separating early SWA layers (0..19) from late SWA layers (20..39).
        self._swa_early_cut_layer = (
            cfg.last_kv_source_layer_id
            if cfg.last_kv_source_layer_id > 0
            else cfg.num_hidden_layers
        )

        # 1. Fixed per-slot planar SWA working rings for all main (+ draft) layers.
        #    Shape per layer: [max_seqs, swa_ring_stride_bytes] uint8.
        #    Data plane:  [0, swa_ring_cap * 512)
        #    Scale plane: [swa_ring_cap * 512, swa_ring_cap * 528)
        self.swa_ring_cap: int = max(cfg.swa_ring_capacity, MIN_SWA_RING_CAPACITY)
        self.swa_ring_stride_bytes: int = _align_up(
            self.swa_ring_cap * cfg.swa_bytes_per_token, KV_PAGE_ALIGNMENT
        )
        num_swa_layers = self.snapshot_layout.num_swa_layers
        self.swa_rings: list[torch.Tensor] = [
            torch.zeros(
                (max_seqs, self.swa_ring_stride_bytes),
                dtype=torch.uint8,
                device=device,
            )
            for _ in range(num_swa_layers)
        ]
        self._swa_ring_ptrs_u64: torch.Tensor | None = (
            torch.tensor(
                [r.data_ptr() for r in self.swa_rings],
                dtype=torch.int64,
                device=device,
            )
            if device.type == "cuda" and num_swa_layers > 0
            else None
        )

        # 2. Per-group SWA valid history ranges [valid_begin, valid_end) (int32 [max_seqs]).
        self._swa_ranges = torch.zeros((6, max_seqs), dtype=torch.int32, device=device)
        self._verify_base = torch.full(
            (3, max_seqs), -1, dtype=torch.int32, device=device
        )
        (
            self.swa_early_valid_begin,
            self.swa_early_valid_end,
            self.swa_late_valid_begin,
            self.swa_late_valid_end,
            self.swa_draft_valid_begin,
            self.swa_draft_valid_end,
        ) = self._swa_ranges.unbind()

        # 3. Non-aliasing C2 compressor pending state, scratch pending state, and
        #    Verify per-row checkpoint buffers for each C2 KV source layer (e.g. {2, 8, 14}).
        self.c2_layer_ids = cfg.c2_kv_source_layer_ids
        self.max_verify_rows: int = max_seqs * (cfg.max_verify_spec_tokens + 1)

        self.c2_pending_latent: dict[int, torch.Tensor] = {
            lid: torch.zeros((max_seqs, cfg.head_dim), dtype=torch.float32, device=device)
            for lid in self.c2_layer_ids
        }
        self.c2_pending_gate: dict[int, torch.Tensor] = {
            lid: torch.zeros((max_seqs, cfg.head_dim), dtype=torch.float32, device=device)
            for lid in self.c2_layer_ids
        }
        self.c2_pending_pos: dict[int, torch.Tensor] = {
            lid: torch.full((max_seqs,), -1, dtype=torch.int32, device=device)
            for lid in self.c2_layer_ids
        }

        self.c2_pending_scratch_latent: dict[int, torch.Tensor] = {
            lid: torch.zeros((max_seqs, cfg.head_dim), dtype=torch.float32, device=device)
            for lid in self.c2_layer_ids
        }
        self.c2_pending_scratch_gate: dict[int, torch.Tensor] = {
            lid: torch.zeros((max_seqs, cfg.head_dim), dtype=torch.float32, device=device)
            for lid in self.c2_layer_ids
        }
        self.c2_pending_scratch_pos: dict[int, torch.Tensor] = {
            lid: torch.full((max_seqs,), -1, dtype=torch.int32, device=device)
            for lid in self.c2_layer_ids
        }

        self.c2_ckpt_latent: dict[int, torch.Tensor] = {
            lid: torch.zeros(
                (self.max_verify_rows, cfg.head_dim), dtype=torch.float32, device=device
            )
            for lid in self.c2_layer_ids
        }
        self.c2_ckpt_gate: dict[int, torch.Tensor] = {
            lid: torch.zeros(
                (self.max_verify_rows, cfg.head_dim), dtype=torch.float32, device=device
            )
            for lid in self.c2_layer_ids
        }
        self.c2_ckpt_pos: dict[int, torch.Tensor] = {
            lid: torch.full((self.max_verify_rows,), -1, dtype=torch.int32, device=device)
            for lid in self.c2_layer_ids
        }

        # 4. Engram n-gram lookback token window (with shadow host mirror for zero D2H sync).
        is_cuda = device.type == "cuda"
        self.engram_lookback = torch.full(
            (max_seqs, lookback_depth), -1, dtype=torch.int32, device=device
        )
        self._engram_lookback_pending_d2h: dict[int, torch.cuda.Event] = {}
        self._handoff_lb_events: list[torch.cuda.Event | None] = [None] * max_seqs
        self._engram_lookback_host: list[list[int]] = _LazyLookbackHostList(
            self, [[-1] * lookback_depth for _ in range(max_seqs)]
        )
        self._engram_lookback_dirty: set[int] = set()
        self._pin_engram_lb = torch.full(
            (max_seqs, lookback_depth), -1, dtype=torch.int32, pin_memory=is_cuda
        )
        self._pin_engram_lb_np = self._pin_engram_lb.numpy()
        self._pin_engram_lb_idx = torch.empty((max_seqs,), dtype=torch.int64, pin_memory=is_cuda)
        self._pin_engram_lb_idx_np = self._pin_engram_lb_idx.numpy()
        self._pin_engram_lb_vals = torch.empty(
            (max_seqs, lookback_depth), dtype=torch.int32, pin_memory=is_cuda
        )
        self._pin_engram_lb_vals_np = self._pin_engram_lb_vals.numpy()
        self._dev_engram_lb_idx = (
            torch.empty((max_seqs,), dtype=torch.int64, device=device) if is_cuda else None
        )
        self._dev_engram_lb_vals = (
            torch.empty((max_seqs, lookback_depth), dtype=torch.int32, device=device)
            if is_cuda
            else None
        )
        self._pin_handoff_lb = torch.full(
            (max_seqs, lookback_depth), -1, dtype=torch.int32, pin_memory=is_cuda
        )

        # 5. Shared per-step sparse attention & speculative decoding scratch buffers.
        self.topk_indices_buffer = torch.empty(
            (max_batch_tokens, cfg.index_topk), dtype=torch.int32, device=device
        )
        self.topk_positions_buffer = torch.empty(
            (max_batch_tokens, cfg.index_topk), dtype=torch.int32, device=device
        )
        self.topk_counts_buffer = torch.empty(
            (max_batch_tokens,), dtype=torch.int32, device=device
        )
        self.candidate_block_buffer: torch.Tensor | None = (
            torch.empty(
                (max_batch_tokens, cfg.candidate_topk_blocks),
                dtype=torch.int32,
                device=device,
            )
            if cfg.candidate_source_layer_id >= 0 and cfg.candidate_topk_blocks > 0
            else None
        )
        # Unified transient scratch arena (256B-aligned uint8) shared across all strictly
        # serial main-stream kernels (Indexer full-scan, Indexer C1 rescore, Sparse MLA
        # pure-scratch plans, and native FP4 MoE transient buffers). Sized to the context-
        # independent O(1) upper bound so it never grows with KV prefix length.
        self.shared_scratch: torch.Tensor | None = None
        self._retired_scratch_refs: list[torch.Tensor] = []
        if is_cuda:
            init_scratch = self._initial_shared_scratch_bytes(cfg, max_batch_tokens)
            if init_scratch > 0:
                self.shared_scratch = torch.empty(
                    (_align_up(init_scratch, KV_PAGE_ALIGNMENT),),
                    dtype=torch.uint8,
                    device=device,
                )
        # Single shared page_table (MLA + Indexer) and engram_rows slabs sliced across all CUDA Graph buckets.
        self.graph_page_table: torch.Tensor | None = None
        self.graph_page_table_idx: torch.Tensor | None = None
        self.graph_engram_rows: torch.Tensor | None = None
        self._slot_pt_version: int = 0

        # 5b. Resident per-slot GPU page tables + pinned host mirrors (incrementally
        #     updated on SetPageTableOp / AcquireOp / ReleaseOp / TruncateOp so hot
        #     Decode / Verify / MTP steps never rebuild O(B * P) Python lists).
        self.max_pages_cap: int = max(
            64,
            (cfg.max_position_embeddings + cfg.page_tokens - 1) // cfg.page_tokens,
        )
        self.slot_page_table_mla = torch.full(
            (max_seqs, self.max_pages_cap), -1, dtype=torch.int32, device=device
        )
        self.slot_page_table_idx = torch.full(
            (max_seqs, self.max_pages_cap), -1, dtype=torch.int32, device=device
        )
        self.slot_page_counts = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
        self.slot_page_counts_idx = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
        self._pin_slot_pt_mla = torch.full(
            (max_seqs, self.max_pages_cap), -1, dtype=torch.int32, pin_memory=is_cuda
        )
        self._pin_slot_pt_idx = torch.full(
            (max_seqs, self.max_pages_cap), -1, dtype=torch.int32, pin_memory=is_cuda
        )
        self._pin_slot_pt_counts_mla = torch.zeros(
            (max_seqs,), dtype=torch.int32, pin_memory=is_cuda
        )
        self._pin_slot_pt_counts_idx = torch.zeros(
            (max_seqs,), dtype=torch.int32, pin_memory=is_cuda
        )
        self._slot_mla_len: list[int] = [0] * max_seqs
        self._slot_idx_len: list[int] = [0] * max_seqs
        self._slot_mla_eq_idx: list[bool] = [True] * max_seqs
        self._slot_eq_counts = [(0, 0)] * max_seqs

        # 6. Device-side buffers for Lookahead Decode, SpecDraft -> SpecVerify, and RNG.
        self.last_sampled_tokens = torch.zeros(max_seqs, dtype=torch.int32, device=device)
        self.draft_tokens = torch.zeros(
            (max_seqs, cfg.max_spec_tokens), dtype=torch.int32, device=device
        )
        self.draft_q_stats = torch.zeros(
            (max_seqs, 5, 3), dtype=torch.float32, device=device
        )
        self.draft_confidence_probs = torch.ones(
            (max_seqs, ops.DRAFT_BLOCK_SIZE), dtype=torch.float32, device=device
        )
        # Lazily allocated contiguous stochastic draft q_logits slab [max_seqs, 5, W].
        self.draft_q_logits: torch.Tensor | None = None
        self.rng_seed = torch.zeros(max_seqs, dtype=torch.int64, device=device)
        self.rng_counter = torch.zeros(max_seqs, dtype=torch.int64, device=device)
        # On-device post-Verify Device Plan cursor state for overlapped Verify(t) -> Draft(t+1).
        self.constraint_plan_state = torch.full(
            (max_seqs,), -1, dtype=torch.int64, device=device
        )
        self.constraint_plan_stack = torch.zeros(
            (max_seqs,), dtype=torch.int64, device=device
        )

        # Cached C2 device pointer tables + reusable scratch for batched reset & handoff.
        if is_cuda and self.c2_layer_ids:
            self._c2_lat_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_latent[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
            self._c2_gate_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_gate[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
            self._c2_pos_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_pos[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
            self._c2_slat_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_scratch_latent[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
            self._c2_sgate_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_scratch_gate[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
            self._c2_spos_ptrs_u64: torch.Tensor | None = torch.tensor(
                [self.c2_pending_scratch_pos[lid].data_ptr() for lid in self.c2_layer_ids],
                dtype=torch.int64,
                device=device,
            )
        else:
            self._c2_lat_ptrs_u64 = None
            self._c2_gate_ptrs_u64 = None
            self._c2_pos_ptrs_u64 = None
            self._c2_slat_ptrs_u64 = None
            self._c2_sgate_ptrs_u64 = None
            self._c2_spos_ptrs_u64 = None

        # Metadata and pack/unpack are separate launches. Distinct slots can
        # share a snapshot while their streams advance at different rates.
        self._handoff_layer_beg = torch.empty(
            (max_seqs, max(1, num_swa_layers)), dtype=torch.int32, device=device
        )
        self._handoff_layer_end = torch.empty(
            (max_seqs, max(1, num_swa_layers)), dtype=torch.int32, device=device
        )

        # 7. Attached Keel Master shared KV pools (populated via attach_pool / bind_*_pool).
        self.mla_latent_caches: dict[int, torch.Tensor] = {}
        self.index_k_caches: dict[int, torch.Tensor] = {}
        self.active_num_pages: int | None = None
        # Workspace-owned hierarchical Page-Envelopes per KV source layer:
        # layer_id -> (env_data [num_pages, 256] uint8, env_scales [num_pages, 2] f32, env_valid [num_pages] uint8).
        self.index_k_envelopes: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.swa_state_pool: torch.Tensor | None = None
        self.swa_state_slot_stride: int = 0
        self._handoff_check_stream: torch.cuda.Stream | None = None
        self._env_rebuild_stream: torch.cuda.Stream | None = None
        self._env_rebuild_pending_event: torch.cuda.Event | None = None
        self._handoff_batch_headers: torch.Tensor | None = None
        self._local_save_events: dict[int, torch.cuda.Event] = {}
        # Set True strictly inside lossless CUDA Graph precapture to inhibit all KV pool writes.
        self._precapture_readonly_kv: bool = False

    @staticmethod
    def _initial_shared_scratch_bytes(
        cfg: DeepSeekV41Config, max_batch_tokens: int
    ) -> int:
        """Compute O(1)-in-context worst-case Indexer scratch across all row counts."""
        max_cand = max(0, int(cfg.candidate_topk_blocks))
        # Split counts change discontinuously at integer divisions. Probe every
        # size through the last split dispatch, then key large-row buckets up to cap.
        cap = max(1, int(max_batch_tokens))
        probe_rows = sorted(
            {
                *range(1, min(cap, 330) + 1),
                *(min(r, cap) for r in (640, 2048, 8192, 16384, cap)),
            }
        )
        worst = 0
        for r in probe_rows:
            if max_cand > 0 and r < 128:
                worst = max(
                    worst,
                    ops.indexer_c1_rescore_workspace_bytes(r, max_cand),
                )
            worst = max(
                worst,
                ops.indexer_full_scan_workspace_bytes(r, 1048576, max_cand),
            )
        return worst

    @property
    def indexer_rescore_workspace(self) -> torch.Tensor | None:
        return self.shared_scratch

    def ensure_shared_scratch(self, min_bytes: int) -> torch.Tensor:
        """Return the unified 256B-aligned transient scratch arena, growing if needed."""
        req = _align_up(max(int(min_bytes), KV_PAGE_ALIGNMENT), KV_PAGE_ALIGNMENT)
        buf = self.shared_scratch
        if buf is not None and buf.device == self.device and buf.numel() >= req:
            return buf
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            cur = 0 if buf is None else buf.numel()
            raise RuntimeError(
                f"shared_scratch too small during CUDA Graph capture: need {req} B, have {cur} B"
            )
        with torch.inference_mode(False):
            new_buf = torch.empty((req,), dtype=torch.uint8, device=self.device)
        if buf is not None:
            # Keep replaced scratch alive until CUDA Graphs are explicitly cleared
            # so previously captured graphs baking buf.data_ptr() never UAF.
            self._retired_scratch_refs.append(buf)
        self.shared_scratch = new_buf
        return new_buf

    def clear_retired_scratch(self) -> None:
        """Release retired scratch buffers after all captured CUDA Graphs are cleared."""
        self._retired_scratch_refs.clear()

    def get_graph_page_table(
        self, req_cap: int, max_pages_cap: int
    ) -> torch.Tensor:
        """Return a sliced view from the single workspace-owned CUDA Graph MLA page_table."""
        rows_need = max(int(req_cap), self.max_seqs + 1)
        cols_need = max(1, int(max_pages_cap))
        tbl = self.graph_page_table
        if (
            tbl is None
            or tbl.device != self.device
            or tbl.shape[0] < rows_need
            or tbl.shape[1] < cols_need
        ):
            with torch.inference_mode(False):
                tbl = torch.full(
                    (rows_need, cols_need), -1, dtype=torch.int32, device=self.device
                )
            self.graph_page_table = tbl
        return tbl[:req_cap, :max_pages_cap]

    def get_graph_page_table_idx(
        self, req_cap: int, max_pages_cap: int
    ) -> torch.Tensor:
        """Return a sliced view from the single workspace-owned CUDA Graph Indexer page_table."""
        rows_need = max(int(req_cap), self.max_seqs + 1)
        cols_need = max(1, int(max_pages_cap))
        tbl = self.graph_page_table_idx
        if (
            tbl is None
            or tbl.device != self.device
            or tbl.shape[0] < rows_need
            or tbl.shape[1] < cols_need
        ):
            with torch.inference_mode(False):
                tbl = torch.full(
                    (rows_need, cols_need), -1, dtype=torch.int32, device=self.device
                )
            self.graph_page_table_idx = tbl
        return tbl[:req_cap, :max_pages_cap]

    def get_graph_engram_rows(
        self, num_layers: int, row_cap: int, flat_dim: int
    ) -> torch.Tensor:
        """Return a contiguous sliced view from the single workspace-owned Engram static buffer.

        All CUDA Graphs replay serially on the main stream, so sharing one pre-sized
        BF16 slab across all Decode and SpecVerify buckets avoids ~16 GiB of duplicated
        per-graph static Engram buffers at ``max_seqs=512`` while keeping fixed addresses.
        """
        n_layers = max(1, int(num_layers))
        r_cap = max(1, int(row_cap))
        f_dim = max(1, int(flat_dim))
        elems_out = n_layers * r_cap * f_dim
        rows_need = max(r_cap, int(self.max_batch_tokens), int(self.max_seqs))
        elems_need = n_layers * rows_need * f_dim
        buf = self.graph_engram_rows
        if buf is None or buf.device != self.device or buf.numel() < elems_need:
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                cur = 0 if buf is None else buf.numel()
                raise RuntimeError(
                    f"graph_engram_rows too small during CUDA Graph capture: "
                    f"need {elems_need} elems, have {cur}"
                )
            with torch.inference_mode(False):
                buf = torch.zeros((elems_need,), dtype=torch.bfloat16, device=self.device)
            self.graph_engram_rows = buf
        return buf[:elems_out].view(n_layers, r_cap, f_dim)

    def ensure_draft_q_logits(self, local_vocab_width: int) -> torch.Tensor:
        """Lazily allocate contiguous ``[max_seqs, 5, W]`` float32 draft q_logits slab."""
        w = int(local_vocab_width)
        buf = self.draft_q_logits
        if (
            buf is None
            or buf.device != self.device
            or buf.shape[0] != self.max_seqs
            or buf.shape[1] != ops.DRAFT_BLOCK_SIZE
            or buf.shape[2] != w
        ):
            with torch.inference_mode(False):
                buf = torch.zeros(
                    (self.max_seqs, ops.DRAFT_BLOCK_SIZE, w),
                    dtype=torch.float32,
                    device=self.device,
                )
            self.draft_q_logits = buf
        return buf

    def _grow_slot_page_tables(self, min_pages: int) -> None:
        new_cap = _align_up(max(min_pages, self.max_pages_cap * 2), 64)
        is_cuda = self.device.type == "cuda"
        with torch.inference_mode(False):
            new_mla = torch.full(
                (self.max_seqs, new_cap), -1, dtype=torch.int32, device=self.device
            )
            new_idx = torch.full(
                (self.max_seqs, new_cap), -1, dtype=torch.int32, device=self.device
            )
            new_mla[:, : self.max_pages_cap].copy_(self.slot_page_table_mla)
            new_idx[:, : self.max_pages_cap].copy_(self.slot_page_table_idx)
            new_pin_mla = torch.full(
                (self.max_seqs, new_cap), -1, dtype=torch.int32, pin_memory=is_cuda
            )
            new_pin_idx = torch.full(
                (self.max_seqs, new_cap), -1, dtype=torch.int32, pin_memory=is_cuda
            )
            new_pin_mla[:, : self.max_pages_cap].copy_(self._pin_slot_pt_mla)
            new_pin_idx[:, : self.max_pages_cap].copy_(self._pin_slot_pt_idx)
        self.slot_page_table_mla = new_mla
        self.slot_page_table_idx = new_idx
        self._pin_slot_pt_mla = new_pin_mla
        self._pin_slot_pt_idx = new_pin_idx
        self.max_pages_cap = new_cap
        self._slot_pt_version += 1

    def set_slot_pages(
        self,
        slot: int,
        kind_id: int,
        first_page: int,
        pages: list[int],
    ) -> None:
        """Incrementally update a slot's persistent GPU page table via async H2D."""
        if not pages or slot < 0 or slot >= self.max_seqs:
            return
        if kind_id not in (KIND_MLA_LATENT, KIND_INDEX_K):
            return
        if first_page < 0:
            raise ValueError("first_page must be nonnegative")
        check_page_ids(self, pages)
        _require_eager_mirror(self.slot_page_table_mla)
        end_page = first_page + len(pages)
        if end_page > self.max_pages_cap:
            self._grow_slot_page_tables(end_page)

        is_mla = kind_id == KIND_MLA_LATENT
        pin_tbl = self._pin_slot_pt_mla if is_mla else self._pin_slot_pt_idx
        dev_tbl = self.slot_page_table_mla if is_mla else self.slot_page_table_idx
        pin_cnt = self._pin_slot_pt_counts_mla if is_mla else self._pin_slot_pt_counts_idx
        dev_cnt = self.slot_page_counts if is_mla else self.slot_page_counts_idx
        lens_list = self._slot_mla_len if is_mla else self._slot_idx_len

        equality = _PageEquality(self)
        old = equality.before(slot, first_page, end_page)
        write_op = _get_native_kv_op("write_slot_pages_pinned")
        if write_op is not None:
            write_op(pin_tbl[slot], first_page, pages)
        else:
            pin_tbl[slot, first_page:end_page] = torch.tensor(pages, dtype=torch.int32)

        copy_host_mirror(
            dev_tbl[slot, first_page:end_page], pin_tbl[slot, first_page:end_page]
        )
        if end_page > lens_list[slot]:
            lens_list[slot] = end_page
            pin_cnt[slot] = end_page
            copy_host_mirror(dev_cnt[slot : slot + 1], pin_cnt[slot : slot + 1])

        equality.after(slot, first_page, end_page, old)
        if not is_mla and self.index_k_envelopes:
            self.invalidate_index_k_envelopes(pages=pages)

    def slots_have_identical_mla_idx(self, slots: list[int]) -> bool:
        eq = self._slot_mla_eq_idx
        for s in slots:
            if not eq[s]:
                return False
        return True

    def max_slot_pages(self, slots: list[int]) -> int:
        mla_lens = self._slot_mla_len
        idx_lens = self._slot_idx_len
        m = 0
        for s in slots:
            v = mla_lens[s]
            if v > m:
                m = v
            vi = idx_lens[s]
            if vi > m:
                m = vi
        return m

    @property
    def swa_valid_start(self) -> torch.Tensor:
        """Backward-compatible alias to early SWA group valid_begin."""
        return self.swa_early_valid_begin

    def _swa_range_pair(self, group: str) -> tuple[torch.Tensor, torch.Tensor]:
        if group == "early":
            return self.swa_early_valid_begin, self.swa_early_valid_end
        if group == "late":
            return self.swa_late_valid_begin, self.swa_late_valid_end
        if group == "draft":
            return self.swa_draft_valid_begin, self.swa_draft_valid_end
        raise ValueError(f"Unknown SWA group {group!r}; expected 'early', 'late', or 'draft'")

    def swa_valid_range_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(valid_begin, valid_end)`` tensors for the layer's SWA group."""
        if layer_id >= self.cfg.num_hidden_layers:
            return self.swa_draft_valid_begin, self.swa_draft_valid_end
        if layer_id < self._swa_early_cut_layer:
            return self.swa_early_valid_begin, self.swa_early_valid_end
        return self.swa_late_valid_begin, self.swa_late_valid_end

    def advance_swa_range(
        self, slot: int, group: str, first_pos: int, new_end: int
    ) -> None:
        """Advance slot's SWA valid range ``[valid_begin, valid_end)`` after writing ``[first_pos, new_end)``."""
        if new_end <= first_pos:
            return
        beg_t, end_t = self._swa_range_pair(group)
        if self.device.type == "cuda" and ops.has_native_op("advance_swa_ranges_batch"):
            slot_t = torch.tensor([slot], dtype=torch.int32, device=self.device)
            first_t = torch.tensor([first_pos], dtype=torch.int32, device=self.device)
            end_val_t = torch.tensor([new_end], dtype=torch.int32, device=self.device)
            ops.advance_swa_ranges_batch(
                slot_t, first_t, end_val_t, beg_t, end_t, self.cfg.sliding_window
            )
            return
        cur_beg = int(beg_t[slot].item())
        cur_end = int(end_t[slot].item())
        if cur_beg < cur_end and cur_end == first_pos:
            base_beg = cur_beg
        else:
            base_beg = first_pos
        clamped_beg = max(base_beg, new_end - self.cfg.sliding_window)
        beg_t[slot] = clamped_beg
        end_t[slot] = new_end

    def advance_swa_ranges_batch(
        self,
        req_slot_ids: torch.Tensor,
        first_positions: torch.Tensor,
        new_ends: torch.Tensor,
        groups: tuple[str, ...] = ("early", "late"),
        *,
        device_req_count: torch.Tensor | None = None,
        accepted_counts: torch.Tensor | None = None,
        rng_counter_src: torch.Tensor | None = None,
        last_tokens_src: torch.Tensor | None = None,
    ) -> None:
        """Batch-advance SWA valid ranges for 1..3 groups in one device kernel launch."""
        if not groups or req_slot_ids.numel() == 0:
            return
        pairs = [self._swa_range_pair(g) for g in groups]
        vb1, ve1 = pairs[0]
        vb2, ve2 = pairs[1] if len(pairs) > 1 else (None, None)
        vb3, ve3 = pairs[2] if len(pairs) > 2 else (None, None)
        ops.advance_swa_ranges_batch(
            req_slot_ids,
            first_positions,
            new_ends,
            vb1,
            ve1,
            self.cfg.sliding_window,
            device_req_count=device_req_count,
            valid_begin_2=vb2,
            valid_end_2=ve2,
            valid_begin_3=vb3,
            valid_end_3=ve3,
            accepted_counts=accepted_counts,
            rng_counter_src=rng_counter_src,
            rng_counter_dst=self.rng_counter if rng_counter_src is not None else None,
            last_tokens_src=last_tokens_src,
            last_tokens_dst=self.last_sampled_tokens if last_tokens_src is not None else None,
            verify_base=self._verify_base if accepted_counts is not None else None,
        )

    def clamp_swa_ranges_batch(
        self, limits: list[tuple[int, int] | tuple[int, int, int]], *, verify=False
    ) -> None:
        """Intersect each slot's ranges with the retained, committed ring interval."""
        if not limits:
            return
        if len(limits) == 1 and not verify:
            self.clamp_swa_ranges_end(*limits[0])
            return
        # Merge repeated slots before index_copy_ to avoid duplicate destinations.
        bounds: dict[int, tuple[int, int]] = {}
        for limit in limits:
            slot, end = limit[:2]
            if not 0 <= slot < self.max_seqs:
                raise IndexError("SWA slot out of range")
            written = limit[2] if len(limit) == 3 else end
            floor, ceiling = bounds.get(slot, (0, end))
            bounds[slot] = max(floor, written - self.swa_ring_cap), min(ceiling, end)
        host = torch.tensor(
            [(slot, *interval) for slot, interval in bounds.items()],
            dtype=torch.int32, device="cpu",
        )
        limits_dev = torch.empty(
            (3, len(bounds)), dtype=torch.int32, device=self.device
        )
        copy_host_mirror(limits_dev, host.T)
        slots = limits_dev[0].long()
        ranges = self._swa_ranges.index_select(1, slots)
        if verify:
            base = self._verify_base.index_select(1, slots)
            end = limits_dev[2]
            recover = (base >= 0) & (ranges[1::2] > end)
            start = torch.maximum(base, end - self.cfg.sliding_window)
            ranges[::2] = torch.where(recover, start, ranges[::2])
        ranges.clamp_(min=limits_dev[1], max=limits_dev[2])
        self._swa_ranges.index_copy_(1, slots, ranges)

    def clamp_swa_ranges_end(
        self, slot: int, max_end: int, max_written_pos: int | None = None
    ) -> None:
        """Discard overwritten rows even when the committed cut moves backwards."""
        if not 0 <= slot < self.max_seqs:
            raise IndexError("SWA slot out of range")
        written = max_end if max_written_pos is None else max_written_pos
        floor = max(0, written - self.swa_ring_cap)
        self._swa_ranges[:, slot : slot + 1].clamp_(min=floor, max=max_end)

    def _materialize_engram_lookback_host(self, slot: int) -> None:
        """Complete a deferred handoff lookback D2H into the host mirror row in-place."""
        ev = self._engram_lookback_pending_d2h.get(slot)
        if ev is None:
            return
        if not ev.query():
            ev.synchronize()
        del self._engram_lookback_pending_d2h[slot]
        cur_lb = list.__getitem__(self._engram_lookback_host, slot)
        pin_row = self._pin_handoff_lb[slot]
        for i in range(self.lookback_depth):
            cur_lb[i] = int(pin_row[i])

    def update_engram_lookback(self, slot: int, new_tokens: list[int]) -> None:
        """Update slot's Engram lookback window in-place on host (zero list alloc / D2H sync)."""
        depth = self.lookback_depth
        n_new = len(new_tokens)
        if n_new == 0 or depth <= 0:
            return
        if slot in self._engram_lookback_pending_d2h:
            if n_new >= depth:
                self._engram_lookback_pending_d2h.pop(slot, None)
            else:
                self._materialize_engram_lookback_host(slot)
        cur = list.__getitem__(self._engram_lookback_host, slot)
        if depth == 3:
            if n_new == 1:
                cur[0], cur[1], cur[2] = cur[1], cur[2], int(new_tokens[0])
            elif n_new == 2:
                cur[0], cur[1], cur[2] = cur[2], int(new_tokens[0]), int(new_tokens[1])
            else:
                cur[0] = int(new_tokens[-3])
                cur[1] = int(new_tokens[-2])
                cur[2] = int(new_tokens[-1])
        elif n_new >= depth:
            start = n_new - depth
            for i in range(depth):
                cur[i] = int(new_tokens[start + i])
        else:
            shift = depth - n_new
            for i in range(shift):
                cur[i] = cur[i + n_new]
            for i in range(n_new):
                cur[shift + i] = int(new_tokens[i])
        if self.device.type != "cuda":
            for i in range(depth):
                self.engram_lookback[slot, i] = cur[i]
        else:
            self._engram_lookback_dirty.add(slot)

    def flush_engram_lookback(self, slot: int | None = None) -> None:
        """Flush shadow host Engram lookback entries to the device tensor."""
        if not self._engram_lookback_dirty:
            return
        if slot is not None:
            if slot in self._engram_lookback_dirty:
                self._pin_engram_lb_np[slot] = self._engram_lookback_host[slot]
                copy_host_mirror(self.engram_lookback[slot], self._pin_engram_lb[slot])
                self._engram_lookback_dirty.discard(slot)
            return
        dirty_slots = sorted(self._engram_lookback_dirty)
        n_dirty = len(dirty_slots)
        if n_dirty == 1:
            s0 = dirty_slots[0]
            self._pin_engram_lb_np[s0] = self._engram_lookback_host[s0]
            copy_host_mirror(self.engram_lookback[s0], self._pin_engram_lb[s0])
        elif dirty_slots[-1] - dirty_slots[0] + 1 == n_dirty:
            lo = dirty_slots[0]
            hi = dirty_slots[-1] + 1
            self._pin_engram_lb_np[lo:hi] = self._engram_lookback_host[lo:hi]
            copy_host_mirror(self.engram_lookback[lo:hi], self._pin_engram_lb[lo:hi])
        elif (
            self.device.type == "cuda"
            and self._dev_engram_lb_idx is not None
            and self._dev_engram_lb_vals is not None
        ):
            self._pin_engram_lb_idx_np[:n_dirty] = dirty_slots
            self._pin_engram_lb_vals_np[:n_dirty] = [
                self._engram_lookback_host[s] for s in dirty_slots
            ]
            idx_dev = self._dev_engram_lb_idx[:n_dirty]
            vals_dev = self._dev_engram_lb_vals[:n_dirty]
            copy_host_mirror(idx_dev, self._pin_engram_lb_idx[:n_dirty])
            copy_host_mirror(vals_dev, self._pin_engram_lb_vals[:n_dirty])
            self.engram_lookback.index_copy_(0, idx_dev, vals_dev)
        else:
            for s in dirty_slots:
                self._pin_engram_lb_np[s] = self._engram_lookback_host[s]
                copy_host_mirror(self.engram_lookback[s], self._pin_engram_lb[s])
        self._engram_lookback_dirty.clear()

    def snapshot_slots_for_capture(self, slots: list[int]) -> dict[str, Any]:
        """Snapshot mutable per-slot metadata so CUDA Graph warmup is side-effect free."""
        uniq = sorted({int(s) for s in slots if 0 <= int(s) < self.max_seqs})
        idx = torch.tensor(uniq, dtype=torch.long, device=self.device)
        c2_snap = {
            lid: (
                self.c2_pending_latent[lid].index_select(0, idx).clone(),
                self.c2_pending_gate[lid].index_select(0, idx).clone(),
                self.c2_pending_pos[lid].index_select(0, idx).clone(),
            )
            for lid in self.c2_layer_ids
        }
        return {
            "idx": idx,
            "early_beg": self.swa_early_valid_begin.index_select(0, idx).clone(),
            "early_end": self.swa_early_valid_end.index_select(0, idx).clone(),
            "late_beg": self.swa_late_valid_begin.index_select(0, idx).clone(),
            "late_end": self.swa_late_valid_end.index_select(0, idx).clone(),
            "draft_beg": self.swa_draft_valid_begin.index_select(0, idx).clone(),
            "draft_end": self.swa_draft_valid_end.index_select(0, idx).clone(),
            "rng_counter": self.rng_counter.index_select(0, idx).clone(),
            "last_sampled": self.last_sampled_tokens.index_select(0, idx).clone(),
            "draft_confidence_probs": self.draft_confidence_probs.index_select(0, idx).clone(),
            "constraint_plan_state": self.constraint_plan_state.index_select(0, idx).clone(),
            "constraint_plan_stack": self.constraint_plan_stack.index_select(0, idx).clone(),
            "c2": c2_snap,
        }

    def restore_slots_from_capture(self, snap: dict[str, Any]) -> None:
        """Restore per-slot mutable metadata captured by ``snapshot_slots_for_capture``."""
        idx = snap["idx"]
        if idx.numel() == 0:
            return
        self.swa_early_valid_begin.index_copy_(0, idx, snap["early_beg"])
        self.swa_early_valid_end.index_copy_(0, idx, snap["early_end"])
        self.swa_late_valid_begin.index_copy_(0, idx, snap["late_beg"])
        self.swa_late_valid_end.index_copy_(0, idx, snap["late_end"])
        self.swa_draft_valid_begin.index_copy_(0, idx, snap["draft_beg"])
        self.swa_draft_valid_end.index_copy_(0, idx, snap["draft_end"])
        self.rng_counter.index_copy_(0, idx, snap["rng_counter"])
        self.last_sampled_tokens.index_copy_(0, idx, snap["last_sampled"])
        if "draft_confidence_probs" in snap:
            self.draft_confidence_probs.index_copy_(0, idx, snap["draft_confidence_probs"])
        if "constraint_plan_state" in snap:
            self.constraint_plan_state.index_copy_(0, idx, snap["constraint_plan_state"])
            self.constraint_plan_stack.index_copy_(0, idx, snap["constraint_plan_stack"])
        for lid, (lat, gate, pos) in snap["c2"].items():
            self.c2_pending_latent[lid].index_copy_(0, idx, lat)
            self.c2_pending_gate[lid].index_copy_(0, idx, gate)
            self.c2_pending_pos[lid].index_copy_(0, idx, pos)

    def clear_swa_range(self, slot: int, group: str) -> None:
        """Clear slot's SWA valid history range for ``group`` (or ``'all'``)."""
        if group == "all":
            for g in ("early", "late", "draft"):
                beg_t, end_t = self._swa_range_pair(g)
                beg_t[slot] = 0
                end_t[slot] = 0
            return
        beg_t, end_t = self._swa_range_pair(group)
        beg_t[slot] = 0
        end_t[slot] = 0

    def _reset_device_slots(
        self, reset_op, slots, valid_start, init_rng_seeds, reset_page_tables
    ) -> None:
        # Separate releases can be queued before the first reset kernel
        # reads its inputs. Give every launch its own stream-owned device
        # storage and transfer through the event-fenced pinned mirror ring.
        n_slots = len(slots)
        slot_ids = torch.empty((n_slots,), dtype=torch.int32, device=self.device)
        copy_host_mirror(slot_ids, torch.tensor(slots, dtype=torch.int32, device="cpu"))
        seeds_dev = None
        if init_rng_seeds is not None:
            seeds_dev = torch.empty((n_slots,), dtype=torch.int64, device=self.device)
            copy_host_mirror(
                seeds_dev,
                torch.tensor(init_rng_seeds, dtype=torch.int64, device="cpu"),
            )

        from .step_context import _gather_op_arg_names

        native_confidence = "ws_confidence_probs" in _gather_op_arg_names(reset_op)
        reset_op(
            slot_ids,
            int(valid_start),
            self.swa_early_valid_begin,
            self.swa_early_valid_end,
            self.swa_late_valid_begin,
            self.swa_late_valid_end,
            self.swa_draft_valid_begin,
            self.swa_draft_valid_end,
            self.engram_lookback,
            self.last_sampled_tokens,
            self.draft_tokens,
            self.draft_q_stats,
            self.rng_seed,
            self.rng_counter,
            seeds_dev,
            self._c2_lat_ptrs_u64,
            self._c2_gate_ptrs_u64,
            self._c2_pos_ptrs_u64,
            self._c2_slat_ptrs_u64,
            self._c2_sgate_ptrs_u64,
            self._c2_spos_ptrs_u64,
            int(self.cfg.head_dim),
            self.slot_page_table_mla,
            self.slot_page_table_idx,
            self.slot_page_counts,
            self.slot_page_counts_idx,
            bool(reset_page_tables),
            *((self.draft_confidence_probs,) if native_confidence else ()),
        )
        slot_ids_long = slot_ids.long()
        if not native_confidence:
            self.draft_confidence_probs.index_fill_(0, slot_ids_long, 1.0)
        self.constraint_plan_state.index_fill_(0, slot_ids_long, -1)
        self.constraint_plan_stack.index_fill_(0, slot_ids_long, 0)

    def reset_slots_batch(
        self,
        slots: list[int],
        *,
        valid_start: int = 0,
        init_rng_seeds: list[int] | None = None,
        reset_page_tables: bool = True,
    ) -> None:
        """Reset N slots in one fused CUDA kernel launch (with CPU fallback)."""
        if init_rng_seeds is not None and len(init_rng_seeds) != len(slots):
            raise ValueError("expected one RNG seed per reset slot")
        if len(set(slots)) != len(slots) or any(not 0 <= s < self.max_seqs for s in slots):
            raise ValueError("invalid or duplicate reset slot")
        if not 0 <= valid_start < 2**31:
            raise ValueError("invalid reset position")
        if init_rng_seeds is not None and any(
            not -(2**63) <= seed < 2**63 for seed in init_rng_seeds
        ):
            raise ValueError("expected signed 64-bit RNG seeds")
        if not slots:
            return
        depth = self.lookback_depth
        freed_idx_pages: list[int] = []
        track_env = bool(reset_page_tables and self.index_k_envelopes)
        for s in slots:
            self._engram_lookback_pending_d2h.pop(s, None)
            cur_lb = list.__getitem__(self._engram_lookback_host, s)
            for i in range(depth):
                cur_lb[i] = -1
            self._engram_lookback_dirty.discard(s)
            if reset_page_tables:
                old_m = self._slot_mla_len[s]
                old_i = self._slot_idx_len[s]
                if old_m > 0:
                    self._pin_slot_pt_mla[s, :old_m].fill_(-1)
                    self._slot_mla_len[s] = 0
                    self._pin_slot_pt_counts_mla[s] = 0
                if old_i > 0:
                    if track_env:
                        freed_idx_pages.extend(
                            int(p) for p in self._pin_slot_pt_idx[s, :old_i].tolist() if int(p) >= 0
                        )
                    self._pin_slot_pt_idx[s, :old_i].fill_(-1)
                    self._slot_idx_len[s] = 0
                    self._pin_slot_pt_counts_idx[s] = 0
                self._slot_mla_eq_idx[s] = True
                self._slot_eq_counts[s] = (0, 0)
        if freed_idx_pages:
            self.invalidate_index_k_envelopes(pages=freed_idx_pages)

        reset_op = _get_native_kv_op("reset_slots_batch") if self.device.type == "cuda" else None
        if reset_op is not None:
            self._reset_device_slots(
                reset_op, slots, valid_start, init_rng_seeds, reset_page_tables
            )
            return

        for idx, slot in enumerate(slots):
            for beg_t, end_t in (
                (self.swa_early_valid_begin, self.swa_early_valid_end),
                (self.swa_late_valid_begin, self.swa_late_valid_end),
                (self.swa_draft_valid_begin, self.swa_draft_valid_end),
            ):
                beg_t[slot] = valid_start
                end_t[slot] = valid_start
            self.engram_lookback[slot].fill_(-1)
            self.last_sampled_tokens[slot] = 0
            self.draft_tokens[slot].zero_()
            self.draft_q_stats[slot].zero_()
            self.draft_confidence_probs[slot].fill_(1.0)
            self.rng_seed[slot] = int(init_rng_seeds[idx]) if init_rng_seeds is not None else 0
            self.rng_counter[slot] = 0
            self.constraint_plan_state[slot] = -1
            self.constraint_plan_stack[slot] = 0
            for lid in self.c2_layer_ids:
                self.c2_pending_latent[lid][slot].zero_()
                self.c2_pending_gate[lid][slot].zero_()
                self.c2_pending_pos[lid][slot] = -1
                self.c2_pending_scratch_latent[lid][slot].zero_()
                self.c2_pending_scratch_gate[lid][slot].zero_()
                self.c2_pending_scratch_pos[lid][slot] = -1
            if reset_page_tables:
                self.slot_page_counts[slot] = 0
                self.slot_page_counts_idx[slot] = 0
                self.slot_page_table_mla[slot].fill_(-1)
                self.slot_page_table_idx[slot].fill_(-1)

    def reset_slot(
        self,
        slot: int,
        *,
        valid_start: int = 0,
        init_rng_seed: int | None = None,
        reset_page_tables: bool = True,
    ) -> None:
        self.reset_slots_batch(
            [slot],
            valid_start=valid_start,
            init_rng_seeds=[init_rng_seed] if init_rng_seed is not None else None,
            reset_page_tables=reset_page_tables,
        )

    def _lookback_row(self, prev_tokens: tuple[int, ...]) -> list[int]:
        """Keep the most recent token at the right edge of the Engram window."""
        depth = self.lookback_depth
        tail = [int(t) for t in prev_tokens if t >= 0][-depth:] if depth else []
        return [-1] * (depth - len(tail)) + tail

    def _restore_lookback(self, slot: int, row: list[int]) -> None:
        self._engram_lookback_pending_d2h.pop(slot, None)
        self._engram_lookback_host[slot] = row
        self._pin_engram_lb_np[slot] = row
        copy_host_mirror(self.engram_lookback[slot], self._pin_engram_lb[slot])
        self._engram_lookback_dirty.discard(slot)

    def truncate_slot(
        self,
        slot: int,
        position: int,
        prev_tokens: tuple[int, ...] = (),
    ) -> None:
        """Roll back or reposition a slot's SWA / C2 / Engram lookback state.

        - On **in-place rollback** of an already-live slot whose circular SWA ring
          still physically retains valid entries (``cur_beg < cur_end`` and
          ``cur_beg < position <= cur_end``), preserve the intact ring suffix
          ``[max(cur_beg, cur_end - swa_ring_cap, position - sliding_window), position)``
          with zero D2H syncs.
        - On **cold / evicted / prefix-cache / out-of-ring** truncate, reset the SWA
          valid range cleanly to the empty interval ``[position, position)``.
        """
        pos = int(position)
        win = int(self.cfg.sliding_window)
        ring_cap = int(self.swa_ring_cap)
        for beg_t, end_t in (
            (self.swa_early_valid_begin, self.swa_early_valid_end),
            (self.swa_late_valid_begin, self.swa_late_valid_end),
            (self.swa_draft_valid_begin, self.swa_draft_valid_end),
        ):
            cur_beg = beg_t[slot : slot + 1]
            cur_end = end_t[slot : slot + 1]
            live_hit = (cur_beg < cur_end) & (cur_beg < pos) & (pos <= cur_end)
            ring_floor = cur_end - ring_cap
            preserved_beg = torch.maximum(cur_beg, ring_floor).clamp(
                min=max(0, pos - win), max=pos
            )
            pos_t = torch.full_like(cur_beg, pos)
            beg_t[slot : slot + 1] = torch.where(live_hit, preserved_beg, pos_t)
            end_t[slot : slot + 1] = pos_t
        for lid in self.c2_layer_ids:
            # Clear pending C2 state unless rolling back leaves an exact intact
            # unpaired even token at `pos - 1` (only possible if `c2_pending_pos == pos - 1`).
            cur_p = self.c2_pending_pos[lid][slot : slot + 1]
            keep_pending = (pos > 0) & (cur_p == (pos - 1))
            neg_one = torch.full_like(cur_p, -1)
            self.c2_pending_pos[lid][slot : slot + 1] = torch.where(
                keep_pending, cur_p, neg_one
            )
            self.c2_pending_scratch_pos[lid][slot] = -1
        self._restore_lookback(slot, self._lookback_row(prev_tokens))

    @staticmethod
    def _view_2d_pages(
        raw_part: torch.Tensor,
        page_bytes: int,
    ) -> torch.Tensor:
        if raw_part.ndim != 2 or raw_part.shape[1] < page_bytes:
            raise ValueError(
                f"Expected part tensor [N, >= {page_bytes}], got {tuple(raw_part.shape)}"
            )
        if raw_part.shape[1] == page_bytes:
            return raw_part
        return raw_part[:, :page_bytes]

    @staticmethod
    def _view_3d_blocks(
        raw_part: torch.Tensor,
        rows_per_page: int,
        row_bytes: int,
    ) -> torch.Tensor:
        usable_bytes = rows_per_page * row_bytes
        if raw_part.ndim != 2 or raw_part.shape[1] < usable_bytes:
            raise ValueError(
                f"Expected part tensor [N, >= {usable_bytes}], got {tuple(raw_part.shape)}"
            )
        num_blocks = raw_part.shape[0]
        block_stride = raw_part.stride(0)
        byte_stride = raw_part.stride(1)
        if byte_stride == 1 and block_stride == usable_bytes:
            return raw_part.view(num_blocks, rows_per_page, row_bytes)
        return torch.as_strided(
            raw_part,
            size=(num_blocks, rows_per_page, row_bytes),
            stride=(block_stride, row_bytes * byte_stride, byte_stride),
            storage_offset=raw_part.storage_offset(),
        )

    def bind_mla_latent_pool(self, part_views: list[torch.Tensor]) -> None:
        """Bind Master's LayerMajor planar NVFP4 KV pool tensors as 2D pages."""
        if len(part_views) != len(self.cfg.kv_source_layer_ids):
            raise ValueError(
                f"Expected {len(self.cfg.kv_source_layer_ids)} mla_latent parts, "
                f"got {len(part_views)}"
            )
        caches = {}
        for layer_id, raw_part in zip(
            self.cfg.kv_source_layer_ids, part_views, strict=True
        ):
            cr = self.cfg.layer_compress_ratio(layer_id)
            rows_per_page = self.cfg.page_tokens // cr
            caches[layer_id] = self._view_2d_pages(
                raw_part, rows_per_page * self.cfg.mla_bytes_per_token
            )

        self.mla_latent_caches = caches

    def mla_latent_page_stride_bytes(self, layer_id: int) -> int:
        """Return physical byte stride between consecutive pages for a KV source layer."""
        return int(self.mla_latent_caches[layer_id].stride(0))

    def bind_index_k_pool(self, part_views: list[torch.Tensor]) -> None:
        """Bind Master's LayerMajor MXFP4 Indexer K pool tensors to KV source layers."""
        if len(part_views) != len(self.cfg.kv_source_layer_ids):
            raise ValueError(
                f"Expected {len(self.cfg.kv_source_layer_ids)} index_k parts, "
                f"got {len(part_views)}"
            )
        caches = {}
        for layer_id, raw_part in zip(
            self.cfg.kv_source_layer_ids, part_views, strict=True
        ):
            cr = self.cfg.layer_compress_ratio(layer_id)
            rows_per_page = self.cfg.page_tokens // cr
            caches[layer_id] = self._view_3d_blocks(
                raw_part, rows_per_page, self.cfg.index_k_bytes_per_token
            )
        env_mode = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE", "off").strip().lower()
        old = self.index_k_caches, self.index_k_envelopes
        self.index_k_caches, self.index_k_envelopes = caches, {}
        try:
            if env_mode in ("strict", "topm", "1", "2", "on", "true"):
                for layer_id in self.cfg.kv_source_layer_ids:
                    self.ensure_index_k_envelope(layer_id)
        except BaseException:
            self.index_k_caches, self.index_k_envelopes = old
            raise

    def ensure_index_k_envelope(
        self, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Lazily allocate workspace-owned Page-Envelope buffers for ``layer_id``."""
        cache = self.index_k_caches.get(layer_id)
        if cache is None:
            return None
        num_pages = int(cache.shape[0])
        existing = self.index_k_envelopes.get(layer_id)
        if (
            existing is not None
            and existing[2].shape[0] == num_pages
            and existing[2].device == cache.device
        ):
            return existing
        if cache.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        with torch.inference_mode(False):
            env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=cache.device)
            env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=cache.device)
            env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=cache.device)
        triple = (env_data, env_scales, env_valid)
        self.index_k_envelopes[layer_id] = triple
        return triple

    def _ensure_env_rebuild_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._env_rebuild_stream is None or self._env_rebuild_stream.device != device:
            self._env_rebuild_stream = torch.cuda.Stream(device=device)
        return self._env_rebuild_stream

    def wait_pending_envelope_rebuild(
        self, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Order subsequent stream work after any in-flight async envelope rebuild."""
        ev = self._env_rebuild_pending_event
        if ev is None or self.device.type != "cuda":
            return
        if torch.cuda.is_current_stream_capturing():
            return
        target = stream if stream is not None else torch.cuda.current_stream(self.device)
        target.wait_event(ev)
        self._env_rebuild_pending_event = None

    def invalidate_index_k_envelopes(
        self,
        *,
        layer_id: int | None = None,
        pages: list[int] | torch.Tensor | None = None,
    ) -> None:
        """Mark page envelopes invalid (`env_valid = 0`) so unbuilt/restored pages are never pruned."""
        if not self.index_k_envelopes:
            return
        self.wait_pending_envelope_rebuild()
        targets = (
            [layer_id]
            if layer_id is not None
            else list(self.index_k_envelopes.keys())
        )
        valid_triples = [
            self.index_k_envelopes[lid]
            for lid in targets
            if lid in self.index_k_envelopes
        ]
        if not valid_triples:
            return
        if pages is None:
            for _, _, env_valid in valid_triples:
                env_valid.zero_()
            return
        dev = valid_triples[0][2].device
        min_pages = min(int(t[2].shape[0]) for t in valid_triples)
        if isinstance(pages, torch.Tensor):
            if pages.numel() == 0:
                return
            idx = pages.to(device=dev, dtype=torch.long)
            valid_mask = (idx >= 0) & (idx < min_pages)
            if not valid_mask.any():
                return
            idx = idx[valid_mask]
            for _, _, env_valid in valid_triples:
                env_valid.index_fill_(0, idx, 0)
            return
        valid_ids = list(dict.fromkeys(int(p) for p in pages if 0 <= int(p) < min_pages))
        if not valid_ids:
            return
        if len(valid_ids) == 1:
            p0 = valid_ids[0]
            for _, _, env_valid in valid_triples:
                env_valid[p0] = 0
            return
        idx = torch.empty((len(valid_ids),), dtype=torch.long, device=dev)
        copy_host_mirror(idx, torch.tensor(valid_ids, dtype=torch.long, device="cpu"))
        for _, _, env_valid in valid_triples:
            env_valid.index_fill_(0, idx, 0)

    def rebuild_index_k_envelopes_async(
        self,
        page_ids: list[int] | tuple[int, ...] | torch.Tensor,
        *,
        only_invalid: bool = True,
    ) -> None:
        """Asynchronously rebuild page envelopes on a helper stream with event sync."""
        if not self.index_k_envelopes or self.device.type != "cuda":
            return
        if torch.cuda.is_current_stream_capturing():
            return
        unique_ids: list[int] | None = None
        if isinstance(page_ids, torch.Tensor):
            if page_ids.numel() == 0:
                return
            if page_ids.dtype != torch.int32:
                self._check_page_tensor(page_ids)
        else:
            unique_ids = list(dict.fromkeys(int(p) for p in page_ids))
            if not unique_ids:
                return
            self._check_envelope_pages(unique_ids)
        main_stream = torch.cuda.current_stream(self.device)
        rebuild_stream = self._ensure_env_rebuild_stream(self.device)
        ev_in = torch.cuda.Event()
        ev_in.record(main_stream)
        rebuild_stream.wait_event(ev_in)
        with torch.cuda.stream(rebuild_stream):
            if isinstance(page_ids, torch.Tensor):
                pids = page_ids.to(
                    device=self.device, dtype=torch.int32, non_blocking=True
                ).contiguous()
            else:
                assert unique_ids is not None
                pids = torch.empty((len(unique_ids),), dtype=torch.int32, device=self.device)
                copy_host_mirror(pids, torch.tensor(unique_ids, dtype=torch.int32, device="cpu"))
            pids.record_stream(rebuild_stream)
            if unique_ids is None:
                self.rebuild_index_k_envelopes(page_ids=pids, only_invalid=only_invalid)
            else:
                self._rebuild_envelopes(None, pids, only_invalid)
            ev_done = torch.cuda.Event()
            ev_done.record(rebuild_stream)
            self._env_rebuild_pending_event = ev_done

    def _check_envelope_pages(self, pages: list[int]) -> None:
        # Validate host restore IDs before H2D so the helper stream need
        # not synchronize with the entire preceding decode for a scalar.
        check_page_ids(self, pages)
        if pages and self.index_k_caches and max(pages) >= min(
            len(cache) for cache in self.index_k_caches.values()
        ):
            raise ValueError("page outside active KV extent")

    def rebuild_index_k_envelopes(
        self,
        *,
        layer_id: int | None = None,
        page_ids: torch.Tensor | None = None,
        only_invalid: bool = True,
    ) -> None:
        """Rebuild Page-Envelopes directly from attached ``index_k_caches`` (e.g. after handoff/restore)."""
        if page_ids is not None:
            self._check_page_tensor(page_ids)
        self._rebuild_envelopes(layer_id, page_ids, only_invalid)

    def _check_page_tensor(self, page_ids):
        if page_ids.dtype not in (torch.int32, torch.int64) or page_ids.ndim != 1:
            raise ValueError("expected a vector of integer page IDs")
        limit = self.active_num_pages
        if self.index_k_caches and limit is None:
            limit = min(len(cache) for cache in self.index_k_caches.values())
        invalid = page_ids < 0
        if limit is not None:
            invalid |= page_ids >= limit
        if page_ids.dtype == torch.int64:
            invalid |= page_ids >= 2**31
        if invalid.any().item():
            raise ValueError("page outside active KV extent")

    def _rebuild_envelopes(self, layer_id, page_ids, only_invalid):
        active = self.active_num_pages
        rebuild_op = _get_native_kv_op("indexer_rebuild_page_envelopes")
        if rebuild_op is None:
            return
        targets = (
            [layer_id]
            if layer_id is not None
            else list(self.cfg.kv_source_layer_ids)
        )
        for lid in targets:
            cache = self.index_k_caches.get(lid)
            if cache is None or not cache.is_cuda:
                continue
            triple = self.ensure_index_k_envelope(lid)
            if triple is None:
                continue
            env_data, env_scales, env_valid = triple
            cr = self.cfg.layer_compress_ratio(lid)
            rows_per_page = self.cfg.page_tokens // cr
            rebuild_op(
                cache[:active],
                rows_per_page,
                env_data[:active],
                env_scales[:active],
                env_valid[:active],
                page_ids,
                bool(only_invalid),
            )

    def bind_swa_state_pool(
        self, pool_tensor: torch.Tensor, slot_stride: int | None = None
    ) -> None:
        """Bind Master's Handoff/Boundary SWA state snapshot pool."""
        self.swa_state_pool = pool_tensor
        self._local_save_events.clear()
        if pool_tensor.ndim == 2:
            self.swa_state_slot_stride = pool_tensor.shape[1]
        else:
            if slot_stride is None:
                raise ValueError("slot_stride is required for 1D swa_state_pool")
            self.swa_state_slot_stride = slot_stride

    def attach_pool(self, kind_id: int, part_views: list[torch.Tensor]) -> None:
        """Attach a Keel Master KV pool by kind ID."""
        if kind_id == KIND_MLA_LATENT:
            self.bind_mla_latent_pool(part_views)
        elif kind_id == KIND_INDEX_K:
            self.bind_index_k_pool(part_views)
        elif kind_id == KIND_SWA_STATE:
            if not part_views:
                raise ValueError("swa_state pool requires at least one part tensor")
            self.bind_swa_state_pool(part_views[0])
        else:
            raise ValueError(f"Unsupported KV kind_id={kind_id}")

    def detach_pool(self, kind_id: int) -> None:
        """Detach a Keel Master KV pool by kind ID."""
        if kind_id == KIND_MLA_LATENT:
            self.mla_latent_caches.clear()
        elif kind_id == KIND_INDEX_K:
            self.index_k_caches.clear()
            self.index_k_envelopes.clear()
        elif kind_id == KIND_SWA_STATE:
            self.swa_state_pool = None
            self.swa_state_slot_stride = 0
            self._local_save_events.clear()
        else:
            raise ValueError(f"Unsupported KV kind_id={kind_id}")

    def has_snapshot_slot(self, slot: int) -> bool:
        if self.swa_state_pool is None:
            return False
        stride = self.swa_state_slot_stride
        return (
            stride >= self.snapshot_layout.total_bytes
            and 0 <= slot < self.swa_state_pool.numel() // stride
        )

    def _state_slot_slice(self, state_slot: int) -> torch.Tensor:
        if self.swa_state_pool is None:
            raise RuntimeError("swa_state pool is not attached")
        if not self.has_snapshot_slot(state_slot):
            raise ValueError("snapshot slot outside the attached pool")
        total = self.snapshot_layout.total_bytes
        if self.swa_state_pool.ndim == 2:
            return self.swa_state_pool[state_slot, :total]
        base = state_slot * self.swa_state_slot_stride
        return self.swa_state_pool[base : base + total]

    def _ensure_handoff_check_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._handoff_check_stream is None or self._handoff_check_stream.device != device:
            self._handoff_check_stream = torch.cuda.Stream(device=device)
        return self._handoff_check_stream

    def _record_local_save_event(self, state_slot: int, device: torch.device) -> None:
        ev = self._local_save_events.get(state_slot)
        if ev is None:
            ev = torch.cuda.Event(enable_timing=False)
            self._local_save_events[state_slot] = ev
        ev.record(torch.cuda.current_stream(device))

    def _wait_local_save_event(
        self, check_stream: torch.cuda.Stream, state_slot: int
    ) -> None:
        ev = self._local_save_events.get(state_slot)
        if ev is None:
            return
        if ev.query():
            self._local_save_events.pop(state_slot, None)
        else:
            check_stream.wait_event(ev)

    def _validate_snapshot_header_bytes(
        self,
        hdr: bytes | memoryview,
        position: int,
        *,
        require_full_window: bool = False,
        check_draft: bool | None = None,
    ) -> bool:
        pos, eb, ee, lb, le, db, de, _, depth, reserved = struct.unpack(
            _STATE_HEADER_FMT, hdr
        )
        if pos != position or depth != self.lookback_depth or reserved != 0:
            return False
        cap = self.snapshot_layout.swa_ring_cap
        needed = max(0, position - cap)

        def _valid_group(beg: int, end: int) -> bool:
            if beg > end or end > position or (end - beg) > cap:
                return False
            if beg == end:
                if require_full_window and position > 0:
                    return False
                return True
            if end != position:
                return False
            if require_full_window and beg > needed:
                return False
            return True

        if not _valid_group(eb, ee):
            return False
        if self._swa_early_cut_layer < self.cfg.num_hidden_layers and not _valid_group(
            lb, le
        ):
            return False
        has_draft = (
            bool(check_draft)
            if check_draft is not None
            else (self.snapshot_layout.num_swa_layers > self.cfg.num_hidden_layers)
        )
        if has_draft and not _valid_group(db, de):
            return False
        return True

    def snapshot_covers(
        self,
        state_slot: int,
        position: int,
        *,
        require_full_window: bool = False,
        check_draft: bool | None = None,
        host_slot: memoryview | None = None,
        check_pending: bool = True,
    ) -> bool:
        """Validate the snapshot header at exact ``position`` and all declared SWA groups.

        Accepts short genuine intervals ending at ``position`` as well as explicitly
        empty intervals (``begin == end <= position``) unless ``require_full_window=True``.
        Rejects position mismatches, unknown lookback depth, non-zero reserved bits,
        inverted/corrupt intervals, intervals exceeding ``swa_ring_cap``, or non-empty
        intervals that do not end at ``position``.
        """
        if host_slot is None:
            src = self._state_slot_slice(state_slot)
            header = src[:_STATE_HEADER_BYTES]
            if header.is_cuda:
                # RDMA fences remote writes before HandoffCommit; copy the 48-byte header
                # on a dedicated side stream so validation never stalls behind in-flight
                # Verify/Draft CUDA Graphs on the default compute stream.
                if not hasattr(self, "_handoff_header"):
                    self._handoff_header = torch.empty(
                        _STATE_HEADER_BYTES, dtype=torch.uint8, pin_memory=True
                    )
                    self._handoff_header_ready = torch.cuda.Event()
                check_stream = self._ensure_handoff_check_stream(src.device)
                self._wait_local_save_event(check_stream, state_slot)
                with torch.cuda.stream(check_stream):
                    self._handoff_header.copy_(header, non_blocking=True)
                    self._handoff_header_ready.record(check_stream)
                self._handoff_header_ready.synchronize()
                header = self._handoff_header
            hdr: bytes | memoryview = header.numpy().tobytes()
        else:
            event = self._local_save_events.get(state_slot)
            if event is not None:
                event.synchronize()
                self._local_save_events.pop(state_slot, None)
            if len(host_slot) < self.snapshot_layout.total_bytes:
                return False
            hdr = host_slot[:_STATE_HEADER_BYTES]
            if check_pending and position % 2:
                layout = self.snapshot_layout
                for i in range(layout.num_c2_layers):
                    base = layout.c2_offset + i * layout.c2_layer_bytes
                    offset = base + layout.c2_latent_bytes + layout.c2_gate_bytes
                    if struct.unpack_from("<i", host_slot, offset)[0] != position - 1:
                        return False
        return self._validate_snapshot_header_bytes(
            hdr,
            position,
            require_full_window=require_full_window,
            check_draft=check_draft,
        )

    def snapshot_covers_batch(
        self,
        items: list[tuple[int, int, bool, bool | None]],
    ) -> list[bool]:
        """Validate multiple device snapshot headers in one off-stream D2H pass."""
        n = len(items)
        if n == 0:
            return []
        if n == 1:
            state_slot, position, req_full, chk_draft = items[0]
            return [
                self.snapshot_covers(
                    state_slot,
                    position,
                    require_full_window=req_full,
                    check_draft=chk_draft,
                )
            ]
        headers = [self._state_slot_slice(s)[:_STATE_HEADER_BYTES] for s, _, _, _ in items]
        if headers[0].is_cuda:
            dev = headers[0].device
            if (
                self._handoff_batch_headers is None
                or self._handoff_batch_headers.shape[0] < n
            ):
                cap = max(n, 32)
                self._handoff_batch_headers = torch.empty(
                    (cap, _STATE_HEADER_BYTES), dtype=torch.uint8, pin_memory=True
                )
            if not hasattr(self, "_handoff_header_ready"):
                self._handoff_header_ready = torch.cuda.Event()
            check_stream = self._ensure_handoff_check_stream(dev)
            seen_slots: set[int] = set()
            for s, _, _, _ in items:
                if s not in seen_slots:
                    seen_slots.add(s)
                    self._wait_local_save_event(check_stream, s)
            pin_buf = self._handoff_batch_headers
            with torch.cuda.stream(check_stream):
                for i, h in enumerate(headers):
                    pin_buf[i].copy_(h, non_blocking=True)
                self._handoff_header_ready.record(check_stream)
            self._handoff_header_ready.synchronize()
            raw_np = pin_buf[:n].numpy()
            return [
                self._validate_snapshot_header_bytes(
                    raw_np[i].tobytes(),
                    pos,
                    require_full_window=req_full,
                    check_draft=chk_draft,
                )
                for i, (_, pos, req_full, chk_draft) in enumerate(items)
            ]
        return [
            self._validate_snapshot_header_bytes(
                headers[i].numpy().tobytes(),
                pos,
                require_full_window=req_full,
                check_draft=chk_draft,
            )
            for i, (_, pos, req_full, chk_draft) in enumerate(items)
        ]

    def _build_layer_valid_bounds(
        self,
        early_beg: int,
        early_end: int,
        late_beg: int,
        late_end: int,
        draft_beg: int,
        draft_end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_layers = len(self.swa_rings)
        begs: list[int] = []
        ends: list[int] = []
        for lid in range(n_layers):
            if lid >= self.cfg.num_hidden_layers:
                begs.append(draft_beg)
                ends.append(draft_end)
            elif lid >= self._swa_early_cut_layer:
                begs.append(late_beg)
                ends.append(late_end)
            else:
                begs.append(early_beg)
                ends.append(early_end)
        begs_dev = torch.empty((len(begs),), dtype=torch.int32, device=self.device)
        ends_dev = torch.empty((len(ends),), dtype=torch.int32, device=self.device)
        copy_host_mirror(begs_dev, torch.tensor(begs, dtype=torch.int32, device="cpu"))
        copy_host_mirror(ends_dev, torch.tensor(ends, dtype=torch.int32, device="cpu"))
        return begs_dev, ends_dev

    def portable_views(self, st, header, *, writing, include_tail=True, staged=None):
        """Enumerate valid byte planes in logical order, never arena padding."""
        cfg = self.cfg
        ranges = header["ranges"]
        if (
            len(ranges) != 6 or any(type(x) is not int for x in ranges)
            or header["layout"] != [
                self._swa_early_cut_layer, len(self.swa_rings), cfg.page_tokens,
                self.swa_ring_cap, cfg.head_dim, list(self.c2_layer_ids),
            ]
        ):
            raise ValueError("incompatible SWA header")
        for group, (lo, hi) in enumerate(zip(ranges[::2], ranges[1::2])):
            if (group and not st.generated and lo == hi and st.position < lo
                    and lo <= st.prompt_len and lo in (
                        header.get("late_from"),
                        header.get("seed_from") if group == 2 else None,
                    )):
                continue
            if (not 0 <= lo <= hi <= st.position
                    or (lo != hi and group == 0 and hi != st.position)
                    or hi - lo > min(self.swa_ring_cap, cfg.sliding_window)):
                raise ValueError("invalid SWA coverage")
        cap = self.swa_ring_cap
        for lid, ring in enumerate(self.swa_rings):
            group = 4 if lid >= cfg.num_hidden_layers else (
                2 if lid >= self._swa_early_cut_layer else 0
            )
            lo, hi = ranges[group:group + 2]
            row = ring[st.slot] if staged is None else next(staged)
            while lo < hi:
                start = lo % cap
                n = min(hi - lo, cap - start)
                for base, width in (
                    (0, ops.SWA_DATA_BYTES),
                    (cap * ops.SWA_DATA_BYTES, ops.SWA_SCALE_BYTES),
                ):
                    offset = base + start * width
                    yield row[offset:offset + n * width]
                lo += n
        for lid, pos in zip(self.c2_layer_ids, header["c2"], strict=True):
            if type(pos) is not int or (
                pos != -1 and (pos != st.position - 1 or pos % 2)
            ):
                raise ValueError("invalid C2 pending position")
            if staged is not None:
                latent, gate = next(staged), next(staged)
                if pos >= 0:
                    yield latent
                    yield gate
            elif pos >= 0:
                yield self.c2_pending_latent[lid][st.slot].view(torch.uint8)
                yield self.c2_pending_gate[lid][st.slot].view(torch.uint8)

        if staged is not None:
            yield from staged
        elif include_tail:
            yield from self._cut_tail(st, writing)

    def _cut_tail(self, st, writing):
        cfg = self.cfg
        # Vendor cuts move complete pages separately from the private tail.
        page, tail = divmod(max(st.position, st.protected_r), cfg.page_tokens)
        if not tail:
            return
        for kind, caches, width, scales in (
            (KIND_MLA_LATENT, self.mla_latent_caches,
             ops.NVFP4_DATA_BYTES, ops.NVFP4_SCALE_BYTES),
            (KIND_INDEX_K, self.index_k_caches, 64, 4),
        ):
            writable = page if writing else page + 1
            st.mappings.check_access(kind, page, page + 1, writable)
            _, target, _ = st.mappings[kind, page]
            for lid in cfg.kv_source_layer_ids:
                cr = cfg.layer_compress_ratio(lid)
                rows = tail // cr
                if rows:
                    view = caches[lid][target].view(-1)
                    base = cfg.page_tokens // cr * width
                    yield view[:rows * width]
                    yield view[base:base + rows * scales]

    def _inline_views(self, st, header, protected, *, writing):
        from vllm.keel.runtime.portable import MAX_STATE

        # Standard moves transfer every physical KV page through the node,
        # including the partial page and any protected prefix ahead of C.
        page = self.cfg.page_tokens
        if not st.protected_r <= protected <= st.prompt_len or protected % page:
            raise ValueError("invalid protected extent")
        count = (max(st.position, protected) + page - 1) // page
        for kind, caches in (
            (KIND_MLA_LATENT, self.mla_latent_caches),
            (KIND_INDEX_K, self.index_k_caches),
        ):
            if not count:
                break
            st.mappings.check_access(kind, 0, count, 0 if writing else count)
            pages = st.page_phys_tables.get(kind, ())[:count]
            if (
                len(pages) != count
                or not caches
                or caches.keys() != set(self.cfg.kv_source_layer_ids)
                or max(pages) >= min(len(cache) for cache in caches.values())
            ):
                raise ValueError("incomplete continuation page table")
            check_page_ids(self, pages)

        size = 0
        for view in self.portable_views(
            st, header, writing=writing, include_tail=False
        ):
            size += view.numel()
            if 4 * ((size + 2) // 3) > MAX_STATE:
                raise ValueError("UnsupportedCut: workspace exceeds state budget")
            yield view

    def _cut_layout(self):
        return [self._swa_early_cut_layer, len(self.swa_rings),
                self.cfg.page_tokens, self.swa_ring_cap, self.cfg.head_dim,
                list(self.c2_layer_ids)]

    def export_cuts(self, cuts):
        """Stage device metadata and bounded ring rows with one D2H per batch.

        Variable live intervals are device values. Only validated logical slices
        of the private staging buffer may enter a grant.
        """
        parts, spans = [], []
        for st, _ in cuts:
            slot = st.slot
            self.flush_engram_lookback(slot)
            first = len(parts)
            meta = torch.cat([
                self._swa_ranges[:, slot], self.engram_lookback[slot],
                *(self.c2_pending_pos[lid][slot:slot + 1] for lid in self.c2_layer_ids),
                self.last_sampled_tokens[slot:slot + 1],
                self.rng_seed[slot:slot + 1], self.rng_counter[slot:slot + 1],
            ])
            parts.append(meta.view(torch.uint8))
            parts.extend(ring[slot] for ring in self.swa_rings)
            for lid in self.c2_layer_ids:
                parts.extend((self.c2_pending_latent[lid][slot].view(torch.uint8),
                              self.c2_pending_gate[lid][slot].view(torch.uint8)))
            parts.extend(self._cut_tail(st, False))
            spans.append((first, len(parts)))
        packed = torch.cat(parts).cpu()
        rows = packed.split([part.numel() for part in parts])
        for (st, meta), (first, stop) in zip(cuts, spans, strict=True):
            # A variable private tail need not align the next header to 8 bytes.
            values = np.frombuffer(rows[first].numpy(), dtype=np.int64).tolist()
            depth = self.lookback_depth
            header = dict(
                late_from=meta.get("late_from", st.custom_state.get("late_from")),
                seed_from=meta.get("seed_from", st.custom_state.get("seed_from")),
                layout=self._cut_layout(), ranges=values[:6],
                lookback=values[6:6 + depth], c2=values[6 + depth:-3],
            )
            planes = self.portable_views(
                st, header, writing=False, staged=iter(rows[first + 1:stop])
            )
            raw = b"".join(view.numpy() for view in planes)
            yield values[-3], dict(
                header, version=1, cursor=st.position, seed=values[-2] % (1 << 64),
                counter=values[-1] % (1 << 64), planes=pybase64.b64encode_as_string(raw),
            )

    def export_cut(self, st, *, late_from=None, seed_from=None, protected=None):
        slot = st.slot
        self.flush_engram_lookback(slot)
        # Stage interval metadata in one read before selecting live planes.
        # A per-layer scalar read would synchronize the GPU after every C2 row.
        meta = torch.cat([
            self._swa_ranges[:, slot],
            self.engram_lookback[slot],
            *(self.c2_pending_pos[i][slot:slot + 1] for i in self.c2_layer_ids),
        ]).tolist()
        depth = self.lookback_depth
        header = dict(
            late_from=late_from, seed_from=seed_from,
            layout=self._cut_layout(),
            ranges=meta[:6],
            c2=meta[6 + depth:],
            lookback=meta[6:6 + depth],
        )
        views = list(
            self.portable_views(st, header, writing=False)
            if protected is None
            else self._inline_views(st, header, protected, writing=False)
        )
        raw = torch.cat(views).cpu().numpy() if views else b""
        return dict(header, planes=pybase64.b64encode_as_string(raw))

    def prepare_cut(self, st, record, *, inline=False):
        views = list(self._inline_views(st, record, st.protected_r, writing=True)
                     if inline else self.portable_views(st, record, writing=True))
        if (
            len(record["lookback"]) != self.lookback_depth
            or any(type(t) is not int or not -1 <= t < self.cfg.vocab_size
                   for t in record["lookback"])
            or any(len(t) > self.max_pages_cap or -1 in t
                   for t in st.page_phys_tables.values())
        ):
            raise ValueError("invalid lookback or target pages")
        size = sum(t.numel() for t in views)
        if len(record["planes"]) != 4 * ((size + 2) // 3):
            raise ValueError("invalid plane extent")
        raw = pybase64.b64decode_as_bytearray(record["planes"], validate=True)
        if len(raw) != size:
            raise ValueError("invalid plane length")
        return views, raw

    def backup_cut(self, st, views):
        """Snapshot every destination row touched by reset, restore or reindex."""
        slot = st.slot
        self.wait_pending_envelope_rebuild()
        metadata = self.snapshot_slots_for_capture([slot])
        rows = [
            self.rng_seed, self.draft_tokens, self.draft_q_stats,
            self.slot_page_table_mla, self.slot_page_table_idx,
            self.slot_page_counts, self.slot_page_counts_idx,
            self._pin_slot_pt_mla, self._pin_slot_pt_idx,
            self._pin_slot_pt_counts_mla, self._pin_slot_pt_counts_idx,
            self.engram_lookback, self._pin_engram_lb,
            *self.c2_pending_scratch_latent.values(),
            *self.c2_pending_scratch_gate.values(),
            *self.c2_pending_scratch_pos.values(),
        ]
        slab = getattr(self, "_draft_q_logits_slab", self.draft_q_logits)
        if slab is not None:
            rows.append(slab)
        saved = [(row[slot], row[slot].clone()) for row in rows]
        saved.extend((view, view.clone()) for view in views)
        mirrors = [
            (table, table[slot]) for table in (
                self._slot_mla_len, self._slot_idx_len, self._slot_mla_eq_idx,
                self._slot_eq_counts,
            )
        ]
        host = list.__getitem__(self._engram_lookback_host, slot)
        lookback = host.copy()
        dirty = slot in self._engram_lookback_dirty
        pending = self._engram_lookback_pending_d2h.get(slot)
        envelopes = []
        if self.index_k_envelopes:
            pages = set(st.page_phys_tables.get(KIND_INDEX_K, ()))
            pages.update(self._pin_slot_pt_idx[slot, :self._slot_idx_len[slot]].tolist())
            idx = torch.tensor(sorted(pages - {-1}), dtype=torch.long, device=self.device)
            for triple in self.index_k_envelopes.values():
                for tensor in triple:
                    envelopes.append((tensor, tensor.index_select(0, idx)))

        def restore():
            self.wait_pending_envelope_rebuild()
            self.restore_slots_from_capture(metadata)
            for view, original in saved:
                view.copy_(original)
            for table, original in mirrors:
                table[slot] = original
            host[:] = lookback
            self._engram_lookback_dirty.discard(slot)
            if dirty:
                self._engram_lookback_dirty.add(slot)
            if pending is not None:
                self._engram_lookback_pending_d2h[slot] = pending
            for tensor, original in envelopes:
                tensor.index_copy_(0, idx, original)

        return restore

    def install_cut(self, st, record, views, raw):
        slot = st.slot
        self.reset_slot(slot)
        for kind, pages in st.page_phys_tables.items():
            self.set_slot_pages(slot, kind, 0, pages)
        offset = 0
        if raw:
            data = torch.frombuffer(raw, dtype=torch.uint8).to(
                self.device, non_blocking=True
            )
            for view in views:
                end = offset + view.numel()
                view.copy_(data[offset:end])
                offset = end
        for i, value in enumerate(record["ranges"]):
            self._swa_ranges[i, slot] = value
        for lid, pos in zip(self.c2_layer_ids, record["c2"], strict=True):
            self.c2_pending_pos[lid][slot] = pos
        self.update_engram_lookback(slot, record["lookback"])
        self.flush_engram_lookback(slot)
        slab = getattr(self, "_draft_q_logits_slab", self.draft_q_logits)
        if slab is not None:
            slab[slot].zero_()

    def save_slot_state(
        self,
        slot: int,
        state_slot: int,
        position: int,
        *,
        sync: bool = True,
        zero_unused: bool = False,
    ) -> None:
        """Pack active slot's planar SWA rings (compact 128-row layout), C2 pending, RNG, and lookback.

        When ``zero_unused=True``, clears the destination snapshot slot before packing
        so invalid/wrapped SWA rows, disabled groups, alignment padding, and stale C2
        bytes never leak prior occupants on export.
        """
        if not 0 <= slot < self.max_seqs:
            raise ValueError("workspace slot out of range")
        layout = self.snapshot_layout
        dst = self._state_slot_slice(state_slot)
        if zero_unused:
            dst.zero_()

        save_op = (
            _get_native_kv_op("handoff_save_meta_c2")
            if (self.device.type == "cuda" and dst.is_cuda)
            else None
        )
        if save_op is not None:
            self.flush_engram_lookback(slot)
            num_swa = len(self.swa_rings)
            layer_beg = self._handoff_layer_beg[slot, :num_swa]
            layer_end = self._handoff_layer_end[slot, :num_swa]
            save_op(
                int(slot),
                int(position),
                int(num_swa),
                int(self._swa_early_cut_layer),
                int(self.cfg.num_hidden_layers),
                int(layout.header_offset),
                int(layout.c2_offset),
                int(layout.c2_layer_bytes),
                int(self.cfg.head_dim),
                int(layout.lookback_offset),
                self.swa_early_valid_begin,
                self.swa_early_valid_end,
                self.swa_late_valid_begin,
                self.swa_late_valid_end,
                self.swa_draft_valid_begin,
                self.swa_draft_valid_end,
                self.rng_counter,
                self.engram_lookback,
                self._c2_lat_ptrs_u64,
                self._c2_gate_ptrs_u64,
                self._c2_pos_ptrs_u64,
                dst,
                layer_beg,
                layer_end,
            )
            swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
            if swa_total_bytes > 0:
                ops.swa_snapshot_pack(
                    swa_rings=self.swa_rings,
                    ring_ptrs_u64=self._swa_ring_ptrs_u64,
                    layer_valid_begin=layer_beg,
                    layer_valid_end=layer_end,
                    slot=slot,
                    ring_cap=self.swa_ring_cap,
                    ring_stride_bytes=self.swa_ring_stride_bytes,
                    snapshot_swa_region=dst[
                        layout.swa_offset : layout.swa_offset + swa_total_bytes
                    ],
                    compact_cap=layout.swa_ring_cap,
                    compact_layer_stride_bytes=layout.swa_layer_bytes,
                )
            if sync:
                torch.cuda.current_stream(dst.device).synchronize()
                self._local_save_events.pop(state_slot, None)
            else:
                self._record_local_save_event(state_slot, dst.device)
            return

        early_beg = int(self.swa_early_valid_begin[slot].item())
        early_end = int(self.swa_early_valid_end[slot].item())
        late_beg = int(self.swa_late_valid_begin[slot].item())
        late_end = int(self.swa_late_valid_end[slot].item())
        draft_beg = int(self.swa_draft_valid_begin[slot].item())
        draft_end = int(self.swa_draft_valid_end[slot].item())

        hdr = struct.pack(
            _STATE_HEADER_FMT,
            position,
            early_beg,
            early_end,
            late_beg,
            late_end,
            draft_beg,
            draft_end,
            int(self.rng_counter[slot].item()),
            self.lookback_depth,
            0,
        )
        dst[layout.header_offset : layout.header_offset + _STATE_HEADER_BYTES].copy_(
            torch.frombuffer(bytearray(hdr), dtype=torch.uint8), non_blocking=True
        )

        swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
        if swa_total_bytes > 0:
            layer_beg, layer_end = self._build_layer_valid_bounds(
                early_beg, early_end, late_beg, late_end, draft_beg, draft_end
            )
            ops.swa_snapshot_pack(
                swa_rings=self.swa_rings,
                ring_ptrs_u64=self._swa_ring_ptrs_u64,
                layer_valid_begin=layer_beg,
                layer_valid_end=layer_end,
                slot=slot,
                ring_cap=self.swa_ring_cap,
                ring_stride_bytes=self.swa_ring_stride_bytes,
                snapshot_swa_region=dst[layout.swa_offset : layout.swa_offset + swa_total_bytes],
                compact_cap=layout.swa_ring_cap,
                compact_layer_stride_bytes=layout.swa_layer_bytes,
            )

        off = layout.c2_offset
        lat_bytes = layout.c2_latent_bytes
        gate_bytes = layout.c2_gate_bytes
        for lid in self.c2_layer_ids:
            pos_val = int(self.c2_pending_pos[lid][slot].item())
            if pos_val >= 0:
                dst[off : off + lat_bytes].copy_(
                    self.c2_pending_latent[lid][slot].view(torch.uint8), non_blocking=True
                )
                dst[off + lat_bytes : off + lat_bytes + gate_bytes].copy_(
                    self.c2_pending_gate[lid][slot].view(torch.uint8), non_blocking=True
                )
            else:
                dst[off : off + lat_bytes + gate_bytes].zero_()
            pos_off = off + lat_bytes + gate_bytes
            dst[pos_off : pos_off + 4].copy_(
                self.c2_pending_pos[lid][slot : slot + 1].view(torch.uint8),
                non_blocking=True,
            )
            off += layout.c2_layer_bytes

        self.flush_engram_lookback(slot)
        lb_bytes = self.engram_lookback[slot].view(torch.uint8).reshape(-1)
        dst[layout.lookback_offset : layout.lookback_offset + lb_bytes.numel()].copy_(
            lb_bytes, non_blocking=True
        )

        # Ensure all async device/D2H snapshot writes are visible to other CUDA streams,
        # RDMA transfers, and KvMover before returning from SaveStateOp.
        if self.device.type == "cuda":
            if sync:
                torch.cuda.current_stream(self.device).synchronize()
                self._local_save_events.pop(state_slot, None)
            else:
                self._record_local_save_event(state_slot, self.device)

    def load_slot_state(
        self,
        slot: int,
        state_slot: int,
        position: int,
        prev_tokens: tuple[int, ...] = (),
    ) -> None:
        """Restore active slot's planar SWA rings from compact 128-row layout.

        Any layer group missing valid SWA history (empty range or position mismatch)
        cleanly truncates its valid range to ``[position, position)`` without
        requiring full-prompt recomputation.
        """
        if not 0 <= slot < self.max_seqs:
            raise ValueError("workspace slot out of range")
        layout = self.snapshot_layout
        src = self._state_slot_slice(state_slot)

        load_op = (
            _get_native_kv_op("handoff_load_meta_c2")
            if (self.device.type == "cuda" and src.is_cuda)
            else None
        )
        if load_op is not None:
            num_swa = len(self.swa_rings)
            layer_beg = self._handoff_layer_beg[slot, :num_swa]
            layer_end = self._handoff_layer_end[slot, :num_swa]
            if prev_tokens:
                prev_tokens = tuple(self._lookback_row(prev_tokens))
            pc = len(prev_tokens)
            p0 = int(prev_tokens[0]) if pc > 0 else 0
            p1 = int(prev_tokens[1]) if pc > 1 else 0
            p2 = int(prev_tokens[2]) if pc > 2 else 0
            load_op(
                int(slot),
                int(position),
                int(num_swa),
                int(self._swa_early_cut_layer),
                int(self.cfg.num_hidden_layers),
                int(layout.header_offset),
                int(layout.c2_offset),
                int(layout.c2_layer_bytes),
                int(self.cfg.head_dim),
                int(layout.lookback_offset),
                int(pc),
                p0,
                p1,
                p2,
                src,
                self.swa_early_valid_begin,
                self.swa_early_valid_end,
                self.swa_late_valid_begin,
                self.swa_late_valid_end,
                self.swa_draft_valid_begin,
                self.swa_draft_valid_end,
                self.rng_counter,
                self.engram_lookback,
                self._c2_lat_ptrs_u64,
                self._c2_gate_ptrs_u64,
                self._c2_pos_ptrs_u64,
                self._c2_spos_ptrs_u64,
                layer_beg,
                layer_end,
            )
            swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
            if swa_total_bytes > 0:
                ops.swa_snapshot_unpack(
                    snapshot_swa_region=src[
                        layout.swa_offset : layout.swa_offset + swa_total_bytes
                    ],
                    compact_cap=layout.swa_ring_cap,
                    compact_layer_stride_bytes=layout.swa_layer_bytes,
                    swa_rings=self.swa_rings,
                    ring_ptrs_u64=self._swa_ring_ptrs_u64,
                    layer_valid_begin=layer_beg,
                    layer_valid_end=layer_end,
                    slot=slot,
                    ring_cap=self.swa_ring_cap,
                    ring_stride_bytes=self.swa_ring_stride_bytes,
                )
            if pc >= self.lookback_depth:
                self._engram_lookback_pending_d2h.pop(slot, None)
                cur_lb = list.__getitem__(self._engram_lookback_host, slot)
                for i in range(self.lookback_depth):
                    cur_lb[i] = int(prev_tokens[i])
            else:
                # Stage lookback D2H asynchronously without blocking the CUDA stream.
                # The host mirror materializes lazily if a partial lookback update or
                # host inspection occurs later.
                self._pin_handoff_lb[slot].copy_(
                    self.engram_lookback[slot], non_blocking=True
                )
                ev = self._handoff_lb_events[slot]
                if ev is None:
                    ev = torch.cuda.Event(enable_timing=False)
                    self._handoff_lb_events[slot] = ev
                ev.record(torch.cuda.current_stream(src.device))
                self._engram_lookback_pending_d2h[slot] = ev
            self._engram_lookback_dirty.discard(slot)
            return

        hdr_bytes = bytes(
            src[layout.header_offset : layout.header_offset + _STATE_HEADER_BYTES]
            .cpu()
            .tolist()
        )
        (
            saved_pos,
            early_beg,
            early_end,
            late_beg,
            late_end,
            draft_beg,
            draft_end,
            rng_ctr,
            _,
            _,
        ) = struct.unpack(_STATE_HEADER_FMT, hdr_bytes)

        self.rng_counter[slot] = rng_ctr
        if saved_pos == position:
            # Missing or empty per-group SWA history normalizes to truncated [position, position).
            if early_end <= early_beg:
                early_beg, early_end = position, position
            if late_end <= late_beg:
                late_beg, late_end = position, position
            if draft_end <= draft_beg:
                draft_beg, draft_end = position, position
        else:
            early_beg = early_end = position
            late_beg = late_end = position
            draft_beg = draft_end = position

        self.swa_early_valid_begin[slot] = early_beg
        self.swa_early_valid_end[slot] = early_end
        self.swa_late_valid_begin[slot] = late_beg
        self.swa_late_valid_end[slot] = late_end
        self.swa_draft_valid_begin[slot] = draft_beg
        self.swa_draft_valid_end[slot] = draft_end

        swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
        if swa_total_bytes > 0 and saved_pos == position:
            layer_beg, layer_end = self._build_layer_valid_bounds(
                early_beg, early_end, late_beg, late_end, draft_beg, draft_end
            )
            ops.swa_snapshot_unpack(
                snapshot_swa_region=src[layout.swa_offset : layout.swa_offset + swa_total_bytes],
                compact_cap=layout.swa_ring_cap,
                compact_layer_stride_bytes=layout.swa_layer_bytes,
                swa_rings=self.swa_rings,
                ring_ptrs_u64=self._swa_ring_ptrs_u64,
                layer_valid_begin=layer_beg,
                layer_valid_end=layer_end,
                slot=slot,
                ring_cap=self.swa_ring_cap,
                ring_stride_bytes=self.swa_ring_stride_bytes,
            )

        off = layout.c2_offset
        lat_bytes = layout.c2_latent_bytes
        gate_bytes = layout.c2_gate_bytes
        for lid in self.c2_layer_ids:
            if saved_pos == position:
                self.c2_pending_latent[lid][slot].view(torch.uint8).copy_(
                    src[off : off + lat_bytes], non_blocking=True
                )
                self.c2_pending_gate[lid][slot].view(torch.uint8).copy_(
                    src[off + lat_bytes : off + lat_bytes + gate_bytes],
                    non_blocking=True,
                )
                pos_off = off + lat_bytes + gate_bytes
                self.c2_pending_pos[lid][slot : slot + 1].view(torch.uint8).copy_(
                    src[pos_off : pos_off + 4], non_blocking=True
                )
            else:
                self.c2_pending_pos[lid][slot] = -1
            self.c2_pending_scratch_pos[lid][slot] = -1
            off += layout.c2_layer_bytes

        if not prev_tokens and saved_pos == position:
            offset = layout.lookback_offset
            lb_src = src[offset : offset + self.lookback_depth * 4]
            prev_tokens = tuple(lb_src.view(torch.int32).tolist())
        self._restore_lookback(slot, self._lookback_row(prev_tokens))

    def load_slot_states_batch(
        self,
        items: list[tuple[int, int, int, tuple[int, ...]]],
    ) -> None:
        """Batch ``handoff_load_meta_c2`` + ``swa_snapshot_unpack`` across arriving handoffs."""
        n = len(items)
        if n == 0:
            return
        if n == 1:
            slot, state_slot, position, prev_tokens = items[0]
            self.load_slot_state(slot, state_slot, position, prev_tokens=prev_tokens)
            return

        layout = self.snapshot_layout
        prepared: list[tuple[int, int, tuple[int, ...], torch.Tensor]] = []
        for slot, state_slot, position, prev_tokens in items:
            if not 0 <= slot < self.max_seqs:
                raise ValueError("workspace slot out of range")
            if prev_tokens:
                prev_tokens = tuple(self._lookback_row(prev_tokens))
            prepared.append((slot, position, prev_tokens, self._state_slot_slice(state_slot)))

        load_op = (
            _get_native_kv_op("handoff_load_meta_c2")
            if (self.device.type == "cuda" and all(src.is_cuda for _, _, _, src in prepared))
            else None
        )
        if load_op is None:
            for slot, state_slot, position, prev_tokens in items:
                self.load_slot_state(slot, state_slot, position, prev_tokens=prev_tokens)
            return

        num_swa = len(self.swa_rings)
        swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
        early_cut = int(self._swa_early_cut_layer)
        num_hidden = int(self.cfg.num_hidden_layers)
        head_dim = int(self.cfg.head_dim)
        depth = self.lookback_depth

        # Phase 1: launch all metadata + C2 restore kernels back-to-back.
        for slot, position, prev_tokens, src in prepared:
            layer_beg = self._handoff_layer_beg[slot, :num_swa]
            layer_end = self._handoff_layer_end[slot, :num_swa]
            pc = min(len(prev_tokens), depth)
            p0 = int(prev_tokens[0]) if pc > 0 else 0
            p1 = int(prev_tokens[1]) if pc > 1 else 0
            p2 = int(prev_tokens[2]) if pc > 2 else 0
            load_op(
                int(slot),
                int(position),
                int(num_swa),
                early_cut,
                num_hidden,
                int(layout.header_offset),
                int(layout.c2_offset),
                int(layout.c2_layer_bytes),
                head_dim,
                int(layout.lookback_offset),
                int(pc),
                p0,
                p1,
                p2,
                src,
                self.swa_early_valid_begin,
                self.swa_early_valid_end,
                self.swa_late_valid_begin,
                self.swa_late_valid_end,
                self.swa_draft_valid_begin,
                self.swa_draft_valid_end,
                self.rng_counter,
                self.engram_lookback,
                self._c2_lat_ptrs_u64,
                self._c2_gate_ptrs_u64,
                self._c2_pos_ptrs_u64,
                self._c2_spos_ptrs_u64,
                layer_beg,
                layer_end,
            )

        # Phase 2: launch all SWA ring unpack kernels back-to-back.
        if swa_total_bytes > 0:
            swa_off = layout.swa_offset
            swa_end = swa_off + swa_total_bytes
            for slot, _position, _prev_tokens, src in prepared:
                ops.swa_snapshot_unpack(
                    snapshot_swa_region=src[swa_off:swa_end],
                    compact_cap=layout.swa_ring_cap,
                    compact_layer_stride_bytes=layout.swa_layer_bytes,
                    swa_rings=self.swa_rings,
                    ring_ptrs_u64=self._swa_ring_ptrs_u64,
                    layer_valid_begin=self._handoff_layer_beg[slot, :num_swa],
                    layer_valid_end=self._handoff_layer_end[slot, :num_swa],
                    slot=slot,
                    ring_cap=self.swa_ring_cap,
                    ring_stride_bytes=self.swa_ring_stride_bytes,
                )

        # Phase 3: update host lookback mirrors with a single shared D2H completion event.
        deferred_slots: list[int] = []
        for slot, _position, prev_tokens, _src in prepared:
            pc = min(len(prev_tokens), depth)
            if pc >= depth:
                self._engram_lookback_pending_d2h.pop(slot, None)
                cur_lb = list.__getitem__(self._engram_lookback_host, slot)
                for i in range(depth):
                    cur_lb[i] = int(prev_tokens[i])
            else:
                self._pin_handoff_lb[slot].copy_(
                    self.engram_lookback[slot], non_blocking=True
                )
                deferred_slots.append(slot)
            self._engram_lookback_dirty.discard(slot)

        if deferred_slots:
            shared_ev = torch.cuda.Event(enable_timing=False)
            shared_ev.record(torch.cuda.current_stream(self.device))
            for slot in deferred_slots:
                self._engram_lookback_pending_d2h[slot] = shared_ev

    def load_frontier_state(
        self,
        slot: int,
        state_slot: int | None = None,
        *,
        early_range: tuple[int, int],
        late_range: tuple[int, int],
        draft_range: tuple[int, int],
        copy_c2_pending: bool = False,
        expected_c2_pos: int = -1,
        prev_tokens: tuple[int, ...] = (),
        src_snapshot: torch.Tensor | None = None,
        use_native_meta: bool = True,
    ) -> None:
        """Restore a cross-request frontier with host-validated per-group clipped bounds.

        - Intersects host bounds with the history actually saved in the header
          (empty ``[L, L)`` or ``[C, C)`` for disabled groups).
        - NEVER modifies ``rng_counter[slot]`` or ``src_snapshot`` (safe for concurrent readers).
        - Writes the new request's Engram lookback (clearing unspecified positions to ``-1``).
        - Copies C2 pending state ONLY when ``copy_c2_pending`` is True, ``expected_c2_pos`` is
          a non-negative even position matching ``hdr.position == expected_c2_pos + 1``, AND
          every C2 source layer in ``src_snapshot`` matches ``expected_c2_pos``; otherwise
          atomically clears all C2 pending & scratch positions to ``-1`` and zeros buffers.
        - Chains directly into ``ops.swa_snapshot_unpack`` (skipping disabled groups).
        """
        if not 0 <= slot < self.max_seqs:
            raise ValueError("workspace slot out of range")
        layout = self.snapshot_layout
        if src_snapshot is None:
            if state_slot is None:
                raise ValueError("Either state_slot or src_snapshot must be provided")
            src = self._state_slot_slice(state_slot)
        else:
            src = src_snapshot[: layout.total_bytes]
        if (
            src.ndim != 1
            or src.dtype != torch.uint8
            or not src.is_contiguous()
            or src.numel() != layout.total_bytes
            or (src.is_cuda and src.device != self.device)
        ):
            raise ValueError("expected a complete contiguous byte snapshot on host or workspace device")

        early_beg, early_end = int(early_range[0]), int(early_range[1])
        late_beg, late_end = int(late_range[0]), int(late_range[1])
        draft_beg, draft_end = int(draft_range[0]), int(draft_range[1])
        if early_beg < 0 or early_beg > early_end:
            raise ValueError(f"Invalid early_range={early_range}")
        if late_beg < 0 or late_beg > late_end:
            raise ValueError(f"Invalid late_range={late_range}")
        if draft_beg < 0 or draft_beg > draft_end:
            raise ValueError(f"Invalid draft_range={draft_range}")
        for begin, end in ((early_beg, early_end), (late_beg, late_end), (draft_beg, draft_end)):
            if end > 2**31 - 1 or end - begin > layout.swa_ring_cap:
                raise ValueError("frontier range exceeds compact SWA capacity or cursor width")
        if not -(2**31) <= expected_c2_pos < 2**31:
            raise ValueError("C2 position exceeds cursor width")

        row = self._lookback_row(prev_tokens)
        pc = len(row)
        p0 = row[0] if pc > 0 else -1
        p1 = row[1] if pc > 1 else -1
        p2 = row[2] if pc > 2 else -1

        num_swa = len(self.swa_rings)
        swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes

        if (
            use_native_meta and self.device.type == "cuda" and src.is_cuda
            and pc <= 3 and layout.swa_ring_cap == 128
        ):
            layer_beg = self._handoff_layer_beg[slot, :num_swa]
            layer_end = self._handoff_layer_end[slot, :num_swa]
            ran_native = ops.frontier_load_meta_c2(
                slot=slot,
                early_beg=early_beg,
                early_end=early_end,
                late_beg=late_beg,
                late_end=late_end,
                draft_beg=draft_beg,
                draft_end=draft_end,
                num_swa_layers=num_swa,
                early_cut_layer=self._swa_early_cut_layer,
                num_hidden_layers=self.cfg.num_hidden_layers,
                header_offset=layout.header_offset,
                c2_offset=layout.c2_offset,
                c2_layer_bytes=layout.c2_layer_bytes,
                c2_head_dim=self.cfg.head_dim,
                copy_c2_pending=bool(copy_c2_pending),
                expected_c2_pos=int(expected_c2_pos),
                prev_count=pc,
                prev0=p0,
                prev1=p1,
                prev2=p2,
                src_snapshot=src,
                swa_early_vb=self.swa_early_valid_begin,
                swa_early_ve=self.swa_early_valid_end,
                swa_late_vb=self.swa_late_valid_begin,
                swa_late_ve=self.swa_late_valid_end,
                swa_draft_vb=self.swa_draft_valid_begin,
                swa_draft_ve=self.swa_draft_valid_end,
                engram_lookback=self.engram_lookback,
                c2_lat_ptrs_u64=self._c2_lat_ptrs_u64,
                c2_gate_ptrs_u64=self._c2_gate_ptrs_u64,
                c2_pos_ptrs_u64=self._c2_pos_ptrs_u64,
                c2_spos_ptrs_u64=self._c2_spos_ptrs_u64,
                out_layer_beg=layer_beg,
                out_layer_end=layer_end,
            )
            if ran_native:
                if swa_total_bytes > 0:
                    ops.swa_snapshot_unpack(
                        snapshot_swa_region=src[
                            layout.swa_offset : layout.swa_offset + swa_total_bytes
                        ],
                        compact_cap=layout.swa_ring_cap,
                        compact_layer_stride_bytes=layout.swa_layer_bytes,
                        swa_rings=self.swa_rings,
                        ring_ptrs_u64=self._swa_ring_ptrs_u64,
                        layer_valid_begin=layer_beg,
                        layer_valid_end=layer_end,
                        slot=slot,
                        ring_cap=self.swa_ring_cap,
                        ring_stride_bytes=self.swa_ring_stride_bytes,
                    )
                self._engram_lookback_host[slot] = row
                self._engram_lookback_dirty.discard(slot)
                return

        self._load_frontier_state_reference(
            slot=slot,
            src=src,
            early_range=(early_beg, early_end),
            late_range=(late_beg, late_end),
            draft_range=(draft_beg, draft_end),
            copy_c2_pending=bool(copy_c2_pending),
            expected_c2_pos=int(expected_c2_pos),
            prev_tokens=prev_tokens,
        )

    def _load_frontier_state_reference(
        self,
        *,
        slot: int,
        src: torch.Tensor,
        early_range: tuple[int, int],
        late_range: tuple[int, int],
        draft_range: tuple[int, int],
        copy_c2_pending: bool,
        expected_c2_pos: int,
        prev_tokens: tuple[int, ...],
    ) -> None:
        """Pure-Python reference composition of existing ops for frontier restore."""
        layout = self.snapshot_layout
        hdr = src[layout.header_offset : layout.header_offset + _STATE_HEADER_BYTES]
        pos, eb, ee, lb, le, db, de, _, depth, reserved = struct.unpack(
            _STATE_HEADER_FMT, bytes(hdr.cpu().tolist())
        )

        def clip(requested: tuple[int, int], begin: int, end: int) -> tuple[int, int]:
            lo, hi = requested
            if (
                reserved or depth != self.lookback_depth or end != pos
                or begin >= hi or hi > end or end - begin > layout.swa_ring_cap
            ):
                return hi, hi
            return max(lo, begin), hi

        early_beg, early_end = clip(early_range, eb, ee)
        late_beg, late_end = clip(late_range, lb, le)
        draft_beg, draft_end = clip(draft_range, db, de)

        self.swa_early_valid_begin[slot] = early_beg
        self.swa_early_valid_end[slot] = early_end
        self.swa_late_valid_begin[slot] = late_beg
        self.swa_late_valid_end[slot] = late_end
        self.swa_draft_valid_begin[slot] = draft_beg
        self.swa_draft_valid_end[slot] = draft_end

        swa_total_bytes = layout.num_swa_layers * layout.swa_layer_bytes
        if swa_total_bytes > 0:
            layer_beg, layer_end = self._build_layer_valid_bounds(
                early_beg, early_end, late_beg, late_end, draft_beg, draft_end
            )
            ops.swa_snapshot_unpack(
                snapshot_swa_region=src[
                    layout.swa_offset : layout.swa_offset + swa_total_bytes
                ],
                compact_cap=layout.swa_ring_cap,
                compact_layer_stride_bytes=layout.swa_layer_bytes,
                swa_rings=self.swa_rings,
                ring_ptrs_u64=self._swa_ring_ptrs_u64,
                layer_valid_begin=layer_beg,
                layer_valid_end=layer_end,
                slot=slot,
                ring_cap=self.swa_ring_cap,
                ring_stride_bytes=self.swa_ring_stride_bytes,
            )

        lat_bytes = layout.c2_latent_bytes
        gate_bytes = layout.c2_gate_bytes
        do_copy_c2 = (
            copy_c2_pending
            and expected_c2_pos >= 0
            and (expected_c2_pos % 2 == 0)
            and len(self.c2_layer_ids) > 0
        )
        if do_copy_c2:
            if reserved or depth != self.lookback_depth or pos != expected_c2_pos + 1:
                do_copy_c2 = False
            else:
                off_chk = layout.c2_offset
                for _ in self.c2_layer_ids:
                    pos_off = off_chk + lat_bytes + gate_bytes
                    pos_bytes = bytes(src[pos_off : pos_off + 4].cpu().tolist())
                    (sp,) = struct.unpack("<i", pos_bytes)
                    if sp != expected_c2_pos:
                        do_copy_c2 = False
                        break
                    off_chk += layout.c2_layer_bytes

        off = layout.c2_offset
        for lid in self.c2_layer_ids:
            if do_copy_c2:
                self.c2_pending_latent[lid][slot].view(torch.uint8).copy_(
                    src[off : off + lat_bytes], non_blocking=True
                )
                self.c2_pending_gate[lid][slot].view(torch.uint8).copy_(
                    src[off + lat_bytes : off + lat_bytes + gate_bytes],
                    non_blocking=True,
                )
                self.c2_pending_pos[lid][slot] = expected_c2_pos
            else:
                self.c2_pending_latent[lid][slot].zero_()
                self.c2_pending_gate[lid][slot].zero_()
                self.c2_pending_pos[lid][slot] = -1
            self.c2_pending_scratch_pos[lid][slot] = -1
            off += layout.c2_layer_bytes

        self._restore_lookback(slot, self._lookback_row(prev_tokens))

    def copy_mla_tail_page(
        self,
        src_page: int,
        dst_page: int,
        tail_tokens: int,
        *,
        zero_unused: bool = False,
    ) -> None:
        """Plane-aware copy of ``tail_tokens`` (``0..B-1``) from ``src_page`` to ``dst_page`` for all MLA parts."""
        check_page_ids(self, (src_page, dst_page))
        t = max(0, min(self.cfg.page_tokens, int(tail_tokens)))
        for lid in self.cfg.kv_source_layer_ids:
            cr = self.cfg.layer_compress_ratio(lid)
            q = self.cfg.page_tokens // cr
            valid_rows = t // cr
            cache = self.mla_latent_caches[lid]
            copy_planar_page_prefix(
                cache[src_page],
                cache[dst_page],
                rows_per_page=q,
                valid_rows=valid_rows,
                data_bytes_per_row=ops.NVFP4_DATA_BYTES,
                scale_bytes_per_row=ops.NVFP4_SCALE_BYTES,
                zero_unused=zero_unused,
            )

    def copy_index_k_tail_page(
        self,
        src_page: int,
        dst_page: int,
        tail_tokens: int,
        *,
        zero_unused: bool = False,
    ) -> None:
        """Plane-aware copy of ``tail_tokens`` (``0..B-1``) from ``src_page`` to ``dst_page`` for all Index K parts."""
        check_page_ids(self, (src_page, dst_page))
        t = max(0, min(self.cfg.page_tokens, int(tail_tokens)))
        self.invalidate_index_k_envelopes(pages=[dst_page])
        for lid in self.cfg.kv_source_layer_ids:
            cr = self.cfg.layer_compress_ratio(lid)
            q = self.cfg.page_tokens // cr
            valid_rows = t // cr
            cache = self.index_k_caches[lid]
            copy_planar_page_prefix(
                cache[src_page].view(-1),
                cache[dst_page].view(-1),
                rows_per_page=q,
                valid_rows=valid_rows,
                data_bytes_per_row=64,
                scale_bytes_per_row=4,
                zero_unused=zero_unused,
            )

    def copy_private_tail_pages(
        self,
        src_mla_page: int,
        dst_mla_page: int,
        src_idx_page: int,
        dst_idx_page: int,
        tail_tokens: int,
        *,
        zero_unused: bool = False,
    ) -> None:
        """Plane-aware copy of both MLA and Index K private tail pages for ``tail_tokens``."""
        if self.index_k_caches:
            check_page_ids(self, (src_idx_page, dst_idx_page))
        if self.mla_latent_caches:
            self.copy_mla_tail_page(
                src_mla_page, dst_mla_page, tail_tokens, zero_unused=zero_unused
            )
        if self.index_k_caches:
            self.copy_index_k_tail_page(
                src_idx_page, dst_idx_page, tail_tokens, zero_unused=zero_unused
            )

    def export_private_tail_buffers(
        self,
        src_mla_page: int,
        src_idx_page: int,
        tail_tokens: int,
        dst_mla_flat: torch.Tensor,
        dst_idx_flat: torch.Tensor,
        *,
        zero_unused: bool = True,
    ) -> None:
        """Export one private tail page (MLA + Index K) into flat per-rank frontier staging buffers."""
        check_page_ids(self, (src_mla_page, src_idx_page))
        t = max(0, min(self.cfg.page_tokens, int(tail_tokens)))
        mla_off = 0
        idx_off = 0
        for lid in self.cfg.kv_source_layer_ids:
            cr = self.cfg.layer_compress_ratio(lid)
            q = self.cfg.page_tokens // cr
            valid_rows = t // cr
            mla_len = q * self.cfg.mla_bytes_per_token
            idx_len = q * self.cfg.index_k_bytes_per_token
            if lid in self.mla_latent_caches:
                copy_planar_page_prefix(
                    self.mla_latent_caches[lid][src_mla_page],
                    dst_mla_flat[mla_off : mla_off + mla_len],
                    rows_per_page=q,
                    valid_rows=valid_rows,
                    data_bytes_per_row=ops.NVFP4_DATA_BYTES,
                    scale_bytes_per_row=ops.NVFP4_SCALE_BYTES,
                    zero_unused=zero_unused,
                )
            if lid in self.index_k_caches:
                copy_planar_page_prefix(
                    self.index_k_caches[lid][src_idx_page].view(-1),
                    dst_idx_flat[idx_off : idx_off + idx_len],
                    rows_per_page=q,
                    valid_rows=valid_rows,
                    data_bytes_per_row=64,
                    scale_bytes_per_row=4,
                    zero_unused=zero_unused,
                )
            mla_off += mla_len
            idx_off += idx_len

    def import_private_tail_buffers(
        self,
        src_mla_flat: torch.Tensor,
        src_idx_flat: torch.Tensor,
        tail_tokens: int,
        dst_mla_page: int,
        dst_idx_page: int,
        *,
        zero_unused: bool = False,
    ) -> None:
        """Import a common prefix of ``tail_tokens`` from flat frontier staging into private writable pages."""
        check_page_ids(self, (dst_mla_page, dst_idx_page))
        t = max(0, min(self.cfg.page_tokens, int(tail_tokens)))
        self.invalidate_index_k_envelopes(pages=[dst_idx_page])
        mla_off = 0
        idx_off = 0
        for lid in self.cfg.kv_source_layer_ids:
            cr = self.cfg.layer_compress_ratio(lid)
            q = self.cfg.page_tokens // cr
            valid_rows = t // cr
            mla_len = q * self.cfg.mla_bytes_per_token
            idx_len = q * self.cfg.index_k_bytes_per_token
            if lid in self.mla_latent_caches:
                copy_planar_page_prefix(
                    src_mla_flat[mla_off : mla_off + mla_len],
                    self.mla_latent_caches[lid][dst_mla_page],
                    rows_per_page=q,
                    valid_rows=valid_rows,
                    data_bytes_per_row=ops.NVFP4_DATA_BYTES,
                    scale_bytes_per_row=ops.NVFP4_SCALE_BYTES,
                    zero_unused=zero_unused,
                )
            if lid in self.index_k_caches:
                copy_planar_page_prefix(
                    src_idx_flat[idx_off : idx_off + idx_len],
                    self.index_k_caches[lid][dst_idx_page].view(-1),
                    rows_per_page=q,
                    valid_rows=valid_rows,
                    data_bytes_per_row=64,
                    scale_bytes_per_row=4,
                    zero_unused=zero_unused,
                )
            mla_off += mla_len
            idx_off += idx_len

    def workspace_bytes(self) -> int:
        total = 0
        for t in self.swa_rings:
            total += t.numel() * t.element_size()
        for d in (
            self.c2_pending_latent,
            self.c2_pending_gate,
            self.c2_pending_pos,
            self.c2_pending_scratch_latent,
            self.c2_pending_scratch_gate,
            self.c2_pending_scratch_pos,
            self.c2_ckpt_latent,
            self.c2_ckpt_gate,
            self.c2_ckpt_pos,
        ):
            for t in d.values():
                total += t.numel() * t.element_size()
        for t in (
            self.swa_early_valid_begin,
            self.swa_early_valid_end,
            self.swa_late_valid_begin,
            self.swa_late_valid_end,
            self.swa_draft_valid_begin,
            self.swa_draft_valid_end,
            self._verify_base,
            self.engram_lookback,
            self.topk_indices_buffer,
            self.topk_positions_buffer,
            self.topk_counts_buffer,
            self.candidate_block_buffer,
            self.shared_scratch,
            self.graph_page_table,
            self.slot_page_table_mla,
            self.slot_page_table_idx,
            self.slot_page_counts,
            self.slot_page_counts_idx,
            self.last_sampled_tokens,
            self.draft_tokens,
            self.draft_q_stats,
            self.draft_q_logits,
            self.rng_seed,
            self.rng_counter,
            self._handoff_layer_beg,
            self._handoff_layer_end,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        for triple in self.index_k_envelopes.values():
            for t in triple:
                total += t.numel() * t.element_size()
        return total
