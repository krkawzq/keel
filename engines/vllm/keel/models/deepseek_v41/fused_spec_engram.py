# SPDX-License-Identifier: Apache-2.0
"""Engram-pipelined single-graph FusedSpec (B=1..8) zero-copy handoff coordinator.

Bridges GPU-resident SpecDraft outputs directly to the persistent C++
``Record272Store::async_thread`` inside a single CUDA Graph without host D2H
stalls, while keeping ``workspace.engram_lookback`` bit-exact on-device across
consecutive Depth-2 FusedSpec steps:

1. Host enqueues a stream-ordered H2D update of ``target_seq_dev`` (from a
   double-buffered pinned scalar) and submits a fused-handoff job to
   ``Record272Store::async_thread`` before ``graph.replay()``.
2. Inside the single FusedSpec CUDA Graph, right after SpecDraft completes,
   1-CTA ``engram_publish_fused_handoff`` writes the compact ``FusedEngramHandoff``
   struct (384 B, 64 B aligned, ring-indexed by ``seq % num_slots``) to zero-copy
   pinned memory, executes ``__threadfence_system()``, and publishes ``seq`` via
   ``st.release.sys.global.u32``.
3. CPU ``Record272Store::async_thread`` wakes on ``seq``, gathers ``lid=1`` into
   ``engram_ctrl._rec272_rows_pin`` while GPU runs Layer 0, release-stores
   ``ready_flags_pin[0] = seq``, then gathers ``lid=14`` while GPU runs Layers
   1..13 and release-stores ``ready_flags_pin[1] = seq``.
4. Inside Verify Commit, ``commit_verify_engram_lookback`` shifts the committed
   ``1 + accepted_counts[b]`` tokens into ``workspace.engram_lookback[slot]``
   on-device so the next Depth-2 FusedSpec step reads the exact 3-token lookback
   without waiting for host D2H.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from vllm.keel.runtime.diagnostics import attach_cleanup_error

from . import ops

logger = logging.getLogger(__name__)

FUSED_ENGRAM_MAX_REQS = 8
FUSED_ENGRAM_MAX_VW = 6
FUSED_ENGRAM_LOOKBACK_DEPTH = 3
FUSED_ENGRAM_SLOT_BYTES = 384
FUSED_ENGRAM_DEFAULT_SLOTS = 2
_FUSED_ENGRAM_DEFAULT_TIMEOUT_MS = 30000
_SEQ_WRAP_LIMIT = 0x7FFF_FFFE
_READY_FLAG_ERROR_BIT = 0x8000_0000
_READY_FLAG_SEQ_MASK = 0x7FFF_FFFF

_NATIVE_CHECKED = False
_OP_PUBLISH_HANDOFF: Any = None
_OP_SUBMIT_FUSED_HANDOFF: Any = None
_OP_ABORT_FUSED: Any = None
_OP_COMMIT_VERIFY_LOOKBACK: Any = None


def _ensure_native_ops() -> None:
    global _NATIVE_CHECKED
    global _OP_PUBLISH_HANDOFF
    global _OP_SUBMIT_FUSED_HANDOFF
    global _OP_ABORT_FUSED
    global _OP_COMMIT_VERIFY_LOOKBACK
    if _NATIVE_CHECKED:
        return
    ops.has_native_lm_head_forward()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is not None:
        _OP_PUBLISH_HANDOFF = getattr(ns, "engram_publish_fused_handoff", None)
        _OP_SUBMIT_FUSED_HANDOFF = getattr(
            ns, "engram_record272_submit_fused_handoff", None
        )
        _OP_ABORT_FUSED = getattr(ns, "engram_record272_abort_fused", None)
        _OP_COMMIT_VERIFY_LOOKBACK = getattr(ns, "commit_verify_engram_lookback", None)
    _NATIVE_CHECKED = True


def has_native_fused_spec_engram_ops() -> bool:
    """Return True when all four native FusedSpec-Engram C++/CUDA ops are loaded."""
    _ensure_native_ops()
    return (
        _OP_PUBLISH_HANDOFF is not None
        and _OP_SUBMIT_FUSED_HANDOFF is not None
        and _OP_ABORT_FUSED is not None
        and _OP_COMMIT_VERIFY_LOOKBACK is not None
    )


def fused_spec_engram_enabled() -> bool:
    """Feature gate ``KEEL_DEEPSEEK_V41_FUSED_SPEC_ENGRAM`` (opt-in, default ``0``)."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_FUSED_SPEC_ENGRAM", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def record272_worker_ready(ctrl: Any) -> bool:
    """Check the shared native lookup contract for Split and Fused Verify."""
    from . import engram

    lookup = getattr(ctrl, "_record272_lookup", None)
    hasher = getattr(lookup, "hasher", None)
    return bool(
        getattr(ctrl, "enabled", False)
        and getattr(ctrl, "has_record272_lookup", False)
        and (getattr(lookup, "_native_handle", 0) or 0) > 0
        and hasher is not None
        and getattr(hasher, "layer_ids", ())
        and tuple(hasher.layer_ids) == tuple(ctrl.layer_ids)
        and hasher.n_hash_cols == ctrl.n_hash_cols > 0
        and hasher.head_dim == ctrl.head_dim == 256
        and 0 < hasher.lookback_depth <= FUSED_ENGRAM_LOOKBACK_DEPTH
        and getattr(ctrl, "_rec272_rows_pin", None) is not None
        and getattr(ctrl, "_rec272_mask_pin", None) is not None
        and getattr(ctrl, "_rec272_ready_flags_pin", None) is not None
        and ctrl._rec272_ready_flags_pin.numel() >= len(ctrl.layer_ids)
        and engram._NATIVE_RECORD272_SUBMIT_ASYNC is not None
        and engram._NATIVE_RECORD272_WAIT_ASYNC is not None
        and engram._NATIVE_ENGRAM_WAIT_DEQUANT is not None
    )


def fused_spec_engram_timeout_ms() -> int:
    """Hard spin timeout (ms) for ``Record272Store::async_thread`` handoff polling."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_FUSED_ENGRAM_TIMEOUT_MS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _FUSED_ENGRAM_DEFAULT_TIMEOUT_MS


def publish_fused_engram_handoff(
    req_slot_ids: torch.Tensor,
    device_req_count: torch.Tensor,
    anchors: torch.Tensor,
    draft_tokens: torch.Tensor,
    ws_engram_lookback: torch.Tensor,
    resolved_pos: torch.Tensor,
    target_seq_dev: torch.Tensor,
    handoff_slab_pin: torch.Tensor,
    verify_width: int,
    *,
    num_slots: int = FUSED_ENGRAM_DEFAULT_SLOTS,
    vocab_size: int = 0,
    anchors_by_slot: bool = False,
    drafts_by_slot: bool = False,
    gather_flags: torch.Tensor | None = None,
    ws_draft_ve: torch.Tensor | None = None,
    out_num_active_dev: torch.Tensor | None = None,
) -> None:
    """Launch 1-CTA GPU -> pinned host ``FusedEngramHandoff`` publisher."""
    _ensure_native_ops()
    if _OP_PUBLISH_HANDOFF is None:
        raise RuntimeError(
            "Native keel_deepseek_v41.engram_publish_fused_handoff is unavailable"
        )
    _OP_PUBLISH_HANDOFF(
        req_slot_ids,
        device_req_count,
        anchors,
        draft_tokens,
        ws_engram_lookback,
        resolved_pos,
        target_seq_dev,
        handoff_slab_pin,
        int(verify_width),
        int(num_slots),
        int(vocab_size),
        bool(anchors_by_slot),
        bool(drafts_by_slot),
        gather_flags,
        ws_draft_ve,
        out_num_active_dev,
    )


def submit_fused_engram_handoff(
    handle: int,
    handoff_slab_pin: torch.Tensor,
    out_rows: torch.Tensor,
    out_mask: torch.Tensor | None,
    ready_flags: torch.Tensor,
    target_seq: int,
    *,
    num_slots: int = FUSED_ENGRAM_DEFAULT_SLOTS,
    abort_flag: torch.Tensor | None = None,
    timeout_ms: int = 0,
) -> int:
    """Enqueue a zero-copy GPU handoff poll + pipelined Record272 gather job."""
    _ensure_native_ops()
    if _OP_SUBMIT_FUSED_HANDOFF is None:
        raise RuntimeError(
            "Native keel_deepseek_v41.engram_record272_submit_fused_handoff is unavailable"
        )
    eff_timeout = int(timeout_ms) if timeout_ms > 0 else fused_spec_engram_timeout_ms()
    return int(
        _OP_SUBMIT_FUSED_HANDOFF(
            int(handle),
            handoff_slab_pin,
            out_rows,
            out_mask,
            ready_flags,
            int(target_seq),
            int(num_slots),
            abort_flag,
            eff_timeout,
        )
    )


def abort_fused_engram_handoff(handle: int) -> int:
    """Bump the Record272Store abort epoch to immediately unblock spinning jobs."""
    _ensure_native_ops()
    if _OP_ABORT_FUSED is None:
        return 0
    return int(_OP_ABORT_FUSED(int(handle)))


def commit_verify_engram_lookback(
    req_slot_ids: torch.Tensor,
    query_spans: torch.Tensor,
    input_ids: torch.Tensor,
    accepted_counts: torch.Tensor,
    engram_lookback: torch.Tensor,
    device_req_count: torch.Tensor | None = None,
    ready_flags_pin: torch.Tensor | None = None,
    target_seq_dev: torch.Tensor | None = None,
) -> None:
    """Shift the anchor and accepted drafts into the GPU lookback window."""
    _ensure_native_ops()
    if _OP_COMMIT_VERIFY_LOOKBACK is None:
        raise RuntimeError(
            "Native keel_deepseek_v41.commit_verify_engram_lookback is unavailable"
        )
    if ready_flags_pin is not None or target_seq_dev is not None:
        _OP_COMMIT_VERIFY_LOOKBACK(
            req_slot_ids,
            query_spans,
            input_ids,
            accepted_counts,
            engram_lookback,
            device_req_count,
            ready_flags_pin,
            target_seq_dev,
        )
    else:
        _OP_COMMIT_VERIFY_LOOKBACK(
            req_slot_ids,
            query_spans,
            input_ids,
            accepted_counts,
            engram_lookback,
            device_req_count,
        )


def _alloc_aligned_pinned_slab(
    num_slots: int, pin_memory: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a 64-byte-aligned ``[num_slots, 384]`` uint8 pinned buffer.

    Returns the backing storage and its aligned view.
    """
    need_bytes = int(num_slots) * FUSED_ENGRAM_SLOT_BYTES
    buf = torch.zeros((need_bytes,), dtype=torch.uint8, pin_memory=pin_memory)
    if (buf.data_ptr() & 63) == 0:
        return buf, buf.view(num_slots, FUSED_ENGRAM_SLOT_BYTES)
    backing = torch.zeros((need_bytes + 64,), dtype=torch.uint8, pin_memory=pin_memory)
    rem = backing.data_ptr() & 63
    off = (64 - rem) & 63
    view = backing.narrow(0, off, need_bytes).view(num_slots, FUSED_ENGRAM_SLOT_BYTES)
    return backing, view


def sync_host_lookback_after_fused_commit(
    workspace: Any,
    slot: int,
    committed_tokens: Sequence[int],
    *,
    truncated: bool = False,
) -> None:
    """Update the host lookback mirror after FusedSpec D2H.

    When ``truncated`` is False, GPU ``commit_verify_engram_lookback`` already
    advanced ``workspace.engram_lookback[slot]`` on-device; discarding ``slot``
    from ``workspace._engram_lookback_dirty`` prevents a subsequent host flush
    from overwriting a Depth-2 overlapped successor's newer GPU lookback row.
    """
    if not committed_tokens:
        return
    if hasattr(workspace, "update_engram_lookback"):
        depth = workspace.lookback_depth
        if len(committed_tokens) < depth:
            # Partial frontier restores can store the oldest token at index 0.
            row = workspace._engram_lookback_host[int(slot)]
            valid = [tok for tok in row if tok >= 0]
            row[:] = [-1] * (depth - len(valid)) + valid
        workspace.update_engram_lookback(int(slot), list(committed_tokens))
        if not truncated:
            dirty = getattr(workspace, "_engram_lookback_dirty", None)
            if isinstance(dirty, set):
                dirty.discard(int(slot))


@dataclass
class FusedSpecEngramStepToken:
    """Tracks one in-flight FusedSpec-Engram handoff submission for cleanup/abort."""

    seq: int
    slot_idx: int
    job_id: int
    store_handle: int
    lookup: Any
    engram_ctrl: Any
    replayed: bool = False
    checked: bool = False
    error: Exception | None = None


class FusedSpecEngramCoordinator:
    """Manages double-buffered pinned handoff state and Record272 async lifecycle.

    Ownership & concurrency invariants:
    - ``handoff_slab_pin`` holds ``num_slots`` (default 2) 64-byte-aligned 384 B
      slots indexed by ``seq % num_slots`` so Depth-2 consecutive FusedSpec steps
      never overwrite an in-flight handoff slot.
    - ``target_seq_dev`` and ``num_active_dev`` live in GPU device memory and are
      updated via stream-ordered non-blocking H2D copies from double-buffered
      pinned staging scalars (``_seq_pin[slot]``, ``_nact_pin[slot]``), so Depth-2
      enqueue never clobbers the predecessor graph's sequence number on GPU.
    - ``engram_ctrl._rec272_seq`` is shared across Split Verify and FusedSpec so
      ``ready_flags_pin`` stays strictly monotonic across mode transitions.
    - A single controller owns the shared rows and ready flags. Drain its previous
      reader before reusing staging or cancelling the current store epoch.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        num_slots: int = FUSED_ENGRAM_DEFAULT_SLOTS,
        timeout_ms: int = 0,
    ) -> None:
        if num_slots < 2:
            raise ValueError(
                f"num_slots must be >= 2 for Depth-2 safety, got {num_slots}"
            )
        self.device = device
        self.num_slots = int(num_slots)
        self.timeout_ms = (
            int(timeout_ms) if timeout_ms > 0 else fused_spec_engram_timeout_ms()
        )
        is_cuda = device.type == "cuda"

        self._slab_backing, self.handoff_slab_pin = _alloc_aligned_pinned_slab(
            self.num_slots, pin_memory=is_cuda
        )
        self.target_seq_dev = torch.zeros((1,), dtype=torch.int32, device=device)
        self.num_active_dev = torch.zeros((1,), dtype=torch.int32, device=device)

        self._seq_pin: list[torch.Tensor] = [
            torch.zeros((1,), dtype=torch.int32, pin_memory=is_cuda)
            for _ in range(self.num_slots)
        ]
        self._nact_pin: list[torch.Tensor] = [
            torch.zeros((1,), dtype=torch.int32, pin_memory=is_cuda)
            for _ in range(self.num_slots)
        ]
        self._h2d_events: list[torch.cuda.Event | None] = [
            torch.cuda.Event() if is_cuda else None for _ in range(self.num_slots)
        ]
        self._h2d_used: list[bool] = [False] * self.num_slots

        self._last_seq = 0
        self._capture_ptrs: tuple[int, ...] | None = None
        self._bound_ready_flags_pin: torch.Tensor | None = None
        self._last_store_handle: int = 0
        self._last_lookup: Any = None
        self._last_ctrl: Any = None
        self._pending: FusedSpecEngramStepToken | None = None
        self.reload_failure_count: int = 0
        self.handoff_timeout_count: int = 0
        self.cleanup_failure_count: int = 0

    def is_eligible(self, engram_ctrl: Any) -> bool:
        """Return True if FusedSpec-Engram is enabled and all runtime deps are ready."""
        if self.device.type != "cuda":
            return False
        if not fused_spec_engram_enabled() or not has_native_fused_spec_engram_ops():
            return False
        if not record272_worker_ready(engram_ctrl):
            return False
        if self._capture_ptrs is not None:
            return self._capture_ptrs == self._staging_ptrs(engram_ctrl)
        return True

    @staticmethod
    def _staging_ptrs(ctrl: Any) -> tuple[int, ...]:
        return (
            ctrl._rec272_rows_pin.data_ptr(),
            ctrl._rec272_mask_pin.data_ptr(),
            ctrl._rec272_ready_flags_pin.data_ptr(),
        )

    def _check_staging(self, ctrl: Any) -> None:
        ptrs = self._staging_ptrs(ctrl)
        if self._capture_ptrs is None:
            self._capture_ptrs = ptrs
        elif self._capture_ptrs != ptrs:
            raise RuntimeError("Record272 staging changed, recapture fused graphs")

    def reset_for_capture(self, engram_ctrl: Any) -> None:
        """Disable the publisher and wait nodes for graph warmup."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Bind fused Engram before entering CUDA Graph capture")
        engram_ctrl._acquire_record272_staging()
        engram_ctrl._ensure_rec272_pin_buffers(
            max(
                FUSED_ENGRAM_MAX_REQS * FUSED_ENGRAM_MAX_VW,
                int(engram_ctrl.max_batch_tokens),
            )
        )
        self._check_staging(engram_ctrl)
        self.target_seq_dev.zero_()
        self.num_active_dev.zero_()

    @contextmanager
    def bind_capture_context(self, engram_ctrl: Any) -> Iterator[None]:
        """Bind stream-ordered GPU seq/active scalars during FusedSpec graph capture.

        Inside ``engram.py:launch_wkv_async``, ``engram_wait_and_dequant_pinned``
        and ``engram_wait_and_packed_to_fp8_k128_pinned`` accept CUDA device tensors
        natively via ``resolve_device_accessible_ptr``. Temporarily pointing
        ``_rec272_target_seq_pin`` and ``_rec272_num_active_pin`` to this
        coordinator's GPU scalars during ``try_capture_bucket`` bakes stream-ordered
        GPU addresses into the FusedSpec graph while leaving Split Verify graphs
        untouched after exit.
        """
        self.reset_for_capture(engram_ctrl)
        prev_seq = getattr(engram_ctrl, "_rec272_target_seq_pin", None)
        prev_nact = getattr(engram_ctrl, "_rec272_num_active_pin", None)
        prev_pend = bool(getattr(engram_ctrl, "_rec272_async_pending", False))
        prev_bound_flags = self._bound_ready_flags_pin
        ready_flags = getattr(engram_ctrl, "_rec272_ready_flags_pin", None)
        layer_ids = getattr(engram_ctrl, "layer_ids", None)
        if (
            ready_flags is not None
            and layer_ids is not None
            and 0 < len(layer_ids) < int(ready_flags.numel())
        ):
            ready_flags = ready_flags[: len(layer_ids)]
        engram_ctrl._rec272_target_seq_pin = self.target_seq_dev
        engram_ctrl._rec272_num_active_pin = self.num_active_dev
        engram_ctrl._rec272_async_pending = True
        self._bound_ready_flags_pin = ready_flags
        try:
            yield
        finally:
            self._bound_ready_flags_pin = prev_bound_flags
            engram_ctrl._rec272_target_seq_pin = prev_seq
            engram_ctrl._rec272_num_active_pin = prev_nact
            engram_ctrl._rec272_async_pending = prev_pend

    def emit_publish_in_graph(
        self,
        *,
        bufs_d: Any,
        workspace: Any,
        verify_width: int,
        vocab_size: int = 0,
    ) -> None:
        """Emit the GPU handoff publisher after the draft."""
        if workspace.lookback_depth != FUSED_ENGRAM_LOOKBACK_DEPTH:
            raise ValueError("Fused Engram requires a three-token workspace history")
        publish_fused_engram_handoff(
            req_slot_ids=bufs_d.req_slot_ids,
            device_req_count=bufs_d.device_requests,
            anchors=bufs_d.anchors,
            draft_tokens=bufs_d.draft_tokens_out,
            ws_engram_lookback=workspace.engram_lookback,
            resolved_pos=bufs_d.anchor_positions,
            target_seq_dev=self.target_seq_dev,
            handoff_slab_pin=self.handoff_slab_pin,
            verify_width=verify_width,
            num_slots=self.num_slots,
            vocab_size=vocab_size,
            anchors_by_slot=False,
            drafts_by_slot=False,
            gather_flags=None,
            ws_draft_ve=None,
            out_num_active_dev=self.num_active_dev,
        )

    def emit_commit_lookback_in_graph(
        self,
        *,
        bufs_v: Any,
        workspace: Any,
    ) -> None:
        """Capture the device lookback commit after Verify acceptance."""
        # Warmup runs the body eagerly and its slot snapshot excludes lookback.
        if not torch.cuda.is_current_stream_capturing():
            return
        commit_verify_engram_lookback(
            req_slot_ids=bufs_v.req_slot_ids,
            query_spans=bufs_v.query_spans,
            input_ids=bufs_v.input_ids,
            accepted_counts=bufs_v.verify_out[0],
            engram_lookback=workspace.engram_lookback,
            device_req_count=bufs_v.device_requests,
            ready_flags_pin=self._bound_ready_flags_pin,
            target_seq_dev=(
                self.target_seq_dev if self._bound_ready_flags_pin is not None else None
            ),
        )

    def flush_dirty_lookback_if_needed(
        self,
        workspace: Any,
        member_slots: Sequence[int],
    ) -> None:
        """Ensure device ``workspace.engram_lookback`` reflects any host-side edits.

        Zero-cost no-op on consecutive FusedSpec steps once host lookback sync
        uses ``sync_host_lookback_after_fused_commit(..., truncated=False)``.
        """
        dirty = getattr(workspace, "_engram_lookback_dirty", None)
        if not dirty:
            return
        if any(int(s) in dirty for s in member_slots):
            workspace.flush_engram_lookback()

    def prepare_and_submit_step(
        self,
        *,
        engram_ctrl: Any,
        workspace: Any,
        member_slots: Sequence[int],
        num_reqs: int,
        verify_width: int,
    ) -> FusedSpecEngramStepToken:
        """Prepare stream-ordered GPU seq/active and enqueue the C++ handoff poll.

        Must be called immediately BEFORE ``runner.replay(...)``. If ``replay``
        raises or is skipped, callers MUST call ``abort_step(token)`` to unblock
        the background worker cleanly.
        """
        if not (1 <= num_reqs <= FUSED_ENGRAM_MAX_REQS):
            raise ValueError(
                f"Expected 1..{FUSED_ENGRAM_MAX_REQS} requests, got {num_reqs}"
            )
        if not (2 <= verify_width <= FUSED_ENGRAM_MAX_VW):
            raise ValueError(
                f"Expected verify width 2..{FUSED_ENGRAM_MAX_VW}, got {verify_width}"
            )
        lookup = getattr(engram_ctrl, "_record272_lookup", None)
        if lookup is None or int(getattr(lookup, "_native_handle", 0)) <= 0:
            raise RuntimeError("No native Record272ShmLookup attached to engram_ctrl")
        store_handle = int(lookup._native_handle)

        if len(member_slots) != num_reqs or len(set(member_slots)) != num_reqs:
            raise ValueError("Fused Engram requires one distinct slot per request")
        if any(s < 0 or s >= workspace.max_seqs for s in member_slots):
            raise ValueError("Fused Engram slot outside workspace")
        # A Depth-2 successor reuses the ready flags before host retirement.
        if self._pending is not None:
            self.finish_step(self._pending)
        engram_ctrl._acquire_record272_staging()
        self.flush_dirty_lookback_if_needed(workspace, member_slots)

        num_tokens = int(num_reqs) * int(verify_width)
        engram_ctrl._ensure_rec272_pin_buffers(
            max(num_tokens, FUSED_ENGRAM_MAX_REQS * FUSED_ENGRAM_MAX_VW)
        )
        assert engram_ctrl._rec272_rows_pin is not None
        assert engram_ctrl._rec272_mask_pin is not None
        assert engram_ctrl._rec272_ready_flags_pin is not None
        self._check_staging(engram_ctrl)

        # Share `engram_ctrl._rec272_seq` so ready_flags stay strictly monotonic
        # across interleaved FusedSpec and Split Verify steps.
        next_seq = int(getattr(engram_ctrl, "_rec272_seq", 0)) + 1
        if next_seq >= _SEQ_WRAP_LIMIT:
            engram_ctrl._rec272_ready_flags_pin.zero_()
            next_seq = 1
        # Split Verify can independently wrap the shared sequence counter.
        if next_seq <= self._last_seq:
            self.handoff_slab_pin.zero_()
        self._last_seq = next_seq
        engram_ctrl._rec272_seq = next_seq
        slot_idx = next_seq % self.num_slots

        # Fence only the 4-byte H2D scalar copy from `num_slots` steps ago before reuse.
        ev = self._h2d_events[slot_idx]
        if self._h2d_used[slot_idx] and ev is not None and not ev.query():
            ev.synchronize()

        self._seq_pin[slot_idx][0] = next_seq
        self._nact_pin[slot_idx][0] = num_tokens
        self.target_seq_dev.copy_(self._seq_pin[slot_idx], non_blocking=True)
        self.num_active_dev.copy_(self._nact_pin[slot_idx], non_blocking=True)
        if ev is not None:
            ev.record(torch.cuda.current_stream(self.device))
            self._h2d_used[slot_idx] = True

        job_id = submit_fused_engram_handoff(
            store_handle,
            self.handoff_slab_pin,
            engram_ctrl._rec272_rows_pin,
            engram_ctrl._rec272_mask_pin,
            engram_ctrl._rec272_ready_flags_pin,
            next_seq,
            num_slots=self.num_slots,
            timeout_ms=self.timeout_ms,
        )
        engram_ctrl._rec272_last_job_id = job_id
        engram_ctrl._rec272_job_owner = lookup
        engram_ctrl._rec272_async_pending = True
        self._last_store_handle = store_handle
        self._last_lookup = lookup
        self._last_ctrl = engram_ctrl

        return FusedSpecEngramStepToken(
            seq=next_seq,
            slot_idx=slot_idx,
            job_id=job_id,
            store_handle=store_handle,
            lookup=lookup,
            engram_ctrl=engram_ctrl,
            replayed=False,
        )

    def mark_replayed(self, token: FusedSpecEngramStepToken) -> None:
        """Record that ``graph.replay()`` was submitted on the CUDA stream."""
        token.engram_ctrl.record272_reads_submitted()
        token.replayed = True
        self._pending = token

    def finish_step(self, token: FusedSpecEngramStepToken) -> None:
        """Check worker errors at retirement before publishing any replay results."""
        if not token.replayed:
            raise RuntimeError("Cannot retire a fused step before replay")
        if token.error is not None:
            raise token.error
        if token.checked:
            return
        ctrl = token.engram_ctrl
        if (
            ctrl._rec272_last_job_id != token.job_id
            or ctrl._rec272_job_owner is not token.lookup
        ):
            raise RuntimeError("Fused Engram lost ownership of unchecked staging")
        try:
            ctrl.wait_async_record272_step(token.job_id)
            flags = getattr(ctrl, "_rec272_ready_flags_pin", None)
            n_layers = len(ctrl.layer_ids)
            if flags is None or not n_layers or flags.numel() < n_layers:
                raise RuntimeError("Missing Fused Engram ready flags")
            expected = int(token.seq) & _READY_FLAG_SEQ_MASK
            for raw in flags[:n_layers].tolist():
                uval = int(raw) & 0xFFFF_FFFF
                if (uval & _READY_FLAG_ERROR_BIT) or uval != expected:
                    raise RuntimeError(
                        f"Fused Engram step seq={expected} failed "
                        f"(ready_flag=0x{uval:08x})"
                    )
            token.checked = True
        except Exception as exc:
            token.error = exc
            try:
                is_timeout = (
                    "timeout" in type(exc).__name__.lower()
                    or "timed out" in str(exc).lower()
                )
            except BaseException:
                is_timeout = "timeout" in type(exc).__name__.lower()
            if is_timeout:
                self.handoff_timeout_count += 1
            raise
        finally:
            if self._pending is token:
                self._pending = None

    def abort_step(self, token: FusedSpecEngramStepToken | None) -> None:
        """Unblock and drain an aborted/failed FusedSpec-Engram handoff submission."""
        if token is None or token.replayed:
            return
        ctrl = token.engram_ctrl
        if (
            ctrl._rec272_last_job_id != token.job_id
            or ctrl._rec272_job_owner is not token.lookup
        ):
            return
        try:
            abort_fused_engram_handoff(token.store_handle)
            ctrl.wait_async_record272_step(token.job_id)
        finally:
            # Replay may have enqueued GPU work before raising.
            ctrl.record272_reads_submitted()

    def abort_all(self, engram_ctrl: Any = None) -> None:
        """Abort any active fused handoff job during shutdown or error recovery."""
        ctrl = self._last_ctrl if self._last_ctrl is not None else engram_ctrl
        try:
            if self._last_store_handle > 0 and (
                getattr(self._last_lookup, "_native_handle", -1)
                == self._last_store_handle
            ):
                abort_fused_engram_handoff(self._last_store_handle)
            if ctrl is not None:
                ctrl.wait_async_record272_step()
        finally:
            self._pending = None
            if ctrl is not None:
                if ctrl._rec272_read_done is not None:
                    ctrl._rec272_read_done.synchronize()
                ctrl._rec272_async_pending = False

    @contextmanager
    def step_guard(
        self,
        *,
        engram_ctrl: Any,
        workspace: Any,
        member_slots: Sequence[int],
        num_reqs: int,
        verify_width: int,
    ) -> Iterator[FusedSpecEngramStepToken]:
        """Abort the handoff if replay fails. Call finish_step at retirement."""
        token = self.prepare_and_submit_step(
            engram_ctrl=engram_ctrl,
            workspace=workspace,
            member_slots=member_slots,
            num_reqs=num_reqs,
            verify_width=verify_width,
        )
        try:
            yield token
        except BaseException as primary_exc:
            if not token.replayed:
                try:
                    self.abort_step(token)
                except BaseException as cleanup_exc:
                    self.cleanup_failure_count += 1
                    attach_cleanup_error(
                        primary_exc, cleanup_exc, "fused_engram_abort_step"
                    )
                    logger.warning(
                        "Fused Engram abort_step cleanup failed (%s); "
                        "preserving primary (%s)",
                        type(cleanup_exc).__name__,
                        type(primary_exc).__name__,
                    )
            raise
        if not token.replayed:
            self.abort_step(token)
            raise RuntimeError("Fused Engram step exited without a replay")
