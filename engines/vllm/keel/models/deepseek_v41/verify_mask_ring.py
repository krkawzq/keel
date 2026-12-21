# SPDX-License-Identifier: Apache-2.0
"""Pinned and shared grammar mask publication for speculative verification."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.keel.runtime.grammar import (
    RING_MASK,
    RING_SLOTS,
    TP_STALL_TIMEOUT_S,
    GrammarBatch,
    OverlappedSoMaskRing,
    SharedVerifyGrammarArena,
    SoMaskBuffer,
    _Cancellation,
    _wait,
)
from vllm.keel.runtime.slot_table import hint_bans
from vllm.keel.runtime.tracing import current_step_trace

from . import ops
from .constraint_device import preview_bans
from .step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
)

logger = logging.getLogger(__name__)


class VerifyMaskRing(OverlappedSoMaskRing):
    """Expose the pinned slots as one table for graph-stable indexed reads.

    When ``shared_arena`` is attached on TP>1, Rank 0 computes host anchor and
    speculative tail masks once over the full vocabulary and publishes per-rank
    slices into the shared POSIX arena; Follower ranks attach zero-copy views
    and wait on atomic sequence words without running host grammar traversal.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        max_reqs: int,
        local_width: int,
        *,
        pin_memory: bool = True,
        shared_arena: SharedVerifyGrammarArena | None = None,
        owns_shared_arena: bool = False,
    ) -> None:
        rows = max_reqs * ops.MAX_VERIFY_WIDTH
        words = (local_width + 31) // 32
        super().__init__(rows, words, max_reqs, pin_memory=pin_memory)
        self._shared_arena = shared_arena
        self._owns_shared_arena = bool(owns_shared_arena and shared_arena is not None)
        self.truncate_host_drafts = False
        self._slot_seqs = [0] * RING_SLOTS
        self._slot_publications: list[Future[None] | None] = [None] * RING_SLOTS
        self._ack_jobs: list[Future[None] | None] = [None] * RING_SLOTS
        if self.is_shared_follower:
            self._acks = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="keel-mask-ack"
            )
        pin = self.slots[0].bitmask_pin.is_pinned()
        if shared_arena is not None:
            if (
                shared_arena.spec.max_reqs != max_reqs
                or shared_arena.spec.max_rows != rows
                or shared_arena.shard_words != words
            ):
                raise ValueError("shared verify grammar arena geometry mismatch")
            if shared_arena.rank == 0:
                # Watchers may overlap across slots, including anchor computation.
                full_words = (shared_arena.spec.vocab_size + 31) // 32
                self._anchor_masks = torch.empty(
                    (RING_SLOTS, max_reqs, full_words), dtype=torch.int32, device="cpu"
                )
                self._anchor_rows = self._anchor_masks.numpy()
                self._tail_masks = np.empty(
                    (RING_SLOTS, 4, ops.MAX_VERIFY_SPEC_TOKENS, full_words), dtype=np.int32
                )
                # Watchers may all be waiting for independent GPU publications.
                # Keep native preview lanes independent of that executor.
                self._previews = ThreadPoolExecutor(
                    max_workers=3, thread_name_prefix="keel-schema-preview"
                )
                self._host_drafts = np.empty(
                    (RING_SLOTS, max_reqs, ops.MAX_VERIFY_SPEC_TOKENS), dtype=np.int32
                )
                self._prefix_lock = threading.Lock()
                self._prefix_frozen = [False] * RING_SLOTS
            self.source_masks, self.source_active, self.source_forced = (
                shared_arena.rank_views()
            )
        else:
            # Separate host-suffix preview buffer up to MAX_VERIFY_SPEC_TOKENS
            # without altering the fixed 5-column neural MTP draft ring layout.
            self._local_host_drafts = np.empty(
                (RING_SLOTS, max_reqs, ops.MAX_VERIFY_SPEC_TOKENS), dtype=np.int32
            )
            self.source_masks = torch.empty(
                (RING_SLOTS * rows, words), dtype=torch.int32, pin_memory=pin
            )
            self.source_active = torch.zeros(
                RING_SLOTS * rows, dtype=torch.uint8, pin_memory=pin
            )
            self.source_forced = torch.full(
                (RING_SLOTS * rows,), -1, dtype=torch.int32, pin_memory=pin
            )
        self.ready = torch.zeros(1, dtype=torch.int64, pin_memory=pin)
        for i, slot in enumerate(self.slots):
            region = slice(i * rows, (i + 1) * rows)
            slot.bitmask_pin = self.source_masks[region]
            slot.row_mask_pin = self.source_active[region]
            slot.forced_tokens_pin = self.source_forced[region]
        if shared_arena is not None:
            # Draft reads the shared anchors directly. Verify must be able to
            # disable all shared reads on local cancellation, even if the owner
            # is still writing. Only the small row controls need private storage.
            self.source_active = torch.zeros(
                RING_SLOTS * rows, dtype=torch.uint8, pin_memory=pin
            )
            self.source_forced = torch.full(
                (RING_SLOTS * rows,), -1, dtype=torch.int32, pin_memory=pin
            )
            self._verify_active = self.source_active.numpy().reshape(RING_SLOTS, rows)
            self._verify_forced = self.source_forced.numpy().reshape(RING_SLOTS, rows)
        self.row_map = torch.full((rows,), -1, dtype=torch.int32)
        self._source_indices = np.arange(RING_SLOTS * rows, dtype=np.int32)
        self._live_rows = 0
        self._layout: dict[int, tuple] = {}
        self._pending: SoMaskBuffer | None = None
        self._validated_seq = 0
        self._cancelled_draft_seq = 0
        self._producer_ticket = 0
        self._producer_widths: dict[int, int] = {}
        self._staged_sequences: tuple[int, ...] = ()
        self._ack_after_fence = False
        self.publication: Future[None] | None = None
        self.sequence = 0

    @property
    def is_shared_follower(self) -> bool:
        return self._shared_arena is not None and self._shared_arena.rank > 0

    @property
    def is_shared_owner(self) -> bool:
        return self._shared_arena is not None and self._shared_arena.rank == 0

    def acknowledge_retired(self, step_seq: int | None = None) -> None:
        """Notify the shared arena owner that this follower has retired ``step_seq``."""
        arena = self._shared_arena
        if arena is None or not arena.rank:
            return
        for i, seq in enumerate(self._slot_seqs):
            if not seq or (step_seq is not None and seq != step_seq):
                continue
            self._wait_publication(i)
            event = self.slots[i].published
            if event is not None and not event.query():
                event.synchronize()
            if self.sequence == seq and self._pending is self.slots[i]:
                self.cancel_pending()
            if self._ack_jobs[i] is not None:
                self._join_ack(i)
                continue
            retired = self.slots[i].retired
            if (
                retired is not None and not retired.done()
                and threading.current_thread() not in self._watch_threads
            ):
                retired.result()
            arena.ack_slot(seq)
            self._slot_seqs[i] = 0

    def _join_ack(self, i):
        job = self._ack_jobs[i]
        if job is not None:
            job.result()
            self._ack_jobs[i] = None
            self._slot_seqs[i] = 0
            self._slot_publications[i] = None

    def _defer_ack(self, i):
        """Retire a detached lease even when the next SWMR request never arrives."""
        seq = self._slot_seqs[i]
        if not seq or self._ack_jobs[i] is not None:
            return
        publication = self._slot_publications[i]
        retired = self.slots[i].retired
        event = self.slots[i].published
        arena = self._shared_arena

        def retire():
            try:
                # Receipt retirement owns publication errors. No graph or watcher
                # may still access the mapping when we return it to the owner.
                if publication is not None:
                    publication.exception(timeout=TP_STALL_TIMEOUT_S)
                if retired is not None:
                    retired.exception(timeout=self._timeout)
                if event is not None:
                    deadline = time.monotonic() + self._timeout
                    while not event.query():
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"mask consumer did not retire seq={seq}")
                        time.sleep(0.0001)
                arena.ack_slot(seq)
            except BaseException:
                arena.abort()
                raise

        self._ack_jobs[i] = self._acks.submit(retire)

    def acknowledge_retired_nonblocking(self) -> None:
        """Release completed follower leases on the submission thread."""
        if not self.is_shared_follower:
            return
        for i, seq in enumerate(self._slot_seqs):
            buf = self.slots[i]
            publication = self._slot_publications[i]
            job = self._ack_jobs[i]
            if job is not None:
                if job.done():
                    self._join_ack(i)
                continue
            if not seq or buf is self._pending:
                continue
            if seq in self._staged_sequences:
                self._ack_after_fence = True
                continue
            if buf.published is None:
                continue
            if (
                (publication is not None and not publication.done())
                or (buf.retired is not None and not buf.retired.done())
                or not buf.published.query()
            ):
                self._defer_ack(i)
                continue
            self._shared_arena.ack_slot(seq)
            self._slot_publications[i] = None
            self._slot_seqs[i] = 0

    def _wait_publication(self, slot_idx: int) -> None:
        # A mixed callback can outlive the first worker. Its consumer owns
        # error propagation, but neither lease can be recycled before release.
        publication = self._slot_publications[slot_idx]
        if publication is not None and not publication.done():
            if threading.current_thread() in self._watch_threads:
                raise RuntimeError("cannot retire a pending publication on its watcher")
            publication.exception()
        if publication is not None:
            for i, other in enumerate(self._slot_publications):
                if i != slot_idx and other is publication:
                    event = self.slots[i].published
                    if event is not None and not event.query():
                        event.synchronize()
        self._slot_publications[slot_idx] = None

    def abort_publications(self) -> None:
        """Wake local and shared waiters while preserving in-flight GPU storage."""
        if self._shared_arena is not None:
            self._shared_arena.abort()
        self.discard_pending()
        for buf in self.slots:
            if buf.worker is not None and not buf.worker.done():
                buf.cancelled.set()

    @contextmanager
    def _producer(self, step_seq):
        # Let callbacks take the lock while draining the selected slot.
        buf = self.slot_for(step_seq)
        try:
            # The CUDA Graph expectation and Draft control tensors are int64.
            if not self._last_seq < step_seq < 1 << 63:
                raise ValueError("stale or exhausted Verify sequence")
            self._wait_publication(step_seq & RING_MASK)
            while True:
                with self._lock:
                    retired = buf.retired
                    if retired is None or retired.done():
                        yield
                        return
                    if threading.current_thread() in self._watch_threads:
                        raise RuntimeError("mask ring slot still in flight on watch thread")
                retired.result()
        except BaseException:
            if self._shared_arena is not None:
                if not self._closed.is_set():
                    logger.exception(
                        "verify grammar _producer failed rank=%d step_seq=%d",
                        self._shared_arena.rank,
                        step_seq,
                    )
                self._shared_arena.abort()
            raise

    def discard_pending(self, *, cancel: bool = False) -> None:
        pending = self._pending
        self._pending = None
        self._layout.clear()
        if cancel and pending is not None:
            self._cancelled_draft_seq = self.sequence
            pending.cancelled.set()
            if self.is_shared_follower:
                self._defer_ack(self.sequence & RING_MASK)
            if self.is_shared_owner and self.sequence > self._validated_seq:
                self._shared_arena.validate_cursors(
                    self.sequence, False, timeout_s=self._timeout
                )
                self._validated_seq = self.sequence

    def cancel_pending(self) -> None:
        self.discard_pending(cancel=True)

    def discard_verified_draft(self, states) -> None:
        """Release an unused preview when Verify bypasses host staging."""
        if self._pending is None or not self._producer_ticket:
            return
        for st in states:
            entry = self._layout.get(st.slot)
            if (
                entry is not None and entry[0] == st.ref
                and st.draft_ticket == self._producer_ticket
            ):
                self.cancel_pending()
                return

    def _begin_shared_follower(
        self, step_seq: int, count: int, rows: int, vocab_begin: int, local_w: int
    ) -> SoMaskBuffer:
        buf = self.slot_for(step_seq)
        if (
            self._closed.is_set()
            or not self._last_seq < step_seq < 1 << 64
            or count > len(buf.pinned_draft_in)
            or rows > len(buf.bitmask_pin)
            or not 0 <= vocab_begin < 2**31
            or not 0 < local_w < 2**31
            or (local_w + 31) // 32 != buf.bitmask_pin.shape[1]
        ):
            raise ValueError("invalid mask ring step or shape")
        if buf.retired is not None:
            buf.retired.result()
            buf.retired = None
        buf.worker = None
        if buf.published is not None and not buf.published.query():
            buf.published.synchronize()
        slot_idx = step_seq & RING_MASK
        self._join_ack(slot_idx)
        prev_seq = self._slot_seqs[slot_idx]
        if prev_seq > 0:
            self._shared_arena.ack_slot(prev_seq)
            self._slot_seqs[slot_idx] = 0
        buf.error = None
        buf.cancelled = _Cancellation()
        self._last_seq = step_seq
        self._store(buf.draft_step_seq_dev.data_ptr(), step_seq, 3)
        return buf

    @dataclass(slots=True)
    class _Preview:
        grammar_matcher: Any
        banned_tokens: tuple
        control_gate_spec: Any
        control_gate_state: int
        dynamic: tuple

        def dynamic_banned_tokens(self):
            return self.dynamic

        def allows_grammar_hint(self, token):
            return (
                token not in hint_bans(self.banned_tokens) and token not in self.dynamic
            )

    @classmethod
    def _snapshot(cls, st):
        st = getattr(st, "_base", st)
        session = st.grammar_matcher
        return cls._Preview(
            session.detached_cursor() if session is not None else None,
            st.banned_tokens, st.control_gate_spec, st.control_gate_state,
            st.dynamic_banned_tokens(),
        )

    def _publish_shared_anchors(self, slot_idx, buf, states, offsets):
        trace = current_step_trace.get()
        if trace is not None:
            started = time.perf_counter_ns()
        arena = self._shared_arena
        vocab = arena.spec.vocab_size
        flags = buf.row_mask_pin.numpy()
        forced = buf.forced_tokens_pin.numpy()
        rows = []
        seen = {}
        masks = self._anchor_masks[slot_idx]
        anchor_rows = self._anchor_rows[slot_idx]
        for st, row in zip(states, offsets, strict=True):
            session = st.grammar_matcher
            if session is None or not session.is_constrained():
                continue
            if session._vocab_size != vocab:
                raise ValueError("inconsistent grammar vocabulary")
            key = session._cursor_key() if len(states) >= 2 else None
            i = len(rows)
            if key is not None and key in seen:
                src, token = seen[key]
                anchor_rows[i] = anchor_rows[src]
            else:
                token = session.fill_anchor(masks, i)
                if key is not None:
                    seen[key] = (i, token)
            rows.append(row)
            # Empty support must reach the strict sampler as an active mask.
            flags[row] = 1
            if (
                0 <= token < vocab and st.allows_grammar_hint(token)
                and token not in preview_bans(st)
            ):
                forced[row] = token
        if rows:
            arena.scatter_full_rows(slot_idx, rows, anchor_rows[:len(rows)])
        if trace is not None:
            trace.metrics["grammar_anchor_us"] += (
                time.perf_counter_ns() - started
            ) / 1000

    def _submit_watcher(self, buf, step_seq, watch, fail):
        worker = buf.worker = Future()
        worker.set_running_or_notify_cancel()

        # Executor futures finish before their callbacks. The slot lease
        # includes the callback, even when the queued job never starts.
        retired = buf.retired = Future()
        retired.set_running_or_notify_cancel()

        def retire(job):
            try:
                job.result()
            except BaseException as exc:
                fail(exc)
            finally:
                if buf.cancelled.is_set() and buf.error is None:
                    buf.error = CancelledError("grammar publication cancelled")
                self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
                try:
                    worker.set_result(None)
                finally:
                    retired.set_result(None)

        try:
            job = self._watcher.submit(watch)
        except BaseException as exc:
            job = Future()
            job.set_exception(exc)
        job.add_done_callback(retire)

    def _arm_shared_owner(
        self,
        step_seq: int,
        slot_states,
        qlen_per_req,
        vocab_begin: int,
        local_w: int,
        *,
        host_tokens=None,
        indexed=True,
    ) -> SoMaskBuffer:
        arena = self._shared_arena
        assert arena is not None and arena.rank == 0
        max_n = (
            ops.MAX_VERIFY_WIDTH
            if host_tokens is not None
            else (ops.DRAFT_BLOCK_SIZE + 1)
        )
        if len(qlen_per_req) != len(slot_states) or any(
            not 1 <= n <= max_n for n in qlen_per_req
        ):
            raise ValueError(
                f"verify requires an anchor and at most {max_n - 1} drafts"
            )
        slot_idx = step_seq & RING_MASK
        offsets = []
        offset = 0
        for n in qlen_per_req:
            offsets.append(offset)
            offset += n
        arena.wait_slot_free(step_seq, timeout_s=self._timeout)
        buf = self._begin(
            step_seq, len(slot_states), offset, vocab_begin, local_w, arena=arena,
        )
        vocab = arena.spec.vocab_size
        host = self._host_drafts[slot_idx] if host_tokens is not None else None
        self._prefix_frozen[slot_idx] = False
        if host is None:
            self._publish_shared_anchors(slot_idx, buf, slot_states, offsets)
        else:
            snapshots = [self._snapshot(st) for st in slot_states]
            for i, (st, n, off) in enumerate(zip(snapshots, qlen_per_req, offsets)):
                host[i, : n - 1] = host_tokens[i][1:]
                if indexed and getattr(st.grammar_matcher, "_loop", None) is not None:
                    arena.prefixes[slot_idx, off] = self._loop_prefix(
                        st, host[i, : n - 1]
                    )
        arena.write_slot_meta(step_seq, slot_states, qlen_per_req)
        arena.publish_anchors(step_seq)

        truncate = self.truncate_host_drafts and indexed and host is None
        pending = []
        if host is None:
            for i, (st, n, off) in enumerate(zip(slot_states, qlen_per_req, offsets)):
                session = st.grammar_matcher
                if n <= 1 or session is None or session.is_terminated():
                    continue
                if (
                    not session.is_constrained()
                    and not st.is_constraint_active()
                    and not st.needs_trigger_preview(n - 1)
                ):
                    continue
                pending.append((self._snapshot(st), i, off, n))
        trace = current_step_trace.get()
        if trace is not None:
            field = "suffix_previews" if host is not None else "draft_previews"
            trace.metrics[field] = (
                sum(n > 1 for n in qlen_per_req) if host is not None else len(pending)
            )

        def fail_owner(exc):
            buf.error = exc
            buf.cancelled.set()
            try:
                # A validated Draft can already be consumed by Verify. Draft
                # itself may still be reading its anchors, so keep them intact.
                arena.publish_tail(
                    step_seq, failed=True, preserve_anchors=host is None
                )
            except BaseException:
                arena.abort()

        def watch_owner():
            if host is not None:
                started = time.perf_counter_ns()
                self._publish_shared_anchors(slot_idx, buf, snapshots, offsets)
                for i, (st, n, off) in enumerate(zip(snapshots, qlen_per_req, offsets)):
                    if n > 1 and st.grammar_matcher is not None:
                        pending.append((st, i, off, n))
                drafts = host
            else:
                if not _wait(
                    buf.draft_ready_seq.data_ptr(),
                    step_seq,
                    ctypes.addressof(buf.cancelled.word),
                    self._timeout,
                ):
                    raise CancelledError("grammar publication cancelled")
                drafts = buf.pinned_draft_in.numpy()
            flags = buf.row_mask_pin.numpy()
            forced = buf.forced_tokens_pin.numpy()
            seen = {}
            base = slot_idx * arena.spec.max_rows
            all_masks = arena._all_masks.numpy()
            tail_masks = self._tail_masks[slot_idx]
            native_rows = []
            copies = []
            for st, i, off, n in pending:
                if buf.cancelled.is_set():
                    raise CancelledError("grammar publication cancelled")
                session = st.grammar_matcher
                draft = drafts[i, : n - 1]
                if not session.is_constrained(draft):
                    continue
                if truncate and session.is_host_cursor and session.is_constrained():
                    prefix = session.self_loop_prefix_len(draft)
                    if prefix:
                        dst = slice(off + 1, off + prefix + 1)
                        all_masks[:, base + dst.start : base + dst.stop] = (
                            all_masks[:, base + off : base + off + 1]
                        )
                        flags[dst] = flags[off]
                        forced[dst] = forced[off]
                    # Draft can still be reading the anchor. Only write tail rows.
                    forced[off + prefix + 1 : off + n] = -2 - prefix
                    continue
                # A globally forced anchor gives every other first draft
                # zero acceptance probability, independent of the shard.
                if forced[off] >= 0 and forced[off] != draft[0]:
                    continue
                # Dense callers inspect every valid continuation. Only the
                # indexed sampler guarantees truncation at a gate or rejection.
                end = self._reachable(st, draft) if indexed else len(draft)
                if not end:
                    continue
                if host is None and session._loop is not None:
                    prefix = session.self_loop_prefix_len(draft[:end])
                    # Validation freezes the map before its asynchronous H2D.
                    with self._prefix_lock:
                        frozen = self._prefix_frozen[slot_idx]
                        if not frozen:
                            arena.prefixes[slot_idx, off] = prefix
                    if frozen and prefix:
                        # A submitted map already addresses distinct rows.
                        # Reuse the anchor without replaying the VM.
                        dst = slice(off + 1, off + prefix + 1)
                        all_masks[:, base + dst.start : base + dst.stop] = (
                            all_masks[:, base + off : base + off + 1]
                        )
                        flags[dst] = flags[off]
                        forced[dst] = forced[off]
                else:
                    prefix = int(arena.prefixes[slot_idx, off])
                if prefix == end:
                    continue
                first = off + prefix + 1
                count = end - prefix
                draft = draft[prefix:end]
                key = session._cursor_key() if len(slot_states) >= 2 else None
                if key is not None:
                    key = key, draft.tobytes()
                dst = slice(first, first + count)
                if key is not None:
                    if key in seen:
                        copies.append((first, seen[key], count))
                        continue
                    seen[key] = first
                if len(pending) >= 4 and getattr(
                    session._matcher, "_prog_handle", None
                ):
                    native_rows.append((session, draft, first, dst))
                else:
                    self._preview_rows(
                        session, draft, slot_idx, first, tail_masks[0],
                        flags[dst], forced[dst],
                    )
            if native_rows:

                def run_lane(lane, step):
                    for session, draft, first, dst in native_rows[lane::step]:
                        if buf.cancelled.is_set():
                            raise CancelledError("grammar publication cancelled")
                        self._preview_rows(
                            session, draft, slot_idx, first, tail_masks[lane],
                            flags[dst], forced[dst],
                        )

                if len(native_rows) < 4:
                    run_lane(0, 1)
                else:
                    jobs = []
                    try:
                        for lane in range(1, 4):
                            jobs.append(self._previews.submit(run_lane, lane, 4))
                        run_lane(0, 4)
                    finally:
                        # Failure must not release SHM while another lane writes.
                        wait(jobs)
                    for job in jobs:
                        job.result()
            for first, src, count in copies:
                all_masks[:, base + first : base + first + count] = (
                    all_masks[:, base + src : base + src + count]
                )
                flags[first : first + count] = flags[src : src + count]
                forced[first : first + count] = forced[src : src + count]
            # Deduplicate raw rows before applying request-local hint policy.
            for st, _, off, n in pending:
                bans = preview_bans(st)
                for row in range(off + 1, off + n):
                    token = int(forced[row])
                    if token >= 0 and (
                        not flags[row] or token >= vocab or token in bans
                        or not st.allows_grammar_hint(token)
                    ):
                        forced[row] = -1
            if buf.cancelled.is_set():
                raise CancelledError("grammar publication cancelled")
            if host is not None and trace is not None:
                trace.add_elapsed("mask_suffix_worker_us", started)
            arena.publish_tail(step_seq)

        if pending or host is not None:
            self._submit_watcher(buf, step_seq, watch_owner, fail_owner)
        else:
            arena.publish_tail(step_seq)
            self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
        self._slot_seqs[slot_idx] = step_seq
        return buf

    @staticmethod
    def _reachable(st, draft):
        gate = st.control_gate_spec
        state = st.control_gate_state
        static = hint_bans(st.banned_tokens)
        dynamic = st.dynamic_banned_tokens()
        if gate is not None or static or dynamic:
            for k, tok in enumerate(draft):
                token = int(tok)
                if token in static or token in dynamic or (
                    gate is not None and gate.advance(state, token) != state
                ):
                    return k
        return len(draft)

    @classmethod
    def _loop_prefix(cls, st, draft):
        return st.grammar_matcher.self_loop_prefix_len(
            draft[: cls._reachable(st, draft)]
        )

    def _preview_rows(self, session, draft, slot, first, scratch, flags, forced):
        arena = self._shared_arena
        vocab = arena.spec.vocab_size
        if session.is_constrained() and session.trigger_progress == len(
            session.trigger_token_ids
        ):
            if session._plan is not None:
                if arena.preview_plan(session, draft, slot, first, flags, forced):
                    return
            elif (native := getattr(session._matcher, "preview_tail", None)):
                done = native(draft, len(draft), 0, vocab, scratch, flags, forced)
                if done and not flags[done - 1]:
                    done -= 1
                if done:
                    arena.scatter_full_rows(
                        slot, range(first, first + done), scratch[:done]
                    )
                return
        preview = session.fork(preview=True)
        for k, token in enumerate(draft):
            if not preview.accept_token(token):
                break
            mask = preview._next_mask()
            if mask is not None:
                arena.scatter_full_row(slot, first + k, mask.numpy()[0])
                flags[k] = 1
                forced[k] = preview._anchor[3]

    def _arm_shared_follower(
        self, step_seq: int, slot_states, qlen_per_req, vocab_begin: int, local_w: int,
        *, for_suffix=False,
    ) -> SoMaskBuffer:
        arena = self._shared_arena
        assert arena is not None and arena.rank > 0
        max_n = (
            ops.MAX_VERIFY_WIDTH if for_suffix else (ops.DRAFT_BLOCK_SIZE + 1)
        )
        if len(qlen_per_req) != len(slot_states) or any(
            not 1 <= n <= max_n for n in qlen_per_req
        ):
            raise ValueError(
                f"verify requires an anchor and at most {max_n - 1} drafts"
            )
        buf = self._begin_shared_follower(
            step_seq, len(slot_states), sum(qlen_per_req), vocab_begin, local_w
        )
        arena.wait_anchors(step_seq, slot_states, qlen_per_req, timeout_s=self._timeout)
        self._slot_seqs[step_seq & RING_MASK] = step_seq
        need_tail = any(n > 1 for n in qlen_per_req)

        def watch_follower():
            if not arena.wait_tail(
                step_seq,
                ctypes.addressof(buf.cancelled.word),
                timeout_s=self._timeout,
            ):
                buf.error = CancelledError("grammar publication cancelled")

        def fail_follower(exc):
            buf.error = exc
            buf.cancelled.set()
            arena.abort()

        if arena.tail_ready(step_seq) and not buf.cancelled.is_set():
            self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
        elif need_tail or for_suffix:
            self._submit_watcher(buf, step_seq, watch_follower, fail_follower)
        else:
            if not arena.wait_tail(
                step_seq, ctypes.addressof(buf.cancelled.word), timeout_s=self._timeout
            ):
                raise CancelledError("grammar publication cancelled")
            self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
        return buf

    def _arm(self, step_seq, slot_states, qlen_per_req, vocab_begin, local_w):
        if self._shared_arena is None:
            return super()._arm(step_seq, slot_states, qlen_per_req, vocab_begin, local_w)
        if self._shared_arena.rank == 0:
            return self._arm_shared_owner(
                step_seq, slot_states, qlen_per_req, vocab_begin, local_w
            )
        return self._arm_shared_follower(
            step_seq, slot_states, qlen_per_req, vocab_begin, local_w
        )

    def arm_verify_overlap(
        self,
        step_seq: int,
        slot_states: Sequence[Any],
        qlen_per_req: Sequence[int],
        vocab_begin: int,
        local_w: int,
    ) -> SoMaskBuffer:
        if self._pending is not None:
            self.cancel_pending()
        buf = super().arm_verify_overlap(
            step_seq, slot_states, qlen_per_req, vocab_begin, local_w
        )
        self.sequence = step_seq
        self._pending = buf
        self._producer_ticket = 0
        self._producer_widths.clear()
        self._layout.clear()
        start = 0
        for st, width in zip(slot_states, qlen_per_req, strict=True):
            self._layout[st.slot] = (
                st.ref,
                st.grammar_matcher,
                st.position,
                start,
                width,
                getattr(st.grammar_matcher, "state_epoch", 0),
                getattr(st, "restore_epoch", 0),
                getattr(st, "_recorded_gen_count", 0),
                self._hint_policy(st),
            )
            start += width
        return buf

    @staticmethod
    def _hint_policy(st):
        # Graph padding is a transport detail, independent of the request bans.
        st = getattr(st, "_base", st)
        return (
            tuple(st.banned_tokens), st.control_gate_spec, st.control_gate_state,
            st.dynamic_banned_tokens(),
        )

    def bind_draft(self, ticket: int, slots: list[int], widths: list[int]) -> None:
        """Bind the logical Draft widths independently of graph promotion."""
        self._producer_ticket = ticket
        self._producer_widths = dict(zip(slots, widths, strict=True))

    def has_pending_row(self, st, n: int, producer_ticket: int | None = None) -> bool:
        """Check rank-uniform shared metadata without consuming the publication."""
        entry = self._layout.get(st.slot)
        if (
            self._pending is None
            or entry is None
            or self._pending is not self.slot_for(self.sequence)
            or self.sequence != self._last_seq
        ):
            return False
        ref, _, position, _, width, _, restore_epoch, recorded_gen, policy = entry
        return (
            ref == st.ref
            and position == st.position
            and 1 <= n <= width
            and (
                producer_ticket is None
                or (
                    self._producer_ticket == producer_ticket
                    and self._producer_widths.get(st.slot) == n - 1
                )
            )
            and restore_epoch == getattr(st, "restore_epoch", 0)
            and recorded_gen == getattr(st, "_recorded_gen_count", 0)
            and policy == self._hint_policy(st)
        )

    def _fill_local_suffix(self, states, tokens, vocab_begin, local_w):
        """Build detached local masks in the next slot."""
        if any(not 1 <= len(block) <= ops.MAX_VERIFY_WIDTH for block in tokens):
            raise ValueError(
                f"host suffix verify requires 1..{ops.MAX_VERIFY_WIDTH} "
                f"tokens per request"
            )
        seq = self._last_seq + 1
        with self._producer(seq):
            buf = self._begin(
                seq, len(states), sum(map(len, tokens)), vocab_begin, local_w
            )
            offsets, pending = [], []
            off = 0
            drafts = self._local_host_drafts[seq & RING_MASK]
            for i, (st, block) in enumerate(zip(states, tokens, strict=True)):
                offsets.append(off)
                session = st.grammar_matcher
                n = len(block)
                if n > 1:
                    drafts[i, : n - 1] = block[1:]
                    gate = st.control_gate_spec
                    bans = st.banned_tokens if gate is None else st._static_bans
                    policy = bans, gate, st.control_gate_state
                    pending.append(
                        (session.fork(preview=True), None, policy, i, off, n)
                    )
                off += n
            self._anchors(buf, states, offsets, vocab_begin, local_w)
            output = GrammarBatch(
                buf.bitmask_pin,
                buf.row_mask_pin,
                torch.empty_like(buf.forced_tokens_pin),
                buf.forced_tokens_pin,
            )
            self._fill_tail(
                output,
                buf,
                pending,
                vocab_begin,
                local_w,
                states[0].grammar_matcher._vocab_size,
                drafts=drafts,
            )
            for st, block, offset in zip(states, tokens, offsets, strict=True):
                banned = preview_bans(st)
                if banned:
                    hints = buf.forced_tokens_pin.numpy()
                    for row in range(offset, offset + len(block)):
                        if int(hints[row]) in banned:
                            hints[row] = -1
            self._store(buf.bitmask_ready_seq.data_ptr(), seq, 3)
            self.sequence = seq
            return seq

    def stage(
        self,
        states,
        member_tokens,
        device_rows=frozenset(),
        *,
        input_source_flags=None,
        member_positions=None,
        vocab_begin=0,
        local_w=0,
        trace=None,
    ) -> int:
        """Map Draft and suffix rows into one graph layout without waiting for Draft."""
        try:
            seq = self._stage(
                states,
                member_tokens,
                device_rows,
                input_source_flags,
                member_positions,
                vocab_begin,
                local_w,
                trace,
            )
            if not seq and self._pending is not None:
                if self.is_shared_follower and self.sequence > self._validated_seq:
                    self._shared_arena.validate_cursors(
                        self.sequence, False, timeout_s=self._timeout
                    )
                    self._validated_seq = self.sequence
                self.cancel_pending()
            return seq
        except BaseException:
            self.abort_publications()
            self._staged_sequences = ()
            raise

    def _stage(
        self,
        states,
        member_tokens,
        device_rows,
        input_source_flags,
        member_positions,
        vocab_begin,
        local_w,
        trace,
    ) -> int:
        src = self._pending
        draft_seq = self.sequence
        rows = sum(map(len, member_tokens))
        if (
            not 0 < rows <= len(self.row_map)
            or self._closed.is_set()
            or any(not 1 <= len(t) <= ops.MAX_VERIFY_WIDTH for t in member_tokens)
        ):
            return 0
        base = (draft_seq & RING_MASK) * len(self.row_map)
        mapping = self.row_map.numpy()[:rows]
        mapping.fill(-1)
        source_flags = src.row_mask_pin.numpy() if src is not None else None
        aliases = []
        hints = []
        suffix_states, suffix_tokens, destinations = [], [], []
        dst = 0
        shared = self._shared_arena is not None
        host_count = 0
        uses_draft = False
        valid = True
        for i, (st, toks) in enumerate(zip(states, member_tokens, strict=True)):
            n = len(toks)
            start_dst = dst
            dst += n
            if i in device_rows:
                continue
            flag = (
                input_source_flags[i]
                if input_source_flags is not None
                else INPUT_SRC_DRAFT_BUFFER
            )
            activity = st.is_constraint_active if shared else st.is_grammar_active
            if flag == INPUT_SRC_TOKENS:
                host_count += 1
                if member_positions is not None and member_positions[i] != st.position:
                    return 0
                if not activity(toks[1:]):
                    continue
                suffix_states.append(st)
                suffix_tokens.append(toks)
                destinations.append(start_dst)
                # Distinguish suffix destinations from disabled rows until
                # the suffix slot has been acquired and mapped.
                mapping[start_dst:dst] = -2
                continue
            if flag != INPUT_SRC_DRAFT_BUFFER:
                return 0
            active = activity()
            if shared and st.constraint is None and src is not None:
                # A matcher-only owner has no wire tracker on followers.
                entry = self._layout.get(st.slot)
                if entry is not None:
                    active = active or bool(source_flags[entry[3]])
            if not active and not st.needs_trigger_preview(n - 1):
                continue
            ticket = st.draft_ticket if input_source_flags is not None else None
            if src is None:
                if (
                    self.is_shared_follower
                    and draft_seq == self._cancelled_draft_seq
                    and draft_seq > self._validated_seq
                ):
                    # A locally cancelled peer cannot silently choose fallback
                    # if the owner already committed to a graph replay.
                    self._shared_arena.validate_cursors(
                        draft_seq, False, timeout_s=self._timeout
                    )
                    self._validated_seq = draft_seq
                return 0
            uses_draft = True
            if (
                member_positions is not None and member_positions[i] != st.position
            ) or not self.has_pending_row(st, n, ticket):
                valid = False
                continue
            _, matcher, _, start, _, epoch, _, _, _ = self._layout[st.slot]
            if not self.is_shared_follower:
                valid &= (
                    matcher is st.grammar_matcher
                    and getattr(matcher, "state_epoch", 0) == epoch
                )
                if matcher is None:
                    valid = False
                elif not matcher.is_terminated():
                    valid &= (not active or bool(source_flags[start])) and (
                        n == 1 or src.worker is not None
                    )
            first = base + start
            mapping[start_dst:dst] = self._source_indices[first : first + n]
            if shared:
                aliases.append((start_dst, first, n))
            if not shared and matcher is not None:
                hints.append(
                    (
                        start, n, matcher._vocab_size,
                        hint_bans(st.banned_tokens), preview_bans(st),
                    )
                )

        if trace is not None:
            trace.metrics.update(
                mask_host_members=host_count,
                mask_suffix_members=len(suffix_states),
                mask_suffix_rows=sum(map(len, suffix_tokens)),
            )
        if uses_draft:
            if src.error is not None and not isinstance(src.error, CancelledError):
                raise src.error
            valid &= not src.cancelled.is_set()
        elif not suffix_states:
            return 0
        if (
            shared and src is None and draft_seq
            and draft_seq == self._cancelled_draft_seq
        ):
            # The owner may have broadcast fallback before the follower
            # discarded its Draft. Honor that decision for host-only retries.
            if self.is_shared_follower and draft_seq > self._validated_seq:
                self._shared_arena.validate_cursors(
                    draft_seq, False, timeout_s=self._timeout
                )
                self._validated_seq = draft_seq
            return 0
        if shared and src is not None:
            if self.is_shared_owner:
                with self._prefix_lock:
                    self._prefix_frozen[draft_seq & RING_MASK] = True
            valid = self._shared_arena.validate_cursors(
                draft_seq, valid, timeout_s=self._timeout,
                draft=uses_draft, suffix=bool(suffix_states),
                mapping=mapping,
            )
            self._validated_seq = draft_seq
        if not valid:
            self.cancel_pending()
            return 0

        # Each watcher retains its slot across layout consumption.
        self.discard_pending(cancel=not uses_draft)
        seq = draft_seq
        suffix = None
        if suffix_states:
            if trace is not None:
                start_ns = time.perf_counter_ns()
            if shared:
                # Only metadata is needed before launch. The GPU acquires the tail.
                seq = self._last_seq + 1
                widths = list(map(len, suffix_tokens))
                with self._producer(seq):
                    if self.is_shared_owner:
                        suffix = self._arm_shared_owner(
                            seq, suffix_states, widths, vocab_begin, local_w,
                            host_tokens=suffix_tokens,
                        )
                    else:
                        suffix = self._arm_shared_follower(
                            seq, suffix_states, widths, vocab_begin, local_w,
                            for_suffix=True,
                        )
                    self.sequence = seq
            else:
                seq = self._fill_local_suffix(
                    suffix_states, suffix_tokens, vocab_begin, local_w
                )
            if trace is not None:
                trace.add_elapsed("mask_sync_fill_us", start_ns)
            off = (seq & RING_MASK) * len(self.row_map)
            for dst, block in zip(destinations, suffix_tokens, strict=True):
                n = len(block)
                mapping[dst : dst + n] = self._source_indices[off : off + n]
                if shared:
                    aliases.append((dst, off, n))
                off += n
            if not uses_draft:
                src = self.slot_for(seq)
                draft_seq = seq
        if aliases:
            prefixes = self._shared_arena.prefixes.reshape(-1)
            for dst, first, n in aliases:
                prefix = min(int(prefixes[first]), n - 1)
                if prefix:
                    mapping[dst : dst + prefix + 1] = first
        self._live_rows = rows
        self._staged_sequences = (draft_seq, seq) if draft_seq != seq else (seq,)
        previous = self.publication
        publication = self.publication = Future()
        publication.set_running_or_notify_cancel()
        leases = self._staged_sequences
        for lease in leases:
            self._slot_publications[lease & RING_MASK] = publication

        # The GPU acquire must observe all three arrays, including inactive rows.
        def publish(worker: Future[None] | None) -> None:
            error = None
            try:
                if worker is not None:
                    worker.result()
                if src.error is not None:
                    raise src.error
                if src.cancelled.is_set():
                    raise CancelledError("grammar publication cancelled")
                if self._load(src.bitmask_ready_seq.data_ptr(), 2) != draft_seq:
                    raise RuntimeError("Verify mask sequence mismatch")
                # A hint must be safe even across speculative gate transitions.
                # Shared followers skip in-place mutation because the owner already
                # validated the shared forced buffer before publishing tail_seq.
                if hints:
                    forced = src.forced_tokens_pin.numpy()
                    active = src.row_mask_pin.numpy()
                    for start, n, vocab, static, dynamic in hints:
                        for row in range(start, start + n):
                            token = int(forced[row])
                            if token >= 0 and (
                                not active[row]
                                or token >= vocab
                                or token in static
                                or token in dynamic
                            ):
                                forced[row] = -1
            except BaseException as exc:
                # Every rank must still enter the same captured HX schedule.
                error = exc

            def release(_=None):
                nonlocal error
                if shared:
                    try:
                        if error is None:
                            self._shared_arena._check_abort()
                            for lease in leases:
                                slot_idx = lease & RING_MASK
                                buf = self.slots[slot_idx]
                                if buf.cancelled.is_set():
                                    raise CancelledError("Verify masks cancelled")
                                if self._shared_arena.tail_failed(lease):
                                    raise RuntimeError("owner failed to publish masks")
                                self._verify_active[slot_idx] = buf.row_mask_pin.numpy()
                                self._verify_forced[slot_idx] = (
                                    buf.forced_tokens_pin.numpy()
                                )
                    except BaseException as exc:
                        error = exc
                    if error is not None:
                        for lease in leases:
                            self._verify_active[lease & RING_MASK].fill(0)
                            self._verify_forced[lease & RING_MASK].fill(-1)
                self._store(self.ready.data_ptr(), seq, 3)
                if error is None:
                    publication.set_result(None)
                else:
                    publication.set_exception(error)

            def finish_suffix(_=None):
                nonlocal error
                if suffix is not None:
                    try:
                        if suffix.error is not None:
                            raise suffix.error
                        if suffix.cancelled.is_set():
                            raise CancelledError("grammar suffix cancelled")
                        if self._load(suffix.bitmask_ready_seq.data_ptr(), 2) != seq:
                            raise RuntimeError("Verify suffix sequence mismatch")
                    except BaseException as exc:
                        if error is None:
                            error = exc
                # A single >= fence must advance in submission order.
                if previous is not None and not previous.done():
                    previous.add_done_callback(release)
                else:
                    release()

            if suffix is not None and suffix is not src and suffix.worker is not None:
                suffix.worker.add_done_callback(finish_suffix)
            else:
                finish_suffix()

        if src.worker is None:
            publish(None)
        else:
            src.worker.add_done_callback(publish)
        return seq

    def fence_staged_rows(self, stream) -> None:
        """Retain every source lease until the graph's indexed reads finish."""
        for seq in self._staged_sequences:
            src = self.slot_for(seq)
            if src.published is None:
                src.published = torch.cuda.Event()
            src.published.record(stream)
        self._staged_sequences = ()
        if self._ack_after_fence:
            self._ack_after_fence = False
            self.acknowledge_retired_nonblocking()

    def retire_unsubmitted(self, stream=None) -> None:
        """Drain a publication whose Verify did not return a consumer handle."""
        if stream is not None and self._staged_sequences:
            self.fence_staged_rows(stream)
        self._staged_sequences = ()
        if self.publication is not None:
            self.publication.result()

    def sync_fill_shared(
        self,
        slot_states: Sequence[Any],
        member_tokens: Sequence[Sequence[int]],
        vocab_begin: int,
        local_w: int,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synchronously publish/receive Verify rows over ``SharedVerifyGrammarArena``.

        Used when Verify runs without a matched overlapped Draft publication
        (e.g., ``INPUT_SRC_TOKENS`` or non-overlapped Verify), ensuring followers
        never silently disable grammar masking.
        """
        arena = self._shared_arena
        if arena is None:
            raise RuntimeError("sync_fill_shared requires an attached SharedVerifyGrammarArena")
        qlen_per_req = [len(toks) for toks in member_tokens]
        if len(slot_states) != len(qlen_per_req) or any(
            not 1 <= n <= ops.MAX_VERIFY_WIDTH for n in qlen_per_req
        ):
            arena.abort()
            raise ValueError("invalid shared Verify geometry")
        total_rows = sum(qlen_per_req)
        # Cancel any unstaged overlapped Draft publication before synchronously
        # publishing on the next sequence so its watcher exits promptly.
        self.discard_pending(cancel=True)
        step_seq = self._last_seq + 1
        with self._producer(step_seq):
            if arena.rank == 0:
                buf = self._arm_shared_owner(
                    step_seq, slot_states, qlen_per_req, vocab_begin, local_w,
                    host_tokens=member_tokens, indexed=False,
                )
            else:
                buf = self._arm_shared_follower(
                    step_seq, slot_states, qlen_per_req, vocab_begin, local_w,
                    for_suffix=True,
                )
            if buf.worker is not None:
                buf.worker.result()
            if buf.error is not None:
                raise buf.error
            if arena.tail_failed(step_seq):
                raise RuntimeError("owner failed to publish masks")
            self.sequence = step_seq
            self.discard_pending()
            return (
                step_seq,
                buf.bitmask_pin[:total_rows],
                buf.row_mask_pin[:total_rows],
                buf.forced_tokens_pin[:total_rows],
            )

    @property
    def forced(self) -> torch.Tensor:
        """Read the current Verify layout on CPU after publication."""
        if self.publication is not None:
            self.publication.result()
        rows = self.row_map[: self._live_rows]
        return self.source_forced[rows.clamp_min(0)].masked_fill(rows < 0, -1)

    def close(self) -> None:
        if threading.current_thread() in self._watch_threads:
            # The caller may be a publication callback. Joining queued work
            # and unpinning its mapping must happen after that callback exits.
            self._closed.set()
            threading.Thread(target=self.close, name="keel-mask-close").start()
            return
        try:
            if self._pending is not None:
                try:
                    self.cancel_pending()
                except RuntimeError:
                    # A peer may already have closed the arena.
                    self.abort_publications()
        finally:
            super().close()
            if self.is_shared_owner:
                self._previews.shutdown()
            if self.is_shared_follower:
                self._acks.shutdown()
            self.acknowledge_retired()
            if self._owns_shared_arena and self._shared_arena is not None:
                self._shared_arena.close()
                self._owns_shared_arena = False
