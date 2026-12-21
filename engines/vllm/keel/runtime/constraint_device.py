# SPDX-License-Identifier: Apache-2.0
"""Bind immutable constraint programs to changing Draft and Verify rows."""

from __future__ import annotations

import ctypes
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from .constraint_plan import Plan


@cache
def _native_rollout(lib):
    if lib is None:
        return None
    fn = getattr(lib, "keel_constraint_rollout", None)
    if fn is None:
        return None
    ptr, num = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [
        ptr,
        num,
        ptr,
        ptr,
        num,
        ptr,
        ptr,
        ptr,
        num,
        num,
        num,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    fn.restype = num
    return fn


@cache
def _native_advance_verify(lib):
    if lib is None:
        return None
    fn = getattr(lib, "keel_constraint_advance_verify", None)
    if fn is None:
        return None
    ptr, num = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [
        ptr,
        num,
        ptr,
        ptr,
        ptr,
        num,
        ptr,
        ptr,
        ptr,
        ptr,
        num,
        ctypes.c_int32,
        ptr,
    ]
    fn.restype = num
    return fn


@cache
def _native_gather_draft(lib):
    if lib is None:
        return None
    fn = getattr(lib, "keel_constraint_gather_draft_state", None)
    if fn is None:
        return None
    ptr, num = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [
        ptr,
        num,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        num,
        ptr,
    ]
    fn.restype = num
    return fn


def restore_plan_cursor(workspace, state):
    """Only the committed matcher can seed a fresh local overlap cursor."""
    matcher = state.grammar_matcher
    plan = matcher.device_plan() if matcher is not None else None
    slot = state.slot
    workspace.constraint_plan_state[slot] = -1 if plan is None else int(plan[1])
    stack = int(plan[2]) if plan is not None else 0
    workspace.constraint_plan_stack[slot] = ((stack + 2**63) % 2**64) - 2**63


def _active_rows(states: Sequence[Any], steps: int = 5):
    rows = []
    host = False
    for index, st in enumerate(states):
        matcher = st.grammar_matcher
        if matcher is None or not st.is_grammar_active():
            continue
        resolve = getattr(matcher, "device_plan", None)
        plan = resolve(steps) if resolve is not None else None
        if plan is None:
            host = True
        else:
            rows.append((index, *plan))
    return rows, host


class _Tables:
    """Pack immutable host arrays into one device allocation, masks first."""

    _BITMAP_MAGIC = 0x4B424D50  # "KBMP"

    def __init__(self, plan: Plan, device: torch.device):
        arrays = (
            plan.masks,
            plan.mask_ids,
            plan.offsets,
            plan.tokens,
            plan.targets,
            plan.defaults,
            plan.effects,
            plan.contexts,
            plan.forced,
        )
        base_size = sum(a.size for a in arrays if a is not None)
        bm = plan.bitmap
        ext_size = 0
        ext_pad = 0
        if bm is not None:
            ext_pad = base_size & 1  # keep 8-byte alignment for uint64 tables
            ng = len(bm.guards_m0)
            nf = len(bm.effects_clr)
            # 10-int32 header (even -> 8B aligned) + guards (6*ng) + effects (4*nf)
            # + edge_guards + g_offsets + g_words + g_bits + g_guards
            ext_size = (
                10
                + 6 * ng
                + 4 * nf
                + bm.edge_guards.size
                + bm.g_offsets.size
                + bm.g_words.size
                + bm.g_bits.size
                + bm.g_guards.size
            )
        host = torch.empty(base_size + ext_pad + ext_size, dtype=torch.int32, pin_memory=True)
        words = host.numpy()
        offsets = []
        cursor = 0
        for array in arrays:
            if array is None:
                offsets.append(None)
                continue
            offsets.append(cursor)
            words[cursor : cursor + array.size] = array.reshape(-1)
            cursor += array.size
        self.ext_offset_i32 = 0
        if bm is not None:
            if ext_pad:
                words[cursor] = 0
                cursor += 1
            ext_base = cursor
            self.ext_offset_i32 = ext_base
            if ext_base >= (1 << 31):
                raise ValueError("bitmap constraint extension exceeds 31-bit offset")
            ng = len(bm.guards_m0)
            nf = len(bm.effects_clr)
            cur = 10
            guards_off = cur
            cur += 6 * ng
            effects_off = cur
            cur += 4 * nf
            edge_guards_off = cur
            cur += bm.edge_guards.size
            g_offsets_off = cur
            cur += bm.g_offsets.size
            g_words_off = cur
            cur += bm.g_words.size
            g_bits_off = cur
            cur += bm.g_bits.size
            g_guards_off = cur
            cur += bm.g_guards.size
            words[ext_base : ext_base + 10] = (
                self._BITMAP_MAGIC,
                ng,
                nf,
                guards_off,
                effects_off,
                edge_guards_off,
                g_offsets_off,
                g_words_off,
                g_bits_off,
                g_guards_off,
            )
            if ng:
                packed_g = np.empty((ng, 3), dtype=np.uint64)
                packed_g[:, 0] = bm.guards_m0
                packed_g[:, 1] = bm.guards_m1
                packed_g[:, 2] = bm.guards_a0
                words[ext_base + guards_off : ext_base + effects_off] = (
                    packed_g.view(np.int32).reshape(-1)
                )
            if nf:
                packed_e = np.empty((nf, 2), dtype=np.uint64)
                packed_e[:, 0] = bm.effects_clr
                packed_e[:, 1] = bm.effects_set
                words[ext_base + effects_off : ext_base + edge_guards_off] = (
                    packed_e.view(np.int32).reshape(-1)
                )
            if bm.edge_guards.size:
                words[ext_base + edge_guards_off : ext_base + g_offsets_off] = (
                    bm.edge_guards
                )
            words[ext_base + g_offsets_off : ext_base + g_words_off] = bm.g_offsets
            if bm.g_words.size:
                words[ext_base + g_words_off : ext_base + g_bits_off] = bm.g_words
                words[ext_base + g_bits_off : ext_base + g_guards_off] = (
                    bm.g_bits.view(np.int32)
                )
                words[ext_base + g_guards_off : ext_base + cur] = bm.g_guards
        self.data = _upload_to_device(host, device)
        base = self.data.data_ptr()
        self.pointers = tuple(0 if x is None else base + 4 * x for x in offsets[:-1])
        forced_start = offsets[-1]
        self.forced = self.data[forced_start : forced_start + len(plan.forced)]
        self._singletons = frozenset(int(t) for t in plan.forced if t >= 0)
        self._static_bans = None
        self._variants = OrderedDict()

    def hints(self, plan, state) -> torch.Tensor | None:
        if not self._singletons:
            return None
        if self._static_bans is not state.banned_tokens:
            self._blocked = self._singletons.intersection(state.banned_tokens)
            self._static_bans = state.banned_tokens
        gate = preview_bans(state)
        if not self._blocked and self._singletons.isdisjoint(gate):
            return self.forced
        blocked = self._blocked.union(self._singletons.intersection(gate))
        if blocked == self._singletons:
            return None
        # A single banned structural symbol must not turn off unrelated
        # hints. Eviction cannot change whether a TP rank takes a shortcut.
        variant = self._variants.get(blocked)
        if variant is None:
            host = torch.empty(len(plan.forced), dtype=torch.int32, pin_memory=True)
            hints = host.numpy()
            hints[:] = plan.forced
            for token in blocked:
                hints[hints == token] = -1
            variant = _upload_to_device(host, self.data.device)
            self._variants[blocked] = variant
            if len(self._variants) > 8:
                self._variants.popitem(last=False)
        else:
            self._variants.move_to_end(blocked)
        return variant


def preview_bans(state):
    gate = getattr(state, "control_gate_spec", None)
    return gate.preview_bans if gate is not None else state.dynamic_banned_tokens()


# The cache has the same lifetime as the compiled program. Keeping uploads
# stream-local orders the H2D copy, graph launch and allocator reuse without
# cross-stream host waits. Neither keys' values nor pointers retain the Plan.
_resident: weakref.WeakKeyDictionary[Plan, dict[tuple[int, int], _Tables]] = (
    weakref.WeakKeyDictionary()
)


def _upload_to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Upload a compact constraint table, reclaiming allocator cache on OOM."""
    try:
        return host.to(device, non_blocking=True)
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
        # Release cached allocator blocks (and drop idle cached plan tables) before
        # retrying so tight elastic-KV headroom never crashes on a small upload.
        _resident.clear()
        torch.cuda.empty_cache()
        return host.to(device, non_blocking=True)


class DevicePlanBatch:
    """Reference immutable programs from a stable graph input slab.

    Prepare on the same submission stream as replay. Each call replaces the
    complete binding, including all padding and non-constrained members.
    """

    @torch.inference_mode(False)
    def __init__(
        self, capacity: int, device: torch.device, *, hints: bool = False,
        native_dso=None, copy_host_mirror=None,
    ) -> None:
        lib = native_dso if device.type == "cuda" else None
        self._copy_host_mirror = copy_host_mirror or torch.Tensor.copy_
        self._fn = _native_rollout(lib)
        self._advance_fn = _native_advance_verify(lib)
        self._gather_fn = _native_gather_draft(lib)
        self._live: list[_Tables | torch.Tensor] = []
        self._bound = 0
        self.device_rows = frozenset()
        self.has_host = False
        self._forced = None
        self._single_hint = None
        self._binding = None
        self._refs = ()
        if self._fn is None:
            return
        self.requests = torch.zeros((capacity, 12), device=device, dtype=torch.int64)
        self._host = torch.empty_like(self.requests, device="cpu")
        self._rows = self._host.numpy()
        if hints:
            self._forced = torch.zeros(capacity, dtype=torch.int64, device=device)
            self._hint_host = torch.zeros_like(self._forced, device="cpu")
            self._hint_rows = self._hint_host.numpy()

    @property
    def forced_tables(self) -> torch.Tensor | None:
        return self._forced

    @property
    def available(self) -> bool:
        return self._fn is not None

    @property
    def supports_verify_draft_overlap(self) -> bool:
        return (
            self._fn is not None
            and self._advance_fn is not None
            and self._gather_fn is not None
        )

    def invalidate_binding(self) -> None:
        """Force the next ``prepare()`` call to re-upload host descriptors.

        Must be called whenever a GPU kernel updates ``self.requests[:, 8:10]``
        in-place so a subsequent non-overlapped step cannot reuse mutated state.
        """
        self._binding = None

    def prepare(self, states: Sequence[Any], steps: int = 5) -> bool:
        if self._fn is None:
            return False
        if not states and not self._bound:
            self.has_host = False
            return False
        rows, self.has_host = _active_rows(states, steps)
        if not rows:
            if self._bound:
                self.device_rows = frozenset()
                self.requests[: self._bound].zero_()
                if self._forced is not None:
                    self._forced[: self._bound].zero_()
                    self._single_hint = None
                self._bound = 0
                self._refs = ()
                self._binding = None
                self.retire()
            return False
        if len(states) > len(self.requests):
            raise ValueError("constraint batch exceeds capacity")

        device = self.requests.device
        stream = torch.cuda.current_stream(device)
        key = (stream.device_index, stream.cuda_stream)
        # Unchanged self-loops in JSON and raw values can reuse the last
        # descriptor. Never pin a large plan to an idle graph bucket.
        binding = (
            key,
            tuple(
                (
                    i,
                    weakref.ref(plan),
                    state,
                    stack & 0xFFFFFFFFFFFFFFFF,
                    (states[i].banned_tokens, preview_bans(states[i]))
                    if self._forced is not None
                    else None,
                )
                for i, plan, state, stack in rows
            ),
        )
        if binding == self._binding:
            live = [ref() for ref in self._refs]
            if all(t is not None for t in live):
                self._live = live
                return True
        # Draft uses a max-sequence slab even when only one request is live.
        # Retire any vacated rows without republishing untouched padding.
        bound = rows[-1][0] + 1
        count = max(self._bound, bound)
        self._rows[:count].fill(0)
        if self._forced is not None:
            self._hint_rows[:count].fill(0)
        live = []
        for index, plan, state, stack in rows:
            if not 0 <= state < len(plan.mask_ids):
                raise ValueError("invalid committed constraint state")
            cache_by_stream = _resident.setdefault(plan, {})
            tables = cache_by_stream.get(key)
            if tables is None:
                tables = cache_by_stream[key] = _Tables(plan, device)
            live.append(tables)
            if self._forced is not None:
                hints = tables.hints(plan, states[index])
                if hints is not None:
                    self._hint_rows[index] = hints.data_ptr()
                    if hints is not tables.forced:
                        live.append(hints)
            gwords_packed = (tables.ext_offset_i32 << 32) | plan.masks.shape[1]
            self._rows[index] = (
                *tables.pointers,
                state,
                ctypes.c_int64(stack).value,
                len(plan.mask_ids),
                ctypes.c_int64(gwords_packed).value,
            )

        self._copy_host_mirror(self.requests[:count], self._host[:count])
        if self._forced is not None:
            # Gather invalidates state and stack but leaves the hint pointer
            # intact. Only reuse a completed upload on the same stream.
            hint = (key, self._hint_rows[0]) if count == 1 else None
            if hint is None or hint != self._single_hint:
                self._copy_host_mirror(self._forced[:count], self._hint_host[:count])
                self._single_hint = hint
        # The graph reads raw pointers. Pin the program allocations across
        # submission even when the last owning slot is cancelled or evicted.
        self._live = live
        self._binding = binding
        self.device_rows = frozenset(r[0] for r in rows)
        self._refs = tuple(weakref.ref(t) for t in live)
        self._bound = bound
        return True

    def retire(self) -> None:
        """Release the launch lease once the submission stream owns all reads."""
        self._live.clear()

    def rollout(
        self,
        spans: torch.Tensor,
        drafts: torch.Tensor,
        masks: torch.Tensor,
        active: torch.Tensor,
        forced: torch.Tensor,
        shard_begin: int,
        any_unforced: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
    ) -> None:
        """Capture once with a null request table and bind sessions on replay."""
        if self._fn is None:
            return
        count = len(spans)
        if (
            count > len(self.requests)
            or spans.shape != (count, 3)
            or drafts.ndim != 2
            or drafts.shape[0] != count
            or masks.ndim != 2
            or len(active) < len(masks)
            or len(forced) < len(masks)
            or shard_begin < 0
        ):
            raise ValueError("invalid constraint rollout layout")
        for tensor, dtype in (
            (spans, torch.int32),
            (drafts, torch.int32),
            (masks, torch.int32),
            (active, torch.uint8),
            (forced, torch.int32),
        ):
            if (
                tensor.device != self.requests.device
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
            ):
                raise ValueError("invalid constraint rollout tensor")
        for scalar in (any_unforced, live_rows):
            if scalar is not None and (
                scalar.numel() != 1
                or scalar.dtype != torch.int32
                or scalar.device != self.requests.device
            ):
                raise ValueError("invalid constraint rollout scalar")
        code = self._fn(
            self.requests.data_ptr(),
            count,
            spans.data_ptr(),
            drafts.data_ptr(),
            drafts.shape[1],
            masks.data_ptr(),
            active.data_ptr(),
            forced.data_ptr(),
            masks.shape[0],
            shard_begin,
            masks.shape[1],
            self._forced.data_ptr() if self._forced is not None else None,
            any_unforced.data_ptr() if any_unforced is not None else None,
            torch.cuda.current_stream(self.requests.device).cuda_stream,
            live_rows.data_ptr() if live_rows is not None else None,
        )
        if code:
            raise RuntimeError(f"constraint rollout failed with CUDA error {code}")

    def advance_verify(
        self,
        *,
        device_req_count: torch.Tensor | None,
        req_slot_ids: torch.Tensor,
        drafts: torch.Tensor,
        accepted_counts: torch.Tensor,
        next_tokens: torch.Tensor,
        out_slot_states: torch.Tensor,
        out_slot_stacks: torch.Tensor,
        eos_token_id: int = -1,
    ) -> None:
        """Advance each active Device Plan's (state, stack) on GPU after Verify accept."""
        if self._advance_fn is None:
            return
        count = len(req_slot_ids)
        if count > len(self.requests):
            raise ValueError("constraint advance_verify exceeds capacity")
        code = self._advance_fn(
            self.requests.data_ptr(),
            count,
            device_req_count.data_ptr() if device_req_count is not None else None,
            req_slot_ids.data_ptr(),
            drafts.data_ptr() if drafts is not None else None,
            int(drafts.shape[1]) if drafts is not None and drafts.ndim == 2 else 0,
            accepted_counts.data_ptr(),
            next_tokens.data_ptr(),
            out_slot_states.data_ptr(),
            out_slot_stacks.data_ptr(),
            int(out_slot_states.shape[0]),
            int(eos_token_id),
            torch.cuda.current_stream(self.requests.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"constraint advance_verify failed with CUDA error {code}")

    def gather_draft_state(
        self,
        *,
        device_req_count: torch.Tensor | None,
        req_slot_ids: torch.Tensor,
        use_workspace_flag: torch.Tensor,
        slot_states: torch.Tensor,
        slot_stacks: torch.Tensor,
    ) -> None:
        """Patch active Device Plan initial (state, stack) from workspace during overlapped Draft."""
        if self._gather_fn is None:
            return
        count = len(req_slot_ids)
        if count > len(self.requests):
            raise ValueError("constraint gather_draft_state exceeds capacity")
        code = self._gather_fn(
            self.requests.data_ptr(),
            count,
            device_req_count.data_ptr() if device_req_count is not None else None,
            req_slot_ids.data_ptr(),
            use_workspace_flag.data_ptr(),
            slot_states.data_ptr(),
            slot_stacks.data_ptr(),
            int(slot_states.shape[0]),
            torch.cuda.current_stream(self.requests.device).cuda_stream,
        )
        if code:
            raise RuntimeError(f"constraint gather_draft_state failed with CUDA error {code}")
