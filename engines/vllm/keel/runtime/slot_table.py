# SPDX-License-Identifier: Apache-2.0
"""Active sequence slot table for Keel engine runtime."""

from __future__ import annotations

import logging
import os
import struct
import time
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from operator import attrgetter
from typing import TYPE_CHECKING, Any, overload

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.protocol import AccessRights, FinishReason
from vllm.utils.gc_utils import gc_untrack, untracked_list

from .extensions import ControlGateSpec, SamplingParams, policy

if TYPE_CHECKING:
    from .grammar import GrammarBatch, SharedGrammarArena

logger = logging.getLogger(__name__)
_BANNED_TUPLE_INTERN_MAX = 64
_BANNED_TUPLE_INTERN: dict[tuple[int, ...], tuple[int, ...]] = {}
_HINT_BANS: dict[int, tuple[tuple[int, ...], frozenset[int]]] = {}


def hint_bans(ids: tuple[int, ...]) -> tuple[int, ...] | frozenset[int]:
    """Index long immutable deny lists once across requests and speculative rows."""
    if type(ids) is not tuple:
        ids = tuple(ids)
    if len(ids) <= 16:
        return ids
    cached = _HINT_BANS.get(id(ids))
    if cached is not None and cached[0] is ids:
        return cached[1]
    if len(_HINT_BANS) >= _BANNED_TUPLE_INTERN_MAX:
        _HINT_BANS.clear()
    indexed = frozenset(ids)
    _HINT_BANS[id(ids)] = ids, indexed
    return indexed


def intern_banned_tokens(ids: Sequence[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Return a canonical shared tuple for identical per-request deny lists.

    Requests typically share the same ~1,272 model control token IDs;
    interning once at slot creation lets ``BannedTokenBuffer`` detect uniform
    batches in O(B) pointer-identity checks instead of O(B * 1272) comparisons.
    """
    if not ids:
        return ()
    key = ids if type(ids) is tuple else tuple(int(t) for t in ids)
    cached = _BANNED_TUPLE_INTERN.get(key)
    if cached is not None:
        return cached
    if len(_BANNED_TUPLE_INTERN) >= _BANNED_TUPLE_INTERN_MAX:
        _BANNED_TUPLE_INTERN.clear()
    _BANNED_TUPLE_INTERN[key] = key
    return key


_Target = int | c.SpanEntry
_Entry = tuple[int, _Target, AccessRights]


@dataclass(frozen=True, slots=True)
class _PageRun:
    start: int
    region: int
    access: AccessRights
    targets: tuple[_Target, ...]

    @property
    def end(self) -> int:
        return self.start + len(self.targets)

    def clip(self, start: int, end: int) -> _PageRun:
        return _PageRun(
            start,
            self.region,
            self.access,
            self.targets[start - self.start : end - self.start],
        )


_run_start = attrgetter("start")


class PageMappings(Mapping[tuple[int, int], _Entry]):
    """Store rights and targets per mapped range, including sparse span tables."""

    __slots__ = ("_runs", "_fast_rw_pages", "_common_rw", "_readable")

    def __init__(self) -> None:
        self._runs: dict[int, list[_PageRun]] = {}
        self._fast_rw_pages: dict[int, int] = {}
        self._readable: dict[int, int] = {}
        self._common_rw = 0

    def map_pages(self, op: c.MapPagesOp) -> None:
        run = _PageRun(
            op.first_page, op.region_id, op.access, tuple(op.pages or op.spans)
        )
        if not run.targets or run.start < 0:
            raise ValueError("invalid mapping range")
        self._common_rw = 0
        runs = self._runs.setdefault(op.kind, [])
        if not runs or runs[-1].end <= run.start:
            runs.append(run)
            if (
                run.start == self._fast_rw_pages.get(op.kind, 0)
                and op.pages and run.access.read and run.access.write
            ):
                self._fast_rw_pages[op.kind] = run.end
            return
        # A remap can cut through either edge of a live range. Preserve both
        # outside fragments with their original permissions.
        lo = bisect_left(runs, run.start, key=_run_start)
        hi = bisect_left(runs, run.end, lo, key=_run_start)
        replacement = [run]
        if lo and runs[lo - 1].end > run.start:
            lo -= 1
            replacement.insert(0, runs[lo].clip(runs[lo].start, run.start))
        if hi > lo and runs[hi - 1].end > run.end:
            replacement.append(runs[hi - 1].clip(run.end, runs[hi - 1].end))
        runs[lo:hi] = replacement
        self._fast_rw_pages.pop(op.kind, None)
        if not run.access.read:
            self._readable.pop(op.kind, None)

    def prefix(self, extent: int | None) -> PageMappings:
        """Share immutable runs while keeping tentative restores independent."""
        result = PageMappings()
        for kind, runs in self._runs.items():
            n = (
                len(runs)
                if extent is None
                else bisect_left(runs, extent, key=_run_start)
            )
            if n:
                kept = runs[:n]
                if extent is not None and kept[-1].end > extent:
                    kept[-1] = kept[-1].clip(kept[-1].start, extent)
                result._runs[kind] = kept
                result._fast_rw_pages[kind] = min(
                    self._fast_rw_pages.get(kind, 0), kept[-1].end
                )
                result._readable[kind] = min(
                    self._readable.get(kind, 0), kept[-1].end
                )
        result._common_rw = (
            self._common_rw if extent is None else min(self._common_rw, extent)
        )
        return result

    def refresh_common_rw(self, kinds: Iterable[int]) -> None:
        self._common_rw = min(
            (self._fast_rw_pages.get(kind, 0) for kind in kinds), default=0
        )

    def __getitem__(self, key: tuple[int, int]) -> _Entry:
        kind, page = key
        runs = self._runs.get(kind)
        if runs:
            i = bisect_right(runs, page, key=_run_start) - 1
            if i >= 0 and page < runs[i].end:
                run = runs[i]
                return run.region, run.targets[page - run.start], run.access
        raise KeyError(key)

    def fixed_ranges(self, kind=None, start=0, stop=None):
        """Iterate fixed-page claims, clipping remaps to the replaced interval."""
        groups = self._runs.values() if kind is None else (self._runs.get(kind, ()),)
        for runs in groups:
            lo = max(0, bisect_right(runs, start, key=_run_start) - 1)
            for i in range(lo, len(runs)):
                run = runs[i]
                if stop is not None and run.start >= stop:
                    break
                if run.end <= start or isinstance(run.targets[0], c.SpanEntry):
                    continue
                end = run.end if stop is None else min(run.end, stop)
                yield run.region, run.access.write, run.targets[
                    max(0, start - run.start) : end - run.start
                ]

    def check_access(self, kind: int, start: int, stop: int, writable: int) -> None:
        """Check [start, stop), requiring writes from page writable onward."""
        if start >= stop or 0 <= start < stop <= self._fast_rw_pages.get(kind, 0):
            return
        # A read-only prefix can span thousands of runs. Extend its proof
        # incrementally, without granting any write access.
        prefix = start == 0 and stop <= writable
        if prefix:
            start = self._readable.get(kind, 0)
            if start >= stop:
                return
        runs = self._runs.get(kind, ())
        if runs:
            last = runs[-1]
            if (
                last.start <= start
                and stop <= last.start + len(last.targets)
                and last.access.read
                and last.access.write
                and not isinstance(last.targets[0], c.SpanEntry)
            ):
                return
        i = bisect_right(runs, start, key=_run_start) - 1
        while start < stop:
            if i < 0 or i >= len(runs) or not runs[i].start <= start < runs[i].end:
                raise KeyError((kind, start))
            run = runs[i]
            end = min(stop, run.end)
            if not run.access.read or (end > writable and not run.access.write):
                raise ValueError("write to protected page")
            if end > writable and isinstance(run.targets[0], c.SpanEntry):
                for page in range(max(start, writable), end):
                    span = run.targets[page - run.start]
                    if isinstance(span, c.SpanEntry) and span.len:
                        raise ValueError("write to protected page")
            start = end
            i += 1
        if prefix:
            self._readable[kind] = stop

    def __iter__(self) -> Iterator[tuple[int, int]]:
        for kind, runs in self._runs.items():
            for run in runs:
                for page in range(run.start, run.end):
                    yield kind, page

    def __len__(self) -> int:
        return sum(len(run.targets) for runs in self._runs.values() for run in runs)


class FlatPageTable(Sequence[tuple[int, int] | None]):
    """Page table with flat storage and optional (pool, physical page) entries."""

    __slots__ = ("pools", "phys")

    def __init__(self) -> None:
        self.pools: list[int] = untracked_list()
        self.phys: list[int] = untracked_list()

    def set_range(self, pool_id: int, first_page: int, pages: list[int]) -> None:
        n = len(pages)
        end = first_page + n
        cur = len(self.phys)
        if cur < end:
            pad = end - cur
            self.phys.extend([-1] * pad)
            self.pools.extend([-1] * pad)
        if n > 0:
            self.phys[first_page:end] = pages
            self.pools[first_page:end] = [pool_id] * n

    def __len__(self) -> int:
        return len(self.phys)

    def __bool__(self) -> bool:
        return bool(self.phys)

    @overload
    def __getitem__(self, idx: int) -> tuple[int, int] | None: ...

    @overload
    def __getitem__(self, idx: slice) -> list[tuple[int, int] | None]: ...

    def __getitem__(
        self, idx: int | slice
    ) -> tuple[int, int] | None | list[tuple[int, int] | None]:
        if isinstance(idx, slice):
            return [
                (pool, phys) if phys >= 0 else None
                for pool, phys in zip(self.pools[idx], self.phys[idx])
            ]
        phys = self.phys[idx]
        if phys < 0:
            return None
        return (self.pools[idx], phys)

    def __iter__(self) -> Iterator[tuple[int, int] | None]:
        for pool, phys in zip(self.pools, self.phys):
            yield (pool, phys) if phys >= 0 else None


class _ConstraintTriggerTracker:
    """Zero-compilation activation tracker for TP followers without a local matcher."""

    __slots__ = (
        "activation",
        "trigger_token_ids",
        "bound_token_id",
        "in_thinking",
        "thinking_end_token_id",
        "eos_token",
        "trigger_progress",
        "bound_fired",
        "tokens_after_eos",
        "_failure",
    )

    def __init__(
        self,
        constraint: Mapping[str, Any],
        *,
        in_thinking: bool,
        thinking_end_token_id: int | None,
        eos_token: int,
    ) -> None:
        self.activation = int(
            constraint.get("activation", sc.CONSTRAINT_ACTIVATION_IMMEDIATE)
        )
        self.trigger_token_ids = tuple(
            int(t) for t in constraint.get("trigger_token_ids", ())
        )
        bound = constraint.get("bound_token_id")
        self.bound_token_id = None if bound is None else int(bound)
        self.in_thinking = bool(in_thinking)
        self.thinking_end_token_id = thinking_end_token_id
        self.eos_token = -1 if eos_token is None else int(eos_token)
        self.trigger_progress = 0
        self.bound_fired = False
        self.tokens_after_eos = -1
        self._failure = [0] * len(self.trigger_token_ids)
        for i in range(1, len(self.trigger_token_ids)):
            self._failure[i] = self._advance(
                self._failure[i - 1], self.trigger_token_ids[i]
            )

    def _advance(self, progress: int, token: int) -> int:
        while progress and token != self.trigger_token_ids[progress]:
            progress = self._failure[progress - 1]
        return progress + int(token == self.trigger_token_ids[progress])

    def is_terminated(self) -> bool:
        return self.tokens_after_eos >= 0

    def is_constrained(self, extra_generated: Iterable[int] = ()) -> bool:
        if self.tokens_after_eos >= 0:
            return False
        if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
            return not self.in_thinking or self.thinking_end_token_id in extra_generated
        if self.activation == sc.CONSTRAINT_ACTIVATION_IMMEDIATE or self.bound_fired:
            return True
        progress = self.trigger_progress
        if progress == len(self.trigger_token_ids):
            return True
        if not progress and type(extra_generated) in (list, tuple):
            if not extra_generated:
                return False
            if self.trigger_token_ids[0] not in extra_generated:
                return self.bound_token_id in extra_generated
        for token in extra_generated:
            progress = self._advance(progress, token)
            if token == self.bound_token_id or progress == len(self.trigger_token_ids):
                return True
        return False

    def trigger_guard_token(self) -> int:
        if self.tokens_after_eos >= 0 or self.is_constrained():
            return -1
        if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
            return (
                self.thinking_end_token_id
                if self.thinking_end_token_id is not None
                else -1
            )
        if self.bound_token_id is not None:
            return self.bound_token_id
        return self.trigger_token_ids[0] if len(self.trigger_token_ids) == 1 else -1

    def unchanged_by(self, tokens: list[int]) -> bool:
        if self.tokens_after_eos >= 0 or self.bound_fired or self.trigger_progress:
            return False
        if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
            return self.in_thinking and self.thinking_end_token_id not in tokens
        return (
            self.activation == sc.CONSTRAINT_ACTIVATION_TRIGGERED
            and bool(self.trigger_token_ids)
            and self.trigger_token_ids[0] not in tokens
            and self.bound_token_id not in tokens
        )

    def accept_token(self, token: int) -> None:
        if self.tokens_after_eos >= 0:
            self.tokens_after_eos += 1
        elif (
            self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING
            and self.in_thinking
        ):
            self.in_thinking = token != self.thinking_end_token_id
        elif self.trigger_progress < len(self.trigger_token_ids):
            self.trigger_progress = self._advance(self.trigger_progress, token)
            self.bound_fired |= token == self.bound_token_id
        elif self.eos_token >= 0 and token == self.eos_token:
            self.tokens_after_eos = 0


@dataclass(slots=True)
class SlotState:
    """Mutable per-sequence state tracked by an engine while a slot is acquired."""

    slot: int
    sampling: SamplingParams
    max_new_tokens: int
    ref: c.SlotRef | None = None
    spec: c.GenerationSpec | None = None
    stream_id: int = 0
    protected_r: int = 0
    rng_state: int = 0
    producer: int = 0
    draft_ticket: int = 0
    draft_width: int = 0
    mappings: PageMappings = field(default_factory=PageMappings)
    min_p: float = 0.0
    logprobs: int | None = None
    thinking_budget: int | None = None
    starts_in_reasoning: bool = False
    thinking_end_token_id: int | None = None
    in_thinking: bool = False
    thinking_tokens_used: int = 0
    think_end_index: int | None = None
    banned_tokens: tuple[int, ...] = ()
    constraint: dict[str, Any] | None = None
    grammar_matcher: Any = None
    _constraint_tracker: _ConstraintTriggerTracker | None = field(init=False, default=None)
    grammar_tokens_accepted: int = 0
    restore_epoch: int = 0
    control_gate_spec: ControlGateSpec | None = None
    control_gate_state: int = field(init=False, default=0)
    _static_bans: tuple[int, ...] = field(init=False, default=())
    _gate_bans: tuple[int, ...] = field(init=False, default=())
    draft_greedy: bool = False
    needs_prompt_tracking: bool = False
    needs_gen_counts: bool = False
    fast_sampling_eligible: bool = True
    generated: int = 0
    _recorded_gen_count: int = 0
    position: int = 0
    last_sampled_token: int | None = None
    draft_tokens: list[int] = field(default_factory=untracked_list)
    rng_stream: int = 0
    finished: bool = False
    finish_reason: FinishReason | None = None
    prompt_len: int | None = None
    prompt_token_ids: set[int] = field(default_factory=set)
    generated_tokens: list[int] = field(default_factory=untracked_list)
    generated_token_counts: dict[int, int] = field(default_factory=dict)
    # Page mappings by cache kind.
    page_tables: dict[int, FlatPageTable] = field(default_factory=dict)
    # Flat physical page IDs use -1 for unmapped pages.
    page_phys_tables: dict[int, list[int]] = field(default_factory=dict)
    custom_state: dict[str, Any] = field(default_factory=dict)
    staged_inactive: bool = False
    frozen: bool = False
    owner_epoch: int = 0
    retain_history: bool = False

    @property
    def _fast_rw_pages(self) -> int:
        """Common contiguous writable prefix across mapped cache kinds."""
        return self.mappings._common_rw

    @property
    def pending_score(self) -> c.ScoreEntry | None:
        saved = self.custom_state.get("pending_score")
        return saved[1] if saved is not None and saved[0] == self.generated else None

    def __post_init__(self) -> None:
        if self.banned_tokens:
            self.banned_tokens = intern_banned_tokens(self.banned_tokens)
        if self.control_gate_spec is not None:
            self._static_bans = self.banned_tokens
            self._set_gate_state(self.control_gate_spec.initial_state)
        s = self.sampling
        self.needs_prompt_tracking = s.repetition_penalty != 1.0
        self.needs_gen_counts = (
            s.frequency_penalty != 0.0
            or s.presence_penalty != 0.0
            or s.repetition_penalty != 1.0
        )
        if self.constraint is not None:
            self._constraint_tracker = _ConstraintTriggerTracker(
                self.constraint,
                in_thinking=self.in_thinking,
                thinking_end_token_id=self.thinking_end_token_id,
                eos_token=self.sampling.eos_token,
            )
        self.refresh_fast_sampling_eligible()

    def refresh_fast_sampling_eligible(self) -> bool:
        """Refresh eligibility for the sampling fast path."""
        s = self.sampling
        if (
            self.logprobs is not None
            or self.banned_tokens
            or self.dynamic_banned_tokens()
            or self.min_p > 0.0
            or self.needs_gen_counts
            or (s.temperature > 0.0 and ((0.0 < s.top_p < 1.0) or s.top_k > 0))
        ):
            self.fast_sampling_eligible = False
            return False
        if self.is_constraint_active():
            self.fast_sampling_eligible = False
            return False
        if (
            self.in_thinking
            and self.thinking_budget is not None
            and self.thinking_end_token_id is not None
            and self.thinking_tokens_used + 1 > self.thinking_budget
        ):
            self.fast_sampling_eligible = False
            return False
        self.fast_sampling_eligible = True
        return True

    def set_grammar_matcher(self, matcher: Any) -> None:
        self.grammar_matcher = matcher
        if self.constraint is not None and self._constraint_tracker is None:
            self._constraint_tracker = _ConstraintTriggerTracker(
                self.constraint,
                in_thinking=self.in_thinking,
                thinking_end_token_id=self.thinking_end_token_id,
                eos_token=self.sampling.eos_token,
            )
        self.refresh_fast_sampling_eligible()

    def preview_thinking_state(
        self, extra_generated: Iterable[int] = ()
    ) -> tuple[bool, int]:
        """Preview reasoning status and token use after the proposed suffix."""
        in_think = self.in_thinking
        used = self.thinking_tokens_used
        if not in_think:
            return False, used
        end_id = self.thinking_end_token_id
        for tok in extra_generated:
            if not in_think:
                break
            if end_id is not None and int(tok) == end_id:
                in_think = False
            else:
                used += 1
        return in_think, used

    def needs_forced_thinking_end(self, extra_generated: Iterable[int] = ()) -> bool:
        """Return whether the next token must end reasoning."""
        if (
            not self.in_thinking
            or self.thinking_budget is None
            or self.thinking_end_token_id is None
        ):
            return False
        if not extra_generated:
            return self.thinking_tokens_used >= self.thinking_budget
        in_think, used = self.preview_thinking_state(extra_generated)
        return in_think and used >= self.thinking_budget

    def is_grammar_active(self, extra_generated: Iterable[int] = ()) -> bool:
        """True when structured-output grammar masking applies to the next token."""
        matcher = self.grammar_matcher
        return matcher is not None and matcher.is_constrained(extra_generated)

    def is_constraint_active(self, extra_generated: Iterable[int] = ()) -> bool:
        """Rank-uniform constraint activity predicate shared by owner and follower TP ranks.

        Uses the deterministic wire-state tracker whenever a wire constraint is
        present so owner and follower ranks always agree on collective shared
        arena entry and CUDA graph selection, even if rank 0's local grammar
        session terminates before EOS.
        """
        tracker = self._constraint_tracker
        if tracker is not None:
            return tracker.is_constrained(extra_generated)
        matcher = self.grammar_matcher
        return matcher is not None and matcher.is_constrained(extra_generated)

    def has_possible_gate_transition(self, *, check_trigger: bool = True) -> bool:
        """Whether a committed token could change the successor's controls."""
        gate = self.control_gate_spec
        if self.in_thinking:
            return True
        if gate is not None:
            state = self.control_gate_state
            if (
                type(gate) is not ControlGateSpec
                or not 0 <= state < len(gate._edges)
                or gate._edges[state]
            ):
                return True
        if not check_trigger:
            return False
        tracker = self._constraint_tracker
        if tracker is None:
            tracker = self.grammar_matcher
        if tracker is None:
            return False
        if not hasattr(tracker, "is_terminated"):
            return True
        if tracker.is_terminated():
            return False
        # A bound trigger can already constrain sampling while its required
        # multi-token prefix is still incomplete.
        return not tracker.is_constrained() or (
            getattr(tracker, "bound_fired", False)
            and tracker.trigger_progress < len(tracker.trigger_token_ids)
        )

    def needs_trigger_preview(self, width: int) -> bool:
        """Can an unknown Draft activate the matcher without hitting its guard?"""
        tracker = self._constraint_tracker or self.grammar_matcher
        if tracker is None or width <= 0 or tracker.is_constrained():
            return False
        if tracker.is_terminated():
            return False
        trigger = tracker.trigger_token_ids
        if not trigger or len(trigger) - tracker.trigger_progress > width:
            return False
        # A bound ID can be independent of the token completing the trigger.
        return tracker.trigger_guard_token() != trigger[-1]

    def inactive_for_verify(self, width: int, drafts: Sequence[int] | None) -> bool:
        """Prove that no accepted prefix needs a grammar mask.

        A sampler guard can truncate a proposal at activation. It cannot prove
        inactivity for adaptive row selection before the sampler runs.
        """
        matcher = self.grammar_matcher
        tracker = self._constraint_tracker
        if (
            self.finished
            # The exact proposal check below handles pending triggers.
            or self.has_possible_gate_transition(check_trigger=False)
            or width <= 0
            or tracker is None
            or tracker.is_terminated()
            or tracker.is_constrained()
            or self.is_grammar_active()
            or (self.constraint is not None and self.constraint.get("fallback"))
            or (matcher is not None and matcher.is_terminated())
        ):
            return False
        if drafts is None:
            # A bound token is an independent activation route.
            trigger = tracker.trigger_token_ids
            remaining = len(trigger) - tracker.trigger_progress
            return remaining > width and tracker.bound_token_id is None
        if (
            len(drafts) != width
            or tracker.is_constrained(drafts)
            or self.is_grammar_active(drafts)
        ):
            return False
        if self.generated + width + 1 >= self.max_new_tokens:
            return False
        return not any(
            t == self.sampling.eos_token or t in (self.sampling.stop_token_ids or ())
            or (self.spec is not None and t in self.spec.eos_token_ids)
            for t in drafts
        )

    def constraint_trigger_guard_token(self) -> int:
        """Return the trigger-boundary guard token for both owner and follower ranks."""
        tracker = self._constraint_tracker
        if tracker is not None:
            return tracker.trigger_guard_token()
        matcher = self.grammar_matcher
        if matcher is None or matcher.is_constrained():
            return -1
        return matcher.trigger_guard_token()

    def effective_verify_guard_token(self) -> int:
        """Combine wire activation and reachable gate edges into one GPU guard."""
        guard = self.constraint_trigger_guard_token()
        gate = self.control_gate_spec
        if gate is None:
            return guard
        state = self.control_gate_state
        if type(gate) is not ControlGateSpec or not 0 <= state < len(gate._edges):
            return -2
        if guard >= 0 and (
            guard in gate.bans[state] or guard in hint_bans(self._static_bans)
        ):
            guard = -1
        for token in gate._edges[state]:
            if token in gate.bans[state] or token in hint_bans(self._static_bans):
                continue
            if guard >= 0 and token != guard:
                return -2
            guard = token
        return guard

    def allows_grammar_hint(
        self, token: int, extra_generated: Iterable[int] = ()
    ) -> bool:
        """Keep singleton hints consistent with the gate at the proposed prefix."""
        if token in hint_bans(self._static_bans):
            return False
        if self.control_gate_spec is None:
            return token not in hint_bans(self.banned_tokens)
        state = self.control_gate_state
        for candidate in extra_generated:
            state = self.control_gate_spec.advance(state, candidate)
        return token not in self.control_gate_spec.bans[state]

    def _bans_for_state(self, state: int) -> tuple[int, ...]:
        gate = self.control_gate_spec
        assert gate is not None
        return gate.bans[state]

    def _set_gate_state(self, state: int) -> None:
        self.control_gate_state = state
        bans = self._bans_for_state(state)
        # Native sampling holds four IDs in registers. Re-anchor on transitions
        # and send any excess through the existing sparse deny list.
        self._gate_bans = bans[:4]
        self.banned_tokens = self._static_bans
        if len(bans) > 4:
            self.banned_tokens = intern_banned_tokens(
                self._static_bans
                + tuple(t for t in bans[4:] if t not in self._static_bans)
            )

    def dynamic_banned_tokens(
        self, extra_generated: Iterable[int] = ()
    ) -> tuple[int, ...]:
        gate = self.control_gate_spec
        if gate is None:
            return ()
        state = self.control_gate_state
        for token in extra_generated:
            state = gate.advance(state, token)
        if state == self.control_gate_state:
            return self._gate_bans
        return self._bans_for_state(state)

    def record_prompt_tokens(self, tokens: Iterable[int], end_position: int) -> None:
        """Track prompt tokens when the repetition penalty needs them."""
        if self.needs_prompt_tracking:
            self.prompt_token_ids.update(tokens)
            self.prompt_token_ids.discard(-1)
        if self.generated == 0:
            cur = self.prompt_len or 0
            ep = int(end_position)
            self.prompt_len = ep if ep > cur else cur

    def try_commit_verify_block(self, tokens: list[int]) -> bool:
        """Commit an entire ordinary block, or leave all state for scalar replay."""
        n = len(tokens)
        sampling = self.sampling
        if (
            n < 1
            or self.finished
            or self.generated + n >= self.max_new_tokens
            or self.needs_gen_counts
            or min(tokens) < 0
            or sampling.eos_token in tokens
            or (
                sampling.stop_token_ids
                and any(t in tokens for t in sampling.stop_token_ids)
            )
            or (
                self.spec and self.spec.eos_token_ids
                and any(t in tokens for t in self.spec.eos_token_ids)
            )
            or (self.in_thinking and self.thinking_end_token_id in tokens)
        ):
            return False
        gate = self.control_gate_spec
        if gate is not None and (
            type(gate) is not ControlGateSpec
            or not gate._edges[self.control_gate_state].keys().isdisjoint(tokens)
        ):
            return False
        tracker = self._constraint_tracker
        if tracker is not None and not tracker.unchanged_by(tokens):
            return False
        matcher = self.grammar_matcher
        if matcher is not None:
            accept = getattr(matcher, "try_accept_inactive", None)
            if accept is None or not accept(tokens):
                return False
        if self.prompt_len is None:
            self.prompt_len = self.position
        if self.retain_history:
            self.generated_tokens.extend(tokens)
        self.generated += n
        self._recorded_gen_count += n
        if self.in_thinking:
            self.thinking_tokens_used += n
            if (
                self.thinking_budget is not None
                and self.thinking_end_token_id is not None
                and self.thinking_tokens_used + 1 > self.thinking_budget
            ):
                self.fast_sampling_eligible = False
        return True

    def record_generated_token(self, token_id: int, *, masked_tail=False) -> None:
        """Update penalties, reasoning budget and grammar for a committed token."""
        t = int(token_id)
        matcher = self.grammar_matcher
        tracker = self._constraint_tracker
        changed = False
        active = matcher is not None and matcher.is_constrained()
        was_active = tracker.is_constrained() if tracker is not None else active
        if matcher is not None:
            commit = matcher.accept_token
            if (
                masked_tail and active and self.generated < self.max_new_tokens
                and t != self.sampling.eos_token
                and t not in (self.sampling.stop_token_ids or ())
                and not (self.spec and t in self.spec.eos_token_ids)
            ):
                commit = getattr(matcher, "commit_masked_token", commit)
            if commit(t):
                self.grammar_tokens_accepted += int(active)
            else:
                # A committed token cannot be retried as a speculative rejection.
                raise ValueError("committed token violates output constraint")
        if tracker is not None:
            tracker.accept_token(t)
        if self.prompt_len is None:
            self.prompt_len = self.position
        idx = self._recorded_gen_count
        self._recorded_gen_count = idx + 1
        if self.needs_gen_counts or self.retain_history:
            self.generated_tokens.append(t)
        if self.needs_gen_counts:
            counts = self.generated_token_counts
            counts[t] = counts.get(t, 0) + 1
        if self.in_thinking:
            if (
                self.thinking_end_token_id is not None
                and t == self.thinking_end_token_id
            ):
                self.in_thinking = False
                self.think_end_index = idx
                changed = True
            else:
                self.thinking_tokens_used += 1
                if (
                    self.fast_sampling_eligible
                    and self.thinking_budget is not None
                    and self.thinking_end_token_id is not None
                    and self.thinking_tokens_used + 1 > self.thinking_budget
                ):
                    self.fast_sampling_eligible = False
        gate = self.control_gate_spec
        if gate is not None:
            next_state = gate.advance(self.control_gate_state, t)
            if next_state != self.control_gate_state:
                self._set_gate_state(next_state)
                changed = True
        if changed or (
            (tracker is not None or matcher is not None)
            and was_active != self.is_constraint_active()
        ):
            self.refresh_fast_sampling_eligible()

    def check_finish_after_token(self, token_id: int) -> FinishReason | None:
        """Evaluate EOS / stop-token / length termination after emitting `token_id`."""
        if token_id == self.sampling.eos_token or (
            self.spec and token_id in self.spec.eos_token_ids
        ):
            self.finished = True
            self.finish_reason = FinishReason.EOS
            return FinishReason.EOS
        if self.sampling.stop_token_ids and token_id in self.sampling.stop_token_ids:
            self.finished = True
            self.finish_reason = FinishReason.STOP
            return FinishReason.STOP
        if self.generated >= self.max_new_tokens:
            self.finished = True
            self.finish_reason = FinishReason.LENGTH
            return FinishReason.LENGTH
        return None


class SlotTable:
    """Tracks active slots, page tables, sampling parameters, and lookahead buffers."""

    __slots__ = (
        "max_seqs", "_slots", "_active_count", "_generations", "_arena", "_inactive",
        "_claims", "_indexed_slots",
    )

    def __init__(self, max_seqs: int) -> None:
        if max_seqs <= 0:
            raise ValueError("max_seqs must be positive")
        self.max_seqs = max_seqs
        self._slots: list[SlotState | None] = [None] * max_seqs
        self._active_count = 0
        self._generations = [-1] * max_seqs
        self._inactive: dict[int, SlotState] = {}
        # Per region and physical page, -1 denotes a writer and >0 counts readers.
        self._claims: dict[int, dict[int, int]] = {}
        self._indexed_slots: set[int] = set()
        self._arena: SharedGrammarArena | None = None

    def bind_grammar_arena(self, arena: SharedGrammarArena | None) -> None:
        """Opt into owner-only matching before acquiring any slots.

        The TP orchestrator must then use shared_grammar_batch on every rank
        and release the arena after all local consumers have retired.
        """
        if self._active_count:
            raise RuntimeError("cannot change grammar ownership with active slots")
        self._arena = arena
        unlink_fn = getattr(arena, "unlink_if_all_attached", None)
        if callable(unlink_fn):
            unlink_fn()

    def shared_grammar_batch(
        self, seq: int, refs: Sequence[c.SlotRef], *, timeout_s: float = 30
    ) -> GrammarBatch:
        arena = self._arena
        if arena is None:
            raise RuntimeError("no shared grammar arena")
        try:
            states = [self.require(ref) for ref in refs]
            if any(st.frozen or st.staged_inactive for st in states):
                raise LookupError("inactive grammar slot")
        except LookupError:
            arena.abort()
            raise
        if arena.rank:
            return arena.wait(seq, refs, timeout_s=timeout_s)
        return arena.publish(seq, states, timeout_s=timeout_s)

    def __len__(self) -> int:
        return self._active_count

    def __contains__(self, slot: int) -> bool:
        return 0 <= slot < self.max_seqs and self._slots[slot] is not None

    def active_slots(self) -> list[int]:
        return [i for i, st in enumerate(self._slots) if st is not None]

    def get(self, slot: int) -> SlotState | None:
        if 0 <= slot < self.max_seqs:
            return self._slots[slot]
        return None

    def require(self, ref):
        state = self.get(ref.slot)
        if state is None or state.ref != ref:
            raise LookupError("stale slot generation")
        return state

    def install(self, st):
        slot = st.slot
        if not 0 <= slot < self.max_seqs or st.ref is None or st.ref.slot != slot:
            raise ValueError("invalid slot index")
        previous = self.get(slot)
        if (
            previous is not None
            and previous.ref == st.ref
            and previous.mappings._runs == st.mappings._runs
        ):
            # Non-truncating restores share immutable runs. Their page claims
            # remain valid, including the reference counts of shared prefixes.
            self._publish(st)
            return
        if previous is not None:
            self._forget_claims(previous)
        added = []
        try:
            for claim in st.mappings.fixed_ranges():
                self._claim_pages(*claim)
                added.append(claim)
        except BaseException:
            for claim in added:
                self._adjust_claims(*claim, -1)
            if previous is not None:
                for claim in previous.mappings.fixed_ranges():
                    self._adjust_claims(*claim, 1)
                    self._indexed_slots.add(slot)
            raise
        if previous is None:
            self._active_count += 1
        if added:
            self._indexed_slots.add(slot)
        self._publish(st)

    def _publish(self, st):
        slot = st.slot
        self._slots[slot] = st
        self._generations[slot] = st.ref.generation
        if st.staged_inactive or st.frozen:
            self._inactive[slot] = st
        else:
            self._inactive.pop(slot, None)

    def _claim_pages(self, region, write, pages):
        counts = self._claims.setdefault(region, {})
        for i, page in enumerate(pages):
            count = counts.get(page, 0)
            if count < 0 or (write and count):
                self._adjust_claims(region, write, pages[:i], -1)
                raise ValueError("page already owned by another mapping")
            counts[page] = -1 if write else count + 1

    def _adjust_claims(self, region, write, pages, direction):
        counts = self._claims.setdefault(region, {})
        delta = -direction if write else direction
        for page in pages:
            value = counts.get(page, 0) + delta
            if value:
                counts[page] = value
            else:
                counts.pop(page, None)
        if not counts:
            self._claims.pop(region, None)

    def _forget_claims(self, st):
        if st.slot in self._indexed_slots:
            for region, write, pages in st.mappings.fixed_ranges():
                self._adjust_claims(region, write, pages, -1)
            self._indexed_slots.remove(st.slot)

    def map_pages(self, st, op):
        if self.get(st.slot) is not st or st.ref != op.slot_ref:
            raise LookupError("stale slot generation")
        if not op.pages:
            st.mappings.map_pages(op)
            return
        old = list(st.mappings.fixed_ranges(
            op.kind, op.first_page, op.first_page + len(op.pages)
        ))
        for region, write, pages in old:
            self._adjust_claims(region, write, pages, -1)
        try:
            self._claim_pages(op.region_id, op.access.write, op.pages)
            try:
                st.mappings.map_pages(op)
            except BaseException:
                self._adjust_claims(op.region_id, op.access.write, op.pages, -1)
                raise
        except BaseException:
            for region, write, pages in old:
                self._adjust_claims(region, write, pages, 1)
            raise
        self._indexed_slots.add(st.slot)

    def _bind_follower(self, st, engine):
        """Shared host grammars use only the wire tracker on followers."""

    def build(self, op, engine, *, restore=False, defer_matcher=False):
        ref = op.slot_ref
        if not 0 <= ref.slot < self.max_seqs or (
            not restore
            and (
                ref.generation <= self._generations[ref.slot]
                or self.get(ref.slot) is not None
            )
        ):
            raise LookupError("slot unavailable")
        spec = op.spec
        lim = engine.plan["limits"]
        if (
            spec.prompt_len > lim["max_prompt_tokens"]
            or spec.prompt_len + spec.max_new_tokens - 1 > lim["max_context_tokens"]
        ):
            raise ValueError("context exceeded")
        started = time.monotonic_ns()
        cpu_start = time.thread_time_ns()
        pol = policy(
            spec,
            engine.registry,
            engine.plan["identity"]["vocab_size"],
            engine.plan["generation"],
        )
        policy_done = time.monotonic_ns()
        if pol.biases:
            raise ValueError("sparse bias unsupported by runner")
        st = SlotState(
            ref.slot,
            pol.sampling,
            spec.max_new_tokens,
            ref=ref,
            spec=spec,
            stream_id=op.stream_id,
            prompt_len=spec.prompt_len,
            min_p=pol.min_p,
            logprobs=pol.logprobs,
            banned_tokens=pol.banned_tokens,
            constraint=pol.constraint,
            control_gate_spec=pol.control_gate,
            starts_in_reasoning=pol.starts_in_reasoning,
            in_thinking=pol.starts_in_reasoning,
            thinking_end_token_id=pol.thinking_end_token_id,
            thinking_budget=pol.thinking_budget,
            rng_stream=spec.seed,
        )
        st.needs_prompt_tracking &= bool(pol.history_scope)
        st.retain_history = any(
            (d["namespace"], d["name"])
            in (("vendor.keel", "elastic_cut"), ("std", "slot_freeze"))
            for d in engine.plan.get("extensions", ())
        )
        st.custom_state["acquire"] = op
        st.custom_state["policy"] = pol
        state_done = manager_ready = time.monotonic_ns()
        if not defer_matcher and pol.constraint and (
            self._arena is None or self._arena.rank == 0
        ):
            gm = engine._ensure_grammar_manager()
            manager_ready = time.monotonic_ns()
            if gm is None:
                raise ValueError("constraint compiler unavailable")
            st.set_grammar_matcher(
                gm.create_session(
                    pol.constraint,
                    in_thinking=st.in_thinking,
                    thinking_end_token_id=st.thinking_end_token_id,
                )
            )
            st.custom_state["initial_grammar_epoch"] = getattr(
                st.grammar_matcher, "state_epoch", None
            )
        elif not defer_matcher and pol.constraint:
            self._bind_follower(st, engine)
        finished = time.monotonic_ns()
        if finished - started >= 100_000_000:
            logger.warning(
                "Slow slot build pid=%d slot=%d stream=%d restore=%s "
                "policy_us=%d state_us=%d manager_us=%d bind_us=%d thread_cpu_us=%d "
                "rank=%s constraint=%s replica=%s",
                os.getpid(),
                ref.slot,
                op.stream_id,
                restore,
                (policy_done - started) // 1000,
                (state_done - policy_done) // 1000,
                (manager_ready - state_done) // 1000,
                (finished - manager_ready) // 1000,
                (time.thread_time_ns() - cpu_start) // 1000,
                getattr(engine, "rank", None),
                pol.constraint.get("type") if pol.constraint else None,
                self._arena is not None and self._arena.rank > 0,
            )
        return st

    def restore(
        self, op, engine, *, portable_state=None, retained_only=False, program=None
    ):
        old = self.require(op.slot_ref)
        if old.frozen or old.staged_inactive:
            raise LookupError("slot unavailable for restore")
        ext = engine.registry.decode(op.ext, "restore")
        if "std.gen_state" in ext:
            state = struct.unpack("<QIIQQII", ext["std.gen_state"])
            if state != (
                op.prompt_len,
                op.generated_g,
                op.original_budget,
                op.rng_seed,
                op.rng_state,
                0,
                0,
            ):
                raise ValueError("contradictory generation state")
        g = op.generated_g
        if (
            old.prompt_len != op.prompt_len
            or old.max_new_tokens != op.original_budget
            or g > op.original_budget
            or bool(g) != (op.pending_token is not None)
            or (
                op.cursor_c != op.prompt_len + g - 1
                if g
                else op.cursor_c > op.prompt_len
            )
            or op.protected_r > op.prompt_len
            or op.protected_r < old.protected_r
        ):
            raise ValueError("invalid continuation cut")
        history = op.history_tokens
        if not history and g == 1:
            history = [op.pending_token]
        if (
            len(history) not in (g, g + op.prompt_len)
            or (g and history[-1] != op.pending_token)
            or any(not 0 <= t < engine.plan["identity"]["vocab_size"] for t in history)
        ):
            raise ValueError("incomplete history")
        pol = old.custom_state.get("policy")
        reused_matcher = False
        if pol is not None:
            st = SlotState(
                old.slot,
                replace(pol.sampling, seed=op.rng_seed),
                old.max_new_tokens,
                ref=old.ref,
                spec=old.spec,
                stream_id=old.stream_id,
                prompt_len=old.prompt_len,
                min_p=pol.min_p,
                logprobs=pol.logprobs,
                banned_tokens=pol.banned_tokens,
                constraint=pol.constraint,
                control_gate_spec=pol.control_gate,
                starts_in_reasoning=pol.starts_in_reasoning,
                in_thinking=pol.starts_in_reasoning,
                thinking_end_token_id=pol.thinking_end_token_id,
                thinking_budget=pol.thinking_budget,
                rng_stream=op.rng_seed,
            )
            st.needs_prompt_tracking &= bool(pol.history_scope)
            st.retain_history = old.retain_history
            st.custom_state["acquire"] = old.custom_state["acquire"]
            st.custom_state["policy"] = pol
            if portable_state is None and pol.constraint and (
                self._arena is None or self._arena.rank == 0
                or old.grammar_matcher is not None
            ):
                init_epoch = old.custom_state.get("initial_grammar_epoch")
                matcher_epoch = getattr(old.grammar_matcher, "state_epoch", None)
                old_pristine = (
                    old.grammar_matcher is not None
                    and old.generated == 0
                    and old._recorded_gen_count == 0
                    and old.position == 0
                    and old.grammar_tokens_accepted == 0
                    and not old.finished
                    and old.in_thinking == old.starts_in_reasoning
                    and (init_epoch is None or matcher_epoch == init_epoch)
                )
                if old_pristine:
                    st.set_grammar_matcher(old.grammar_matcher)
                    reused_matcher = True
                elif hasattr(old.grammar_matcher, "fresh"):
                    st.set_grammar_matcher(old.grammar_matcher.fresh())
                else:
                    gm = engine._ensure_grammar_manager()
                    if gm is None:
                        raise ValueError("constraint compiler unavailable")
                    st.set_grammar_matcher(
                        gm.create_session(
                            pol.constraint,
                            in_thinking=st.in_thinking,
                            thinking_end_token_id=st.thinking_end_token_id,
                        )
                    )
                st.custom_state["initial_grammar_epoch"] = getattr(
                    st.grammar_matcher, "state_epoch", None
                )
            # A host-only follower keeps the wire tracker and no matcher.
        else:
            st = self.build(
                old.custom_state["acquire"], engine, restore=True,
                defer_matcher=portable_state is not None,
            )
            st.sampling = replace(st.sampling, seed=op.rng_seed)
            st.rng_stream = op.rng_seed
        if (st.needs_prompt_tracking and op.cursor_c and len(history) == g
                and portable_state is None):
            raise ValueError("missing prompt history")
        if portable_state is None:
            st.prompt_token_ids.update(history[: len(history) - g])
        else:
            st.prompt_token_ids.update(portable_state["prompt_seen"])
        st.rng_state = op.rng_state
        st.position = op.cursor_c
        st.protected_r = op.protected_r
        st.last_sampled_token = op.pending_token
        st.restore_epoch = old.restore_epoch + 1
        st.owner_epoch = old.owner_epoch
        old_matcher_epoch = getattr(old.grammar_matcher, "state_epoch", 0)
        try:
            generated = history[len(history) - g :]
            if portable_state is not None and g >= 32 and not st.needs_gen_counts:
                # A trigger-free prefix can use the same policy and stop
                # checks as Verify. The portable matcher replays separately.
                tracker = st._constraint_tracker
                end = g
                if tracker is not None and tracker.trigger_token_ids:
                    for guard in (tracker.trigger_token_ids[0], tracker.bound_token_id):
                        if guard is not None:
                            try:
                                end = generated.index(guard, 0, end)
                            except ValueError:
                                pass
                if end and st.try_commit_verify_block(generated[:end]):
                    generated = generated[end:]
            for tok in generated:
                if st.finished:
                    raise ValueError("history after stop")
                st.record_generated_token(tok)
                st.generated += 1
                st.check_finish_after_token(tok)
            page = engine.plan["execution"]["page_tokens"]
            extent = (max(op.cursor_c, op.protected_r) + page - 1) // page
            st.mappings = old.mappings.prefix(
                extent if op.drop_stale_mappings else None
            )
            for k, t in old.page_tables.items():
                end = extent if op.drop_stale_mappings else len(t)
                table = st.page_tables[k] = FlatPageTable()
                table.phys = gc_untrack(t.phys[:end])
                table.pools = gc_untrack(t.pools[:end])
                st.page_phys_tables[k] = table.phys
            if portable_state is not None:
                from .elastic import finish_restore

                st.mappings.refresh_common_rw(engine.page_kinds)

                finish_restore(
                    engine, st, op, portable_state, retained_only=retained_only,
                    program=program,
                )
            else:
                engine.restore_state(st, op, ext)
        except BaseException:
            if reused_matcher and old.grammar_matcher is not None:
                old.grammar_matcher.reset()
                old.custom_state["initial_grammar_epoch"] = getattr(
                    old.grammar_matcher, "state_epoch", None
                )
            raise
        if portable_state is None and st.grammar_matcher is not None:
            st.grammar_matcher.mark_restored(old_matcher_epoch)
            if g == 0:
                st.custom_state["initial_grammar_epoch"] = getattr(
                    st.grammar_matcher, "state_epoch", None
                )
        self.install(st)

    def release(self, slot: int) -> SlotState | None:
        if 0 <= slot < self.max_seqs:
            prev = self._slots[slot]
            if prev is not None:
                self._forget_claims(prev)
                self._inactive.pop(slot, None)
                self._slots[slot] = None
                self._active_count -= 1
            return prev
        return None

    def set_page_table(
        self,
        slot: int,
        kind: int,
        pool_id: int,
        first_page: int,
        pages: list[int],
    ) -> SlotState:
        state = self._slots[slot] if 0 <= slot < self.max_seqs else None
        if state is None:
            raise KeyError(f"slot {slot} is not acquired")
        table = state.page_tables.get(kind)
        if table is None:
            table = FlatPageTable()
            state.page_tables[kind] = table
            state.page_phys_tables[kind] = table.phys
        table.set_range(pool_id, first_page, pages)
        return state

    def clear(self):
        self._claims.clear()
        self._indexed_slots.clear()
        self._inactive.clear()
        self._slots = [None] * self.max_seqs
        self._active_count = 0
