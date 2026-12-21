# SPDX-License-Identifier: Apache-2.0
"""Standard logits processing, native SM90a HX filtered sampling, and logprobs for Keel DeepSeek V4.1."""

from __future__ import annotations

from collections.abc import Iterable
from contextvars import ContextVar
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.grammar import GrammarBatch, GrammarManager, GrammarSession
from vllm.keel.runtime.slot_table import SlotState

from . import ops
from .constraint_device import DevicePlanBatch
from .kernel_types import TokenLogprob
from .ops import verify_accept_filtered as verify_accept_filtered_step  # noqa: F401
from .workspace import copy_host_mirror

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_I64_SIGN_BIT = 1 << 63
_LCG_MUL = 6364136223846793005
_LCG_INC = 1442695040888963407

_SPEC_OP_CACHE: dict[str, bool] = {}

# Startup captures Decode separately from the live step dispatcher.
_decode_capture_aux: ContextVar[dict | None] = ContextVar(
    "decode_capture_aux", default=None
)


# The checkpoint reserves over a thousand special IDs. Bound graph variants
# while keeping the entire per-request deny list intact on each TP shard.
BANNED_CAPS = (16, 64, 256, 2048)


def banned_capacity(count: int) -> int:
    if not count:
        return 0
    for cap in BANNED_CAPS:
        if count <= cap:
            return cap
    raise ValueError(f"no graph bucket for {count} banned tokens")


_BANNED_TENSOR_CACHE_MAX = 64
_BANNED_TENSOR_CACHE: dict[tuple[int, ...], torch.Tensor] = {}
_LOCAL_BANNED_FILTER_CACHE_MAX = 256
_LOCAL_BANNED_FILTER_CACHE: dict[tuple[tuple[int, ...], int, int], tuple[int, ...]] = {}
_LOCAL_BANNED_BITMASK_CACHE_MAX = 64
_LOCAL_BANNED_BITMASK_CACHE: dict[
    tuple[tuple[int, ...], int, int], torch.Tensor
] = {}


def filter_local_banned_tokens(
    ids: tuple[int, ...] | list[int],
    vocab_begin: int,
    local_width: int,
) -> tuple[int, ...]:
    """Filter global banned token IDs to this rank's local shard ``[vocab_begin, vocab_begin + local_width)``."""
    if not ids or local_width <= 0:
        return ids if type(ids) is tuple else tuple(int(t) for t in ids)
    key_ids = ids if type(ids) is tuple else tuple(int(t) for t in ids)
    cache_key = (key_ids, int(vocab_begin), int(local_width))
    cached = _LOCAL_BANNED_FILTER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    v_beg = int(vocab_begin)
    v_end = v_beg + int(local_width)
    filtered = tuple(t for t in key_ids if v_beg <= t < v_end)
    if len(_LOCAL_BANNED_FILTER_CACHE) >= _LOCAL_BANNED_FILTER_CACHE_MAX:
        _LOCAL_BANNED_FILTER_CACHE.clear()
    _LOCAL_BANNED_FILTER_CACHE[cache_key] = filtered
    return filtered


def build_local_banned_bitmask(
    ids: tuple[int, ...] | list[int],
    vocab_begin: int,
    local_width: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a ``[(local_width + 31) // 32]`` int32 local-shard banned bitmask (bit=1 iff banned).

    Only the compact CPU bitmask is cached globally so GPU memory stays strictly
    within caller-owned buffers or VMM pools.
    """
    key_ids = ids if type(ids) is tuple else tuple(int(t) for t in ids)
    v_beg = int(vocab_begin)
    local_w = int(local_width)
    cache_key = (key_ids, v_beg, local_w)
    cpu_mask = _LOCAL_BANNED_BITMASK_CACHE.get(cache_key)
    if cpu_mask is None:
        local_ids = filter_local_banned_tokens(key_ids, v_beg, local_w)
        n_words = (local_w + 31) // 32
        words = [0] * n_words
        for t in local_ids:
            lc = t - v_beg
            words[lc >> 5] |= 1 << (lc & 31)
        # Pack unsigned 32-bit patterns into signed int32 without overflow.
        signed = [w - 0x1_0000_0000 if (w & 0x8000_0000) else w for w in words]
        cpu_mask = torch.tensor(signed, dtype=torch.int32, device="cpu")
        if len(_LOCAL_BANNED_BITMASK_CACHE) >= _LOCAL_BANNED_BITMASK_CACHE_MAX:
            _LOCAL_BANNED_BITMASK_CACHE.clear()
        _LOCAL_BANNED_BITMASK_CACHE[cache_key] = cpu_mask
    if device.type == "cpu":
        return cpu_mask
    return cpu_mask.to(device=device)


def has_uniform_banned_tokens(
    states: list[SlotState],
) -> tuple[bool, tuple[int, ...]]:
    """O(B) check whether every slot shares the same banned_tokens tuple."""
    if not states:
        return True, ()
    first = states[0].banned_tokens
    if type(first) is not tuple:
        first = tuple(first)
    for i in range(1, len(states)):
        bt = states[i].banned_tokens
        if bt is not first:
            if type(bt) is not tuple:
                bt = tuple(bt)
            if bt != first:
                return False, ()
    return True, first


def get_cached_banned_tensor(ids: tuple[int, ...] | list[int]) -> torch.Tensor:
    """Return a cached 1D int32 CPU tensor for a deny list without per-step allocation."""
    key = ids if type(ids) is tuple else tuple(int(t) for t in ids)
    cached = _BANNED_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.tensor(key, dtype=torch.int32)
    if len(_BANNED_TENSOR_CACHE) >= _BANNED_TENSOR_CACHE_MAX:
        _BANNED_TENSOR_CACHE.clear()
    _BANNED_TENSOR_CACHE[key] = t
    return t


class _PinnedUploadRing:
    """Fence each host lane independently while keeping the graph address fixed."""

    def __init__(self, dst: torch.Tensor) -> None:
        self.dst = dst
        self.lanes = [
            torch.empty_like(dst, device="cpu", pin_memory=dst.is_cuda)
            for _ in range(2)
        ]
        self.events = [torch.cuda.Event() if dst.is_cuda else None for _ in range(2)]
        self.index = 0

    def acquire(self) -> torch.Tensor:
        ev = self.events[self.index]
        if ev is not None and not ev.query():
            ev.synchronize()
        return self.lanes[self.index]

    def upload(self, region=...) -> None:
        i = self.index
        if region is ...:
            self.dst.copy_(self.lanes[i], non_blocking=True)
        else:
            self.dst[region].copy_(self.lanes[i][region], non_blocking=True)
        ev = self.events[i]
        if ev is not None:
            ev.record(torch.cuda.current_stream(self.dst.device))
        self.index ^= 1


class BannedTokenBuffer:
    """Fixed graph addresses, refreshed with O(B) identity checks, local-shard filtering & 1-row GPU broadcast.

    When all active requests share the same canonical deny list (the common case
    where every request bans the same 1,272 control tokens):
    - When ``local_width > 0``, global IDs are pre-filtered to ``[vocab_begin, vocab_begin + local_width)``
      so each TP rank only stores and scans its local shard's banned IDs (and tracks ``active_count_dev``
      so ``apply_banned_only_kernel`` skips unused tail columns or returns immediately when 0 local IDs).
    - Steady-state steps return in O(B) pointer-identity checks (zero tensor alloc, zero H2D).
    - Batch-size changes broadcast or clear rows directly in GPU HBM (zero PCIe H2D).
    - First load transfers a single row and broadcasts across active rows on device.
    Heterogeneous per-request deny lists fall back to cached 1D CPU tensors + active-slice H2D.
    """

    def __init__(
        self,
        rows: int,
        width: int,
        device: torch.device,
        *,
        vocab_begin: int = 0,
        local_width: int = 0,
    ) -> None:
        self.vocab_begin = int(vocab_begin)
        self.local_width = int(local_width)
        self.ids = torch.full((rows, width), -1, dtype=torch.int32, device=device)
        self._upload = _PinnedUploadRing(self.ids)
        self.active_count_dev = torch.zeros((1,), dtype=torch.int32, device=device)
        self._active_count_val: int = 0
        self._uniform_ref: tuple[int, ...] | None = None
        self._uniform_len: int = 0
        self._row_refs: list[tuple[int, ...]] | None = None
        self._dirty_rows: int = 0

    def _set_active_count(self, count: int) -> None:
        max_width = int(self.ids.shape[1])
        clamped = min(max(0, int(count)), max_width)
        if clamped != self._active_count_val:
            self.active_count_dev.fill_(clamped)
            self._active_count_val = clamped

    def _filter(self, ids: tuple[int, ...]) -> tuple[int, ...]:
        if self.local_width > 0:
            return filter_local_banned_tokens(ids, self.vocab_begin, self.local_width)
        return ids

    def populate(self, states: list[SlotState]) -> None:
        n = len(states)
        max_rows, max_width = int(self.ids.shape[0]), int(self.ids.shape[1])
        if n > max_rows:
            raise ValueError("banned token buffer too small")
        first = states[0].banned_tokens if n else ()
        uniform = type(first) is tuple and all(
            st.banned_tokens is first for st in states
        )
        prev = self._active_count_val
        if uniform and self._uniform_ref is first:
            if self._uniform_len == n:
                return
            if prev and n > self._uniform_len:
                self.ids[self._uniform_len:n, :prev].copy_(self.ids[:1, :prev])
            elif prev:
                self.ids[n:self._uniform_len, :prev].fill_(-1)
            self._dirty_rows = n if prev else 0
            self._uniform_len = n
            return

        refs = None
        if uniform:
            local = [self._filter(first)]
        else:
            refs = [tuple(st.banned_tokens) for st in states]
            if self._row_refs == refs:
                return
            local = [self._filter(ids) for ids in refs]
        width = max(map(len, local), default=0)
        if width > max_width:
            raise ValueError("banned token buffer too small")

        # Some consumers scan the full stride without active_count_dev.
        if n < self._dirty_rows:
            self.ids[n:self._dirty_rows, :prev].fill_(-1)
        if n and width < prev:
            self.ids[:min(n, self._dirty_rows), width:prev].fill_(-1)
        if width:
            host = self._upload.acquire()
            view = host[:len(local), :width]
            if uniform:
                view[0].copy_(get_cached_banned_tensor(local[0]))
            else:
                packed = view.numpy()
                packed.fill(-1)
                for row, ids in enumerate(local):
                    if ids:
                        packed[row, :len(ids)] = ids
            self._upload.upload((slice(len(local)), slice(width)))
            if uniform and n > 1:
                self.ids[1:n, :width].copy_(self.ids[:1, :width])
        self._set_active_count(width)
        self._dirty_rows = n if width else 0
        self._uniform_ref = first if uniform else None
        self._uniform_len = n if uniform else 0
        self._row_refs = refs


def _has_spec_op(name: str) -> bool:
    cached = _SPEC_OP_CACHE.get(name)
    if cached is not None:
        return cached
    ok = ops.has_native_op(name)
    _SPEC_OP_CACHE[name] = ok
    return ok


def has_native_filtered_sampling() -> bool:
    """Return True when SM90a HX distributed filtered sampling ops are available."""
    return (
        _has_spec_op("sample_decode_filtered_step")
        and _has_spec_op("verify_accept_filtered_step")
        and _has_spec_op("apply_logits_mask_penalties_sharded")
    )


def has_native_hx_argmax_merge() -> bool:
    """Return True when SM90a HX argmax merge & greedy verify ops are available."""
    return _has_spec_op("hx_merge_row_argmax") and _has_spec_op("verify_greedy_from_argmax")


def has_native_sharded_logprob() -> bool:
    """Return True when SM90a HX distributed LSE token logprob op is available."""
    return _has_spec_op("sharded_token_logprob")


def has_native_sharded_logprob_topk() -> bool:
    """Return True when SM90a HX fused LSE + top-k logprob op is available."""
    return _has_spec_op("sharded_token_logprob_topk")


def has_native_mtp_workspace_ops() -> bool:
    """Return True when SM90a in-graph MTP scatter / Verify slab gather ops are available."""
    return _has_spec_op("scatter_mtp_workspace_state") and _has_spec_op("gather_q_logits_from_slab")


def apply_logits_mask_penalties_sharded(
    logits: torch.Tensor,
    *,
    vocab_begin: int = 0,
    device_row_count: torch.Tensor | None = None,
    row_requests: torch.Tensor | None = None,
    query_spans: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    banned_tokens: torch.Tensor | None = None,
    banned_fill_value: float = float("-inf"),
    grammar_bitmask: torch.Tensor | None = None,
    bitmask_is_sharded: bool = False,
    bitmask_per_row: bool = False,
    grammar_active: torch.Tensor | None = None,
    repetition_penalties: torch.Tensor | None = None,
    presence_penalties: torch.Tensor | None = None,
    frequency_penalties: torch.Tensor | None = None,
    prompt_bitmask: torch.Tensor | None = None,
    prompt_bitmask_is_sharded: bool = False,
    gen_counts: torch.Tensor | None = None,
    device_banned_count: torch.Tensor | None = None,
) -> None:
    """Apply banned tokens, grammar bitmask, and penalties in-place on local FP32 shard."""
    aux = _decode_capture_aux.get()
    if aux is not None and device_banned_count is None and banned_tokens is not None:
        bucket = aux.get((logits.shape[0], banned_tokens.shape[1]))
        if bucket is not None and bucket.banned_dev is banned_tokens:
            device_banned_count = bucket.banned_active_count_dev
    _has_spec_op("apply_logits_mask_penalties_sharded")
    torch.ops.keel_deepseek_v41.apply_logits_mask_penalties_sharded(
        logits,
        int(vocab_begin),
        device_row_count,
        row_requests,
        query_spans,
        draft_tokens,
        banned_tokens,
        float(banned_fill_value),
        grammar_bitmask,
        bool(bitmask_is_sharded),
        bool(bitmask_per_row),
        grammar_active,
        repetition_penalties,
        presence_penalties,
        frequency_penalties,
        prompt_bitmask,
        bool(prompt_bitmask_is_sharded),
        gen_counts,
        device_banned_count,
    )


def apply_sharded_grammar_mask(
    logits: torch.Tensor,
    grammar_bitmask: torch.Tensor,
    grammar_active: torch.Tensor,
    *,
    vocab_begin: int = 0,
    bitmask_is_sharded: bool = True,
) -> torch.Tensor:
    """Apply a per-row grammar bitmask to 2D local-shard logits ``[R, W]`` in place."""
    rows, local_w = logits.shape
    if rows == 0 or local_w == 0:
        return logits
    if (
        logits.is_cuda
        and logits.is_contiguous()
        and logits.dtype == torch.float32
        and local_w % 4 == 0
        and has_native_filtered_sampling()
    ):
        apply_logits_mask_penalties_sharded(
            logits,
            vocab_begin=vocab_begin,
            grammar_bitmask=grammar_bitmask,
            bitmask_is_sharded=bitmask_is_sharded,
            bitmask_per_row=True,
            grammar_active=grammar_active,
        )
        return logits
    active = grammar_active[:rows].to(device=logits.device, dtype=torch.bool)
    if not bool(active.any().item()):
        return logits
    words = grammar_bitmask[:rows].to(device=logits.device)
    if bitmask_is_sharded:
        col = torch.arange(local_w, device=logits.device, dtype=torch.long)
    else:
        col = torch.arange(
            vocab_begin, vocab_begin + local_w, device=logits.device, dtype=torch.long
        )
    allowed = ((words[:, col >> 5] >> (col & 31).to(torch.int32)) & 1).ne(0)
    logits.masked_fill_(active.unsqueeze(1) & (~allowed), float("-inf"))
    return logits


def sample_decode_filtered_step(
    *, logits: torch.Tensor, top_k: torch.Tensor | None = None, **kwargs: Any
) -> None:
    """Bind the same fixed-address masks for startup and live Decode capture."""
    aux = _decode_capture_aux.get()
    if aux is not None and top_k is not None:
        for bucket in aux.values():
            if bucket.top_k_dev is top_k:
                kwargs.update(bucket.constraints.sample_args(bind_shared=True))
                break
    ops.sample_rows_filtered(logits=logits, top_k=top_k, **kwargs)


def verify_greedy_from_argmax(
    *,
    hx_handle: int,
    tp: int,
    local_vals: torch.Tensor,
    local_ids: torch.Tensor,
    query_spans: torch.Tensor,
    draft_tokens: torch.Tensor,
    accepted_counts_out: torch.Tensor,
    next_tokens_out: torch.Tensor,
    device_req_count: torch.Tensor | None = None,
    rng_counter: torch.Tensor | None = None,
) -> None:
    """Fused HX argmax merge + greedy speculative verify without full logit materialization."""
    if not local_ids.is_cuda:
        merged = reduce_sharded_greedy_argmax(local_vals, local_ids, tp_size=tp)
        count = (
            len(query_spans)
            if device_req_count is None
            else int(device_req_count.item())
        )
        for req, (start, length, _) in enumerate(query_spans[:count].tolist()):
            length = min(length, len(merged) - start)
            for j in range(length):
                token = merged[start + j]
                if j == length - 1 or token != draft_tokens[req, j]:
                    accepted_counts_out[req] = j
                    next_tokens_out[req] = token
                    if rng_counter is not None:
                        rng_counter[req] += 1
                    break
        return
    _has_spec_op("verify_greedy_from_argmax")
    torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
        int(hx_handle),
        int(tp),
        local_vals,
        local_ids,
        query_spans,
        draft_tokens,
        device_req_count,
        rng_counter,
        accepted_counts_out,
        next_tokens_out,
    )


def u64_to_i64(value: int) -> int:
    """Convert an unsigned 64-bit integer to signed int64 without overflow."""
    masked = int(value) & _U64_MASK
    return masked - (1 << 64) if (masked & _I64_SIGN_BIT) else masked


def portable_draw_position(workspace, slot):
    """Read the committed device draw cursor, including speculative draws."""
    return dict(
        seed=int(workspace.rng_seed[slot].item()) & _U64_MASK,
        counter=int(workspace.rng_counter[slot].item()) & _U64_MASK,
    )


def advance_rng_stream(rng_stream: int) -> int:
    """Advance the per-slot 64-bit deterministic RNG stream by one step."""
    return ((int(rng_stream) * _LCG_MUL) + _LCG_INC) & _U64_MASK


def needs_custom_sampling(
    st: SlotState,
    *,
    want_logprobs: bool = False,
    lookahead_tokens: int = 1,
    native_filtered: bool = False,
    native_banned: bool = False,
    member_tokens: Iterable[int] | None = None,
) -> bool:
    """Return whether sampling needs work outside the full end-to-end graph."""
    s = st.sampling
    if want_logprobs or st.logprobs is not None:
        return True
    if needs_python_custom_sampling(
        st,
        lookahead_tokens=lookahead_tokens,
        native_filtered=native_filtered,
        native_banned=native_banned,
        member_tokens=member_tokens,
    ):
        return True
    return (
        s.repetition_penalty != 1.0
        or s.presence_penalty != 0.0
        or s.frequency_penalty != 0.0
    )


def has_fused_constraints(st: SlotState) -> bool:
    return (
        getattr(st, "grammar_matcher", None) is not None
        or getattr(st, "constraint", None) is not None
        or getattr(st, "control_gate_spec", None) is not None
    )


def can_fill_native_grammar_bitmask(matcher: object | None) -> bool:
    """Return True when ``matcher`` can fill a raw int32 token bitmask for GPU preprocessing."""
    if matcher is None:
        return False
    return callable(getattr(matcher, "fill_next_token_bitmask", None))


def needs_python_custom_sampling(
    st: SlotState,
    *,
    lookahead_tokens: int = 1,
    native_filtered: bool = False,
    native_banned: bool = False,
    member_tokens: Iterable[int] | None = None,
) -> bool:
    """Separate unsupported sampling from native post-graph penalties and scores."""
    s = st.sampling
    if st.thinking_budget is not None and st.thinking_end_token_id is not None and st.in_thinking:
        if st.thinking_tokens_used + max(1, int(lookahead_tokens)) > st.thinking_budget:
            return True
    if (st.logprobs or 0) > 0 and not has_native_sharded_logprob():
        return True
    if getattr(st, "control_gate_spec", None) is not None and not native_filtered:
        return True
    if st.grammar_matcher is not None:
        if can_fill_native_grammar_bitmask(st.grammar_matcher):
            if not native_filtered:
                return True
        elif not st.in_thinking or (
            lookahead_tokens > 1
            and (
                member_tokens is None
                or st.thinking_end_token_id is None
                or st.thinking_end_token_id in member_tokens
            )
        ):
            return True
    elif st.constraint is not None and not native_filtered:
        return True
    if st.banned_tokens and not native_banned:
        if not native_filtered or len(st.banned_tokens) > 4:
            return True
        if len(set(st.banned_tokens).union(st.dynamic_banned_tokens())) > 4:
            return True
    if not native_filtered:
        if s.repetition_penalty != 1.0 or s.presence_penalty != 0.0 or s.frequency_penalty != 0.0:
            return True
        if st.min_p > 0.0:
            return True
        if s.temperature > 0.0:
            if 0.0 < s.top_p < 1.0:
                return True
            if s.top_k > 0:
                return True
    return False


class FusedSamplingBuffers:
    """Fixed-address filtered sampler inputs shared across replays of a bucket."""

    def __init__(
        self,
        device: torch.device,
        vocab_size: int,
        vocab_begin: int,
        local_width: int,
        req_cap: int,
        row_cap: int,
        *,
        mask_ring: Any = None,
        enable_device_plan: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.vocab_begin = vocab_begin
        self.local_width = local_width
        self.sharded = vocab_begin % 32 == 0 and local_width % 32 == 0
        words = ((local_width if self.sharded else vocab_size) + 31) // 32
        self.mask_ring = mask_ring
        self.row_cap = row_cap
        self.detect_singleton = local_width == vocab_size
        self._shared = False
        if mask_ring is not None:
            self.sharded = True
            words = (local_width + 31) // 32
        capacity = row_cap
        self.grammar_bitmask_dev = torch.empty(
            (capacity, words), dtype=torch.int32, device=device
        )
        self.grammar_active_dev = torch.zeros(
            capacity, dtype=torch.uint8, device=device
        )
        self.forced_tokens_dev = torch.full(
            (capacity,), -1, dtype=torch.int32, device=device
        )
        self._plans = None
        self._decode_spans: torch.Tensor | None = None
        self._decode_drafts: torch.Tensor | None = None
        self._decode_live_rows: torch.Tensor | None = None
        if mask_ring is not None or (enable_device_plan and device.type == "cuda" and self.sharded):
            self._plans = DevicePlanBatch(req_cap, device, hints=True)
            if self._plans.available:
                spans = torch.zeros((req_cap, 3), dtype=torch.int32, device=device)
                spans[:, 0] = torch.arange(req_cap, dtype=torch.int32, device=device)
                spans[:, 1] = 1
                self._decode_spans = spans
                self._decode_drafts = torch.zeros(
                    (req_cap, 1), dtype=torch.int32, device=device
                )
                self._decode_live_rows = torch.zeros(
                    (1,), dtype=torch.int32, device=device
                )
        if mask_ring is not None:
            self._row_ids = torch.arange(row_cap, dtype=torch.int32, device=device)
            # Pack scalar controls + row_index_map in one contiguous device buffer:
            # word 0: any_grammar_active_dev; words 1..3: _stage_active, _stage_count,
            # any_unforced_row_dev; words 4..5 (byte 16): bitmask_expected_seq_dev;
            # words [6, 6 + capacity): _source_rows.
            self._stage_pack = torch.zeros(6 + capacity, dtype=torch.int32, device=device)
            self._stage_pack[6:].fill_(-1)
            stage = self._stage_pack[:6]
            self._source_rows = self._stage_pack[6:]
            self._stage_upload = _PinnedUploadRing(self._stage_pack)
            self.any_grammar_active_dev = stage[0:1]
            self._stage_active = stage[1:2]
            self._stage_count = stage[2:3]
            self.any_unforced_row_dev = stage[3:4].fill_(1)
            self.bitmask_expected_seq_dev = stage[4:6].view(torch.int64)
        else:
            self.any_grammar_active_dev = torch.zeros(1, dtype=torch.int32, device=device)
            self.any_unforced_row_dev = torch.ones(1, dtype=torch.int32, device=device)
            self.bitmask_expected_seq_dev = torch.zeros(
                1, dtype=torch.int64, device=device
            )
        self.sparse_ids: torch.Tensor | None = None
        self._sparse_counts: torch.Tensor | None = None
        self._packed = torch.zeros(8 * req_cap, dtype=torch.int32, device=device)
        self._controls = self._packed[: 5 * req_cap].fill_(-1)
        self._control_upload = _PinnedUploadRing(self._packed)
        self._host_controls = self._control_upload.lanes[0][:5 * req_cap].fill_(-1)
        self.top_k_dev = self._packed[5 * req_cap:6 * req_cap]
        self.f32_dev = self._packed[6 * req_cap :].view(torch.float32)
        self.f32_dev[:req_cap].fill_(1.0)

        def mirror(tensor: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(tensor, device="cpu") if tensor.is_cuda else tensor

        self._host_masks = mirror(self.grammar_bitmask_dev[:row_cap])
        self._host_active = mirror(self.grammar_active_dev[:row_cap])
        self._host_forced = mirror(self.forced_tokens_dev[:row_cap])
        self._sync_mask_pins: (
            list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Event]] | None
        ) = None
        self._sync_mask_idx: int = 0
        self.dynamic_banned_dev = self._controls[: 4 * req_cap].view(req_cap, 4)
        self.trigger_guard_dev = self._controls[4 * req_cap :]
        self.trigger_fired_dev = torch.zeros(req_cap, dtype=torch.uint8, device=device)
        self._active = False
        self._expected_seq = 0
        self._control_key: tuple[Any, ...] = ()
        self.has_guard = False

    def sample_args(self, *, bind_shared=False) -> dict[str, Any]:
        return dict(
            grammar_bitmask=self.grammar_bitmask_dev,
            bitmask_is_sharded=self.sharded,
            bitmask_per_row=True,
            grammar_active=self.grammar_active_dev,
            forced_tokens=self.forced_tokens_dev
            if self.detect_singleton or self._shared or bind_shared or (self._plans is not None and self._plans.available)
            else None,
            dynamic_banned_tokens=self.dynamic_banned_dev,
            grammar_row_map=None,
            bitmask_ready_seq=None,
            any_grammar_active_dev=self.any_grammar_active_dev,
        )

    def verify_args(self) -> dict[str, Any]:
        return dict(
            **self.sample_args(),
            trigger_guard_tokens=self.trigger_guard_dev,
            trigger_fired_out=self.trigger_fired_dev,
        )

    def prepare_controls(
        self, states: list[SlotState], *, verify: bool, include_filters: bool = False,
        filtered_verify: bool = False,
    ) -> bool:
        """Pack short deny lists in registers. Return whether sparse bans remain."""
        overflow = False
        cap = self.trigger_guard_dev.numel()
        if len(states) > cap:
            raise ValueError("sampling controls exceed bucket capacity")
        ck = self._control_key
        if (
            len(states) == 1
            and isinstance(ck, tuple)
            and len(ck) == 3
            and len(ck[0]) == 1
        ):
            st0 = states[0]
            bt0 = st0.banned_tokens
            if not bt0 or len(bt0) > 4:
                dyn0 = st0.dynamic_banned_tokens()
                if len(dyn0) <= 4 and ck[0][0] == dyn0:
                    if verify:
                        eff = getattr(st0, "effective_verify_guard_token", None)
                        g0 = eff() if eff else st0.constraint_trigger_guard_token()
                    else:
                        g0 = -1
                    if ck[1] == [g0]:
                        filters_match = False
                        if not include_filters:
                            filters_match = not ck[2]
                        elif len(ck[2]) == 1:
                            sp = st0.sampling
                            mp = float(st0.min_p)
                            filters_match = ck[2][0] == (
                                sp.top_k,
                                sp.top_p,
                                0.0 if 0 < mp < 1e-38 else mp,
                            )
                        if filters_match:
                            self.has_guard = g0 >= 0
                            if verify and self.has_guard and not (
                                filtered_verify
                                and getattr(
                                    torch.ops.keel_deepseek_v41,
                                    "pack_verify_sampling_controls_pinned",
                                    None,
                                )
                                is not None
                                and self.trigger_fired_dev.is_cuda
                            ):
                                self.trigger_fired_dev.zero_()
                            return bool(bt0)
        has_guard = False
        filters = []
        guards = []
        bans = []
        for st in states:
            dynamic = st.dynamic_banned_tokens()
            if len(dynamic) > 4:
                raise ValueError("control gate exceeds the four-token kernel capacity")
            if st.banned_tokens:
                if len(st.banned_tokens) <= 4:
                    merged = tuple(dict.fromkeys((*dynamic, *st.banned_tokens)))
                    if len(merged) <= 4:
                        dynamic = merged
                    else:
                        overflow = True
                else:
                    overflow = True
            bans.append(dynamic)
            guard = -1
            if verify:
                effective = getattr(st, "effective_verify_guard_token", None)
                guard = (
                    effective() if effective else st.constraint_trigger_guard_token()
                )
            guards.append(guard)
            has_guard |= guard >= 0
            if include_filters:
                sp = st.sampling
                mp = float(st.min_p)
                filters.append((sp.top_k, sp.top_p, 0.0 if 0 < mp < 1e-38 else mp))
        self.has_guard = has_guard
        pack = getattr(torch.ops.keel_deepseek_v41, "pack_verify_sampling_controls_pinned", None)
        key = (bans, guards, filters)
        if key != self._control_key:
            host = self._control_upload.acquire()
            if pack is not None:
                tk, tp, mp = zip(*filters, strict=True) if filters else ([], [], [])
                pack(
                    host[5 * cap : 6 * cap],
                    host[6 * cap :].view(torch.float32),
                    host[: 5 * cap],
                    tk, tp, mp,
                    [token for row in bans for token in row],
                    [len(row) for row in bans], guards, len(states), cap,
                )
            else:
                packed = host.numpy()
                packed[:5 * cap] = -1
                for b, tokens in enumerate(bans):
                    if tokens:
                        packed[4 * b : 4 * b + len(tokens)] = tokens
                packed[4 * cap : 4 * cap + len(guards)] = guards
                top_k = packed[5 * cap : 6 * cap]
                top_p, min_p = packed[6 * cap:].view(np.float32).reshape(2, cap)
                top_k.fill(0)
                top_p.fill(1)
                min_p.fill(0)
                for b, (tk, tp, mp) in enumerate(filters):
                    top_k[b], top_p[b], min_p[b] = tk, tp, mp
            self._control_upload.upload()
            self._host_controls = host[:5 * cap]
            self._control_key = key
        # The filtered kernel shipped with the native packer writes padding too.
        if verify and self.has_guard and not (
            filtered_verify and pack is not None and self.trigger_fired_dev.is_cuda
        ):
            self.trigger_fired_dev.zero_()
        return overflow

    def head_args(self, row_requests=None, *, greedy=True, bind_shared=False):
        forced = (
            self.forced_tokens_dev
            if self.detect_singleton or self._shared or bind_shared or (self._plans is not None and self._plans.available)
            else None
        )
        active = self.grammar_active_dev
        masks = self.grammar_bitmask_dev
        args = dict(
            forced_tokens=forced,
            any_unforced_row_dev=self.any_unforced_row_dev
            if forced is not None
            else None,
            grammar_active=active,
            dynamic_banned_tokens=self.dynamic_banned_dev,
            row_requests=row_requests,
        )
        if greedy:
            args.update(
                grammar_bitmask=masks,
                bitmask_is_sharded=self.sharded,
            )
        return args

    def set_active(self, active: bool, seq: int = 0) -> None:
        if self._expected_seq == seq and self._active == active:
            return
        need_seq = self._expected_seq != seq
        need_act = self._active != active
        reset_op = (
            getattr(torch.ops.keel_deepseek_v41, "reset_grammar_verify_state", None)
            if self.grammar_active_dev.is_cuda
            else None
        )
        if reset_op is not None and not torch.cuda.is_current_stream_capturing():
            clear_rows = need_act and not active
            reset_op(
                self.grammar_active_dev if clear_rows else None,
                self.forced_tokens_dev if clear_rows else None,
                self.any_unforced_row_dev if clear_rows else None,
                1,
                self.any_grammar_active_dev if need_act else None,
                int(active),
                self._stage_active if self.mask_ring is not None else None,
                self._stage_count if (self.mask_ring is not None and not seq) else None,
                bool(self.mask_ring is not None and not seq),
                self.bitmask_expected_seq_dev if need_seq else None,
                int(seq),
                bool(need_seq),
            )
            self._expected_seq = seq
            self._active = active
            return
        if need_seq:
            self.bitmask_expected_seq_dev.fill_(seq)
            self._expected_seq = seq
        if self.mask_ring is not None:
            self._stage_active.fill_(int(active))
            if not seq:
                self._stage_count.zero_()
        if need_act:
            self.any_grammar_active_dev.fill_(int(active))
            if not active:
                self.grammar_active_dev.zero_()
                self.forced_tokens_dev.fill_(-1)
                self.any_unforced_row_dev.fill_(1)
            self._active = active

    def prepare_stage(self, seq: int, rows: int):
        if not 0 <= rows <= self.row_cap:
            raise ValueError("grammar rows exceed bucket capacity")
        if not rows:
            self.set_active(False)
            return
        host = self._stage_upload.acquire().numpy()
        host[0:4] = (1, 1, rows, 1)
        host[4:6].view(np.uint64)[0] = seq
        rm = self.mask_ring.row_map[:rows]
        host[6 : 6 + rows] = rm.numpy() if isinstance(rm, torch.Tensor) else rm
        self._stage_upload.upload(slice(0, 6 + rows))
        self._expected_seq = seq
        self._active = True

    @property
    def device_rows(self):
        return self._plans.device_rows if self._plans is not None else frozenset()

    def prepare_device_verify(
        self, states: list[SlotState], *, steps: int = ops.DRAFT_BLOCK_SIZE + 1
    ) -> bool:
        """Check grammar stack headroom for every Verify row, including the bonus."""
        if self._plans is None or not self._plans.prepare(states, steps=steps):
            return False
        complete = not self._plans.has_host
        all_rows = len(self._plans.device_rows) == len(states)
        reset_op = (
            getattr(torch.ops.keel_deepseek_v41, "reset_grammar_verify_state", None)
            if self.grammar_active_dev.is_cuda
            else None
        )
        if reset_op is not None and not torch.cuda.is_current_stream_capturing():
            need_seq = self._expected_seq != 0
            need_act = not self._active
            has_ring = self.mask_ring is not None
            reset_op(
                self.grammar_active_dev,
                None if all_rows else self.forced_tokens_dev,
                self.any_unforced_row_dev,
                int(not all_rows),
                self.any_grammar_active_dev if need_act else None,
                1,
                self._stage_active if (has_ring and (need_seq or need_act)) else None,
                self._stage_count if (has_ring and (need_seq or need_act)) else None,
                bool(has_ring and (need_seq or need_act)),
                self.bitmask_expected_seq_dev if need_seq else None,
                0,
                bool(need_seq),
            )
            self._expected_seq = 0
            self._active = True
            return complete
        self.set_active(True)
        self.grammar_active_dev.zero_()
        if not all_rows:
            self.forced_tokens_dev.fill_(-1)
        self.any_unforced_row_dev.fill_(int(not all_rows))
        return complete

    def retire_device_verify(self) -> None:
        if self._plans is not None:
            self._plans.retire()

    def start_verify_rollout(
        self,
        stream: torch.cuda.Stream | None,
        spans: torch.Tensor,
        drafts: torch.Tensor,
        hx_handle=-1,
        tp=1,
        live_rows=None,
    ) -> None:
        """Fork after the in-graph draft gather, including on pre-capture."""
        if stream is None or self._plans is None or not self._plans.available:
            return
        stream.wait_stream(torch.cuda.current_stream(drafts.device))
        with torch.cuda.stream(stream):
            # Publish host-only rows first. Device plans overwrite their
            # disjoint ranges in the final layout, including ragged subsets.
            if self.mask_ring is not None:
                self._stage_host(hx_handle, tp)
            self._plans.rollout(
                spans,
                drafts,
                self.grammar_bitmask_dev[: self.row_cap],
                self.grammar_active_dev,
                self.forced_tokens_dev,
                self.vocab_begin,
                self.any_unforced_row_dev,
                live_rows,
            )

    def _stage_host(self, hx_handle, tp):
        ring = self.mask_ring
        ops.stage_grammar_bitmask_to_device(
            hx_handle,
            tp,
            ring.source_masks,
            ring.source_active,
            ring.source_forced,
            self.grammar_bitmask_dev,
            self.grammar_active_dev,
            self.forced_tokens_dev,
            row_index_map=self._source_rows,
            row_count=self._stage_count,
            bitmask_ready_seq=ring.ready,
            bitmask_expected_seq_dev=self.bitmask_expected_seq_dev,
            any_grammar_active_dev=self._stage_active,
            any_grammar_active_dst=self.any_grammar_active_dev,
        )

    def stage_verify(self, hx_handle, tp, row_count, rollout_stream=None):
        """Join the producer stream at the first mask consumer."""
        if rollout_stream is not None and self._plans is not None and self._plans.available:
            torch.cuda.current_stream(row_count.device).wait_stream(rollout_stream)
            return
        if self.mask_ring is None:
            return
        self._stage_host(hx_handle, tp)
        if self.detect_singleton:
            forced = self.forced_tokens_dev
            live = self._row_ids < row_count
            invalid = (forced < 0) | (forced >= self.vocab_size)
            self.any_unforced_row_dev.copy_(
                ((invalid & live).any() | (row_count <= 0)).reshape(1)
            )

    def clear_shared_decode(self) -> None:
        """Keep the TP consensus pointer bound while all triggers are pending."""
        self.sparse_ids = self._sparse_counts = None
        self._shared = True
        self.set_active(False)

    def fill_masks_from_arrays(
        self,
        src_masks: torch.Tensor,
        src_active: torch.Tensor,
        src_forced: torch.Tensor,
    ) -> None:
        """Snapshot pre-computed sharded Verify arrays into 2-slot pinned staging and copy to device."""
        rows = int(src_masks.shape[0])
        if not rows:
            self.set_active(False)
            return
        if rows > self.row_cap:
            raise ValueError("grammar rows exceed bucket capacity")
        self.sparse_ids = None
        self._sparse_counts = None
        self._shared = True
        if self.grammar_bitmask_dev.is_cuda:
            if self._sync_mask_pins is None:
                words = int(self.grammar_bitmask_dev.shape[1])
                with torch.inference_mode(False):
                    self._sync_mask_pins = [
                        (
                            torch.empty(
                                (self.row_cap, words),
                                dtype=torch.int32,
                                device="cpu",
                                pin_memory=True,
                            ),
                            torch.empty(
                                (self.row_cap,),
                                dtype=torch.uint8,
                                device="cpu",
                                pin_memory=True,
                            ),
                            torch.empty(
                                (self.row_cap,),
                                dtype=torch.int32,
                                device="cpu",
                                pin_memory=True,
                            ),
                            torch.cuda.Event(),
                        )
                        for _ in range(2)
                    ]
            slot_idx = self._sync_mask_idx & 1
            self._sync_mask_idx = slot_idx ^ 1
            pin_m, pin_a, pin_f, done_ev = self._sync_mask_pins[slot_idx]
            if not done_ev.query():
                done_ev.synchronize()
            masks = pin_m[:rows]
            active = pin_a[:rows]
            forced = pin_f[:rows]
            np.copyto(masks.numpy(), src_masks.numpy())
            np.copyto(active.numpy(), src_active.numpy())
            np.copyto(forced.numpy(), src_forced.numpy())
            self.grammar_bitmask_dev[:rows].copy_(masks, non_blocking=True)
            self.grammar_active_dev[:rows].copy_(active, non_blocking=True)
            self.forced_tokens_dev[:rows].copy_(forced, non_blocking=True)
            done_ev.record(torch.cuda.current_stream(self.grammar_bitmask_dev.device))
        else:
            masks = self._host_masks[:rows]
            active = self._host_active[:rows]
            forced = self._host_forced[:rows]
            np.copyto(masks.numpy(), src_masks.numpy())
            np.copyto(active.numpy(), src_active.numpy())
            np.copyto(forced.numpy(), src_forced.numpy())
        self.any_unforced_row_dev.fill_(int((forced.numpy() < 0).any()))
        self.set_active(True)

    def _fill_device_decode(
        self,
        states: list[SlotState],
        *,
        manager: GrammarManager | None = None,
    ) -> bool:
        """Materialize 1-row Decode masks directly on GPU for active Device Plans."""
        plans = self._plans
        if (
            plans is None
            or not plans.available
            or self._decode_spans is None
            or self._decode_drafts is None
            or self._decode_live_rows is None
            or not self.grammar_bitmask_dev.is_cuda
        ):
            return False
        rows = len(states)
        if rows == 0 or rows > self.row_cap:
            return False
        if not plans.prepare(states, steps=1):
            return False
        try:
            if not plans.has_host:
                self.grammar_active_dev[:rows].zero_()
                self.forced_tokens_dev[:rows].fill_(-1)
            else:
                # Mixed batch: fill only non-device rows on CPU, then overlay
                # device Plan rows directly on GPU.
                masks = self._host_masks[:rows]
                active = self._host_active[:rows].zero_()
                forced = self._host_forced[:rows].fill_(-1)
                device_rows = plans.device_rows
                host_sessions = [
                    None if i in device_rows else st.grammar_matcher
                    for i, st in enumerate(states)
                ]
                fill = (
                    manager.fill_batch
                    if manager is not None
                    else GrammarSession.fill_batch
                )
                vocab = {} if manager is not None else {"vocab_size": self.vocab_size}
                batch = fill(
                    host_sessions,
                    masks,
                    active=active,
                    forced=forced,
                    vocab_begin=self.vocab_begin if self.sharded else 0,
                    local_w=self.local_width if self.sharded else self.vocab_size,
                    **vocab,
                )
                if self.detect_singleton:
                    hints = forced.numpy()
                    for i in range(rows):
                        if i in device_rows:
                            continue
                        token = int(hints[i])
                        if token >= 0 and (
                            token >= self.vocab_size
                            or not active[i]
                            or batch.popcount[i] != 1
                            or not states[i].allows_grammar_hint(token)
                            or token in states[i].banned_tokens
                            or token in states[i].dynamic_banned_tokens()
                        ):
                            hints[i] = -1
                else:
                    forced.fill_(-1)
                copy_host_mirror(self.grammar_bitmask_dev[:rows], masks)
                copy_host_mirror(self.grammar_active_dev[:rows], active)
                copy_host_mirror(self.forced_tokens_dev[:rows], forced)
            self._decode_live_rows.fill_(rows)
            plans.rollout(
                self._decode_spans[:rows],
                self._decode_drafts[:rows],
                self.grammar_bitmask_dev[: self.row_cap],
                self.grammar_active_dev,
                self.forced_tokens_dev,
                self.vocab_begin,
                self.any_unforced_row_dev,
                self._decode_live_rows,
            )
            self.set_active(True)
            return True
        finally:
            plans.retire()

    def fill_masks(
        self,
        states: list[SlotState],
        member_tokens: list[list[int]] | None = None,
        *,
        manager: GrammarManager | None = None,
        shared_batch: GrammarBatch | None = None,
        sparse_cap: int = 0,
    ) -> None:
        """Batch anchors once, then batch each dependent speculative prefix."""
        self.sparse_ids = None
        self._sparse_counts = None
        self._shared = shared_batch is not None
        if member_tokens is not None and len(member_tokens) != len(states):
            raise ValueError("expected one Verify block per request")
        # Decode graphs bind a forced-token pointer even before an arena is
        # attached. All TP peers must enter its HX consensus, including a peer
        # whose local grammar compiler timed out. Row flags still gate masking.
        tp_decode = not self.detect_singleton and member_tokens is None
        if not self._shared and not any(
            st.is_grammar_active(member_tokens[i][1:] if member_tokens else ())
            or (tp_decode and (st.constraint is not None or st.grammar_matcher is not None))
            for i, st in enumerate(states)
        ):
            self.set_active(False)
            return
        if (
            member_tokens is None
            and shared_batch is None
            and sparse_cap == 0
            and self._fill_device_decode(states, manager=manager)
        ):
            return
        widths = (
            list(map(len, member_tokens))
            if member_tokens is not None
            else [1] * len(states)
        )
        rows = sum(widths)
        if not rows:
            self.set_active(False)
            return
        if rows > self.row_cap:
            raise ValueError("grammar rows exceed bucket capacity")
        masks = self._host_masks[:rows]
        active = self._host_active[:rows]
        forced = self._host_forced[:rows]
        if shared_batch is not None:
            if member_tokens is not None:
                raise ValueError("shared arena supplies committed anchors only")
            if shared_batch.masks.shape != masks.shape or any(
                t.shape != (rows,)
                for t in (shared_batch.active, shared_batch.forced, shared_batch.popcount)
            ):
                raise ValueError("shared grammar layout does not match the Decode batch")
            masks.copy_(shared_batch.masks)
            active.copy_(shared_batch.active)
            forced.copy_(shared_batch.forced)
            hints = forced.numpy()
            for i, token in enumerate(hints.tolist()):
                if token < 0:
                    continue
                bit = token - self.vocab_begin if self.sharded else token
                owns = 0 <= bit < (self.local_width if self.sharded else self.vocab_size)
                if (
                    not active[i]
                    or shared_batch.popcount[i] != 1
                    or token >= self.vocab_size
                    or (owns and not (int(masks[i, bit >> 5]) >> (bit & 31)) & 1)
                    or not states[i].allows_grammar_hint(token)
                ):
                    hints[i] = -1
        else:
            # Decode writes every row. Verify may stop at the first rejection.
            if member_tokens is not None:
                active.zero_()
                forced.fill_(-1)
            offsets = []
            start = 0
            for width in widths:
                offsets.append(start)
                start += width
            sessions = [st.grammar_matcher for st in states]
            fill = (
                manager.fill_batch if manager is not None else GrammarSession.fill_batch
            )
            vocab = {} if manager is not None else {"vocab_size": self.vocab_size}
            pending = [i for i, width in enumerate(widths) if width]
            for step in range(max(widths)):
                indices = [offsets[i] + step for i in pending]
                batch = fill(
                    [sessions[i] for i in pending],
                    masks,
                    active=active,
                    forced=forced,
                    vocab_begin=self.vocab_begin if self.sharded else 0,
                    local_w=self.local_width if self.sharded else self.vocab_size,
                    row_indices=indices if member_tokens is not None else None,
                    sparse_cap=sparse_cap,
                    **vocab,
                )
                if member_tokens is None and batch.sparse_ids is not None:
                    self.sparse_ids = batch.sparse_ids
                    self._sparse_counts = batch.popcount
                if self.detect_singleton:
                    hints = forced.numpy()
                    for i, row in zip(pending, indices):
                        token = int(hints[row])
                        if token >= 0 and (
                            token >= self.vocab_size
                            or not active[row]
                            or batch.popcount[row] != 1
                            or not states[i].allows_grammar_hint(
                                token,
                                member_tokens[i][1 : step + 1] if member_tokens else (),
                            )
                            or token in states[i].banned_tokens
                            or token in states[i].dynamic_banned_tokens()
                        ):
                            hints[row] = -1
                if member_tokens is None:
                    break
                following = []
                singletons = batch.forced.numpy()
                for i, row in zip(pending, indices):
                    if widths[i] <= step + 1 or sessions[i] is None:
                        continue
                    proposal = member_tokens[i][step + 1]
                    if singletons[row] >= 0 and singletons[row] != proposal:
                        continue
                    if step == 0:
                        if not active[row] and not sessions[i].is_constrained(
                            member_tokens[i][1:]
                        ):
                            continue
                        sessions[i] = sessions[i].fork(preview=True)
                    if sessions[i].accept_token(proposal):
                        following.append(i)
                pending = following
                if not pending:
                    break
        if not self.detect_singleton and not self._shared:
            forced.fill_(-1)
        if self.grammar_bitmask_dev.is_cuda:
            copy_host_mirror(self.grammar_bitmask_dev[:rows], masks)
            copy_host_mirror(self.grammar_active_dev[:rows], active)
            copy_host_mirror(self.forced_tokens_dev[:rows], forced)
        self.any_unforced_row_dev.fill_(int((forced.numpy() < 0).any()))
        self.set_active(True)


def can_fuse_masked_greedy(states, *, verify=False, tp_size=1):
    """Short per-request bans fit the head. Trigger boundaries need filtered Verify."""
    for st in states:
        if (
            st.sampling.temperature > 0.0
            or getattr(st, "prompt_logprobs", None)
        ):
            return False
        bt = st.banned_tokens
        if len(bt) > 4 and len(set(bt[:5])) > 4:
            return False
        dyn = st.dynamic_banned_tokens()
        if (
            needs_custom_sampling(st, native_filtered=True, native_banned=True)
            or len(set(bt).union(dyn)) > 4
        ):
            return False
        # Shared-arena followers have no local matcher. Choose the same
        # decode graph on every peer using only the wire declaration.
        if (
            not verify and tp_size > 1 and st.constraint is not None
            and (bt or dyn)
        ):
            return False
        if verify and st.effective_verify_guard_token() != -1:
            return False
    return bool(states)


def supports_masked_head(model):
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    method = getattr(head, "quant_method", None)
    return (
        callable(getattr(model, "_native_bf16_lm_head_weight", None))
        and weight is not None
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.size(1) == ops.HIDDEN_SIZE
        and weight.size(0) % 4 == 0
        and getattr(head, "bias", None) is None
        and (
            method is None
            or type(method).__name__
            in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod")
        )
        and ops.has_native_lm_head_local_argmax()
        and ops.has_native_rmsnorm_lm_head_local_argmax()
    )


def sampling_head(
    model,
    hidden,
    *,
    pre_norm,
    greedy,
    vocab_begin,
    constraints=None,
    row_requests=None,
    banned_bitmask=None,
    eager_sparse=False,
):
    """Keep the model's weight eligibility checks and bind per-row controls."""
    weight = (
        model._native_bf16_lm_head_weight(hidden)
        if constraints is not None
        and callable(getattr(model, "_native_bf16_lm_head_weight", None))
        else None
    )
    norm = getattr(model, "norm", None)
    if weight is not None and (not pre_norm or norm is not None):
        args = constraints.head_args(row_requests, greedy=greedy)
        if greedy:
            args.update(vocab_begin=vocab_begin, banned_bitmask=banned_bitmask)
        if pre_norm:
            norm_w = getattr(norm, "weight", None)
            eps = getattr(norm, "variance_epsilon", None)
            if (
                norm_w is not None
                and norm_w.dtype == torch.bfloat16
                and eps is not None
                and len(hidden) <= 2048
            ):
                if (
                    eager_sparse
                    and greedy
                    and banned_bitmask is None
                    and row_requests is None
                    and ops.has_native_op("rmsnorm_lm_head_sparse_vocab")
                ):
                    result = sparse_greedy_head(
                        hidden, norm_w, eps, weight, constraints
                    )
                    if result is not None:
                        return result
                fn = ops.rmsnorm_lm_head_local_argmax if greedy else ops.rmsnorm_lm_head
                return fn(hidden, norm_w, eps, weight, **args)
            hidden = norm(hidden)
        fn = ops.lm_head_local_argmax if greedy else ops.lm_head_forward
        return fn(hidden, weight, **args)
    if greedy:
        fn = (
            model.compute_sharded_greedy_argmax_from_hidden
            if pre_norm
            else model.compute_sharded_greedy_argmax
        )
        kwargs = (
            {"banned_bitmask": banned_bitmask} if banned_bitmask is not None else {}
        )
        return fn(hidden, vocab_begin=vocab_begin, **kwargs)
    fn = (
        model.compute_sharded_logits_from_hidden
        if pre_norm
        else model.compute_sharded_logits
    )
    return fn(hidden)


def sparse_greedy_head(x, norm_weight, eps, weight, constraints):
    """Eager Decode only. Project the union and retain each row's own allow set."""
    sparse = constraints.sparse_ids
    counts = constraints._sparse_counts
    if (
        sparse is None
        or counts is None
        or len(weight) != constraints.local_width
        or not 0 < len(x) <= 16
        or len(sparse) != len(x)
        or (constraints._host_forced[: len(x)].numpy() >= 0).all()
    ):
        return None
    begin = constraints.vocab_begin
    allowed = []
    for row, tokens in enumerate(sparse.tolist()):
        count = int(counts[row])
        if (
            not constraints._host_active[row]
            or not 0 < count <= len(tokens)
            or len(set(tokens[:count])) != count
            or any(t < 0 or t >= constraints.vocab_size for t in tokens[:count])
            or any(t != -1 for t in tokens[count:])
        ):
            return None
        tokens = tokens[:count]
        bits = int.from_bytes(constraints._host_masks[row].numpy().tobytes(), "little")
        if not constraints.sharded:
            bits = (bits >> begin) & ((1 << len(weight)) - 1)
        shard = {t for t in tokens if begin <= t < begin + len(weight)}
        if bits != sum(1 << (t - begin) for t in shard):
            return None
        bans = constraints._host_controls[row * 4 : row * 4 + 4].tolist()
        local = {t - begin for t in shard if t not in bans}
        if not local:
            return None
        allowed.append(local)
    union = sorted(set.union(*allowed))
    if len(union) > 128:
        return None
    ids = torch.tensor(union, dtype=torch.int32, device=x.device)
    valid = torch.tensor(
        [[t in row for t in union] for row in allowed], device=x.device
    )
    scores = ops.rmsnorm_lm_head_sparse_vocab(x, norm_weight, eps, weight, ids)
    vals, pos = scores.masked_fill_(~valid, -torch.inf).max(dim=1)
    return vals, ids[pos] + begin


class NativePreprocessWorkspace:
    """Reusable penalty scratch and fused sampler inputs for eager or mixed batches."""

    def __init__(self, device: torch.device, vocab_size: int) -> None:
        self.device = device
        self.vocab_size = int(vocab_size)
        self._is_cuda = device.type == "cuda"
        self._req_cap = 0
        self._constraints: FusedSamplingBuffers | None = None

        # Packed per-request penalty scalars [3, req_cap]: row 0=rp, 1=pp, 2=fp.
        self._scalars_pin: torch.Tensor | None = None
        self._scalars_dev: torch.Tensor | None = None
        self._scalars_key: tuple[tuple[float, float, float], ...] | None = None
        self._rp_pin: torch.Tensor | None = None
        self._pp_pin: torch.Tensor | None = None
        self._fp_pin: torch.Tensor | None = None
        self._rp_dev: torch.Tensor | None = None
        self._pp_dev: torch.Tensor | None = None
        self._fp_dev: torch.Tensor | None = None

        # Reusable 2-slot ping-pong staging buffers for zero-alloc incremental updates.
        self._stage_slot = 0
        self._stage_ev: list[torch.cuda.Event | None] = [None, None]
        self._reset_pin: list[torch.Tensor | None] = [None, None]
        self._reset_dev: torch.Tensor | None = None
        self._upd_idx_pin: list[torch.Tensor | None] = [None, None]
        self._upd_val_pin: list[torch.Tensor | None] = [None, None]
        self._upd_idx_dev: torch.Tensor | None = None
        self._upd_val_dev: torch.Tensor | None = None
        self._prompt_rows_pin: list[torch.Tensor | None] = [None, None]
        self._prompt_rows_dev: torch.Tensor | None = None
        self._prompt_stage_pin: list[torch.Tensor | None] = [None, None]
        self._prompt_stage_dev: torch.Tensor | None = None

        # Per-request sharded prompt bitmask [req_cap, local_words] int32
        self._prompt_bm_dev: torch.Tensor | None = None
        # Per-request local generated token counts [req_cap, local_w] int32
        self._gen_counts_dev: torch.Tensor | None = None
        self._penalty_rows: list[tuple | None] = []
        self._sparse_bans: BannedTokenBuffer | None = None

    def _ensure_penalty_bufs(self, req_cap: int, local_w: int, need_prompt_bm: bool) -> None:
        rc = max(req_cap, self._req_cap, 16)
        lw = int(local_w)
        if self._scalars_dev is None or self._scalars_dev.shape[1] < rc:
            self._scalars_pin = torch.zeros((3, rc), dtype=torch.float32, pin_memory=self._is_cuda)
            self._scalars_pin[0].fill_(1.0)
            self._scalars_dev = torch.zeros((3, rc), dtype=torch.float32, device=self.device)
            self._scalars_dev[0].fill_(1.0)
            self._scalars_key = None
            self._rp_pin, self._pp_pin, self._fp_pin = (
                self._scalars_pin[0], self._scalars_pin[1], self._scalars_pin[2],
            )
            self._rp_dev, self._pp_dev, self._fp_dev = (
                self._scalars_dev[0], self._scalars_dev[1], self._scalars_dev[2],
            )
            self._reset_pin = [
                torch.empty((rc,), dtype=torch.long, pin_memory=self._is_cuda)
                for _ in range(2)
            ]
            self._reset_dev = torch.empty((rc,), dtype=torch.long, device=self.device)
            self._prompt_rows_pin = [
                torch.empty((rc,), dtype=torch.long, pin_memory=self._is_cuda)
                for _ in range(2)
            ]
            self._prompt_rows_dev = torch.empty((rc,), dtype=torch.long, device=self.device)
        if (
            self._gen_counts_dev is None
            or self._gen_counts_dev.shape[0] < rc
            or self._gen_counts_dev.shape[1] != lw
        ):
            self._gen_counts_dev = torch.zeros((rc, lw), dtype=torch.int32, device=self.device)
            self._penalty_rows = [None] * rc
        if need_prompt_bm:
            lw_words = (lw + 31) // 32
            if (
                self._prompt_bm_dev is None
                or self._prompt_bm_dev.shape[0] < rc
                or self._prompt_bm_dev.shape[1] != lw_words
            ):
                self._prompt_bm_dev = torch.zeros(
                    (rc, lw_words), dtype=torch.int32, device=self.device
                )
                self._penalty_rows = [None] * rc
        self._req_cap = max(self._req_cap, rc)

    def _ensure_update_bufs(self, n: int) -> None:
        if self._upd_idx_dev is not None and self._upd_idx_dev.numel() >= n:
            return
        cap = max(256, 1 << (n - 1).bit_length())
        self._upd_idx_pin = [
            torch.empty((cap,), dtype=torch.long, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._upd_val_pin = [
            torch.empty((cap,), dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._upd_idx_dev = torch.empty((cap,), dtype=torch.long, device=self.device)
        self._upd_val_dev = torch.empty((cap,), dtype=torch.int32, device=self.device)

    def _ensure_prompt_stage_bufs(self, n_rows: int, n_words: int) -> None:
        if (
            self._prompt_stage_dev is not None
            and self._prompt_stage_dev.shape[0] >= n_rows
            and self._prompt_stage_dev.shape[1] == n_words
        ):
            return
        cap = max(8, n_rows)
        self._prompt_stage_pin = [
            torch.empty((cap, n_words), dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._prompt_stage_dev = torch.empty((cap, n_words), dtype=torch.int32, device=self.device)

    @staticmethod
    def _get_slot_prompt_bitmask(
        st: SlotState, vocab_begin: int, local_w: int
    ) -> torch.Tensor:
        """Build or return cached local-shard int32 prompt bitmask [local_words] for slot."""
        key = (vocab_begin, local_w, len(st.prompt_token_ids))
        cache_entry = st.custom_state.get("_keel_local_prompt_bm")
        if cache_entry is not None and cache_entry[0] == key:
            return cache_entry[1]
        n_words = (local_w + 31) // 32
        words = [0] * n_words
        v_end = vocab_begin + local_w
        for t in st.prompt_token_ids:
            if vocab_begin <= t < v_end:
                lc = t - vocab_begin
                words[lc >> 5] |= 1 << (lc & 31)
        signed = [w - 0x1_0000_0000 if (w & 0x8000_0000) else w for w in words]
        bm = torch.tensor(signed, dtype=torch.int32)
        st.custom_state["_keel_local_prompt_bm"] = (key, bm)
        return bm

    def _publish_penalties(self, states, begin: int, width: int) -> None:
        """Stage only changed token counts while a request keeps its batch row.

        The owner tag has no back reference to the slot. A permutation, restore
        or history discontinuity rebuilds that row from the committed counts.
        Absolute counts avoid double application on retries and repeated tokens.
        """
        counts = self._gen_counts_dev
        assert counts is not None and self._scalars_pin is not None and self._scalars_dev is not None
        reset, indices, values, prompts, prompt_rows = [], [], [], [], []
        owners = self._penalty_rows.copy()
        scalars_key = tuple(
            (st.sampling.repetition_penalty, st.sampling.presence_penalty, st.sampling.frequency_penalty)
            for st in states
        )
        scalars_dirty = scalars_key != self._scalars_key
        if scalars_dirty:
            rp, pp, fp = self._rp_pin.numpy(), self._pp_pin.numpy(), self._fp_pin.numpy()
            for row, (rv, pv, fv) in enumerate(scalars_key):
                rp[row] = rv
                pp[row] = pv
                fp[row] = fv
        for row, st in enumerate(states):
            params = st.sampling
            repeat = 0 < params.repetition_penalty != 1.0
            if not (repeat or params.presence_penalty or params.frequency_penalty):
                continue
            tag = st.custom_state.get("_penalty_owner")
            if tag is None:
                tag = st.custom_state["_penalty_owner"] = object()
            history = st.generated_tokens
            length = len(history)
            prev = owners[row]
            same = prev is not None and prev[0] is tag and prev[1] == begin
            if repeat and (not same or prev[4] != len(st.prompt_token_ids)):
                prompt_rows.append(row)
                prompts.append(self._get_slot_prompt_bitmask(st, begin, width))
            incremental = (
                same and length > 0 and length >= prev[2]
                and st._recorded_gen_count - prev[3] == length - prev[2]
            )
            if incremental:
                delta = length - prev[2]
                if not delta and (not repeat or prev[4] == len(st.prompt_token_ids)):
                    continue
                # Decode commits one token. Verify may repeat a token in the
                # same update, so its scatter needs unique destinations.
                changed = (
                    (history[-1],) if delta == 1
                    else dict.fromkeys(history[prev[2]:])
                )
            else:
                reset.append(row)
                changed = st.generated_token_counts
            for tok in changed:
                if begin <= tok < begin + width:
                    indices.append(row * width + tok - begin)
                    values.append(st.generated_token_counts[tok])
            owners[row] = (
                tag, begin, length, st._recorded_gen_count,
                len(st.prompt_token_ids) if repeat else -1,
            )

        need_stage = bool(
            (reset and len(reset) != len(states)) or indices or prompts
        )
        slot = self._stage_slot
        if need_stage and self._is_cuda:
            ev = self._stage_ev[slot]
            if ev is not None and not ev.query():
                ev.synchronize()

        # If an enqueue fails the next call must repopulate every active row.
        self._penalty_rows = [None] * len(owners)
        if scalars_dirty:
            copy_host_mirror(self._scalars_dev, self._scalars_pin)
            self._scalars_key = scalars_key
        if len(reset) == len(states):
            counts[:len(states)].zero_()
        elif reset:
            n_r = len(reset)
            r_pin = self._reset_pin[slot]
            assert r_pin is not None and self._reset_dev is not None
            r_pin.numpy()[:n_r] = reset
            r_dev = self._reset_dev[:n_r]
            r_dev.copy_(r_pin[:n_r], non_blocking=self._is_cuda)
            counts.index_fill_(0, r_dev, 0)
        if indices:
            n_u = len(indices)
            self._ensure_update_bufs(n_u)
            i_pin = self._upd_idx_pin[slot]
            v_pin = self._upd_val_pin[slot]
            assert i_pin is not None and v_pin is not None
            assert self._upd_idx_dev is not None and self._upd_val_dev is not None
            i_pin.numpy()[:n_u] = indices
            v_pin.numpy()[:n_u] = values
            i_dev = self._upd_idx_dev[:n_u]
            v_dev = self._upd_val_dev[:n_u]
            i_dev.copy_(i_pin[:n_u], non_blocking=self._is_cuda)
            v_dev.copy_(v_pin[:n_u], non_blocking=self._is_cuda)
            counts.view(-1).index_copy_(0, i_dev, v_dev)
        if prompts:
            assert self._prompt_bm_dev is not None
            n_p = len(prompts)
            n_w = prompts[0].numel()
            self._ensure_prompt_stage_bufs(n_p, n_w)
            p_pin = self._prompt_stage_pin[slot]
            assert p_pin is not None and self._prompt_stage_dev is not None
            host = p_pin[:n_p]
            torch.stack(prompts, out=host)
            if n_p == len(states):
                self._prompt_bm_dev[:len(states)].copy_(host, non_blocking=self._is_cuda)
            else:
                pr_pin = self._prompt_rows_pin[slot]
                assert pr_pin is not None and self._prompt_rows_dev is not None
                pr_pin.numpy()[:n_p] = prompt_rows
                pr_dev = self._prompt_rows_dev[:n_p]
                pr_dev.copy_(pr_pin[:n_p], non_blocking=self._is_cuda)
                p_dev = self._prompt_stage_dev[:n_p]
                p_dev.copy_(host, non_blocking=self._is_cuda)
                self._prompt_bm_dev.index_copy_(0, pr_dev, p_dev)
        if need_stage and self._is_cuda:
            ev = self._stage_ev[slot]
            if ev is None:
                ev = torch.cuda.Event()
                self._stage_ev[slot] = ev
            ev.record(torch.cuda.current_stream(self.device))
            self._stage_slot = slot ^ 1
        self._penalty_rows = owners

    def ensure_constraints_buf(
        self,
        vocab_begin: int,
        local_w: int,
        req_cap: int,
        rows: int,
        *,
        verify: bool,
    ) -> FusedSamplingBuffers:
        buf = self._constraints
        if (
            buf is None
            or buf.local_width != local_w
            or buf.vocab_begin != vocab_begin
            or buf.grammar_active_dev.numel() < rows
            or buf.trigger_guard_dev.numel() < req_cap
            or (verify and self._is_cuda and buf.sharded and buf._plans is None)
        ):
            buf = FusedSamplingBuffers(
                self.device,
                self.vocab_size,
                vocab_begin,
                local_w,
                req_cap,
                rows,
                enable_device_plan=verify,
            )
            self._constraints = buf
        return buf

    def prepare_constraints(
        self,
        slot_states,
        member_tokens,
        vocab_begin,
        local_w,
        req_cap,
        rows,
        *,
        query_spans: torch.Tensor | None = None,
        draft_tokens: torch.Tensor | None = None,
        device_row_count: torch.Tensor | None = None,
    ) -> tuple[FusedSamplingBuffers, bool]:
        verify = member_tokens is not None
        buf = self.ensure_constraints_buf(
            vocab_begin, local_w, req_cap, rows, verify=verify
        )
        has_banned = buf.prepare_controls(
            slot_states, verify=verify,
            filtered_verify=verify and self._is_cuda and has_native_filtered_sampling(),
        )
        if (
            verify
            and query_spans is not None
            and draft_tokens is not None
            and buf._plans is not None
            and buf._plans.available
        ):
            needs_tail = any(
                not st.is_grammar_active() and st.is_grammar_active(block[1:])
                for st, block in zip(slot_states, member_tokens, strict=True)
            )
            if not needs_tail and buf.prepare_device_verify(
                slot_states, steps=max(map(len, member_tokens), default=1)
            ):
                try:
                    buf._plans.rollout(
                        query_spans,
                        draft_tokens,
                        buf.grammar_bitmask_dev[: buf.row_cap],
                        buf.grammar_active_dev,
                        buf.forced_tokens_dev,
                        buf.vocab_begin,
                        buf.any_unforced_row_dev,
                        live_rows=device_row_count,
                    )
                finally:
                    buf.retire_device_verify()
                return buf, has_banned
            buf.prepare_device_verify([])
        buf.fill_masks(slot_states, member_tokens)
        return buf, has_banned

    def apply(
        self,
        logits: torch.Tensor,
        slot_states: list[SlotState],
        *,
        vocab_begin: int,
        device_row_count: torch.Tensor | None = None,
        row_requests: torch.Tensor | None = None,
        query_spans: torch.Tensor | None = None,
        draft_tokens: torch.Tensor | None = None,
        member_tokens: list[list[int]] | None = None,
        banned_tokens: torch.Tensor | None = None,
        device_banned_count: torch.Tensor | None = None,
        banned_fill_value: float = float("-inf"),
        prepared: tuple[FusedSamplingBuffers, bool] | None = None,
    ) -> dict[str, Any]:
        """Process penalties in place and return inputs to the fused sampler."""
        num_reqs = len(slot_states)
        if not num_reqs or not logits.shape[0]:
            return {}
        rows, local_w = logits.shape
        req_cap = query_spans.shape[0] if query_spans is not None else num_reqs
        buf, has_banned = (
            prepared
            if prepared is not None
            else self.prepare_constraints(
                slot_states,
                member_tokens,
                vocab_begin,
                local_w,
                req_cap,
                rows,
                query_spans=query_spans,
                draft_tokens=draft_tokens,
                device_row_count=device_row_count,
            )
        )
        verify = member_tokens is not None
        args = buf.verify_args() if verify else buf.sample_args()

        any_rp = False
        any_pf = False
        for st in slot_states:
            s = st.sampling
            if s.repetition_penalty != 1.0 and s.repetition_penalty > 0.0:
                any_rp = True
            if s.presence_penalty != 0.0 or s.frequency_penalty != 0.0:
                any_pf = True
        if not (any_rp or any_pf or has_banned):
            return args

        if has_banned and banned_tokens is None:
            width = max(len(st.banned_tokens) for st in slot_states)
            sparse = self._sparse_bans
            if (
                sparse is None
                or sparse.vocab_begin != vocab_begin
                or sparse.local_width != local_w
                or sparse.ids.size(0) < num_reqs
                or sparse.ids.size(1) < width
            ):
                sparse = self._sparse_bans = BannedTokenBuffer(
                    num_reqs, width, self.device,
                    vocab_begin=vocab_begin, local_width=local_w,
                )
            sparse.populate(slot_states)
            banned_tokens = sparse.ids
            device_banned_count = sparse.active_count_dev

        # 1. Penalties (only touch rows that actually have rp/pp/fp active).
        rp_dev: torch.Tensor | None = None
        pp_dev: torch.Tensor | None = None
        fp_dev: torch.Tensor | None = None
        prompt_bm_dev: torch.Tensor | None = None
        gen_counts_dev: torch.Tensor | None = None
        if any_rp or any_pf:
            self._ensure_penalty_bufs(num_reqs, local_w, need_prompt_bm=any_rp)
            assert self._rp_pin is not None and self._rp_dev is not None
            assert self._pp_pin is not None and self._pp_dev is not None
            assert self._fp_pin is not None and self._fp_dev is not None
            assert self._gen_counts_dev is not None

            self._publish_penalties(slot_states, vocab_begin, local_w)
            rp_dev = self._rp_dev[:num_reqs]
            pp_dev = self._pp_dev[:num_reqs]
            fp_dev = self._fp_dev[:num_reqs]
            prompt_bm_dev = self._prompt_bm_dev[:num_reqs] if any_rp and self._prompt_bm_dev is not None else None
            gen_counts_dev = self._gen_counts_dev[:num_reqs]

        apply_logits_mask_penalties_sharded(
            logits,
            vocab_begin=vocab_begin,
            device_row_count=device_row_count,
            row_requests=row_requests,
            query_spans=query_spans,
            draft_tokens=draft_tokens,
            banned_tokens=banned_tokens if has_banned else None,
            banned_fill_value=banned_fill_value,
            repetition_penalties=rp_dev,
            presence_penalties=pp_dev,
            frequency_penalties=fp_dev,
            prompt_bitmask=prompt_bm_dev,
            prompt_bitmask_is_sharded=True,
            gen_counts=gen_counts_dev,
            device_banned_count=device_banned_count if has_banned else None,
        )
        return args


def can_use_native_filtered_sampling(
    st: SlotState,
    *,
    want_logprobs: bool = False,
    lookahead_tokens: int = 1,
    member_tokens: Iterable[int] | None = None,
) -> bool:
    """Return True when the slot can execute on the SM90a HX filtered CUDA Graph path."""
    return not needs_custom_sampling(
        st,
        want_logprobs=want_logprobs,
        lookahead_tokens=lookahead_tokens,
        native_filtered=True,
        native_banned=True,
        member_tokens=member_tokens,
    )


def can_use_fused_greedy_lm_head(
    slots: Iterable[SlotState],
    *,
    return_logprobs: bool = False,
    need_full_logits: bool = False,
) -> bool:
    """Return True iff every slot can safely bypass full-vocab logit materialization.

    Strict guard: requires pure greedy decoding (``temperature <= 0.0``), no custom
    penalties/masks/filters, and no callers requesting logprobs or raw logits.
    """
    if return_logprobs or need_full_logits:
        return False
    any_slot = False
    for st in slots:
        any_slot = True
        if st.sampling.temperature > 0.0:
            return False
        if st.banned_tokens or st.min_p > 0.0:
            return False
        if needs_custom_sampling(st, want_logprobs=return_logprobs):
            return False
        if (
            getattr(st, "logprobs", None) is not None
            or getattr(st, "prompt_logprobs", None) is not None
        ):
            return False
    return any_slot


def reduce_sharded_greedy_argmax(
    local_vals: torch.Tensor,
    local_ids: torch.Tensor,
    *,
    tp_size: int,
    hx_handle: int = -1,
    device_row_count: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce per-rank ``(local_vals [T] fp32, local_ids [T] int32)`` into global token IDs.

    Uses SM90a HX 8 B/row merge when ``hx_handle >= 0`` on CUDA, falling back to
    NCCL all-gather otherwise. Preserves exact tie-breaking: larger score wins, ties
    go to smaller global token ID, and any NaN outranks finite values.
    """
    if tp_size <= 1:
        if out is not None:
            out[: local_ids.numel()].copy_(local_ids)
            return out
        return local_ids

    if (
        hx_handle >= 0
        and local_vals.is_cuda
        and local_ids.is_cuda
        and _has_spec_op("hx_merge_row_argmax")
    ):
        tokens_out = (
            out
            if out is not None
            else torch.empty(local_ids.shape, dtype=torch.int32, device=local_ids.device)
        )
        torch.ops.keel_deepseek_v41.hx_merge_row_argmax(
            int(hx_handle),
            int(tp_size),
            local_vals.contiguous(),
            local_ids.contiguous(),
            device_row_count,
            tokens_out,
        )
        return tokens_out

    from vllm.distributed import tensor_model_parallel_all_gather

    all_vals = tensor_model_parallel_all_gather(
        local_vals.unsqueeze(0), dim=0
    )  # [tp, T]
    all_ids = tensor_model_parallel_all_gather(
        local_ids.unsqueeze(0), dim=0
    )  # [tp, T]
    best_v = all_vals[0]
    best_id = all_ids[0]
    for r in range(1, all_vals.shape[0]):
        v = all_vals[r]
        tid = all_ids[r]
        best_nan = torch.isnan(best_v)
        v_nan = torch.isnan(v)
        take = (
            (v_nan & (~best_nan | (tid < best_id)))
            | (~best_nan & ~v_nan & ((v > best_v) | ((v == best_v) & (tid < best_id))))
        )
        best_v = torch.where(take, v, best_v)
        best_id = torch.where(take, tid, best_id)
    if out is not None:
        out[: best_id.numel()].copy_(best_id)
        return out
    return best_id


def gather_full_logits(
    sharded_logits: torch.Tensor,
    vocab_size: int,
    tp_size: int,
) -> torch.Tensor:
    """Gather vocab-sharded FP32 logits ``[N, W]`` into full ``[N, vocab_size]`` on all ranks."""
    if tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_gather

        full = tensor_model_parallel_all_gather(sharded_logits, dim=-1)
    else:
        full = sharded_logits
    return full[..., :vocab_size]


def mask_banned_sharded_logits_(
    sharded_logits: torch.Tensor,
    banned_tokens: Iterable[int],
    *,
    rank: int,
    tp_size: int,
    fill_value: float = float("-inf"),
) -> None:
    """Mask banned token IDs falling in this TP rank's local vocab shard in-place."""
    _ = tp_size
    local_w = sharded_logits.shape[-1]
    start = rank * local_w
    end = start + local_w
    local_ids = [int(t) - start for t in banned_tokens if start <= int(t) < end]
    if local_ids:
        idx = torch.tensor(local_ids, dtype=torch.long, device=sharded_logits.device)
        sharded_logits.index_fill_(-1, idx, fill_value)


def apply_logits_processors(
    logits: torch.Tensor,
    st_or_sampling: SlotState | SamplingParams,
    *,
    extra_generated: Iterable[int] = (),
    skip_grammar: bool = False,
) -> torch.Tensor:
    """Apply banned-token masking and repetition/presence/frequency penalties to 1D logits."""
    scores = logits.clone() if logits.dtype == torch.float32 else logits.float()
    vocab = scores.shape[-1]

    if isinstance(st_or_sampling, SlotState):
        st: SlotState | None = st_or_sampling
        sampling = st.sampling
    else:
        st = None
        sampling = st_or_sampling

    extra_list = [int(t) for t in extra_generated if 0 <= int(t) < vocab]
    if st is not None:
        gate = st.control_gate_spec
        if gate is not None and extra_list:
            state = st.control_gate_state
            for token in extra_list:
                state = gate.advance(state, token)
            banned = (*st._static_bans, *st._bans_for_state(state))
        else:
            banned = (*st.banned_tokens, *st.dynamic_banned_tokens())
        valid_banned = [t for t in banned if 0 <= t < vocab]
        if valid_banned:
            b_idx = torch.tensor(valid_banned, dtype=torch.long, device=scores.device)
            scores.index_fill_(0, b_idx, float("-inf"))

    rp = float(sampling.repetition_penalty)
    if rp != 1.0 and rp > 0.0:
        seen: set[int] = set(extra_list)
        if st is not None:
            seen.update(t for t in st.prompt_token_ids if 0 <= t < vocab)
            seen.update(
                t for t, c in st.generated_token_counts.items() if c > 0 and 0 <= t < vocab
            )
        if seen:
            idx = torch.tensor(list(seen), dtype=torch.long, device=scores.device)
            seen_scores = scores.index_select(0, idx)
            penalized = torch.where(seen_scores > 0.0, seen_scores / rp, seen_scores * rp)
            scores.index_copy_(0, idx, penalized)

    pp = float(sampling.presence_penalty)
    fp = float(sampling.frequency_penalty)
    if pp != 0.0 or fp != 0.0:
        counts: dict[int, int] = {}
        if st is not None:
            for t, c in st.generated_token_counts.items():
                if c > 0 and 0 <= t < vocab:
                    counts[t] = c
        for t in extra_list:
            counts[t] = counts.get(t, 0) + 1
        if counts:
            gen_ids = list(counts.keys())
            idx = torch.tensor(gen_ids, dtype=torch.long, device=scores.device)
            cnt_t = torch.tensor(
                [counts[t] for t in gen_ids], dtype=torch.float32, device=scores.device
            )
            scores.index_add_(0, idx, -(pp + fp * cnt_t))

    if not skip_grammar and st is not None and st.is_grammar_active(extra_list):
        scores = st.grammar_matcher.apply_bitmask(scores, inplace=True)

    return scores


def _one_hot_argmax(scores: torch.Tensor) -> torch.Tensor:
    """Zero-sync one-hot distribution placed at argmax along the last dimension."""
    probs = torch.zeros_like(scores, dtype=torch.float32)
    idx = torch.argmax(scores, dim=-1, keepdim=True)
    probs.scatter_(-1, idx, 1.0)
    return probs


def compute_sampling_probs(
    logits: torch.Tensor,
    st_or_sampling: SlotState | SamplingParams,
    *,
    extra_generated: Iterable[int] = (),
    skip_grammar: bool = False,
) -> torch.Tensor:
    """Compute filtered 1D sampling probability distribution with zero host syncs."""
    if isinstance(st_or_sampling, SlotState) and st_or_sampling.needs_forced_thinking_end(
        extra_generated
    ):
        vocab = logits.shape[-1]
        end_id = int(st_or_sampling.thinking_end_token_id)  # type: ignore[arg-type]
        if 0 <= end_id < vocab:
            probs = torch.zeros((vocab,), dtype=torch.float32, device=logits.device)
            probs[end_id] = 1.0
            return probs

    scores = apply_logits_processors(
        logits,
        st_or_sampling,
        extra_generated=extra_generated,
        skip_grammar=skip_grammar,
    )
    sampling = (
        st_or_sampling.sampling
        if isinstance(st_or_sampling, SlotState)
        else st_or_sampling
    )
    min_p = st_or_sampling.min_p if isinstance(st_or_sampling, SlotState) else 0.0

    scores.masked_fill_(~torch.isfinite(scores), -torch.inf)
    probs = _filtered_probs(scores, sampling, min_p)
    return probs.masked_fill_(scores.isneginf().all(), 0.0)


def _filtered_probs(
    safe_scores: torch.Tensor, sampling: SamplingParams, min_p: float
) -> torch.Tensor:
    vocab = safe_scores.shape[-1]
    eff_temp = ops.effective_temperature(float(sampling.temperature))
    if eff_temp <= 0.0 or sampling.top_k == 1:
        return _one_hot_argmax(safe_scores)

    scaled = ops.shifted_logits(safe_scores, eff_temp)
    if 0 < sampling.top_k < vocab:
        top_vals, _ = torch.topk(scaled, int(sampling.top_k))
        cutoff = top_vals[-1]
        scaled = torch.where(
            scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled
        )

    probs = F.softmax(scaled, dim=-1)

    if 0.0 < min_p < 1.0:
        p_max = probs.max()
        keep = probs >= (p_max * float(min_p))
        masked = torch.where(keep, probs, torch.zeros_like(probs))
        total = masked.sum()
        fallback = _one_hot_argmax(probs)
        probs = torch.where(total > 0.0, masked / total.clamp(min=1e-30), fallback)

    if 0.0 < sampling.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, stable=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > float(sampling.top_p)
        remove_mask[0] = False
        kept_sorted = torch.where(
            remove_mask, torch.zeros_like(sorted_probs), sorted_probs
        )
        total = kept_sorted.sum()
        top1_only = torch.zeros_like(sorted_probs)
        top1_only[0] = 1.0
        norm_sorted = torch.where(
            total > 0.0, kept_sorted / total.clamp(min=1e-30), top1_only
        )
        filtered = torch.zeros_like(probs)
        filtered.scatter_(0, sorted_idx, norm_sorted)
        return filtered

    total = probs.sum()
    fallback = _one_hot_argmax(safe_scores)
    return torch.where(total > 0.0, probs / total.clamp(min=1e-30), fallback)


def compute_sampling_probs_batch(
    logits_2d: torch.Tensor,
    slots: list[SlotState | SamplingParams],
    *,
    extra_generated_per_row: list[Iterable[int]] | None = None,
) -> torch.Tensor:
    """Vectorized 2D ``[N, V]`` filtered probability computation with zero inner-loop syncs."""
    n, vocab = logits_2d.shape
    if n == 0:
        return torch.empty((0, vocab), dtype=torch.float32, device=logits_2d.device)

    dev = logits_2d.device
    extras = extra_generated_per_row if extra_generated_per_row is not None else [()] * n
    processed_rows: list[torch.Tensor] = []
    temps: list[float] = []
    top_ks: list[int] = []
    top_ps: list[float] = []
    min_ps: list[float] = []
    forced_ids: list[int] = []

    for i, st in enumerate(slots):
        if isinstance(st, SlotState) and st.needs_forced_thinking_end(extras[i]):
            eid = int(st.thinking_end_token_id)  # type: ignore[arg-type]
            if 0 <= eid < vocab:
                forced_ids.append(eid)
                processed_rows.append(logits_2d[i].float())
                temps.append(0.0)
                top_ks.append(0)
                top_ps.append(1.0)
                min_ps.append(0.0)
                continue
        forced_ids.append(-1)
        sp = st.sampling if isinstance(st, SlotState) else st
        # The stack owns the writable batch. Plain rows can borrow raw logits
        # until then, including when another request needs in-place processors.
        if (
            sp.repetition_penalty == 1.0
            and not sp.presence_penalty
            and not sp.frequency_penalty
            and (
                not isinstance(st, SlotState)
                or (
                    not st.banned_tokens
                    and st.control_gate_spec is None
                    and st.grammar_matcher is None
                )
            )
        ):
            processed_rows.append(logits_2d[i].float())
        else:
            processed_rows.append(
                apply_logits_processors(logits_2d[i], st, extra_generated=extras[i])
            )
        temps.append(ops.effective_temperature(float(sp.temperature)))
        top_ks.append(int(sp.top_k))
        top_ps.append(float(sp.top_p))
        min_ps.append(float(st.min_p) if isinstance(st, SlotState) else 0.0)

    scores = torch.stack(processed_rows, dim=0)  # [N, V]
    safe_scores = scores.masked_fill_(~torch.isfinite(scores), -torch.inf)

    temps_t = torch.tensor(temps, dtype=torch.float32, device=dev)
    top_ks_t = torch.tensor(top_ks, dtype=torch.int32, device=dev)
    top_ps_t = torch.tensor(top_ps, dtype=torch.float32, device=dev)
    min_ps_t = torch.tensor(min_ps, dtype=torch.float32, device=dev)
    forced_t = torch.tensor(forced_ids, dtype=torch.int64, device=dev)

    is_greedy = (temps_t <= 0.0) | (top_ks_t == 1)
    safe_temps = torch.where(is_greedy, torch.ones_like(temps_t), temps_t).unsqueeze(-1)
    scaled = ops.shifted_logits(safe_scores, safe_temps)

    # Apply per-row top_k in batch when any row has 1 < top_k < vocab.
    active_ks = [k for i, k in enumerate(top_ks) if not (temps[i] <= 0.0 or k == 1) and 0 < k < vocab]
    if active_ks:
        max_k = max(active_ks)
        top_vals, _ = torch.topk(scaled, max_k, dim=-1)
        k_idx = (top_ks_t.clamp(min=1, max=max_k) - 1).to(torch.int64).unsqueeze(-1)
        cutoffs = top_vals.gather(-1, k_idx)
        use_k = ((top_ks_t > 0) & (top_ks_t < vocab) & (~is_greedy)).unsqueeze(-1)
        scaled = torch.where(use_k & (scaled < cutoffs), torch.full_like(scaled, float("-inf")), scaled)

    probs = F.softmax(scaled, dim=-1)

    if any(0.0 < mp < 1.0 for mp in min_ps):
        p_max = probs.max(dim=-1, keepdim=True).values
        use_mp = ((min_ps_t > 0.0) & (min_ps_t < 1.0) & (~is_greedy)).unsqueeze(-1)
        keep = probs >= (p_max * min_ps_t.unsqueeze(-1))
        masked = torch.where(use_mp & (~keep), torch.zeros_like(probs), probs)
        total = masked.sum(dim=-1, keepdim=True)
        fb = _one_hot_argmax(probs)
        probs = torch.where(total > 0.0, masked / total.clamp(min=1e-30), fb)

    if any(0.0 < tp < 1.0 for tp in top_ps):
        sorted_probs, sorted_idx = torch.sort(
            probs, dim=-1, descending=True, stable=True
        )
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        use_tp = ((top_ps_t > 0.0) & (top_ps_t < 1.0) & (~is_greedy)).unsqueeze(-1)
        remove_mask = use_tp & ((cum_probs - sorted_probs) > top_ps_t.unsqueeze(-1))
        remove_mask[:, 0] = False
        kept_sorted = torch.where(remove_mask, torch.zeros_like(sorted_probs), sorted_probs)
        total = kept_sorted.sum(dim=-1, keepdim=True)
        top1 = torch.zeros_like(sorted_probs)
        top1[:, 0] = 1.0
        norm_sorted = torch.where(total > 0.0, kept_sorted / total.clamp(min=1e-30), top1)
        filtered = torch.zeros_like(probs)
        filtered.scatter_(-1, sorted_idx, norm_sorted)
        probs = filtered

    total = probs.sum(dim=-1, keepdim=True)
    greedy_oh = _one_hot_argmax(safe_scores)
    probs = torch.where(total > 0.0, probs / total.clamp(min=1e-30), greedy_oh)
    probs = torch.where(is_greedy.unsqueeze(-1), greedy_oh, probs)

    probs.masked_fill_(safe_scores.isneginf().all(dim=-1, keepdim=True), 0.0)
    if any(fid >= 0 for fid in forced_ids):
        has_forced = (forced_t >= 0).unsqueeze(-1)
        forced_oh = torch.zeros_like(probs)
        forced_oh.scatter_(-1, forced_t.clamp(min=0).unsqueeze(-1), 1.0)
        probs = torch.where(has_forced, forced_oh, probs)

    return probs


def draw_or_empty(probs: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    """Use a valid multinomial input even for a failed row, then publish -1."""
    empty = ~probs.any()
    if gen is None:
        token = probs.argmax().view(1)
    else:
        token = torch.multinomial(torch.where(empty, 1.0, probs), 1, generator=gen)
    return token.masked_fill_(empty, -1)


def sample_from_logits(
    logits: torch.Tensor,
    st_or_sampling: SlotState | SamplingParams,
    rng_stream: int,
    *,
    extra_generated: Iterable[int] = (),
    skip_grammar: bool = False,
) -> tuple[int, int]:
    """Sample a single token from 1D ``logits`` and return ``(token_id, next_rng_stream)``."""
    next_rng = advance_rng_stream(rng_stream)
    if isinstance(st_or_sampling, SlotState) and st_or_sampling.needs_forced_thinking_end(
        extra_generated
    ):
        end_id = int(st_or_sampling.thinking_end_token_id)  # type: ignore[arg-type]
        if 0 <= end_id < logits.shape[-1]:
            return end_id, next_rng
    sampling = (
        st_or_sampling.sampling
        if isinstance(st_or_sampling, SlotState)
        else st_or_sampling
    )
    if sampling.temperature <= 0.0 or sampling.top_k == 1:
        scores = apply_logits_processors(
            logits,
            st_or_sampling,
            extra_generated=extra_generated,
            skip_grammar=skip_grammar,
        )
        scores.masked_fill_(~torch.isfinite(scores), -torch.inf)
        peak, token = scores.max(dim=-1)
        return int(token.masked_fill(peak.isneginf(), -1).item()), next_rng

    probs = compute_sampling_probs(
        logits,
        st_or_sampling,
        extra_generated=extra_generated,
        skip_grammar=skip_grammar,
    )
    gen = torch.Generator(device=probs.device)
    gen.manual_seed(next_rng & 0x7FFFFFFFFFFFFFFF)
    tok = int(draw_or_empty(probs, gen).item())
    return tok, next_rng


def sample_from_logits_batch(
    logits_2d: torch.Tensor,
    slots: list[SlotState | SamplingParams],
    rng_streams: list[int],
    *,
    extra_generated_per_row: list[Iterable[int]] | None = None,
) -> tuple[list[int], list[int]]:
    """Vectorized 2D ``[N, V]`` sampling returning ``(token_ids, next_rng_streams)`` with one D2H sync."""
    n = logits_2d.shape[0]
    if n == 0:
        return [], []
    next_rngs = [advance_rng_stream(r) for r in rng_streams]
    probs_2d = compute_sampling_probs_batch(
        logits_2d, slots, extra_generated_per_row=extra_generated_per_row
    )
    # Use deterministic per-row exponential/uniform draw on GPU, then single D2H transfer.
    tokens_gpu = torch.empty((n,), dtype=torch.int64, device=probs_2d.device)
    for i in range(n):
        sp = slots[i].sampling if isinstance(slots[i], SlotState) else slots[i]
        if sp.temperature <= 0.0 or sp.top_k == 1:
            tokens_gpu[i] = draw_or_empty(probs_2d[i], None)[0]
        else:
            gen = torch.Generator(device=probs_2d.device)
            gen.manual_seed(next_rngs[i] & 0x7FFFFFFFFFFFFFFF)
            tokens_gpu[i] = draw_or_empty(probs_2d[i], gen)[0]
    return [int(t) for t in tokens_gpu.cpu().tolist()], next_rngs


def _ordered_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Break ties by ascending token ID, including ties at the cutoff."""
    if k == 1:
        return scores.max(dim=-1, keepdim=True)
    if scores.device.type == "cpu":
        # Keep linear selection for rows with distinct leaders.
        values, ids = scores.topk(min(k + 1, scores.size(-1)))
        if not (values[..., :-1] == values[..., 1:]).any():
            return values[..., :k], ids[..., :k]
    ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return scores.gather(-1, ids), ids


def compute_token_logprob(
    logits: torch.Tensor,
    token_id: int,
    top_k: int = 0,
    *,
    collect_results: bool = True,
) -> TokenLogprob:
    """Compute chosen-token log-probability and optional top-k logprobs from 1D logits."""
    if not collect_results:
        return TokenLogprob(logprob=0.0, top_logprobs=[])
    log_probs = F.log_softmax(logits.float(), dim=-1)
    vocab = log_probs.shape[-1]
    tid = int(token_id)
    k = min(max(0, int(top_k)), vocab)
    if k > 0:
        vals, idxs = _ordered_topk(log_probs, k)
        chosen_lp = (
            float(log_probs[tid].item()) if 0 <= tid < vocab else float("-inf")
        )
        tops = [(int(i), float(v)) for i, v in zip(idxs.tolist(), vals.tolist(), strict=True)]
        return TokenLogprob(logprob=chosen_lp, top_logprobs=tops)
    chosen_lp = float(log_probs[tid].item()) if 0 <= tid < vocab else float("-inf")
    return TokenLogprob(logprob=chosen_lp, top_logprobs=[])


def score_request_groups(
    requests: Iterable[tuple[int, int, torch.Tensor, list[int]]],
    *,
    rank: int,
    tp_size: int,
    hx_handle: int,
    collect_results: bool,
) -> dict[int, list[TokenLogprob]]:
    """Coalesce equal top-k requests without changing the TP collective order."""
    groups: dict[int, list] = {}
    for index, k, logits, emitted in requests:
        if emitted:
            groups.setdefault(max(0, k), []).append((index, logits, emitted))

    results = {}
    for k, group in groups.items():
        cursor = 0
        while cursor < len(group):
            chunks = []
            tokens = []
            spans = []
            # Bound peak full-vocabulary workspace on the non-HX path.
            while cursor < len(group) and (not k or len(tokens) < 64):
                index, logits, emitted = group[cursor]
                start = len(tokens)
                tokens.extend(emitted)
                chunks.append(logits[:len(emitted)])
                spans.append((index, start, len(tokens)))
                cursor += 1
            scores = compute_token_logprobs_batch(
                chunks[0] if len(chunks) == 1 else torch.cat(chunks),
                tokens, k, rank=rank, tp_size=tp_size, hx_handle=hx_handle,
                sharded=True, collect_results=collect_results,
            )
            if collect_results:
                for index, start, end in spans:
                    results[index] = scores[start:end]
    return results


def _score_shard(logits, tokens, rank, k):
    """Pack each shard's normalization terms, chosen score and local leaders."""
    width = logits.size(1)
    start = rank * width
    raw = logits.float()
    ids = tokens - start
    chosen = raw.gather(1, ids.clamp(0, width - 1))
    chosen.masked_fill_((ids < 0) | (ids >= width), -torch.inf)
    values, leaders = _ordered_topk(raw, k)
    peak = values[:, :1]
    shift = peak.masked_fill(peak.isneginf(), 0.0)
    mass = (raw - shift).exp_().sum(1, keepdim=True)
    # All DEEPSEEK_V41 vocabulary IDs fit exactly in a float32 mantissa.
    return torch.cat((peak, mass, chosen, values, (leaders + start).float()), dim=1)


def _merge_scores(parts, k):
    """Normalize in the global maximum's frame and copy one compact result."""
    peaks, masses, chosen = parts[:, :, :3].unbind(-1)
    peak = peaks.amax(1, keepdim=True)
    log_mass = ((peaks - peak).exp_() * masses).sum(1, keepdim=True).log_()
    selected = chosen.amax(1, keepdim=True) - peak - log_mass
    values, ids = parts[:, :, 3:].split(k, dim=-1)
    # Stable ordering preserves shard order for equal cross-rank scores.
    flat = values.flatten(1)
    order = flat.argsort(dim=1, descending=True, stable=True)[:, :k]
    tops = flat.gather(1, order) - peak - log_mass
    tokens = ids.flatten(1).gather(1, order)
    rows = torch.cat((selected, tops, tokens), dim=1).cpu().tolist()
    return [
        TokenLogprob(
            logprob=row[0],
            top_logprobs=[(int(row[1+k+i]), row[1+i]) for i in range(k)],
        )
        for row in rows
    ]


def compute_token_logprobs_batch(
    logits_2d: torch.Tensor,
    token_ids: list[int],
    top_k: int = 0,
    *,
    rank: int = 0,
    tp_size: int = 1,
    hx_handle: int = -1,
    sharded: bool = False,
    collect_results: bool = True,
) -> list[TokenLogprob]:
    """Batched 2D token logprobs with optional host collection and HX distributed LSE fast path for top_k==0."""
    n = len(token_ids)
    if n == 0:
        return []
    k = max(0, int(top_k))

    # Single-RTT SM90a HX distributed LSE + top-k logprobs (0 <= k <= 128).
    if (
        sharded
        and 0 <= k <= min(128, logits_2d.size(1) * max(1, tp_size))
        and logits_2d.is_cuda
        and _has_spec_op("sharded_token_logprob_topk")
        and (tp_size == 1 or hx_handle >= 0)
    ):
        tok_t = torch.tensor(
            token_ids, dtype=torch.int32, device="cpu", pin_memory=True
        ).to(logits_2d.device, non_blocking=True)
        # Keep each kernel output contiguous and collect all three with one
        # D2H transfer. IDs share storage as int32 without a float conversion.
        packed = torch.empty(
            n * (1 + 2 * k), dtype=torch.float32, device=logits_2d.device
        )
        split = n * (1 + k)
        lp_out = packed[:n]
        top_lp_out = top_id_out = None
        if k:
            top_lp_out = packed[n:split].view(n, k)
            top_id_out = packed[split:].view(torch.int32).view(n, k)
        torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
            int(hx_handle),
            int(tp_size),
            logits_2d.contiguous(),
            tok_t,
            int(k),
            lp_out,
            top_lp_out,
            top_id_out,
        )
        if not collect_results:
            return [TokenLogprob(logprob=0.0, top_logprobs=[]) for _ in range(n)]
        if k == 0:
            lps_cpu = lp_out.cpu().tolist()
            return [TokenLogprob(logprob=float(lp), top_logprobs=[]) for lp in lps_cpu]
        host = packed.cpu()
        lps = host[:n].tolist()
        tops = host[n:split].view(n, k).tolist()
        ids = host[split:].view(torch.int32).view(n, k).tolist()
        return [
            TokenLogprob(logprob=lp, top_logprobs=list(zip(row_ids, row_lps)))
            for lp, row_ids, row_lps in zip(lps, ids, tops)
        ]

    # HX distributed LSE fast path avoids full-vocab all-gather completely when top_k == 0.
    if (
        sharded
        and k == 0
        and logits_2d.is_cuda
        and _has_spec_op("sharded_token_logprob")
        and (tp_size == 1 or hx_handle >= 0)
    ):
        # A failed row still has to join every TP collective. Its score is discarded.
        tok_t = torch.tensor(
            [max(0, token) for token in token_ids], dtype=torch.int32, device=logits_2d.device
        )
        lp_out = torch.empty((n,), dtype=torch.float32, device=logits_2d.device)
        torch.ops.keel_deepseek_v41.sharded_token_logprob(
            int(hx_handle),
            int(tp_size),
            logits_2d.contiguous(),
            tok_t,
            lp_out,
        )
        if not collect_results:
            return [TokenLogprob(logprob=0.0, top_logprobs=[]) for _ in range(n)]
        lps_cpu = lp_out.cpu().tolist()
        return [TokenLogprob(logprob=float(lp), top_logprobs=[]) for lp in lps_cpu]

    if sharded and tp_size > 1 and 0 < k <= min(128, logits_2d.size(1)):
        ids = torch.tensor(token_ids, device=logits_2d.device, dtype=torch.long)
        local = _score_shard(logits_2d, ids[:, None], rank, k)
        parts = gather_full_logits(local, local.size(1) * tp_size, tp_size)
        if not collect_results:
            return [TokenLogprob(logprob=0.0, top_logprobs=[]) for _ in range(n)]
        return _merge_scores(parts.reshape(n, tp_size, -1), k)

    if sharded:
        full_logits = gather_full_logits(logits_2d, logits_2d.shape[-1] * max(1, tp_size), tp_size)
    else:
        full_logits = logits_2d

    if not collect_results:
        return [TokenLogprob(logprob=0.0, top_logprobs=[]) for _ in range(n)]

    log_probs = F.log_softmax(full_logits.float(), dim=-1)
    vocab = log_probs.shape[-1]
    k = min(k, vocab)

    tok_idx = torch.tensor(
        [t if 0 <= t < vocab else 0 for t in token_ids],
        dtype=torch.long,
        device=log_probs.device,
    )
    chosen_t = log_probs.gather(1, tok_idx.unsqueeze(1)).squeeze(1)
    chosen_cpu = chosen_t.cpu().tolist()

    if k > 0:
        vals, idxs = _ordered_topk(log_probs, k)
        vals_cpu = vals.cpu().tolist()
        idxs_cpu = idxs.cpu().tolist()
        out: list[TokenLogprob] = []
        for i, tid in enumerate(token_ids):
            lp_i = float(chosen_cpu[i]) if 0 <= tid < vocab else float("-inf")
            tops = [(int(ti), float(tv)) for ti, tv in zip(idxs_cpu[i], vals_cpu[i], strict=True)]
            out.append(TokenLogprob(logprob=lp_i, top_logprobs=tops))
        return out

    return [
        TokenLogprob(
            logprob=(float(chosen_cpu[i]) if 0 <= tid < vocab else float("-inf")),
            top_logprobs=[],
        )
        for i, tid in enumerate(token_ids)
    ]
