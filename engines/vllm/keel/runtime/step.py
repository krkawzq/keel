# SPDX-License-Identifier: Apache-2.0
"""Validated step journal shared by managed runners."""

from __future__ import annotations

import logging
import struct
import time
from functools import lru_cache
from typing import NamedTuple

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc

from .engine_base import KeelModelEngine
from .tracing import _StepBubbleToken, current_step_trace

logger = logging.getLogger(__name__)

A = p.StepAction
MODES = {
    p.ExecMode.PREFILL: {A.PREFILL},
    p.ExecMode.CHUNKED_PREFILL: {A.PREFILL},
    p.ExecMode.MIXED: {A.PREFILL, A.DECODE},
    p.ExecMode.DECODE: {A.DECODE},
    p.ExecMode.SPEC_DRAFT: {A.DRAFT},
    p.ExecMode.SPEC_VERIFY: {A.VERIFY},
}

# Modes that execute with asynchronous GPU->CPU completion overlap (async_d2h) and
# benefit from depth-2 pipelined bundling. Disjoint PREFILL / CHUNKED_PREFILL steps
# can also pipeline at depth 2 when ``vendor.keel.prefill_depth2`` is negotiated.
# MIXED and ops-only tickets run eagerly one at a time.
ASYNC_PIPELINE_MODES = frozenset(
    (p.ExecMode.DECODE, p.ExecMode.SPEC_DRAFT, p.ExecMode.SPEC_VERIFY)
)
PREFILL_PIPELINE_MODES = frozenset(
    (p.ExecMode.PREFILL, p.ExecMode.CHUNKED_PREFILL)
)
_EMPTY_EXT: dict[str, bytes] = {}
_MEMBER_ALLOWED_FLAGS = (
    p.MEMBER_FLAG_DEPENDENT_POS | p.MEMBER_FLAG_SCORES | p.MEMBER_FLAG_SAMPLE
)
# Frozen references are shared across consecutive tickets, never across generations.
_slot_ref = lru_cache(maxsize=1024)(c.SlotRef)


class _ChainedMember(NamedTuple):
    """Immutable view of a self-chained member without token or extension data."""

    slot_ref: c.SlotRef
    action: p.StepAction
    chained: c.ChainedInput
    spec_width: int
    max_output: int
    position: int
    protected_prefix_end: int
    flags: int
    input_source = p.InputSource.CHAINED
    tokens_offset = tokens_len = ext_offset = ext_len = 0


def decode_pipeline_metadata(data):
    """Decode fixed-size spec journals in one pass, retaining no SHM views."""
    start = c._STEP_SUBMIT_HDR.size
    offset = start + c._STEP_HDR.size
    if len(data) >= offset:
        ticket, ops, has_step, ext, reserved = c._STEP_SUBMIT_HDR.unpack_from(data)
        if ticket and has_step == 1 and not (ops or ext or reserved):
            header = c._STEP_HDR.unpack_from(data, start)
            mode, width, count, rows, variant, ctx, budget, has_vw, vw = header[:9]
            if (
                mode in (p.ExecMode.SPEC_DRAFT, p.ExecMode.SPEC_VERIFY)
                and count >= 1
                and not any(header[9:])
                and has_vw == bool(vw)
                and len(data) == offset + count * c._STEP_MEMBER.size
            ):
                shape = p.StepShape(p.ExecMode(mode), count, rows, ctx, width, variant)
                shape.validate_verify_width(vw or None)
                draft = mode == p.ExecMode.SPEC_DRAFT
                action = A.DRAFT if draft else A.VERIFY
                kind = (
                    p.ChainResultKind.LAST_SAMPLED
                    if draft else p.ChainResultKind.DRAFT_PROPOSAL
                )
                touched = set()
                members = []
                for _ in range(count):
                    (
                        slot, gen, act, source, result, pad, k, limit, pos, prefix,
                        producer, parent, epoch, flags, toff, nt, eoff, ne, tail,
                    ) = c._STEP_MEMBER.unpack_from(data, offset)
                    if (
                        act != action or source != p.InputSource.CHAINED
                        or result != kind or not producer
                        or parent != slot or epoch != gen or slot in touched
                        or pad or tail or toff or nt or eoff or ne
                        or flags & ~_MEMBER_ALLOWED_FLAGS
                    ):
                        break
                    ref = _slot_ref(slot, gen)
                    touched.add(slot)
                    members.append(_ChainedMember(
                        ref, action, c.ChainedInput(ref, producer, kind),
                        k, limit, pos, prefix, flags,
                    ))
                    offset += c._STEP_MEMBER.size
                else:
                    step = c.StepBatch(shape, budget, vw or None, members, [], 0, b"")
                    return c.StepSubmit(ticket, [], step), touched

    submit = c.decode_step_submit(data)
    touched = {op.slot_ref.slot for op in submit.ops}
    if submit.step:
        touched.update(m.slot_ref.slot for m in submit.step.members)
    return submit, touched


def is_async_pipeline_mode(mode: p.ExecMode | None) -> bool:
    """Return True when ``mode`` supports async depth-2 pipelined bundling."""
    return mode in ASYNC_PIPELINE_MODES


def is_prefill_pipeline_mode(mode: p.ExecMode | None) -> bool:
    """Return True when ``mode`` supports disjoint depth-2 prefill pipelining."""
    return mode in PREFILL_PIPELINE_MODES


def commit_member(ticket, m, st, ok, tokens, scores):
    """Advance a validated slot identically with or without a wire receipt."""
    if len(tokens) > m.max_output or (
        st.logprobs is not None and m.action != A.DRAFT and len(scores) != len(tokens)
    ):
        raise RuntimeError("invalid runner output")
    if not ok:
        st.producer = st.draft_ticket = 0
        return
    st.protected_r = m.protected_prefix_end
    if m.action == A.DRAFT:
        st.draft_ticket = ticket
        st.draft_width = m.spec_width
    else:
        if tokens and scores and st.retain_history:
            score = scores[-1]
            st.custom_state["cut_score"] = (
                st.generated,
                c.ScoreEntry(score.chosen_logprob, list(score.top_scores)),
            )
        st.producer = ticket if tokens else 0
        st.draft_ticket = 0


def _admission_order(ops):
    """Keep admission writes together until a slot or ownership fence."""
    if not any(isinstance(op, c.RestoreOp) for op in ops):
        yield from enumerate(ops)
        return
    deferred = {}
    acquired = set()
    for index, op in enumerate(ops):
        slot = op.slot_ref.slot
        if (
            slot in deferred
            or isinstance(op, (c.ReleaseOp, c.SaveOp))
            or (isinstance(op, c.RestoreOp) and op.drop_stale_mappings)
            or (isinstance(op, (c.MapPagesOp, c.RestoreOp)) and slot not in acquired)
        ):
            yield from deferred.values()
            deferred.clear()
            acquired.clear()
        if isinstance(op, c.AcquireOp):
            acquired.add(slot)
        if isinstance(op, c.RestoreOp) and slot in acquired:
            # A non-truncating restore retains every physical page claim.
            # Its snapshot is read-only until a Save or Release fence.
            deferred[slot] = (index, op)
        else:
            yield index, op
    yield from deferred.values()


class StepEngine(KeelModelEngine):
    def _refresh_allowed_modes(self, modes_raw) -> None:
        self._allowed_modes_src = modes_raw
        self._allowed_modes_len = len(modes_raw) if modes_raw is not None else 0
        self._allowed_modes = (
            frozenset(m for m in p.ExecMode if m.to_json() in modes_raw)
            if modes_raw
            else frozenset()
        )

    def _refresh_allowed_shapes(self, shapes) -> None:
        self._allowed_shapes_src = shapes
        self._allowed_shapes_len = len(shapes) if shapes is not None else 0
        self._allowed_shapes = (
            frozenset(p.StepShape.from_dict(d) for d in shapes)
            if shapes
            else frozenset()
        )

    def _sync_execution_scalars(self, ex: dict) -> None:
        self._max_members = int(ex.get("max_members", 0))
        self._max_rows = int(ex.get("max_rows", 0))
        self._supports_masked_padding = bool(ex.get("supports_masked_padding", False))
        self._max_chain_depth = int(ex.get("max_chain_depth", 0))
        self._device_cursor_resolution = bool(ex.get("device_cursor_resolution", False))
        spec = ex.get("speculation", "none")
        if spec != "none":
            self._spec_enabled = True
            self._spec_max_width = int(next(iter(spec.values()))["max_width"])
            self._spec_fused = "fused" in spec
        else:
            self._spec_enabled = False
            self._spec_max_width = 0
            self._spec_fused = False
        self._host_width = ex.get("max_host_verify_width", self._spec_max_width)

    def _role_capacity(self, role):
        base = self._profile_execution
        return base["max_rows"], base["max_members"]

    def _role_execution(self, role, rows=None, members=None):
        """Restrict the selected execution envelope to a resident role."""
        if role not in ("produce", "consume") or role not in self._profile_roles:
            raise ValueError("role outside selected envelope")
        base = self._profile_execution
        prompt = role == "produce"
        allowed = ("prefill", "chunked_prefill") if prompt else (
            "decode", "spec_draft", "spec_verify"
        )
        row_cap, member_cap = self._role_capacity(role)
        row_cap = min(row_cap, base["max_rows"])
        member_cap = min(member_cap, base["max_members"])
        rows = row_cap if rows is None else rows
        members = member_cap if members is None else members
        modes = [m for m in base["modes"] if m in allowed]
        if (
            type(rows) is not int or not 0 < rows <= row_cap
            or type(members) is not int or not 0 < members <= member_cap
            or not modes or (not prompt and "decode" not in modes)
        ):
            raise ValueError("unsupported resident limits")
        return dict(base, modes=modes, max_rows=rows, max_members=members)

    def _install_profile(self, roles, execution, generation):
        self._profile_generation = generation
        self.plan = dict(self.plan, roles=list(roles), execution=execution)
        self._allowed_roles = frozenset(roles)
        self._refresh_allowed_modes(execution["modes"])
        self._sync_execution_scalars(execution)

    def select(self, plan):
        ex = plan["execution"]
        if type(ex.get("page_tokens")) is not int or ex["page_tokens"] <= 0:
            raise ValueError("invalid page_tokens")
        KeelModelEngine.select(self, plan)
        self.page_tokens = ex["page_tokens"]
        self.page_kinds = {x["id"] for x in self.kinds if x["coverage"] == "every_page"}
        self._page_kinds_tuple = tuple(self.page_kinds)
        self._span_page_kind_count = sum(
            1
            for k in self.kinds
            if k["schema"].get("storage") == "span" and k["coverage"] == "every_page"
        )
        self._refresh_allowed_modes(ex.get("modes"))
        self._refresh_allowed_shapes(ex.get("shapes"))
        self._allowed_roles = frozenset(plan.get("roles", ()))
        self._vocab_size = int(plan["identity"]["vocab_size"])
        lim = plan["limits"]
        self._max_context_tokens = int(lim["max_context_tokens"])
        self._max_active_requests = int(lim["max_active_requests"])
        self._sync_execution_scalars(ex)
        self._spec_budget_truncation = (
            "step",
            "vendor.keel.spec_budget_truncation",
        ) in self.registry.ids
        self._host_verify = (
            "step",
            "vendor.keel.host_verify",
        ) in self.registry.ids
        self._fused_spec_fast = (
            "step",
            "vendor.keel.fused_spec_fast",
        ) in self.registry.ids
        self.pending = []
        self.last_stream = 0
        self._deferred_retry_ops = None
        self._current_build_done = True

    def _host_verify_max_width(self) -> int:
        return self._host_width if self._host_verify else self._spec_max_width

    def flush_ops(self):
        self.pending.clear()

    def validate_ref(self, ref, write):
        pool = self._attached_pools.get(ref.region_id)
        if (
            pool is None
            or pool.spec.region_gen != ref.region_gen
            or pool.kind != ref.kind
        ):
            raise KeyError("stale region")
        b = pool.spec
        if (write and not b.access.write) or (not write and not b.access.read):
            raise ValueError("region rights")
        span = ref.storage_mode == p.StorageMode.BYTE_ARENA_SPANS
        if span != (b.storage == p.CacheStorage.SPAN):
            raise ValueError("storage mismatch")
        if isinstance(ref, c.MapPagesOp):
            if (
                b.coverage != p.Coverage.EVERY_PAGE
                or not ref.access.read
                or not b.access.read
                or (ref.pages and ref.spans)
            ):
                raise ValueError("page rights")
            if span:
                # A byte arena can be bound as one view holding many packed pages.
                capacity = (b.backing_extent - b.offset) // (8 * self.page_tokens)
                if ref.first_page + len(ref.spans) > capacity:
                    raise ValueError("span table exceeds arena capacity")
                if not ref.spans or any(
                    not s.valid()
                    or s.offset % 8
                    or s.offset + s.capacity > b.backing_extent - b.offset
                    or s.capacity < 8 * self.page_tokens
                    for s in ref.spans
                ):
                    raise ValueError("invalid page span")
            elif not ref.pages or any(i < 0 or i >= b.slot_count for i in ref.pages):
                raise ValueError("page bounds")
        elif span:
            size = ref.capacity if write else ref.byte_len
            if (
                ref.offset % 8
                or size < 16
                or (not write and size != 16)
                or ref.offset + size > b.backing_extent - b.offset
            ):
                raise ValueError("snapshot bounds")
        elif not 0 <= ref.offset < b.slot_count:
            raise ValueError("snapshot slot bounds")
        return b

    def record_save_ops(self):
        return None

    def sync_save_ops(self, token):
        self.retire()

    def _build_slot(self, op):
        return self.slots.build(op, self)

    def _op(self, op, idx, writes):
        ref = op.slot_ref
        if isinstance(op, c.AcquireOp):
            if (
                op.role.to_json() not in self.plan["roles"]
                or op.stream_id <= self.last_stream
                or len(self.slots) >= self.plan["limits"]["max_active_requests"]
            ):
                raise ValueError("invalid role, stream or capacity")
            st = self._build_slot(op)
            self.slots.install(st)
            self.last_stream = op.stream_id
            self.pending.append(op)
            return
        st = self.slots.require(ref)
        if (st.staged_inactive or st.frozen) and (
            not isinstance(op, c.ReleaseOp) or "reserved_epoch" in st.custom_state
        ):
            raise LookupError("slot not runnable")
        if isinstance(op, c.MapPagesOp):
            self.validate_ref(op, op.access.write)
            entries = op.pages or op.spans
            if (
                op.first_page + len(entries)
                > (self.plan["limits"]["max_context_tokens"] + self.page_tokens - 1)
                // self.page_tokens
            ):
                raise ValueError("logical range")
            self.slots.map_pages(st, op)
            if op.pages:
                self.slots.set_page_table(
                    ref.slot, op.kind, op.region_id, op.first_page, op.pages
                )
                st.mappings.refresh_common_rw(self._page_kinds_tuple)
            self.pending.append(op)
            return
        if isinstance(op, c.ReleaseOp):
            self.pending.append(op)
            self.slots.release(ref.slot)
            if not getattr(self, "_batching_ops", False):
                self.flush_ops()
            return
        if self.pending:
            self.flush_ops()
        saving = isinstance(op, c.SaveOp)
        refs = op.targets if saving else op.snapshots
        if len({x.kind for x in refs}) != len(refs):
            raise ValueError("duplicate snapshot kind")
        for x in refs:
            b = self.validate_ref(x, saving)
            if b.coverage == p.Coverage.EVERY_PAGE or (
                op.handoff and b.coverage != p.Coverage.HANDOFF
            ):
                raise ValueError("invalid snapshot kind")
        if op.handoff:
            required = {
                b.kind
                for b in self._attached_pools.values()
                if b.spec.coverage == p.Coverage.HANDOFF
            }
            if not required or required != {x.kind for x in refs}:
                raise ValueError("incomplete handoff")
        if saving:
            self.registry.decode(op.ext, "operation")
            if st.position != op.position or not refs:
                raise ValueError(
                    f"invalid save cut cursor={st.position} cut={op.position} targets={len(refs)}"
                )
            lengths = self.save_state(st, op)
            for i, (ref_, length) in enumerate(zip(refs, lengths, strict=True)):
                if ref_.capacity:
                    writes.append(c.WriteReceipt(idx, ref, i, ref_.kind, length))
        else:
            self.slots.restore(op, self)

    def _validate_member_core(self, m, batch, *, replace_pos: bool = True):
        st = self.slots.require(m.slot_ref)
        action = m.action
        k = m.spec_width
        if st.finished or st.staged_inactive or st.frozen:
            raise LookupError("terminal or inactive predecessor")
        if m.flags & ~_MEMBER_ALLOWED_FLAGS:
            raise ValueError("unknown member flags")
        if m.flags & p.MEMBER_FLAG_SCORES and st.logprobs is None:
            raise ValueError("missing generation score policy")
        # The compact decoder establishes mode, source and producer identity.
        # Always validate the live generation, cursor and page coverage at launch.
        if type(m) is _ChainedMember and not replace_pos:
            verify = action == A.VERIFY
            dependent = m.flags & p.MEMBER_FLAG_DEPENDENT_POS
            producer = st.draft_ticket if verify else st.producer
            cursor_ok = (
                self._device_cursor_resolution
                if dependent else m.position == st.position
            )
            end = st.position + k + 1
            if (
                self._spec_enabled and self._max_chain_depth
                and 0 < k <= self._spec_max_width
                and (k == batch.shape.spec_width or batch.verify_width is not None)
                and (not verify or st.draft_width == k)
                and m.chained.producer_ticket == producer
                and cursor_ok
                and st.protected_r <= m.protected_prefix_end <= st.prompt_len
                and st.generated
                and st.generated + (1 if self._spec_budget_truncation else k + 1)
                <= st.max_new_tokens
                and m.max_output >= k + verify
                and end <= self._max_context_tokens
                and end <= st._fast_rw_pages * self.page_tokens
            ):
                return m, st, _EMPTY_EXT
        if action not in MODES[batch.shape.mode] or (
            k != batch.shape.spec_width and batch.verify_width is None
        ):
            raise ValueError("shape mismatch")
        draft = action == A.DRAFT
        verify = action == A.VERIFY
        prompt = action == A.PREFILL
        chain = m.chained
        if (m.input_source == p.InputSource.CHAINED) != (chain is not None):
            raise ValueError("inconsistent input")
        host_verify = (
            verify
            and chain is None
            and getattr(self, "_host_verify", False)
            and m.input_source == p.InputSource.TOKENS
        )
        max_member_k = (
            self._host_verify_max_width() if host_verify else self._spec_max_width
        )
        if k:
            if (
                not self._spec_enabled
                or k > max_member_k
                or action == A.PREFILL
            ):
                raise ValueError("invalid width")
            if action == A.DECODE and not (
                self._spec_fused or getattr(self, "_fused_spec_fast", False)
            ):
                raise ValueError("fused speculation disabled")
        if action in (A.DRAFT, A.VERIFY) and not k:
            raise ValueError("zero width")
        if chain:
            expected = (
                p.ChainResultKind.DRAFT_PROPOSAL
                if verify
                else p.ChainResultKind.LAST_SAMPLED
            )
            if (
                not self._max_chain_depth
                or m.tokens_len
                or prompt
                or chain.producer_slot_ref != st.ref
                or chain.result_kind != expected
                or not chain.producer_ticket
                or chain.producer_ticket != (st.draft_ticket if verify else st.producer)
            ):
                raise LookupError("missing predecessor")
        elif verify:
            if not host_verify or m.tokens_len != k + 1:
                raise ValueError("missing tokens or proposal")
        elif not m.tokens_len:
            raise ValueError("missing tokens or proposal")
        if verify and not host_verify and st.draft_width != k:
            raise ValueError("draft width mismatch")
        pos = m.position
        if m.flags & p.MEMBER_FLAG_DEPENDENT_POS:
            if not chain or not self._device_cursor_resolution:
                raise ValueError("dependent cursor was not negotiated")
            pos = st.position
            if replace_pos and m.position != pos:
                m = c.StepMember(
                    m.slot_ref,
                    m.action,
                    m.input_source,
                    m.chained,
                    m.spec_width,
                    m.max_output,
                    pos,
                    m.protected_prefix_end,
                    m.flags,
                    m.tokens_offset,
                    m.tokens_len,
                    m.ext_offset,
                    m.ext_len,
                )
        if (
            pos != st.position
            or m.protected_prefix_end < st.protected_r
            or m.protected_prefix_end > st.prompt_len
        ):
            raise ValueError("cursor mismatch")
        if m.tokens_len:
            toks = batch.tokens
            if not 0 <= m.tokens_offset < m.tokens_offset + m.tokens_len <= len(toks):
                raise ValueError("invalid token range")
            if m.tokens_offset or m.tokens_len != len(toks):
                toks = toks[m.tokens_offset : m.tokens_offset + m.tokens_len]
            vocab_size = self._vocab_size
            if min(toks) < 0 or max(toks) >= vocab_size:
                raise ValueError("token outside vocabulary")
        else:
            toks = ()
        rows = m.tokens_len if prompt else k + 1
        end = st.position + rows
        if prompt:
            if end > st.prompt_len or (
                m.flags & p.MEMBER_FLAG_SAMPLE and end != st.prompt_len
            ):
                raise ValueError("invalid prompt slice")
        elif (
            not st.generated
            or (
                (len(toks) != k + 1 or toks[0] != st.last_sampled_token)
                if host_verify
                else (toks and toks != [st.last_sampled_token])
            )
            or (
                st.generated >= st.max_new_tokens
                if (
                    getattr(self, "_spec_budget_truncation", False)
                    and (
                        action in (A.DRAFT, A.VERIFY)
                        or (action == A.DECODE and k > 0)
                    )
                )
                else st.generated + k + 1 > st.max_new_tokens
            )
        ):
            raise ValueError("invalid pending input or budget")
        required = (
            int(bool(m.flags & p.MEMBER_FLAG_SAMPLE))
            if prompt
            else (k if draft else rows)
        )
        if m.max_output < required or end > self._max_context_tokens:
            raise ValueError("output or context limit")
        page_tokens = self.page_tokens
        start_page = st.position // page_tokens
        stop_page = (end - 1) // page_tokens + 1
        # A partial last page remains read-only during prefix replay.
        writable = (
            m.protected_prefix_end // page_tokens
            if end > m.protected_prefix_end
            else stop_page
        )
        if stop_page > st._fast_rw_pages:
            for kind in self._page_kinds_tuple:
                st.mappings.check_access(kind, start_page, stop_page, writable)
        ext = (
            self.registry.decode(
                batch.ext[m.ext_offset : m.ext_offset + m.ext_len], "member"
            )
            if m.ext_len
            else _EMPTY_EXT
        )
        return m, st, ext

    def _member(self, m, batch):
        return self._validate_member_core(m, batch, replace_pos=True)

    def run_batch(self, submit):
        return self._launch(submit)()

    def run_batches_raw_pipelined(self, raw, *, tracer=None):
        results = []
        pending = None
        active = set()
        pipe = len(raw) > 1
        for data in raw:
            submit = c.decode_step_submit(data)
            touched = {op.slot_ref.slot for op in submit.ops}
            if submit.step:
                touched.update(m.slot_ref.slot for m in submit.step.members)
            if pending and active.intersection(touched):
                fin, ptok = pending
                results.append(c.encode_step_done(fin()))
                if ptok is not None and tracer is not None:
                    tracer.end_step(ptok, engine=self, pipelined=pipe)
                pending = None
            tok = (
                tracer.begin_step(batch=submit, engine=self)
                if tracer is not None
                else None
            )
            finish = (
                tok.launch(self._launch, submit)
                if isinstance(tok, _StepBubbleToken) else self._launch(submit)
            )
            if pending:
                fin, ptok = pending
                results.append(c.encode_step_done(fin()))
                if ptok is not None and tracer is not None:
                    tracer.end_step(ptok, engine=self, pipelined=pipe)
            pending, active = (finish, tok), touched
        if pending:
            fin, ptok = pending
            results.append(c.encode_step_done(fin()))
            if ptok is not None and tracer is not None:
                tracer.end_step(ptok, engine=self, pipelined=pipe)
        return results

    def run_batches_raw_pipelined_no_encode(self, raw):
        """Execute pipelined submits and update slot state without building/encoding StepDone.

        Used on non-zero TP worker ranks when ``KEEL_TP_VERIFY_DIGEST=0`` to eliminate
        redundant Python dataclass construction, write sorting, and binary StepDone encoding.
        """
        pending = None
        active = set()
        for data in raw:
            submit = c.decode_step_submit(data)
            touched = {op.slot_ref.slot for op in submit.ops}
            if submit.step:
                touched.update(m.slot_ref.slot for m in submit.step.members)
            if pending and active.intersection(touched):
                pending()
                pending = None
            finish = self._launch(submit, build_done=False)
            if pending:
                pending()
            pending, active = finish, touched
        if pending:
            pending()

    def result_extension_budget(self, batch):
        return 0

    def _fits_result(self, submit):
        ops = submit.ops
        step = submit.step
        if not ops and step is not None and len(step.members) == 1 and not self._span_page_kind_count:
            m0 = step.members[0]
            n = m0.max_output
            top_stride = 8 + self.plan["generation"]["max_top_logprobs"] * 8
            size = (
                32
                + self.result_extension_budget(step)
                + 40
                + 8 * ((n + 1) // 2)
                + n * top_stride
            )
            return size <= self.output_limit
        size = 32 + 24 * len(ops)
        if ops:
            for op in ops:
                if isinstance(op, c.SaveOp):
                    for t in op.targets:
                        if t.capacity:
                            size += 32
        if step is not None:
            size += self.result_extension_budget(step)
            top_stride = 8 + self.plan["generation"]["max_top_logprobs"] * 8
            span_kinds = self._span_page_kind_count
            page_tokens = self.page_tokens
            for m in step.members:
                n = m.max_output
                size += 40 + 8 * ((n + 1) // 2) + n * top_stride
                if span_kinds:
                    rows = max(1, m.tokens_len, m.spec_width + 1)
                    size += 32 * (1 + rows // page_tokens) * span_kinds
        return size <= self.output_limit

    def _launch(self, submit, *, build_done: bool = True):
        if submit.ticket <= self.last_ticket:
            raise ValueError("nonmonotone ticket")
        self.last_ticket = submit.ticket
        if not self._fits_result(submit):
            rejected = c.StepDone(
                submit.ticket,
                op_statuses=[
                    c.OpStatus(
                        i,
                        op.slot_ref,
                        p.OpStatusKind.FAILED,
                        sc.FAULT_CODE_SIZE_EXCEEDED,
                    )
                    for i, op in enumerate(submit.ops)
                ],
                results=[
                    c.StepMemberResult(
                        m.slot_ref,
                        m.position,
                        0,
                        None,
                        p.MemberStatus.FAULT,
                        sc.FAULT_CODE_SIZE_EXCEEDED,
                    )
                    for m in (submit.step.members if submit.step else ())
                ],
            )
            return lambda: rejected
        batch = submit.step
        if submit.ext:
            self.registry.decode(submit.ext, "operation")
        if batch:
            ex = self.plan["execution"]
            self._sync_execution_scalars(ex)
            modes_raw = ex.get("modes")
            if (
                modes_raw is not self._allowed_modes_src
                or (len(modes_raw) if modes_raw is not None else 0)
                != self._allowed_modes_len
            ):
                self._refresh_allowed_modes(modes_raw)
            shape = batch.shape
            width = batch.verify_width
            if width is not None:
                shape.validate_verify_width(width)
                spec = ex["speculation"]
                split = spec.get("split_draft_verify") if isinstance(spec, dict) else None
                host_max_w = (
                    self._host_verify_max_width()
                    if getattr(self, "_host_verify", False)
                    else (split["max_width"] if split else 0)
                )
                any_host_member = bool(
                    getattr(self, "_host_verify", False)
                    and any(
                        m.action == A.VERIFY
                        and m.chained is None
                        and m.input_source == p.InputSource.TOKENS
                        for m in batch.members
                    )
                )
                shape_limit = host_max_w if any_host_member else (split["max_width"] if split else 0)
                if not split or shape.spec_width > shape_limit or (
                    any_host_member and not any(
                        m.spec_width == shape.spec_width for m in batch.members
                    )
                ) or any(
                    m.action != A.VERIFY
                    or not width - 1 <= m.spec_width <= shape.spec_width
                    or m.spec_width > (
                        host_max_w
                        if (
                            getattr(self, "_host_verify", False)
                            and m.chained is None
                            and m.input_source == p.InputSource.TOKENS
                        )
                        else split["max_width"]
                    )
                    or (
                        split["uniform_width"]
                        and not any_host_member
                        and m.spec_width != shape.spec_width
                    )
                    for m in batch.members
                ):
                    raise ValueError("verify width outside selected speculation envelope")
            rows = 0
            for m in batch.members:
                rows += (
                    m.tokens_len
                    if m.action == A.PREFILL
                    else m.spec_width + (0 if m.action == A.DRAFT else 1)
                )
            strict_cg = self.plan["resources"]["strict_graph_capture"]
            if strict_cg:
                shapes_raw = ex.get("shapes")
                if (
                    shapes_raw is not self._allowed_shapes_src
                    or (len(shapes_raw) if shapes_raw is not None else 0)
                    != self._allowed_shapes_len
                ):
                    self._refresh_allowed_shapes(shapes_raw)
            if (
                shape.mode not in self._allowed_modes
                or shape.member_count != len(batch.members)
                or not 0 < shape.member_count <= self._max_members
                or not rows
                <= shape.token_rows
                <= batch.physical_row_budget
                <= self._max_rows
                or (
                    rows != batch.physical_row_budget
                    and not self._supports_masked_padding
                )
                or (strict_cg and shape not in self._allowed_shapes)
            ):
                raise ValueError("invalid step shape")
            step_ext = (
                self.registry.decode(batch.ext[: batch.step_ext_bytes], "step")
                if batch.step_ext_bytes
                else _EMPTY_EXT
            )
        has_ops = bool(submit.ops or self.pending)
        deferred_ops = getattr(self, "_deferred_retry_ops", None)
        if deferred_ops is not None and deferred_ops[0] == submit.ticket:
            _, statuses, writes, failed, ops_write_count, save_token = deferred_ops
            self._deferred_retry_ops = None
        else:
            self._deferred_retry_ops = None
            statuses = []
            writes = []
            failed = set()
            ops_write_count = 0
            save_token = None
            if has_ops:
                trace = current_step_trace.get()
                ops_start = time.perf_counter_ns()
                self._batching_ops = True
                try:
                    self._prepare_ops_batch(submit.ops)
                    statuses = [None] * len(submit.ops)
                    for i, op in _admission_order(submit.ops):
                        code = 0
                        status = p.OpStatusKind.SKIPPED
                        if op.slot_ref not in failed:
                            try:
                                self._op(op, i, writes)
                                status = p.OpStatusKind.OK
                            except (LookupError, ValueError, struct.error) as e:
                                logger.warning(
                                    "Step operation failed ticket=%d index=%d op=%s slot=%d reason=%s",
                                    submit.ticket, i, type(op).__name__, op.slot_ref.slot, e,
                                )
                                status = p.OpStatusKind.FAILED
                                failed.add(op.slot_ref)
                                code = (
                                    sc.FAULT_CODE_REGION_GENERATION_MISMATCH
                                    if isinstance(e, KeyError)
                                    else sc.FAULT_CODE_SLOT_GENERATION_MISMATCH
                                    if isinstance(e, LookupError)
                                    else sc.FAULT_CODE_INVALID_ARGUMENT
                                )
                        statuses[i] = c.OpStatus(i, op.slot_ref, status, code)
                    if self.pending:
                        self.flush_ops()
                finally:
                    try:
                        self._finish_ops_batch()
                    finally:
                        self._batching_ops = False
                    elapsed = time.perf_counter_ns() - ops_start
                    if trace is not None:
                        trace.metrics["ops_prepare_us"] += elapsed / 1000
                    if elapsed >= 100_000_000:
                        logger.warning(
                            "Slow slot operations ticket=%d count=%d duration_us=%d",
                            submit.ticket, len(submit.ops), elapsed // 1000,
                        )
                self._check_op_schedule(submit.ticket, submit.ops, statuses)
                ops_write_count = len(writes)
                # A Restore can read a shared snapshot without producing a
                # write receipt. Fence every op batch before returning its ACK.
                save_token = self.record_save_ops()
        results = []
        valid = []
        output = ()
        if batch:
            trace = current_step_trace.get()
            if trace is not None:
                member_start = time.perf_counter_ns()
            for m in batch.members:
                try:
                    if failed and m.slot_ref in failed:
                        raise LookupError
                    valid.append((len(results), *self._member(m, batch)))
                    results.append(None)
                except (LookupError, ValueError, struct.error) as e:
                    skipped = m.slot_ref in failed or (
                        type(e) is LookupError
                        and self.slots.get(m.slot_ref.slot) is not None
                        and self.slots.get(m.slot_ref.slot).ref == m.slot_ref
                    )
                    results.append(
                        c.StepMemberResult(
                            m.slot_ref,
                            m.position,
                            0,
                            None,
                            p.MemberStatus.SKIPPED if skipped else p.MemberStatus.FAULT,
                            0
                            if skipped
                            else (
                                sc.FAULT_CODE_SLOT_GENERATION_MISMATCH
                                if type(e) is LookupError
                                else sc.FAULT_CODE_INVALID_ARGUMENT
                            ),
                        )
                    )
            if trace is not None:
                trace.add_elapsed("member_validate_us", member_start)
            if batch.shape.mode in (p.ExecMode.SPEC_DRAFT, p.ExecMode.SPEC_VERIFY):
                self._check_spec_schedule(submit.ticket, batch, valid)
            # Even an entirely rejected optimistic batch can be revalidated
            # after retirement. Its operations have already taken effect.
            if submit.ops and (
                valid or getattr(self, "_draft_require_gpu_verify_cg", False)
            ):
                self._deferred_retry_ops = (
                    submit.ticket, statuses, writes, failed, ops_write_count, save_token
                )
            if valid:
                self._current_build_done = build_done
                self._validated_verify = batch.shape.mode == p.ExecMode.SPEC_VERIFY
                try:
                    output = self.execute_members(batch, step_ext, valid, writes)
                finally:
                    self._current_build_done = True
                    self._validated_verify = False
                # A dependent Draft may need replay after its producer retires.
                if not getattr(self, "_draft_require_gpu_verify_cg", False):
                    self._deferred_retry_ops = None
        step_write_token = (
            self.record_save_ops() if len(writes) > ops_write_count else None
        )
        retire_token = (
            self.record_save_ops()
            if (
                save_token is None
                and step_write_token is None
                and (has_ops or (not valid and batch is None))
            )
            else None
        )

        def finish():
            retire_local = None if build_done else getattr(output, "retire_local", None)
            if retire_local is not None:
                retire_local(submit.ticket)
            elif valid:
                for (i, m, st, _), result in zip(valid, output, strict=True):
                    if result.slot_ref != st.ref:
                        raise RuntimeError("invalid runner output")
                    commit_member(
                        submit.ticket, m, st, result.status == p.MemberStatus.OK,
                        result.tokens, result.scores,
                    )
                    results[i] = result
            if len(writes) > ops_write_count:
                self.sync_save_ops(step_write_token)
            elif save_token is not None or ops_write_count > 0:
                self.sync_save_ops(save_token)
            elif has_ops or (not valid and batch is None):
                self.sync_save_ops(retire_token)
            if not build_done:
                return None
            feedback = getattr(output, "result_extensions", None)
            done_ext = feedback(results) if feedback is not None else b""
            if writes:
                writes.sort(
                    key=lambda x: (
                        x.op_index,
                        x.slot_ref.slot,
                        x.slot_ref.generation,
                        x.target_index,
                        x.kind,
                    )
                )
            return c.StepDone(
                submit.ticket,
                op_statuses=statuses,
                writes=writes,
                results=results,
                ext=done_ext,
            )

        return finish

    def _check_op_schedule(self, ticket, ops, statuses):
        """Agree on slot bindings before a conditional model launch."""

    def _check_spec_schedule(self, ticket, batch, valid):
        """Allow TP backends to check the launch set, including empty batches."""

    def _prepare_ops_batch(self, ops):
        pass

    def _finish_ops_batch(self):
        pass

    def retire(self):
        pass

    def has_pending_step(self) -> bool:
        return False

    def is_pending_step_ready(self) -> bool:
        return True

    def pending_step_event(self):
        return None

    def submit_pipelined_steps_raw(self, raw, *, tracer=None):
        return self.run_batches_raw_pipelined(raw, tracer=tracer)

    def submit_pipelined_steps_raw_no_encode(self, raw):
        return self.run_batches_raw_pipelined_no_encode(raw)

    def poll_pipelined_step_raw(self, *, tracer=None):
        return []

    def drain_pipelined_step_raw(self, *, tracer=None):
        return []

    def drain_pipelined_step_raw_no_encode(self):
        return None
