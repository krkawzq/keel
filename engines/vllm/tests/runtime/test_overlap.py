# SPDX-License-Identifier: Apache-2.0
"""Persistent draft and prefill pipelines with two outstanding steps."""

from __future__ import annotations

import asyncio
import socket
import struct
import threading
import time
from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.keel.helpers.overlap import (
    _tiny_cfg,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    eventfd_create,
)
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    PendingStepHandle,
)
from vllm.keel.models.deepseek_v41.engram import KeelEngramController
from vllm.keel.models.deepseek_v41.kernel_types import MemberResult
from vllm.keel.models.deepseek_v41.step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_LAST_SAMPLED,
    StaticGraphStepBuffers,
)
from vllm.keel.runtime.coordinator import (
    EngineCoordinator,
    SlaveConn,
    _can_prefill_pipe_overlap,
    _peek_prefill_pipeline_info,
)
from vllm.keel.runtime.engine_base import AttachedKvPool
from vllm.keel.runtime.extensions import CONSTRAINT_COMPILE
from vllm.keel.runtime.tp_worker import TpEngineProxy, _TpSwmrChannel


def _wire_member(**kw) -> c.StepMember:
    kw.setdefault("tokens_offset", 0)
    kw.setdefault("tokens_len", 0)
    kw.setdefault("chained", None)
    kw.setdefault("ext_offset", 0)
    kw.setdefault("ext_len", 0)
    return c.StepMember(**kw)


def _wire_batch(**kw) -> c.StepBatch:
    kw.setdefault("tokens", [])
    kw.setdefault("step_ext_bytes", 0)
    kw.setdefault("ext", b"")
    return c.StepBatch(**kw)


def _make_prefill_submit(
    ticket: int,
    slot: int,
    *,
    pos: int = 0,
    tokens: list[int] | None = None,
    sample: bool = True,
    mode: p.ExecMode = p.ExecMode.PREFILL,
    ops: list | None = None,
    step_ext: bytes = b"",
    gen: int = 1,
) -> bytes:
    ref = c.SlotRef(slot, gen)
    toks = tokens if tokens is not None else [1, 2, 3, 4]
    flags = p.MEMBER_FLAG_SAMPLE if sample else 0
    return c.encode_step_submit(
        c.StepSubmit(
            ticket=ticket,
            ops=ops if ops is not None else [],
            step=_wire_batch(
                shape=p.StepShape(mode, 1, len(toks), 0, 0, 0),
                verify_width=None,
                physical_row_budget=len(toks),
                members=[
                    _wire_member(
                        slot_ref=ref,
                        action=p.StepAction.PREFILL,
                        input_source=p.InputSource.TOKENS,
                        spec_width=0,
                        position=pos,
                        protected_prefix_end=0,
                        flags=flags,
                        max_output=1 if sample else 0,
                        tokens_offset=0,
                        tokens_len=len(toks),
                    )
                ],
                tokens=toks,
                ext=step_ext,
                step_ext_bytes=len(step_ext),
            ),
        )
    )


def _make_draft_submit(
    ticket: int,
    slot: int,
    *,
    producer_ticket: int,
    pos: int,
    width: int = 3,
    dependent_pos: bool = True,
    gen: int = 1,
) -> bytes:
    ref = c.SlotRef(slot, gen)
    return c.encode_step_submit(
        c.StepSubmit(
            ticket=ticket,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, width, 0, width, 0),
                verify_width=None,
                physical_row_budget=width,
                members=[
                    _wire_member(
                        slot_ref=ref,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=width,
                        position=pos,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_DEPENDENT_POS if dependent_pos else 0,
                        max_output=width,
                        tokens_offset=0,
                        tokens_len=0,
                        chained=c.ChainedInput(
                            producer_slot_ref=ref,
                            producer_ticket=producer_ticket,
                            result_kind=p.ChainResultKind.LAST_SAMPLED,
                        ),
                    )
                ],
            ),
        )
    )


def _make_verify_submit(
    ticket: int,
    slot: int,
    *,
    draft_ticket: int,
    pos: int,
    width: int = 3,
    gen: int = 1,
) -> bytes:
    ref = c.SlotRef(slot, gen)
    return c.encode_step_submit(
        c.StepSubmit(
            ticket=ticket,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, width + 1, 0, width, 0),
                verify_width=None,
                physical_row_budget=width + 1,
                members=[
                    _wire_member(
                        slot_ref=ref,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.CHAINED,
                        spec_width=width,
                        position=pos,
                        protected_prefix_end=0,
                        flags=0,
                        max_output=width + 1,
                        tokens_offset=0,
                        tokens_len=0,
                        chained=c.ChainedInput(
                            producer_slot_ref=ref,
                            producer_ticket=draft_ticket,
                            result_kind=p.ChainResultKind.DRAFT_PROPOSAL,
                        ),
                    )
                ],
            ),
        )
    )


def _setup_dry_engine_for_pipeline(
    cfg: DeepSeekV41Config, engine_cls=DeepSeekV41KeelEngine
) -> DeepSeekV41KeelEngine:
    eng = engine_cls(
        config=cfg,
        max_seqs=8,
        max_batch_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=True,
        device="cpu",
    )
    eng.load_weights()
    offer = eng.offer([1] * 16)
    keys = ("identity", "roles", "generation", "aux", "limits")
    plan = {k: offer[k] for k in keys}
    plan["extensions"] = list(offer["extensions"])
    for key in ("execution", "cache", "backing", "movement"):
        plan[key] = offer[key + "_options"][0]
    plan["resources"] = dict(
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
        requires_kv_preservation=False,
        reserved_private_peak_bytes=0,
    )
    eng.select(plan)
    n_pages = 64
    for kind in eng.kinds[:2]:
        i = kind["id"]
        row = kind["ranks"][0]
        binding = p.RegionBinding(
            i,
            1,
            i,
            0,
            0,
            i,
            p.Coverage.EVERY_PAGE,
            row["part_ids"],
            row["dtype"],
            row["packing"],
            n_pages,
            n_pages * row["slot_bytes"],
            0,
            [
                p.PartPlacement(n_pages * x["offset"], x["len"], x["len"])
                for x in row["parts"]
            ],
            p.AccessRights(True, True),
            4,
            p.RegionHandleKind.SHARED_HOST_MEMFD,
            p.RegionBacking("host_shared"),
        )
        eng._attached_pools[i] = AttachedKvPool(binding, ExitStack())
    eng.set_output_limit(1 << 20)
    return eng


def _map_ops(ref: c.SlotRef, pages: list[int]) -> list[c.MapPagesOp]:
    return [
        c.MapPagesOp(
            ref,
            k,
            k,
            1,
            0,
            p.AccessRights(True, True),
            p.StorageMode.FIXED_PAGES,
            pages,
        )
        for k in range(2)
    ]


# ---------------------------------------------------------------------------
# Persistent Cross-Call Depth-2 Pipeline
# ---------------------------------------------------------------------------


def test_tail_mapping_check_preserves_holes_and_read_only_remaps():
    from vllm.keel.runtime.slot_table import PageMappings

    pages = PageMappings()
    op = _map_ops(c.SlotRef(0, 1), [11, 12])[0]
    pages.map_pages(op)
    pages.map_pages(replace(op, first_page=3))
    pages.check_access(op.kind, 3, 5, 3)
    with pytest.raises(KeyError):
        pages.check_access(op.kind, 1, 4, 1)
    pages.map_pages(replace(op, first_page=3, access=p.AccessRights(True, False)))
    pages.check_access(op.kind, 3, 5, 5)
    with pytest.raises(ValueError, match="protected"):
        pages.check_access(op.kind, 3, 5, 4)


@pytest.mark.parametrize("bad", [False, True])
def test_chunked_prefill_validates_entire_token_span(bad):
    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    ref = c.SlotRef(0, 1)
    try:
        acquire = c.AcquireOp(
            ref, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
            c.GenerationSpec(16, 0, 8, 0.0, 1.0, -1),
        )
        raw = _make_prefill_submit(
            1, 0, tokens=[1] * 15 + [256 if bad else 255],
            ops=[acquire, *_map_ops(ref, [0, 1, 2, 3])],
            mode=p.ExecMode.CHUNKED_PREFILL,
        )
        done = engine.run_batch(c.decode_step_submit(raw))
        assert done.results[0].status == (
            p.MemberStatus.FAULT if bad else p.MemberStatus.OK
        )
        assert engine.slots.require(ref).position == (0 if bad else 16)
    finally:
        engine.shutdown()


def test_flat_page_collection_preserves_gaps_and_page_zero():
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    try:
        state = SlotState(0, SamplingParams(), 16, ref=c.SlotRef(0, 1))
        engine.slots.install(state)
        for kind in (0, 1):
            engine.slots.set_page_table(0, kind, kind, 0, [3])
            engine.slots.set_page_table(0, kind, kind, 2, [0, 7])
        assert engine._collect_page_tables([0, 1]) == {
            (0, 0): [3, 0, 0, 7], (0, 1): [3, 0, 0, 7]
        }
    finally:
        engine.shutdown()


def test_rw_watermark_cannot_bypass_span_or_protected_remaps():
    from vllm.keel.runtime.slot_table import PageMappings

    op = _map_ops(c.SlotRef(0, 1), [5, 6])[0]
    pages = PageMappings()
    pages.map_pages(op)
    pages.map_pages(replace(op, first_page=2))
    pages.check_access(op.kind, 0, 4, 0)
    saved = pages.prefix(3)
    pages.map_pages(replace(
        op, first_page=1, pages=[], spans=[c.SpanEntry(0, 32, 8)],
        storage_mode=p.StorageMode.BYTE_ARENA_SPANS,
    ))
    with pytest.raises(ValueError, match="protected"):
        pages.check_access(op.kind, 0, 4, 0)
    saved.check_access(op.kind, 0, 3, 0)
    with pytest.raises(KeyError):
        saved.check_access(op.kind, 0, 4, 0)
    saved.map_pages(replace(op, access=p.AccessRights(True, False)))
    with pytest.raises(ValueError, match="protected"):
        saved.check_access(op.kind, 0, 3, 0)


def test_draft_preparation_reuses_only_validated_static_columns():
    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBucket,
        StepMember,
    )
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    engine.cuda_graph_runner.register_buckets(
        [StepBucket(p.ExecMode.SPEC_DRAFT, [2], [])]
    )
    state = SlotState(
        0, SamplingParams(temperature=0.5), 32, ref=c.SlotRef(0, 1),
        control_gate_spec=ControlGateSpec(0, (8,), (0, 1), ((0, 0, 1),)),
    )
    engine.slots.install(state)
    submit = c.decode_step_submit(_make_draft_submit(3, 0, producer_ticket=2, pos=0))
    plan = engine._prepare_draft_successor(submit)
    assert plan.bucket == 2 and plan.widths == [3] and plan.draft_temperatures == [0.5]
    state.position = 7
    state.last_sampled_token = 8
    state.record_generated_token(8)
    member = StepMember(0, InputSource.USE_LAST_SAMPLED, 3, 7, 0, 0, 0)
    assert plan.matches([(0, member, state, 8)])
    assert plan.states[0].dynamic_banned_tokens() == (8,)
    assert plan.states[0].position == 7 and plan.states[0].last_sampled_token == 8
    assert not plan.matches([])
    state.finished = True
    assert not plan.matches([(0, member, state, 8)])
    state.finished = False
    state.ref = c.SlotRef(0, 2)
    assert not plan.matches([(0, member, state, 8)])
    state.ref = c.SlotRef(0, 1)
    state.draft_greedy = True
    assert not plan.matches([(0, member, state, 8)])
    replacement = SlotState(0, state.sampling, 32, ref=c.SlotRef(0, 2))
    engine.slots.install(replacement)
    assert not plan.matches([(0, member, replacement, 8)])
    assert engine._prepare_draft_successor(submit) is None


def test_verify_receipt_owns_tokens_and_scores_before_next_draft():
    from vllm.keel.models.deepseek_v41.kernel_types import TokenLogprob
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    state = SlotState(0, SamplingParams(), 32, ref=c.SlotRef(0, 1))
    submit = c.decode_step_submit(_make_verify_submit(3, 0, draft_ticket=2, pos=4))
    member = submit.step.members[0]
    state.draft_tokens[:] = [10, 21]
    top = [(10, -0.5)]
    out = MemberResult(
        0, 6, accepted_drafts=1, tokens=state.draft_tokens,
        scores=[TokenLogprob(-0.5, top), TokenLogprob(-1.0)],
    )
    results = list(engine._finish_members([(0, member, state, None)], [out]))
    state.draft_tokens[:] = [50, 51, 52]
    state.ref = c.SlotRef(0, 2)
    top.clear()
    done = c.decode_step_done(c.encode_step_done(c.StepDone(3, results=results)))
    assert done.results[0].slot_ref == member.slot_ref
    assert done.results[0].tokens == [10, 21]
    assert done.results[0].scores[0].top_scores == [(10, -0.5)]


def test_banned_rows_follow_generation_and_gate_overflow_on_bucket_reuse():
    from vllm.keel.models.deepseek_v41.sampling import BannedTokenBuffer
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    buf = BannedTokenBuffer(2, 4, torch.device("cpu"), vocab_begin=32, local_width=32)
    state = SlotState(
        0, SamplingParams(), 32, ref=c.SlotRef(0, 1), banned_tokens=(1, 37),
        control_gate_spec=ControlGateSpec(
            0, (2, 3, 4, 5, 38, 39), (31, 47), ((0, 5, 1),)
        ),
    )
    buf.populate([state])
    assert buf.ids[0].tolist() == [37, 38, -1, -1]
    state.record_generated_token(39)
    other = SlotState(1, SamplingParams(), 32, banned_tokens=(41,))
    buf.populate([other, state])
    assert buf.ids.tolist() == [[41, -1, -1, -1], [37, 39, -1, -1]]
    replacement = SlotState(
        0, SamplingParams(), 32, ref=c.SlotRef(0, 2), banned_tokens=(1,)
    )
    buf.populate([replacement])
    assert buf.ids.eq(-1).all() and buf.active_count_dev.item() == 0


def test_draft_controls_rebind_gate_and_clear_unused_rows():
    from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    draft = MtpDraftExecutor(engine.cfg, engine.workspace, None, engine.meta_builder)
    draft.followerless_shared_grammar = True
    state = SlotState(
        0, SamplingParams(), 32,
        control_gate_spec=ControlGateSpec(0, (8, 9), (1, 2), ((0, 1, 1),)),
    )
    plain = SlotState(1, SamplingParams(), 32)
    bans, forced = draft._draft_controls([plain, state], [2, 2], 2)
    assert bans.tolist() == [[-1] * 4, [8, -1, -1, -1]]
    state.record_generated_token(9)
    updated, _ = draft._draft_controls([state], [2], 2)
    assert updated.data_ptr() == bans.data_ptr()
    assert bans.tolist() == [[9, -1, -1, -1], [-1] * 4]
    draft._draft_controls([plain], [1], 2)
    assert bans.eq(-1).all() and forced.eq(-1).all()
    with pytest.raises(ValueError, match="control geometry"):
        draft._draft_controls([plain, state], [1, 1], 1)
    assert bans.eq(-1).all() and forced.eq(-1).all()


def test_engram_shadow_tracks_committed_window_across_block_lengths():
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    ws = DeepSeekV41Workspace(
        _tiny_cfg(), max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    history = [-1] * 3
    for block in ([1], [2, 3], [4, 5, 6], [7, 8, 9, 10], [11, 12]):
        ws.update_engram_lookback(0, block)
        history.extend(block)
        assert ws.engram_lookback.tolist() == [history[-3:], [-1] * 3]


@pytest.mark.parametrize("dependent", [True, False])
def test_persistent_cross_call_spec_depth2_overlap(monkeypatch, dependent):
    """Both launch orders preserve ticket order across coordinator ticks."""
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.engine.has_native_filtered_sampling",
        lambda: True,
    )
    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg)
    eng.device = torch.device("cuda:0")
    eng.dry_run = False
    eng.workspace.slots_have_identical_mla_idx = lambda _slots: True

    ref0 = c.SlotRef(0, 1)
    # Acquire slot 0 and run initial prefill synchronously (dry_run temporarily True).
    eng.dry_run = True
    eng.device = torch.device("cpu")
    acq = c.AcquireOp(
        ref0,
        1,
        c.AttemptId(1, 1, 1, 1, 1),
        p.ExecutionRole.GENERATE,
        0,
        c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
    )
    pf_done = eng.run_batch(
        c.decode_step_submit(
            _make_prefill_submit(
                1, 0, pos=0, tokens=[5, 6, 7, 8], ops=[acq, *_map_ops(ref0, [0, 1, 2, 3])]
            )
        )
    )
    assert pf_done.results[0].status == p.MemberStatus.OK
    eng._slot_gpu_last_sampled[0] = True

    eng.device = torch.device("cuda:0")
    eng.dry_run = False

    events_log: list[str] = []

    class FakeEvent:
        def __init__(self, ready: bool = False):
            self.ready = ready
            self.waits = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.waits += 1
            self.ready = True

    ev_by_tag: dict[str, FakeEvent] = {}
    step_seq = [0]

    def fake_submit_step_async(step):
        step_seq[0] += 1
        idx = step_seq[0]
        m = step.members[0]
        st = eng.slots.get(m.slot)
        assert st is not None
        if step.mode == p.ExecMode.SPEC_DRAFT:
            tag = f"draft_{idx}"
            ev = FakeEvent(ready=False)
            ev_by_tag[tag] = ev
            events_log.append(f"launch:{tag}")
            eng._last_async_draft_count = len(step.members)
            eng._slot_gpu_draft_valid[m.slot] = True

            def _fin():
                events_log.append(f"finalize:{tag}")
                eng._overlapped_draft_slots.discard(m.slot)
                st.draft_tokens = [10, 11, 12]
                return [
                    MemberResult(
                        slot=m.slot,
                        committed_pos=st.position,
                        tokens=[10, 11, 12],
                    )
                ]

            h = PendingStepHandle(
                step=step,
                active_slots=frozenset([m.slot]),
                d2h_event=ev,
                finalize=_fin,
            )
            eng._last_pending_handle = h
            return h

        if step.mode == p.ExecMode.SPEC_VERIFY:
            tag = f"verify_{idx}"
            ev = FakeEvent(ready=False)
            ev_by_tag[tag] = ev
            events_log.append(f"launch:{tag}")
            eng._last_async_verify_count = len(step.members)

            def _fin():
                events_log.append(f"finalize:{tag}")
                st.position += 2
                st.generated += 2
                st.last_sampled_token = 21
                eng._slot_gpu_last_sampled[m.slot] = True
                return [
                    MemberResult(
                        slot=m.slot,
                        committed_pos=st.position,
                        accepted_drafts=1,
                        tokens=[10, 21],
                    )
                ]

            h = PendingStepHandle(
                step=step,
                active_slots=frozenset([m.slot]),
                d2h_event=ev,
                finalize=_fin,
            )
            eng._last_pending_handle = h
            return h
        raise AssertionError(f"unexpected mode {step.mode}")

    eng.submit_step_async = fake_submit_step_async

    # Drive via EngineCoordinator across separate ticks.
    cmd_q: deque[tuple[int, int, bytes]] = deque()
    emitted_dones: list[c.StepDone] = []

    class FakeReader:
        def try_pop_many_raw(self, n: int):
            out = []
            while cmd_q and len(out) < n:
                out.append(cmd_q.popleft())
            return out

        def has_data(self) -> bool:
            return bool(cmd_q)

    class FakeWriter:
        max_payload = 1 << 20

        def try_push(self, tag, flags, data):
            if tag == sc.RING_TAG_STEP_DONE:
                emitted_dones.append(c.decode_step_done(data))
            return True

    coord = EngineCoordinator.__new__(EngineCoordinator)
    coord.conn = SimpleNamespace(_cmd_reader=FakeReader(), _evt_writer=FakeWriter())
    coord.plan = dict(eng.plan, limits=dict(eng.plan["limits"], max_aux_tasks=4))
    coord.engine = eng
    coord.request = False
    coord.prefill_depth2 = True
    coord.depth = 4
    coord.pending = deque()
    coord.pending_bytes = 0
    coord._deferred_records = deque()
    coord.tasks = {}
    coord._async_aux = {}
    coord._pending_tp_aux = {}
    coord._loop = None
    coord._wake = None
    coord.cancelled = set()
    coord.last_ticket = 1
    coord.serve_oldest_aux = False
    coord.close_rpc = None

    # Tick 1: Rust sends Draft(0) + Verify(0).
    raw_d0 = _make_draft_submit(2, 0, producer_ticket=1, pos=4, dependent_pos=False)
    raw_v0 = _make_verify_submit(3, 0, draft_ticket=2, pos=4)
    cmd_q.append((sc.RING_TAG_STEP_SUBMIT, 0, raw_d0))
    cmd_q.append((sc.RING_TAG_STEP_SUBMIT, 0, raw_v0))
    coord._data()

    # StepDone(Draft(0)) MUST be emitted immediately while Verify(0) stays alive on GPU!
    assert [d.ticket for d in emitted_dones] == [2]
    assert eng.has_pending_step()
    assert not eng.is_pending_step_ready()
    assert events_log == ["launch:draft_1", "launch:verify_2", "finalize:draft_1"]

    # Tick 2: Rust receives StepDone(2) and submits Draft(1) while Verify(0) is still running!
    raw_d1 = _make_draft_submit(
        4, 0, producer_ticket=3, pos=4 if dependent else 6, dependent_pos=dependent
    )
    cmd_q.append((sc.RING_TAG_STEP_SUBMIT, 0, raw_d1))
    coord._data()

    assert [d.ticket for d in emitted_dones] == [2, 3]
    assert emitted_dones[-1].results[0].tokens == [10, 21]
    assert emitted_dones[-1].results[0].committed_pos == 6
    assert eng.has_pending_step()
    order = ["launch:draft_3", "finalize:verify_2"]
    assert events_log[3:] == (order if dependent else order[::-1])
    assert eng._last_zero_sync_overlaps == 1 + int(dependent)

    # Tick 3 (idle): Draft(1) not ready yet -> poll does nothing.
    coord._data()
    assert [d.ticket for d in emitted_dones] == [2, 3]
    assert eng.has_pending_step()

    # Tick 4 (idle completion): Draft(1) GPU event becomes ready -> retired promptly!
    ev_by_tag["draft_3"].ready = True
    coord._data()
    assert [d.ticket for d in emitted_dones] == [2, 3, 4]
    assert not eng.has_pending_step()
    assert emitted_dones[-1].results[0].committed_pos == 6
    assert ev_by_tag["draft_1"].waits == 1
    assert ev_by_tag["draft_3"].waits == 0

    eng.device = torch.device("cpu")
    eng.dry_run = True
    eng.shutdown()


def test_tp_swmr_dual_slot_ping_pong():
    """Verify _TpSwmrChannel 2-slot ping-pong allows seq=1 and seq=2 concurrently without clobber."""
    from vllm.keel.ipc.shm_ring import get_fast_ipc

    fast = get_fast_ipc()
    if fast is None:
        pytest.skip("_fast_ipc unavailable")

    ch, fd = _TpSwmrChannel.create(tp_size=2, req_cap=64 << 10, rep_cap=64 << 10)
    try:
        assert ch.req_slot_stride >= (64 << 10)
        assert ch.rep_slot_stride >= (64 << 10)
        worker_ch = _TpSwmrChannel.attach(fd, expected_tp_size=2, close_fd=True)
        try:
            payload1 = b"A" * 4096
            payload2 = b"B" * 3072
            # Publish seq=1 (slot 1) AND seq=2 (slot 0) before worker reads either!
            fast.tp_shm_publish_req(ch.base_addr, 1, 3, 0b11, payload1)
            fast.tp_shm_publish_req(ch.base_addr, 2, 3, 0b11, payload2)

            # Worker MUST receive seq=1 first from slot 1, intact!
            item1 = fast.tp_shm_wait_req(worker_ch.base_addr, 0, 100, 1000)
            assert item1 == (1, 3, 0b11, len(payload1))
            with worker_ch.req_bytes_view(len(payload1), seq=1) as v1:
                assert bytes(v1) == payload1

            # Then worker receives seq=2 from slot 0, intact!
            item2 = fast.tp_shm_wait_req(worker_ch.base_addr, 1, 100, 1000)
            assert item2 == (2, 3, 0b11, len(payload2))
            with worker_ch.req_bytes_view(len(payload2), seq=2) as v2:
                assert bytes(v2) == payload2

            # Both ranks publish done for seq=1 then seq=2 without clobbering slot 1 reply!
            fast.tp_shm_publish_done(worker_ch.base_addr, 0, 1, 1, b"reply-one")
            fast.tp_shm_publish_done(worker_ch.base_addr, 1, 1, 0, b"")
            fast.tp_shm_publish_done(worker_ch.base_addr, 0, 2, 1, b"reply-two")
            fast.tp_shm_publish_done(worker_ch.base_addr, 1, 2, 0, b"")

            res1 = fast.tp_shm_wait_all_done(ch.base_addr, 2, 1, 100, 1000, True, 0)
            res2 = fast.tp_shm_wait_all_done(ch.base_addr, 2, 2, 100, 1000, True, 0)
            assert res1 == (0, b"reply-one")
            assert res2 == (0, b"reply-two")
        finally:
            worker_ch.close()
    finally:
        ch.close()


# ---------------------------------------------------------------------------
# Unlock prefill_depth2 (Acquire/Release/Save, Engram, Same-Slot Chunked)
# ---------------------------------------------------------------------------


def test_prefill_overlap_requires_local_permission_for_selected_schema():
    from vllm.keel.runtime.extensions import Registry, StepExtension, descriptor

    schema = descriptor("vendor.example.context", "step", 8, "read-only")
    safe = StepExtension(schema, pipelined_safe=True)
    record = struct.pack("<HHIQ", 1, 1, 8, 42)
    raw = _make_prefill_submit(1, 0, step_ext=record)
    registry = Registry([schema], step_extensions=(safe,))
    assert _peek_prefill_pipeline_info(raw, registry) is not None
    assert _peek_prefill_pipeline_info(raw, Registry([schema])) is None
    other = descriptor("vendor.example.context", "step", 8, "mutable")
    mismatch = Registry([other], step_extensions=(safe,))
    assert _peek_prefill_pipeline_info(raw, mismatch) is None
    assert not registry.prefill_safe(record * 2)
    assert not registry.prefill_safe(record + struct.pack("<HHI", 2, 0, 0))


def test_prefill_depth2_unlock_rules_and_same_slot_chunked():
    """Verify coordinator & engine allow disjoint Acquire/Release/Save, Engram step_ext,
    and same-slot non-sampling ChunkedPrefill overlap (16K = 8K + 8K)."""
    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg)

    # 1. Coordinator peek & overlap checks.
    acq0 = c.AcquireOp(
        c.SlotRef(0, 1),
        1,
        c.AttemptId(1, 1, 1, 1, 1),
        p.ExecutionRole.GENERATE,
        0,
        c.GenerationSpec(8, 0, 16, 0.0, 1.0, -1),
    )
    rel2 = c.ReleaseOp(c.SlotRef(2, 1))
    map0 = c.MapPagesOp(
        c.SlotRef(0, 1),
        0,
        0,
        1,
        0,
        p.AccessRights(True, True),
        p.StorageMode.FIXED_PAGES,
        [0],
    )
    engram_id = eng.registry.ids[("step", "vendor.deepseek_v41.engram")]
    engram_body = struct.pack("<8I4Q", 0, 1, 1, 2, 2, 16, 4, 0, 0, 256, 256, 4)
    # Wire extension record: (schema_id: u16, flags: u16 (1=required), len: u32) + body
    engram_ext = struct.pack("<HHI", engram_id, 1, len(engram_body)) + engram_body

    raw_chunk0 = _make_prefill_submit(
        1,
        0,
        pos=0,
        tokens=[1, 2, 3, 4],
        sample=False,
        mode=p.ExecMode.CHUNKED_PREFILL,
        ops=[acq0, map0],
        step_ext=engram_ext,
    )
    raw_chunk1 = _make_prefill_submit(
        2,
        0,
        pos=4,
        tokens=[5, 6, 7, 8],
        sample=True,
        mode=p.ExecMode.CHUNKED_PREFILL,
        ops=[map0],
        step_ext=engram_ext,
    )
    raw_disjoint_rel = _make_prefill_submit(
        3,
        1,
        pos=0,
        tokens=[9, 10, 11, 12],
        sample=True,
        mode=p.ExecMode.PREFILL,
        ops=[rel2],
    )
    raw_conflict_rel = _make_prefill_submit(
        4,
        1,
        pos=0,
        tokens=[9, 10, 11, 12],
        sample=True,
        mode=p.ExecMode.PREFILL,
        ops=[c.ReleaseOp(c.SlotRef(0, 1))],
    )

    info0 = _peek_prefill_pipeline_info(raw_chunk0, registry=eng.registry)
    info1 = _peek_prefill_pipeline_info(raw_chunk1, registry=eng.registry)
    info_rel = _peek_prefill_pipeline_info(raw_disjoint_rel, registry=eng.registry)
    info_conflict = _peek_prefill_pipeline_info(raw_conflict_rel, registry=eng.registry)
    assert info0 is not None and info1 is not None and info_rel is not None
    # Non-sampling chunk 0 -> chunk 1 on SAME slot 0 MUST overlap!
    assert _can_prefill_pipe_overlap(info0, info1)
    # Sampling chunk 1 -> another step on SAME slot 0 MUST NOT overlap!
    assert not _can_prefill_pipe_overlap(info1, info1)
    # Disjoint ReleaseOp(slot=2) + PREFILL(slot=1) overlaps with chunk 0 (slot=0)!
    assert _can_prefill_pipe_overlap(info0, info_rel)
    # ReleaseOp(slot=0) conflicts with chunk 0 (slot=0)!
    assert not _can_prefill_pipe_overlap(info0, info_conflict)

    # 2. Engine same-slot ChunkedPrefill (Chunk 0 non-sampling -> Chunk 1 sampling)
    #    overlaps with pre-advanced st.position and retires in chronological order.
    eng.device = torch.device("cuda:0")
    eng.dry_run = False
    order: list[str] = []

    def fake_submit_chunk(step):
        m = step.members[0]
        st = eng.slots.get(m.slot)
        assert st is not None
        tag = f"pos{m.position}_sample{int(bool(m.flags & p.MEMBER_FLAG_SAMPLE))}"
        order.append(f"launch:{tag}")

        def _fin():
            order.append(f"fin:{tag}")
            st.position = m.position + m.tokens_len
            toks = [42] if (m.flags & p.MEMBER_FLAG_SAMPLE) else []
            if toks:
                st.last_sampled_token = 42
                st.generated += 1
            return [
                MemberResult(
                    slot=m.slot,
                    committed_pos=st.position,
                    tokens=toks,
                )
            ]

        h = PendingStepHandle(
            step=step,
            active_slots=frozenset([m.slot]),
            d2h_event=None,
            finalize=_fin,
        )
        eng._pending_prefills.append(h)
        eng._last_pending_handle = h
        return h

    eng.submit_step_async = fake_submit_chunk
    # No Engram buffer attached in this mock, strip step_ext for execution test.
    rc0 = _make_prefill_submit(
        10,
        0,
        pos=0,
        tokens=[1, 2, 3, 4],
        sample=False,
        mode=p.ExecMode.CHUNKED_PREFILL,
        ops=[acq0, *_map_ops(c.SlotRef(0, 1), [0, 1, 2, 3])],
    )
    rc1 = _make_prefill_submit(
        11,
        0,
        pos=4,
        tokens=[5, 6, 7, 8],
        sample=True,
        mode=p.ExecMode.CHUNKED_PREFILL,
        ops=[],
    )
    dones = [c.decode_step_done(b) for b in eng.run_batches_raw_pipelined([rc0, rc1])]
    assert order == [
        "launch:pos0_sample0",
        "launch:pos4_sample1",
        "fin:pos0_sample0",
        "fin:pos4_sample1",
    ]
    assert eng._last_zero_sync_overlaps == 1
    assert dones[0].results[0].committed_pos == 4
    assert dones[1].results[0].committed_pos == 8
    assert dones[1].results[0].tokens == [42]

    eng.device = torch.device("cpu")
    eng.dry_run = True
    eng.shutdown()


def test_engram_dual_buffer_ping_pong():
    """Verify KeelEngramController toggles ping-pong staging lanes on consecutive steps."""
    ctrl = KeelEngramController(
        _tiny_cfg(),
        None,
        device=torch.device("cpu"),
        max_batch_tokens=64,
    )
    lane0 = ctrl._h2d_buf_lane
    ctrl.begin_step_h2d(None, None)
    lane1 = ctrl._h2d_buf_lane
    assert lane1 == (lane0 ^ 1)
    buf_a = ctrl._ensure_packed_buf("_h2d_packed_dev", 1024)
    ctrl.begin_step_h2d(None, None)
    lane2 = ctrl._h2d_buf_lane
    assert lane2 == lane0
    buf_b = ctrl._ensure_packed_buf("_h2d_packed_dev", 1024)
    # Distinct backing storage for lane 0 vs lane 1!
    assert buf_a.data_ptr() != buf_b.data_ptr()


# ---------------------------------------------------------------------------
# & CUDA Kernel Tests (-1 OOB Guard & GATHER_FLAG_DEPENDENT_POS)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_advance_swa_ranges_negative_token_guard_cuda():
    """Empty support preserves the previous valid token, RNG and SWA cursor."""
    cfg = _tiny_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=8,
        max_batch_tokens=64,
        enable_draft=True,
        dry_run=True,
        device="cuda:0",
    )
    eng.load_weights()
    ws = eng.workspace
    assert ws is not None
    # Seed initial valid bounds.
    ws.swa_early_valid_begin[0] = 0
    ws.swa_early_valid_end[0] = 10
    ws.swa_draft_valid_begin[0] = 0
    ws.swa_draft_valid_end[0] = 10
    ws.swa_early_valid_begin[1] = 0
    ws.swa_early_valid_end[1] = 20
    ws.swa_draft_valid_begin[1] = 0
    ws.swa_draft_valid_end[1] = 20
    ws.last_sampled_tokens[0] = 99
    ws.last_sampled_tokens[1] = 99

    req_slots = torch.tensor([0, 1], dtype=torch.int32, device="cuda:0")
    first_pos = torch.tensor([10, 20], dtype=torch.int32, device="cuda:0")
    new_ends = torch.tensor([13, 23], dtype=torch.int32, device="cuda:0")
    accepted = torch.tensor([2, 2], dtype=torch.int32, device="cuda:0")
    last_toks = torch.tensor([-1, 77], dtype=torch.int32, device="cuda:0")
    ws.rng_counter[:2].fill_(7)

    ws.advance_swa_ranges_batch(
        req_slots,
        first_pos,
        new_ends,
        groups=("early", "late", "draft"),
        accepted_counts=accepted,
        last_tokens_src=last_toks,
        rng_counter_src=torch.full_like(accepted, 8, dtype=torch.int64),
    )
    torch.cuda.synchronize()

    assert int(ws.last_sampled_tokens[0].item()) == 99
    assert ws.rng_counter[:2].tolist() == [7, 8]
    assert int(ws.swa_early_valid_end[0].item()) == 10
    assert int(ws.swa_draft_valid_end[0].item()) == 10
    # Slot 1 had valid tok = 77: both last_sampled_tokens and SWA ends advance!
    assert int(ws.last_sampled_tokens[1].item()) == 77
    assert int(ws.swa_early_valid_end[1].item()) == 23
    assert int(ws.swa_draft_valid_end[1].item()) == 23
    eng.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_and_h1_gather_clamp_and_dependent_pos_cg_cuda():
    """Verify gather_step_workspace_state:
    1. Clamps negative and >= vocab_size tokens into [0, vocab_size - 1].
    2. GATHER_FLAG_DEPENDENT_POS matches _resolve_dependent_mtp_positions bit-for-bit
       inside a captured CUDA Graph with 0 eager PyTorch ops on replay."""
    cfg = _tiny_cfg(vocab_size=128)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=8,
        max_batch_tokens=64,
        enable_draft=True,
        dry_run=True,
        device="cuda:0",
    )
    eng.load_weights()
    ws = eng.workspace
    assert ws is not None

    bufs = StaticGraphStepBuffers(
        mode="mtp",
        bucket_reqs=4,
        cfg=cfg,
        workspace=ws,
        stochastic=False,
    )
    assert bufs._use_gpu_gather
    assert bufs._gather_supports_dependent_pos

    # Test token clamping (negative and > vocab_size) + dependent pos resolution.
    ws.swa_draft_valid_end[2] = 17
    ws.swa_draft_valid_end[5] = 43
    ws.last_sampled_tokens[2] = -1
    ws.last_sampled_tokens[5] = 9999

    # Capture CUDA Graph of gather_workspace_state once, replay with both dependent_pos=True & False.
    assert bufs.populate_mtp(
        member_slots=[2, 5],
        member_positions=[21, 47],
        anchor_tokens=[1, 2],
        flat_ids=[],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        input_source_flags=[INPUT_SRC_LAST_SAMPLED, INPUT_SRC_LAST_SAMPLED],
        dependent_pos=True,
    )
    bufs.gather_workspace_state()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        bufs.gather_workspace_state()
    torch.cuda.synchronize()

    # Change ws.swa_draft_valid_end and replay the captured graph with dependent_pos=True.
    ws.swa_draft_valid_end[2] = 31
    ws.swa_draft_valid_end[5] = 64
    assert bufs.populate_mtp(
        member_slots=[2, 5],
        member_positions=[99, 99],  # stale host positions
        anchor_tokens=[1, 2],
        flat_ids=[],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        input_source_flags=[INPUT_SRC_LAST_SAMPLED, INPUT_SRC_LAST_SAMPLED],
        dependent_pos=True,
    )
    g.replay()
    torch.cuda.synchronize()

    # Clamped tokens: -1 -> 0, 9999 -> vocab_size - 1 = 127.
    assert bufs.anchors[:2].cpu().tolist() == [0, 127]
    assert int(bufs.input_ids[0].item()) == 0
    assert int(bufs.input_ids[5].item()) == 127
    # Dependent positions resolved inside graph:
    assert bufs.committed_tokens[:2].cpu().tolist() == [31, 64]
    assert bufs.seq_lens[:2].cpu().tolist() == [36, 69]
    assert bufs.query_spans[:2, 2].cpu().tolist() == [31, 64]
    assert bufs.anchor_positions[:2].cpu().tolist() == [31, 64]
    expected_pos = [31, 32, 33, 34, 35, 64, 65, 66, 67, 68]
    assert bufs.positions_i32[:10].cpu().tolist() == expected_pos
    assert bufs.positions[:10].cpu().tolist() == expected_pos

    # Replay the EXACT SAME graph with dependent_pos=False -> keeps host positions!
    assert bufs.populate_mtp(
        member_slots=[2, 5],
        member_positions=[10, 20],
        anchor_tokens=[1, 2],
        flat_ids=[],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        input_source_flags=[INPUT_SRC_LAST_SAMPLED, INPUT_SRC_LAST_SAMPLED],
        dependent_pos=False,
    )
    g.replay()
    torch.cuda.synchronize()
    assert bufs.committed_tokens[:2].cpu().tolist() == [10, 20]
    assert bufs.seq_lens[:2].cpu().tolist() == [15, 25]
    assert bufs.positions_i32[:10].cpu().tolist() == [10, 11, 12, 13, 14, 20, 21, 22, 23, 24]

    # Full-bucket B=1 edge case (sentinel_req == bucket_reqs - 1 == 0 == active req_r).
    bufs_b1 = StaticGraphStepBuffers(
        mode="mtp", bucket_reqs=1, cfg=cfg, workspace=ws, stochastic=False
    )
    assert bufs_b1.populate_mtp(
        member_slots=[2],
        member_positions=[0],
        anchor_tokens=[1],
        flat_ids=[],
        temperatures=[0.0],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_LAST_SAMPLED],
        dependent_pos=True,
    )
    bufs_b1.gather_workspace_state()
    torch.cuda.synchronize()
    assert bufs_b1.committed_tokens[:1].cpu().tolist() == [31]
    assert bufs_b1.seq_lens[:1].cpu().tolist() == [36]
    assert bufs_b1.positions_i32[:5].cpu().tolist() == [31, 32, 33, 34, 35]
    assert bufs_b1.positions[:5].cpu().tolist() == [31, 32, 33, 34, 35]

    # Verify runner.replay skips _resolve_dependent_mtp_positions when kernel supports it!
    runner = eng.cuda_graph_runner
    key = (p.ExecMode.SPEC_DRAFT, 4, 0)
    runner._graphs[key] = g
    runner._static_buffers[key] = bufs
    runner._pending_dependent_draft = (ws, 2, 5)
    called_eager = [False]
    orig_resolve = runner._resolve_dependent_mtp_positions

    def _spy_resolve(*args, **kwargs):
        called_eager[0] = True
        return orig_resolve(*args, **kwargs)

    runner._resolve_dependent_mtp_positions = _spy_resolve
    runner.replay(p.ExecMode.SPEC_DRAFT, 4, 0)
    assert not called_eager[0], "replay() must not call eager _resolve_dependent_mtp_positions"

    # Also test Verify INPUT_SRC_DRAFT_BUFFER clamping of ws_draft_tokens!
    vbufs = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=2,
        cfg=cfg,
        workspace=ws,
        verify_width=4,
        stochastic=False,
    )
    ws.draft_tokens[2, 0] = -7
    ws.draft_tokens[2, 1] = 500
    ws.draft_tokens[2, 2] = 42
    assert vbufs.populate_verify(
        member_slots=[2],
        member_positions=[10],
        member_tokens=None,
        temperatures=[0.0],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        member_qlens=[4],
    )
    vbufs.gather_workspace_state()
    torch.cuda.synchronize()
    assert vbufs.input_ids[:4].cpu().tolist() == [0, 0, 127, 42]
    assert vbufs.draft_mat[0, :3].cpu().tolist() == [0, 127, 42]

    eng.shutdown()


# ---------------------------------------------------------------------------
# & Coordinator non-draining AuxSubmit, AuxCancel, Zero-Syscall Spin
# ---------------------------------------------------------------------------


def test_nonblocking_aux_and_cancel_returns_cancelled():
    """Verify constraint AuxSubmit does not drain pending GPU step, and TP=1 AuxCancel
    returns AuxItemStatus.CANCELLED."""
    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg)
    compile_id = eng.registry.ids.get(("aux", "std.constraint_compile"))
    if compile_id is None:
        compile_id = len(eng.registry.table) + 1
        eng.registry.ids[("aux", "std.constraint_compile")] = compile_id
        eng.registry.table.append(
            dict(schema_id=compile_id, descriptor=CONSTRAINT_COMPILE)
        )

    drain_calls = [0]
    pending_flag = [True]

    eng.has_pending_step = lambda: pending_flag[0]
    eng.is_pending_step_ready = lambda: False
    eng.poll_pipelined_step_raw = lambda: []

    def _spy_drain():
        drain_calls[0] += 1
        pending_flag[0] = False
        return []

    eng.drain_pipelined_step_raw = _spy_drain

    aux_fut: Future = Future()
    eng.submit_aux_async = lambda _cmd: aux_fut

    cmd_q: deque[tuple[int, int, bytes]] = deque()
    emitted_aux: list[c.AuxDone] = []

    class FakeReader:
        def try_pop_many_raw(self, n: int):
            out = []
            while cmd_q and len(out) < n:
                out.append(cmd_q.popleft())
            return out

        def has_data(self) -> bool:
            return bool(cmd_q)

    class FakeWriter:
        max_payload = 1 << 20

        def try_push(self, tag, flags, data):
            if tag == sc.RING_TAG_AUX_DONE:
                emitted_aux.append(c.decode_aux_done(data))
            return True

    coord = EngineCoordinator.__new__(EngineCoordinator)
    coord.conn = SimpleNamespace(_cmd_reader=FakeReader(), _evt_writer=FakeWriter())
    coord.plan = dict(eng.plan, limits=dict(eng.plan["limits"], max_aux_tasks=4))
    coord.engine = eng
    coord.request = False
    coord.prefill_depth2 = True
    coord.depth = 4
    coord.pending = deque()
    coord.pending_bytes = 0
    coord._deferred_records = deque()
    coord.tasks = {}
    coord._async_aux = {}
    coord._pending_tp_aux = {}
    coord._loop = None
    coord._wake = None
    coord.cancelled = set()
    coord.last_ticket = 0
    coord.serve_oldest_aux = False
    coord.close_rpc = None

    aux_cmd = c.AuxSubmit(
        ticket=5,
        task_schema_id=compile_id,
        flags=0,
        input_slices=[],
        output_grants=[],
        artifact_keys=[c.ArtifactKey(b"k" * 16, b"c" * 32, b"s" * 16, b"e" * 16)],
        dependencies=[],
        metadata=b"\x00" * 8,
    )
    cmd_q.append((sc.RING_TAG_AUX_SUBMIT, 0, c.encode_aux_submit(aux_cmd)))
    cmd_q.append(
        (
            sc.RING_TAG_AUX_CANCEL,
            0,
            c.encode_aux_cancel(c.AuxCancel(5, p.CancelReason.DRAIN)),
        )
    )
    coord._data()

    # Non-blocking constraint AuxSubmit + AuxCancel MUST NOT drain pending GPU step!
    assert drain_calls[0] == 0
    assert 5 in coord._async_aux
    assert 5 in coord.cancelled

    # Resolve the background future with OK; coordinator must rewrite to CANCELLED.
    aux_fut.set_result(
        c.AuxDone(
            5,
            True,
            [c.AuxItemResult(b"k" * 16, p.AuxItemStatus.OK, 0, 0, 0, flags=1)],
        )
    )
    coord._data()
    assert len(emitted_aux) == 1
    assert emitted_aux[0].ticket == 5
    assert emitted_aux[0].items[0].status == p.AuxItemStatus.CANCELLED
    assert emitted_aux[0].items[0].flags == 0

    # Verify shutdown cancels and clears _inflight_constraint_aux.
    f_leak: Future = Future()
    eng._inflight_constraint_aux[99] = f_leak
    eng.shutdown()
    assert not eng._inflight_constraint_aux
    assert f_leak.cancelled()


def test_coordinator_zero_syscall_hot_spin():
    """Verify hot spin path skips unconditional drain_cmd_signal() and arm_data_wait()."""
    rings, shm_fd = SharedRings.create(64 << 10, 64 << 10)
    cmd_efd_fd = eventfd_create()
    evt_efd_fd = eventfd_create()
    s_master, s_slave = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s_master.setblocking(False)
    s_slave.setblocking(False)
    conn = SlaveConn(s_slave)
    conn.attach_ring(64 << 10, 64 << 10, [shm_fd, cmd_efd_fd, evt_efd_fd])

    master_writer = RingWriter(
        rings, commands=True, signal=EventFd(conn._cmd_signal.fd, owned=False)
    )
    master_reader = RingReader(
        rings, commands=False, signal=EventFd(conn._evt_signal.fd, owned=False)
    )

    drain_sig_calls = [0]
    arm_wait_calls = [0]
    orig_drain = conn.drain_cmd_signal
    orig_arm = conn._cmd_reader.arm_data_wait

    def _spy_drain():
        drain_sig_calls[0] += 1
        return orig_drain()

    def _spy_arm():
        arm_wait_calls[0] += 1
        return orig_arm()

    conn.drain_cmd_signal = _spy_drain
    conn._cmd_reader.arm_data_wait = _spy_arm

    class TinyEngine:
        def health(self):
            return True, "ok"

        def on_session_inactive(self):
            pass

        def shutdown(self, drain=True):
            pass

        def run_batches_raw_pipelined(self, steps):
            return [
                c.encode_step_done(c.StepDone(struct.unpack_from("<Q", s)[0]))
                for s in steps
            ]

    coord = EngineCoordinator(TinyEngine(), conn, poll_interval_s=0.01, spin_us=20000)
    coord.state = p.SessionState.ACTIVE
    coord.plan = {
        "limits": {"max_unconsumed_bytes": 1 << 20, "max_unretired_tickets": 4},
        "execution": {"device_cursor_resolution": False},
        "aux": {"independent_execution": False},
    }

    async def _run():
        serve_task = asyncio.create_task(coord.serve())
        await asyncio.sleep(0.005)
        err: list[BaseException] = []
        stats: dict[str, int] = {}

        def _producer():
            try:
                # Warm up once to wake coordinator from initial idle wait.
                raw0 = c.encode_step_submit(
                    c.StepSubmit(ticket=1, ops=[c.ReleaseOp(c.SlotRef(0, 1))])
                )
                assert master_writer.try_push(sc.RING_TAG_STEP_SUBMIT, 0, raw0)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    rec = master_reader.try_pop_raw(arm_wait=False)
                    if rec is not None:
                        assert c.decode_step_done(rec[2]).ticket == 1
                        break
                    time.sleep(0.00002)
                else:
                    raise AssertionError("timed out waiting for ticket 1")

                drain_before = drain_sig_calls[0]
                arm_before = arm_wait_calls[0]
                # Push 15 rapid steps from separate OS thread inside spin window.
                for t in range(2, 17):
                    raw = c.encode_step_submit(
                        c.StepSubmit(ticket=t, ops=[c.ReleaseOp(c.SlotRef(0, t))])
                    )
                    assert master_writer.try_push(sc.RING_TAG_STEP_SUBMIT, 0, raw)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        rec = master_reader.try_pop_raw(arm_wait=False)
                        if rec is not None:
                            assert c.decode_step_done(rec[2]).ticket == t
                            break
                    else:
                        raise AssertionError(f"timed out waiting for ticket {t}")
                stats["drain_delta"] = drain_sig_calls[0] - drain_before
                stats["arm_delta"] = arm_wait_calls[0] - arm_before
            except BaseException as exc:
                err.append(exc)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        while th.is_alive():
            await asyncio.sleep(0.002)
        th.join()
        coord.state = p.SessionState.CLOSED
        await serve_task
        if err:
            raise err[0]
        assert stats["drain_delta"] == 0, f"expected 0 drain_cmd_signal during hot burst, got {stats}"
        assert stats["arm_delta"] == 0, f"expected 0 arm_data_wait during hot burst, got {stats}"

    try:
        asyncio.run(_run())
    finally:
        s_master.close()
        conn.close()
        rings.close()


# ---------------------------------------------------------------------------
# Live mtp_ex._slot_has_q_logits & _can_overlap_draft_verify fixes
# ---------------------------------------------------------------------------


def test_can_overlap_draft_verify_checks_logprobs_and_member_tokens():
    """Verify _can_overlap_draft_verify rejects st.logprobs != None and passes member_tokens."""
    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg)
    eng.device = torch.device("cuda:0")
    eng.dry_run = False
    eng.workspace.slots_have_identical_mla_idx = lambda _slots: True

    ref0 = c.SlotRef(0, 1)
    eng.dry_run = True
    eng.device = torch.device("cpu")
    acq = c.AcquireOp(
        ref0,
        1,
        c.AttemptId(1, 1, 1, 1, 1),
        p.ExecutionRole.GENERATE,
        0,
        c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
    )
    eng.run_batch(
        c.decode_step_submit(
            _make_prefill_submit(
                1, 0, pos=0, tokens=[5, 6, 7, 8], ops=[acq, *_map_ops(ref0, [0, 1, 2, 3])]
            )
        )
    )
    st = eng.slots.get(0)
    assert st is not None
    st.logprobs = 2
    eng.device = torch.device("cuda:0")
    eng.dry_run = False
    eng._slot_gpu_last_sampled[0] = True
    eng._slot_gpu_draft_valid[0] = True
    eng._last_async_draft_count = 1

    draft_sub = c.decode_step_submit(
        _make_draft_submit(2, 0, producer_ticket=1, pos=4, dependent_pos=False)
    )
    # Verify wire member WITHOUT MEMBER_FLAG_SCORES, but slot has st.logprobs = 2!
    verify_sub = c.decode_step_submit(
        _make_verify_submit(3, 0, draft_ticket=2, pos=4)
    )
    assert not eng._can_overlap_draft_verify(draft_sub, verify_sub, {0})

    # Clear logprobs -> overlap allowed; with non-native grammar + thinking_end_token_id
    # in InputSource.TOKENS verify tokens -> member_tokens triggers custom sampling rejection.
    st = eng.slots.get(0)
    assert st is not None
    st.logprobs = None
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0})

    st.grammar_matcher = object()  # non-native matcher
    st.in_thinking = True
    st.thinking_end_token_id = 42
    verify_tok_sub = c.StepSubmit(
        ticket=3,
        ops=[],
        step=_wire_batch(
            shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
            verify_width=None,
            physical_row_budget=4,
            members=[
                _wire_member(
                    slot_ref=ref0,
                    action=p.StepAction.VERIFY,
                    input_source=p.InputSource.TOKENS,
                    spec_width=3,
                    position=4,
                    protected_prefix_end=0,
                    flags=0,
                    max_output=4,
                    tokens_offset=0,
                    tokens_len=4,
                )
            ],
            tokens=[1, 2, 42, 4],
        ),
    )
    assert not eng._can_overlap_draft_verify(draft_sub, verify_tok_sub, {0})
    verify_tok_sub_clean = c.StepSubmit(
        ticket=3,
        ops=[],
        step=_wire_batch(
            shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
            verify_width=None,
            physical_row_budget=4,
            members=verify_tok_sub.step.members,
            tokens=[1, 2, 3, 4],
        ),
    )
    assert eng._can_overlap_draft_verify(draft_sub, verify_tok_sub_clean, {0})

    eng.device = torch.device("cpu")
    eng.dry_run = True
    eng.shutdown()


def test_live_mtp_q_logits_clear_on_overlapped_invalidation():
    """Verify live mtp_ex._slot_has_q_logits (populated after Verify launch) is cleared on invalidation."""
    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg)
    eng.dry_run = True
    eng.device = torch.device("cpu")
    ref0 = c.SlotRef(0, 1)
    acq = c.AcquireOp(
        ref0,
        1,
        c.AttemptId(1, 1, 1, 1, 1),
        p.ExecutionRole.GENERATE,
        0,
        c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
    )
    eng.run_batch(
        c.decode_step_submit(
            _make_prefill_submit(
                1, 0, pos=0, tokens=[5, 6, 7, 8], ops=[acq, *_map_ops(ref0, [0, 1, 2, 3])]
            )
        )
    )

    cleared_slots: list[int] = []

    class FakeMtpEx:
        def __init__(self):
            self._slot_has_q_logits: set[int] = set()
            self._slot_q_logits: dict[int, object] = {}
            self.cuda_graph_runner = None

        def clear_slot(self, slot: int) -> None:
            cleared_slots.append(slot)
            self._slot_has_q_logits.discard(slot)
            self._slot_q_logits.pop(slot, None)

        def execute(self, **_kw):
            # Simulate overlapped stochastic Draft populating _slot_has_q_logits.
            self._slot_has_q_logits.add(0)
            return SimpleNamespace(
                d2h_pin=torch.tensor([[10, 11, 12]], dtype=torch.int32),
                d2h_event=None,
                draft_tokens_per_req=[[10, 11, 12]],
            )

    eng.mtp_executor = FakeMtpEx()
    eng.model = SimpleNamespace(draft=object())
    eng.device = torch.device("cuda:0")
    eng.dry_run = False
    eng._slot_gpu_last_sampled[0] = True
    eng._overlapped_draft_slots.add(0)
    eng._verify_invalidated_draft_slots.add(0)

    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBatch,
        StepMember,
    )

    draft_step = StepBatch(
        mode=p.ExecMode.SPEC_DRAFT,
        flags=0,
        members=[
            StepMember(
                slot=0,
                input_source=InputSource.USE_LAST_SAMPLED,
                spec_width=3,
                position=4,
                flags=p.MEMBER_FLAG_DEPENDENT_POS,
                tokens_offset=0,
                tokens_len=0,
            )
        ],
        tokens=[],
    )
    handle = eng._execute_spec_draft(draft_step, collect_results=True, async_d2h=True)
    assert isinstance(handle, PendingStepHandle)
    assert 0 in eng.mtp_executor._slot_has_q_logits
    res = handle.finalize()
    assert len(res) == 1 and getattr(res[0], "skipped", False)
    assert 0 in cleared_slots
    assert 0 not in eng.mtp_executor._slot_has_q_logits

    eng.device = torch.device("cpu")
    eng.dry_run = True
    eng.shutdown()


def test_remote_rank_zero_poll_retires_last_ticket(tmp_path, monkeypatch):
    """Exercise an idle poll over real SWMR with a delayed external engine."""
    import os

    # Register the test engine in each fresh worker interpreter.
    (tmp_path / "sitecustomize.py").write_text(
        """
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import register_engine
from vllm.keel.ipc import codec

class DelayedEngine(DummyModelEngine):
    def submit_pipelined_steps_raw(self, raw):
        self.waiting = [codec.encode_step_done(codec.StepDone(
            codec.decode_step_submit(item).ticket)) for item in raw]
        return []

    def submit_pipelined_steps_raw_no_encode(self, raw):
        self.submit_pipelined_steps_raw(raw)

    def drain_pipelined_step_raw(self):
        waiting, self.waiting = self.waiting, []
        return waiting

    def drain_pipelined_step_raw_no_encode(self):
        self.drain_pipelined_step_raw()

register_engine("delayed", DelayedEngine.from_kwargs)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    proxy = TpEngineProxy(
        "delayed", tp_size=2, use_shm=True, in_process_rank0=False, rpc_timeout_s=30
    )
    try:
        release = c.ReleaseOp(c.SlotRef(0, 1))
        raw = c.encode_step_submit(c.StepSubmit(ticket=1, ops=[release]))
        assert proxy.submit_pipelined_steps_raw([raw]) == []
        assert proxy.has_pending_step()
        done = proxy.poll_pipelined_step_raw()
        assert [c.decode_step_done(item).ticket for item in done] == [1]
        assert not proxy.has_pending_step()
        assert proxy.poll_pipelined_step_raw() == []
    finally:
        proxy.shutdown(drain=True)


def test_tp4_proxy_swmr_persistent_pipeline():
    """Verify real 4-rank TpEngineProxy over dual-slot SWMR executes persistent
    submit_pipelined_steps_raw + drain_pipelined_step_raw cleanly across all 4 ranks."""
    proxy = TpEngineProxy(
        model_impl="dummy",
        tp_size=4,
        use_shm=True,
        in_process_rank0=True,
    )
    try:
        assert proxy.swmr_enabled
        assert proxy._swmr is not None
        assert proxy._swmr.req_slot_stride > 0
        offer = proxy.offer([2] * 16)
        keys = ("identity", "roles", "generation", "aux", "limits")
        plan = {k: offer[k] for k in keys}
        plan["extensions"] = list(offer["extensions"])
        for key in ("execution", "cache", "backing", "movement"):
            plan[key] = offer[key + "_options"][0]
        plan["resources"] = dict(
            strict_graph_capture=False,
            allow_eager_fallback_shapes=[],
            requires_kv_preservation=False,
            reserved_private_peak_bytes=0,
        )
        proxy.select(plan)
        proxy.set_output_limit(1 << 20)
        # Execute 6 consecutive persistent pipeline steps across 4 TP ranks via dual-slot SWMR.
        for t in range(1, 7):
            acq = c.AcquireOp(
                c.SlotRef(0, t),
                t,
                c.AttemptId(t, 1, 1, 1, 1),
                p.ExecutionRole.GENERATE,
                0,
                c.GenerationSpec(4, 0, 8, 0.0, 1.0, -1),
            )
            rel = c.ReleaseOp(c.SlotRef(0, t))
            raw = c.encode_step_submit(c.StepSubmit(ticket=t, ops=[acq, rel]))
            out = proxy.submit_pipelined_steps_raw([raw])
            assert len(out) == 1
            done = c.decode_step_done(out[0])
            assert done.ticket == t
            assert all(s.status == p.OpStatusKind.OK for s in done.op_statuses)
        assert proxy.drain_pipelined_step_raw() == []
    finally:
        proxy.shutdown(drain=True)


def test_mirror_ring_preallocated_arena_zero_realloc():
    """Verify _MirrorRing pre-allocates one contiguous arena covering bucket=32 transfers
    without per-slot lazy allocations across B<=16 -> B>=17 size transitions."""
    from vllm.keel.models.deepseek_v41.workspace import _MirrorRing

    ring = _MirrorRing(size=8, dtype=torch.float32, base_cap=256, pin_memory=False)
    assert ring._arena is not None
    assert ring._arena.shape == (8, 256)
    base_ptrs = [ring.slots[i][0].data_ptr() for i in range(8)]
    assert len(set(base_ptrs)) == 8

    # Transitions from bucket<=16 (34 elems) to bucket=32 (66 elems) and controls (165 elems)
    # reuse the pre-allocated arena views with zero reallocations.
    for size in (34, 66, 165, 256, 34, 66, 165, 256):
        src = torch.arange(size, dtype=torch.float32)
        dst = torch.empty(size, dtype=torch.float32)
        ring.publish(dst, src)
        assert torch.equal(dst, src)

    after_ptrs = [ring.slots[i][0].data_ptr() for i in range(8)]
    assert after_ptrs == base_ptrs


def test_verify_controls_neutralize_padding_across_bucket_reuse():
    from vllm.keel.models.deepseek_v41.spec_verify import _VerifyFilterAuxBuffers
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    aux = _VerifyFilterAuxBuffers(
        33, 0, torch.device("cpu"), local_width=256, vocab_size=256, row_cap=160
    )
    states = [
        SlotState(
            i, SamplingParams(temperature=0.6, top_p=0.95, top_k=10 + i), 32,
            min_p=0.1 if i else 1e-50, banned_tokens=(7, 9),
            control_gate_spec=ControlGateSpec(0, (42,), (0, 1), ((0, 0, 1),)),
        )
        for i in range(32)
    ]
    ptr = aux.top_k_dev.data_ptr()
    for n in (17, 31, 20, 0, 1, 32, 17):
        buf = aux.prepare_constraints(states[:n], verify=True)
        assert aux.top_k_dev.data_ptr() == ptr
        assert aux.top_k_dev.tolist() == list(range(10, 10 + n)) + [0] * (33 - n)
        assert aux.top_p_dev.tolist() == pytest.approx([0.95] * n + [1.] * (33 - n))
        assert aux.min_p_dev[0] == 0
        assert aux.min_p_dev[1:n].tolist() == pytest.approx([0.1] * max(n - 1, 0))
        assert aux.min_p_dev[n:].eq(0).all()
        assert buf.dynamic_banned_dev[:n].tolist() == [[7, 9, -1, -1]] * n
        assert buf.dynamic_banned_dev[n:].eq(-1).all()
        assert buf.trigger_guard_dev.tolist() == [42] * n + [-1] * (33 - n)
    states[0].record_generated_token(42)
    buf = aux.prepare_constraints(states[:1], verify=True)
    assert not buf.has_guard and buf.trigger_guard_dev.eq(-1).all()
    assert buf.dynamic_banned_dev[0].tolist() == [42, 7, 9, -1]


def test_tp4_plan_graph_resolves_eos_before_first_slot(tmp_path):
    import json

    special = ("<｜end▁of▁sentence｜>", "｜DSML｜", "<think>", "</think>")
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {"a": 0}},
        "added_tokens": [
            {"id": i, "content": text} for i, text in enumerate(special, 17)
        ],
    }))
    with ExitStack() as stack:
        for rank in range(4):
            engine = DeepSeekV41KeelEngine(
                config=_tiny_cfg(), model_path=str(tmp_path), device="cpu",
                tp_size=4, rank=rank,
            )
            if rank == 0:
                engine._ensure_grammar_manager()
            assert engine._constraint_eos_for_graph() == 17
            stack.callback(engine.grammar_manager.close)


@pytest.mark.parametrize("static", [False, True])
def test_banned_trigger_leaves_thinking_exit_as_only_guard(static):
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    st = SlotState(
        0, SamplingParams(), 32, in_thinking=True, thinking_end_token_id=8,
        constraint=dict(
            activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED, trigger_token_ids=(9,)
        ),
        control_gate_spec=ControlGateSpec(
            0, (8, 9), (0 if static else 2, 0), ((0, 0, 1),)
        ),
        banned_tokens=(9,) if static else (),
    )
    assert st.effective_verify_guard_token() == 8
    st.record_generated_token(8)
    assert not st.in_thinking
    assert st.effective_verify_guard_token() == (-1 if static else 9)


def test_fused_spec_controls_follow_thinking_budget_and_activation():
    from vllm.keel.models.deepseek_v41.engine import (
        _commit_verify_prefix,
        _fused_spec_controls_supported,
    )
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    trigger = dict(
        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED, trigger_token_ids=(9,)
    )
    st = SlotState(
        0, SamplingParams(), 32, in_thinking=True, thinking_end_token_id=8,
        thinking_budget=5, constraint=trigger,
        control_gate_spec=ControlGateSpec(0, (8, 9), (2, 0), ((0, 0, 1),)),
    )
    assert _fused_spec_controls_supported(st, 3)
    assert not _fused_spec_controls_supported(st, 4)
    assert not _fused_spec_controls_supported(
        replace(st, constraint=dict(trigger, fallback={})), 3
    )
    assert not _fused_spec_controls_supported(
        replace(st, constraint=dict(trigger, trigger_token_ids=(10,))), 3
    )
    assert _commit_verify_prefix(st, [8, 9]) == ([8], None, True)
    assert _fused_spec_controls_supported(st, 3)
    assert _commit_verify_prefix(st, [9, 10]) == ([9], None, True)
    assert st.generated == 2
    assert not _fused_spec_controls_supported(st, 3)


def test_verify_effective_guard_unions_reachable_edges_with_wire_trigger():
    from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    gate = ControlGateSpec(
        0, (8, 9, 10), (2, 0), ((0, 0, 1), (0, 1, 1), (0, 2, 1))
    )
    st = SlotState(0, SamplingParams(), 32, control_gate_spec=gate)
    assert st.effective_verify_guard_token() == -2
    st = replace(st, banned_tokens=(10,))
    assert st.effective_verify_guard_token() == 8
    trigger = dict(
        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED, trigger_token_ids=(8,)
    )
    st = replace(st, constraint=trigger)
    assert st.effective_verify_guard_token() == 8
    other = replace(st, constraint=dict(trigger, trigger_token_ids=(13,)))
    assert other.effective_verify_guard_token() == -2
    assert st.try_commit_verify_block([11])
    assert st.generated == 1 and not st.is_constraint_active()
    assert not st.try_commit_verify_block([8])
    assert st.generated == 1 and st.control_gate_state == 0
    st.record_generated_token(8)
    assert st.is_constraint_active() and st.control_gate_state == 1
    assert st.effective_verify_guard_token() == -1


def test_verify_stage_preserves_full_width_sequence_and_resets_inactive():
    from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing

    ring = VerifyMaskRing(2, 64, pin_memory=False)
    try:
        buf = FusedSamplingBuffers(torch.device("cpu"), 64, 0, 64, 2, 8, mask_ring=ring)
        for seq, rows in (
            (1, 4), (2**32, 1), (2**32 + 3, 5), (2**48 + 5, 8)
        ):
            buf.prepare_stage(seq, rows)
            assert buf.bitmask_expected_seq_dev.item() == seq
            assert buf._stage_active.item() and buf._stage_count.item() == rows
            assert buf.any_unforced_row_dev.item() == 1
        buf.prepare_stage(0, 0)
        assert not buf._stage_count.item() and not buf._stage_active.item()
        assert not buf.bitmask_expected_seq_dev.item()
        buf.prepare_stage(5, 2)
        assert buf.bitmask_expected_seq_dev.item() == 5
    finally:
        ring.close()


def test_sparse_ban_width_and_row_shrink_clear_unused_columns():
    from vllm.keel.models.deepseek_v41.sampling import BannedTokenBuffer
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    buf = BannedTokenBuffer(3, 2048, torch.device("cpu"))
    a = SlotState(0, SamplingParams(), 32, banned_tokens=tuple(range(1272)))
    b = SlotState(1, SamplingParams(), 32, banned_tokens=(22, 23))
    c_row = SlotState(2, SamplingParams(), 32, banned_tokens=(7,))
    for rows in ([a, a], [a, a, a], [b, c_row], [c_row], [b, b, b], [], [a]):
        buf.populate(rows)
        assert buf.active_count_dev.item() == max(
            (len(st.banned_tokens) for st in rows), default=0
        )
        for i, state in enumerate(rows):
            n = len(state.banned_tokens)
            assert buf.ids[i, :n].tolist() == list(state.banned_tokens)
            assert buf.ids[i, n:].eq(-1).all()
        assert buf.ids[len(rows):].eq(-1).all()


@pytest.mark.parametrize("encode", [True, False])
@pytest.mark.parametrize("boundary", ["gate", "thinking", "trigger", "ordinary", "mixed"])
def test_verify_retirement_replays_only_live_invalidated_draft(
    monkeypatch, encode, boundary
):
    """Drive real ticket validation and Verify retirement with a CPU readback."""
    mixed = boundary == "mixed"
    from vllm.keel.models.deepseek_v41.spec_verify import (
        SpecVerifyExecutor,
        SpecVerifyOutput,
    )
    from vllm.keel.runtime.extensions import ControlGateSpec

    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.engine.has_native_filtered_sampling",
        lambda: True,
    )
    launches = []
    waits = []
    published = []

    class Event:
        def synchronize(self):
            waits.append(self)

        def query(self):
            return self in waits

    class Verify(SpecVerifyExecutor):
        def execute(self, **kwargs):
            assert kwargs["async_d2h"]
            return SpecVerifyOutput(
                [], [], [], [], gpu_last_sampled_updated=True,
                d2h_pin=torch.tensor(
                    [[0, 0, 1], [21, 31, 41]] if mixed else [[0], [21]],
                    dtype=torch.int32,
                ),
                d2h_event=Event(),
            )

    class Pipeline(DeepSeekV41KeelEngine):
        def _execute_spec_draft(self, step, **kwargs):
            member = step.members[0]
            state = self.slots.get(member.slot)
            event = Event()
            launches.append((
                member.position, state.last_sampled_token,
                state.dynamic_banned_tokens(),
                state.in_thinking, state.is_constraint_active(), event,
            ))
            self._last_async_draft_count = len(step.members)
            tokens = [member.position, 23, 24]

            def finalize():
                published.append(tokens)
                return [
                    MemberResult(
                        slot=m.slot, committed_pos=self.slots.get(m.slot).position,
                        tokens=tokens if m.slot == 0 else [m.position, m.slot, 25],
                    )
                    for m in step.members
                ]

            return PendingStepHandle(
                step=step, active_slots=frozenset(m.slot for m in step.members),
                d2h_event=event, finalize=finalize,
            )

    cfg = _tiny_cfg()
    eng = _setup_dry_engine_for_pipeline(cfg, Pipeline)
    ref = c.SlotRef(0, 1)
    acq = c.AcquireOp(
        ref, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
        c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
    )
    eng.run_batch(c.decode_step_submit(_make_prefill_submit(
        1, 0, ops=[acq, *_map_ops(ref, [0, 1, 2, 3])]
    )))
    st = replace(
        eng.slots.require(ref), draft_ticket=2, draft_width=3,
        draft_tokens=[10, 11, 12], last_sampled_token=9,
        control_gate_spec=(
            ControlGateSpec(0, (21, 22), (2, 1), ((0, 0, 1),))
            if boundary == "gate" or mixed else None
        ),
        in_thinking=boundary == "thinking", thinking_end_token_id=21,
        constraint=(
            dict(activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED, trigger_token_ids=(21,))
            if boundary == "trigger" else None
        ),
    )
    eng.slots.install(st)
    if mixed:
        for i in (1, 2):
            other = replace(
                acq, slot_ref=c.SlotRef(i, 1), stream_id=i + 1,
                spec=replace(acq.spec, eos_token_ids=[31] if i == 1 else []),
            )
            eng.run_batch(c.decode_step_submit(_make_prefill_submit(
                i + 1, i, ops=[other, *_map_ops(other.slot_ref, [4 * i, 4 * i + 1])]
            )))
            eng.slots.install(replace(
                eng.slots.require(other.slot_ref), draft_ticket=2, draft_width=3,
                draft_tokens=[50 + i, 61, 62], last_sampled_token=8,
            ))
            eng._slot_gpu_last_sampled[i] = eng._slot_gpu_draft_valid[i] = True

    def batch(raw):
        request = c.decode_step_submit(raw)
        if not mixed:
            return request
        step = request.step
        m = step.members[0]
        members = [
            replace(
                m, slot_ref=c.SlotRef(i, 1),
                chained=replace(m.chained, producer_slot_ref=c.SlotRef(i, 1)),
            )
            for i in range(3)
        ]
        rows = 3 * step.physical_row_budget
        return replace(request, step=replace(
            step, members=members, physical_row_budget=rows,
            shape=replace(step.shape, member_count=3, token_rows=rows),
        ))

    eng.model = torch.nn.Identity()
    eng.verify_executor = Verify(cfg, eng.workspace, eng.model, eng.meta_builder)
    eng.device = torch.device("cuda")
    eng.dry_run = False
    eng._slot_gpu_last_sampled[0] = eng._slot_gpu_draft_valid[0] = True
    try:
        submit = (
            eng.submit_pipelined_steps_raw if encode
            else eng.submit_pipelined_steps_raw_no_encode
        )
        verify = batch(_make_verify_submit(4, 0, draft_ticket=2, pos=4))
        submit([c.encode_step_submit(verify)])
        draft = batch(_make_draft_submit(5, 0, producer_ticket=4, pos=4))
        # Reapplying this disjoint Acquire would fail generation validation.
        ops = [replace(acq, slot_ref=c.SlotRef(3, 1), stream_id=4)]
        if mixed:
            ops.extend(
                replace(op, first_page=2) for op in _map_ops(c.SlotRef(2, 1), [10])
            )
        receipts = submit([c.encode_step_submit(replace(draft, ops=ops))])
        assert launches[0][:2] == (4, 9)
        assert st.position == 5 and st.last_sampled_token == 21
        if boundary == "ordinary":
            assert len(launches) == 1
        else:
            assert len(launches) == 2 and launches[0][-1] in waits
            assert launches[1][:-1] == (
                5, 21, (21,) if boundary == "gate" or mixed else (),
                False, boundary == "trigger",
            )
        assert not published and eng.has_pending_step()
        done = eng.drain_pipelined_step_raw()
        assert published == [[launches[-1][0], 23, 24]]
        assert eng.last_ticket == 5 and st.draft_ticket == 5
        if mixed:
            assert eng.slots.get(1).finished and not eng.slots.get(1).draft_ticket
            assert eng.slots.get(2).draft_ticket == 5
            assert eng.slots.get(2).last_sampled_token == 41
        if encode:
            assert [c.decode_step_done(data).ticket for data in receipts] == [4]
            result = c.decode_step_done(done[0])
            assert result.ticket == 5 and result.results[0].status == p.MemberStatus.OK
            assert len(result.op_statuses) == len(ops)
            assert all(op.status == p.OpStatusKind.OK for op in result.op_statuses)
            if mixed:
                assert result.results[1].status == p.MemberStatus.SKIPPED
                assert result.results[2].status == p.MemberStatus.OK
                assert result.results[2].tokens == [6, 2, 25]
            assert result.results[0].tokens == published[0]
    finally:
        eng.device = torch.device("cpu")
        eng.dry_run = True
        eng.shutdown()


def test_record272_retired_ragged_drafts_reuse_two_host_lanes():
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor

    cfg = replace(
        _tiny_cfg(), engram_layer_ids=(1,),
        engram_raw_config={"engram_head_dim": 256, "engram_n_heads": 1},
    )
    eng = _setup_dry_engine_for_pipeline(_tiny_cfg())
    executor = SpecVerifyExecutor(cfg, eng.workspace, None, eng.meta_builder)
    ctrl = KeelEngramController(
        cfg, None, max_batch_tokens=8, device=torch.device("cpu")
    )
    host_ptrs = []
    graph_ptrs = []
    retired = []

    class Lookup:
        def submit_async(
            self, starts, positions, lookback, tokens, rows, mask, flags, seq,
            *, cuda_d2h_event,
        ):
            assert cuda_d2h_event is None
            assert starts.tolist() == [0, 3, 5]
            assert positions.tolist() == [10, 11, 12, 19, 20]
            assert tokens.tolist() == [41, seq, 3, 42, 4]
            assert lookback.tolist() == [1, 2, 3, 4, 5, 6]
            host_ptrs.append(tokens.data_ptr() if isinstance(tokens, torch.Tensor) else tokens.ctypes.data)
            graph_ptrs.append((rows.data_ptr(), mask.data_ptr(), flags.data_ptr()))
            return seq

        def wait_async(self, job):
            retired.append(job)

    ctrl.attach_record272_lookup(Lookup())
    try:
        for seq in (1, 2, 3):
            executor._prepare_rec272_async(
                engram_ctrl=ctrl, bufs=None,
                record272_async_spec=(3, [1, 2, 3, 4, 5, 6], [41, 42]),
                member_positions=[10, 19],
                member_tokens=[[0, seq, 3], [0, 4]],
                input_source_flags=None, num_reqs=2, num_rows=5, max_qlen=3,
            )
            ctrl.record272_reads_submitted()
        ctrl.wait_async_record272_step()
        assert retired == [1, 2, 3]
        assert host_ptrs[0] == host_ptrs[2] != host_ptrs[1]
        assert len(set(graph_ptrs)) == 1
    finally:
        ctrl.detach_record272_lookup()
        eng.shutdown()


def test_fused_engram_pre_offer_requires_static_support(monkeypatch):
    from vllm.keel.models.deepseek_v41 import engine

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_ENGRAM", "1")
    monkeypatch.setattr(engine, "has_native_filtered_sampling", lambda: True)
    monkeypatch.setattr(engine, "has_native_fused_spec_engram_ops", lambda: True)
    eng = _setup_dry_engine_for_pipeline(_tiny_cfg())
    eng.cfg = replace(
        eng.cfg, engram_layer_ids=(1,), engram_raw_config={"engram_head_dim": 256}
    )
    eng.model = torch.nn.Module()
    eng.model.engram = KeelEngramController(
        eng.cfg, None, max_batch_tokens=8, device=torch.device("cpu")
    )
    eng.model.engram.layers[1] = torch.nn.Identity()
    eng.device = torch.device("cuda")
    eng.dry_run = False
    try:
        assert not eng._can_advertise_fused_engram(3)
        eng.model.draft = torch.nn.Identity()
        assert not eng._can_advertise_fused_engram(0)
        assert eng._can_advertise_fused_engram(3)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", "0")
        assert not eng._can_advertise_fused_engram(3)
    finally:
        eng.device = torch.device("cpu")
        eng.dry_run = True
        eng.shutdown()


def test_verify_metadata_keeps_temperatures_and_anchors_on_bucket_reuse():
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    cfg = _tiny_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=8, max_batch_tokens=64, device=torch.device("cpu")
    )
    buf = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=3, cfg=cfg, workspace=ws, stochastic=True,
        local_vocab_width=cfg.vocab_size, verify_width=4,
    )
    for n in (3, 1, 2, 3):
        assert buf.populate_verify(
            member_slots=list(range(n)),
            member_positions=[0] * n,
            member_tokens=[[i + n, 20 + i] for i in range(n)],
            temperatures=[0.5] * n,
            draft_temperatures=[0.25] * n,
            gather_q_from_slab=True,
            page_tables={},
        )
        pad = buf.req_cap - n
        assert buf.anchors.tolist() == list(range(n, n * 2)) + [0] * pad
        assert buf.temperatures.tolist() == [0.5] * n + [0.] * pad
        assert buf.draft_temperatures.tolist() == [0.25] * n + [0.] * pad
        assert buf.adaptive_row_budget.item() == buf.row_cap
        assert buf.adaptive_min_survival.item() == 0


def test_decode_shadow_plan_uses_max_span_rows_and_active_requests(monkeypatch):
    """Verify _resolve_decode_shadow_req_shape strips sentinel request slot and
    uses true max_span_rows on static and eager ragged Verify batches."""
    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

    backend = Sm90NativeSparseMlaBackend.__new__(Sm90NativeSparseMlaBackend)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_HG", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", raising=False)

    # Static Verify bucket=1, vw=5 -> req_cap=2 (1 sentinel), num_rows=5.
    meta_b1 = SimpleNamespace(query_start_loc_cpu=torch.zeros(3, dtype=torch.int32))
    reqs_b1, span_b1 = backend._resolve_decode_shadow_req_shape(
        mode=ops.MLA_MODE_VERIFY, num_rows=5, num_requests=2, swa_metadata=meta_b1
    )
    assert (reqs_b1, span_b1) == (1, 5)
    plan_b1 = backend._select_decode_shadow_plan(
        mode=ops.MLA_MODE_VERIFY,
        num_rows=5,
        num_requests=reqs_b1,
        ragged_verify=False,
        max_span_rows=span_b1,
    )
    assert plan_b1 == (2, 8, 5)

    # Auto regime: static Verify bucket=66, vw=6 -> req_cap=67 (1 sentinel), num_rows=396.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "auto")
    meta_b66 = SimpleNamespace(query_start_loc_cpu=torch.zeros(68, dtype=torch.int32))
    reqs_b66, span_b66 = backend._resolve_decode_shadow_req_shape(
        mode=ops.MLA_MODE_VERIFY, num_rows=396, num_requests=67, swa_metadata=meta_b66
    )
    assert (reqs_b66, span_b66) == (66, 6)
    plan_b66 = backend._select_decode_shadow_plan(
        mode=ops.MLA_MODE_VERIFY,
        num_rows=396,
        num_requests=reqs_b66,
        ragged_verify=False,
        max_span_rows=span_b66,
    )
    assert plan_b66 == (2, 1, 6)

    # Eager ragged Verify: spans [6, 2, 2] -> num_rows=10, num_requests=3, max_span=6.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    meta_rag = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 6, 8, 10], dtype=torch.int32)
    )
    reqs_rag, span_rag = backend._resolve_decode_shadow_req_shape(
        mode=ops.MLA_MODE_VERIFY, num_rows=10, num_requests=3, swa_metadata=meta_rag
    )
    assert (reqs_rag, span_rag) == (3, 6)
    plan_rag = backend._select_decode_shadow_plan(
        mode=ops.MLA_MODE_VERIFY,
        num_rows=10,
        num_requests=reqs_rag,
        ragged_verify=True,
        max_span_rows=span_rag,
    )
    assert plan_rag == (2, 8, 6)


def test_prefill_staging_reuses_score_buffers():
    """Verify _PrefillStaging reuses its pre-allocated score buffers across calls."""
    from vllm.keel.models.deepseek_v41.engine import _PrefillStaging
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    staging = _PrefillStaging(4, pin_memory=False)
    st0 = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=8)
    st1 = SlotState(slot=1, sampling=SamplingParams(temperature=0.0), max_new_tokens=8)
    logits = torch.linspace(-1.0, 2.0, 32)
    staging.stage_custom(0, logits, st0, top_k=4)
    lp_pool_ptr = staging._score_lp_pool.data_ptr()
    id_pool_ptr = staging._score_id_pool.data_ptr()
    staging.stage_custom(1, logits, st1, top_k=4)
    assert staging._score_lp_pool.data_ptr() == lp_pool_ptr
    assert staging._score_id_pool.data_ptr() == id_pool_ptr
    sampled: dict[int, int] = {}
    lps: dict[int, tuple] = {}
    staging.unpack([0, 1], sampled, lps)
    assert sampled == {0: 31, 1: 31}
    assert len(lps[0][1].top_logprobs) == 4
    assert len(lps[1][1].top_logprobs) == 4


def test_engram_gather_mask_keeps_permuted_rows_across_lane_reuse():
    ctrl = KeelEngramController(
        _tiny_cfg(), None, device=torch.device("cpu"), max_batch_tokens=64
    )
    mask = torch.tensor([True, False, False, True])
    outputs = []
    for order in ([3, 1, 0], [2, 1], [1, 0, 2]):
        ctrl.begin_step_h2d(None, None)
        dst = torch.empty(len(order), dtype=torch.bool)
        ctrl._stage_gather_mask(mask, torch.tensor(order), dst)
        outputs.append(dst)
    assert [t.tolist() for t in outputs] == [
        [True, False, True], [False, False], [False, True, False]
    ]


def test_retired_decode_does_not_pin_released_slot_journal():
    import weakref

    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBatch,
        StepMember,
    )
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    class Journal(list):
        pass

    class Pipeline(DeepSeekV41KeelEngine):
        def _execute_trunk_step(self, step, **kwargs):
            state = self.slots.get(0)

            def finalize():
                state.record_generated_token(17)
                return [MemberResult(0, 1, tokens=[17])]

            return PendingStepHandle(step, frozenset({0}), None, finalize)

    engine = _setup_dry_engine_for_pipeline(_tiny_cfg(), Pipeline)
    try:
        ref = c.SlotRef(0, 1)
        engine.slots.install(SlotState(
            0, SamplingParams(), 32, ref=ref, retain_history=True,
            generated_tokens=Journal(),
        ))
        history = weakref.ref(engine.slots.require(ref).generated_tokens)
        member = StepMember(0, InputSource.USE_LAST_SAMPLED, 0, 0, 0, 0, 0)
        step = StepBatch(p.ExecMode.DECODE, members=[member])
        engine.complete_step_async(engine.submit_step_async(step))
        assert history() == [17]
        engine.run_batch(c.StepSubmit(1, [c.ReleaseOp(ref)]))
        assert history() is None
    finally:
        engine.shutdown()


def test_release_reacquire_and_restore_preserve_neighboring_slot():
    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    old, live, new = c.SlotRef(3, 1), c.SlotRef(1, 1), c.SlotRef(3, 2)

    def admit(ref, stream, pages):
        return [
            c.AcquireOp(
                ref, stream, c.AttemptId(stream, 1, 1, 1, 1),
                p.ExecutionRole.GENERATE, 0,
                c.GenerationSpec(4, stream, 8, 0.0, 1.0, -1),
            ),
            *_map_ops(ref, pages),
        ]

    try:
        first = c.StepSubmit(1, [*admit(old, 1, [11, 12]), *admit(live, 2, [21])])
        ops = [
            c.ReleaseOp(old),
            *admit(new, 3, [31]),
            c.RestoreOp(new, 4, 4, 0, 1, 8, 3, 0, pending_token=53),
            *_map_ops(old, [41]),
        ]
        replies = engine.run_batches_raw_pipelined(
            [c.encode_step_submit(x) for x in (first, c.StepSubmit(2, ops))]
        )
        done = c.decode_step_done(replies[1])
        assert all(s.status == p.OpStatusKind.OK for s in done.op_statuses[:-2])
        assert done.op_statuses[-2].status == p.OpStatusKind.FAILED
        ws = engine.workspace
        assert ws.last_sampled_tokens[[3, 1]].tolist() == [53, 0]
        assert ws.rng_seed[[3, 1]].tolist() == [3, 2]
        _, mla, counts, idx = engine.meta_builder.build_page_table_tensors([3, 1])
        assert counts.tolist() == [1, 1]
        assert mla.tolist() == idx.tolist() == [[31], [21]]
        assert ws.slot_page_table_mla[3, 1].item() == -1
        assert ws.slot_page_table_idx[3, 1].item() == -1
    finally:
        engine.shutdown()


def test_conflicting_prebuilt_table_preserves_reader_and_previous_writer():
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState, SlotTable

    table = SlotTable(2)
    a, b = c.SlotRef(0, 1), c.SlotRef(1, 1)
    reader = SlotState(0, SamplingParams(), 8, ref=a)
    writer = SlotState(1, SamplingParams(), 8, ref=b)
    table.install(reader)
    table.install(writer)
    ro = p.AccessRights(True, False)
    table.map_pages(reader, replace(_map_ops(a, [4, 4])[0], access=ro))
    table.map_pages(writer, _map_ops(b, [6])[0])
    candidate = SlotState(1, SamplingParams(), 8, ref=b, staged_inactive=True)
    candidate.mappings.map_pages(_map_ops(b, [5])[0])
    candidate.mappings.map_pages(replace(_map_ops(b, [4])[0], first_page=1))
    with pytest.raises(ValueError, match="owned"):
        table.install(candidate)
    assert table.require(b) is writer
    with pytest.raises(ValueError, match="owned"):
        table.map_pages(reader, _map_ops(a, [6])[0])
    table.map_pages(reader, _map_ops(a, [5])[0])
    with pytest.raises(ValueError, match="owned"):
        table.map_pages(writer, _map_ops(b, [4])[0])
    table.release(a.slot)
    table.map_pages(writer, _map_ops(b, [4, 5])[0])
    assert [page for _, page, _ in writer.mappings.values()] == [4, 5]


def test_live_slots_cannot_alias_writable_kv_pages():
    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    a, b = c.SlotRef(0, 1), c.SlotRef(1, 1)
    try:
        ops = [
            c.AcquireOp(
                ref, stream, c.AttemptId(stream, 1, 1, 1, 1),
                p.ExecutionRole.GENERATE, 0,
                c.GenerationSpec(4, stream, 8, 0.0, 1.0, -1),
            )
            for stream, ref in enumerate((a, b), 1)
        ]
        ops.extend([*_map_ops(a, [3]), *_map_ops(b, [4])])
        engine.run_batch(c.StepSubmit(1, ops))
        conflict = engine.run_batch(c.StepSubmit(2, _map_ops(b, [3])))
        assert conflict.op_statuses[0].status == p.OpStatusKind.FAILED
        assert engine.workspace.slot_page_table_mla[1, 0].item() == 4
        read = p.AccessRights(True, False)
        shared = [replace(op, access=read) for ref in (a, b) for op in _map_ops(ref, [3])]
        done = engine.run_batch(c.StepSubmit(3, shared))
        assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
        done = engine.run_batch(c.StepSubmit(4, [c.ReleaseOp(a), *_map_ops(b, [3])]))
        assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
    finally:
        engine.shutdown()


def test_restored_prefix_hole_cannot_read_page_zero():
    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    ref = c.SlotRef(0, 1)
    try:
        acquire = c.AcquireOp(
            ref, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
            c.GenerationSpec(8, 0, 8, 0.0, 1.0, -1),
        )
        ops = [
            acquire,
            *(replace(op, first_page=1) for op in _map_ops(ref, [3])),
            c.RestoreOp(ref, 8, 4, 0, 0, 8, 0, 0),
        ]
        raw = _make_prefill_submit(1, 0, pos=4, ops=ops)
        done = engine.run_batch(c.decode_step_submit(raw))
        assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
        assert done.results[0].status == p.MemberStatus.FAULT
        assert engine.slots.require(ref).position == 4
        raw = _make_prefill_submit(2, 0, pos=4, ops=_map_ops(ref, [0]))
        assert engine.run_batch(c.decode_step_submit(raw)).results[0].status == p.MemberStatus.OK
    finally:
        engine.shutdown()


def test_swmr_request_cannot_cross_lane():
    import os

    from vllm.keel.runtime.tp_worker import _split_batches

    with pytest.raises(ValueError, match="geometry"):
        _TpSwmrChannel.create(2, fault_cap=0)
    ch, fd = _TpSwmrChannel.create(2, req_cap=4096, rep_cap=4096)
    try:
        for n in (-1, 4097):
            with pytest.raises(ValueError, match="request span"):
                ch.req_bytes_view(n, seq=1)
        with pytest.raises(ValueError, match="truncated"):
            list(_split_batches(b"\x01"))
    finally:
        ch.close()
        os.close(fd)


def test_invalid_page_size_and_token_span_do_not_advance_slot():
    engine = _setup_dry_engine_for_pipeline(_tiny_cfg())
    ref = c.SlotRef(0, 1)
    try:
        bad_plan = dict(engine.plan, execution=dict(engine.plan["execution"], page_tokens=0))
        with pytest.raises(ValueError, match="page_tokens"):
            engine.select(bad_plan)
        op = c.AcquireOp(
            ref, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
            c.GenerationSpec(4, 0, 8, 0.0, 1.0, -1),
        )
        submit = c.decode_step_submit(
            _make_prefill_submit(1, 0, ops=[op, *_map_ops(ref, [1])])
        )
        for ticket, tokens in enumerate(([1, 2, 3], [1, 2, 3, -1]), 1):
            bad = replace(submit.step, tokens=tokens)
            done = engine.run_batch(
                c.StepSubmit(ticket, submit.ops if ticket == 1 else [], bad)
            )
            assert done.results[0].status == p.MemberStatus.FAULT
            assert engine.slots.require(ref).position == 0
    finally:
        engine.shutdown()


def _make_shared_verify_rings(stack, tp_size: int, capacity: int = 8):
    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
    from vllm.keel.runtime.grammar import SharedVerifyGrammarArena

    vocab = 32 * tp_size
    max_rows = capacity * ops.MAX_VERIFY_WIDTH
    owner = SharedVerifyGrammarArena.create_owner(
        tp_size, capacity, max_rows, vocab, pin_memory=False
    )
    stack.callback(owner.close)
    arenas = [owner]
    for rank in range(1, tp_size):
        peer = SharedVerifyGrammarArena.attach_follower(
            owner.spec, rank, pin_memory=False
        )
        stack.callback(peer.close)
        arenas.append(peer)
    rings = []
    for arena in arenas:
        ring = VerifyMaskRing(capacity, 32, pin_memory=False, shared_arena=arena)
        stack.callback(ring.close)
        rings.append(ring)
    return rings


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "filtered_constrained",
        "pending_only_rank0",
        "empty_vs_nonempty_unconstrained",
    ],
)
def test_tp_shared_arena_schedule_checks_every_rank_and_detects_faults(
    tp_size: int, fault: str
):
    """Every TP rank participates in schedule agreement regardless of local constraint state."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    with ExitStack() as stack:
        from types import SimpleNamespace

        rings = _make_shared_verify_rings(stack, tp_size)
        engines = []
        for rank in range(tp_size):
            eng = _setup_dry_engine_for_pipeline(_tiny_cfg())
            stack.callback(eng.shutdown)
            ref0 = c.SlotRef(0, 1)
            ref1 = c.SlotRef(1, 1)
            acq0 = c.AcquireOp(
                ref0, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
                c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
            )
            acq1 = c.AcquireOp(
                ref1, 2, c.AttemptId(2, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
                c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1),
            )
            eng.run_batch(c.decode_step_submit(_make_prefill_submit(
                1, 0, ops=[acq0, *_map_ops(ref0, [0, 1])]
            )))
            eng.run_batch(c.decode_step_submit(_make_prefill_submit(
                2, 1, ops=[acq1, *_map_ops(ref1, [2, 3])]
            )))
            st0 = eng.slots.require(ref0)
            st1 = replace(
                eng.slots.require(ref1),
                constraint=dict(
                    activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                    trigger_token_ids=(21,),
                ),
            )
            eng.slots.install(st1)
            eng._mask_ring = rings[rank]
            if eng.verify_executor is None:
                eng.verify_executor = SimpleNamespace(constraint_eos_id=-1)
            engines.append((eng, st0, st1))

        verify_req = c.decode_step_submit(_make_verify_submit(3, 0, draft_ticket=2, pos=4))
        draft_req = c.decode_step_submit(_make_draft_submit(4, 0, producer_ticket=3, pos=4))
        m0 = verify_req.step.members[0]
        m1 = replace(m0, slot_ref=c.SlotRef(1, 1))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=tp_size))
        round3_barrier = threading.Barrier(tp_size, timeout=5)

        def run(rank: int):
            eng, st0, st1 = engines[rank]
            # Round 1: unconstrained batch on all ranks.
            eng._check_spec_schedule(3, verify_req.step, [(0, m0, st0, None)])
            # Round 2: mixed unconstrained + constrained batch on all ranks.
            eng._check_spec_schedule(
                4, draft_req.step, [(0, m0, st0, None), (1, m1, st1, None)]
            )
            round3_barrier.wait()
            # Round 3: fault injection or normal transition back to unconstrained + next ticket.
            if fault == "none":
                eng._check_spec_schedule(5, verify_req.step, [(0, m0, st0, None)])
                eng._check_spec_schedule(6, draft_req.step, [(0, m0, st0, None)])
                return rings[rank]._shared_arena._decision_seq
            if fault == "filtered_constrained":
                valid = (
                    [(0, m0, st0, None), (1, m1, st1, None)]
                    if rank == 0
                    else [(0, m0, st0, None)]
                )
                eng._check_spec_schedule(5, verify_req.step, valid)
            elif fault == "pending_only_rank0":
                try:
                    if rank == 0:
                        rings[rank]._pending = object()
                    eng._check_spec_schedule(5, verify_req.step, [(0, m0, st0, None)])
                finally:
                    if rank == 0:
                        rings[rank]._pending = None
            elif fault == "empty_vs_nonempty_unconstrained":
                valid = [(0, m0, st0, None)] if rank == 0 else []
                eng._check_spec_schedule(5, verify_req.step, valid)
            return rings[rank]._shared_arena._decision_seq

        jobs = [pool.submit(run, rank) for rank in range(tp_size)]
        if fault == "none":
            seqs = [job.result(timeout=5) for job in jobs]
            assert seqs == [4] * tp_size
        else:
            errors = []
            for job in jobs:
                with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
                    job.result(timeout=5)
                errors.append(exc_info.value)
            assert any("divergent" in str(e.__cause__ or e) for e in errors)
            assert all(r._shared_arena._decision_seq == 3 for r in rings)


def _setup_tp_overlapped_verify_engines(
    stack,
    monkeypatch,
    tp_size: int,
    *,
    thinking: bool,
    token_for_rank,
    on_post_draft_schedule=None,
):
    from vllm.keel.models.deepseek_v41.spec_verify import (
        SpecVerifyExecutor,
        SpecVerifyOutput,
    )

    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.engine.has_native_filtered_sampling",
        lambda: True,
    )

    class Event:
        def __init__(self):
            self.done = False

        def synchronize(self):
            self.done = True

        def query(self):
            return self.done

    class Verify(SpecVerifyExecutor):
        def __init__(self, *args, token_id: int, **kwargs):
            super().__init__(*args, **kwargs)
            self._token_id = token_id

        def execute(self, **kwargs):
            assert kwargs["async_d2h"]
            return SpecVerifyOutput(
                [], [], [], [], gpu_last_sampled_updated=True,
                d2h_pin=torch.tensor([[0], [self._token_id]], dtype=torch.int32),
                d2h_event=Event(),
            )

    class Pipeline(DeepSeekV41KeelEngine):
        def _execute_spec_draft(self, step, **kwargs):
            if on_post_draft_schedule is not None:
                on_post_draft_schedule(self._test_rank, self)
            member = step.members[0]
            event = Event()
            self._last_async_draft_count = len(step.members)
            tokens = [member.position, 23, 24]

            def finalize():
                return [
                    MemberResult(
                        slot=m.slot,
                        committed_pos=self.slots.get(m.slot).position,
                        tokens=tokens,
                    )
                    for m in step.members
                ]

            return PendingStepHandle(
                step=step,
                active_slots=frozenset(m.slot for m in step.members),
                d2h_event=event,
                finalize=finalize,
            )

    rings = _make_shared_verify_rings(stack, tp_size)
    engines = []
    for rank in range(tp_size):
        cfg = _tiny_cfg()
        eng = _setup_dry_engine_for_pipeline(cfg, Pipeline)
        stack.callback(eng.shutdown)
        eng._test_rank = rank
        ref = c.SlotRef(0, 1)
        acq = c.AcquireOp(
            ref, 1, c.AttemptId(1, 1, 1, 1, 1), p.ExecutionRole.GENERATE, 0,
            c.GenerationSpec(4, 0, 32, 0.0, 1.0, -1, eos_token_ids=[31]),
        )
        eng.run_batch(c.decode_step_submit(_make_prefill_submit(
            1, 0, ops=[acq, *_map_ops(ref, [0, 1, 2, 3])]
        )))
        st = replace(
            eng.slots.require(ref),
            draft_ticket=2,
            draft_width=3,
            draft_tokens=[10, 11, 12],
            last_sampled_token=9,
            in_thinking=thinking,
            thinking_end_token_id=21 if thinking else -1,
        )
        eng.slots.install(st)
        eng._mask_ring = rings[rank]
        eng.model = torch.nn.Identity()
        eng.verify_executor = Verify(
            cfg, eng.workspace, eng.model, eng.meta_builder, token_id=token_for_rank(rank)
        )
        eng.device = torch.device("cuda")
        eng.dry_run = False
        eng._slot_gpu_last_sampled[0] = eng._slot_gpu_draft_valid[0] = True
        engines.append(eng)
    return rings, engines


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "scenario",
    [
        "agree_ordinary",
        "agree_thinking_exit",
        "single_rank_eos",
        "single_rank_thinking_exit",
        "single_rank_redraft_pending",
        "single_rank_redraft_sequence",
    ],
)
def test_tp_overlapped_verify_redraft_detects_single_rank_divergence(
    monkeypatch, tp_size: int, scenario: str
):
    """Synchronized same-round redraft consensus detects single-rank EOS, thinking-exit, pending, and sequence faults."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    with ExitStack() as stack:
        # Synchronize all ranks after round 2 (draft schedule) returns so every rank
        # observes round 2 release before entering round 3 (redraft) consensus.
        post_draft_barrier = threading.Barrier(tp_size, timeout=5)
        injected_pending = scenario == "single_rank_redraft_pending"
        injected_seq = scenario == "single_rank_redraft_sequence"
        draft_calls = [0] * tp_size

        def on_post_draft(rank: int, eng):
            draft_calls[rank] += 1
            if draft_calls[rank] == 1:
                post_draft_barrier.wait()
                if rank == 0:
                    if injected_pending:
                        eng._mask_ring._pending = object()
                    elif injected_seq:
                        eng._mask_ring.sequence += 1

        def token_for_rank(rank: int) -> int:
            if scenario in ("agree_ordinary", "single_rank_redraft_pending", "single_rank_redraft_sequence"):
                return 22
            if scenario == "agree_thinking_exit":
                return 21
            if scenario == "single_rank_eos":
                return 31 if rank == 0 else 22
            return 21 if rank == 0 else 22

        rings, engines = _setup_tp_overlapped_verify_engines(
            stack,
            monkeypatch,
            tp_size,
            thinking=scenario in ("agree_thinking_exit", "single_rank_thinking_exit"),
            token_for_rank=token_for_rank,
            on_post_draft_schedule=on_post_draft,
        )

        verify_raw = _make_verify_submit(4, 0, draft_ticket=2, pos=4)
        draft_raw = _make_draft_submit(5, 0, producer_ticket=4, pos=4)
        next_verify_raw = _make_verify_submit(6, 0, draft_ticket=5, pos=5)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=tp_size))

        def run(rank: int):
            eng = engines[rank]
            try:
                eng.submit_pipelined_steps_raw([verify_raw])
                eng.submit_pipelined_steps_raw([draft_raw])
                eng.drain_pipelined_step_raw()
                if scenario in ("agree_ordinary", "agree_thinking_exit"):
                    eng.submit_pipelined_steps_raw([next_verify_raw])
                    eng.drain_pipelined_step_raw()
                return rings[rank]._shared_arena._decision_seq
            finally:
                if rank == 0 and injected_pending:
                    rings[rank]._pending = None
                eng.device = torch.device("cpu")
                eng.dry_run = True

        jobs = [pool.submit(run, rank) for rank in range(tp_size)]
        if scenario in ("agree_ordinary", "agree_thinking_exit"):
            seqs = [job.result(timeout=5) for job in jobs]
            # 1: verify(4), 2: draft(5), 3: redraft(5), 4: replay draft(5) if thinking_exit, +1: verify(6)
            expected = 5 if scenario == "agree_thinking_exit" else 4
            assert seqs == [expected] * tp_size
        else:
            errors = []
            for job in jobs:
                with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
                    job.result(timeout=5)
                errors.append(exc_info.value)
            assert any("divergent" in str(e.__cause__ or e) for e in errors)
            # Every rank completed round 1 (verify), round 2 (draft), and voted in round 3 (redraft).
            assert all(r._shared_arena._decision_seq == 3 for r in rings)


@pytest.mark.parametrize("tp_size", [4, 8])
def test_tp_overlapped_verify_redraft_early_abort_wakes_delayed_follower(
    monkeypatch, tp_size: int
):
    """When fast ranks abort on round 3 before a delayed follower reads round 2 release, all ranks exit safely."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    with ExitStack() as stack:
        rings, engines = _setup_tp_overlapped_verify_engines(
            stack,
            monkeypatch,
            tp_size,
            thinking=False,
            token_for_rank=lambda rank: 31 if rank == 0 else 22,
        )

        # Delay the last follower briefly right before entering round 2's check so
        # fast ranks can abort on round 3 while the delayed rank is still behind.
        delayed_rank = tp_size - 1
        orig_check = engines[delayed_rank]._check_spec_schedule
        delayed_calls = [0]

        def delayed_check(ticket, batch, valid):
            delayed_calls[0] += 1
            if delayed_calls[0] == 2:
                time.sleep(0.05)
            return orig_check(ticket, batch, valid)

        engines[delayed_rank]._check_spec_schedule = delayed_check

        verify_raw = _make_verify_submit(4, 0, draft_ticket=2, pos=4)
        draft_raw = _make_draft_submit(5, 0, producer_ticket=4, pos=4)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=tp_size))

        def run(rank: int):
            eng = engines[rank]
            try:
                eng.submit_pipelined_steps_raw([verify_raw])
                eng.submit_pipelined_steps_raw([draft_raw])
                eng.drain_pipelined_step_raw()
            finally:
                eng.device = torch.device("cpu")
                eng.dry_run = True

        jobs = [pool.submit(run, rank) for rank in range(tp_size)]
        errors = []
        for job in jobs:
            with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
                job.result(timeout=5)
            errors.append(exc_info.value)
        assert any("divergent" in str(e.__cause__ or e) for e in errors)
        # Every rank exits cleanly without stalling (either on round 2 early-abort or round 3 divergence).
        assert all(r._shared_arena._decision_seq in (2, 3) for r in rings)


@pytest.mark.parametrize("use_native", [False, True])
def test_decision_arena_checks_generation_abort_and_seq_overflow(monkeypatch, use_native: bool):
    """Decision checks must enforce generation, post-vote abort, and u64 sequence bounds."""
    import ctypes
    from vllm.keel.runtime import grammar as grammar_mod
    from vllm.keel.runtime.grammar import SharedVerifyGrammarArena, _load, _store

    if use_native and grammar_mod._native is None:
        pytest.skip("native grammar atomic library not loaded")
    if not use_native:
        if not hasattr(grammar_mod, "_atomic"):
            atomic = ctypes.CDLL("libatomic.so.1")
            atomic.__atomic_load_8.argtypes = (ctypes.c_void_p, ctypes.c_int)
            atomic.__atomic_load_8.restype = ctypes.c_uint64
            atomic.__atomic_store_8.argtypes = (
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_int,
            )
            atomic.__atomic_store_8.restype = None
            atomic.__atomic_compare_exchange_8.argtypes = (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_bool,
                ctypes.c_int,
                ctypes.c_int,
            )
            atomic.__atomic_compare_exchange_8.restype = ctypes.c_bool
            monkeypatch.setattr(grammar_mod, "_atomic", atomic, raising=False)
        monkeypatch.setattr(grammar_mod, "_native", None)

    # 1. Stale generation raises before releasing the round.
    arena0 = SharedVerifyGrammarArena.create_owner(2, 1, 4, 128, pin_memory=False)
    arena1 = SharedVerifyGrammarArena.attach_follower(arena0.spec, 1, pin_memory=False)
    try:
        base = arena0._base + arena0._off_decision
        digest = 0x123456789ABCDEF0
        _store(base + 64 + 8, digest)
        _store(base + 64, 1)
        _store(arena0._base, arena0.spec.generation + 1)
        with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
            arena0.check_decision_digest(1, "verify", digest)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert "stale verify grammar arena generation" in str(exc_info.value.__cause__)
        assert _load(base) == 0
    finally:
        arena1.close()
        arena0.close()

    # 2. Peer abort injected after entry check still blocks owner release.
    arena0 = SharedVerifyGrammarArena.create_owner(2, 1, 4, 128, pin_memory=False)
    arena1 = SharedVerifyGrammarArena.attach_follower(arena0.spec, 1, pin_memory=False)
    try:
        base = arena0._base + arena0._off_decision
        digest = 0xCAFEBABE12345678
        _store(base + 64 + 8, digest)
        _store(base + 64, 1)
        orig_check = arena0._check_abort
        calls = [0]

        def abort_after_entry():
            calls[0] += 1
            orig_check()
            if calls[0] == 1:
                arena1.abort()

        monkeypatch.setattr(arena0, "_check_abort", abort_after_entry)
        with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
            arena0.check_decision_digest(1, "verify", digest)
        assert "aborted" in str(exc_info.value.__cause__)
        assert _load(base) == 0
        assert calls[0] == (2 if use_native else 1)
    finally:
        arena1.close()
        arena0.close()

    # 3. Follower rechecks abort before accepting an already-released sequence.
    arena0 = SharedVerifyGrammarArena.create_owner(2, 1, 4, 128, pin_memory=False)
    arena1 = SharedVerifyGrammarArena.attach_follower(arena0.spec, 1, pin_memory=False)
    try:
        base = arena0._base + arena0._off_decision
        digest = 0x0F1E2D3C4B5A6978
        _store(base + 16, 1)
        _store(base, 1)
        orig_check = arena1._check_abort
        calls = [0]

        def abort_before_accept():
            calls[0] += 1
            orig_check()
            if calls[0] == 1:
                arena0.abort()

        monkeypatch.setattr(arena1, "_check_abort", abort_before_accept)
        with pytest.raises(RuntimeError, match="TP decision failed") as exc_info:
            arena1.check_decision_digest(1, "verify", digest)
        assert "aborted" in str(exc_info.value.__cause__)
        assert calls[0] == (2 if use_native else 1)
    finally:
        arena1.close()
        arena0.close()

    # 4. u64 sequence exhaustion aborts and raises OverflowError cleanly.
    arena0 = SharedVerifyGrammarArena.create_owner(2, 1, 4, 128, pin_memory=False)
    try:
        arena0._decision_seq = (1 << 64) - 1
        with pytest.raises(OverflowError, match="exhausted"):
            arena0.check_decision_digest(1, "verify", 0x1111)
        assert _load(arena0._base + 8) != 0
    finally:
        arena0.close()
