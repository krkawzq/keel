# SPDX-License-Identifier: Apache-2.0
"""Nonblocking host polling, decode handoff and disjoint two-step overlap."""

from __future__ import annotations

import asyncio
import dataclasses
import os
import socket
import struct
import time
from collections import deque
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.shm_ring import get_fast_ipc
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
)
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.sampling import (
    FusedSamplingBuffers,
    has_native_filtered_sampling,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
)
from vllm.keel.runtime.coordinator import (
    EngineCoordinator,
    _peek_step_mode_and_members,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState
from vllm.keel.runtime.tp_worker import (
    TpEngineProxy,
    _raw_step_done_requires_sync_confirm,
)

CUDA_AVAILABLE = torch.cuda.is_available()
REQUIRES_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.get_device_capability()[0] >= 9
        and has_native_filtered_sampling()
    ),
    reason="Requires Hopper (SM90+) GPU with native filtered sampling ops",
)
NONCE = "0123456789abcdef0123456789abcdef"


def _tiny_cfg(
    *,
    vocab_size: int = 2048,
    hidden_size: int = 256,
    num_draft_layers: int = 1,
    max_context: int = 131072,
    dspark_markov_rank: int = 16,
) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "text_config": {
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "num_hidden_layers": 4,
                "n_mtp_layers": num_draft_layers,
                "num_attention_heads": 4,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 32,
                "o_lora_rank": 32,
                "o_groups": 1,
                "index_n_heads": 4,
                "index_head_dim": 64,
                "index_topk": 2048,
                "sliding_window": 128,
                "max_position_embeddings": max_context,
                "compress_ratios": [0, 0, 2, 1],
                "kv_source_layer_ids": [2, 3],
                "index_source_layer_ids": [2, 3],
                "dspark_target_layer_ids": [1, 2, 3],
                "dspark_markov_rank": dspark_markov_rank,
                "max_spec_tokens": 4,
            }
        },
        page_tokens=64,
    )


def _make_plan(offer: dict, *, strict_cg: bool = False) -> dict:
    return dict(
        identity=offer["identity"],
        execution=offer["execution_options"][0],
        roles=offer["roles"],
        cache=offer["cache_options"][0],
        backing=offer["backing_options"][0],
        movement=offer["movement_options"][0],
        generation=offer["generation"],
        aux=offer["aux"],
        limits=offer["limits"],
        extensions=offer["extensions"],
        resources=dict(
            strict_graph_capture=strict_cg,
            allow_eager_fallback_shapes=[],
            requires_kv_preservation=False,
            reserved_private_peak_bytes=0,
        ),
    )


def _gen_spec(
    prompt_len: int = 16,
    max_new: int = 32,
    seed: int = 1,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    ext: bytes = b"",
) -> c.GenerationSpec:
    return c.GenerationSpec(
        prompt_len=prompt_len,
        max_new_tokens=max_new,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        ext=ext,
    )


def _attach_pools(
    eng: DeepSeekV41KeelEngine, *, num_pages: int = 64, num_snaps: int = 16
) -> None:
    ws = eng.workspace
    cfg = eng.cfg
    dev = eng.device
    assert ws is not None and cfg is not None
    mla_parts, idx_parts = [], []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(
            torch.zeros(
                (num_pages, rpp * cfg.mla_bytes_per_token),
                dtype=torch.uint8,
                device=dev,
            )
        )
        idx_parts.append(
            torch.zeros(
                (num_pages, rpp * cfg.index_k_bytes_per_token),
                dtype=torch.uint8,
                device=dev,
            )
        )
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)
    snap_pool = torch.zeros(
        (num_snaps, ws.snapshot_layout.total_bytes), dtype=torch.uint8, device=dev
    )
    ws.bind_swa_state_pool(snap_pool)

    for rid, kind, count in (
        (1, KIND_MLA_LATENT, num_pages),
        (2, KIND_INDEX_K, num_pages),
        (3, KIND_SWA_STATE, num_snaps),
    ):
        cov = p.Coverage.HANDOFF if kind == KIND_SWA_STATE else p.Coverage.EVERY_PAGE
        spec = SimpleNamespace(
            region_id=rid,
            region_gen=1,
            kind=kind,
            rank=0,
            coverage=cov,
            storage=p.CacheStorage.FIXED,
            slot_count=count,
            backing_extent=count * 4096,
            offset=0,
            access=p.AccessRights(True, True),
            packing="",
        )
        eng._attached_pools[rid] = SimpleNamespace(spec=spec, kind=kind)
        eng._pool_by_kind[kind] = rid


def _make_spec_submit(
    ticket: int,
    slots: list[int],
    *,
    mode: p.ExecMode,
    producer_ticket: int,
    pos: int = 16,
    width: int = 4,
    ops: list | None = None,
    flags: int = p.MEMBER_FLAG_DEPENDENT_POS,
) -> bytes:
    action = p.StepAction.DRAFT if mode == p.ExecMode.SPEC_DRAFT else p.StepAction.VERIFY
    kind = (
        p.ChainResultKind.LAST_SAMPLED
        if mode == p.ExecMode.SPEC_DRAFT
        else p.ChainResultKind.DRAFT_PROPOSAL
    )
    rows_per = width if mode == p.ExecMode.SPEC_DRAFT else width + 1
    members = [
        c.StepMember(
            slot_ref=c.SlotRef(s, 1),
            action=action,
            input_source=p.InputSource.CHAINED,
            chained=c.ChainedInput(c.SlotRef(s, 1), producer_ticket, kind),
            spec_width=width,
            max_output=rows_per,
            position=pos,
            protected_prefix_end=0,
            flags=flags,
            tokens_offset=0,
            tokens_len=0,
            ext_offset=0,
            ext_len=0,
        )
        for s in slots
    ]
    batch = c.StepBatch(
        shape=p.StepShape(mode, len(slots), len(slots) * rows_per, 0, width, 0),
        verify_width=None,
        physical_row_budget=len(slots) * rows_per,
        members=members,
        tokens=[],
        step_ext_bytes=0,
        ext=b"",
    )
    return c.encode_step_submit(c.StepSubmit(ticket=ticket, ops=ops or [], step=batch))


@pytest.mark.parametrize("mode", [p.ExecMode.SPEC_DRAFT, p.ExecMode.SPEC_VERIFY])
def test_chained_batch_survives_swmr_lane_reuse(mode):
    slots = list(reversed(range(96)))
    raw = _make_spec_submit(2**40, slots, mode=mode, producer_ticket=2**40 - 1)
    lane = bytearray(raw)
    with memoryview(lane) as view:
        submit, touched = DeepSeekV41KeelEngine.prepare_pipeline_metadata(view)
    lane.clear()
    assert touched == set(slots)
    assert c.encode_step_submit(submit) == raw

    # A corrupt final row must invalidate the entire ticket.
    size = c.KEEL_STEP_MEMBER_BYTES
    duplicate = raw[:-size] + raw[-2 * size : -size]
    for bad in (raw[:-1], raw[:-1] + b"\x01", duplicate):
        with pytest.raises(ValueError):
            DeepSeekV41KeelEngine.prepare_pipeline_metadata(bad)


def test_prepared_draft_revalidates_live_producer_and_mapping():
    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=16, max_batch_tokens=128, dry_run=True,
        enable_draft=True, device="cpu",
    )
    engine.load_weights()
    try:
        engine.select(_make_plan(engine.offer(NONCE)))
        raw = _make_spec_submit(
            10, list(range(16)), mode=p.ExecMode.SPEC_DRAFT, producer_ticket=9
        )
        prepared, _ = engine.prepare_pipeline_metadata(raw)
        member = prepared.step.members[0]
        state = engine.slots.build(
            c.AcquireOp(
                member.slot_ref, 1, c.AttemptId(1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(),
            ),
            engine,
        )
        state.position, state.generated, state.producer = 16, 1, 9
        engine.slots.install(state)
        for kind in (KIND_MLA_LATENT, KIND_INDEX_K):
            state.mappings.map_pages(c.MapPagesOp(
                state.ref, kind, kind + 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, [0],
            ))
        state.mappings.refresh_common_rw(engine.page_kinds)
        assert engine._member(member, prepared.step)[2].position == 16
        state.producer = 8
        with pytest.raises(LookupError):
            engine._member(member, prepared.step)
        state.producer = 9
        state.position = engine.page_tokens
        with pytest.raises(KeyError):
            engine._member(member, prepared.step)
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# (1): Deferred SWMR Confirmation & Peer Error Propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_swmr_gc_tail_is_aligned_and_optional(tp):
    from vllm.keel.ipc.shm_ring import create_sealed_memfd, get_atomic_lib
    from vllm.keel.runtime.tp_worker import _TpSwmrChannel

    ch, fd = _TpSwmrChannel.create(tp, req_cap=67, rep_cap=71, fault_cap=257)
    try:
        end = ch.fault_data_off + 2 * tp * ch.fault_cap
        ch._mm[end - 1] = 37
        peer = _TpSwmrChannel.attach(os.dup(fd), tp)
        try:
            atomic = get_atomic_lib()
            for rank in range(tp):
                addr = peer.gc_word(rank)
                assert addr % 8 == 0
                assert addr - peer.base_addr == (end + 7) // 8 * 8 + rank * 8
                atomic.store_u64(addr, rank + 1)
            assert [atomic.load_u64(ch.gc_word(i)) for i in range(tp)] == list(
                range(1, tp + 1)
            )
            assert ch._mm[end - 1] == 37
        finally:
            peer.close()

        for lanes in (1, 2):
            size = ch.fault_data_off + lanes * tp * ch.fault_cap
            old_fd = create_sealed_memfd("tp-test", size)
            header = bytearray(ch._mm[:64])
            if lanes == 1:
                struct.pack_into("<QQ", header, 48, 0, 0)
            os.pwrite(old_fd, header, 0)
            old = _TpSwmrChannel.attach(old_fd, tp)
            try:
                assert old.gc_word(0) is None
                with pytest.raises(ValueError):
                    old.gc_word(tp)
            finally:
                old.close()
    finally:
        os.close(fd)
        ch.close()


def test_tracer_preserves_replay_boundary_and_launch_counters(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from vllm.keel.runtime.tp_worker import _StepBubbleTracer

    ticks = iter(range(32))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            self.tick = next(ticks)

        def query(self):
            return True

        def elapsed_time(self, other):
            return (other.tick - self.tick) * 0.125

    class Graph:
        def replay(self):
            pass

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    runner = CudaGraphBucketRunner(torch.device("cpu"))
    tracer = _StepBubbleTracer(str(tmp_path), flush_watermark=1)
    try:
        runner.record_eager_fallback(p.ExecMode.DECODE, 1, "test")
        first = tracer.begin_step(batch=c.StepSubmit(1), engine=runner)
        first.launch(first.replay, Graph())
        runner.reset_runtime_counters()
        runner.record_eager_fallback(p.ExecMode.DECODE, 1, "test")
        tracer.begin_local_receipt()
        tracer.end_step(first)
        assert tracer.flush() == 0
        tracer.finish_local_receipt()
        assert tracer.flushed_records == 1
        second = tracer.begin_step(batch=c.StepSubmit(2), engine=runner)
        runner.reset_runtime_counters()
        runner.record_eager_fallback(p.ExecMode.DECODE, 1, "test")
        second.launch(second.replay, Graph())
        tracer.end_step(second, swmr_wait_us=12.5)
        tracer.end_step(tracer.begin_step(batch=c.StepSubmit(3)))
        third = tracer.begin_step(batch=c.StepSubmit(4))
        third.launch(third.replay, Graph())
        tracer.end_step(third)
    finally:
        tracer.close()
    rows = [json.loads(s) for s in Path(tracer.trace_path).read_text().splitlines()]
    assert [r["eager_fb"] for r in rows] == [0, 1, 0, 0]
    assert [r["gpu_bubble_us"] for r in rows] == [None, 375, None, None]
    assert rows[1]["swmr_wait_us"] == 12.5
    assert rows[1]["gpu_replay_us"] == 125
    assert not tracer._event_pool and tracer._prev_replay_end is None


def test_record272_only_async_jobs_advance_the_input_lane():
    from vllm.keel.models.deepseek_v41.engram import KeelEngramController

    class Lookup:
        def __init__(self):
            self.pending = None
            self.slab = None

        def submit_async(self, starts, pos, lb, tokens, rows, mask, ready, seq, **kw):
            assert self.pending is None
            pointers = (rows.data_ptr(), mask.data_ptr(), ready.data_ptr())
            if self.slab is None:
                self.slab = pointers
            assert pointers == self.slab
            if tokens[0] < 0:
                raise RuntimeError("submission failed")
            if tokens[0] == 0:
                rows.zero_()
                ready.fill_(seq)
                return 0
            self.pending = (rows, tokens[0])
            return tokens[0]

        def wait_async(self, job_id):
            rows, value = self.pending
            assert job_id == value
            rows.fill_(value)
            self.pending = None

    ctrl = KeelEngramController(
        _tiny_cfg(), None, max_batch_tokens=8, device=torch.device("cpu")
    )
    lookup = Lookup()

    def submit(value):
        return ctrl.begin_async_record272_step(
            [0, 1], [0], [-1] * 3, [value], lookup=lookup
        )

    assert submit(3) == 3 and ctrl.record272_input_lane == 1
    with pytest.raises(RuntimeError, match="submission failed"):
        submit(-1)
    assert ctrl.record272_input_lane == 1
    assert ctrl._rec272_rows_pin[0, 0, 0, 0].item() == 3
    assert ctrl._rec272_target_seq_pin.item() == 0
    assert submit(0) == 0 and ctrl.record272_input_lane == 1
    assert submit(7) == 7 and ctrl.record272_input_lane == 0
    ctrl.wait_async_record272_step()
    assert ctrl._rec272_rows_pin[0, 0, 0, 0].item() == 7


def test_shared_verify_tail_reuse_rejects_stale_sequences_and_slot_epochs():
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
    from vllm.keel.runtime.grammar import SharedVerifyGrammarArena

    owner = SharedVerifyGrammarArena.create_owner(2, 1, 6, 128, pin_memory=False)
    with ExitStack() as stack:
        stack.callback(owner.close)
        peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        rings = [
            VerifyMaskRing(1, 64, pin_memory=False, shared_arena=a)
            for a in (owner, peer)
        ]
        for ring in rings:
            stack.callback(ring.close)
        state = SlotState(0, SamplingParams(), 8, ref=c.SlotRef(0, 1))
        for seq in range(1, len(rings[0].slots) + 2):
            for rank, ring in enumerate(rings):
                buf = ring.arm_verify_overlap(seq, [state], [2], rank * 64, 64)
                assert ring.has_pending_row(state, 2)
                assert buf.bitmask_ready_seq.item() == seq
            assert peer.tail_ready(seq)
            rings[1].acknowledge_retired(seq)
        with pytest.raises(ValueError, match="stale"):
            owner.publish_tail(1)
        peer.ack_slot(1)
        owner.wait_slot_free(seq + len(rings[0].slots), timeout_s=0)
        state.restore_epoch += 1
        assert not any(ring.has_pending_row(state, 2) for ring in rings)
        owner.abort()
        with pytest.raises(RuntimeError, match="aborted"):
            peer.tail_ready(seq)


def test_raw_step_done_requires_sync_confirm_scanner() -> None:
    ref0 = c.SlotRef(0, 1)
    ref1 = c.SlotRef(1, 1)

    normal = c.encode_step_done(
        c.StepDone(
            ticket=10,
            results=[
                c.StepMemberResult(
                    ref0,
                    17,
                    2,
                    None,
                    p.MemberStatus.OK,
                    0,
                    [11, 22, 33],
                    [
                        c.ScoreEntry(-0.5, [(11, -0.5), (12, -1.2)]),
                        c.ScoreEntry(-0.3, [(22, -0.3)]),
                        c.ScoreEntry(-0.1, []),
                    ],
                ),
                c.StepMemberResult(ref1, 20, 0, None, p.MemberStatus.OK, 0, [44]),
            ],
        )
    )
    assert _raw_step_done_requires_sync_confirm(normal) is False
    assert _raw_step_done_requires_sync_confirm(normal[:-1])

    # A different slot's successful Restore can retire alongside these tokens.
    restored = c.decode_step_done(normal)
    restored.op_statuses.append(c.OpStatus(0, c.SlotRef(7, 3), p.OpStatusKind.OK, 0))
    assert _raw_step_done_requires_sync_confirm(c.encode_step_done(restored))

    finished = c.encode_step_done(
        c.StepDone(
            ticket=11,
            results=[
                c.StepMemberResult(
                    ref0, 18, 0, p.FinishReason.EOS, p.MemberStatus.OK, 0, [2]
                )
            ],
        )
    )
    assert _raw_step_done_requires_sync_confirm(finished) is True

    faulted = c.encode_step_done(
        c.StepDone(
            ticket=12,
            results=[
                c.StepMemberResult(
                    ref0, 18, 0, None, p.MemberStatus.FAULT, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            ],
        )
    )
    assert _raw_step_done_requires_sync_confirm(faulted) is True

    skipped = c.encode_step_done(
        c.StepDone(
            ticket=13,
            results=[
                c.StepMemberResult(ref0, 18, 0, None, p.MemberStatus.SKIPPED, 0)
            ],
        )
    )
    assert _raw_step_done_requires_sync_confirm(skipped) is True

    op_failed = c.encode_step_done(
        c.StepDone(
            ticket=14,
            op_statuses=[
                c.OpStatus(
                    0, ref0, p.OpStatusKind.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            ],
        )
    )
    assert _raw_step_done_requires_sync_confirm(op_failed) is True

    with_write = c.encode_step_done(
        c.StepDone(
            ticket=15,
            op_statuses=[c.OpStatus(0, ref0, p.OpStatusKind.OK, 0)],
            writes=[c.WriteReceipt(0, ref0, 0, KIND_SWA_STATE, 4096)],
        )
    )
    assert _raw_step_done_requires_sync_confirm(with_write) is True


def test_deferred_result_cannot_relabel_another_slots_tokens():
    from vllm.keel.models.deepseek_v41.kernel_types import MemberResult

    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=4, dry_run=True, device="cpu"
    )
    states = [
        SlotState(s, SamplingParams(), 8, ref=c.SlotRef(s, 2)) for s in (3, 1)
    ]
    valid = [(i, None, st, None) for i, st in enumerate(states)]
    outputs = [MemberResult(s, 9, tokens=[100 + s]) for s in (1, 3)]
    with pytest.raises(RuntimeError, match="slot mismatch"):
        list(engine._finish_members(valid, outputs))
    with pytest.raises(RuntimeError, match="slot mismatch"):
        engine._finish_members(valid, outputs).retire_local(1)


@pytest.mark.parametrize("tickets", [(), (2,), (1, 1)])
def test_direct_proxy_rejects_missing_wrong_or_duplicate_receipts(tickets):
    from vllm.keel.models.dummy import DummyModelEngine

    class BadReceipts(DummyModelEngine):
        def run_batches_raw_pipelined(self, raw, *, tracer=None):
            return [c.encode_step_done(c.StepDone(t)) for t in tickets]

    proxy = TpEngineProxy("dummy", direct_engine=BadReceipts())
    try:
        raw = c.encode_step_submit(c.StepSubmit(1, [c.ReleaseOp(c.SlotRef(0, 1))]))
        with pytest.raises(RuntimeError, match="TP receipt ticket"):
            proxy.run_batch_raw(raw)
        assert not proxy.health()[0]
    finally:
        proxy.shutdown(False)


def test_draining_shutdown_delivers_last_pending_ticket(monkeypatch):
    from threading import Event

    from tests.keel.helpers.coordinator import batch, member, session
    from vllm.keel.models.dummy import DummyModelEngine

    submitted = Event()

    class DelayedEngine(DummyModelEngine):
        pending_ticket = None

        def submit_pipelined_steps_raw(self, raw):
            self.pending_ticket = c.decode_step_submit(raw[0]).ticket
            submitted.set()
            return []

        def has_pending_step(self):
            return self.pending_ticket is not None

        def is_pending_step_ready(self):
            return False

        def poll_pipelined_step_raw(self):
            return []

        def drain_pipelined_step_raw(self):
            if self.pending_ticket is None:
                return []
            ticket, self.pending_ticket = self.pending_ticket, None
            return [c.encode_step_done(c.StepDone(ticket))]

    monkeypatch.setenv("KEEL_STEP_BUBBLE_TRACE_DIR", "0")
    with session(TpEngineProxy("dummy", direct_engine=DelayedEngine())) as master:
        master.select()
        master.bind()
        master.activate()
        step = batch(member(p.StepAction.DECODE), p.ExecMode.DECODE)
        master.submit(c.StepSubmit(1, [], step))
        assert submitted.wait(5)
        master.call("shutdown", "shutdown_ack", drain=True)
        assert master.pop().ticket == 1


def test_deferred_swmr_confirmation_and_peer_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal in-flight steps defer peer SWMR confirmation to the next publish_req,
    while finish/write/fault/idle confirm synchronously and peer errors surface without hang."""
    (tmp_path / "sitecustomize.py").write_text(
        """
import os
import time
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import register_engine

class PipeStepTestEngine(DummyModelEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending = None
        self._ready = True
        self._rank = 0

    @classmethod
    def from_kwargs(cls, **kwargs):
        eng = cls()
        eng._rank = int(kwargs.get("rank", 0))
        return eng

    def has_pending_step(self) -> bool:
        return self._pending is not None

    def pending_step_requires_tp_confirm(self) -> bool:
        return self._pending is not None and self._pending[0] == 64

    def is_pending_step_ready(self) -> bool:
        return self._ready

    def submit_pipelined_steps_raw(self, raw):
        out = []
        for item in raw:
            sub = c.decode_step_submit(item)
            if sub.ticket == 100:
                open(os.path.join(os.path.dirname(__file__), "launched100"), "w").close()
            if self._rank > 0 and sub.ticket == 99:
                raise RuntimeError("injected peer failure on ticket 99")
            if self._rank > 0 and sub.ticket == 98:
                out.append(c.encode_step_done(c.StepDone(97)))
            if self._rank > 0 and sub.ticket == 97:
                deadline = time.monotonic() + 20
                while not os.path.exists(os.path.join(os.path.dirname(__file__), "resume")):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("test worker release timed out")
                    time.sleep(0.01)
            if self._rank > 0 and sub.ticket == 50:
                release = os.path.join(os.path.dirname(__file__), "release50")
                deadline = time.monotonic() + 5
                while not os.path.exists(release):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("ticket 50 ACK was not deferred")
                    time.sleep(0.001)
            if self._pending is not None:
                prev_ticket, prev_finish = self._pending
                res = c.StepMemberResult(
                    c.SlotRef(0, 1),
                    prev_ticket + 1,
                    0,
                    p.FinishReason.EOS if prev_finish else None,
                    p.MemberStatus.OK,
                    0,
                    [7],
                )
                statuses = (
                    [c.OpStatus(0, c.SlotRef(1, 1), p.OpStatusKind.OK, 0)]
                    if prev_ticket == 62 else []
                )
                out.append(c.encode_step_done(c.StepDone(
                    prev_ticket, op_statuses=statuses, results=[res]
                )))
            self._pending = (sub.ticket, sub.ticket == 60)
            self._ready = False
        return out

    def submit_pipelined_steps_raw_no_encode(self, raw):
        self.submit_pipelined_steps_raw(raw)

    def drain_pipelined_step_raw(self):
        if self._pending is None:
            return []
        prev_ticket, prev_finish = self._pending
        self._pending = None
        self._ready = True
        res = c.StepMemberResult(
            c.SlotRef(0, 1),
            prev_ticket + 1,
            0,
            p.FinishReason.EOS if prev_finish else None,
            p.MemberStatus.OK,
            0,
            [7],
        )
        return [c.encode_step_done(c.StepDone(prev_ticket, results=[res]))]

    def drain_pipelined_step_raw_no_encode(self):
        self.drain_pipelined_step_raw()

register_engine("handoff_pipe_test", PipeStepTestEngine.from_kwargs)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("KEEL_STEP_BUBBLE_TRACE_DIR", "0")
    monkeypatch.setenv("KEEL_TP_SWMR_DEFERRED_CONFIRM", "1")
    monkeypatch.delenv("KEEL_TP_VERIFY_DIGEST", raising=False)

    # Also register the test engine in the parent process for in_process_rank0=True.
    import importlib.util

    spec = importlib.util.spec_from_file_location("handoff_pipe_site", tmp_path / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fast = get_fast_ipc()
    assert fast is not None
    assert hasattr(fast, "tp_shm_try_wait_all_done")

    def _raw(ticket: int) -> bytes:
        from tests.keel.helpers.coordinator import batch, member

        return c.encode_step_submit(
            c.StepSubmit(
                ticket=ticket,
                ops=[c.ReleaseOp(c.SlotRef(1, 1))] if ticket == 62 else [],
                step=batch(member(p.StepAction.DECODE), p.ExecMode.DECODE),
            )
        )

    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True, in_process_rank0=True, rpc_timeout_s=15
    )
    try:
        # Wait for worker subprocess startup before timing steady-state SWMR overlap.
        ok, _ = proxy.health()
        assert ok

        # Ticket 1: initial pending step (raw_out == []).
        assert proxy.submit_pipelined_steps_raw([_raw(1)]) == []
        # The submit-side probe may already have consumed this ACK.
        deadline_r1 = time.monotonic() + 2.0
        while proxy._swmr_unconfirmed and time.monotonic() < deadline_r1:
            proxy._poll_unconfirmed_swmr_nonblocking()
            if proxy._swmr_unconfirmed:
                time.sleep(0.001)
        assert len(proxy._swmr_unconfirmed) == 0

        # An ordinary predecessor can retire while a peer is gated on ticket 50.
        try:
            out50 = proxy.submit_pipelined_steps_raw([_raw(50)])
            assert [c.decode_step_done(b).ticket for b in out50] == [1]
            assert len(proxy._swmr_unconfirmed) == 1
        finally:
            (tmp_path / "release50").touch()

        # Ticket 60: retires ticket 50 (normal), installs ticket 60 (marked finish).
        out60 = proxy.submit_pipelined_steps_raw([_raw(60)])
        assert [c.decode_step_done(b).ticket for b in out60] == [50]
        assert all(seq == proxy._swmr_seq for seq, _, _ in proxy._swmr_unconfirmed)

        # Ticket 61: retires ticket 60 (FinishReason.EOS) -> MUST confirm synchronously!
        out61 = proxy.submit_pipelined_steps_raw([_raw(61)])
        assert [c.decode_step_done(b).ticket for b in out61] == [60]
        assert len(proxy._swmr_unconfirmed) == 0

        out62 = proxy.submit_pipelined_steps_raw([_raw(62)])
        assert [c.decode_step_done(b).ticket for b in out62] == [61]
        assert not proxy._swmr_unconfirmed
        out63 = proxy.submit_pipelined_steps_raw([_raw(63)])
        receipt = c.decode_step_done(out63[0])
        assert receipt.ticket == 62 and receipt.op_statuses[0].status == p.OpStatusKind.OK
        assert not proxy._swmr_unconfirmed

        # Either submit's probe or a subsequent idle poll can observe the fault.
        with pytest.raises(
            RuntimeError,
            match=r"TP failed on rank 1: RuntimeError@sitecustomize\.py:",
        ):
            out99 = proxy.submit_pipelined_steps_raw([_raw(99)])
            assert [c.decode_step_done(b).ticket for b in out99] == [63]
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                proxy.poll_pipelined_step_raw()
                time.sleep(0.002)
        assert proxy._transport_failed
        with pytest.raises(BrokenPipeError, match="transport failed"):
            proxy.submit_pipelined_steps_raw([_raw(100)])
    finally:
        proxy.shutdown(drain=False)

    # A pending asynchronous publication requires confirmation even for
    # a nonterminal result with deferred SWMR confirmation enabled.
    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True,
        in_process_rank0=True, rpc_timeout_s=15,
    )
    try:
        assert proxy.health()[0]
        assert proxy.submit_pipelined_steps_raw([_raw(64)]) == []
        with pytest.raises(
            RuntimeError,
            match=r"TP failed on rank 1: RuntimeError@sitecustomize\.py:",
        ):
            proxy.submit_pipelined_steps_raw([_raw(99)])
        assert proxy._transport_failed
    finally:
        proxy.shutdown(drain=False)

    # Rank zero can retire a normal result while a peer fails its successor.
    # The caller must not receive that result before the peer error is known.
    monkeypatch.delenv("KEEL_TP_SWMR_DEFERRED_CONFIRM")
    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True, in_process_rank0=True, rpc_timeout_s=15
    )
    try:
        assert proxy.health()[0]
        assert proxy.submit_pipelined_steps_raw([_raw(1)]) == []
        with pytest.raises(
            RuntimeError,
            match=r"TP failed on rank 1: RuntimeError@sitecustomize\.py:",
        ):
            proxy.submit_pipelined_steps_raw([_raw(99), _raw(100)])
        assert not (tmp_path / "launched100").exists()
        assert proxy._transport_failed
    finally:
        proxy.shutdown(drain=False)

    monkeypatch.setenv("KEEL_TP_SWMR_DEFERRED_CONFIRM", "1")
    # Both a live peer and the local GPU event can stall on a collective.
    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True, in_process_rank0=True, rpc_timeout_s=5
    )
    try:
        assert proxy.health()[0]
        assert proxy.submit_pipelined_steps_raw([_raw(97)]) == []
        deadline = time.monotonic() + 8
        with pytest.raises(TimeoutError, match="SWMR seq"):
            while time.monotonic() < deadline:
                proxy.poll_pipelined_step_raw()
                time.sleep(0.01)
        assert proxy._transport_failed
    finally:
        (tmp_path / "resume").touch()
        proxy.shutdown(drain=False)

    # A remote rank zero retires one predecessor per submit and the tail on drain.
    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True, in_process_rank0=False, rpc_timeout_s=15
    )
    try:
        assert proxy.health()[0]
        out = proxy.submit_pipelined_steps_raw([_raw(1), _raw(2)])
        assert [c.decode_step_done(b).ticket for b in out] == [1]
        assert proxy.has_pending_step()
        out = proxy.drain_pipelined_step_raw()
        assert [c.decode_step_done(b).ticket for b in out] == [2]
        assert not proxy.has_pending_step()
    finally:
        proxy.shutdown(drain=False)

    # A peer can retire a receipt while rank zero still has no output.
    monkeypatch.setenv("KEEL_TP_VERIFY_DIGEST", "1")
    proxy = TpEngineProxy(
        "handoff_pipe_test", tp_size=2, use_shm=True, in_process_rank0=True, rpc_timeout_s=15
    )
    try:
        assert proxy.health()[0]
        with pytest.raises(RuntimeError, match="divergent rank 1"):
            proxy.submit_pipelined_steps_raw([_raw(98)])
    finally:
        proxy.shutdown(drain=False)


# ---------------------------------------------------------------------------
# (2): Adaptive Small-Batch Spin, No Double Pop, Yield Cadence
# ---------------------------------------------------------------------------


def test_adaptive_small_batch_spin_and_no_double_pop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KEEL_COORDINATOR_SPIN_US", raising=False)
    monkeypatch.delenv("KEEL_IPC_SPIN_US", raising=False)
    monkeypatch.delenv("KEEL_COORDINATOR_SMALL_BATCH_SPIN_US", raising=False)
    monkeypatch.delenv("KEEL_COORDINATOR_YIELD_EVERY", raising=False)

    raw_b4 = _make_spec_submit(2, [0, 1, 2, 3], mode=p.ExecMode.SPEC_VERIFY, producer_ticket=1)
    mode_b4, cnt_b4 = _peek_step_mode_and_members(raw_b4)
    assert mode_b4 == p.ExecMode.SPEC_VERIFY
    assert cnt_b4 == 4

    raw_ops = _make_spec_submit(
        3, [0, 1], mode=p.ExecMode.SPEC_DRAFT, producer_ticket=2,
        ops=[c.ReleaseOp(c.SlotRef(5, 1))],
    )
    mode_ops, cnt_ops = _peek_step_mode_and_members(raw_ops)
    assert mode_ops == p.ExecMode.SPEC_DRAFT
    assert cnt_ops == 2

    class _PipeEngine:
        def __init__(self) -> None:
            self.pending = True
            self.submitted: list[bytes] = []

        def has_pending_step(self) -> bool:
            return self.pending

        def is_pending_step_ready(self) -> bool:
            return False

        def submit_pipelined_steps_raw(self, steps):
            self.submitted.extend(steps)
            return []

        def poll_pipelined_step_raw(self):
            return []

        def drain_pipelined_step_raw(self):
            self.pending = False
            return []

        def shutdown(self, drain=False):
            pass

        def on_session_inactive(self):
            pass

    pop_calls: list[int] = []
    spin_slices: list[int] = []

    class _Reader:
        def __init__(self, items: list[tuple[int, int, bytes]]) -> None:
            self._items = deque(items)

        def has_data(self) -> bool:
            return bool(self._items)

        def try_pop_many_raw(self, n: int):
            pop_calls.append(n)
            out = []
            while self._items and len(out) < n:
                out.append(self._items.popleft())
            return out

        def spin_wait_data(self, us: int) -> bool:
            spin_slices.append(us)
            return False

        def arm_data_wait(self) -> bool:
            return False

    class _Writer:
        max_payload = 1 << 20

        def try_push(self, tag, flags, data):
            return True

    eng = _PipeEngine()
    reader = _Reader([(sc.RING_TAG_STEP_SUBMIT, 0, raw_b4)])
    conn = SimpleNamespace(_cmd_reader=reader, _evt_writer=_Writer())
    coord = EngineCoordinator(eng, conn)
    coord.plan = {
        "execution": {"device_cursor_resolution": True},
        "limits": {"max_unretired_tickets": 4},
        "aux": {"independent_execution": False},
    }
    assert coord.spin == 150
    assert coord.small_batch_spin == 450
    assert coord._hot_yield_every == 64

    # Persistent-pipe engine MUST call try_pop_many_raw ONLY ONCE (no double pop!).
    assert coord._data() is True
    assert len(pop_calls) == 1
    assert coord._last_step_members == 4

    # Verify spin budget extends to >= 450 us when engine_pending and B <= 16.
    async def _measure_spin_budget(batch_members: int) -> int:
        spin_slices.clear()
        s1, s2 = socket.socketpair()
        rfd_r, rfd_w = os.pipe()
        s1.setblocking(False)
        s2.setblocking(False)
        coord._last_step_members = batch_members
        coord.state = p.SessionState.ACTIVE
        coord.conn = SimpleNamespace(
            _control=s1,
            _ring_fd=rfd_r,
            _cmd_reader=_Reader([]),
            _evt_writer=_Writer(),
            rings_attached=True,
            drain_cmd_signal=lambda: None,
            close=lambda: None,
        )
        task = asyncio.create_task(coord.serve())
        await asyncio.sleep(0.01)
        coord.state = p.SessionState.CLOSED
        if coord._wake is not None:
            coord._wake.set()
        await asyncio.wait_for(task, timeout=2.0)
        s1.close()
        s2.close()
        os.close(rfd_r)
        os.close(rfd_w)
        # First spin window before hitting sleep_timeout
        return sum(spin_slices[:12])

    b4_budget = asyncio.run(_measure_spin_budget(4))
    assert b4_budget >= 450, f"expected >=450 us spin for B=4, got {b4_budget}"

    # Large batch B=64 stays at standard 150 us budget (4 slices of 40 us = 160 us).
    spin_slices.clear()
    coord2 = EngineCoordinator(eng, conn)
    assert coord2.small_batch_spin == 450
    coord_zero = EngineCoordinator(eng, conn, spin_us=0)
    assert coord_zero.spin == 0 and coord_zero.small_batch_spin == 0


# ---------------------------------------------------------------------------
# (3): Shape frozenset, no dataclasses.replace, cached gbmask, trigger guard
# ---------------------------------------------------------------------------


def test_step_shape_frozenset_and_no_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=8, max_batch_tokens=64, dry_run=True, enable_draft=True, device="cpu"
    )
    eng.load_weights()
    offer = eng.offer(NONCE)
    shape_draft = p.StepShape(p.ExecMode.SPEC_DRAFT, 1, 2, 0, 2, 0)
    plan = _make_plan(offer, strict_cg=True)
    plan["execution"]["shapes"] = [shape_draft.to_dict()]
    eng.select(plan)
    _attach_pools(eng, num_pages=32, num_snaps=8)

    ref = c.SlotRef(0, 1)
    st = eng.slots.build(
        c.AcquireOp(ref, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(16, 32, 7)),
        eng,
    )
    st.position = 16
    st.generated = 1
    st.last_sampled_token = 5
    st.producer = 1
    eng.slots.install(st)
    for kind, rid in ((KIND_MLA_LATENT, 1), (KIND_INDEX_K, 2)):
        op_m = c.MapPagesOp(ref, kind, rid, 1, 0, p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, [0, 1])
        st.mappings.map_pages(op_m)
        eng.slots.set_page_table(0, kind, rid, 0, [0, 1])

    # Forbid StepShape.to_dict() and dataclasses.replace on the hot path!
    def _forbid(*args, **kwargs):
        raise AssertionError("hot path must not call StepShape.to_dict() or dataclasses.replace()")

    monkeypatch.setattr(p.StepShape, "to_dict", _forbid)
    monkeypatch.setattr(dataclasses, "replace", _forbid)

    # Dependent Draft with mismatched wire position (pos=20 != st.position=16) resolves cleanly.
    m_wire = c.StepMember(
        slot_ref=ref,
        action=p.StepAction.DRAFT,
        input_source=p.InputSource.CHAINED,
        chained=c.ChainedInput(ref, 1, p.ChainResultKind.LAST_SAMPLED),
        spec_width=2,
        max_output=2,
        position=20,
        protected_prefix_end=0,
        flags=p.MEMBER_FLAG_DEPENDENT_POS,
        tokens_offset=0,
        tokens_len=0,
        ext_offset=0,
        ext_len=0,
    )
    batch = c.StepBatch(
        shape=shape_draft,
        verify_width=None,
        physical_row_budget=2,
        members=[m_wire],
        tokens=[],
        step_ext_bytes=0,
        ext=b"",
    )
    _m_out, _st_out, k_member = eng._member(m_wire, batch)
    assert k_member.position == 16

    done = eng.run_batch(c.StepSubmit(ticket=2, ops=[], step=batch))
    assert done.ticket == 2
    assert done.results[0].status == p.MemberStatus.OK


def test_cached_gbmask_and_trigger_fired_zero_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CudaGraphBucketRunner(device=torch.device("cpu"))
    assert runner.has_verify_gbmask() is False
    assert runner.has_verify_trunk_logits_bucket(8) is False
    assert runner.has_verify_rec272() is False

    runner._graphs[(p.ExecMode.SPEC_VERIFY, 8, (0, False, 5, "trunk_logits"))] = object()
    assert runner.has_verify_trunk_logits_bucket(8) is True
    assert runner.has_verify_trunk_logits_bucket(16) is False
    assert runner.has_verify_gbmask() is False

    runner._graphs[(p.ExecMode.SPEC_VERIFY, 8, (0, False, 5, "gbmask"))] = object()
    assert runner.has_verify_gbmask() is True
    runner._graphs[(p.ExecMode.SPEC_VERIFY, 8, (0, True, 5, "trunk_logits", "rec272"))] = object()
    assert runner.has_verify_rec272() is True

    runner.clear()
    assert runner.has_verify_gbmask() is False
    assert runner.has_verify_trunk_logits_bucket(8) is False
    assert runner.has_verify_rec272() is False

    # Verify trigger_fired_dev.zero_() is skipped when has_guard is False.
    bufs = FusedSamplingBuffers(
        device=torch.device("cpu"),
        vocab_size=256,
        vocab_begin=0,
        local_width=256,
        req_cap=4,
        row_cap=20,
    )
    zero_calls = 0
    orig_zero = bufs.trigger_fired_dev.zero_

    def _spy_zero():
        nonlocal zero_calls
        zero_calls += 1
        return orig_zero()

    monkeypatch.setattr(bufs.trigger_fired_dev, "zero_", _spy_zero)

    st_plain = SlotState(slot=0, sampling=SamplingParams(), max_new_tokens=16)
    bufs.prepare_controls([st_plain], verify=True)
    assert bufs.has_guard is False
    assert zero_calls == 0

    st_guarded = SimpleNamespace(
        dynamic_banned_tokens=lambda: (),
        banned_tokens=(),
        constraint_trigger_guard_token=lambda: 42,
        is_constraint_active=lambda: False,
    )
    bufs.prepare_controls([st_guarded], verify=True)
    assert bufs.has_guard is True
    assert zero_calls == 1


# ---------------------------------------------------------------------------
# Disjoint Acquire/Restore/Save Depth-2 Overlap & trunk_logits logprobs
# ---------------------------------------------------------------------------


def test_ops_allow_depth2_overlap_disjoint_acquire_restore_save() -> None:
    cfg = _tiny_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=8,
        max_batch_tokens=64,
        dry_run=True,
        enable_draft=True,
        reusable_frontier=True,
        device="cpu",
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=64, num_snaps=16)

    # Install active slots 0, 1 and committed idle slots 6 (for SaveOp) and 7 (for ReleaseOp).
    for s, pos in ((0, 64), (1, 64), (6, 128), (7, 32)):
        ref = c.SlotRef(s, 1)
        st = eng.slots.build(
            c.AcquireOp(
                ref, s + 1, c.AttemptId(s + 1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0,
                _gen_spec(pos, 32, s + 10),
            ),
            eng,
        )
        st.position = pos
        st.generated = 1
        eng.slots.install(st)
        eng.last_stream = max(eng.last_stream, s + 1)

    active = {0, 1}
    members = {0, 1}

    # 1. Disjoint P->D handoff arrival (Acquire + MapPages MLA/IDX + Restore) + Save(6) + Release(7).
    ref5 = c.SlotRef(5, 1)
    ref6 = c.SlotRef(6, 1)
    ref7 = c.SlotRef(7, 1)
    acq5 = c.AcquireOp(
        ref5, 100, c.AttemptId(100, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(64, 32, 50)
    )
    map5_mla = c.MapPagesOp(
        ref5, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, [10, 11]
    )
    map5_idx = c.MapPagesOp(
        ref5, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, [10, 11]
    )
    res5 = c.RestoreOp(
        slot_ref=ref5,
        prompt_len=64,
        cursor_c=64,
        protected_r=64,
        generated_g=1,
        original_budget=32,
        rng_seed=50,
        rng_state=0,
        pending_token=9,
        handoff=True,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=2, byte_len=0)],
        history_tokens=[9],
    )
    save6 = c.SaveOp(
        slot_ref=ref6,
        position=128,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=4, capacity=0)],
    )
    rel7 = c.ReleaseOp(ref7)
    assert eng._ops_allow_depth2_overlap(
        [acq5, map5_mla, map5_idx, res5, save6, rel7], active, members
    ) is True

    # 1b. Same-batch disjoint slot reuse (ReleaseOp -> AcquireOp -> MapPages -> Restore) is allowed.
    ref7_next = c.SlotRef(7, 2)
    acq7_reuse = c.AcquireOp(
        ref7_next, 102, c.AttemptId(102, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(64, 32, 70)
    )
    map7_mla = c.MapPagesOp(
        ref7_next, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, pages=[34, 35]
    )
    res7_reuse = c.RestoreOp(
        slot_ref=ref7_next,
        prompt_len=64,
        cursor_c=64,
        protected_r=64,
        generated_g=1,
        original_budget=32,
        rng_seed=70,
        rng_state=0,
        pending_token=13,
        handoff=True,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=2, byte_len=0)],
        history_tokens=[13],
    )
    assert eng._ops_allow_depth2_overlap(
        [rel7, acq7_reuse, map7_mla, res7_reuse], active, members
    ) is True

    # 2. Disjoint frontier restore (handoff=False, reusable_frontier=True) is allowed.
    res5_fr = c.RestoreOp(
        slot_ref=ref5,
        prompt_len=64,
        cursor_c=32,
        protected_r=32,
        generated_g=0,
        original_budget=32,
        rng_seed=50,
        rng_state=0,
        pending_token=None,
        handoff=False,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=3, byte_len=0)],
        history_tokens=[],
    )
    assert eng._ops_allow_depth2_overlap([acq5, map5_mla, res5_fr], active, members) is True

    # 3. Reject SaveOp on active slot or mismatched position!
    save0_active = c.SaveOp(
        slot_ref=c.SlotRef(0, 1),
        position=64,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=5, capacity=0)],
    )
    assert eng._ops_allow_depth2_overlap([save0_active], active, members) is False

    save6_bad_pos = c.SaveOp(
        slot_ref=ref6,
        position=127,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=5, capacity=0)],
    )
    assert eng._ops_allow_depth2_overlap([save6_bad_pos], active, members) is False

    # 4. Reject RestoreOp reading a snapshot offset written by SaveOp in the same submit!
    save6_collide = c.SaveOp(
        slot_ref=ref6,
        position=128,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=2, capacity=0)],
    )
    assert eng._ops_allow_depth2_overlap([save6_collide, acq5, res5], active, members) is False

    # 5. Reject AcquireOp / RestoreOp targeting a member of the step itself!
    assert eng._ops_allow_depth2_overlap([acq5, res5], active, {0, 1, 5}) is False

    # 6. Reject AcquireOp with non-monotone stream_id!
    acq5_bad_stream = c.AcquireOp(
        ref5, 1, c.AttemptId(101, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(64, 32, 50)
    )
    assert eng._ops_allow_depth2_overlap([acq5_bad_stream], active, members) is False


def test_can_overlap_draft_verify_trunk_logits_logprobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_can_overlap_draft_verify unlocks want_lp when trunk_logits CG covers the batch."""
    cfg = _tiny_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=16, max_batch_tokens=256, dry_run=True, enable_draft=True, device="cpu"
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=64, num_snaps=8)

    # Simulate CUDA CG state for unit test of the gating predicate.
    eng.dry_run = False
    eng.device = torch.device("cuda:0")
    eng.enable_cuda_graph = True
    eng._last_async_draft_count = 2
    eng.verify_executor = SimpleNamespace(_native_topk_lp_avail=True, hx_handle=0)
    eng.cuda_graph_runner.register_buckets([StepBucket(p.ExecMode.SPEC_VERIFY, [1, 2, 4, 8], [0])])
    eng.cuda_graph_runner._graphs[
        (p.ExecMode.SPEC_VERIFY, 2, (0, False, 5, "trunk_logits"))
    ] = object()
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.engine.has_native_filtered_sampling",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.sampling.has_native_sharded_logprob",
        lambda: True,
    )

    for s in (0, 1):
        ref = c.SlotRef(s, 1)
        st = SlotState(
            slot=s,
            sampling=SamplingParams(temperature=0.6, top_p=0.95),
            max_new_tokens=32,
            ref=ref,
            logprobs=5,
        )
        st.position = 16
        st.generated = 1
        st.last_sampled_token = 10 + s
        eng.slots.install(st)
        eng._slot_gpu_last_sampled[s] = True
        eng._slot_gpu_draft_valid[s] = True

    draft_sub = c.decode_step_submit(
        _make_spec_submit(10, [0, 1], mode=p.ExecMode.SPEC_DRAFT, producer_ticket=9, width=4)
    )
    verify_sub = c.decode_step_submit(
        _make_spec_submit(
            11,
            [0, 1],
            mode=p.ExecMode.SPEC_VERIFY,
            producer_ticket=10,
            width=4,
            flags=p.MEMBER_FLAG_SCORES,
        )
    )

    # 1. Uniform logprobs=5 with precaptured trunk_logits CG -> ALLOWED!
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0, 1}) is True

    # Every requested score width must fit the native sampler.
    eng.slots.get(1).logprobs = 129
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0, 1}) is False
    eng.slots.get(1).logprobs = 5

    # 3. Missing trunk_logits CG bucket -> REJECTED!
    eng.cuda_graph_runner._graphs.clear()
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0, 1}) is False
    eng.cuda_graph_runner._graphs[
        (p.ExecMode.SPEC_VERIFY, 2, (0, False, 5, "trunk_logits"))
    ] = object()
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0, 1}) is True

    # An uncovered penalty batch cannot launch behind an unresolved Draft.
    eng.cuda_graph_runner._graphs.clear()
    eng.slots.get(0).sampling = SamplingParams(temperature=0.6, repetition_penalty=1.1)
    assert eng._can_overlap_draft_verify(draft_sub, verify_sub, {0, 1}) is False

    # Restore clean CPU state before teardown.
    eng.dry_run = True
    eng.device = torch.device("cpu")


# ---------------------------------------------------------------------------
# CUDA GPU Tests (SM90+)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_cuda_snapshot_covers_off_default_stream_and_batched_unpack() -> None:
    """snapshot_covers and snapshot_covers_batch run on _handoff_check_stream without
    stalling behind in-flight compute on the default stream, and batched handoff unpack
    restores multiple arriving requests cleanly."""
    dev = torch.device("cuda:0")
    cfg = _tiny_cfg(num_draft_layers=1)
    eng = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=16, max_batch_tokens=256, dry_run=True, enable_draft=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=64, num_snaps=8)
    ws = eng.workspace
    assert ws is not None

    # Save 4 snapshots with distinct positions, RNG counters, and Engram lookbacks.
    saved_meta = [
        (0, 128, 1001, [11, 12, 13]),
        (1, 192, 1002, [21, 22, 23]),
        (2, 256, 1003, [31, 32, 33]),
        (3, 2, 1004, [41, 42, -1]),
    ]
    for s, pos, rng_c, lb in saved_meta:
        ws.swa_early_valid_begin[s] = max(0, pos - 128)
        ws.swa_early_valid_end[s] = pos
        ws.swa_late_valid_begin[s] = max(0, pos - 128)
        ws.swa_late_valid_end[s] = pos
        ws.swa_draft_valid_begin[s] = max(0, pos - 128)
        ws.swa_draft_valid_end[s] = pos
        ws.rng_counter[s] = rng_c
        ws.engram_lookback[s] = torch.tensor(lb, dtype=torch.int32, device=dev)
        ws._engram_lookback_host[s] = list(lb)
        ws._engram_lookback_dirty.discard(s)
        ws.save_slot_state(s, state_slot=s, position=pos, sync=True, zero_unused=True)

    # Warm up matmul + off-stream check stream.
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    _ = a @ b
    assert ws.snapshot_covers(0, 128, check_draft=True) is True
    torch.cuda.synchronize(dev)

    # Measure duration of 20 heavy matmuls on the default stream (~10-20 ms).
    t_m0 = time.perf_counter()
    for _ in range(25):
        _ = a @ b
    torch.cuda.synchronize(dev)
    heavy_ms = (time.perf_counter() - t_m0) * 1000.0

    # Queue the heavy compute on default stream, then run snapshot_covers_batch on side stream!
    for _ in range(25):
        _ = a @ b
    t0 = time.perf_counter()
    covered = ws.snapshot_covers_batch(
        [(s, pos, False, True) for s, pos, _, _ in saved_meta]
    )
    check_ms = (time.perf_counter() - t0) * 1000.0
    torch.cuda.synchronize(dev)

    assert covered == [True, True, True, True]
    assert check_ms < max(2.5, heavy_ms * 0.5), (
        f"off-stream snapshot_covers_batch stalled behind default stream: "
        f"check={check_ms:.2f}ms vs heavy={heavy_ms:.2f}ms"
    )

    # Verify local unsynced save_slot_state(sync=False) is properly fenced on _local_save_events!
    ws.swa_early_valid_begin[4] = 300
    ws.swa_early_valid_end[4] = 400
    ws.swa_late_valid_begin[4] = 300
    ws.swa_late_valid_end[4] = 400
    ws.swa_draft_valid_begin[4] = 300
    ws.swa_draft_valid_end[4] = 400
    ws.save_slot_state(4, state_slot=4, position=400, sync=False, zero_unused=True)
    assert ws.snapshot_covers(4, 400, check_draft=True) is True
    assert ws.snapshot_covers(4, 399, check_draft=True) is False

    # Verify batched handoff admission via StepSubmit (4 requests in one ops batch).
    ws.reset_slots_batch(list(range(8, 12)), valid_start=0)
    lb_id = eng.registry.ids[("restore", "vendor.deepseek_v41.engram_lookback")]
    ops_list = []
    for idx, (snap_off, pos, _rng_c, lb) in enumerate(saved_meta):
        dst_slot = 8 + idx
        ref = c.SlotRef(dst_slot, 1)
        ops_list.append(
            c.AcquireOp(
                ref, idx + 1, c.AttemptId(idx + 1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(pos, 32, 200 + idx),
            )
        )
        w = c.ExtWriter(64)
        valid_lb = [x for x in lb if x >= 0]
        padded = (valid_lb + [0, 0, 0])[:3]
        w.push(lb_id, True, struct.pack("<QI3I", pos, len(valid_lb), *padded))
        ops_list.append(
            c.RestoreOp(
                slot_ref=ref,
                prompt_len=pos,
                cursor_c=pos,
                protected_r=pos,
                generated_g=1,
                original_budget=32,
                rng_seed=200 + idx,
                rng_state=0,
                pending_token=90 + idx,
                handoff=True,
                snapshots=[
                    c.SnapshotRef(
                        KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=snap_off, byte_len=0
                    )
                ],
                history_tokens=[90 + idx],
                ext=w.to_bytes(),
            )
        )
    # A save replaces the cut after the first read of the same offset. A
    # second reader of the old cut must fail even if the header was prefetched.
    duplicate = c.SlotRef(12, 1)
    target = c.SaveTarget(
        KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=0, capacity=0
    )
    ops_list.extend(
        [
            c.SaveOp(c.SlotRef(9, 1), saved_meta[1][1], True, [target]),
            dataclasses.replace(ops_list[0], slot_ref=duplicate, stream_id=5),
            dataclasses.replace(ops_list[1], slot_ref=duplicate),
        ]
    )
    done = eng.run_batch(c.StepSubmit(ticket=1, ops=ops_list))
    assert all(s.status == p.OpStatusKind.OK for s in done.op_statuses[:-1])
    assert done.op_statuses[-1].status == p.OpStatusKind.FAILED
    torch.cuda.synchronize(dev)

    for idx, (_snap_off, pos, rng_c, lb) in enumerate(saved_meta):
        dst_slot = 8 + idx
        assert int(ws.swa_early_valid_end[dst_slot].item()) == pos
        assert int(ws.rng_counter[dst_slot].item()) == rng_c
        assert int(ws.last_sampled_tokens[dst_slot].item()) == 90 + idx
        # The handoff extension carries valid tokens in chronological order.
        # A short history is right-aligned in both workspace mirrors.
        expected = [-1, 41, 42] if pos == 2 else lb
        assert ws._engram_lookback_host[dst_slot] == expected
        assert ws.engram_lookback[dst_slot].cpu().tolist() == expected


@pytest.mark.gpu
@REQUIRES_SM90
def test_cuda_depth2_gpu_overlap_survives_disjoint_acquire_restore_save() -> None:
    """Real SM90 GPU Depth-2 Draft->Verify->Draft->Verify stays overlapped (0 drains)
    across disjoint batched P->D Acquire+MapPages+Restore and disjoint read-only SaveOp."""
    import tests.keel.helpers.graphs as tpcg
    from vllm.keel.models.deepseek_v41.graph_precapture import (
        precapture_engine_cuda_graphs,
    )
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    dev = torch.device("cuda:0")
    K = 4
    B = 4
    cfg = tpcg._mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        engram_layer_ids=(),
        num_draft_layers=1,
        dspark_markov_rank=256,
        max_spec_tokens=K,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        tp_size=1,
        max_seqs=32,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        reusable_frontier=True,
        dry_run=False,
        device=dev,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=32, max_batch_tokens=2048, device=dev, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = tpcg._MiniSpecGpuModel(cfg, eng.workspace, device=dev)
    eng._init_spec_executors()
    eng._loaded = True
    _attach_pools(eng, num_pages=128, num_snaps=8)
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=128, num_snaps=8)

    buckets = [
        StepBucket(mode=p.ExecMode.DECODE, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_DRAFT, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[B], contexts=[]),
    ]
    eng.cuda_graph_runner.register_buckets(buckets)
    assert eng.mtp_executor is not None and eng.verify_executor is not None
    eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    eng.mtp_executor.prepare(max_seqs=32)
    eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    captured = precapture_engine_cuda_graphs(
        eng, buckets, ctx_regimes=(0,), spec_widths=(K,), unified=True
    )
    assert captured > 0 and len(eng.cuda_graph_runner._failed_keys) == 0

    ws = eng.workspace
    assert ws is not None
    # Pre-save 2 P->D handoff snapshots (state_slots 0 and 1) at pos=128.
    for snap_idx, rng_c in ((0, 501), (1, 502)):
        src_s = 28 + snap_idx
        ws.swa_early_valid_begin[src_s] = 0
        ws.swa_early_valid_end[src_s] = 128
        ws.swa_late_valid_begin[src_s] = 0
        ws.swa_late_valid_end[src_s] = 128
        ws.swa_draft_valid_begin[src_s] = 0
        ws.swa_draft_valid_end[src_s] = 128
        ws.rng_counter[src_s] = rng_c
        ws.save_slot_state(src_s, state_slot=snap_idx, position=128, sync=True, zero_unused=True)

    # Admit active decode slots 0..3 and committed idle slot 20 (for disjoint SaveOp).
    init_ops = []
    for s in (*range(B), 20):
        ref = c.SlotRef(s, 1)
        pos_s = 96 if s == 20 else 64
        init_ops.append(
            c.AcquireOp(
                ref, s + 1, c.AttemptId(s + 1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0,
                _gen_spec(pos_s, 512, 100 + s, temperature=0.6, top_p=0.95),
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1, s * 4 + 2],
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1, s * 4 + 2],
            )
        )
    done0 = eng.run_batch(c.StepSubmit(1, init_ops))
    assert all(x.status == p.OpStatusKind.OK for x in done0.op_statuses)
    for s in range(B):
        st = eng.slots.get(s)
        assert st is not None
        st.position = 64
        st.generated = 1
        st.last_sampled_token = 7
        st.producer = 1
        ws.last_sampled_tokens[s] = 7
        eng._slot_gpu_last_sampled[s] = True
    st20 = eng.slots.get(20)
    assert st20 is not None
    st20.position = 96
    st20.generated = 1
    ws.swa_early_valid_begin[20] = 0
    ws.swa_early_valid_end[20] = 96
    ws.swa_late_valid_begin[20] = 0
    ws.swa_late_valid_end[20] = 96
    ws.swa_draft_valid_begin[20] = 0
    ws.swa_draft_valid_end[20] = 96
    torch.cuda.synchronize(dev)

    # Cycle 1: Draft(2) -> Verify(3) carrying batched P->D handoff for slots 10 & 11.
    d2_members = [
        c.StepMember(
            slot_ref=c.SlotRef(s, 1),
            action=p.StepAction.DRAFT,
            input_source=p.InputSource.TOKENS,
            chained=None,
            spec_width=K,
            max_output=K,
            position=64,
            protected_prefix_end=0,
            flags=0,
            tokens_offset=s,
            tokens_len=1,
            ext_offset=0,
            ext_len=0,
        )
        for s in range(B)
    ]
    raw_d2 = c.encode_step_submit(
        c.StepSubmit(
            ticket=2,
            ops=[],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, B, B * K, 0, K, 0),
                verify_width=None,
                physical_row_budget=B * K,
                members=d2_members,
                tokens=[7] * B,
                step_ext_bytes=0,
                ext=b"",
            ),
        )
    )
    handoff_ops = []
    for idx, (dst_s, snap_off) in enumerate(((10, 0), (11, 1))):
        ref = c.SlotRef(dst_s, 1)
        sid = 100 + idx
        handoff_ops.extend(
            [
                c.AcquireOp(
                    ref, sid, c.AttemptId(sid, 0, 0, 0, 0),
                    p.ExecutionRole.GENERATE, 0,
                    _gen_spec(128, 64, 300 + idx, temperature=0.6, top_p=0.95),
                ),
                c.MapPagesOp(
                    ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES, pages=[90 + idx * 3, 91 + idx * 3],
                ),
                c.MapPagesOp(
                    ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES, pages=[90 + idx * 3, 91 + idx * 3],
                ),
                c.RestoreOp(
                    slot_ref=ref,
                    prompt_len=128,
                    cursor_c=128,
                    protected_r=128,
                    generated_g=1,
                    original_budget=64,
                    rng_seed=300 + idx,
                    rng_state=0,
                    pending_token=55 + idx,
                    handoff=True,
                    snapshots=[
                        c.SnapshotRef(
                            KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=snap_off, byte_len=0
                        )
                    ],
                    history_tokens=[55 + idx],
                ),
            ]
        )
    raw_v3 = _make_spec_submit(
        3, list(range(B)), mode=p.ExecMode.SPEC_VERIFY, producer_ticket=2, pos=64, width=K,
        ops=handoff_ops, flags=0,
    )
    # Cycle 2: Draft(4) carrying disjoint read-only SaveOp(slot=20 -> target=2).
    save20_op = c.SaveOp(
        slot_ref=c.SlotRef(20, 1),
        position=96,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=2, capacity=0)],
    )
    raw_d4 = _make_spec_submit(
        4, list(range(B)), mode=p.ExecMode.SPEC_DRAFT, producer_ticket=3, pos=64, width=K,
        ops=[save20_op], flags=p.MEMBER_FLAG_DEPENDENT_POS,
    )

    eng._last_zero_sync_overlaps = 0
    out_pipe = eng.submit_pipelined_steps_raw([raw_d2, raw_v3, raw_d4])
    append = c.MapPagesOp(
        c.SlotRef(11, 1), KIND_MLA_LATENT, 1, 1, 2, p.AccessRights(True, True),
        p.StorageMode.FIXED_PAGES, pages=[98],
    )
    raw_ops = c.encode_step_submit(c.StepSubmit(5, [append]))
    out_pipe.extend(eng.submit_pipelined_steps_raw([raw_ops]))
    out_drain = eng.drain_pipelined_step_raw()
    all_dones = [c.decode_step_done(b) for b in (out_pipe + out_drain)]
    assert [d.ticket for d in all_dones] == [2, 3, 4, 5]
    assert eng._last_zero_sync_overlaps >= 3
    assert eng.slots.get(11).page_phys_tables[KIND_MLA_LATENT][2] == 98
    for d in all_dones:
        assert all(s.status == p.OpStatusKind.OK for s in d.op_statuses)
        assert all(r.status == p.MemberStatus.OK for r in d.results)
    torch.cuda.synchronize(dev)

    # Verify both P->D handoff slots and the disjoint SaveOp snapshot!
    assert int(ws.swa_early_valid_end[10].item()) == 128
    assert int(ws.rng_counter[10].item()) == 501
    assert int(ws.last_sampled_tokens[10].item()) == 55
    assert int(ws.swa_early_valid_end[11].item()) == 128
    assert int(ws.rng_counter[11].item()) == 502
    assert int(ws.last_sampled_tokens[11].item()) == 56
    assert ws.snapshot_covers(2, 96, check_draft=True) is True


@pytest.mark.gpu
@REQUIRES_SM90
def test_cuda_depth2_trunk_logits_logprobs_parity() -> None:
    """Real SM90 GPU Depth-2 Draft->Verify(want_lp=True) via trunk_logits CG achieves
    0 Depth-2 drains and bit-exact token + logprob parity vs non-overlapped Verify."""
    import tests.keel.helpers.graphs as tpcg
    from vllm.keel.models.deepseek_v41.graph_precapture import (
        precapture_engine_cuda_graphs,
    )
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    dev = torch.device("cuda:0")
    K = 4
    B = 4
    cfg = tpcg._mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        engram_layer_ids=(),
        num_draft_layers=1,
        dspark_markov_rank=256,
        max_spec_tokens=K,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        tp_size=1,
        max_seqs=16,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=False,
        device=dev,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=16, max_batch_tokens=2048, device=dev, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = tpcg._MiniSpecGpuModel(cfg, eng.workspace, device=dev)
    eng._init_spec_executors()
    eng._loaded = True
    _attach_pools(eng, num_pages=128, num_snaps=4)
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=128, num_snaps=4)

    buckets = [
        StepBucket(mode=p.ExecMode.DECODE, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_DRAFT, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[B], contexts=[]),
    ]
    eng.cuda_graph_runner.register_buckets(buckets)
    assert eng.mtp_executor is not None and eng.verify_executor is not None
    eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    eng.mtp_executor.prepare(max_seqs=16)
    eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    captured = precapture_engine_cuda_graphs(
        eng, buckets, ctx_regimes=(0,), spec_widths=(K,), unified=True
    )
    assert captured > 0
    assert eng.cuda_graph_runner.has_verify_trunk_logits_bucket(B)

    lp_ext_id = eng.registry.ids[("generation", "std.scores")]
    w_lp = c.ExtWriter(32)
    w_lp.push(lp_ext_id, True, struct.pack("<HBBI", 5, 1, 0, 0))
    lp_ext_bytes = w_lp.to_bytes()

    ws = eng.workspace
    assert ws is not None

    def _run_pair(overlapped: bool, base_ticket: int, gen: int) -> c.StepDone:
        ops_setup = []
        if gen > 1:
            for s in range(B):
                ops_setup.append(c.ReleaseOp(c.SlotRef(s, gen - 1)))
        for s in range(B):
            ref = c.SlotRef(s, gen)
            sid = gen * 100 + s + 1
            ops_setup.extend(
                [
                    c.AcquireOp(
                        ref, sid, c.AttemptId(sid, 0, 0, 0, 0),
                        p.ExecutionRole.GENERATE, 0,
                        _gen_spec(64, 512, 100 + s, temperature=0.6, top_p=0.95, ext=lp_ext_bytes),
                    ),
                    c.MapPagesOp(
                        ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                        p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1],
                    ),
                    c.MapPagesOp(
                        ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                        p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1],
                    ),
                ]
            )
        d_setup = eng.run_batch(c.StepSubmit(base_ticket, ops_setup))
        assert all(o.status == p.OpStatusKind.OK for o in d_setup.op_statuses)
        for s in range(B):
            st = eng.slots.get(s)
            assert st is not None
            st.position = 64
            st.generated = 1
            st.last_sampled_token = 7 + s
            st.producer = base_ticket
            ws.last_sampled_tokens[s] = 7 + s
            ws.rng_counter[s] = 0
            ws.swa_early_valid_begin[s] = 64
            ws.swa_early_valid_end[s] = 64
            ws.swa_late_valid_begin[s] = 64
            ws.swa_late_valid_end[s] = 64
            ws.swa_draft_valid_begin[s] = 64
            ws.swa_draft_valid_end[s] = 64
            eng._slot_gpu_last_sampled[s] = True
            eng._slot_gpu_draft_valid[s] = False
        torch.cuda.synchronize(dev)

        d_members = [
            c.StepMember(
                slot_ref=c.SlotRef(s, gen),
                action=p.StepAction.DRAFT,
                input_source=p.InputSource.TOKENS,
                chained=None,
                spec_width=K,
                max_output=K,
                position=64,
                protected_prefix_end=0,
                flags=0,
                tokens_offset=s,
                tokens_len=1,
                ext_offset=0,
                ext_len=0,
            )
            for s in range(B)
        ]
        sub_d = c.StepSubmit(
            ticket=base_ticket + 1,
            ops=[],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, B, B * K, 0, K, 0),
                verify_width=None,
                physical_row_budget=B * K,
                members=d_members,
                tokens=[7 + s for s in range(B)],
                step_ext_bytes=0,
                ext=b"",
            ),
        )
        v_members = [
            c.StepMember(
                slot_ref=c.SlotRef(s, gen),
                action=p.StepAction.VERIFY,
                input_source=p.InputSource.CHAINED,
                chained=c.ChainedInput(
                    c.SlotRef(s, gen), base_ticket + 1, p.ChainResultKind.DRAFT_PROPOSAL
                ),
                spec_width=K,
                max_output=K + 1,
                position=64,
                protected_prefix_end=0,
                flags=p.MEMBER_FLAG_SCORES,
                tokens_offset=0,
                tokens_len=0,
                ext_offset=0,
                ext_len=0,
            )
            for s in range(B)
        ]
        sub_v = c.StepSubmit(
            ticket=base_ticket + 2,
            ops=[],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, B, B * (K + 1), 0, K, 0),
                verify_width=None,
                physical_row_budget=B * (K + 1),
                members=v_members,
                tokens=[],
                step_ext_bytes=0,
                ext=b"",
            ),
        )
        if overlapped:
            eng._last_zero_sync_overlaps = 0
            out = eng.submit_pipelined_steps_raw(
                [c.encode_step_submit(sub_d), c.encode_step_submit(sub_v)]
            )
            out += eng.drain_pipelined_step_raw()
            dones = [c.decode_step_done(b) for b in out]
            assert [d.ticket for d in dones] == [base_ticket + 1, base_ticket + 2]
            assert eng._last_zero_sync_overlaps == 1
            return dones[1]
        d_done = eng.run_batch(sub_d)
        assert all(r.status == p.MemberStatus.OK for r in d_done.results)
        return eng.run_batch(sub_v)

    done_ovl = _run_pair(overlapped=True, base_ticket=10, gen=1)
    done_ref = _run_pair(overlapped=False, base_ticket=20, gen=2)

    assert len(done_ovl.results) == B and len(done_ref.results) == B
    for r_ovl, r_ref in zip(done_ovl.results, done_ref.results):
        assert r_ovl.status == p.MemberStatus.OK
        assert r_ovl.tokens == r_ref.tokens
        assert r_ovl.accepted_proposals == r_ref.accepted_proposals
        assert r_ovl.committed_pos == r_ref.committed_pos
        assert len(r_ovl.scores) == len(r_ovl.tokens) == len(r_ref.scores)
        for s_o, s_r in zip(r_ovl.scores, r_ref.scores):
            assert abs(s_o.chosen_logprob - s_r.chosen_logprob) < 1e-4
            assert [t for t, _ in s_o.top_scores] == [t for t, _ in s_r.top_scores]


def test_swmr_fast_ipc_bounds_checks_and_futex_wakeup():
    """Verify SWMR SHM wait/try-wait reject out-of-bounds lengths and wake cleanly via futex."""
    import struct as _struct
    import threading

    from vllm.keel.ipc.shm_ring import get_fast_ipc
    from vllm.keel.runtime.tp_worker import _TpSwmrChannel

    fast = get_fast_ipc()
    if fast is None:
        pytest.skip("_fast_ipc unavailable")

    ch, fd = _TpSwmrChannel.create(tp_size=2, req_cap=4096, rep_cap=4096, fault_cap=256)
    try:
        os.close(fd)
        # 1. Out-of-bounds tp_size is rejected by both wait and try_wait.
        with pytest.raises(ValueError, match="tp_size"):
            fast.tp_shm_wait_all_done(ch.base_addr, 3, 1, 0, 1000, False, 0)
        with pytest.raises(ValueError, match="tp_size"):
            fast.tp_shm_try_wait_all_done(ch.base_addr, 3, 1, False, 0)

        # 2. Futex wakeup with spin_us=0 completes promptly across 100 rapid handshakes.
        errors: list[BaseException] = []

        def _worker():
            try:
                last_seq = 0
                for expected in range(1, 101):
                    item = fast.tp_shm_wait_req(ch.base_addr, last_seq, 0, 200_000)
                    assert item is not None
                    seq, _kind, _mask, _n = item
                    assert seq == expected
                    last_seq = seq
                    fast.tp_shm_publish_done(ch.base_addr, 1, seq, 0, b"")
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t0 = time.monotonic()
        for seq in range(1, 101):
            fast.tp_shm_publish_req(ch.base_addr, seq, 3, 0x2, b"ping")
            res = fast.tp_shm_wait_all_done(ch.base_addr, 2, seq, 0, 200_000, False, 1)
            assert res == (0, b"")
        elapsed = time.monotonic() - t0
        t.join(timeout=5.0)
        assert not errors, f"worker failed: {errors}"
        assert elapsed < 2.0, f"futex wakeups stalled ({elapsed:.3f}s)"

        # 3. Corrupted reply_len exceeding rep_cap or fault_cap raises ValueError safely.
        # Rank 0 ctl is at offset 128; slot 1 status/reply_len are at offsets 128+24, 128+28.
        fast.tp_shm_publish_done(ch.base_addr, 0, 101, 1, b"ok")
        fast.tp_shm_publish_done(ch.base_addr, 1, 101, 0, b"")
        _struct.pack_into("<I", ch._mm, 128 + 28, ch.rep_cap + 16)
        with pytest.raises(ValueError, match="rep_cap"):
            fast.tp_shm_wait_all_done(ch.base_addr, 2, 101, 0, 1000, True, 0)
        with pytest.raises(ValueError, match="rep_cap"):
            fast.tp_shm_try_wait_all_done(ch.base_addr, 2, 101, True, 0)

        fast.tp_shm_publish_done(ch.base_addr, 1, 102, 3, b"err")
        # Rank 1 ctl is at offset 192; slot 0 reply_len is at offset 192+12.
        _struct.pack_into("<I", ch._mm, 192 + 12, ch.fault_cap + 16)
        with pytest.raises(ValueError, match="fault_cap"):
            fast.tp_shm_try_wait_all_done(ch.base_addr, 2, 102, False, 1)
    finally:
        ch.close()


def test_tp_proxy_nonblocking_swmr_poll_surfaces_fault_status_and_flush_bubble_trace(
    monkeypatch: pytest.MonkeyPatch,
):
    """Nonblocking SWMR poll must abort on status=2 (TP_STATUS_FAULT) when digest verify is off."""
    from vllm.keel.ipc.shm_ring import get_fast_ipc
    from vllm.keel.runtime.tp_worker import TpEngineProxy, _TpSwmrChannel

    fast = get_fast_ipc()
    if fast is None:
        pytest.skip("_fast_ipc unavailable")
    monkeypatch.delenv("KEEL_TP_VERIFY_DIGEST", raising=False)

    ch, fd = _TpSwmrChannel.create(tp_size=3, req_cap=4096, rep_cap=4096, fault_cap=256)
    try:
        os.close(fd)
        proxy = TpEngineProxy.__new__(TpEngineProxy)
        proxy._swmr = ch
        proxy._fast_ipc = fast
        proxy._tp_size = 3
        proxy._swmr_start_rank = 1
        proxy._rank0_engine = object()
        proxy._workers = []
        proxy._session_active = False
        proxy._transport_failed = False
        proxy._swmr_confirm_deadline = time.monotonic() + 30.0
        proxy._swmr_unconfirmed = deque([(1, False, [])])
        proxy._bubble_tracer = None

        assert proxy.flush_bubble_trace() == 0

        # Rank 1 reports status=2 (TP_STATUS_FAULT) while rank 2 has not completed seq=1.
        fast.tp_shm_publish_done(ch.base_addr, 1, 1, 2, b"peer fault")
        with pytest.raises(RuntimeError, match="rank 1.*peer fault"):
            proxy._poll_unconfirmed_swmr_nonblocking()
        assert proxy._transport_failed
        assert len(proxy._swmr_unconfirmed) == 1
    finally:
        ch.close()


def test_step_engine_ops_only_prefers_default_stream_sync_over_device_retire():
    """OPS_ONLY tickets use record_save_ops/sync_save_ops when available, falling back to retire."""
    from vllm.keel.runtime.slot_table import SlotTable
    from vllm.keel.runtime.step import StepEngine

    class _TrackedStepEngine(StepEngine):
        def __init__(self, *, token):
            super().__init__()
            self.kinds = []
            self.slots = SlotTable(4)
            self._token = token
            self.events: list[tuple[str, Any]] = []

        def offer(self, session_id):
            return {
                "identity": {"vocab_size": 64, "world_size": 1},
                "roles": ["generate"],
                "generation": {"max_top_logprobs": 0},
                "aux": {"independent_execution": False},
                "limits": {
                    "max_active_requests": 4,
                    "max_prompt_tokens": 64,
                    "max_context_tokens": 128,
                    "max_unconsumed_bytes": 1 << 20,
                    "max_unretired_tickets": 4,
                    "max_aux_tasks": 1,
                },
                "execution_options": [
                    {
                        "owner": "step",
                        "page_tokens": 4,
                        "modes": ["prefill", "decode"],
                        "max_members": 4,
                        "max_rows": 64,
                        "supports_masked_padding": True,
                        "max_chain_depth": 2,
                        "device_cursor_resolution": True,
                        "speculation": "none",
                        "shapes": [],
                    }
                ],
                "kv_kinds": [],
            }

        def record_save_ops(self):
            self.events.append(("record", self._token))
            return self._token

        def sync_save_ops(self, token):
            self.events.append(("sync", token))

        def retire(self):
            self.events.append(("retire", None))

    def _run_ops_only(token):
        eng = _TrackedStepEngine(token=token)
        offer = eng.offer([1] * 16)
        plan = {
            k: offer[k] for k in ("identity", "roles", "generation", "aux", "limits")
        }
        plan["execution"] = offer["execution_options"][0]
        plan["extensions"] = []
        plan["resources"] = {"strict_graph_capture": False}
        eng.select(plan)
        eng.set_output_limit(1 << 20)
        acq = c.AcquireOp(
            c.SlotRef(0, 1),
            1,
            c.AttemptId(1, 0, 0, 0, 0),
            p.ExecutionRole.GENERATE,
            0,
            _gen_spec(8, 8, 1),
        )
        done = eng.run_batch(c.StepSubmit(1, [acq]))
        assert done.op_statuses[0].status == p.OpStatusKind.OK
        return eng.events

    assert _run_ops_only("ev_tok") == [("record", "ev_tok"), ("sync", "ev_tok")]
    assert _run_ops_only(None) == [("record", None), ("retire", None)]


def test_mixed_op_receipt_waits_for_device_work_without_write_receipts():
    from tests.keel.helpers.coordinator import NONCE, acquire, batch, member, plan
    from vllm.keel.models.dummy import DummyModelEngine

    class DeferredOps(DummyModelEngine):
        def record_save_ops(self):
            return self.last_ticket

        def sync_save_ops(self, token):
            self.retired_ticket = token

    engine = DeferredOps()
    engine.select(plan(engine.offer(NONCE)))
    engine.set_output_limit(1 << 20)
    receipt = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    assert receipt.op_statuses[0].status == p.OpStatusKind.OK
    assert not receipt.writes and engine.retired_ticket == receipt.ticket


def test_coordinator_publishes_step_done_before_nonblocking_constraint_aux():
    """Pending STEP_DONEs from preceding async steps flush to the event ring before aux launch."""
    from concurrent.futures import Future

    from vllm.keel.runtime.extensions import CONSTRAINT_COMPILE, Registry

    reg = Registry([CONSTRAINT_COMPILE])
    compile_id = reg.ids[("aux", "std.constraint_compile")]
    order: list[str] = []
    aux_fut: Future = Future()

    class _Eng:
        registry = reg

        def has_pending_step(self):
            return True

        def is_pending_step_ready(self):
            return False

        def poll_pipelined_step_raw(self):
            return []

        def drain_pipelined_step_raw(self):
            order.append("drain_gpu")
            return []

        def submit_pipelined_steps_raw(self, raw_steps):
            order.append(f"submit:{len(raw_steps)}")
            return [c.encode_step_done(c.StepDone(2))]

        def submit_aux_async(self, _cmd):
            order.append("submit_aux")
            return aux_fut

    class _Reader:
        def __init__(self, recs):
            self._recs = deque(recs)

        def try_pop_many_raw(self, n):
            out = []
            while self._recs and len(out) < n:
                out.append(self._recs.popleft())
            return out

        def has_data(self):
            return bool(self._recs)

    class _Writer:
        max_payload = 1 << 20

        def try_push(self, tag, flags, data):
            order.append(f"push:{tag}")
            return True

    raw_step = _make_spec_submit(2, [0], mode=p.ExecMode.SPEC_DRAFT, producer_ticket=1)
    aux_cmd = c.AuxSubmit(
        ticket=3,
        task_schema_id=compile_id,
        flags=0,
        input_slices=[],
        output_grants=[],
        artifact_keys=[c.ArtifactKey(b"k" * 16, b"c" * 32, b"s" * 16, b"e" * 16)],
        dependencies=[],
        metadata=b"\x00" * 8,
    )
    raw_aux = c.encode_aux_submit(aux_cmd)
    coord = EngineCoordinator(
        _Eng(),
        SimpleNamespace(
            _cmd_reader=_Reader(
                [
                    (sc.RING_TAG_STEP_SUBMIT, 0, raw_step),
                    (sc.RING_TAG_AUX_SUBMIT, 0, raw_aux),
                ]
            ),
            _evt_writer=_Writer(),
        ),
    )
    coord.plan = {
        "execution": {"device_cursor_resolution": True},
        "limits": {"max_unretired_tickets": 8, "max_aux_tasks": 4},
        "aux": {"independent_execution": False},
    }
    coord.last_ticket = 1
    assert coord._data() is True
    assert order == ["submit:1", f"push:{sc.RING_TAG_STEP_DONE}", "submit_aux"]
