# SPDX-License-Identifier: Apache-2.0
"""Managed and private sessions over the real control socket and SPSC rings."""

import os
import socket
import threading
import time
from dataclasses import replace

import pytest

from tests.keel.helpers.coordinator import (
    FIXED,
    NONCE,
    REF,
    RW,
    SPEC,
    acquire,
    batch,
    member,
    pages,
    plan,
    session,
    start,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingWriter,
    SharedRings,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.coordinator import EngineCoordinator, SlaveConn
from vllm.keel.runtime.engine_base import binding_digest, limits
from vllm.keel.runtime.slot_table import PageMappings
from vllm.keel.runtime.tp_worker import TpEngineProxy, intersect_shapes, merge_offers

SPAN = p.StorageMode.BYTE_ARENA_SPANS


@pytest.mark.parametrize("failure", [EOFError, BrokenPipeError, ConnectionResetError])
def test_engine_disconnect_is_not_a_clean_master_close(failure, capsys):
    def fail_step():
        raise failure("private request data")

    parent, child = socket.socketpair()
    conn = SlaveConn(child)
    try:
        server = EngineCoordinator(DummyModelEngine(), conn)
        server.last_ticket = 23
        server._data = fail_step
        with pytest.raises(RuntimeError, match="engine worker connection") as caught:
            server._drive_data()
        assert isinstance(caught.value.__cause__, failure)
        log = capsys.readouterr().err
        assert "ticket=23" in log and "fail_step" in log
        assert "private request data" not in log
    finally:
        conn.close()
        parent.close()


@pytest.mark.parametrize(
    "world,fold,shm,export",
    [
        (1, False, False, False),
        (1, False, False, True),
        (2, False, False, False),
        (2, True, False, True),
        (2, True, True, False),
        (2, False, True, True),
    ],
)
def test_coordinator_dummy_full_lifecycle(world, fold, shm, export):
    proxy = TpEngineProxy(
        "dummy", world, in_process_rank0=fold, use_shm=shm, rpc_timeout_s=12
    )
    with session(proxy) as m:
        m.select(int(export))
        m.bind(export)
        m.activate("fresh" if export else "reattach")
        m.submit(
            c.StepSubmit(1, [acquire(), pages()], batch(member(), p.ExecMode.MIXED)),
            c.StepSubmit(
                2,
                [],
                batch(
                    member(p.StepAction.DECODE, pos=1, producer=1), p.ExecMode.DECODE
                ),
            ),
        )
        one, two = m.pop(), m.pop()
        assert [x.results[0].committed_pos for x in (one, two)] == [1, 2]
        assert all(x.status == p.OpStatusKind.OK for x in one.op_statuses)
        m.submit(
            c.StepSubmit(
                3,
                [
                    c.SaveOp(REF, 2, True, [c.SaveTarget(2, FIXED, 0, 3, 1, 0, 0)]),
                    c.ReleaseOp(REF),
                ],
            )
        )
        assert all(x.status == p.OpStatusKind.OK for x in m.pop().op_statuses)
        m.call("shutdown", "shutdown_ack", drain=True)


def test_cli_spawn_via_keel_engine_fd():
    with session() as m:
        m.select()
        m.bind()
        m.activate()
        m.call("shutdown", "shutdown_ack", drain=True)


def test_health_probe_during_prepare_and_partial_rank_failure():
    entered, finish = threading.Event(), threading.Event()

    class Partial(DummyModelEngine):
        def prepare_ranks(self, purpose):
            entered.set()
            assert finish.wait(5)
            return []

    engine = Partial()
    with session(engine) as m:
        m.select()
        m.bind()
        idx = m.mux.send_request(
            m.sock,
            dict(
                method="prepare",
                plan_id=1,
                purpose="fresh",
                binding_digest=binding_digest(m.bound),
            ),
        )
        assert entered.wait(5)
        probe = m.mux.send_request(m.sock, dict(method="health"), read_only=True)
        reply, _ = m.mux.wait_reply(m.sock, probe, read_only=True, timeout=2)
        assert reply["detail"] == "preparing"
        finish.set()
        reply, _ = m.mux.wait_reply(m.sock, idx, timeout=5)
        assert reply["status"] == "error" and "partial TP" in reply["detail"]
        assert not engine._attached_pools


def test_rollback_after_partial_binding():
    engine = DummyModelEngine()
    with session(engine) as m:
        m.select()
        m.bind()
        err = m.call("bind_region", "error", [m.fds[1]], **m.bound[0].to_dict())
        assert err["mutation_status"] == "unapplied"
        assert not engine._attached_pools


def test_complete_shapes_and_rank_local_geometry():
    a = p.StepShape(p.ExecMode.DECODE, 2, 8, 1, 3, 4)
    b = replace(a, member_count=4, context_class=2)
    c1 = replace(a, context_class=2)
    assert intersect_shapes(
        [[a.to_dict(), b.to_dict()], [c1.to_dict(), b.to_dict()]]
    ) == [b.to_dict()]
    assert intersect_shapes([[], None]) is None
    offers = [
        DummyModelEngine.from_kwargs(
            rank=i, tp_size=2, max_seqs=i + 4, slot_bytes=128 * (i + 1)
        ).offer(NONCE)
        for i in range(2)
    ]
    merged = merge_offers(offers, 2)
    assert merged["limits"]["max_active_requests"] == 4
    assert [r["slot_bytes"] for r in merged["kv_kinds"][0]["ranks"]] == [128, 256]
    offers[1]["identity"]["model_id"] = "bad"
    with pytest.raises(ValueError):
        merge_offers(offers, 2)


def test_request_interleaved_stream_credit_cancel_and_terminal_race():
    with session(
        DummyModelEngine.from_kwargs(owner="request", forced_tokens=[3, 5, 7])
    ) as m:
        m.select()
        assert not m.offer["kv_kinds"]
        m.activate()
        m.submit(start(1, 0), start(2, spec=replace(SPEC, stop_token_ids=[5])))
        events = [m.pop() for _ in range(3)]
        assert {
            x.stream_id
            for x in events
            if isinstance(x, c.RequestDecision) and x.accepted
        } == {1, 2}
        assert [x.tokens for x in events if isinstance(x, c.RequestDelta)] == [[3]]
        m.submit(c.Credit(2, 2, 10000))
        assert m.pop().tokens == [5]
        assert m.pop().outcome == p.RequestOutcome.STOP
        m.submit(
            c.RequestCancel(2, p.CancelReason.DRAIN),
            c.RequestCancel(1, p.CancelReason.DRAIN),
        )
        assert m.pop().outcome == p.RequestOutcome.CANCELLED
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.parametrize("fused", [True, False])
def test_masked_spec_partial_accept_stop_and_stale_generation(fused):
    engine = DummyModelEngine.from_kwargs(
        state_only=True, forced_tokens=[2, 7, 5, 9], accept_width=1
    )
    offer = engine.offer(NONCE)
    engine.select(plan(offer, int(fused)))
    spec = replace(SPEC, stop_token_ids=[5])
    first = engine.run_batch(
        c.StepSubmit(1, [acquire(spec=spec)], batch(member(), p.ExecMode.MIXED))
    )
    assert first.results[0].tokens == [2]
    if not fused:
        draft = engine.run_batch(
            c.StepSubmit(
                2,
                [],
                batch(
                    member(p.StepAction.DRAFT, k=2, pos=1, producer=1),
                    p.ExecMode.SPEC_DRAFT,
                ),
            )
        )
        assert draft.results[0].tokens == [7, 5] and draft.results[0].committed_pos == 1
    m = member(
        p.StepAction.DECODE if fused else p.StepAction.VERIFY,
        k=2,
        pos=1,
        producer=1 if fused else 2,
    )
    result = engine.run_batch(
        c.StepSubmit(
            3, [], batch(m, p.ExecMode.DECODE if fused else p.ExecMode.SPEC_VERIFY)
        )
    ).results[0]
    assert result.tokens == [7, 5] and result.finish_reason == p.FinishReason.STOP
    assert result.accepted_proposals == 1 and result.committed_pos == 3
    suppressed = engine.run_batch(
        c.StepSubmit(
            4,
            [],
            batch(member(p.StepAction.DECODE, pos=3, producer=3), p.ExecMode.DECODE),
        )
    )
    assert suppressed.results[0].status == p.MemberStatus.SKIPPED
    ref = c.SlotRef(0, 2)
    done = engine.run_batch(
        c.StepSubmit(
            5,
            [c.ReleaseOp(REF), acquire(ref), c.ReleaseOp(REF)],
            batch(member(ref=ref)),
        )
    )
    assert done.op_statuses[-1].status == p.OpStatusKind.FAILED
    assert done.results[0].slot_ref == ref and done.results[0].tokens == [2]
    stale = engine.run_batch(c.StepSubmit(6, [], batch(member())))
    assert (
        stale.results[0].status == p.MemberStatus.FAULT
        and engine.slots.require(ref).position == 1
    )


@pytest.mark.parametrize(
    "world,fold,shm",
    [(1, False, False), (2, False, True), (2, True, True), (2, False, False)],
)
def test_tp_span_commit_and_reuse(world, fold, shm):
    engine = TpEngineProxy(
        "dummy",
        world,
        dict(variable_pages=True, variable_frontier=True),
        in_process_rank0=fold,
        use_shm=shm,
        rpc_timeout_s=10,
    )
    with session(engine) as m:
        m.select(1)
        m.bind(True)
        m.activate()
        mapper = c.MapPagesOp(REF, 0, 1, 1, 0, RW, SPAN, spans=[c.SpanEntry(0, 128, 0)])
        m.submit(
            c.StepSubmit(
                1,
                [acquire(spec=replace(SPEC, prompt_len=4)), mapper],
                batch(member(length=4)),
            )
        )
        first = m.pop()
        assert first.writes == [c.WriteReceipt(0xFFFFFFFF, REF, 0, 0, 32)]
        token = first.results[0].tokens[0]
        target = c.SaveTarget(2, SPAN, 0, 3, 1, 0, 128)
        m.submit(c.StepSubmit(2, [c.SaveOp(REF, 4, True, [target])]))
        assert m.pop().writes == [c.WriteReceipt(0, REF, 0, 2, 16)]
        snap = c.SnapshotRef(2, SPAN, 0, 3, 1, 0, 16)
        restore = c.RestoreOp(
            REF,
            4,
            4,
            4,
            1,
            8,
            16,
            1,
            token,
            handoff=True,
            snapshots=[snap],
            history_tokens=[token],
        )
        bad = replace(restore, snapshots=[replace(snap, region_gen=3)])
        m.submit(c.StepSubmit(3, [bad, c.ReleaseOp(REF)]), c.StepSubmit(4, [restore]))
        assert [x.status for x in m.pop().op_statuses] == [
            p.OpStatusKind.FAILED,
            p.OpStatusKind.SKIPPED,
        ]
        assert m.pop().op_statuses[0].status == p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)


def test_busy_worker_retires_pipeline_before_collecting_cycles(monkeypatch):
    import weakref

    from vllm.keel.runtime import worker_gc

    class Cycle:
        pass

    class BusyEngine(DummyModelEngine):
        worker_gc_enabled = True
        waiting = None

        def submit_pipelined_steps_raw(self, raw):
            assert self.waiting is None
            item = Cycle()
            item.link = item
            self.cycle = weakref.ref(item)
            self.waiting = [
                c.encode_step_done(c.StepDone(c.decode_step_submit(x).ticket))
                for x in raw
            ]
            return []

        def has_pending_step(self):
            return self.waiting is not None

        def poll_pipelined_step_raw(self):
            return []

        def drain_pipelined_step_raw(self):
            assert self.cycle() is not None
            done, self.waiting = self.waiting, None
            return done

        def collect_idle_gc(self, *, pressure_only):
            assert self.waiting is None
            if hasattr(self, "cycle") and self.cycle() is not None:
                assert policy.full_overdue()
                policy.collect_idle(pressure_only=pressure_only)
                assert self.cycle() is None
            return True

    monkeypatch.setenv("KEEL_PIPELINE_DEPTH", "1")
    monkeypatch.setattr(worker_gc, "FULL_INTERVAL_S", 0.0)
    policy = worker_gc.WorkerGC()
    try:
        engine = BusyEngine()
        with session(engine) as m:
            m.select()
            m.bind()
            m.activate()
            step = batch(member(p.StepAction.DECODE), p.ExecMode.DECODE)
            m.submit(*(c.StepSubmit(t, [], step) for t in range(1, 5)))
            assert [m.pop().ticket for _ in range(4)] == [1, 2, 3, 4]
            assert engine.cycle() is None
            m.call("shutdown", "shutdown_ack", drain=True)
    finally:
        policy.restore()


def test_ordered_aux_retires_before_following_step_in_same_ring_batch():
    class OrderedEngine(DummyModelEngine):
        def offer(self, session_id):
            offer = super().offer(session_id)
            offer["aux"]["independent_execution"] = False
            return offer

    engine = OrderedEngine()
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        task = c.AuxSubmit(
            1,
            engine.registry.ids["aux", "vendor.dummy.media"],
            0,
            [],
            [],
            [c.ArtifactKey(bytes(16), bytes(32), bytes(16), bytes(16))],
            [],
            b"",
        )
        m.submit(task, c.StepSubmit(2, [acquire()]))
        first, second = m.pop(), m.pop()
        assert (first.ticket, second.ticket) == (1, 2)
        assert first.readers_released
        assert second.op_statuses[0].status == p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)


def test_aux_oldest_makes_progress_with_more_independent_work(monkeypatch):
    monkeypatch.setenv("KEEL_PIPELINE_DEPTH", "2")
    engine = DummyModelEngine()
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        key = c.ArtifactKey(bytes(16), bytes(32), bytes(16), bytes(16))
        task = c.AuxSubmit(
            1,
            engine.registry.ids["aux", "vendor.dummy.media"],
            0,
            [],
            [],
            [key],
            [],
            b"",
        )
        m.submit(*(replace(task, ticket=i) for i in range(1, 5)))
        done = [m.pop().ticket for _ in range(4)]
        assert sorted(done) == [1, 2, 3, 4]
        assert 1 in done[:2]
        m.call("shutdown", "shutdown_ack", drain=True)


def test_aux_cancel_out_of_order_transfer_and_cache():
    engine = DummyModelEngine()
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        key = c.ArtifactKey(bytes(16), bytes(32), bytes(16), bytes(16))
        task = c.AuxSubmit(
            1,
            engine.registry.ids["aux", "vendor.dummy.media"],
            0,
            [],
            [],
            [key],
            [],
            b"",
        )
        m.submit(task, replace(task, ticket=2))
        assert [m.pop().ticket, m.pop().ticket] == [2, 1]
        m.submit(replace(task, ticket=3), c.AuxCancel(3, p.CancelReason.DRAIN))
        assert m.pop().items[0].status == p.AuxItemStatus.CANCELLED
        m.submit(
            c.TransferCommand(
                4, 9, p.TransferOp.RESERVE_READ, False, 1, 1, 0, bytes(32), 1
            ),
            c.CacheSync(1, 0, p.CacheSyncOp.RESET_FEED, "tenant"),
        )
        assert m.pop().status == p.TransferStatus.DECLINED
        assert m.pop().kind == p.CacheEventKind.RESET
        m.call("shutdown", "shutdown_ack", drain=True)


def test_schema_mismatch_precedes_fd_exchange():
    with session(DummyModelEngine()) as m:
        result = m.call(
            "hello",
            "error",
            session_id=NONCE,
            protocol_version=1,
            core_schema_digest="0" * 64,
            limits=limits(4096, 8),
        )
        assert (
            result["domain"] == "negotiation"
            and result["mutation_status"] == "unapplied"
        )
        assert not m.fds


def test_reject_unselected_required_generation_and_reuse_slot_without_mutation():
    e = DummyModelEngine.from_kwargs(state_only=True)
    e.select(plan(e.offer(NONCE)))
    for i in range(3):
        w = c.ExtWriter()
        if i == 0:
            w.push(65535, True, b"x")
        elif i == 1:
            w.push(e.registry.ids["restore", "std.gen_state"], True, bytes(40))
        else:
            w.push(1, True, bytes(8))
            w.push(1, True, bytes(8))
        result = e.run_batch(
            c.StepSubmit(i + 1, [acquire(spec=replace(SPEC, ext=w.to_bytes()))])
        )
        assert result.op_statuses[0].status == p.OpStatusKind.FAILED and not len(
            e.slots
        )
    assert (
        e.run_batch(c.StepSubmit(4, [acquire()])).op_statuses[0].status
        == p.OpStatusKind.OK
    )


def test_output_capacity_rejects_before_slot_mutation():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    engine.set_output_limit(128)
    result = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    assert result.results[0].fault_code == 51 and len(engine.slots) == 0


def test_failed_tp_bind_closes_export_and_received_descriptors():
    before = len(os.listdir("/proc/self/fd"))
    proxy = TpEngineProxy("dummy", 2, in_process_rank0=True, rpc_timeout_s=10)
    with session(proxy) as m:
        m.select(1)
        m.bind(True)
        reply = m.call(
            "export_region", "error", region_id=1, region_gen=1, rank=1, kind=0
        )
        assert reply["mutation_status"] == "unapplied"
    assert len(os.listdir("/proc/self/fd")) == before


def test_command_space_wakes_master_without_a_completion():
    from vllm.keel.ipc.schema_constants import RING_TAG_STEP_SUBMIT

    parent, child = socket.socketpair()
    conn = SlaveConn(child)
    rings, fd = SharedRings.create(4096, 4096)
    cmd, evt = EventFd.create(), EventFd.create()
    try:
        conn.attach_ring(4096, 4096, [fd, os.dup(cmd.fd), os.dup(evt.fd)])
        writer = RingWriter(rings, True, cmd)
        assert writer.try_push(RING_TAG_STEP_SUBMIT, 0, bytes(writer.max_payload))
        assert not writer.try_push(RING_TAG_STEP_SUBMIT, 0, b"retry")
        cmd.drain()
        assert conn._cmd_reader.try_pop() is not None
        assert evt.drain() == 1
        assert cmd.drain() == 0
    finally:
        conn.close()
        parent.close()
        rings.close()
        cmd.close()
        evt.close()


def test_full_event_ring_services_health_and_preserves_ticket_order():
    from vllm.keel.ipc.shm_ring import _CTL_SPACE_WAIT

    with session(DummyModelEngine.from_kwargs(max_queue_depth=140)) as m:
        m.select(evt_size=4096, tickets=140)
        m.bind()
        m.activate()
        tickets = list(range(1, 141))
        m.submit(*(c.StepSubmit(i, [c.ReleaseOp(REF)]) for i in tickets))
        deadline = time.monotonic() + 5
        while not m.resources[2].load_ctl(False, _CTL_SPACE_WAIT):
            assert time.monotonic() < deadline
        assert m.call("health", "health_ok")["ready"]
        assert [m.pop().ticket for _ in tickets] == tickets
        m.call("shutdown", "shutdown_ack", drain=True)


def test_mapping_restore_preserves_gaps_rights_and_unaffected_ranges():
    mappings = PageMappings()
    ro = p.AccessRights(True, False)
    mappings.map_pages(replace(pages(), pages=[11, 12, 13, 14], access=ro))
    mappings.map_pages(replace(pages(), first_page=1, pages=[21, 22], region_id=5))
    mappings.map_pages(replace(pages(), first_page=6, pages=[99]))
    span = c.SpanEntry(16, 128, 32)
    mappings.map_pages(c.MapPagesOp(REF, 1, 7, 1, 2, ro, SPAN, spans=[span]))

    mappings.check_access(0, 0, 4, 4)
    with pytest.raises(ValueError, match="protected page"):
        mappings.check_access(0, 0, 4, 3)
    with pytest.raises(KeyError):
        mappings.check_access(0, 0, 7, 7)
    whole = mappings.prefix(None)
    cut = mappings.prefix(3)
    with pytest.raises(KeyError):
        cut.check_access(0, 0, 4, 4)
    assert dict(cut) == {
        (0, 0): (1, 11, ro),
        (0, 1): (5, 21, RW),
        (0, 2): (5, 22, RW),
        (1, 2): (7, span, ro),
    }
    assert not mappings.prefix(0)
    assert mappings.prefix(2)[0, 1] == (5, 21, RW)
    assert (0, 2) not in mappings.prefix(2)
    mappings.map_pages(replace(pages(), first_page=2, pages=[40, 41, 42, 43, 44]))
    assert mappings[0, 6] == (1, 44, RW)
    assert whole[0, 3] == (1, 14, ro)
    assert whole[0, 6] == (1, 99, RW)
    assert (0, 4) not in whole
    assert cut[0, 2] == (5, 22, RW)
    cut.check_access(0, 0, 3, 1)
    with pytest.raises(ValueError, match="protected page"):
        whole.check_access(0, 1, 4, 1)
    with pytest.raises(KeyError):
        whole.check_access(0, 3, 7, 7)
    with pytest.raises(KeyError):
        cut.check_access(0, 0, 4, 1)


def test_span_replay_keeps_committed_bytes_protected():
    mappings = PageMappings()
    spans = [c.SpanEntry(0, 128, 32), c.SpanEntry(128, 128, 0)]
    mappings.map_pages(c.MapPagesOp(REF, 1, 7, 1, 5, RW, SPAN, spans=spans))
    mappings.check_access(1, 5, 7, 6)
    with pytest.raises(ValueError, match="protected page"):
        mappings.check_access(1, 5, 7, 5)


def test_replay_keeps_cached_fixed_slots_unchanged():
    with session(DummyModelEngine()) as m:
        m.select()
        m.bind()
        m.activate()
        fd = m.fds[1]
        binding = m.bound[0]
        os.pwrite(fd, b"U" * binding.backing_extent, 0)
        step = batch(replace(member(length=5), protected_prefix_end=4))
        m.submit(
            c.StepSubmit(1, [acquire(spec=replace(SPEC, prompt_len=5)), pages()], step)
        )
        assert m.pop().results[0].committed_pos == 5
        for part in binding.placements:
            assert os.pread(fd, part.len, part.base) == b"U" * part.len
            assert os.pread(fd, part.len, part.base + part.stride) != b"U" * part.len
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.parametrize("fold", [False, True])
def test_tp_large_span_receipts_survive_swmr(fold):
    count = 4096
    n = 4 * count
    proxy = TpEngineProxy(
        "dummy",
        2,
        dict(
            variable_pages=True,
            export_slots=count,
            max_context=n + 16,
            max_batch_tokens=n + 8,
        ),
        in_process_rank0=fold,
        use_shm=True,
        rpc_timeout_s=15,
    )
    with session(proxy) as m:
        m.select(1, size=1 << 20)
        m.bind(True)
        m.activate()
        mapper = c.MapPagesOp(
            REF,
            0,
            1,
            1,
            0,
            RW,
            SPAN,
            spans=[c.SpanEntry(i * 32, 32, 0) for i in range(count)],
        )
        m.submit(
            c.StepSubmit(
                1,
                [acquire(spec=replace(SPEC, prompt_len=n)), mapper],
                batch(member(length=n)),
            )
        )
        assert m.pop().writes == [
            c.WriteReceipt(0xFFFFFFFF, REF, i, 0, 32) for i in range(count)
        ]
        assert m.call("health", "health_ok")["ready"]
        m.call("shutdown", "shutdown_ack", drain=True)


def test_tp_rendezvous_desync_does_not_wait_for_a_second_reply():
    from vllm.keel.runtime.engine_base import ExtCallError
    from vllm.keel.runtime.tp_worker import tp_barrier

    class BarrierRank(DummyModelEngine):
        def health(self):
            tp_barrier("only-rank-zero")
            return super().health()

    proxy = TpEngineProxy(
        model_impl="dummy",
        direct_engine=BarrierRank.from_kwargs(tp_size=2),
        in_process_rank0=True,
        tp_size=2,
        rpc_timeout_s=10,
    )
    try:
        proxy.load_weights()
        done = threading.Event()

        def check_health():
            try:
                proxy.health()
            except ExtCallError as error:
                if error.code == "rendezvous_desync":
                    done.set()

        worker = threading.Thread(target=check_health)
        worker.start()
        try:
            assert done.wait(3), "rank zero blocked after consuming the final reply"
        finally:
            worker.join(timeout=12)
        assert proxy.offer(NONCE)["identity"]["world_size"] == 2
    finally:
        proxy.shutdown()


def test_op_fault_preserves_every_step_member():
    bad = c.SlotRef(1, 1)
    with session(DummyModelEngine()) as m:
        m.select()
        m.bind()
        m.activate()
        step = c.StepBatch(
            p.StepShape(p.ExecMode.PREFILL, 2, 2, 0),
            2,
            None,
            [member(ref=bad), replace(member(), tokens_offset=1)],
            [1, 2],
            0,
            b"",
        )
        m.submit(c.StepSubmit(1, [acquire(), pages(), pages(bad)], step))
        done = m.pop()
        assert done.op_statuses[2].status == p.OpStatusKind.FAILED
        assert [r.slot_ref for r in done.results] == [bad, REF]
        assert done.results[0].status == p.MemberStatus.SKIPPED
        assert done.results[1].committed_pos == 1
        m.call("shutdown", "shutdown_ack", drain=True)


def test_listener_reclaims_only_stale_socket_and_preserves_successor(tmp_path):
    from vllm.keel.runtime.coordinator import SlaveListener

    path = tmp_path / "engine.sock"
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(str(path))
    listener = SlaveListener(path)
    try:
        with pytest.raises(OSError):
            SlaveListener(path)
        with socket.socket(socket.AF_UNIX) as master:
            master.connect(str(path))
            conn = listener.accept()
            try:
                master.sendall(b"a")
                assert conn._control.recv(1) == b"a"
            finally:
                conn.close()
        path.unlink()
        path.write_text("successor")
    finally:
        listener.close()
    assert path.read_text() == "successor"
    with pytest.raises(OSError):
        SlaveListener(path)


@pytest.mark.parametrize("use_shm", [False, True])
def test_tp_control_timeout_retires_the_group(use_shm):
    proxy = TpEngineProxy(
        model_impl="dummy",
        tp_size=2,
        in_process_rank0=True,
        use_shm=use_shm,
        rpc_timeout_s=0,
    )
    try:
        with pytest.raises(TimeoutError):
            proxy.load_weights()
        ready, detail = proxy.health()
        assert not ready and "transport" in detail
        with pytest.raises(BrokenPipeError):
            proxy.run_batch(c.StepSubmit(1, [c.ReleaseOp(REF)]))
    finally:
        proxy.shutdown(drain=False)


def test_failed_extension_does_not_close_a_reused_descriptor():
    from vllm.keel.runtime.engine_base import ExtCallError
    from vllm.keel.runtime.extensions import descriptor

    replacement = EventFd.create()
    received = []

    class ReusingEngine(DummyModelEngine):
        def offer(self, session_id):
            offer = super().offer(session_id)
            desc = descriptor("vendor.dummy.reject", "control", 64, "bytes")
            desc["control_fd_arity"] = [1, 0]
            offer["extensions"].append(desc)
            return offer

        def ext_call(self, op, params, fds):
            (fd,) = fds
            received.append(os.get_inheritable(fd))
            os.dup2(replacement.fd, fd, inheritable=False)
            received.append(fd)
            raise ExtCallError("extension_failed", "intentional rejection")

    try:
        with session(ReusingEngine()) as m:
            m.select()
            m.call(
                "ext_call",
                "error",
                [replacement.fd],
                schema_id=len(m.plan["extensions"]),
                mutating=False,
                params={},
            )
            inherited, fd = received
            assert not inherited
            os.eventfd_write(fd, 1)
            assert replacement.drain() == 1
    finally:
        replacement.close()
        if len(received) == 2:
            p.close_fds([received[1]])


def test_draining_shutdown_terminates_accepted_stream_without_more_credit():
    engine = DummyModelEngine.from_kwargs(owner="request", forced_tokens=[3, 5, 7])
    with session(engine) as master:
        master.select()
        master.activate()
        master.submit(start(1, credit=0))
        assert master.pop().accepted
        rpc = master.mux.send_request(master.sock, dict(method="shutdown", drain=True))
        reply, _ = master.mux.wait_reply(master.sock, rpc, timeout=2)
        assert reply["status"] == "shutdown_ack"
        end = master.pop()
        assert end.stream_id == 1 and end.outcome == p.RequestOutcome.CANCELLED
        assert end.final_count == end.next_sequence == 0


@pytest.mark.parametrize("use_shm", [True, False])
def test_tp_rank_zero_failure_retires_the_published_slot(use_shm):
    class FailingRank(DummyModelEngine):
        def run_batches_raw_pipelined(self, raw):
            raise RuntimeError("rank zero execution failed")

    proxy = TpEngineProxy(
        model_impl="dummy",
        direct_engine=FailingRank.from_kwargs(tp_size=2),
        in_process_rank0=True,
        tp_size=2,
        use_shm=use_shm,
        rpc_timeout_s=10,
    )
    try:
        proxy.load_weights()
        proxy.select(plan(proxy.offer(NONCE)))
        batch = c.StepSubmit(1, [c.ReleaseOp(REF)])
        with pytest.raises(RuntimeError, match="rank zero execution failed"):
            proxy.run_batch(batch)
        assert not proxy.health()[0]
        with pytest.raises(BrokenPipeError):
            proxy.run_batch(replace(batch, ticket=2))
    finally:
        proxy.shutdown(False)


def test_coordinator_flushes_sync_steps_immediately_and_preserves_async_pipelining(
    monkeypatch,
):
    """PREFILL/CHUNKED_PREFILL/MIXED/ops-only tickets must never bundle >1 per call and must
    publish STEP_DONE(T_N) before T_{N+1} completes, while DECODE & SPEC_DRAFT->SPEC_VERIFY
    retain full depth-2 pipelining with all OK statuses."""
    monkeypatch.setenv("KEEL_PIPELINE_DEPTH", "2")
    unblock_second_prefill = threading.Event()
    unblock_before_decode_pair = threading.Event()
    calls: list[list[int]] = []

    class InstrumentedEngine(DummyModelEngine):
        def run_batches_raw_pipelined(self, raw, *, tracer=None):
            tickets = [c.decode_step_submit(r).ticket for r in raw]
            calls.append(tickets)
            if tickets == [2]:
                assert unblock_second_prefill.wait(timeout=5.0), (
                    "ticket 2 blocked waiting for master to receive ticket 1 STEP_DONE"
                )
            elif tickets == [4]:
                assert unblock_before_decode_pair.wait(timeout=5.0), (
                    "ticket 4 waited for master to enqueue decode pair [5, 6]"
                )
            return super().run_batches_raw_pipelined(raw, tracer=tracer)

    def assert_all_ok(done: c.StepDone):
        assert all(op.status == p.OpStatusKind.OK for op in done.op_statuses), (
            f"ticket {done.ticket} op_statuses failed: {done.op_statuses}"
        )
        assert all(r.status == p.MemberStatus.OK for r in done.results), (
            f"ticket {done.ticket} results failed: {done.results}"
        )

    engine = InstrumentedEngine.from_kwargs(state_only=True, support_spec=True)
    spec2 = replace(SPEC, prompt_len=2)
    slot0 = c.SlotRef(0, 1)
    slot1 = c.SlotRef(1, 2)
    slot1_re = c.SlotRef(1, 3)
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()

        # 1. Two PREFILL tickets submitted back-to-back: ticket 1's STEP_DONE must
        #    arrive on the event ring BEFORE ticket 2 is allowed to finish!
        m.submit(
            c.StepSubmit(1, [acquire(slot0, spec=spec2)], batch(member(ref=slot0, length=2))),
            c.StepSubmit(2, [acquire(slot1, spec=spec2)], batch(member(ref=slot1, length=2))),
        )
        done1 = m.pop()
        assert done1.ticket == 1
        assert_all_ok(done1)
        assert done1.results[0].committed_pos == 2
        unblock_second_prefill.set()
        done2 = m.pop()
        assert done2.ticket == 2
        assert_all_ok(done2)
        assert done2.results[0].committed_pos == 2

        # 2. Ops-only + CHUNKED_PREFILL back-to-back must run individually.
        #    Gate ticket 4 briefly so tickets 5 & 6 arrive together in the ring for step 3.
        m.submit(
            c.StepSubmit(3, [c.ReleaseOp(slot1)]),
            c.StepSubmit(
                4,
                [acquire(slot1_re, spec=spec2)],
                batch(member(ref=slot1_re, length=2), mode=p.ExecMode.CHUNKED_PREFILL),
            ),
        )
        done3 = m.pop()
        assert done3.ticket == 3
        assert_all_ok(done3)

        # 3. Enqueue two DECODE tickets while ticket 4 is gated so coordinator pops both [5, 6]
        #    in one depth-2 batch and bundles them.
        d5 = c.StepSubmit(
            5,
            [],
            batch(
                member(p.StepAction.DECODE, ref=slot0, pos=2, producer=1),
                mode=p.ExecMode.DECODE,
            ),
        )
        d6 = c.StepSubmit(
            6,
            [],
            batch(
                member(p.StepAction.DECODE, ref=slot1_re, pos=2, producer=4),
                mode=p.ExecMode.DECODE,
            ),
        )
        m.submit(d5, d6)
        unblock_before_decode_pair.set()
        done4, done5, done6 = m.pop(), m.pop(), m.pop()
        assert [done4.ticket, done5.ticket, done6.ticket] == [4, 5, 6]
        for d in (done4, done5, done6):
            assert_all_ok(d)
        assert done4.results[0].committed_pos == 2
        assert done5.results[0].committed_pos == 3
        assert done6.results[0].committed_pos == 3

        # 4. SPEC_DRAFT -> SPEC_VERIFY pair MUST bundle in depth-2 pipeline.
        draft = c.StepSubmit(
            7,
            [],
            batch(
                member(p.StepAction.DRAFT, ref=slot0, pos=3, k=2, producer=5),
                mode=p.ExecMode.SPEC_DRAFT,
            ),
        )
        verify = c.StepSubmit(
            8,
            [],
            batch(
                member(p.StepAction.VERIFY, ref=slot0, pos=3, k=2, producer=7),
                mode=p.ExecMode.SPEC_VERIFY,
            ),
        )
        m.submit(draft, verify)
        done7, done8 = m.pop(), m.pop()
        assert [done7.ticket, done8.ticket] == [7, 8]
        assert_all_ok(done7)
        assert_all_ok(done8)
        assert done8.results[0].committed_pos > 3

        # 5. DECODE followed by MIXED (sync) must flush DECODE separately from MIXED.
        slot2 = c.SlotRef(2, 4)
        d9 = c.StepSubmit(
            9,
            [],
            batch(
                member(p.StepAction.DECODE, ref=slot1_re, pos=3, producer=6),
                mode=p.ExecMode.DECODE,
            ),
        )
        mixed_m = [
            member(p.StepAction.PREFILL, ref=slot2, pos=0, length=2),
            member(p.StepAction.DECODE, ref=slot1_re, pos=4, producer=9),
        ]
        mixed_batch = c.StepBatch(
            p.StepShape(p.ExecMode.MIXED, 2, 3, 0, 0, 0),
            6,
            None,
            mixed_m,
            [10, 11],
            0,
            b"",
        )
        m10 = c.StepSubmit(10, [acquire(slot2, spec=spec2)], mixed_batch)
        m.submit(d9, m10)
        done9, done10 = m.pop(), m.pop()
        assert [done9.ticket, done10.ticket] == [9, 10]
        assert_all_ok(done9)
        assert_all_ok(done10)

        m.call("shutdown", "shutdown_ack", drain=True)

    # Verify sync tickets (1, 2, 3, 4, 10) were NEVER bundled (>1), while async pairs
    # ([5, 6] DECODE and [7, 8] SPEC_DRAFT->SPEC_VERIFY) bundled cleanly.
    for t in (1, 2, 3, 4, 10):
        assert [t] in calls, f"sync ticket {t} must run individually: {calls}"
    for grp in calls:
        if any(t in (1, 2, 3, 4, 10) for t in grp):
            assert len(grp) == 1, f"sync ticket was bundled: {grp}"
    assert [5, 6] in calls, f"DECODE pair must bundle: {calls}"
    assert [7, 8] in calls, f"SPEC_DRAFT->SPEC_VERIFY pair must bundle: {calls}"


def test_coordinator_defers_remaining_sync_tickets_when_event_ring_is_full(monkeypatch):
    """When a synchronous ticket's STEP_DONE hits a full event ring, coordinator must defer
    remaining popped commands instead of executing ticket 2 behind an undelivered ticket 1."""
    monkeypatch.setenv("KEEL_PIPELINE_DEPTH", "2")
    engine = DummyModelEngine.from_kwargs(state_only=True)
    spec2 = replace(SPEC, prompt_len=2)
    engine.select(plan(engine.offer(NONCE)))
    slot0 = c.SlotRef(0, 1)
    slot1 = c.SlotRef(1, 2)
    raw1 = c.encode_step_submit(
        c.StepSubmit(1, [acquire(slot0, spec=spec2)], batch(member(ref=slot0, length=2)))
    )
    raw2 = c.encode_step_submit(
        c.StepSubmit(2, [acquire(slot1, spec=spec2)], batch(member(ref=slot1, length=2)))
    )

    executed: list[list[int]] = []
    orig_run = engine.run_batches_raw_pipelined

    def tracked_run(raw, *, tracer=None):
        executed.append([c.decode_step_submit(r).ticket for r in raw])
        return orig_run(raw, tracer=tracer)

    engine.run_batches_raw_pipelined = tracked_run

    class FakeReader:
        def __init__(self, items):
            self.items = list(items)

        def try_pop_many_raw(self, n):
            out = self.items[:n]
            del self.items[:n]
            return out

        def spin_wait_data(self, _us):
            return False

    class FakeWriter:
        max_payload = 65536

        def __init__(self):
            self.allow_push = False
            self.pushed = []

        def try_push(self, tag, flags, data):
            if not self.allow_push:
                return False
            self.pushed.append((tag, flags, data))
            return True

    class FakeConn:
        def __init__(self, reader, writer):
            self._cmd_reader = reader
            self._evt_writer = writer

    writer = FakeWriter()
    reader = FakeReader([(1, 0, raw1), (1, 0, raw2)])
    coord = EngineCoordinator(engine, FakeConn(reader, writer))
    coord.plan = engine.plan

    # Event ring is full: ticket 1 executes, fails to push STEP_DONE, and ticket 2 MUST be deferred!
    assert coord._data() is False
    assert executed == [[1]]
    assert len(coord.pending) == 1
    assert len(coord._deferred_records) == 1

    # While event ring stays full, ticket 2 still must not execute.
    assert coord._data() is False
    assert executed == [[1]]

    # Once event ring space frees up, ticket 1 publishes first, then ticket 2 executes and publishes.
    writer.allow_push = True
    assert coord._data() is True
    assert executed == [[1], [2]]
    assert not coord.pending and not coord._deferred_records
    done1 = c.decode_step_done(writer.pushed[0][2])
    done2 = c.decode_step_done(writer.pushed[1][2])
    assert [done1.ticket, done2.ticket] == [1, 2]
    assert all(r.status == p.MemberStatus.OK for r in done1.results)
    assert all(r.status == p.MemberStatus.OK for r in done2.results)


def test_failed_region_release_ends_session_without_certifying_unapplied():
    class FailedRelease(DummyModelEngine):
        def unbind_region(self, region_id):
            super().unbind_region(region_id)
            if region_id == 1:
                raise RuntimeError("device mapping release failed")

    with session(FailedRelease()) as master:
        master.select()
        master.bind()
        master.activate()
        spec = master.bound[0]
        reply = master.call(
            "unbind_region",
            "error",
            region_id=spec.region_id,
            region_gen=spec.region_gen,
        )
        assert reply["mutation_status"] == "indeterminate"
        assert reply["domain"] == "memory"
        assert not reply["retryable"]


@pytest.mark.parametrize("use_shm", [True, False])
def test_tp_failed_rank_zero_load_retires_the_group(use_shm):
    class FailedLoad(DummyModelEngine):
        def load_weights(self):
            raise MemoryError("rank zero out of memory")

    proxy = TpEngineProxy(
        model_impl="dummy",
        direct_engine=FailedLoad.from_kwargs(tp_size=2),
        in_process_rank0=True,
        tp_size=2,
        use_shm=use_shm,
        rpc_timeout_s=10,
    )
    try:
        with pytest.raises(MemoryError, match="rank zero out of memory"):
            proxy.load_weights()
        assert not proxy.health()[0]
        with pytest.raises(BrokenPipeError):
            proxy.offer(NONCE)
    finally:
        proxy.shutdown(False)


def test_stage_local_state_requires_complete_inventory_and_owners():
    offers = [
        DummyModelEngine.from_kwargs(rank=i, tp_size=2).offer(NONCE)
        for i in range(2)
    ]
    offers[0]["kv_kinds"][0]["ranks"] = []
    merged = merge_offers(offers, 2)
    assert [r["rank"] for r in merged["kv_kinds"][0]["ranks"]] == [1]
    assert len(merged["memory"]["ranks"]) == 2
    rows = offers[1]["kv_kinds"][0]["ranks"]
    rows[0]["gpu_uuid"] = "wrong"
    with pytest.raises(ValueError, match="inconsistent KV kind"):
        merge_offers(offers, 2)
    rows.clear()
    with pytest.raises(ValueError, match="no participating rank"):
        merge_offers(offers, 2)


def test_binding_cannot_omit_negotiated_layout():
    class NamedEngine(DummyModelEngine):
        def offer(self, session_id):
            offer = super().offer(session_id)
            offer["kv_kinds"][0]["schema"]["layout"] = "named-layout"
            return offer

    with session(NamedEngine.from_kwargs()) as m:
        m.select()
        reply = m.bind(omit_sharding=True)
        assert reply["detail"] == "sharding mismatch"
        assert reply["mutation_status"] == "unapplied"


def test_verify_width_checked_against_selected_execution_and_members():
    from dataclasses import replace

    engine = DummyModelEngine.from_kwargs(state_only=True, support_spec=True)
    try:
        offer = engine.offer(NONCE)
        verify = member(p.StepAction.VERIFY, k=3, producer=1)
        base = batch(verify, p.ExecMode.SPEC_VERIFY)
        step = replace(base, verify_width=4)
        engine.select(plan(offer))
        for ticket, invalid in enumerate((
            replace(step, members=[replace(verify, spec_width=2)]),
            replace(step, members=[replace(verify, action=p.StepAction.DRAFT)]),
            replace(step, shape=replace(step.shape, spec_width=5)),
        ), 1):
            with pytest.raises(ValueError, match="verify width"):
                engine.run_batch(c.StepSubmit(ticket, step=invalid))
        engine.select(plan(offer, execution=1))
        with pytest.raises(ValueError, match="verify width"):
            engine.run_batch(c.StepSubmit(4, step=step))
    finally:
        engine.shutdown()
