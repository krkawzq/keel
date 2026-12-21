# SPDX-License-Identifier: Apache-2.0
"""Nonblocking speculative dispatch and ordered dependent cursors."""

import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.keel.helpers.coordinator import (
    NONCE,
    SPEC,
    acquire,
    batch,
    member,
    plan,
    session,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.shm_ring import _CTL_DATA_WAIT
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.coordinator import EngineCoordinator


def speculative(ticket, draft, pos=1):
    action = p.StepAction.DRAFT if draft else p.StepAction.VERIFY
    mode = p.ExecMode.SPEC_DRAFT if draft else p.ExecMode.SPEC_VERIFY
    m = member(action, k=2, pos=pos, producer=ticket - 1)
    m = replace(m, flags=p.MEMBER_FLAG_DEPENDENT_POS)
    return c.encode_step_submit(c.StepSubmit(ticket, [], batch(m, mode)))


def coordinator(monkeypatch, spin=100):
    monkeypatch.setenv("KEEL_PIPELINE_DEPTH", "2")
    reader = Mock()
    reader.spin_wait_data.side_effect = AssertionError("spin with work ready")
    writer = Mock(max_payload=65536)
    engine = Mock()
    engine.run_batches_raw_pipelined.side_effect = lambda steps: list(steps)
    conn = SimpleNamespace(_cmd_reader=reader, _evt_writer=writer)
    coord = EngineCoordinator(engine, conn, spin_us=spin)
    coord.plan = {
        "execution": {"device_cursor_resolution": True},
        "limits": {"max_unretired_tickets": 2},
    }
    return coord, reader, writer


@pytest.mark.parametrize("spin", [0, 150])
@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("paired", [True, False])
def test_ready_step_dispatches_without_wait(monkeypatch, spin, draft, paired):
    coord, reader, writer = coordinator(monkeypatch, spin)
    first = speculative(2, draft)
    second = speculative(3, not draft)
    tag = sc.RING_TAG_STEP_SUBMIT
    reader.try_pop_many_raw.side_effect = [
        [(tag, 0, first)],
        [(tag, 0, second)] if paired else [],
    ]
    assert coord._data()
    assert [call.args[0] for call in reader.try_pop_many_raw.call_args_list] == [2, 1]
    expected = [first, second] if paired else [first]
    assert [call.args[2] for call in writer.try_push.call_args_list] == expected
    assert coord.engine.run_batches_raw_pipelined.call_count == 1


def test_pending_event_blocks_another_read(monkeypatch):
    coord, reader, writer = coordinator(monkeypatch)
    reader.try_pop_many_raw.side_effect = [
        [(sc.RING_TAG_STEP_SUBMIT, 0, speculative(2, True))],
        [],
        [],
    ]
    writer.try_push.return_value = False
    assert not coord._data()
    assert not coord._data()
    assert reader.try_pop_many_raw.call_count == 2
    writer.try_push.return_value = True
    assert not coord._data()
    assert not coord.pending and not coord.pending_bytes
    assert coord.engine.run_batches_raw_pipelined.call_count == 1


@pytest.mark.parametrize("spin", ["0", "150"])
def test_idle_ring_wakes_for_ordered_speculation_without_depth2(monkeypatch, spin):
    monkeypatch.setenv("KEEL_COORDINATOR_SPIN_US", spin)
    monkeypatch.setenv("KEEL_SPEC_DEPTH2_DRAFT", "1")
    engine = DummyModelEngine.from_kwargs(
        state_only=True, forced_tokens=[2, 7, 5, 9], accept_width=1
    )
    with session(engine) as master:
        master.select()
        master.bind()
        master.activate()
        assert not master.plan["execution"]["device_cursor_resolution"]
        master.submit(c.StepSubmit(1, [acquire()], batch(member())))
        assert master.pop().results[0].tokens == [2]
        deadline = time.monotonic() + 5
        while not master.resources[2].load_ctl(True, _CTL_DATA_WAIT):
            assert time.monotonic() < deadline
        draft = member(p.StepAction.DRAFT, k=2, pos=1, producer=1)
        verify = member(p.StepAction.VERIFY, k=2, pos=1, producer=2)
        master.submit(
            c.StepSubmit(2, [], batch(draft, p.ExecMode.SPEC_DRAFT)),
            c.StepSubmit(3, [], batch(verify, p.ExecMode.SPEC_VERIFY)),
        )
        first, second = master.pop(), master.pop()
        assert (first.ticket, second.ticket) == (2, 3)
        assert first.results[0].committed_pos == 1
        assert second.results[0].committed_pos == 3
        assert second.results[0].tokens == [7, 5]
        master.call("shutdown", "shutdown_ack", drain=True)


def test_failed_verify_does_not_supply_a_dependent_draft():
    engine = DummyModelEngine.from_kwargs(state_only=True, forced_tokens=[2, 7, 5])
    selected = plan(engine.offer(NONCE))
    selected["execution"]["device_cursor_resolution"] = True
    engine.select(selected)
    engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    engine.run_batch(c.decode_step_submit(speculative(2, True)))
    wrong = member(p.StepAction.VERIFY, k=2, pos=4, producer=2)
    verify = c.encode_step_submit(c.StepSubmit(3, [], batch(wrong, p.ExecMode.SPEC_VERIFY)))
    failed, skipped = [
        c.decode_step_done(raw).results[0]
        for raw in engine.run_batches_raw_pipelined(
            [verify, speculative(4, True, pos=4)]
        )
    ]
    assert failed.status == p.MemberStatus.FAULT
    assert skipped.status == p.MemberStatus.SKIPPED and not skipped.tokens
    assert engine.slots.get(0).position == 1


@pytest.mark.parametrize("stop", [False, True])
def test_verify_then_draft_resolves_partial_cursor_or_skips_terminal(stop):
    engine = DummyModelEngine.from_kwargs(
        state_only=True, forced_tokens=[2, 7, 5, 9, 11], accept_width=1
    )
    selected = plan(engine.offer(NONCE))
    selected["execution"]["device_cursor_resolution"] = True
    engine.select(selected)
    spec = replace(SPEC, stop_token_ids=[5] if stop else [])
    engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(member())))
    engine.run_batch(c.decode_step_submit(speculative(2, True)))
    verify, draft = [
        c.decode_step_done(raw).results[0]
        for raw in engine.run_batches_raw_pipelined(
            [speculative(3, False), speculative(4, True, pos=4)]
        )
    ]
    assert verify.tokens == [7, 5] and verify.committed_pos == 3
    if stop:
        assert draft.status == p.MemberStatus.SKIPPED and not draft.tokens
    else:
        assert draft.status == p.MemberStatus.OK and draft.committed_pos == 3
        assert draft.tokens == [9, 11]
