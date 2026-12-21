# SPDX-License-Identifier: Apache-2.0
"""Coverage for Keel IPC, TP coordination, slot accounting and grammar masks."""

from __future__ import annotations

import json
import signal
import struct
import subprocess
import sys
import threading
import time
from dataclasses import replace

import pytest
import torch

from tests.keel.helpers.constraints import byte_vocab
from tests.keel.helpers.contracts import extension, restore
from tests.keel.helpers.coordinator import (
    NONCE,
    REF,
    SPEC,
    acquire,
    batch,
    member,
    pages,
    plan,
    session,
)
from tests.keel.helpers.messages import rich_submit
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.schema_constants import RING_TAG_STEP_SUBMIT
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.engine_base import step_execution
from vllm.keel.runtime.extensions import descriptor
from vllm.keel.runtime.grammar import GrammarManager
from vllm.keel.runtime.tp_worker import (
    TpEngineProxy,
    _reap_ranks,
    merge_offers,
)


@pytest.mark.parametrize(
    "split,host,expected",
    [
        ((5, 5), (7, 5), None),
        ((5, 5), (5, 7), None),
        ((5, 5), (5, 5), None),
        ((5, 5), (7, 7), 7),
        ((5, 5), (6, 7), 6),
        ((4, 5), (7, 5), 5),
        ((5, 4), (5, 7), 5),
    ],
)
def test_merge_offers_intersects_rank_local_verify_limits(split, host, expected):
    offers = []
    for rank, (width, limit) in enumerate(zip(split, host, strict=True)):
        offer = DummyModelEngine.from_kwargs(rank=rank, tp_size=2).offer(NONCE)
        offer["execution_options"][0] = step_execution(
            list(p.ExecMode), 16, 8, 64, 2, width, max_host_verify_width=limit
        )
        offers.append(offer)

    execution = merge_offers(offers, 2)["execution_options"][0]
    assert execution["speculation"]["split_draft_verify"]["max_width"] == min(split)
    if expected is None:
        assert "max_host_verify_width" not in execution
    else:
        assert execution["max_host_verify_width"] == expected


def test_group_shutdown_reaps_all_unresponsive_ranks():
    cmd = [sys.executable, "-c", "import signal; signal.pause()"]
    with subprocess.Popen(cmd) as first, subprocess.Popen(cmd) as second:
        try:
            _reap_ranks([first, second], grace_s=0)
            assert first.returncode == second.returncode == -signal.SIGKILL
        finally:
            for proc in (first, second):
                if proc.poll() is None:
                    proc.kill()


# ---------------------------------------------------------------------------
# Codec C extension vs optimized Python fallback parity & slotted types
# ---------------------------------------------------------------------------


def test_hot_path_dataclasses_use_slots():
    cmd = rich_submit()
    for obj in [cmd, *cmd.ops, cmd.step, *cmd.step.members, c.StepDone(3)]:
        assert not hasattr(obj, "__dict__")


@pytest.mark.parametrize("n", [1, 128, 8192])
def test_fast_ipc_c_ext_and_python_fallback_parity(n):
    cmd = rich_submit(n)
    wire = c.encode_step_submit(cmd, use_fast=False)
    assert wire == c.encode_step_submit(cmd, use_fast=True)
    for fast in [True, False]:
        assert c.decode_step_submit(wire, use_fast=fast) == cmd
        with pytest.raises(ValueError):
            c.decode_step_submit(wire[:-1], use_fast=fast)


def test_fast_ipc_tlv_and_boundary_error_parity():
    writer = c.ExtWriter()
    for i in range(1, 64):
        writer.push(i, True, bytes(i))
    raw = writer.to_bytes()
    assert c.iter_ext_records(raw, use_fast=False) == c.iter_ext_records(
        raw, use_fast=True
    )
    for fast in [True, False]:
        with pytest.raises(ValueError):
            c.iter_ext_records(raw[:-1] + b"x", use_fast=fast)


def test_shm_ring_dekker_no_spurious_notify_and_spin_wait():
    rings_m, memfd = SharedRings.create(4096, 4096)
    rings_s = SharedRings.attach(memfd, 4096, 4096, close_fd=True)
    cmd_sig = EventFd.create()
    try:
        writer = RingWriter(rings_m, commands=True, signal=cmd_sig)
        reader = RingReader(rings_s, commands=True, signal=cmd_sig)

        assert writer.try_push(RING_TAG_STEP_SUBMIT, 0, b"first123")
        assert cmd_sig.drain() == 1
        assert reader.try_pop(arm_wait=False).data == b"first123"

        # Active consumer (DATA_WAIT == 0): push should NOT signal eventfd.
        assert writer.try_push(RING_TAG_STEP_SUBMIT, 0, b"hello123")
        assert cmd_sig.drain() == 0
        rec = reader.try_pop(arm_wait=False)
        assert rec is not None and rec.data == b"hello123"

        # Empty arm_data_wait arms DATA_WAIT=1 and triggers eventfd notify on next push.
        assert reader.arm_data_wait() is False
        assert writer.try_push(RING_TAG_STEP_SUBMIT, 0, b"wake_me!")
        assert cmd_sig.drain() == 1
        assert reader.arm_data_wait() is True
        rec2 = reader.try_pop(arm_wait=False)
        assert rec2 is not None and rec2.data == b"wake_me!"

        # GIL-releasing spin_wait_data wakes promptly when another thread pushes.
        def delayed_push() -> None:
            time.sleep(0.002)
            writer.try_push(RING_TAG_STEP_SUBMIT, 0, b"spin_hit")

        t = threading.Thread(target=delayed_push, daemon=True)
        t.start()
        assert reader.spin_wait_data(50_000) is True
        t.join(timeout=2.0)
        rec3 = reader.try_pop(arm_wait=False)
        assert rec3 is not None and rec3.data == b"spin_hit"

        # Short spin times out cleanly when empty.
        assert reader.spin_wait_data(200) is False
    finally:
        cmd_sig.close()
        rings_m.close()
        rings_s.close()


def test_coordinator_spin_and_backpressure_burst():
    with session(DummyModelEngine()) as m:
        m.select()
        m.bind()
        m.activate()
        for gen in range(1, 41):
            ref = c.SlotRef(0, gen)
            m.submit(
                c.StepSubmit(
                    2 * gen - 1, [acquire(ref), pages(ref)], batch(member(ref=ref))
                ),
                c.StepSubmit(2 * gen, [c.ReleaseOp(ref)]),
            )
            assert m.pop().results[0].slot_ref == ref
            assert m.pop().ticket == 2 * gen
        m.call("shutdown", "shutdown_ack", drain=True)


def test_failed_operation_suppresses_member():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    result = engine.run_batch(c.StepSubmit(1, [c.ReleaseOp(REF)], batch(member())))
    assert result.op_statuses[0].status != p.OpStatusKind.OK
    assert result.results[0].status != p.MemberStatus.OK


@pytest.mark.parametrize("world,shm", [(4, False), (4, True), (2, True)])
def test_proxy_roundtrip_and_faults(world, shm):
    with session(TpEngineProxy("dummy", world, use_shm=shm)) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), pages()], batch(member())))
        assert m.pop().results[0].tokens
        m.submit(c.StepSubmit(2, [c.ReleaseOp(c.SlotRef(0, 2))]))
        assert m.pop().op_statuses[0].status != p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=False)


def test_slot_table_penalty_gating_and_fast_sampling_flag():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    selected = plan(engine.offer(NONCE))
    selected["generation"]["supports_penalties"] = True
    selected["extensions"].append(descriptor("std.penalties", "generation"))
    engine.select(selected)
    spec = replace(
        SPEC,
        ext=extension(
            engine.registry,
            "generation",
            "std.penalties",
            c.encode_std_penalties(1.1, 0, 0, 1),
        ),
    )
    st = engine.slots.build(acquire(spec=spec), engine)
    assert st.needs_prompt_tracking and st.needs_gen_counts
    assert not st.fast_sampling_eligible
    assert engine.slots.build(acquire(), engine).fast_sampling_eligible


def test_slot_table_restore_thinking_and_penalties():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    selected = plan(engine.offer(NONCE))
    selected["generation"]["supports_penalties"] = True
    selected["extensions"].append(descriptor("std.penalties", "generation"))
    selected["extensions"].append(
        descriptor("vendor.deepseek_v41.reasoning", "generation", 12, "<III:starts,end,budget")
    )
    engine.select(selected)
    ext = extension(
        engine.registry,
        "generation",
        "vendor.deepseek_v41.reasoning",
        struct.pack("<III", 1, 9, 4),
    )
    ext += extension(
        engine.registry,
        "generation",
        "std.penalties",
        c.encode_std_penalties(1, 0, 0.25, 0),
    )
    st = engine.slots.build(acquire(spec=replace(SPEC, ext=ext)), engine)
    engine.slots.install(st)
    engine.restore_state = lambda *args: None
    st = restore(engine, [4, 4, 9])
    assert not st.in_thinking and st.generated_token_counts == {4: 2, 9: 1}
    st = restore(engine, [4])
    assert st.in_thinking and st.generated_token_counts == {4: 1}
    assert st.last_sampled_token == 4 and st.generated == 1


def test_slot_table_flat_page_table_and_extra_fast_paths():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    st = engine.slots.build(acquire(), engine)
    engine.slots.install(st)
    engine.slots.set_page_table(0, 1, 2, 0, [10, 11])
    engine.slots.set_page_table(0, 1, 3, 1, [12, 13])
    assert list(st.page_tables[1]) == [(2, 10), (3, 12), (3, 13)]
    with pytest.raises(LookupError):
        engine.slots.require(c.SlotRef(0, 2))


def test_generation_restore_rebuilds_grammar():
    gm = GrammarManager(byte_vocab())

    class JsonEngine(DummyModelEngine):
        def _ensure_grammar_manager(self):
            return gm

    try:
        engine = JsonEngine.from_kwargs(state_only=True, vocab_size=gm.vocab_size)
        selected = plan(engine.offer(NONCE))
        selected["generation"]["supports_constraints"] = ["json_object"]
        selected["extensions"].append(descriptor("std.constraint", "generation"))
        engine.select(selected)
        ext = extension(
            engine.registry,
            "generation",
            "std.constraint",
            struct.pack("<4B3I16s", 1, 0, 0, 0, 0xFFFFFFFF, 0, 0, bytes(16)),
        )
        slot = engine.slots.build(acquire(spec=replace(SPEC, ext=ext)), engine)
        slot.position = 1
        engine.slots.install(slot)
        st = restore(engine, [ord("{")])
        assert st.grammar_tokens_accepted == 1
        assert st.grammar_matcher.accept_token(ord("}"))
        retry = restore(engine, [])
        assert retry.grammar_tokens_accepted == 0
        assert not retry.grammar_matcher.accept_token(ord("}"))
        assert retry.grammar_matcher.accept_token(ord("{"))
    finally:
        gm.close()


def test_grammar_schema_logits_and_bounded_rollback():
    gm = GrammarManager(byte_vocab(), max_rollback_tokens=2)
    try:
        schema = json.dumps(
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
            }
        )
        constraint = {"type": "json_schema", "payload": schema}
        sess = gm.create_session(constraint)
        opening, closing = ord("{"), ord("}")
        logits = torch.zeros(gm.vocab_size, dtype=torch.bfloat16)
        masked = sess.apply_bitmask(logits)
        assert masked.dtype == torch.float32
        assert logits[closing].item() == 0.0
        assert torch.isfinite(masked[opening]) and torch.isneginf(masked[closing])

        scores = logits.float()
        clone = sess.apply_bitmask(scores)
        assert scores[closing].item() == 0.0
        assert torch.equal(masked, clone)
        mutated = sess.apply_bitmask(scores, inplace=True)
        assert mutated.data_ptr() == scores.data_ptr()
        assert torch.equal(scores, clone)

        assert sess.accept_token(opening)
        assert not sess.accept_token(closing)
        sess.rollback(1)
        assert torch.equal(sess.apply_bitmask(logits), masked)
        assert sess.accept_tokens(b'{"a') == 3
        with pytest.raises(ValueError, match="rollback"):
            sess.rollback(3)
        sess.rollback(2)
        assert not sess.accept_token(opening)
        assert sess.accept_tokens(b'"a":42}') == 7
        assert sess.accept_token(gm.vocab.eos_id)
        assert sess.is_terminated()
    finally:
        gm.close()


def test_grammar_batched_shards_match_serial_masks():
    vocab_size = 512
    gm = GrammarManager(byte_vocab(vocab_size))
    try:
        sessions = [gm.create_session({"type": "json_object"}) for _ in range(5)]
        for session, prefix in zip(
            sessions, (b"", b"{", b'{"', b'{"x":[', b"{}"), strict=True
        ):
            assert session.accept_tokens(prefix) == len(prefix)
        sessions.append(None)
        rows = [0, 2, 3, 5, 6, 7]
        reference = torch.ones((8, vocab_size), dtype=torch.bool)
        for sess, row in zip(sessions, rows, strict=True):
            if sess is not None:
                reference[row] = sess.apply_bitmask(torch.zeros(vocab_size)).isfinite()
        assert reference[6].nonzero().flatten().tolist() == [gm.vocab.eos_id]

        def check(begin, width):
            masks = torch.full((8, (width + 31) // 32), -1, dtype=torch.int32)
            batch = gm.fill_batch(
                sessions, masks, row_indices=rows, vocab_begin=begin, local_w=width
            )
            assert batch.active[rows].tolist() == [1, 1, 1, 1, 1, 0]
            assert batch.forced[6].item() == gm.vocab.eos_id
            bits = torch.arange(width)
            allowed = ((batch.masks[:, bits // 32] >> (bits % 32)) & 1).bool()
            assert torch.equal(allowed, reference[:, begin : begin + width])

        check(0, vocab_size)
        for start in range(0, vocab_size, 64):
            check(start, 64)
        check(13, 137)
    finally:
        gm.close()
