# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit and GPU verification suite for constraints-core."""

from __future__ import annotations

import gc
import json
import os
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41.constraint_device import (
    _native_rollout,
    _Tables,
)
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.contract import DeepSeekContract
from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
from vllm.keel.models.deepseek_v41.schema_plan import (
    _WS,
    SchemaProgram,
    _Compiler,
    _Fields,
    _get_native_vocab,
    _tool_fields,
    compile_schema,
)
from vllm.keel.models.deepseek_v41.schema_tools import warm_tool_tables
from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
from vllm.keel.runtime.grammar import (
    GrammarSession,
    SharedGrammarArena,
    SharedVerifyGrammarArena,
)
from vllm.keel.runtime.slot_table import SamplingParams, SlotState

_REAL_TOKENIZER = Path(os.getenv("KEEL_DEEPSEEK_V41_TOKENIZER_JSON", ""))
_SS1_PATH = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "structured_schemas"
    / "structured_schema_1.json"
)


def _make_byte_vocab(extra: list[bytes] | None = None, align: int = 128) -> Vocab:
    toks = [bytes([i]) for i in range(256)]
    eos_id = 256
    dsml_id = 257
    think_s = 258
    think_e = 259
    toks += [b"<eos>", "｜DSML｜".encode(), b"<think>", b"</think>"]
    if extra:
        toks += list(extra)
    while len(toks) % align != 0:
        toks.append(f"<pad{len(toks)}>".encode())
    return Vocab(
        toks,
        eos_id=eos_id,
        dsml_id=dsml_id,
        think_start_id=think_s,
        think_end_id=think_e,
        default_banned_ids=[],
    )


def _greedy_encode(vocab: Vocab, data: bytes) -> list[int]:
    out: list[int] = []
    pos = 0
    while pos < len(data):
        best = None
        best_len = 0
        for tid, piece in enumerate(vocab.decoded_tokens):
            if tid in (vocab.eos_id, vocab.dsml_id) or not piece:
                continue
            if len(piece) > best_len and data.startswith(piece, pos):
                best = tid
                best_len = len(piece)
        assert best is not None
        out.append(best)
        pos += best_len
    return out


# ---------------------------------------------------------------------------
# TP>1 mixed active Device Plan + inactive TRIGGERED/AFTER_REASONING
# ---------------------------------------------------------------------------


def test_tp_mixed_active_plan_and_inactive_slots_no_deadlock():
    """Follower must check st.is_constraint_active() rather than st.constraint is not None."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)

    # Slot 0: active GPU Plan.
    s0_sess = GrammarSession(plan, vocab)
    st0 = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=c.SlotRef(0, 1),
        constraint={"type": "json_schema", "activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE},
        grammar_matcher=s0_sess,
    )
    # Slot 1: inactive AFTER_REASONING (still in_thinking=True).
    s1_sess = GrammarSession(
        plan,
        vocab,
        activation=sc.CONSTRAINT_ACTIVATION_AFTER_REASONING,
        in_thinking=True,
        thinking_end_token_id=vocab.think_end_id,
    )
    st1 = SlotState(
        slot=1,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=c.SlotRef(1, 1),
        in_thinking=True,
        thinking_end_token_id=vocab.think_end_id,
        constraint={
            "type": "json_schema",
            "activation": sc.CONSTRAINT_ACTIVATION_AFTER_REASONING,
        },
        grammar_matcher=s1_sess,
    )
    # Slot 2: inactive TRIGGERED (not triggered yet).
    s2_sess = GrammarSession(
        plan,
        vocab,
        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
        trigger_token_ids=(vocab.dsml_id,),
    )
    st2 = SlotState(
        slot=2,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=c.SlotRef(2, 1),
        constraint={
            "type": "json_schema",
            "activation": sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            "trigger_token_ids": (vocab.dsml_id,),
        },
        grammar_matcher=s2_sess,
    )
    assert st0.is_constraint_active() is True
    assert st1.is_constraint_active() is False
    assert st2.is_constraint_active() is False

    # Verify MtpDraftExecutor._publish_masks skips SharedVerifyGrammarArena
    # on Follower when every active slot is handled by DeviceConstraintPlans
    # (preventing the deadlock where Rank 0 skips SHM while Follower blocks).
    entered_arena = False

    class _FakeRing:
        is_shared_follower = True

        def discard_pending(self):
            pass

        def arm_verify_overlap(self, *a, **k):
            nonlocal entered_arena
            entered_arena = True
            raise AssertionError("Follower must not enter SHM when Rank 0 uses Device Plan")

    class _FakePlans:
        has_host = False
        device_rows = frozenset({0})

        def prepare(self, states):
            return True

        def retire(self):
            pass

    class _FakeGrammarBuf:
        plans = _FakePlans()

        def prepare(self, buf, widths, seq):
            self.last = (buf, widths, seq)

    exec_follower = MtpDraftExecutor.__new__(MtpDraftExecutor)
    exec_follower.followerless_shared_grammar = False
    exec_follower.so_mask_ring = _FakeRing()
    exec_follower.draft_step_seq = 0
    exec_follower.rank = 1
    exec_follower.device = torch.device("cpu")
    fake_g = _FakeGrammarBuf()
    exec_follower._grammar_buffers = lambda lw: fake_g

    # Calling _publish_masks on follower with mixed active Plan + inactive Triggered/Reasoning
    # must NOT touch _FakeRing.arm_verify_overlap!
    with exec_follower._publish_masks([st0, st1, st2], [3, 3, 3], vocab.vocab_size) as g:
        assert g is fake_g
    assert not entered_arena
    assert exec_follower.draft_step_seq == 0


# ---------------------------------------------------------------------------
# GrammarSession.prepare_next_mask() concurrent lock race
# ---------------------------------------------------------------------------


def test_prepare_next_mask_concurrent_accept_rollback_no_stale_anchor():
    """Concurrent prepare_next_mask() must never publish a stale _anchor across accept/rollback."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {f"k{i}": {"type": "integer"} for i in range(6)},
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {f"m{i}": {"type": "string"} for i in range(6)},
                "additionalProperties": False,
            },
        ]
    }
    prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )
    sess = GrammarSession(prog, vocab, max_rollback_tokens=16)
    seq = _greedy_encode(vocab, b'{"k0":1,"k1":2,"k2":3}')

    stop = threading.Event()
    errors: list[BaseException] = []

    def prep_worker():
        try:
            while not stop.is_set():
                sess.prepare_next_mask()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=prep_worker) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for _ in range(15):
            # Advance 4 tokens, check mask parity, rollback 2, advance again.
            accepted = 0
            for tok in seq:
                assert sess.accept_token(tok)
                accepted += 1
                got = sess._next_mask().numpy()[0].copy()
                ref = sess._matcher.fork().mask()
                np.testing.assert_array_equal(got, ref)
                if accepted % 3 == 0:
                    sess.rollback(2)
                    got_rb = sess._next_mask().numpy()[0].copy()
                    ref_rb = sess._matcher.fork().mask()
                    np.testing.assert_array_equal(got_rb, ref_rb)
                    # Re-accept rolled-back tokens
                    assert sess.accept_token(seq[accepted - 2])
                    assert sess.accept_token(seq[accepted - 1])
            sess.reset()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
    assert not errors, f"concurrent prepare_next_mask raised: {errors}"


# ---------------------------------------------------------------------------
# NativeProgram bounded memory, reclamation & multithread scaling
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_native_program_memory_reclamation_and_multithread_exact():
    """NativeProgram reclaims transient state memory and scales safely across threads."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {f"f{i:02d}": {"type": "integer"} for i in range(68)},
        "required": ["f00", "f67"],
        "additionalProperties": False,
    }
    prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )
    assert prog._native_prog is not None
    base_mem = prog.memory_size_bytes()
    assert base_mem > 0

    # Exercise 120 distinct sessions traversing diverse field permutations.
    peak_mem = base_mem
    for idx in range(120):
        m = prog.session()
        f_a = f"f{1 + (idx % 65):02d}"
        sample = f'{{"f00":{idx},"{f_a}":{idx + 1},"f67":9}}'.encode()
        for tok in sample:
            m.mask()
            assert m.accept_token(tok)
        peak_mem = max(peak_mem, prog.memory_size_bytes())
        del m
    gc.collect()
    after_mem = prog.memory_size_bytes()
    # Memory must stay strictly bounded and reclaim when all non-initial sessions finish.
    assert peak_mem < 64 << 20, f"unbounded native program peak: {peak_mem}"
    assert after_mem <= base_mem + (2 << 20), (
        f"native program did not reclaim idle tables: base={base_mem}, after={after_mem}"
    )

    # Multithreaded fill_mask_into & preview_tail bit-exactness across 8 threads.
    sample = b'{"f00":12,"f10":34,"f67":56}'
    toks = _greedy_encode(vocab, sample)
    ref_masks = []
    ref_m = prog.session()
    for t in toks[:8]:
        ref_masks.append(ref_m.mask().copy())
        assert ref_m.accept_token(t)

    words = vocab.vocab_size // 32
    errors: list[BaseException] = []

    def worker(tid: int):
        try:
            buf = np.empty(words, dtype=np.int32)
            p_masks = np.empty((4, words), dtype=np.int32)
            p_act = np.empty(4, dtype=np.uint8)
            p_frc = np.empty(4, dtype=np.int32)
            draft = np.asarray(toks[:4], dtype=np.int32)
            for _ in range(25):
                m = prog.session()
                m.preview_tail(draft, 4, 0, vocab.vocab_size, p_masks, p_act, p_frc)
                assert p_act.tolist() == [1, 1, 1, 1]
                for step_i in range(4):
                    np.testing.assert_array_equal(p_masks[step_i], ref_masks[step_i + 1])
                for step_i, tok in enumerate(toks[:8]):
                    m.fill_mask_into(buf)
                    np.testing.assert_array_equal(buf, ref_masks[step_i])
                    assert m.accept_token(tok)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, f"multithreaded native matcher failed: {errors}"


# ---------------------------------------------------------------------------
# SharedVerifyGrammarArena preview_bans, no stage() SHM mutation,
#          follower sync fallback, and trunk_logits retire
# ---------------------------------------------------------------------------


def test_shared_verify_arena_no_stage_mutation_and_follower_sync_fallback():
    """VerifyMaskRing checks preview_bans before publish, never mutates SHM in stage(), and sync-fills followers."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)

    owner_arena = SharedVerifyGrammarArena.create_owner(
        tp_size=2, max_reqs=4, max_rows=24, vocab_size=vocab.vocab_size, pin_memory=False
    )
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, rank=1, pin_memory=False
    )
    try:
        owner_ring = VerifyMaskRing(
            max_reqs=4,
            local_width=vocab.vocab_size // 2,
            pin_memory=False,
            shared_arena=owner_arena,
        )
        follower_ring = VerifyMaskRing(
            max_reqs=4,
            local_width=vocab.vocab_size // 2,
            pin_memory=False,
            shared_arena=follower_arena,
        )
        s0 = GrammarSession(plan, vocab)
        st0 = SlotState(
            slot=0,
            sampling=SamplingParams(eos_token=vocab.eos_id),
            max_new_tokens=64,
            ref=c.SlotRef(0, 1),
            banned_tokens=(ord("{"),),
            constraint={"type": "json_schema"},
            grammar_matcher=s0,
        )
        st0_f = SlotState(
            slot=0,
            sampling=SamplingParams(eos_token=vocab.eos_id),
            max_new_tokens=64,
            ref=c.SlotRef(0, 1),
            banned_tokens=(ord("{"),),
            constraint={"type": "json_schema"},
            grammar_matcher=None,
        )
        # 1) Arm anchor with banned `{`: preview_bans suppresses forced hint BEFORE publish.
        owner_ring.arm_verify_overlap(
            1, [st0], [1], vocab_begin=0, local_w=vocab.vocab_size // 2
        )
        follower_ring.arm_verify_overlap(
            1, [st0_f], [1], vocab_begin=vocab.vocab_size // 2, local_w=vocab.vocab_size // 2
        )
        # Anchor forced token must already be -1 in SHM (filtered before publish).
        assert int(owner_arena._forced[0].item()) == -1
        shm_forced_before = owner_arena._forced.clone()
        seq = owner_ring.stage([st0], [[ord("{")]])
        assert seq == 1
        # stage() on shared owner must NEVER mutate published SHM.
        assert torch.equal(owner_arena._forced, shm_forced_before)
        f_seq = follower_ring.stage([st0_f], [[ord("{")]])
        assert f_seq == 1
        owner_ring.acknowledge_retired(1)
        follower_ring.acknowledge_retired(1)

        # 2) Synchronous fallback (`sync_fill_shared`) across Owner & Follower threads.
        st0.banned_tokens = ()
        st0_f.banned_tokens = ()
        res_f: list[tuple] = []

        def run_follower():
            res_f.append(
                follower_ring.sync_fill_shared(
                    [st0_f],
                    [[0, ord("{"), ord('"')]],
                    vocab_begin=vocab.vocab_size // 2,
                    local_w=vocab.vocab_size // 2,
                )
            )

        tf = threading.Thread(target=run_follower)
        tf.start()
        o_seq, o_masks, o_act, o_frc = owner_ring.sync_fill_shared(
            [st0],
            [[0, ord("{"), ord('"')]],
            vocab_begin=0,
            local_w=vocab.vocab_size // 2,
        )
        tf.join(timeout=5)
        assert len(res_f) == 1
        f_seq2, f_masks, f_act, f_frc = res_f[0]
        assert o_seq == f_seq2 == 2
        assert o_act[:3].tolist() == [1, 1, 1]
        assert f_act[:3].tolist() == [1, 1, 1]
        assert f_masks.shape == (3, (vocab.vocab_size // 2) // 32)
        owner_ring.acknowledge_retired(o_seq)
        follower_ring.acknowledge_retired(f_seq2)
        # Sync fallback and MTP share the same two slots and publication clock.
        width = vocab.vocab_size // 2
        for seq in (3, 4, 5):
            next_owner, _ = owner_ring.arm_next_verify_overlap([st0], [1], 0, width)
            next_peer, _ = follower_ring.arm_next_verify_overlap(
                [st0_f], [1], width, width
            )
            assert next_owner == next_peer == seq
            assert owner_ring.stage([st0], [[0]]) == seq
            assert follower_ring.stage([st0_f], [[0]]) == seq
            follower_ring.acknowledge_retired(seq)
            follower_ring.acknowledge_retired(seq - 2)
        with pytest.raises(ValueError):
            owner_ring.arm_next_verify_overlap([st0], [7], 0, width)
        with pytest.raises(RuntimeError, match="aborted"):
            follower_ring.arm_next_verify_overlap([st0_f], [1], width, width)
        owner_ring.close()
        follower_ring.close()
    finally:
        follower_arena.close()
        owner_arena.close()


# ---------------------------------------------------------------------------
# & Contract shutdown aux cleanup + DSML enter + warmup
# ---------------------------------------------------------------------------


def test_shutdown_aux_cleanup_and_dsml_enter_and_warmup():
    """shutdown() cancels inflight aux; DSML enter preserves singleton; warmup populates native vocab."""
    vocab = _make_byte_vocab(extra=[b'">\n</', b'{"a":', b"ter>\n</"], align=128)
    warm_tool_tables(vocab)
    # _get_native_vocab is warmed and returns a live handle.
    nv = _get_native_vocab(vocab)
    assert nv is not None

    # strict 2-param DSML tool has ("enter", spec) on `\n` and singleton forced fast path.
    payload = {
        "tools": [
            {
                "name": "calc",
                "custom": False,
                "schema": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    "required": ["x", "y"],
                    "additionalProperties": False,
                },
            }
        ],
        "parallel": False,
        "prefilled": False,
    }
    plan = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(plan, Plan) and plan.bitmap is not None
    # Verify forced singleton table has valid forced tokens for deterministic DSML transitions.
    assert int((plan.forced >= 0).sum()) > 0

    # Contract._cleanup_constraint_aux cancels & clears all inflight futures.
    f1: Future = Future()
    f2: Future = Future()
    contract = DeepSeekContract.__new__(DeepSeekContract)
    contract._inflight_constraint_aux = {1: f1, 2: f2}
    contract._cleanup_constraint_aux()
    assert contract._inflight_constraint_aux == {}
    assert f1.cancelled() and f2.cancelled()


# ---------------------------------------------------------------------------
# TP4 SharedGrammarArena aux consensus + Decode 1-row GPU Plan
# ---------------------------------------------------------------------------


def test_shared_aux_timeout_aborts_generation_before_reuse():
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    follower = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        with pytest.raises(TimeoutError):
            follower.wait_aux_result(1, timeout_s=0)
        with pytest.raises(RuntimeError, match="aborted"):
            owner.publish_aux_result(1, 0, 0, 1)
    finally:
        follower.close()
        owner.close()


def test_shared_aux_cannot_overwrite_unacknowledged_result():
    owner = SharedGrammarArena.create_owner(3, 1, 192, pin_memory=False)
    first = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    last = SharedGrammarArena.attach_follower(owner.spec, 2, pin_memory=False)
    try:
        owner.publish_aux_result(12, 0, 0, 3)
        assert first.wait_aux_result(12) == (0, 0, 3)
        with pytest.raises(TimeoutError):
            owner.publish_aux_result(9, 1, 2, 0, timeout_s=0)
        with pytest.raises(RuntimeError, match="aborted"):
            last.wait_aux_result(12)
    finally:
        last.close()
        first.close()
        owner.close()


def test_shared_grammar_arena_aux_consensus_and_follower_tracker():
    """Rank 0 broadcasts constraint_compile aux results to Followers; Followers track triggers zero-compile."""
    vocab = _make_byte_vocab(align=128)
    owner = SharedGrammarArena.create_owner(
        tp_size=4, capacity=8, vocab_size=vocab.vocab_size, pin_memory=False
    )
    followers = [
        SharedGrammarArena.attach_follower(owner.spec, rank=r, pin_memory=False)
        for r in range(1, 4)
    ]
    try:
        # Broadcast cursor flags and failures to all followers.
        for ticket, status, fault, aux_flags in [(10, 0, 0, 1), (11, 0, 0, 0), (12, 1, 2, 0)]:
            owner.publish_aux_result(ticket, status, fault, aux_flags)
            for f in followers:
                assert f.wait_aux_result(ticket, timeout_s=2.0) == (status, fault, aux_flags)

        # Verify Follower _ConstraintTriggerTracker parity with Rank 0 GrammarSession.
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        }
        plan = compile_schema(vocab, "json_schema", schema)
        for act, in_think, trig, seq in (
            (
                sc.CONSTRAINT_ACTIVATION_AFTER_REASONING,
                True,
                (),
                [ord("a"), vocab.think_end_id, ord("{"), ord('"'), ord("x"), ord('"'), ord(":"), ord("1"), ord("}"), vocab.eos_id],
            ),
            (
                sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                False,
                (vocab.dsml_id,),
                [ord("z"), vocab.dsml_id, ord("{"), ord('"'), ord("x"), ord('"'), ord(":"), ord("2"), ord("}"), vocab.eos_id],
            ),
        ):
            c_spec = {
                "type": "json_schema",
                "activation": act,
                "trigger_token_ids": trig,
            }
            sess = GrammarSession(
                plan,
                vocab,
                activation=act,
                trigger_token_ids=trig,
                in_thinking=in_think,
                thinking_end_token_id=vocab.think_end_id,
            )
            r0 = SlotState(
                slot=0,
                sampling=SamplingParams(eos_token=vocab.eos_id),
                max_new_tokens=64,
                ref=c.SlotRef(0, 1),
                constraint=c_spec,
                grammar_matcher=sess,
                in_thinking=in_think,
                thinking_end_token_id=vocab.think_end_id,
            )
            rf = SlotState(
                slot=0,
                sampling=SamplingParams(eos_token=vocab.eos_id),
                max_new_tokens=64,
                ref=c.SlotRef(0, 1),
                constraint=c_spec,
                grammar_matcher=None,
                in_thinking=in_think,
                thinking_end_token_id=vocab.think_end_id,
            )
            assert rf.grammar_matcher is None
            for tok in seq:
                assert rf.is_constraint_active() == r0.is_constraint_active()
                assert rf.constraint_trigger_guard_token() == r0.constraint_trigger_guard_token()
                r0.record_generated_token(tok)
                rf.record_generated_token(tok)
            assert rf.is_constraint_active() == r0.is_constraint_active() is False
            assert rf.grammar_tokens_accepted == 0
    finally:
        for f in followers:
            f.close()
        owner.close()


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or _native_rollout() is None,
    reason="CUDA or keel_constraint_rollout unavailable",
)
def test_c1_decode_1row_gpu_plan_pure_and_mixed_bit_exact():
    """FusedSamplingBuffers.fill_masks() runs 1-row GPU Plan for pure and mixed Decode batches."""
    vocab = _make_byte_vocab(align=128)
    device = torch.device("cuda")
    plan_schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", plan_schema)
    assert isinstance(plan, Plan) and plan.bitmap is not None

    host_prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(plan_schema).build(), False), _WS), response=True
    )

    buf = FusedSamplingBuffers(
        device=device,
        vocab_size=vocab.vocab_size,
        vocab_begin=0,
        local_width=vocab.vocab_size,
        req_cap=16,
        row_cap=16,
        enable_device_plan=True,
    )
    assert buf._plans is not None and buf._plans.available

    # Build mixed Decode batch: 3 GPU Plan slots at different states + 1 Host Cursor + 1 unconstrained.
    s_plan0 = GrammarSession(plan, vocab)
    s_plan1 = GrammarSession(plan, vocab)
    assert s_plan1.accept_tokens(list(b'{"a":12,')) == 8
    s_plan2 = GrammarSession(plan, vocab)
    assert s_plan2.accept_tokens(list(b'{"b":"hi"')) == 9
    s_host = GrammarSession(host_prog, vocab)
    assert s_host.accept_tokens(list(b'{"a":')) == 5

    def make_slot(idx, sess):
        return SlotState(
            slot=idx,
            sampling=SamplingParams(eos_token=vocab.eos_id),
            max_new_tokens=64,
            ref=c.SlotRef(idx, 1),
            constraint={"type": "json_schema"} if sess is not None else None,
            grammar_matcher=sess,
        )

    # 1) Pure GPU Plan batch
    pure_states = [make_slot(0, s_plan0), make_slot(1, s_plan1), make_slot(2, s_plan2)]
    buf.fill_masks(pure_states)
    torch.cuda.synchronize()
    assert buf._active
    ref_pure = GrammarSession.fill_batch(
        [st.grammar_matcher for st in pure_states],
        vocab_size=vocab.vocab_size,
        vocab_begin=0,
        local_w=vocab.vocab_size,
    )
    np.testing.assert_array_equal(
        buf.grammar_bitmask_dev[:3].cpu().numpy(), ref_pure.masks.numpy()
    )
    np.testing.assert_array_equal(
        buf.grammar_active_dev[:3].cpu().numpy(), ref_pure.active.numpy()
    )

    # 2) Mixed GPU Plan + Host Cursor + Unconstrained batch
    mixed_states = [
        make_slot(0, s_plan0),
        make_slot(1, s_host),
        make_slot(2, None),
        make_slot(3, s_plan1),
        make_slot(4, s_plan2),
    ]
    buf.fill_masks(mixed_states)
    torch.cuda.synchronize()
    assert buf._active
    ref_mixed = GrammarSession.fill_batch(
        [st.grammar_matcher for st in mixed_states],
        vocab_size=vocab.vocab_size,
        vocab_begin=0,
        local_w=vocab.vocab_size,
    )
    for row_i in (0, 1, 3, 4):
        assert int(buf.grammar_active_dev[row_i].item()) == int(
            ref_mixed.active[row_i].item()
        )
        np.testing.assert_array_equal(
            buf.grammar_bitmask_dev[row_i].cpu().numpy(), ref_mixed.masks[row_i].numpy()
        )
    assert int(buf.grammar_active_dev[2].item()) == 0


# ---------------------------------------------------------------------------
# Real 129,280-vocab GPU Plan expansion (open objects, Pydantic v2,
#         strict nested DSML tools) — CPU & GPU bit-exactness
# ---------------------------------------------------------------------------


def _assert_gpu_plan_matches_ref(
    vocab: Vocab, plan: Plan, ref: SchemaProgram, toks: list[int], shard_begin: int, local_words: int
) -> None:
    """Verify GPU keel_constraint_rollout matches SchemaProgram bit-for-bit on a shard."""
    rollout_fn = _native_rollout()
    assert rollout_fn is not None
    device = torch.device("cuda")
    tables = _Tables(plan, device)
    gw_packed = (int(tables.ext_offset_i32) << 32) | int(plan.masks.shape[1])

    qlen = 6
    req_buf = torch.zeros((1, 12), dtype=torch.int64, device=device)
    forced_ptrs = torch.tensor([int(tables.forced.data_ptr())], dtype=torch.int64, device=device)
    spans_buf = torch.tensor([[0, qlen, 0]], dtype=torch.int32, device=device)
    drafts_buf = torch.zeros((1, qlen - 1), dtype=torch.int32, device=device)
    out_masks = torch.zeros((qlen, local_words), dtype=torch.int32, device=device)
    out_active = torch.zeros((qlen,), dtype=torch.uint8, device=device)
    out_forced = torch.full((qlen,), -1, dtype=torch.int32, device=device)
    any_unforced = torch.zeros((1,), dtype=torch.int32, device=device)
    stream = torch.cuda.Stream()

    st, stk = plan.initial, 0
    cur = ref.session()
    for pos in range(0, len(toks), qlen - 1):
        chunk = toks[pos : pos + qlen - 1]
        u64 = stk & ((1 << 64) - 1)
        i64 = u64 - (1 << 64) if u64 >= (1 << 63) else u64
        req_buf[0] = torch.tensor(
            [*tables.pointers, int(st), int(i64), int(plan.mask_ids.shape[0]), int(gw_packed)],
            dtype=torch.int64,
            device=device,
        )
        d_mat = np.zeros((1, qlen - 1), dtype=np.int32)
        for i, t in enumerate(chunk):
            d_mat[0, i] = t
        drafts_buf.copy_(torch.from_numpy(d_mat))
        with torch.cuda.stream(stream):
            rc = rollout_fn(
                req_buf.data_ptr(),
                1,
                spans_buf.data_ptr(),
                drafts_buf.data_ptr(),
                qlen - 1,
                out_masks.data_ptr(),
                out_active.data_ptr(),
                out_forced.data_ptr(),
                qlen,
                shard_begin,
                local_words,
                forced_ptrs.data_ptr(),
                any_unforced.data_ptr(),
                stream.cuda_stream,
                None,
            )
            assert rc == 0
        stream.synchronize()
        got_masks = out_masks.cpu().numpy()
        got_act = out_active.cpu().numpy()
        for step in range(len(chunk) + 1):
            assert int(got_act[step]) == 1
            ref_mask = cur.mask()
            np.testing.assert_array_equal(
                plan.mask(st, stk), ref_mask, err_msg=f"CPU Plan != ref at pos={pos+step}"
            )
            ref_bits = np.unpackbits(ref_mask.view(np.uint8), bitorder="little")
            got_bits = np.unpackbits(got_masks[step].view(np.uint8), bitorder="little")
            n_bits = min(local_words * 32, vocab.vocab_size - shard_begin)
            np.testing.assert_array_equal(
                got_bits[:n_bits],
                ref_bits[shard_begin : shard_begin + n_bits],
                err_msg=f"GPU rollout != ref at pos={pos+step}",
            )
            if step < len(chunk):
                tok = chunk[step]
                if tok == vocab.eos_id:
                    assert cur.accept_token(tok)
                    return
                assert cur.accept_token(tok)
                st, stk = plan.step(st, stk, tok)
                assert st >= 0


@pytest.mark.requires_checkpoint
@pytest.mark.skipif(
    not _REAL_TOKENIZER.is_file(),
    reason="Set KEEL_DEEPSEEK_V41_TOKENIZER_JSON to a tokenizer file",
)
def test_real_129280_vocab_all_patterns_cpu_and_gpu():
    """All schemas compile to GPU Plan and match SchemaProgram 100% across 129,280 vocab."""
    from tokenizers import Tokenizer

    vocab = Vocab.from_tokenizer_json(_REAL_TOKENIZER)
    tokenizer = Tokenizer.from_file(str(_REAL_TOKENIZER))
    warm_tool_tables(vocab)
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False).ids

    if not _SS1_PATH.is_file():
        pytest.skip(f"Missing structured schema fixture: {_SS1_PATH}")
    ss1 = json.loads(_SS1_PATH.read_text())
    cases = [
        (
            "structured_schema_1",
            ss1,
            '{"extra_s": "hi", "extra_obj": {"a": [1, {"b": {"c": {"d": true}}}]}, '
            '"\\u006eame": "Alice", "email": "a@b.com", "age": 30}',
        ),
        (
            "top_level_bounded_array",
            {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            },
            '[{"label": "x", "id": 1}, {"id": 2}]',
        ),
        (
            "prefix_items_bounded_array",
            {
                "type": "array",
                "prefixItems": [{"type": "string"}, {"type": "integer"}],
                "items": {"type": "boolean"},
                "minItems": 2,
                "maxItems": 4,
            },
            '["k", -7, true]',
        ),
        (
            "pydantic_nullable_containers",
            {
                "type": "object",
                "properties": {
                    "profile": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {"bio": {"type": "string"}},
                                "required": ["bio"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ]
                    },
                    "tags": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["profile", "tags"],
                "additionalProperties": False,
            },
            '{"tags": ["a", "b"], "profile": null}',
        ),
        (
            "pydantic_discriminated_union",
            {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "cat"},
                            "name": {"type": "string"},
                            "meows": {"type": "boolean"},
                        },
                        "required": ["kind", "name", "meows"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "dog"},
                            "name": {"type": "string"},
                            "barks": {"type": "integer"},
                        },
                        "required": ["kind", "name", "barks"],
                        "additionalProperties": False,
                    },
                ]
            },
            '{"name": "Rex", "barks": 3, "kind": "dog"}',
        ),
    ]

    has_gpu = torch.cuda.is_available() and _native_rollout() is not None
    tp4_words = (vocab.vocab_size // 4) // 32

    for name, schema, sample in cases:
        plan = compile_schema(vocab, "json_schema", schema)
        assert isinstance(plan, Plan), f"{name} did not compile to Plan"
        ref = SchemaProgram(
            vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
        )
        toks = enc(sample) + [vocab.eos_id]
        if has_gpu:
            # Verify both rank-0 shard and rank-3 shard (TP4) + full CPU mask!
            _assert_gpu_plan_matches_ref(vocab, plan, ref, toks, 0, tp4_words)
            _assert_gpu_plan_matches_ref(
                vocab, plan, ref, toks, 3 * (vocab.vocab_size // 4), tp4_words
            )
        else:
            st, stk = plan.initial, 0
            m = ref.session()
            for tid in toks:
                np.testing.assert_array_equal(plan.mask(st, stk), m.mask())
                if tid == vocab.eos_id:
                    assert m.accept_token(tid)
                    break
                st, stk = plan.step(st, stk, tid)
                assert st >= 0 and m.accept_token(tid)

    # Strict nested DSML tool with object + array parameters!
    dsml_payload = {
        "tools": [
            {
                "name": "search",
                "custom": False,
                "schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "filters": {
                            "type": "object",
                            "properties": {
                                "author": {"type": "string"},
                                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                            },
                            "required": ["author"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["query", "filters"],
                    "additionalProperties": False,
                },
            }
        ],
        "parallel": False,
        "prefilled": False,
    }
    tool_plan = compile_schema(vocab, "deepseek_v41_tools", dsml_payload)
    assert isinstance(tool_plan, Plan) and tool_plan.bitmap is not None
    branches = {
        t["name"].encode() + b'">\n': tuple(_tool_fields(t)) for t in dsml_payload["tools"]
    }
    dispatch = _Fields(tuple(sorted(branches)), tuple(branches[k] for k in sorted(branches)), 0, None)
    tool_ref = SchemaProgram(vocab, (b" calls>\n", ("calls", dispatch, False)))
    dsml = vocab.dsml_id
    dsml_toks = (
        enc(" calls>\n<") + [dsml] + enc(' invoke name="search">\n<')
        + [dsml] + enc(' parameter name="filters" string="false">{"tags": ["x"], "author": "Ada"}</')
        + [dsml] + enc(' parameter>\n<')
        + [dsml] + enc(' parameter name="query" string="true">hi</')
        + [dsml] + enc(' parameter>\n</')
        + [dsml] + enc(' invoke>\n</')
        + [dsml] + enc(' calls>')
        + [vocab.eos_id]
    )
    if has_gpu:
        _assert_gpu_plan_matches_ref(vocab, tool_plan, tool_ref, dsml_toks, 0, tp4_words)
        _assert_gpu_plan_matches_ref(
            vocab, tool_plan, tool_ref, dsml_toks, 3 * (vocab.vocab_size // 4), tp4_words
        )


def test_open_object_dead_key_and_extreme_depth_fallback():
    """Dead declared keys never fall through to extra, and >23-deep extra falls back cleanly from GPU."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "integer"},
            "bad": False,
        },
        "required": ["ok"],
        "additionalProperties": True,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan) and plan.bitmap is not None and plan.uses_depth_stack

    # Dead declared key `"bad"` must be rejected even though additionalProperties=True.
    sess = GrammarSession(plan, vocab)
    assert sess.accept_tokens(list(b'{"bad')) == 5
    assert not sess.accept_token(ord('"'))

    # Prefix `"bad2"` is allowed as an extra key, and `"ok"` cannot be duplicated.
    sess2 = GrammarSession(plan, vocab)
    assert sess2.accept_tokens(list(b'{"bad2":{"k":1},"ok":7')) == 22
    assert sess2.accept_token(ord(","))
    assert sess2.accept_tokens(list(b'"ok')) == 3
    assert not sess2.accept_token(ord('"'))

    # Extreme nesting inside extra (>23 levels) exceeds 64-bit hybrid stack -> device_plan returns None,
    # while CPU Plan.step keeps working accurately!
    sess3 = GrammarSession(plan, vocab)
    deep = b'{"ok":1,"x":' + b"[" * 28 + b"1" + b"]" * 28 + b"}"
    saw_cpu_fallback = False
    for tok in deep:
        if sess3.device_plan(steps=5) is None:
            saw_cpu_fallback = True
        assert sess3.accept_token(tok)
    assert saw_cpu_fallback
    assert sess3.accept_token(vocab.eos_id)
    assert sess3.is_terminated()


def test_shared_grammar_arenas_unlink_dev_shm_after_all_followers_attach():
    """Both SharedGrammarArena and SharedVerifyGrammarArena unlink /dev/shm after all ranks attach."""
    from pathlib import Path

    from vllm.keel.runtime.slot_table import SlotTable

    # 1. SharedGrammarArena: stays present until all followers attach, then unlinks on bind.
    owner = SharedGrammarArena.create_owner(3, 2, 192, pin_memory=False)
    shm_path = Path("/dev/shm") / owner.spec.name.lstrip("/")
    f1 = f2 = None
    try:
        assert shm_path.exists()
        f1 = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        assert not owner.all_followers_attached()
        assert not owner.unlink_if_all_attached()
        assert shm_path.exists()

        f2 = SharedGrammarArena.attach_follower(owner.spec, 2, pin_memory=False)
        assert owner.all_followers_attached()

        slots = SlotTable(2)
        slots.bind_grammar_arena(owner)
        assert not shm_path.exists()

        # Live mappings keep functioning after unlink and close() does not fail with ENOENT.
        ref = c.SlotRef(0, 1)
        st = SlotState(0, SamplingParams(), 8, ref=ref)
        owner.publish(1, [st])
        f1.wait(1, [ref])
        f2.wait(1, [ref])
        owner.release(1)
        f1.release(1)
        f2.release(1)
    finally:
        if f2 is not None:
            f2.close()
        if f1 is not None:
            f1.close()
        owner.close()
    assert not shm_path.exists()

    # 2. SharedVerifyGrammarArena: unlinks immediately on rank_views() once all followers attach.
    v_owner = SharedVerifyGrammarArena.create_owner(2, 2, 12, 128, pin_memory=False)
    v_shm_path = Path("/dev/shm") / v_owner.spec.name.lstrip("/")
    v_follower = None
    try:
        assert v_shm_path.exists()
        v_follower = SharedVerifyGrammarArena.attach_follower(
            v_owner.spec, 1, pin_memory=False
        )
        assert v_owner.all_followers_attached()
        _ = v_owner.rank_views()
        assert not v_shm_path.exists()

        # Existing mappings remain usable across publish/wait and close() is clean.
        ref = c.SlotRef(0, 1)
        st = SlotState(0, SamplingParams(), 8, ref=ref)
        v_owner.write_slot_meta(1, [st], [2])
        v_owner.publish_anchors(1)
        v_follower.wait_anchors(1, [st], [2])
        v_follower.ack_slot(1)
    finally:
        if v_follower is not None:
            v_follower.close()
        v_owner.close()
    assert not v_shm_path.exists()


class _FakeTerminatingMatcher:
    """Minimal matcher that terminates after accepting a single token before EOS."""

    def __init__(self, vocab_size: int = 128, end_tok: int = 5) -> None:
        self._vocab_size = vocab_size
        self._end_tok = end_tok
        self._terminated = False

    def is_terminated(self) -> bool:
        return self._terminated

    def fork(self) -> _FakeTerminatingMatcher:
        copy_m = _FakeTerminatingMatcher(self._vocab_size, self._end_tok)
        copy_m._terminated = self._terminated
        return copy_m

    def accept_token(self, token: int) -> bool:
        if token == self._end_tok:
            self._terminated = True
        return True

    def mask(self) -> np.ndarray:
        words = np.zeros(((self._vocab_size + 31) // 32,), dtype=np.int32)
        words[self._end_tok >> 5] = np.int32(np.uint32(1) << (self._end_tok & 31))
        return words


def _make_fake_session(vocab_size: int, eos: int, end_tok: int) -> GrammarSession:
    vocab = SimpleNamespace(vocab_size=vocab_size, eos_id=eos)
    compiled = SimpleNamespace(
        session=lambda: _FakeTerminatingMatcher(vocab_size, end_tok)
    )
    return GrammarSession(compiled, vocab)


def test_shared_verify_arena_rank_parity_after_early_termination() -> None:
    """Owner and follower stay in lockstep when rank-0 matcher terminates before EOS."""
    vocab_size = 128
    local_w = 64
    eos = 99
    end_tok = 5
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    owner_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )
    owner_st.set_grammar_matcher(_make_fake_session(vocab_size, eos, end_tok))
    follower_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )

    owner_st.record_generated_token(end_tok)
    follower_st.record_generated_token(end_tok)
    assert owner_st.grammar_matcher.is_terminated()
    assert not owner_st.is_grammar_active()
    assert owner_st.is_constraint_active() is True
    assert follower_st.is_constraint_active() is True
    assert owner_st.fast_sampling_eligible == follower_st.fast_sampling_eligible

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        owner_ring.arm_verify_overlap(1, [owner_st], [2], 0, local_w)
        follower_ring.arm_verify_overlap(1, [follower_st], [2], local_w, local_w)
        seq_o = owner_ring.stage([owner_st], [[end_tok, 1]])
        seq_f = follower_ring.stage([follower_st], [[end_tok, 1]])
        assert seq_o == 1 and seq_f == 1
        assert owner_ring.publication is not None
        assert follower_ring.publication is not None
        owner_ring.publication.result(timeout=5.0)
        follower_ring.publication.result(timeout=5.0)
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_shared_verify_arena_stage_parity_when_new_constrained_slot_joins() -> None:
    """Both owner and follower return 0 from stage() and sync together on new slots."""
    vocab_size = 128
    local_w = 64
    eos = 99
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    st0_o = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)
    st0_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, 5))
    st0_f = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)

    st1_o = SlotState(1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2), constraint=constraint)
    st1_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, 6))
    st1_f = SlotState(1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2), constraint=constraint)

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        buf_o = owner_ring.arm_verify_overlap(1, [st0_o], [2], 0, local_w)
        follower_ring.arm_verify_overlap(1, [st0_f], [2], local_w, local_w)
        buf_o.pinned_draft_in[0, 0] = 7
        owner_ring._store(buf_o.draft_ready_seq.data_ptr(), 1, 3)

        seq_o = owner_ring.stage([st0_o, st1_o], [[1, 7], [2, 8]])
        seq_f = follower_ring.stage([st0_f, st1_f], [[1, 7], [2, 8]])
        assert seq_o == 0 and seq_f == 0

        t_res: dict[str, object] = {}

        def _run_follower() -> None:
            try:
                t_res["f"] = follower_ring.sync_fill_shared(
                    [st0_f, st1_f], [[1, 7], [2, 8]], local_w, local_w
                )
            except BaseException as exc:
                t_res["err"] = exc

        th = threading.Thread(target=_run_follower, daemon=True)
        th.start()
        sync_o = owner_ring.sync_fill_shared([st0_o, st1_o], [[1, 7], [2, 8]], 0, local_w)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in t_res
        assert sync_o[0] == 2
        assert t_res["f"][0] == 2  # type: ignore[index]
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_shared_verify_arena_owner_cancel_does_not_poison_arena() -> None:
    """Cancelling an overlapped publication wakes followers cleanly without arena abort."""
    vocab_size = 128
    local_w = 64
    eos = 99
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    st_o = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)
    st_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, 5))
    st_f = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        buf_o = owner_ring.arm_verify_overlap(1, [st_o], [2], 0, local_w)
        buf_f = follower_ring.arm_verify_overlap(1, [st_f], [2], local_w, local_w)
        buf_o.cancelled.set()
        buf_f.cancelled.set()
        assert buf_o.worker is not None and buf_f.worker is not None
        buf_o.worker.result(timeout=5.0)
        buf_f.worker.result(timeout=5.0)

        t_res: dict[str, object] = {}

        def _run_follower() -> None:
            try:
                t_res["f"] = follower_ring.sync_fill_shared(
                    [st_f], [[1, 7]], local_w, local_w
                )
            except BaseException as exc:
                t_res["err"] = exc

        th = threading.Thread(target=_run_follower, daemon=True)
        th.start()
        sync_o = owner_ring.sync_fill_shared([st_o], [[1, 7]], 0, local_w)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in t_res
        assert sync_o[0] == 2
        assert t_res["f"][0] == 2  # type: ignore[index]
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_shared_verify_arena_reusing_slot_while_prev_watcher_inflight_waits_cleanly() -> None:
    """Reusing a ring slot after sync_fill_shared drains the prior watcher."""
    vocab_size = 128
    local_w = 64
    eos = 99
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    st_o = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)
    st_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, 5))
    st_f = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        # Step 1 (slot 1): armed, watcher actively waiting on draft_ready_seq.
        buf1_o = owner_ring.arm_verify_overlap(1, [st_o], [2], 0, local_w)
        buf1_f = follower_ring.arm_verify_overlap(1, [st_f], [2], local_w, local_w)
        assert buf1_o.worker is not None and not buf1_o.worker.done()
        assert buf1_f.worker is not None and not buf1_f.worker.done()

        # A synchronous fill supersedes the outstanding Draft.
        t_res: dict[str, object] = {}

        def _sync_f() -> None:
            try:
                t_res["f2"] = follower_ring.sync_fill_shared(
                    [st_f], [[1, 7]], local_w, local_w
                )
            except BaseException as exc:
                t_res["err2"] = exc

        th = threading.Thread(target=_sync_f, daemon=True)
        th.start()
        sync_o = owner_ring.sync_fill_shared([st_o], [[1, 7]], 0, local_w)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err2" not in t_res
        assert sync_o[0] == 2 and t_res["f2"][0] == 2  # type: ignore[index]

        reuse = 1 + len(owner_ring.slots)

        def _arm_f3() -> None:
            try:
                t_res["f3"] = follower_ring.arm_verify_overlap(
                    reuse, [st_f], [2], local_w, local_w
                )
            except BaseException as exc:
                t_res["err3"] = exc

        th3 = threading.Thread(target=_arm_f3, daemon=True)
        th3.start()
        buf3_o = owner_ring.arm_verify_overlap(reuse, [st_o], [2], 0, local_w)
        th3.join(timeout=5.0)
        assert not th3.is_alive()
        assert "err3" not in t_res
        buf3_o.pinned_draft_in[0, 0] = 7
        owner_ring._store(buf3_o.draft_ready_seq.data_ptr(), reuse, 3)
        seq_o = owner_ring.stage([st_o], [[1, 7]])
        seq_f = follower_ring.stage([st_f], [[1, 7]])
        assert seq_o == reuse and seq_f == reuse
        assert owner_ring.publication is not None
        assert follower_ring.publication is not None
        owner_ring.publication.result(timeout=5.0)
        follower_ring.publication.result(timeout=5.0)
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_shared_verify_prepare_and_custom_sampling_rank_parity() -> None:
    """SharedVerifyGrammarArena masks eager/custom Verify logits identically across ranks."""
    from vllm.keel.models.deepseek_v41.spec_verify import (
        SpecVerifyExecutor,
        _verify_custom_request,
    )

    vocab_size = 128
    local_w = 64
    eos = 99
    allowed_tok = 70  # Lives in rank 1's shard [64, 128)
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    owner_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )
    owner_st.set_grammar_matcher(_make_fake_session(vocab_size, eos, allowed_tok))
    follower_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        def _make_exec(rank: int, ring: VerifyMaskRing) -> SpecVerifyExecutor:
            ex = object.__new__(SpecVerifyExecutor)
            ex.cfg = SimpleNamespace(vocab_size=vocab_size)
            ex.device = torch.device("cpu")
            ex.rank = rank
            ex.tp_size = 2
            ex.mask_ring = ring
            ex.followerless_shared_grammar = True
            ex._preprocess_ws = None
            return ex

        ex_o = _make_exec(0, owner_ring)
        ex_f = _make_exec(1, follower_ring)

        # 1. _prepare_shared_verify_constraints fills identical masks on owner and follower.
        f_out: dict[str, object] = {}

        def _prep_f() -> None:
            try:
                f_out["res"] = ex_f._prepare_shared_verify_constraints(
                    [follower_st], [[1, 2]], local_w, local_w, 1, 2
                )
            except BaseException as exc:
                f_out["err"] = exc

        th = threading.Thread(target=_prep_f, daemon=True)
        th.start()
        res_o = ex_o._prepare_shared_verify_constraints([owner_st], [[1, 2]], 0, local_w, 1, 2)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in f_out
        assert res_o is not None
        buf_o, _ = res_o
        buf_f, _ = f_out["res"]  # type: ignore[misc]
        assert int(buf_o.grammar_active_dev[0].item()) == 1
        assert int(buf_f.grammar_active_dev[0].item()) == 1
        assert int(buf_o.grammar_bitmask_dev[0, 0].item()) == 0
        assert int(buf_o.grammar_bitmask_dev[0, 1].item()) == 0
        assert int(buf_f.grammar_bitmask_dev[0, 0].item()) == (1 << (allowed_tok - local_w))

        # Inactive batch sets active=False without calling sync_fill_shared.
        plain_o = SlotState(1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2))
        plain_f = SlotState(1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2))
        inact_o = ex_o._prepare_shared_verify_constraints([plain_o], [[1]], 0, local_w, 1, 1)
        inact_f = ex_f._prepare_shared_verify_constraints([plain_f], [[1]], local_w, local_w, 1, 1)
        assert inact_o is not None and inact_f is not None
        assert not inact_o[0]._active and not inact_f[0]._active

        # 2. Python-custom Verify path masks local shards before full gather and agrees on token.
        sh_o = torch.full((2, local_w), 1.0, dtype=torch.float32)
        sh_f = torch.full((2, local_w), 1.0, dtype=torch.float32)
        sh_o[0, 3] = 50.0  # Disallowed peak on rank 0
        sh_f[0, allowed_tok - local_w] = 5.0  # Allowed token on rank 1

        f_mask: dict[str, object] = {}

        def _mask_f() -> None:
            try:
                f_mask["ok"] = ex_f._apply_shared_verify_grammar_mask(
                    sh_f, [follower_st], [[1, 2]], local_w, local_w
                )
            except BaseException as exc:
                f_mask["err"] = exc

        th2 = threading.Thread(target=_mask_f, daemon=True)
        th2.start()
        ok_o = ex_o._apply_shared_verify_grammar_mask(sh_o, [owner_st], [[1, 2]], 0, local_w)
        th2.join(timeout=5.0)
        assert not th2.is_alive()
        assert "err" not in f_mask
        assert ok_o is True and f_mask["ok"] is True

        full_logits = torch.cat([sh_o, sh_f], dim=1)
        assert torch.isneginf(full_logits[0, 3])
        assert float(full_logits[0, allowed_tok].item()) == 5.0

        acc_o, tok_o = _verify_custom_request(
            owner_st, full_logits, [2], 0.0, None, skip_grammar=True
        )
        acc_f, tok_f = _verify_custom_request(
            follower_st, full_logits, [2], 0.0, None, skip_grammar=True
        )
        assert (acc_o, tok_o) == (0, allowed_tok)
        assert (acc_f, tok_f) == (0, allowed_tok)

        # 3. Triggered constraint truncates at the same boundary on owner and follower.
        trig_tok = 11
        trig_spec = {
            "activation": sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            "trigger_token_ids": (trig_tok,),
        }
        trig_o = SlotState(
            2, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(2, 3), constraint=trig_spec
        )
        vocab = SimpleNamespace(vocab_size=vocab_size, eos_id=eos)
        compiled = SimpleNamespace(session=lambda: _FakeTerminatingMatcher(vocab_size, allowed_tok))
        trig_o.set_grammar_matcher(
            GrammarSession(
                compiled,
                vocab,
                activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                trigger_token_ids=(trig_tok,),
            )
        )
        trig_f = SlotState(
            2, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(2, 3), constraint=trig_spec
        )
        t_logits = torch.full((3, vocab_size), -10.0, dtype=torch.float32)
        t_logits[0, trig_tok] = 20.0
        t_logits[1, 15] = 20.0
        t_logits[2, 16] = 20.0
        assert _verify_custom_request(trig_o, t_logits, [trig_tok, 15], 0.0, None) == (0, trig_tok)
        assert _verify_custom_request(trig_f, t_logits, [trig_tok, 15], 0.0, None) == (0, trig_tok)
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_shared_decode_constraints_and_custom_sampling_rank_parity() -> None:
    """SharedGrammarArena masks post-graph and Python-custom Decode logits identically across ranks."""
    from vllm.keel.models.deepseek_v41.engine import (
        DeepSeekV41KeelEngine,
        _PrefillStaging,
    )
    from vllm.keel.models.deepseek_v41.sampling import sample_from_logits
    from vllm.keel.runtime.slot_table import SlotTable

    vocab_size = 128
    local_w = 64
    eos = 99
    allowed_tok = 75
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    owner_arena = SharedGrammarArena.create_owner(2, 4, vocab_size, pin_memory=False)
    follower_arena = SharedGrammarArena.attach_follower(owner_arena.spec, 1, pin_memory=False)
    try:
        owner_slots = SlotTable(4)
        follower_slots = SlotTable(4)
        owner_slots.bind_grammar_arena(owner_arena)
        follower_slots.bind_grammar_arena(follower_arena)

        ref0 = c.SlotRef(0, 1)
        owner_st = SlotState(
            0, SamplingParams(eos_token=eos), 16, ref=ref0, constraint=constraint
        )
        owner_st.set_grammar_matcher(_make_fake_session(vocab_size, eos, allowed_tok))
        follower_st = SlotState(
            0, SamplingParams(eos_token=eos), 16, ref=ref0, constraint=constraint
        )
        owner_slots.install(owner_st)
        follower_slots.install(follower_st)

        def _make_engine(rank: int, slots: SlotTable) -> DeepSeekV41KeelEngine:
            eng = object.__new__(DeepSeekV41KeelEngine)
            eng.cfg = SimpleNamespace(vocab_size=vocab_size)
            eng.device = torch.device("cpu")
            eng.rank = rank
            eng.tp_size = 2
            eng.slots = slots
            eng._shared_grammar_arena = slots._arena
            eng._shared_grammar_seq = 0
            eng._decode_preprocess_ws = None
            eng.grammar_manager = None
            return eng

        eng_o = _make_engine(0, owner_slots)
        eng_f = _make_engine(1, follower_slots)

        # 1. _prepare_shared_decode_constraints fills matching bitmasks on owner & follower.
        f_out: dict[str, object] = {}

        def _prep_f() -> None:
            try:
                f_out["res"] = eng_f._prepare_shared_decode_constraints(
                    [follower_st], local_w, local_w, 1, 1
                )
            except BaseException as exc:
                f_out["err"] = exc

        th = threading.Thread(target=_prep_f, daemon=True)
        th.start()
        res_o = eng_o._prepare_shared_decode_constraints([owner_st], 0, local_w, 1, 1)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in f_out
        assert res_o is not None
        buf_o, _ = res_o
        buf_f, _ = f_out["res"]  # type: ignore[misc]
        assert int(buf_o.grammar_active_dev[0].item()) == 1
        assert int(buf_f.grammar_active_dev[0].item()) == 1
        assert int(buf_f.grammar_bitmask_dev[0, 0].item()) == (1 << (allowed_tok - local_w))

        # 2. _apply_shared_decode_grammar_mask + sample_from_logits / stage_custom preserve raw scores.
        raw_o = torch.full((1, local_w), 0.0, dtype=torch.float32)
        raw_f = torch.full((1, local_w), 0.0, dtype=torch.float32)
        raw_o[0, 4] = 40.0  # Disallowed peak on rank 0
        raw_f[0, allowed_tok - local_w] = 6.0  # Allowed token on rank 1
        raw_full = torch.cat([raw_o, raw_f], dim=1)

        sh_o = raw_o.clone()
        sh_f = raw_f.clone()
        f_mask: dict[str, object] = {}

        def _mask_f() -> None:
            try:
                f_mask["ok"] = eng_f._apply_shared_decode_grammar_mask(
                    sh_f, [follower_st], local_w, local_w
                )
            except BaseException as exc:
                f_mask["err"] = exc

        th2 = threading.Thread(target=_mask_f, daemon=True)
        th2.start()
        ok_o = eng_o._apply_shared_decode_grammar_mask(sh_o, [owner_st], 0, local_w)
        th2.join(timeout=5.0)
        assert not th2.is_alive()
        assert "err" not in f_mask
        assert ok_o is True and f_mask["ok"] is True

        full_masked = torch.cat([sh_o, sh_f], dim=1)
        tok_o, _ = sample_from_logits(
            full_masked[0], owner_st, owner_st.rng_stream, skip_grammar=True
        )
        tok_f, _ = sample_from_logits(
            full_masked[0], follower_st, follower_st.rng_stream, skip_grammar=True
        )
        assert tok_o == allowed_tok and tok_f == allowed_tok

        staging = _PrefillStaging(2, pin_memory=False)
        staged = staging.stage_custom(
            0,
            full_masked[0],
            owner_st,
            top_k=2,
            score_logits=raw_full[0],
            skip_grammar=True,
        )
        assert int(staged.item()) == allowed_tok
        # Logprob scoring must see the raw unmasked logits (peak at token 4, not -inf).
        host_lp, host_ids = staging.scores[0]
        assert int(host_ids[0].item()) == 4
        assert torch.isfinite(host_lp[0])
    finally:
        follower_arena.close()
        owner_arena.close()


def test_watch_owner_cancel_preserves_anchors_and_stage_rejects_cancelled() -> None:
    """Cancelling watch_owner preserves SHM anchors for lagging Draft DMA, and stage() returns 0."""
    from concurrent.futures import CancelledError

    vocab_size = 128
    local_w = 64
    eos = 99
    allowed_tok = 5
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    st_o = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)
    st_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, allowed_tok))
    st_f = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        buf_o = owner_ring.arm_verify_overlap(1, [st_o], [3], 0, local_w)
        buf_f = follower_ring.arm_verify_overlap(1, [st_f], [3], local_w, local_w)
        assert int(buf_o.row_mask_pin[0].item()) == 1
        anchor_forced = int(buf_o.forced_tokens_pin[0].item())
        assert anchor_forced == allowed_tok

        buf_o.cancelled.set()
        buf_f.cancelled.set()
        assert buf_o.worker is not None and buf_f.worker is not None
        buf_o.worker.result(timeout=5.0)
        buf_f.worker.result(timeout=5.0)

        assert isinstance(buf_o.error, CancelledError)
        assert isinstance(buf_f.error, CancelledError)
        # Anchor row 0 must remain intact in SHM until slot reuse after wait_slot_free().
        assert int(buf_o.row_mask_pin[0].item()) == 1
        assert int(buf_o.forced_tokens_pin[0].item()) == anchor_forced
        assert int(buf_f.row_mask_pin[0].item()) == 1
        assert int(buf_f.forced_tokens_pin[0].item()) == anchor_forced

        # Even after watch_owner/watch_follower populated CancelledError, stage() must return 0.
        assert owner_ring.stage([st_o], [[1, 2, 3]]) == 0
        assert follower_ring.stage([st_f], [[1, 2, 3]]) == 0
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_mtp_publish_masks_cancel_pending_and_non_followerless_rank_parity() -> None:
    """MtpDraftExecutor cancels pending ring on error and keeps owner/follower in lockstep."""
    vocab_size = 128
    local_w = 64
    eos = 99
    end_tok = 5
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    owner_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )
    owner_st.set_grammar_matcher(_make_fake_session(vocab_size, eos, end_tok))
    follower_st = SlotState(
        0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint
    )

    # Terminate owner matcher early while wire constraint remains active.
    owner_st.record_generated_token(end_tok)
    follower_st.record_generated_token(end_tok)
    assert not owner_st.is_grammar_active()
    assert owner_st.is_constraint_active() is True
    assert follower_st.is_constraint_active() is True

    owner_arena = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    follower_arena = SharedVerifyGrammarArena.attach_follower(
        owner_arena.spec, 1, pin_memory=False
    )
    owner_ring = VerifyMaskRing(4, local_w, shared_arena=owner_arena, pin_memory=False)
    follower_ring = VerifyMaskRing(4, local_w, shared_arena=follower_arena, pin_memory=False)
    try:
        def _make_mtp(rank: int, ring: VerifyMaskRing) -> MtpDraftExecutor:
            mtp = object.__new__(MtpDraftExecutor)
            mtp.device = torch.device("cpu")
            mtp.rank = rank
            mtp.workspace = SimpleNamespace(max_seqs=4)
            mtp.so_mask_ring = ring
            mtp._owned_ring = None
            mtp.so_mask = None
            mtp._grammar = None
            mtp.draft_step_seq = 0
            mtp.followerless_shared_grammar = False
            return mtp

        mtp_o = _make_mtp(0, owner_ring)
        mtp_f = _make_mtp(1, follower_ring)

        # 1. With followerless_shared_grammar=False, owner and follower both arm step_seq=1.
        f_res: dict[str, object] = {}

        def _pub_f() -> None:
            try:
                with mtp_f._publish_masks([follower_st], [2], local_w):
                    f_res["seq"] = mtp_f.draft_step_seq
                    f_res["pending"] = follower_ring._pending is not None
            except BaseException as exc:
                f_res["err"] = exc

        th = threading.Thread(target=_pub_f, daemon=True)
        th.start()
        with mtp_o._publish_masks([owner_st], [2], local_w):
            assert mtp_o.draft_step_seq == 1
            assert owner_ring._pending is not None
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in f_res
        assert f_res["seq"] == 1 and f_res["pending"] is True
        follower_ring.acknowledge_retired(1)

        # 2. Exception inside _publish_masks cancels pending ring state cleanly.
        owner_st2 = SlotState(
            1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2), constraint=constraint
        )
        owner_st2.set_grammar_matcher(_make_fake_session(vocab_size, eos, end_tok))
        follower_st2 = SlotState(
            1, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(1, 2), constraint=constraint
        )
        f_err: dict[str, object] = {}

        def _pub_f_boom() -> None:
            try:
                with mtp_f._publish_masks([follower_st2], [2], local_w):
                    raise RuntimeError("follower draft boom")
            except RuntimeError as exc:
                f_err["exc"] = exc

        th2 = threading.Thread(target=_pub_f_boom, daemon=True)
        th2.start()
        with pytest.raises(RuntimeError, match="owner draft boom"):
            with mtp_o._publish_masks([owner_st2], [2], local_w):
                raise RuntimeError("owner draft boom")
        th2.join(timeout=5.0)
        assert not th2.is_alive()
        assert isinstance(f_err.get("exc"), RuntimeError)
        assert owner_ring._pending is None
        assert follower_ring._pending is None
        assert mtp_o.so_mask is not None and mtp_o.so_mask.cancelled.is_set()
        assert mtp_f.so_mask is not None and mtp_f.so_mask.cancelled.is_set()
    finally:
        follower_ring.close()
        owner_ring.close()
        follower_arena.close()
        owner_arena.close()


def test_run_aux_owner_failure_aborts_shared_grammar_arena() -> None:
    """Rank-0 run_aux exception aborts SharedGrammarArena so waiting followers wake promptly."""
    from vllm.keel.runtime.slot_table import SlotTable

    vocab_size = 128
    owner_arena = SharedGrammarArena.create_owner(2, 4, vocab_size, pin_memory=False)
    follower_arena = SharedGrammarArena.attach_follower(owner_arena.spec, 1, pin_memory=False)
    try:
        owner_slots = SlotTable(4)
        owner_slots.bind_grammar_arena(owner_arena)

        contract = object.__new__(DeepSeekContract)
        contract.slots = owner_slots
        contract.registry = SimpleNamespace(lookup=lambda _sid, _kind: "std.constraint_compile")
        contract._inflight_constraint_aux = {}

        failed = Future()
        failed.set_exception(RuntimeError("compile boom"))
        contract.submit_aux_async = lambda _cmd, _cancelled=False: failed  # type: ignore[method-assign]

        cmd = SimpleNamespace(
            task_schema_id=1,
            artifact_keys=(b"k",),
            ticket=77,
            flags=0,
        )

        f_out: dict[str, object] = {}

        def _wait_f() -> None:
            try:
                f_out["res"] = follower_arena.wait_aux_result(77, timeout_s=5.0)
            except BaseException as exc:
                f_out["err"] = exc

        th = threading.Thread(target=_wait_f, daemon=True)
        th.start()
        with pytest.raises(RuntimeError, match="compile boom"):
            contract.run_aux(cmd)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert isinstance(f_out.get("err"), RuntimeError)
    finally:
        follower_arena.close()
        owner_arena.close()


def test_watch_owner_and_follower_catch_base_exception() -> None:
    """watch_owner and watch_follower catch BaseException so abort/error propagate cleanly."""

    class _FatalBase(BaseException):
        pass

    vocab_size = 128
    local_w = 64
    eos = 99
    constraint = {"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE}

    st_o = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)
    st_o.set_grammar_matcher(_make_fake_session(vocab_size, eos, 5))
    st_f = SlotState(0, SamplingParams(eos_token=eos), 16, ref=c.SlotRef(0, 1), constraint=constraint)

    # 1. watch_owner BaseException aborts shared arena and records buf.error.
    o1 = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    f1 = SharedVerifyGrammarArena.attach_follower(o1.spec, 1, pin_memory=False)
    r_o1 = VerifyMaskRing(4, local_w, shared_arena=o1, pin_memory=False)
    r_f1 = VerifyMaskRing(4, local_w, shared_arena=f1, pin_memory=False)
    try:
        orig_pub = o1.publish_tail

        def _boom_tail(_seq: int) -> None:
            raise _FatalBase("owner base boom")

        o1.publish_tail = _boom_tail  # type: ignore[method-assign]
        buf_o = r_o1.arm_verify_overlap(1, [st_o], [2], 0, local_w)
        buf_f = r_f1.arm_verify_overlap(1, [st_f], [2], local_w, local_w)
        buf_o.pinned_draft_in[0, 0] = 5
        r_o1._store(buf_o.draft_ready_seq.data_ptr(), 1, 3)
        assert buf_o.worker is not None and buf_f.worker is not None
        buf_o.worker.result(timeout=5.0)
        buf_f.worker.result(timeout=5.0)
        assert isinstance(buf_o.error, _FatalBase)
        assert buf_o.cancelled.is_set()
        assert isinstance(buf_f.error, RuntimeError)
        o1.publish_tail = orig_pub  # type: ignore[method-assign]
    finally:
        r_f1.close()
        r_o1.close()
        f1.close()
        o1.close()

    # 2. watch_follower BaseException records buf.error and completes worker cleanly.
    o2 = SharedVerifyGrammarArena.create_owner(2, 4, 24, vocab_size, pin_memory=False)
    f2 = SharedVerifyGrammarArena.attach_follower(o2.spec, 1, pin_memory=False)
    r_o2 = VerifyMaskRing(4, local_w, shared_arena=o2, pin_memory=False)
    r_f2 = VerifyMaskRing(4, local_w, shared_arena=f2, pin_memory=False)
    try:
        def _boom_wait_tail(_seq: int, _cptr: int, *, timeout_s: float = 30.0) -> bool:
            raise _FatalBase("follower base boom")

        f2.wait_tail = _boom_wait_tail  # type: ignore[method-assign]
        buf_o2 = r_o2.arm_verify_overlap(1, [st_o], [2], 0, local_w)
        buf_f2 = r_f2.arm_verify_overlap(1, [st_f], [2], local_w, local_w)
        assert buf_f2.worker is not None
        buf_f2.worker.result(timeout=5.0)
        assert isinstance(buf_f2.error, _FatalBase)
        assert buf_f2.cancelled.is_set()
        buf_o2.cancelled.set()
        assert buf_o2.worker is not None
        buf_o2.worker.result(timeout=5.0)
    finally:
        r_f2.close()
        r_o2.close()
        f2.close()
        o2.close()


def test_sync_fill_shared_dedup_native_preview_preserves_per_request_bans() -> None:
    """sync_fill_shared uses native preview + dedup while validating bans per request."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    rule = _Compiler(schema).build()
    prog = SchemaProgram(vocab, (_WS, ("value", rule, False), _WS), response=True, use_native=True)

    # 4 slots with identical cursor & draft tokens activate _cursor_key() dedup in sync_fill_shared.
    # After b'{"a', the next required token is ord('"') (singleton forced hint).
    draft_toks = [ord("{"), ord('"'), ord("a")]
    states_o = [
        SlotState(
            i,
            SamplingParams(eos_token=vocab.eos_id),
            32,
            ref=c.SlotRef(i, i + 1),
            constraint={"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE},
            grammar_matcher=GrammarSession(prog, vocab),
            banned_tokens=(ord('"'),) if i == 0 else (),
        )
        for i in range(4)
    ]
    states_f = [
        SlotState(
            i,
            SamplingParams(eos_token=vocab.eos_id),
            32,
            ref=c.SlotRef(i, i + 1),
            constraint={"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE},
            banned_tokens=(ord('"'),) if i == 0 else (),
        )
        for i in range(4)
    ]
    member_tokens = [[0, *draft_toks] for _ in range(4)]

    tp_size = 2
    local_w = vocab.vocab_size // tp_size
    o_arena = SharedVerifyGrammarArena.create_owner(tp_size, 4, 24, vocab.vocab_size, pin_memory=False)
    f_arena = SharedVerifyGrammarArena.attach_follower(o_arena.spec, 1, pin_memory=False)
    r_o = VerifyMaskRing(4, local_w, shared_arena=o_arena, pin_memory=False)
    r_f = VerifyMaskRing(4, local_w, shared_arena=f_arena, pin_memory=False)
    try:
        f_out: dict[str, object] = {}

        def _sync_f() -> None:
            try:
                f_out["res"] = r_f.sync_fill_shared(states_f, member_tokens, local_w, local_w)
            except BaseException as exc:
                f_out["err"] = exc

        th = threading.Thread(target=_sync_f, daemon=True)
        th.start()
        seq_o, m_o, act_o, frc_o = r_o.sync_fill_shared(states_o, member_tokens, 0, local_w)
        th.join(timeout=5.0)
        assert not th.is_alive()
        assert "err" not in f_out
        seq_f, m_f, act_f, frc_f = f_out["res"]  # type: ignore[misc]
        assert seq_o == 1 and seq_f == 1

        # Row 3 of each slot (after '{', '"', 'a') has singleton forced token ord('"').
        # Slot 0 bans ord('"') so its forced hint must be cleared to -1, while slots 1..3 keep it!
        assert int(act_o[3].item()) == 1 and int(act_f[3].item()) == 1
        assert int(frc_o[3].item()) == -1
        for slot_i in (1, 2, 3):
            row = slot_i * 4 + 3
            assert int(act_o[row].item()) == 1
            assert int(frc_o[row].item()) == ord('"')
            assert torch.equal(m_o[row], m_o[3])
            assert torch.equal(m_f[row], m_f[3])
    finally:
        r_f.close()
        r_o.close()
        f_arena.close()
        o_arena.close()
