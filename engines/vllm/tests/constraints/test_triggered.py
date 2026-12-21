# SPDX-License-Identifier: Apache-2.0
"""Keel generation policy, incremental parsing and overlapped draft masks."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from struct import pack

import pytest
import torch

from tests.keel.helpers.constraints import NameManager, byte_vocab, names
from tests.keel.helpers.contracts import extension, restore
from tests.keel.helpers.coordinator import NONCE, SPEC, plan
from tests.keel.helpers.grammar import (
    CAPS,
    GATE,
    constraint,
    grammar_engine,
)
from tests.keel.helpers.grammar import (
    manager as manager,
)
from vllm.keel.ipc import codec as c
from vllm.keel.models.deepseek_v41.schema_plan import (
    CONSTRAINT_PLUGINS,
    TOOLS_CAPABILITY,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.engine_base import validate_plan
from vllm.keel.runtime.extensions import (
    CONSTRAINT,
    CONTROL_GATE,
    GENERATION,
    ControlGateSpec,
    Registry,
    SamplingParams,
    policy,
)
from vllm.keel.runtime.grammar import (
    RING_SLOTS,
    GrammarBackend,
    GrammarManager,
    GrammarSession,
    OverlappedSoMaskRing,
    SharedGrammarArena,
    classify_masks,
)
from vllm.keel.runtime.slot_table import SlotState

VOCAB_SIZE = 128
A, B, EOS = 97, 98, 127
REGISTRY = Registry([*GENERATION, CONSTRAINT], constraint_plugins=CONSTRAINT_PLUGINS)


def decode(raw, gate=GATE):
    ext = extension(REGISTRY, "generation", "std.constraint", raw)
    ext += extension(REGISTRY, "generation", "std.control_gate", gate)
    return policy(replace(SPEC, ext=ext), REGISTRY, VOCAB_SIZE, CAPS)


def test_custom_compiler_is_scoped_to_its_vocabulary():
    from vllm.keel.runtime.constraint_plan import Vocab
    from vllm.keel.runtime.json_plan import compile_json_object

    class LocalVocab(Vocab):
        pass

    def compile_payload(vocab, kind, payload, *, plan_only):
        if kind == "local_object" and not payload:
            return compile_json_object(vocab)
        return None

    GrammarBackend(compile_payload=compile_payload).register(LocalVocab)
    tokens = [b"{", b"}", b"end"]
    plain = GrammarManager(Vocab(tokens, eos_id=2))
    custom = GrammarManager(LocalVocab(tokens, eos_id=2))
    spec = {"type": "local_object"}
    try:
        assert custom.try_create_device_plan_session(spec).accept_tokens([0, 1, 2]) == 3
        assert plain.try_create_device_plan_session(spec) is None
        with pytest.raises(ValueError, match="unsupported constraint"):
            plain.create_session(spec)
        assert plain.create_session({"type": "json_object"}).accept_tokens([0, 1, 2]) == 3
    finally:
        custom.close()
        plain.close()


def test_static_filter_cache_respects_vocabulary_and_capabilities():
    def bind(ids, vocab, enabled=True):
        raw = pack("<II2I", 2, 0, *ids)
        ext = extension(REGISTRY, "generation", "std.token_filter", raw)
        return policy(
            replace(SPEC, ext=ext), REGISTRY, vocab, {"supports_token_filter": enabled}
        )

    assert bind((10, 127), 128).banned_tokens == (10, 127)
    assert bind((11, 127), 128).banned_tokens == (11, 127)
    with pytest.raises(ValueError, match="invalid filter IDs"):
        bind((10, 127), 127)
    with pytest.raises(ValueError, match="invalid filter IDs"):
        bind((10, 10), 128)
    with pytest.raises(ValueError, match="invalid filter"):
        bind((10, 127), 128, enabled=False)


def test_wire_policy_and_gate():
    digest = bytes(range(16))
    pol = decode(constraint(trigger=(10, 12), bound=0, digest=digest))
    assert pol.constraint == names(
        "ab",
        prefilled=False,
        activation=2,
        trigger_token_ids=(10, 12),
        bound_token_id=0,
        digest=digest,
        fallback=None,
    )
    assert pol.control_gate == ControlGateSpec(0, (10, 11), (2, 1), ((0, 0, 1),))
    immediate = decode(
        constraint(6, names("ab")["payload"].encode(), activation=0, trigger=())
    ).constraint
    assert immediate["type"] == "deepseek_v41_tools"
    assert immediate["activation"] == 0 and immediate["trigger_token_ids"] == ()


@pytest.mark.parametrize(
    "raw",
    [
        bytes(8),
        constraint()[:-1],
        constraint() + b"x",
        constraint(fmt=7),
        constraint(fmt=3),
        constraint(fmt=4),
        constraint(fmt=5),
        constraint(payload=b"[]"),
        constraint(payload=b"invalid"),
        constraint(2, b"{}", fallback=6, backup=b"{}"),
        constraint(activation=3),
        constraint(activation=1),
        constraint(trigger=()),
        constraint(trigger=(0,) * 17),
        constraint(trigger=(128,)),
        constraint(bound=128),
        constraint(bound=0, activation=0, trigger=()),
        constraint(payload=b""),
        constraint(fmt=1),
        constraint(payload=b"\xff"),
        constraint(fallback=6),
        constraint(fallback=3),
        constraint(fallback=1, backup=b"x"),
        constraint(backup=b"x"),
        constraint(fallback=3, backup=b"\xff"),
        constraint(payload=bytes(524288)),
    ],
)
def test_invalid_constraint(raw):
    with pytest.raises(ValueError):
        decode(raw)


@pytest.mark.parametrize(
    "gate",
    [
        GATE[:7],
        GATE[:-1],
        GATE + bytes(4),
        *(
            GATE[:i] + bytes([v]) + GATE[i + 1 :]
            for i, v in (
                (0, 2),
                (1, 0),
                (2, 9),
                (3, 65),
                (4, 1),
                (8, 128),
                (12, 10),
                (16, 4),
                (18, 1),
                (20, 2),
                (21, 2),
                (22, 2),
                (23, 1),
            )
        ),
        GATE[:3] + bytes([2]) + GATE[4:] + GATE[-4:],
    ],
)
def test_invalid_control_gate(gate):
    with pytest.raises(ValueError):
        decode(constraint(), gate)


@pytest.mark.parametrize(
    "fmt,payload,first",
    [
        (1, b"", "{"),
        (2, b'{"type":"object"}', "{"),
        (6, names("ab")["payload"].encode(), "<"),
    ],
)
def test_compiler_formats(fmt, payload, first):
    spec = decode(constraint(fmt, payload, activation=0, trigger=())).constraint
    gm = GrammarManager(byte_vocab())
    try:
        session = gm.create_session(spec)
        assert session.is_constrained()
        assert not session.accept_token(ord("]"))
        assert session.accept_token(ord(first))
    finally:
        gm.close()


def test_kmp_overlap_preview_and_multi_step_rollback(manager):
    spec = decode(constraint(trigger=(10, 11, 10, 12))).constraint
    sess = manager.create_session(spec)
    st = SlotState(0, SamplingParams(), 32, grammar_matcher=sess)
    for token in [10, 11, 10, 11]:
        st.record_generated_token(token)
    assert st.fast_sampling_eligible
    assert sess.trigger_guard_token() == -1 and sess.trigger_progress == 2
    assert st.is_grammar_active([10, 12]) and not st.is_grammar_active()
    st.record_generated_token(10)
    st.record_generated_token(12)
    assert not st.fast_sampling_eligible
    assert sess.peek_forced_suffix(2) == [A, B]
    for token in [A, B, EOS, 25, 26]:
        assert sess.accept_token(token)
    assert sess.tokens_after_eos == 2 and sess.is_terminated()
    sess.rollback(4)
    assert sess.tokens_after_eos == -1 and sess.peek_forced_token() == B
    sess.rollback(3)
    assert sess.trigger_progress == 2 and not sess.is_constrained()


def test_wire_plan_requires_explicit_gate_capability_and_binding():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    offer = engine.offer(NONCE)
    offer["extensions"].append(CONTROL_GATE)
    offer["generation"]["supports_control_gate"] = True
    selected = plan(offer)
    selected["generation"] = {
        k: v for k, v in offer["generation"].items() if k != "supports_control_gate"
    }
    with pytest.raises(ValueError):
        validate_plan(selected, offer)
    selected["generation"]["supports_control_gate"] = True
    validate_plan(selected, offer)
    selected["extensions"] = [d for d in selected["extensions"] if d != CONTROL_GATE]
    with pytest.raises(ValueError):
        validate_plan(selected, offer)


def test_lookahead_does_not_evict_committed_rollback_window(manager):
    sess = manager.create_session(
        decode(constraint()).constraint, max_rollback_tokens=2
    )
    assert sess.accept_token(7) and sess.accept_token(10)
    assert sess.peek_forced_suffix(2) == [A, B]
    sess.rollback(2)
    assert sess.trigger_guard_token() == 10


def test_bound_completes_only_trigger_suffix(manager):
    sess = manager.create_session(
        decode(constraint(trigger=(10, 31, 12), bound=10)).constraint
    )
    assert sess.trigger_guard_token() == 10
    assert sess.accept_token(10)
    assert sess.bound_fired and sess.trigger_guard_token() == -1
    assert not sess.accept_token(11)
    assert sess.peek_forced_suffix(4) == [31, 12, A, B]
    assert sess.peek_forced_token() == 31
    sess.rollback(1)
    assert not sess.bound_fired and sess.peek_forced_token() == -1
    zero = manager.create_session(decode(constraint(bound=0)).constraint)
    assert zero.trigger_guard_token() == 0 and zero.accept_token(0)
    assert zero.peek_forced_suffix(3) == [10, A, B]


def test_reasoning_preview_and_gate():
    pol = decode(constraint(1, b"", activation=1, trigger=()))
    gm = GrammarManager(byte_vocab())
    try:
        sess = gm.create_session(
            pol.constraint, in_thinking=True, thinking_end_token_id=10
        )
    finally:
        gm.close()
    st = SlotState(
        0,
        SamplingParams(),
        8,
        in_thinking=True,
        thinking_end_token_id=10,
        grammar_matcher=sess,
        control_gate_spec=pol.control_gate,
    )
    assert not st.is_grammar_active() and st.is_grammar_active([7, 10])
    assert st.dynamic_banned_tokens([10]) == (10,)
    assert st.dynamic_banned_tokens() == (11,)
    st.record_generated_token(7)
    st.record_generated_token(10)
    assert not st.in_thinking and st.is_grammar_active()
    assert st.dynamic_banned_tokens() == (10,)
    assert sess.accept_token(ord("{"))
    assert not sess.accept_token(ord("]"))


def test_compile_fault_is_local(manager):
    good = manager.create_session(names("ab"))
    with pytest.raises(ValueError):
        manager.create_session(dict(type="invalid", payload="ab"))
    assert good.peek_forced_suffix(3) == [A, B, EOS]
    assert good.accept_token(A) and good.peek_forced_token() == B


def test_prefetch_coalesces_exact_payload_and_separates_digest_collisions():
    gm = NameManager(cache_capacity=1)
    try:
        spec = names("ab", digest=b"x" * 16)
        compiled = gm.prefetch_constraint(spec).result(timeout=5)
        hit = gm.prefetch_constraint(dict(spec, digest=b"y" * 16))
        assert hit.result(timeout=5) is compiled
        assert 0 < gm.cache_bytes <= gm.cache_limit_bytes
        collision = gm.create_session(names("cd", digest=spec["digest"]))
        assert collision.peek_forced_token() == ord("c")
        assert gm.prefetch_constraint(spec).result(timeout=5) is not compiled
        assert collision.peek_forced_suffix(3) == [ord("c"), ord("d"), EOS]
    finally:
        gm.close()


def test_oversize_entry_is_not_cached(monkeypatch):
    monkeypatch.setenv("KEEL_CONSTRAINT_CACHE_LIMIT_BYTES", "1")
    gm = NameManager()
    try:
        session = gm.create_session(names("a", "b"))
        assert session.peek_forced_token() == -1 and session.accept_token(B)
        assert gm.cache_bytes == 0
    finally:
        gm.close()


def test_restore_replays_generated_only_and_isolates_mismatch(manager):
    engine, st = grammar_engine(manager, constraint())
    assert st.grammar_matcher.trigger_guard_token() == 10
    st.position = 1
    engine.slots.restore(
        c.RestoreOp(
            st.ref, 1, 1, 0, 1, 8, 42, 0, pending_token=7, history_tokens=[10, 7]
        ),
        engine,
    )
    st = engine.slots.require(st.ref)
    assert st.control_gate_state == 0 and not st.is_grammar_active()
    st.position = 3
    st = restore(engine, [7, 10, A])
    assert st.control_gate_state == 1 and st.grammar_matcher.peek_forced_token() == B
    with pytest.raises(ValueError, match="constraint"):
        restore(engine, [7, 10, B])
    assert engine.slots.require(st.ref) is st
    assert st.dynamic_banned_tokens() == (10,)
    assert st.grammar_matcher.peek_forced_token() == B
    retry = restore(engine, [7, 10, A])
    assert retry.grammar_matcher.peek_forced_token() == B


def test_ring_publication_sharding_and_reuse(manager):
    active = manager.create_session(names("ab"))
    pending = manager.create_session(decode(constraint()).constraint)
    states = [
        SlotState(0, SamplingParams(), 8, grammar_matcher=active),
        SlotState(1, SamplingParams(), 8, grammar_matcher=pending),
    ]
    ring = OverlappedSoMaskRing(6, 1, 2, pin_memory=False)
    try:
        buf = ring.arm_verify_overlap(1, states, [3, 3], 95, 32)
        assert buf.row_mask_pin.tolist() == [1, 0, 0, 0, 0, 0]
        assert buf.bitmask_ready_seq.item() == 0
        assert buf.bitmask_pin[0].item() == 1 << (A - 95)
        buf.pinned_draft_in[:, :2] = torch.tensor([[A, B], [10, A]])
        buf.draft_ready_seq.fill_(1)
        buf.worker.result(timeout=5)
        assert buf.bitmask_ready_seq.item() == 1
        assert buf.row_mask_pin.tolist() == [1, 1, 1, 0, 1, 1]
        assert buf.forced_tokens_pin.tolist() == [A, B, EOS, -1, A, B]
        assert active.peek_forced_token() == A and not pending.is_constrained()
        other = ring.fill_active_batch(2, states, 96, 32)
        assert other is not buf and other.bitmask_pin[0].item() == 2
        for seq in range(3, 1 + RING_SLOTS):
            assert ring.fill_active_batch(seq, states, 96, 32) is not buf
        reused = ring.fill_active_batch(1 + RING_SLOTS, states[1:], 96, 32)
        assert reused is buf and reused.bitmask_ready_seq.item() == 1 + RING_SLOTS
        assert not reused.row_mask_pin.any() and reused.forced_tokens_pin.max() == -1
    finally:
        ring.close()


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_markov_draft_publishes_masks_and_clears_reused_controls(manager, temperature):
    from tests.keel.helpers.draft import _FakeDraftModel, _mini_cfg
    from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    cfg = _mini_cfg(vocab_size=VOCAB_SIZE)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=32, device=torch.device("cpu")
    )
    model = _FakeDraftModel(cfg, ws)
    model.base_peak_tokens = [[11, 12], [11, 12]]
    executor = MtpDraftExecutor(cfg, ws, model, DeepSeekV41StepMetadataBuilder(cfg, ws))
    ring = VerifyMaskRing(2, VOCAB_SIZE, pin_memory=False)
    executor.so_mask_ring = ring
    active = manager.create_session(names("ab"))
    states = [
        SlotState(0, SamplingParams(), 8, grammar_matcher=active),
        SlotState(
            1, SamplingParams(), 8, control_gate_spec=decode(constraint()).control_gate
        ),
    ]
    args = dict(
        member_slots=[0, 1],
        member_positions=[1, 1],
        anchor_tokens=[7, 7],
        spec_widths=[2, 2],
    )
    try:
        out = executor.execute(
            **args, slot_states=states, temperatures=[temperature, 0.0]
        )
        assert out.draft_tokens_per_req[0] == [A, B]
        assert out.draft_tokens_per_req[1][0] != 11
        if temperature:
            # A forced token has peak and selected logit zero, unit sum-exp.
            assert out.q_stats[0, :2].tolist() == [[0, 1, 0], [0, 1, 0]]
            q = executor.get_slot_q_logits(0)[:2]
            assert q[0, A] == q[1, B] == 0
            assert torch.isneginf(q).sum().item() == 2 * (VOCAB_SIZE - 1)
        buf = executor.so_mask
        buf.worker.result(timeout=5)
        assert buf.pinned_draft_in[0, :2].tolist() == [A, B]
        assert buf.draft_ready_seq.item() == buf.bitmask_ready_seq.item() == 1
        assert ring.stage(states, [[7, A, B], [7, 1, 2]]) == 1
        assert ring.ready.item() == 1
        assert ring.forced[:6].tolist() == [A, B, EOS, -1, -1, -1]
        assert active.peek_forced_token() == A
        plain = executor.execute(**args, temperatures=[0.0, 0.0])
        assert plain.draft_tokens_per_req == [[11, 12], [11, 12]]
    finally:
        ring.close()


def test_full_gate_mask_and_transition_preserve_static_bans():
    gate = pack("<4BI8I2B2x4B", 0, 2, 8, 1, 0, *range(8), 255, 1, 0, 7, 1, 0)
    pol = decode(constraint(), gate)
    st = SlotState(
        0, SamplingParams(), 16, banned_tokens=(17,), control_gate_spec=pol.control_gate
    )
    assert len(st.dynamic_banned_tokens()) <= 4
    assert set(st.banned_tokens + st.dynamic_banned_tokens()) == {*range(8), 17}
    st.record_generated_token(7)
    assert st.banned_tokens == (17,)
    assert st.dynamic_banned_tokens() == (0,)


@pytest.mark.parametrize("payload", [b"[]", b"{"])
def test_invalid_schema_rejected_at_acquire(manager, payload):
    raw = constraint(2, payload, activation=0, trigger=())
    with pytest.raises(ValueError):
        grammar_engine(manager, raw)


def test_invalid_committed_token_preserves_gate_and_penalties(manager):
    session = manager.create_session(names("ab"))
    state = SlotState(
        0,
        SamplingParams(repetition_penalty=1.1),
        8,
        grammar_matcher=session,
        control_gate_spec=decode(constraint()).control_gate,
    )
    epoch = session.state_epoch
    with pytest.raises(ValueError, match="constraint"):
        state.record_generated_token(10)
    assert session.state_epoch == epoch and session.peek_forced_token() == A
    assert not state.generated_token_counts and not state.generated_tokens
    assert state.dynamic_banned_tokens() == (11,)
    state.record_generated_token(A)
    assert state.generated_token_counts == {A: 1}
    assert session.peek_forced_token() == B


def test_rollback_across_trigger_bound_body_and_eos(manager):
    session = manager.create_session(
        decode(constraint(trigger=(10, 12), bound=7)).constraint
    )
    assert session.accept_tokens([10, 12, A, B, EOS]) == 5
    assert session.peek_forced_suffix(5) == []
    session.rollback(3)
    assert session.peek_forced_suffix(5) == [A, B, EOS]
    session.rollback(1)
    assert not session.is_constrained() and session.trigger_progress == 1
    assert session.accept_tokens([7, 10, 12, A, 20]) == 4
    assert session.peek_forced_token() == B
    session.rollback(3)
    assert session.bound_fired and session.peek_forced_suffix(2) == [10, 12]
    session.rollback(1)
    assert not session.bound_fired and not session.is_constrained()
    assert session.trigger_progress == 1


def test_ring_timeout_releases_slot_and_close_wakes_waiter(manager):
    st = SlotState(
        0,
        SamplingParams(),
        16,
        grammar_matcher=manager.create_session(names("ab")),
    )
    ring = OverlappedSoMaskRing(2, 4, 1, pin_memory=False, timeout_s=0)
    try:
        buf = ring.arm_verify_overlap(1, [st], [2], 0, 128)
        buf.worker.result(timeout=2)
        assert isinstance(buf.error, TimeoutError)
        assert buf.bitmask_ready_seq.item() == 1
        ptr = buf.pinned_draft_in.data_ptr()
        reused = ring.fill_active_batch(1 + RING_SLOTS, [st], 0, 128)
        assert reused.pinned_draft_in.data_ptr() == ptr and reused.error is None
    finally:
        ring.close()
    ring = OverlappedSoMaskRing(2, 4, 1, pin_memory=False)
    try:
        buf = ring.arm_verify_overlap(1, [st], [2], 0, 128)
        with pytest.raises(RuntimeError):
            ring.arm_verify_overlap(1 + RING_SLOTS, [st], [2], 0, 128)
    finally:
        ring.close()
    assert buf.worker.done() and buf.bitmask_ready_seq.item() == 1


def test_concurrent_cache_separates_payloads_and_failed_compiles(manager):
    def first_token(i):
        with pytest.raises(ValueError):
            manager.create_session(dict(type="invalid", payload="?", digest=b"x" * 16))
        session = manager.create_session(
            names("ab" if i % 2 else "ba", digest=b"x" * 16)
        )
        return session.peek_forced_token()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(first_token, range(12))) == [B, A] * 6
    size = manager.cache_bytes
    assert 0 < size <= manager.cache_limit_bytes
    assert first_token(0) == B and manager.cache_bytes == size


def test_empty_support_does_not_relax_other_rows(manager):
    good = manager.create_session(names("ab"))
    broken = manager.create_session(names())
    batch = manager.fill_batch([good, broken, None, broken])
    assert batch.active.tolist() == [1, 1, 0, 1]
    assert batch.forced.tolist() == [A, -1, -1, -1]
    assert batch.masks[1].eq(0).all() and batch.masks[3].eq(0).all()
    assert batch.masks[2].eq(-1).all()
    assert broken.apply_bitmask(torch.ones(VOCAB_SIZE)).isneginf().all()
    assert good.peek_forced_token() == A
    assert manager.fill_batch([good, None]).forced.tolist() == [A, -1]


def test_restore_bound_trigger_and_gate_from_generated_history(manager):
    engine, st = grammar_engine(manager, constraint(trigger=(10, 12), bound=10))
    st.position = 3
    body = restore(engine, [10, 12, A])
    assert body.grammar_matcher.peek_forced_token() == B
    bound = restore(engine, [7, 7, 10])
    assert bound.dynamic_banned_tokens() == (10,)
    assert bound.grammar_matcher.peek_forced_suffix(3) == [12, A, B]
    pending = restore(engine, [7, 7, 7])
    assert pending.dynamic_banned_tokens() == (11,)
    assert not pending.is_grammar_active()


def test_classify_shard_sparse_and_partial_words():
    masks = torch.tensor(
        [[0, 0, -2], [0, 0, -1], [-2147483648, 1, 1], [-1, -1, -1]], dtype=torch.int32
    )
    out = classify_masks(masks, 65, vocab_begin=31, local_w=37, sparse_cap=3)
    assert out.active.tolist() == [0, 1, 1, 1]
    assert out.popcount.tolist() == [0, 1, 3, 65]
    assert out.forced.tolist() == [-1, 64, -1, -1]
    assert out.sparse_ids.tolist() == [[-1] * 3, [64, -1, -1], [31, 32, 64], [-1] * 3]
    assert out.masks.tolist() == [[0, 0], [0, 2], [3, 2], [-1, 3]]
    with pytest.raises(ValueError):
        classify_masks(masks[:, :2], 65)


def test_batch_mixed_anchor_cache_and_epoch(manager):
    a = manager.create_session(names("ab"))
    b = manager.create_session(names("a", "b"))
    pending = manager.create_session(decode(constraint()).constraint)
    states = [a, b, pending, None]
    out = manager.fill_batch(states, vocab_begin=96, local_w=32, sparse_cap=2)
    assert out.active.tolist() == [1, 1, 0, 0]
    assert out.forced.tolist() == [A, -1, -1, -1]
    assert out.popcount.tolist() == [1, 2, 0, 0]
    assert out.masks.flatten().tolist() == [2, 6, -1, -1]
    assert out.sparse_ids.tolist() == [[A, -1], [A, B], [-1, -1], [-1, -1]]
    out.masks.zero_()
    epoch = a.state_epoch
    assert a.peek_forced_suffix(4) == [A, B, EOS]
    assert a.peek_forced_suffix(1) == [A] and a.state_epoch == epoch
    assert a.accept_token(A) and a.state_epoch > epoch
    assert manager.fill_batch(states).forced.tolist() == [B, -1, -1, -1]
    a.rollback(1)
    assert a.state_epoch > epoch + 1 and a.peek_forced_token() == A
    assert a.accept_token(A)
    a.reset()
    assert a.peek_forced_token() == A
    with pytest.raises(ValueError, match="rollback"):
        a.rollback(1)
    assert a.peek_forced_suffix(3) == [A, B, EOS]
    with pytest.raises(ValueError):
        manager.fill_batch([a, b], row_indices=[0, 0])


def test_non_singleton_peek_never_forks_or_refills(manager):
    class TracedSession(GrammarSession):
        fills = 0
        forks = 0

        def fork(self, *, preview=False):
            self.forks += 1
            return super().fork(preview=preview)

        def _fill_uncached(self, mask, row):
            self.fills += 1
            return super()._fill_uncached(mask, row)

    compiled = manager.prefetch_constraint(names("a", "b"))
    session = TracedSession(compiled.result(timeout=5), manager.vocab)
    assert session.peek_forced_suffix(5) == []
    assert session.peek_forced_token() == -1
    mask = torch.empty((1, 4), dtype=torch.int32)
    assert session.fill_next_token_bitmask(mask)
    assert (
        manager.fill_batch([session]).masks.tolist() == mask.tolist() == [[0, 0, 0, 6]]
    )
    assert session.fills == 1 and session.forks == 0


def test_tail_rejection_and_batch_rollback(manager):
    states = [
        SlotState(
            i,
            SamplingParams(),
            12,
            grammar_matcher=manager.create_session(names("ab")),
        )
        for i in range(3)
    ]
    ring = OverlappedSoMaskRing(9, 4, 3, pin_memory=False)
    try:
        for seq in (1, 2, 3):
            buf = ring.arm_verify_overlap(seq, states, [4, 3, 2], 0, 128)
            buf.pinned_draft_in[:, :3] = torch.tensor(
                [[A, B, EOS], [B, A, B], [A, A, A]]
            )
            buf.draft_ready_seq.fill_(seq)
            buf.worker.result(timeout=3)
            assert buf.error is None
            assert buf.forced_tokens_pin.tolist() == [A, B, EOS, -1, A, -1, -1, A, B]
            assert all(st.grammar_matcher.peek_forced_token() == A for st in states)
    finally:
        ring.close()


def test_shared_grammar_arena_leases_and_generation(manager):
    ref = c.SlotRef(7, 5)
    state = SlotState(
        7,
        SamplingParams(),
        8,
        ref=ref,
        grammar_matcher=manager.create_session(names("ab")),
    )
    owner = SharedGrammarArena.create_owner(4, 2, 128)
    peers = []
    try:
        with pytest.raises(ValueError, match="generation"):
            SharedGrammarArena.attach_follower(
                replace(owner.spec, generation=owner.spec.generation + 1), 1
            )
        for rank in range(1, 4):
            peers.append(SharedGrammarArena.attach_follower(owner.spec, rank))
        for seq, token in enumerate((A, B, EOS), 1):
            batches = [owner.publish(seq, [state])]
            batches.extend(peer.wait(seq, [ref]) for peer in peers)
            assert all(
                b.active.item() and b.forced.item() == token and b.popcount.item() == 1
                for b in batches
            )
            assert [b.masks.item() for b in batches] == [
                0,
                0,
                0,
                1 << (token - 96) if token != EOS else -(1 << 31),
            ]
            with pytest.raises(ValueError, match="lease"):
                owner.publish(seq + 1, [state])
            state.record_generated_token(token)
            for arena in [owner, *peers]:
                arena.release(seq)
        owner.publish(4, [state])
        with pytest.raises(ValueError, match="slot"):
            peers[0].wait(4, [c.SlotRef(7, 6)])
        with pytest.raises(RuntimeError, match="aborted"):
            peers[1].wait(4, [ref])
    finally:
        for peer in peers:
            peer.close()
        owner.close()
    with pytest.raises(OSError):
        SharedGrammarArena.attach_follower(owner.spec, 1)


def test_shared_arena_timeout_stops_publication():
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        with pytest.raises(TimeoutError):
            peer.wait(1, [c.SlotRef(0, 1)], timeout_s=0)
        with pytest.raises(RuntimeError, match="aborted"):
            owner.publish(1, [])
    finally:
        peer.close()
        owner.close()


def test_shared_slot_table_owns_one_committed_matcher(manager):
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        primary, a = grammar_engine(manager, constraint(), arena=owner)
        secondary, b = grammar_engine(manager, constraint(), arena=peer)
        assert a.grammar_matcher is not None and b.grammar_matcher is None
        for seq, token in enumerate([10, A, B], 1):
            a.record_generated_token(token)
            b.record_generated_token(token)
            left = primary.slots.shared_grammar_batch(seq, [a.ref])
            right = secondary.slots.shared_grammar_batch(seq, [b.ref])
            expected = [A, B, EOS][seq - 1]
            assert left.forced.item() == right.forced.item() == expected
            assert left.masks.eq(0).all() and right.masks[0, 1].item() != 0
            owner.release(seq)
            peer.release(seq)
        assert a.grammar_tokens_accepted == 2 and b.grammar_tokens_accepted == 0
    finally:
        peer.close()
        owner.close()


def test_same_grammar_different_prefixes_keep_independent_masks(manager):
    sessions = [manager.create_session(names("ab", "ba")) for _ in range(3)]
    for session, token in zip(sessions, (A, B, A), strict=True):
        assert session.accept_token(token)
    batch = manager.fill_batch(sessions, row_indices=[2, 0, 1], sparse_cap=1)
    assert batch.forced.tolist() == [A, B, B]
    assert batch.sparse_ids.flatten().tolist() == [A, B, B]
    sessions[0].rollback(1)
    assert sessions[0].accept_token(B)
    assert manager.fill_batch(sessions).forced.tolist() == [A, A, B]


@pytest.mark.parametrize("vocab", [1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128])
def test_padding_and_sparse_capacity_do_not_change_shard(vocab):
    words = (vocab + 31) // 32
    masks = torch.full((3, words), -1, dtype=torch.int32)
    masks[1:].zero_()
    masks[1, -1] = -(1 << 31) if vocab % 32 == 0 else 1 << ((vocab - 1) % 32)
    for begin in (0, 1, 31, 32, 63, vocab, vocab + 1):
        for cap in (0, 1, 3):
            out = classify_masks(
                masks, vocab, vocab_begin=begin, local_w=67, sparse_cap=cap
            )
            assert out.popcount.tolist() == [vocab, 1, 0]
            assert out.forced.tolist() == [0 if vocab == 1 else -1, vocab - 1, -1]
            for row, bits in zip(
                out.masks.tolist(), ((1 << vocab) - 1, 1 << (vocab - 1), 0)
            ):
                expected = (bits >> begin) & ((1 << 67) - 1)
                assert [w & 0xFFFFFFFF for w in row] == [
                    (expected >> shift) & 0xFFFFFFFF for shift in (0, 32, 64)
                ]
            if cap:
                assert out.sparse_ids[0].tolist() == (
                    list(range(vocab)) + [-1] * (cap - vocab)
                    if vocab <= cap
                    else [-1] * cap
                )
            else:
                assert out.sparse_ids is None


def test_batch_rejects_overlapping_destinations_and_fractional_rows(manager):
    s = manager.create_session(names("ab"))
    dest = torch.empty(2, dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        manager.fill_batch([s, s], forced=dest, popcount=dest)
    with pytest.raises((TypeError, ValueError)):
        manager.fill_batch([s, s], row_indices=[0, 0.5])


def test_restore_advances_epoch_even_for_empty_replay(manager):
    engine, st = grammar_engine(manager, constraint())
    assert st.grammar_matcher.accept_tokens([10, A]) == 2
    assert st.grammar_matcher.peek_forced_token() == B
    epoch = st.grammar_matcher.state_epoch
    engine.slots.restore(c.RestoreOp(st.ref, 1, 0, 0, 0, 8, 42, 0), engine)
    restored = engine.slots.require(st.ref).grammar_matcher
    assert restored.state_epoch > epoch and restored.peek_forced_token() == -1


def test_shared_arena_prevents_duplicate_rank_and_aborts_on_departure():
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        with pytest.raises(ValueError, match="rank"):
            SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        ref = c.SlotRef(0, 1)
        st = SlotState(0, SamplingParams(), 8, ref=ref)
        owner.publish(1, [st])
        peer.wait(1, [ref])
        owner.release(1)
        peer.release(1)
        peer.close()
        with pytest.raises(RuntimeError, match="aborted"):
            owner.publish(2, [st])
    finally:
        peer.close()
        owner.close()


def test_tail_preview_does_not_mutate_mixed_committed_paths(manager):
    states = [
        SlotState(
            i, SamplingParams(), 8, grammar_matcher=manager.create_session(names(word))
        )
        for i, word in enumerate(("ab", "ba"))
    ]
    ring = OverlappedSoMaskRing(6, 4, 2, pin_memory=False)
    try:
        for seq in (1, 3):
            buf = ring.arm_verify_overlap(seq, states, [3, 3], 0, 128)
            buf.pinned_draft_in[:, :2] = torch.tensor([[A, B], [B, A]])
            buf.draft_ready_seq.fill_(seq)
            buf.worker.result(timeout=5)
            assert buf.error is None
            assert buf.forced_tokens_pin.tolist() == [A, B, EOS, B, A, EOS]
            assert [s.grammar_matcher.peek_forced_token() for s in states] == [A, B]
    finally:
        ring.close()


def test_ring_cancel_publishes_error_and_retires_before_reuse(manager):
    from concurrent.futures import CancelledError

    st = SlotState(
        0,
        SamplingParams(),
        8,
        grammar_matcher=manager.create_session(names("ab")),
    )
    ring = OverlappedSoMaskRing(2, 4, 1, pin_memory=False)
    try:
        buf = ring.arm_verify_overlap(1, [st], [2], 0, 128)
        cancelled = buf.cancelled
        cancelled.set()
        buf.worker.result(timeout=5)
        assert isinstance(buf.error, CancelledError)
        assert buf.bitmask_ready_seq.item() == 1
        reused = ring.arm_verify_overlap(1 + RING_SLOTS, [st], [2], 0, 128)
        cancelled.set()
        reused.pinned_draft_in[0, 0] = A
        reused.draft_ready_seq.fill_(1 + RING_SLOTS)
        reused.worker.result(timeout=5)
        assert reused.error is None and reused.forced_tokens_pin.tolist() == [A, B]
    finally:
        ring.close()


def test_ring_callback_close_wakes_queued_watcher(manager):
    st = SlotState(
        0,
        SamplingParams(),
        8,
        grammar_matcher=manager.create_session(names("ab")),
    )
    ring = OverlappedSoMaskRing(2, 4, 1, pin_memory=False)
    try:
        first = ring.arm_verify_overlap(1, [st], [2], 0, 128)
        second = ring.arm_verify_overlap(2, [st], [2], 0, 128)
        closed = Future()

        def shutdown(_):
            ring.close()
            closed.set_result(True)

        first.worker.add_done_callback(shutdown)
        first.pinned_draft_in[0, 0] = A
        first.draft_ready_seq.fill_(1)
        assert closed.result(timeout=5)
        second.worker.result(timeout=5)
        assert second.cancelled.is_set() and second.bitmask_ready_seq.item() == 2
    finally:
        ring.close()


def test_shared_arena_registration_failure_wakes_owner():
    def reject_registration(address, size):
        raise RuntimeError("registration failed")

    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    try:
        with pytest.raises(RuntimeError, match="registration failed"):
            SharedGrammarArena.attach_follower(
                owner.spec, 1, register=reject_registration
            )
        with pytest.raises(RuntimeError, match="aborted by rank 1"):
            owner.publish(1, [])
    finally:
        owner.close()


def test_native_trigger_preserves_stack_through_preview_rejection_and_rollback():
    vocab = byte_vocab()
    gm = GrammarManager(vocab)
    try:
        marker = vocab.dsml_id
        session = gm.create_session(
            names("ab", prefilled=False, activation=2, trigger_token_ids=(marker,))
        )
        lookalike = "｜DSML｜".encode()
        assert session.accept_tokens(lookalike) == len(lookalike)
        assert not session.is_constrained()
        prefix = [
            marker,
            *b" calls>\n<",
            marker,
            *b' invoke name="ab">\n<',
            marker,
            *b' parameter name="input" string="false">{"x":',
            *(b"[" * 40),
        ]
        assert session.accept_tokens(prefix) == len(prefix)
        cursor = session.device_plan()
        assert cursor is not None and cursor[2].bit_length() > 64
        preview = session.fork(preview=True)
        assert preview.accept_tokens(b"0]") == 2
        assert not preview.accept_token(ord("}"))
        assert session.device_plan() == cursor
        assert session.accept_tokens(b"1]") == 2
        session.rollback(2)
        assert session.device_plan() == cursor
        suffix = [
            *b"2",
            *(b"]" * 40),
            *b"}</",
            marker,
            *b" parameter>\n</",
            marker,
            *b" invoke>\n</",
            marker,
            *b" calls>",
            vocab.eos_id,
        ]
        assert session.accept_tokens(suffix) == len(suffix)
        assert session.is_terminated() and session.device_plan() is None
    finally:
        gm.close()


def test_verify_rejection_does_not_advance_schema_or_other_slot():
    gm = GrammarManager(byte_vocab())
    ring = OverlappedSoMaskRing(6, gm.bitmask_words, 2, pin_memory=False)
    try:
        strict = gm.create_session(
            dict(type="json_schema", payload='{"enum":["ab","ac"]}')
        )
        obj = gm.create_session(dict(type="json_object"))
        assert strict.accept_tokens(b'"a') == 2 and obj.accept_token(ord("{"))
        sessions = [strict, obj]
        states = [
            SlotState(i, SamplingParams(), 8, grammar_matcher=session)
            for i, session in enumerate(sessions)
        ]
        committed = gm.fill_batch(sessions).masks
        for seq, candidate in ((1, b'd"'), (3, b'c"')):
            buf = ring.arm_verify_overlap(seq, states, [3, 3], 0, gm.vocab_size)
            buf.pinned_draft_in[0, :2] = torch.tensor(list(candidate))
            buf.pinned_draft_in[1, :2] = torch.tensor([ord("}"), gm.vocab.eos_id])
            buf.draft_ready_seq.fill_(seq)
            buf.worker.result(timeout=5)
            assert buf.error is None
            assert buf.row_mask_pin.tolist() == [1, seq == 3, seq == 3, 1, 1, 0]
            assert buf.forced_tokens_pin[4].item() == gm.vocab.eos_id
            assert torch.equal(gm.fill_batch(sessions).masks, committed)
        assert strict.accept_tokens(b'b"') == 2 and strict.accept_token(gm.vocab.eos_id)
    finally:
        ring.close()
        gm.close()


def test_dense_string_commits_preserve_stack_and_bounded_rollback():
    gm = GrammarManager(byte_vocab(), max_rollback_tokens=8)
    try:
        session = gm.create_session({"type": "json_object"})
        prefix = b'{"items":[{"s":"'
        assert session.accept_tokens(prefix) == len(prefix)
        assert session.accept_tokens(b"x" * 2048) == 2048
        epoch = session.state_epoch
        preview = session.fork(preview=True)
        assert preview.accept_tokens(b'"}]}') == 4
        assert preview.peek_forced_token() == gm.vocab.eos_id
        assert session.state_epoch == epoch
        assert not session.accept_token(ord("\n"))
        assert session.accept_tokens(b'ab"}]}') == 6
        session.rollback(8)
        assert session.accept_tokens(b'\\n"}]}') == 6
        assert session.accept_token(gm.vocab.eos_id)
        assert session.is_terminated()
    finally:
        gm.close()


def test_declared_fallback_is_shared_by_warmup_and_binding_only_when_requested():
    gm = GrammarManager(byte_vocab())
    try:
        spec = decode(
            constraint(2, b"{invalid", activation=0, trigger=(), fallback=1)
        ).constraint
        compiled, _ = gm.prefetch_constraint_warm_status(spec).result(timeout=5)
        session = gm.create_session(spec)
        assert session.accept_token(ord("{"))
        assert gm.prefetch_constraint(spec).result(timeout=5) is compiled
        with pytest.raises(ValueError):
            gm.create_session(dict(spec, fallback=None))
        other = decode(
            constraint(
                2, b"{invalid", activation=0, trigger=(), fallback=2,
                backup=b'{"type":"string"}',
            )
        ).constraint
        assert gm.create_session(other).accept_token(ord('"'))
    finally:
        gm.close()


def test_cached_plan_requires_admission_before_binding(manager):
    spec = names("ab")
    plan = manager.prefetch_constraint(spec).result(5)
    slot = SlotState(0, SamplingParams(), 8, constraint=spec)
    with pytest.raises(ValueError, match="no active admission lease"):
        manager.bind_admitted(slot, follower=False)
    assert slot.grammar_matcher is None

    manager.prefetch_constraint_warm_status(spec).result(5)
    assert manager.bind_admitted(slot, follower=False) == manager.plan_digest(plan)
    assert slot.grammar_matcher.peek_forced_suffix(3) == [A, B, EOS]


def test_warmed_matcher_uses_the_destinations_token_order_and_private_cursor():
    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab

    original = byte_vocab()
    reordered = list(original.decoded_tokens)
    a, b = ord("a"), ord("b")
    reordered[a], reordered[b] = reordered[b], reordered[a]
    other = Vocab(reordered, eos_id=original.eos_id, dsml_id=original.dsml_id)
    for vocab, allowed, rejected in [(original, a, b), (other, b, a)]:
        gm = GrammarManager(vocab)
        try:
            gm.warmup(warm_xgrammar=True)
            gm.finish_warmup()
            spec = dict(type="regex", payload="a[0-9]")
            left = gm.create_session(spec)
            right = gm.create_session(spec)
            assert left.accept_token(allowed)
            assert not right.accept_token(rejected)
            assert right.accept_token(allowed)
            assert left.accept_token(ord("1"))
            assert right.accept_token(ord("2"))
        finally:
            gm.close()


def test_compiled_grammars_resume_in_a_cold_process_without_compilation():
    import json
    import subprocess
    import sys

    from vllm.keel.runtime.grammar_codec import export_program

    recursive = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#"}},
        },
        "required": ["text"],
        "additionalProperties": False,
    }
    tool = {"name": "tree", "custom": False, "schema": recursive}
    policy = dict(tools=[tool], prefilled=True, parallel=False)
    dsml = dict(type="deepseek_v41_tools", payload=json.dumps(policy))
    invalid = dict(dsml, payload='{"tools":[]}', fallback=dict(type="json_object"))
    host = dict(type="json_schema", payload=json.dumps(recursive))
    vocab = byte_vocab()
    cases = [
        (dict(type="json_object"), b'{"', b'k":1}', "plan"),
        (invalid, b'{"', b'k":1}', "plan"),
        (host, b'{"text":"a', b'","children":[{"text":"b"}]}', "host"),
        (dict(type="regex", payload="a[0-9]+"), b"a1", b"23", "xgrammar"),
        (names("tree"), [60, vocab.dsml_id], b' invoke name="tree">\n', "plan"),
        (dsml, [60, vocab.dsml_id], b' invoke name="tree">\n', "host"),
    ]
    messages = []
    gm = GrammarManager(vocab)
    try:
        for spec, prefix, suffix, kind in cases:
            cursor = gm.create_session(spec)
            assert cursor.accept_tokens(prefix) == len(prefix)
            program = export_program(cursor)
            assert program["identity"]["kind"] == kind
            before = cursor.export_portable(list(prefix))
            assert cursor.accept_tokens(suffix) == len(suffix)
            after = cursor.export_portable([*prefix, *suffix])
            messages.append([before, program, list(suffix), after["cursor"]])
    finally:
        gm.close()

    # The interpreter owns fresh vocabulary and native matcher handles.
    child = """
import json, sys
from tests.keel.helpers.constraints import byte_vocab
from vllm.keel.models.deepseek_v41.schema_plan import SchemaProgram
from vllm.keel.runtime.grammar import GrammarManager, GrammarSession

manager = GrammarManager(byte_vocab())
try:
    for before, program, suffix, expected in json.load(sys.stdin):
        a = GrammarSession.import_portable(manager, before, program=program)
        b = GrammarSession.import_portable(manager, before, program=program)
        assert not manager.has_cached_constraint(before["spec"])
        assert a.accept_tokens(suffix) == len(suffix)
        assert a.export_portable(before["history"] + suffix)["cursor"] == expected
        assert b.export_portable(before["history"])["cursor"] == before["cursor"]
finally:
    manager.close()
"""
    subprocess.run(
        [sys.executable, "-c", child],
        input=json.dumps(messages).encode(),
        check=True,
        timeout=45,
    )


def test_compiled_plan_rejects_incompatible_identity_and_bad_transition():
    import base64

    from vllm.keel.runtime import portable
    from vllm.keel.runtime.grammar_codec import export_program, import_program

    spec = names("ab")
    owner = NameManager()
    try:
        record = export_program(owner.create_session(spec))
        body = dict(record)
        body.pop("digest")
        body.pop("version")
        with pytest.raises(ValueError, match="incompatible"):
            import_program(owner, record, names("different"))
        other = GrammarManager(byte_vocab())
        try:
            with pytest.raises(ValueError, match="incompatible"):
                import_program(other, record, spec)
        finally:
            other.close()
        for key in ("vocab", "implementation", "codec"):
            bad = dict(body["identity"], **{key: "0" * 64})
            with pytest.raises(ValueError, match="incompatible"):
                import_program(owner, portable.seal(dict(body, identity=bad)), spec)
        payload = body["payload"].copy()
        edges = base64.b64decode(payload["targets"])
        payload["targets"] = base64.b64encode(pack("<i", 12345) + edges[4:]).decode()
        with pytest.raises(ValueError, match="index out of bounds"):
            import_program(owner, portable.seal(dict(body, payload=payload)), spec)
    finally:
        owner.close()


def test_program_transfer_binds_token_bytes_and_checks_bitmap_and_host_indices():
    import base64
    import json

    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab
    from vllm.keel.runtime import portable
    from vllm.keel.runtime.grammar_codec import export_program, import_program

    vocab = byte_vocab()
    swapped = list(vocab.decoded_tokens)
    swapped[65], swapped[66] = swapped[66], swapped[65]
    changed = Vocab(
        swapped,
        eos_id=vocab.eos_id,
        dsml_id=vocab.dsml_id,
        think_start_id=vocab.think_start_id,
        think_end_id=vocab.think_end_id,
    )
    owner, peer = GrammarManager(vocab), GrammarManager(changed)
    try:
        spec = dict(
            type="json_schema",
            payload=json.dumps(
                {
                    "properties": {
                        "left": {"type": "string"},
                        "right": {"type": "integer"},
                    },
                    "required": ["left", "right"],
                    "additionalProperties": False,
                }
            ),
        )
        cursor = owner.create_session(spec)
        record = export_program(cursor)
        with pytest.raises(ValueError, match="incompatible"):
            import_program(peer, record, spec)
        plan, _ = import_program(owner, record, spec)
        restored = GrammarSession(plan, vocab)
        prefix = b'{"right":2,"'
        assert restored.accept_tokens(prefix) == len(prefix)
        assert not restored.accept_token(ord("r"))
        assert restored.accept_token(ord("l"))
        bitmap = record["payload"]["bitmap"]
        words = base64.b64decode(bitmap["g_words"])
        bitmap["g_words"] = base64.b64encode(pack("<i", -1) + words[4:]).decode()
        record.pop("digest")
        with pytest.raises(ValueError, match="index out of bounds"):
            import_program(owner, portable.seal(record), spec)

        spec = dict(
            type="json_schema",
            payload='{"properties":{"next":{"$ref":"#"}},"additionalProperties":false}',
        )
        record = export_program(owner.create_session(spec))
        assert record["identity"]["kind"] == "host"
        record["payload"][2][1] = 1 << 30
        record.pop("digest")
        with pytest.raises(ValueError, match="malformed compiled grammar"):
            import_program(owner, portable.seal(record), spec)
    finally:
        owner.close()
        peer.close()


def test_rejected_binding_votes_leave_other_slots_and_retries_usable():
    owner = SharedGrammarArena.create_owner(2, 2, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        with ThreadPoolExecutor(1) as pool:

            def vote(ticket, ref, left, right):
                other = pool.submit(peer.agree_binding, ticket, ref, right)
                return owner.agree_binding(ticket, ref, left), other.result(5)

            for ticket, signatures in enumerate(
                [(None, b"a"), (None, None), (b"a", b"b"), (b"host", b"a")], 1
            ):
                assert vote(ticket, c.SlotRef(0, ticket), *signatures) == (False, False)
                healthy = vote(ticket, c.SlotRef(1, ticket), b"host", b"host")
                assert healthy == (True, True)
            assert vote(5, c.SlotRef(0, 5), b"b", b"b") == (True, True)
    finally:
        peer.close()
        owner.close()


def test_retiring_a_shared_tool_compiler_preserves_live_waiters():
    import gc
    import os
    import signal
    import time
    import weakref

    from vllm.keel.models.deepseek_v41.tool_compiler import _compiler

    vocab = byte_vocab()
    retiring = GrammarManager(vocab)
    live = GrammarManager(vocab)
    try:
        retiring.prefetch_constraint(names("initial")).result(5)
        helper = _compiler(vocab)
        worker = helper.process
        worker.send_signal(signal.SIGSTOP)
        deadline = time.monotonic() + 2
        while not os.waitid(os.P_PID, worker.pid, os.WSTOPPED | os.WNOHANG):
            assert time.monotonic() < deadline
            os.sched_yield()
        spec = names("alpha")
        cancelled = live.prefetch_constraint_warm_status(spec)
        survivor = live.prefetch_constraint_warm_status(spec)
        assert cancelled.cancel()
        deadline = time.monotonic() + 2
        while not helper.lock.locked():
            assert time.monotonic() < deadline
            os.sched_yield()

        retiring.close()
        assert worker.poll() is None
        replacement = live.prefetch_constraint_warm_status(names("beta"))
        worker.send_signal(signal.SIGCONT)
        survivor.result(5)
        replacement.result(5)
        assert cancelled.cancelled()
        assert worker.wait(timeout=5) == -signal.SIGKILL
        retired = weakref.ref(helper)
        del helper
        gc.collect()
        assert retired() is None

        active = _compiler(vocab).process
        retiring.close()
        assert active.poll() is None

        for name in ("alpha", "beta"):
            session = live.create_session(names(name))
            prefix = [ord("<"), vocab.dsml_id, *b' invoke name="']
            assert session.accept_tokens(prefix) == len(prefix)
            assert session.peek_forced_token() == ord(name[0])
    finally:
        retiring.close()
        live.close()


@pytest.mark.parametrize("live_peer", [False, True])
@pytest.mark.parametrize("follower", [False, True])
def test_closed_manager_cannot_start_or_retire_a_peers_compiler(live_peer, follower):
    import json
    from threading import Barrier, Event

    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab
    from vllm.keel.models.deepseek_v41.tool_compiler import (
        _compiler,
        close_compiler,
        compile_declaration,
    )

    class LocalVocab(Vocab):
        pass

    validating = Barrier(2, timeout=5)
    resume = Event()

    class PausedDeclaration(dict):
        def values(self):
            validating.wait()
            assert resume.wait(5)
            return super().values()

        def __reduce__(self):
            return dict, (dict(self),)

    def compile_payload(vocab, kind, payload, *, plan_only):
        declaration = json.loads(payload)
        if declaration["tools"][0]["name"] == "late":
            declaration = PausedDeclaration(declaration)
        return compile_declaration(vocab, declaration, plan_only=plan_only)

    GrammarBackend(compile_payload=compile_payload, close=close_compiler).register(
        LocalVocab
    )
    vocab = LocalVocab(byte_vocab().decoded_tokens, dsml_id=258, eos_id=259)
    retiring = GrammarManager(vocab)
    peer = GrammarManager(vocab)
    try:
        submit = (
            retiring.prefetch_device_plan if follower else retiring.prefetch_constraint
        )
        pending = submit(names("late"))
        validating.wait()
        if live_peer:
            peer.prefetch_constraint(names("live")).result(5)
        active = _compiler(vocab).process
        retiring.close()
        resume.set()
        with pytest.raises(RuntimeError, match="grammar manager closed"):
            pending.result(5)
        assert _compiler(vocab).process is active
        if live_peer:
            assert active.poll() is None
        assert peer.create_session(names("ready")).accept_token(ord("<"))
    finally:
        resume.set()
        retiring.close()
        peer.close()
        close_compiler(vocab)


def test_replay_overload_still_coalesces_and_recovers():
    from threading import Event

    from vllm.keel.runtime.constraint_plan import Vocab
    from vllm.keel.runtime.json_plan import compile_json_object

    class LocalVocab(Vocab):
        pass

    release = Event()

    def compile_payload(vocab, kind, payload, *, plan_only):
        assert release.wait(5)
        return compile_json_object(vocab)

    GrammarBackend(compile_payload=compile_payload).register(LocalVocab)
    gm = GrammarManager(LocalVocab([b"{", b"}", b"end"], eos_id=2), cache_capacity=1)
    try:
        spec = {"type": "local_object"}
        first = gm.prefetch_constraint_warm_status(spec)
        second = gm.prefetch_constraint_warm_status(spec, [0])
        duplicate = gm.prefetch_constraint_warm_status(spec)
        overflow = gm.prefetch_constraint_warm_status(spec, [0, 1])
        assert overflow.done()
        with pytest.raises(RuntimeError, match="queue full"):
            overflow.result()
        assert first.cancel()
        release.set()
        program = duplicate.result(5)[0]
        assert second.result(5)[0] is program
        assert gm.prefetch_constraint_warm_status(spec, [0, 1]).result(5)[0] is program
        assert gm.create_session(spec).accept_tokens([0, 1, 2]) == 3
    finally:
        release.set()
        gm.close()


def test_binding_disagreement_aborts_before_mask_publication():
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        with ThreadPoolExecutor(1) as pool:
            ready = pool.submit(peer.check_decision, 1, "bindings", (1, 2))
            owner.check_decision(1, "bindings", (1, 2))
            ready.result(5)
            mismatch = pool.submit(peer.check_decision, 2, "bindings", (1, 3))
            with pytest.raises(RuntimeError, match="TP decision failed"):
                owner.check_decision(2, "bindings", (1, 2))
            with pytest.raises(RuntimeError, match="aborted|TP decision failed"):
                mismatch.result(5)
            with pytest.raises(RuntimeError, match="aborted"):
                peer.wait(1, [])
    finally:
        peer.close()
        owner.close()


def test_evicted_fallback_releases_failed_schema_while_json_plan_stays_live():
    import gc
    import weakref

    class Payload(str):
        pass

    gm = GrammarManager(byte_vocab(), cache_capacity=1, compile_workers=1)
    try:
        primary = {"type": "json_object"}
        schema = Payload("{invalid")
        ref = weakref.ref(schema)
        session = gm.create_session(
            {"type": "json_schema", "payload": schema, "fallback": primary}
        )
        assert session._used_fallback
        del session, schema
        other = gm.create_session(primary)
        assert not other._used_fallback
        gc.collect()
        assert ref() is None
        assert other.accept_token(ord("{"))
    finally:
        gm.close()


def test_custom_constraint_descriptor_and_standard_fallback():
    assert TOOLS_CAPABILITY == (
        "custom:1:cd89d6194ae11bd3a65d9457494ef9393b69793b26a89da20d050eb938f5a1f7:524288"
    )
    raw = constraint(fallback=1)
    assert decode(raw).constraint["fallback"] == dict(type="json_object", payload="")
    assert decode(constraint(activation=1, trigger=())).constraint["activation"] == 1
    for field in (0, 4, 8):
        forged = bytearray(raw)
        forged[32 + 4 + field] ^= 1
        with pytest.raises(ValueError):
            decode(bytes(forged))
    plain = Registry([*GENERATION, CONSTRAINT])
    ext = extension(plain, "generation", "std.constraint", raw)
    with pytest.raises(ValueError, match="unregistered"):
        policy(replace(SPEC, ext=ext), plain, VOCAB_SIZE, CAPS)
