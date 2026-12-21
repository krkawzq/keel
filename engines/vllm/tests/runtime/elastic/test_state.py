# SPDX-License-Identifier: Apache-2.0
"""CPU cut contracts, including real TP control sockets and mapped rank payloads."""

import json
import os
from concurrent.futures import Future
from dataclasses import asdict, replace

import pytest

from tests.keel.helpers.constraints import NameManager, byte_vocab, names
from tests.keel.helpers.coordinator import (
    NONCE,
    REF,
    RW,
    SPEC,
    acquire,
    batch,
    member,
    plan,
)
from tests.keel.helpers.elastic import (
    TARGET,
    ConstrainedDummy,
    _next,
    _policy,
)
from tests.keel.helpers.elastic import (
    dsv as dsv,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.dummy import DummyEngineConfig, DummyModelEngine
from vllm.keel.runtime.engine_base import ExtCallError
from vllm.keel.runtime.grammar import GrammarManager, GrammarSession
from vllm.keel.runtime.portable import digest
from vllm.keel.runtime.tp_worker import TpEngineProxy


@pytest.fixture
def manager():
    gm = GrammarManager(byte_vocab())
    yield gm
    gm.close()


def _roundtrip(gm, session, tokens):
    assert session.accept_tokens(tokens) == len(tokens)
    record = json.loads(json.dumps(session.export_portable(tokens)))
    restored = GrammarSession.import_portable(gm, record)
    assert restored is not session
    assert restored.export_portable(tokens) == record
    return restored, record


@pytest.mark.parametrize("kind,payload,prefix", [
    ("json_schema", '{"type":"object"}', b'{"a":'),
    ("regex", "abc", b"ab"),
    ("grammar", 'root ::= "abc"', b"ab"),
])
def test_mask_and_rollback_at_activation(manager, kind, payload, prefix):
    session = manager.create_session(dict(type=kind, payload=payload))
    restored, record = _roundtrip(manager, session, list(prefix))
    assert record["activation_gen_idx"] == 0
    assert record["accepted"] == len(prefix)
    restored.rollback(1)
    assert restored.accept_token(prefix[-1])
    assert restored.peek_forced_token() == session.peek_forced_token()
    record["cursor"]["mask_digest"] = "0" * 64
    record.pop("digest")
    record["digest"] = digest(record)
    with pytest.raises(ValueError, match="cursor"):
        GrammarSession.import_portable(manager, record)


def test_partial_kmp_then_tool_plan():
    gm = NameManager()
    try:
        spec = names("ab", activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                     trigger_token_ids=[10, 10, 11])
        partial, record = _roundtrip(gm, gm.create_session(spec), [10, 10, 10])
        assert not record["activated"]
        assert partial.trigger_progress == 2
        assert partial.accept_tokens([11, 97]) == 2
        record = partial.export_portable([10, 10, 10, 11, 97])
        assert record["activation_gen_idx"] == 4
        ready = GrammarSession.import_portable(gm, record)
        assert ready.device_plan() is not None
        assert ready.peek_forced_token() == 98
        assert ready.accept_token(98)
        assert ready.export_portable([10, 10, 10, 11, 97, 98])["cursor"]["can_finish"]
    finally:
        gm.close()


def test_reasoning_boundary_and_async_mask_fence(manager):
    spec = dict(type="regex", payload="ab",
                activation=sc.CONSTRAINT_ACTIVATION_AFTER_REASONING)
    session = manager.create_session(spec, in_thinking=True, thinking_end_token_id=257)
    assert session.accept_tokens([97, 257, 97]) == 3
    job = manager.submit_prepare_mask(session, session.state_epoch)
    manager.fence_masks()
    assert job.done()
    record = session.export_portable([97, 257, 97])
    assert (record["activation_gen_idx"], record["accepted"]) == (2, 1)
    assert GrammarSession.import_portable(manager, record).peek_forced_token() == 98


def test_bound_trigger_and_terminated_cursor_survive_rollback():
    gm = NameManager()
    try:
        spec = names("a", activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                     trigger_token_ids=[10, 11], bound_token_id=9)
        forced, checkpoint = _roundtrip(gm, gm.create_session(spec), [9, 10])
        assert checkpoint["activation_gen_idx"] == 1
        assert forced.bound_fired and forced.peek_forced_token() == 11
        assert forced.accept_tokens([11, 97, gm.vocab.eos_id]) == 3
        end = forced.export_portable([9, 10, 11, 97, gm.vocab.eos_id])
        restored = GrammarSession.import_portable(gm, end)
        assert restored.is_terminated() and not end["cursor"]["active"]
        restored.rollback(1)
        assert restored.peek_forced_token() == gm.vocab.eos_id
    finally:
        gm.close()


def test_fallback_identity_and_mask_fence(manager):
    spec = dict(type="json_schema", payload="{", fallback=dict(type="json_object"))
    session = manager.create_session(spec)
    record = session.export_portable([])
    assert record["identity"]["fallback"]
    restored = GrammarSession.import_portable(manager, record)
    epoch = restored.state_epoch
    restored.pause_masks(True)
    assert not manager.submit_prepare_mask(restored, epoch).result()
    restored.pause_masks(False)
    assert not restored.prepare_next_mask(epoch, generation=0)
    assert manager.submit_prepare_mask(restored, epoch).result()
    assert restored.export_portable([]) == record


def test_terminal_compile_failure_wins_over_warm_cache(manager):
    spec = dict(type="json_object")
    pending = Future()
    checkpoint = manager.export_compile(spec, pending)
    assert checkpoint["compile_status"] == "pending"
    with pytest.raises(ValueError, match="not a grammar cursor"):
        GrammarSession.import_portable(manager, checkpoint)
    assert manager.import_compile(checkpoint).result() is not None
    pending.set_exception(ValueError("bad schema"))
    error = manager.export_compile(spec, pending)
    with pytest.raises(ValueError, match="bad schema"):
        GrammarSession.import_portable(manager, error)


@pytest.mark.parametrize("g", [0, 1, 2])
def test_inactive_slot_has_one_pending_input_and_no_double_replay(g):
    source, dst = ConstrainedDummy(), ConstrainedDummy()
    try:
        source.select(plan(source.offer(NONCE)))
        target = plan(dst.offer(NONCE))
        target["extensions"].reverse()
        dst.select(target)
        spec = _policy(source.registry)
        first = batch(replace(member(), flags=0), tokens=[8])
        source.run_batch(c.StepSubmit(1, [acquire(spec=spec)], first))
        meta = dict(history=[8, 9], owner_epoch=5)
        for i in range(g):
            out = _next(source, REF, i + 2)
            meta["history"].extend(out.tokens)
            score = out.scores[-1]
            meta["score"] = dict(
                chosen_logprob=score.chosen_logprob, top_scores=score.top_scores
            )
        if g:
            with pytest.raises(ValueError, match="pending score"):
                source.freeze_slot(REF, dict(meta, score=dict(meta["score"], top_scores=[])))
        receipt = source.freeze_slot(REF, meta)
        assert receipt["C"] == 1 + g
        assert receipt["pending"] == (meta["history"][-1] if g else None)
        assert _next(source, REF, 6).status == p.MemberStatus.SKIPPED
        data = source.export_slot_state(REF, meta)
        manifest = dict(digest=receipt["digest"], role="generate", stream_id=2)
        with pytest.raises(ValueError):
            dst.import_slot_inactive(TARGET, manifest, dict(data, C=0))
        assert len(dst.slots) == 0
        dst.import_slot_inactive(TARGET, manifest, data)
        restored = dst.slots.require(TARGET)
        assert restored.staged_inactive and restored.restore_epoch == 1
        assert _next(dst, TARGET, 1).status == p.MemberStatus.SKIPPED
        with pytest.raises(ValueError):
            dst.activate_slot(TARGET, 5)
        dst.activate_slot(TARGET, 6)
        source.thaw_slot(REF)
        original = source.slots.require(REF)
        assert original.owner_epoch == 5 and original.restore_epoch == 0
        assert restored.owner_epoch == 6 and restored.restore_epoch == 1
        assert restored.sampling == original.sampling
        assert restored.generated_token_counts == original.generated_token_counts
        assert restored.control_gate_state == original.control_gate_state == int(g > 0)
        assert restored.in_thinking == (g == 0)
        assert restored.grammar_tokens_accepted == max(0, g - 1)
        assert restored.grammar_matcher is not original.grammar_matcher
        if g:
            assert restored.pending_score == score
        for i in range(g, 4):
            actual = _next(dst, TARGET, i + 2)
            expected = _next(source, REF, i + 7)
            assert actual == replace(expected, slot_ref=TARGET)
            assert restored.pending_score is None
        assert restored.finished and restored.finish_reason == p.FinishReason.STOP
    finally:
        source.manager.close()
        dst.manager.close()


@pytest.mark.parametrize("action,mode,width,chain", [
    (p.StepAction.PREFILL, p.ExecMode.PREFILL, 0, False),
    (p.StepAction.PREFILL, p.ExecMode.CHUNKED_PREFILL, 0, False),
    (p.StepAction.DECODE, p.ExecMode.DECODE, 0, True),
    (p.StepAction.DECODE, p.ExecMode.DECODE, 1, False),
    (p.StepAction.DRAFT, p.ExecMode.SPEC_DRAFT, 1, False),
    (p.StepAction.VERIFY, p.ExecMode.SPEC_VERIFY, 1, True),
])
def test_step_cannot_consume_a_cut_before_commit(action, mode, width, chain):
    engine = DummyModelEngine(DummyEngineConfig(
        state_only=True, elastic_pd=True, forced_tokens=(13, 14)
    ))
    fused = action == p.StepAction.DECODE and width > 0
    engine.select(plan(engine.offer(NONCE), execution=int(fused)))
    prompt = action == p.StepAction.PREFILL
    spec = replace(SPEC, prompt_len=2 if prompt else 1)
    first = replace(member(), flags=0) if prompt else member()
    engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(first)))
    meta = dict(history=[10, 13], owner_epoch=4)
    receipt = engine.freeze_slot(REF, meta)
    data = engine.export_slot_state(REF, meta)
    manifest = dict(stream_id=2, role="generate", digest=receipt["digest"])
    with pytest.raises(ValueError):
        engine.import_slot_inactive(c.SlotRef(1, 2**32), manifest, data)
    engine.import_slot_inactive(TARGET, manifest, data)
    request = dict(version=1, op="activate_slot", slot_ref=asdict(TARGET), owner_epoch=5)
    engine.elastic_phase("check", request)
    with pytest.raises(ValueError, match="transaction phase"):
        engine.elastic_phase("apply", dict(request, owner_epoch=6))
    engine.elastic_phase("apply", request)
    assert engine.slots.require(TARGET).staged_inactive
    engine.elastic_phase("abort", {})
    assert engine.slots.require(TARGET).owner_epoch == 4
    for ticket, ref in enumerate((REF, TARGET), 2):
        m = member(action, ref=ref, pos=1, k=width, producer=int(chain))
        step = batch(m, mode, [] if chain else [13])
        result = engine.run_batch(c.StepSubmit(ticket, [], step)).results[0]
        assert result.status == p.MemberStatus.SKIPPED and not result.tokens
        assert engine.slots.require(ref).position == 1
    engine.elastic_control(request)
    assert not engine.slots.require(TARGET).staged_inactive


def test_tp4_abort_then_retry_same_target_generation():
    proxy = TpEngineProxy(
        "dummy", 4, dict(state_only=True, elastic_pd=True, forced_tokens=[13, 14]),
        use_shm=False, in_process_rank0=True,
    )
    try:
        proxy.select(plan(proxy.offer(NONCE)))
        size = 65536
        fd = create_sealed_memfd("cuts", size)
        try:
            for buf_id in (9, 10):
                proxy.attach_buffer(
                    p.AuxBufferAttach(buf_id, 1, "elastic-state-v1", size, RW),
                    os.dup(fd),
                )
        finally:
            os.close(fd)
        result = proxy.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
        assert result.results[0].tokens == [13]
        meta = dict(history=[10, 13])
        receipts = proxy.freeze_slot(REF, meta)
        grants = [
            dict(buffer_id=9, generation=1, offset=i * 16384, byte_len=16384)
            for i in range(4)
        ]
        short = [*grants[:3], dict(grants[3], byte_len=1)]
        with pytest.raises(ExtCallError):
            proxy.export_slot_state(REF, meta, grants=short)
        aliased = [*grants[:3], dict(grants[0], buffer_id=10)]
        with pytest.raises(ValueError, match="overlapping rank grants"):
            proxy.export_slot_state(REF, meta, grants=aliased)
        exported = proxy.export_slot_state(REF, meta, grants=grants)
        assert len({r["agreement"] for r in exported}) == 1
        states = [
            dict(grant=g, length=e["length"]) for g, e in zip(grants, exported)
        ]
        manifests = [
            dict(stream_id=2, digest=r["digest"], role="generate") for r in receipts
        ]
        bad = [*manifests[:3], dict(manifests[3], digest="broken")]
        with pytest.raises(ExtCallError):
            proxy.import_slot_inactive(TARGET, bad, states)
        for change in (dict(stream_id=3), dict(role="consume")):
            split = [*manifests[:3], dict(manifests[3], **change)]
            with pytest.raises(ValueError, match="TP cut disagreement"):
                proxy.import_slot_inactive(TARGET, split, states)
        assert len(proxy.import_slot_inactive(TARGET, manifests, states)) == 4
        with pytest.raises(ValueError, match="activation fence"):
            proxy.activate_slot(TARGET, 0)
        decode = batch(member(p.StepAction.DECODE, ref=TARGET, pos=1),
                       p.ExecMode.DECODE, [13])
        blocked = proxy.run_batch(c.StepSubmit(2, [], decode))
        assert blocked.results[0].status == p.MemberStatus.SKIPPED
        assert proxy.activate_slot(TARGET, 1) == [dict(owner_epoch=1)] * 4
        assert proxy.run_batch(c.StepSubmit(3, [], decode)).results[0].tokens == [14]
    finally:
        proxy.shutdown(drain=False)


@pytest.mark.parametrize("g", [0, 3])
def test_dsv_cut_rebinds_planes_lookback_and_real_draw_counter(dsv, g):
    ws = dsv.workspace
    prompt = [3, 4, 5, 6, 7]
    history = prompt + [8, 9, 10][:g]
    pos = 3 if not g else len(history) - 1
    ops = [acquire(spec=replace(SPEC, prompt_len=5))]
    for i in (0, 1):
        ops.append(c.MapPagesOp(
            REF, i, i + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [0]
        ))
    dsv.run_batch(c.StepSubmit(1, ops))
    dsv.slots.restore(c.RestoreOp(
        REF, 5, pos, 0, g, 8, SPEC.seed, 2,
        pending_token=history[-1] if g else None, history_tokens=history,
    ), dsv)
    ws.rng_seed[0] = -23
    ws.rng_counter[0] = 17
    ws.update_engram_lookback(0, history[:pos])
    for i, group in enumerate(("early", "late", "draft")):
        ws.advance_swa_range(0, group, i, pos)
    for ring in ws.swa_rings:
        ring[0].fill_(51)
    for layer in ws.c2_layer_ids:
        ws.c2_pending_pos[layer][0] = pos - 1
        ws.c2_pending_latent[layer][0].fill_(2)
        ws.c2_pending_gate[layer][0].fill_(3)
    for cache in ws.mla_latent_caches.values():
        cache[0].fill_(29)
    for cache in ws.index_k_caches.values():
        cache[0].fill_(71)
    meta = dict(history=history, late_from=1, seed_from=2)
    receipt = dsv.freeze_slot(REF, meta)
    data = dsv.export_slot_state(REF, meta)
    mappings = [
        dict(kind=i, region_id=i + 1, region_gen=1, first_page=0,
             write=True, pages=[2 + i]) for i in (0, 1)
    ]
    manifest = dict(role="generate", stream_id=2, digest=receipt["digest"],
                    mappings=mappings)
    broken = dict(data, model=dict(data["model"], ranges=[0, pos + 1] * 3))
    broken.pop("digest")
    broken["digest"] = digest(broken)
    with pytest.raises(ValueError, match="SWA"):
        invalid = dict(manifest, digest=broken["digest"])
        dsv.import_slot_inactive(TARGET, invalid, broken)
    assert dsv.slots.get(1) is None and int(ws.rng_counter[1]) == 0
    # A peer rejects after local apply. The same target must be reusable.
    ws.rng_seed[1] = -77
    ws.draft_confidence_probs[1].fill_(0.5)
    slab = ws.ensure_draft_q_logits(8)
    slab[1].fill_(3)
    for layer in ws.c2_layer_ids:
        ws.c2_pending_gate[layer][1].fill_(31)
    for cache in ws.index_k_caches.values():
        cache[3].fill_(47)
    request = dict(version=1, op="import_slot_inactive", slot_ref=asdict(TARGET),
                   manifests=[manifest], states=[data])
    dsv.elastic_phase("check", request)
    dsv.elastic_phase("apply", request)
    assert dsv.slots.require(TARGET).staged_inactive
    assert not slab[1].any() and (ws.draft_confidence_probs[1] == 1).all()
    dsv.elastic_phase("abort", {})
    assert dsv.slots.get(1) is None and dsv.last_stream == 1
    assert int(ws.rng_seed[1]) == -77 and int(ws.slot_page_counts_idx[1]) == 0
    assert (slab[1] == 3).all() and (ws.draft_confidence_probs[1] == 0.5).all()
    assert all((ws.c2_pending_gate[i][1] == 31).all() for i in ws.c2_layer_ids)
    assert all((cache[3] == 47).all() for cache in ws.index_k_caches.values())
    dsv.import_slot_inactive(TARGET, manifest, data)
    st = dsv.slots.require(TARGET)
    assert st.staged_inactive and st.rng_state == int(ws.rng_counter[1]) == 17
    assert st.sampling.seed == SPEC.seed and int(ws.rng_seed[1]) == -23
    assert ws.engram_lookback[1].tolist() == history[pos - 3:pos]
    assert int(ws.slot_page_table_mla[1, 0]) == 2
    assert int(ws.slot_page_table_idx[1, 0]) == 3
    assert int(ws.last_sampled_tokens[1]) == (10 if g else 0)
    assert ws.export_cut(st)["planes"] == data["model"]["planes"]
    assert ws.export_cut(st)["ranges"] == [0, pos, 1, pos, 2, pos]
    assert not ws.draft_tokens[1].any()
    other = c.SlotRef(2, 1)
    alias = c.MapPagesOp(other, 0, 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [2])
    ops = [replace(acquire(other), stream_id=3), alias]
    denied = dsv.run_batch(c.StepSubmit(2, ops))
    assert denied.op_statuses[-1].status == p.OpStatusKind.FAILED
    assert not dsv.slots.require(other).mappings
    dsv.activate_slot(TARGET, 1)
    assert not st.staged_inactive


def test_profile_switch_preserves_mapping_and_rejects_stale_generation(dsv):
    dsv.prepare()
    profile = dsv.elastic_control(dict(version=1, op="profile"))[0]
    generation = profile["resident_profile"]["mapping_generation"]
    request = dict(version=1, op="reconfigure_profile", profile_generation=0,
                   mapping_generation=generation, role="produce", max_rows=32)
    dsv.elastic_control(dict(request, op="prepare_profile"))
    assert dsv.elastic_control(dict(version=1, op="profile"))[0] == profile
    dsv.elastic_phase("check", request)
    dsv.elastic_phase("apply", request)
    dsv.elastic_phase("abort", {})
    assert dsv.elastic_control(dict(version=1, op="profile"))[0] == profile
    resident = dsv.elastic_control(request)[0]["resident_profile"]
    assert resident["max_rows"] == 32
    assert resident["ready_capabilities"] == ["text_prefill"]
    with pytest.raises(ValueError):
        dsv.elastic_control(request)
    request.update(profile_generation=1, role="consume")
    switched = dsv.elastic_control(request)[0]["resident_profile"]
    assert switched["mapping_generation"] == generation
    assert switched["ready_capabilities"] == ["decode"]


def test_unverified_draft_and_stale_generation_cannot_freeze():
    engine = DummyModelEngine(DummyEngineConfig(state_only=True, elastic_pd=True))
    engine.select(plan(engine.offer(NONCE)))
    out = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    meta = dict(history=[10, *out.results[0].tokens])
    with pytest.raises(LookupError):
        engine.freeze_slot(c.SlotRef(0, 2), meta)
    m = member(p.StepAction.DRAFT, pos=1, k=1)
    draft = batch(m, p.ExecMode.SPEC_DRAFT, meta["history"][-1:])
    result = engine.run_batch(c.StepSubmit(2, [], draft))
    assert result.results[0].status == p.MemberStatus.OK
    with pytest.raises(ValueError, match="draft"):
        engine.freeze_slot(REF, meta)
    assert not engine.slots.require(REF).frozen


def test_fully_consumed_prompt_cannot_activate_without_first_sample():
    engine = DummyModelEngine(DummyEngineConfig(state_only=True, elastic_pd=True))
    engine.select(plan(engine.offer(NONCE)))
    engine.run_batch(c.StepSubmit(1, [acquire()], batch(replace(member(), flags=0))))
    meta = dict(history=[10])
    receipt = engine.freeze_slot(REF, meta)
    assert receipt["P"] == receipt["C"] == 1 and receipt["pending"] is None
    state = engine.export_slot_state(REF, meta)
    manifest = dict(role="generate", stream_id=2, digest=receipt["digest"])
    engine.import_slot_inactive(TARGET, manifest, state)
    with pytest.raises(ValueError, match="first sample"):
        engine.activate_slot(TARGET, 1)
    assert engine.slots.require(TARGET).staged_inactive


def test_protected_replay_import_preserves_r_ahead_of_c():
    engine = DummyModelEngine(DummyEngineConfig(state_only=True, elastic_pd=True))
    engine.select(plan(engine.offer(NONCE)))
    spec = replace(SPEC, prompt_len=4)
    first = replace(member(length=2), flags=0, protected_prefix_end=4)
    engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(first, tokens=[8, 9])))
    meta = dict(history=[8, 9, 10, 11])
    receipt = engine.freeze_slot(REF, meta)
    assert (receipt["C"], receipt["R"], receipt["pending"]) == (2, 4, None)
    state = engine.export_slot_state(REF, meta)
    manifest = dict(role="generate", stream_id=2, digest=receipt["digest"])
    engine.import_slot_inactive(TARGET, manifest, state)
    engine.activate_slot(TARGET, 1)
    assert engine.slots.require(TARGET).protected_r == 4
    tail = replace(member(ref=TARGET, pos=2, length=2), protected_prefix_end=4)
    done = engine.run_batch(c.StepSubmit(2, [], batch(tail, tokens=[10, 11])))
    assert done.results[0].committed_pos == 4 and len(done.results[0].tokens) == 1


def test_excluded_extent_rejects_maps_until_reincluded(dsv):
    dsv.prepare()
    profile = dsv.elastic_control(dict(version=1, op="profile"))[0]
    generation = profile["resident_profile"]["mapping_generation"]
    args = dict(version=1, region_id=1, region_gen=1,
                mapping_generation=generation, begin=2, end=4)
    excluded = dsv.elastic_control(dict(args, op="exclude_extent"))[0]
    page = c.MapPagesOp(REF, 0, 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [2])
    with pytest.raises(ValueError, match="excluded"):
        dsv.validate_ref(page, True)
    with pytest.raises(ValueError, match="stale"):
        dsv.elastic_control(dict(args, op="include_extent"))
    args["mapping_generation"] = excluded["mapping_generation"]
    dsv.elastic_control(dict(args, op="include_extent"))
    assert dsv.validate_ref(page, True).region_id == 1
    resident = dsv.elastic_control(dict(version=1, op="profile"))[0]["resident_profile"]
    assert resident["mapping_generation"] == generation + 2
    assert not resident["ready_capabilities"]
    with pytest.raises(ValueError, match="unprepared"):
        dsv.elastic_control(dict(
            version=1, op="prepare_profile", role="consume", profile_generation=0,
            mapping_generation=resident["mapping_generation"],
        ))


def test_future_empty_swa_anchors_at_protected_replay(dsv):
    ws = dsv.workspace
    history = [3, 4, 5, 6, 7]
    ops = [acquire(spec=replace(SPEC, prompt_len=5))]
    for i in (0, 1):
        ops.append(c.MapPagesOp(
            REF, i, i + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [0]
        ))
    dsv.run_batch(c.StepSubmit(1, ops))
    dsv.slots.restore(c.RestoreOp(
        REF, 5, 2, 5, 0, 8, SPEC.seed, 0, history_tokens=history,
    ), dsv)
    ws.swa_late_valid_begin[0] = ws.swa_late_valid_end[0] = 4
    ws.swa_draft_valid_begin[0] = ws.swa_draft_valid_end[0] = 5
    with pytest.raises(ValueError, match="SWA"):
        dsv.freeze_slot(REF, dict(history=history))
    meta = dict(history=history, late_from=4, seed_from=5)
    dsv.freeze_slot(REF, meta)
    state = dsv.export_slot_state(REF, meta)
    assert state["model"]["ranges"][2:] == [4, 4, 5, 5]
    assert (state["C"], state["R"]) == (2, 5)
