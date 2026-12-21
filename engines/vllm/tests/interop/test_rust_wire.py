# SPDX-License-Identifier: Apache-2.0
"""CPU Step contracts for Rust's externally tagged elastic controls."""

import hashlib
import json
import struct
from dataclasses import asdict, replace

import pytest

from tests.keel.helpers.contracts import extension
from tests.keel.helpers.coordinator import (
    ATT,
    NONCE,
    REF,
    RW,
    SPEC,
    acquire,
    batch,
    member,
    plan,
    session,
)
from tests.keel.helpers.elastic import dsv as dsv
from tests.keel.helpers.frontier import _tiny_cfg
from tests.keel.helpers.rpc import (
    call,
    freeze_request,
    manifest,
    rpc,
    sha,
)
from tests.keel.helpers.rpc import (
    engine as engine,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.graph_precapture import plan_adaptive_widths
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.tp_worker import TpEngineProxy

NAMES = (
    "slot_freeze", "cut_receipt", "resume_manifest", "slot_activate",
    "slot_thaw", "profile_activation",
)


def test_rust_descriptors(engine):
    assert engine.plan["generation"]["exact_resume"]
    for name in NAMES:
        idx = engine.registry.ids["control", "std." + name]
        assert engine.registry.table[idx - 1]["descriptor"] == dict(
            namespace="std", name=name,
            schema_digest=hashlib.sha256(
                f"std.{name}:elastic-json-v1".encode("utf-8")
            ).hexdigest(),
            scope="control", direction="bidirectional", cardinality="singleton",
            required=True, max_bytes=1048576, control_mutating=name != "cut_receipt",
            control_fd_arity=[0, 0],
        )


@pytest.mark.parametrize("sample", [False, True])
def test_frozen_export_abort_retry_activate_and_thaw(engine, sample):
    spec = replace(SPEC, prompt_len=1 if sample else 2)
    score = sample and isinstance(engine, DummyModelEngine)
    if score:
        spec = replace(spec, ext=extension(
            engine.registry, "generation", "std.scores",
            struct.pack("<HBBI", 1, 1, 1, 0),
        ))
    other = c.SlotRef(2, 2)
    ops = [acquire(spec=spec), acquire(other)]
    maps = []
    for kind in sorted(engine.page_kinds):
        ops.append(c.MapPagesOp(
            REF, kind, kind + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [0]
        ))
        maps.append(dict(kind=kind, region=kind + 1, pages=[1]))
    if isinstance(engine, DummyModelEngine):
        step = member() if sample else replace(member(), flags=0)
        result = engine.run_batch(c.StepSubmit(1, ops, batch(step))).results[0]
        retained = result.tokens
    else:
        engine.run_batch(c.StepSubmit(1, ops))
        retained = [12] if sample else []
        engine.slots.restore(c.RestoreOp(
            REF, spec.prompt_len, 1, 0, len(retained), 8, 16, 0,
            pending_token=12 if sample else None, history_tokens=[10] * spec.prompt_len
            + retained,
        ), engine)
    req = freeze_request(spec.prompt_len, retained, score)
    frozen = call(engine, "slot_freeze", freeze_slot=req)["frozen"]
    assert not engine.slots.require(other).frozen
    src = dict(slot=asdict(REF))
    exported = call(engine, "cut_receipt", export_slot_state=src)["exported"]
    assert exported["slot"] == frozen["slot"] == asdict(REF)
    state = exported["state"]
    pending = None
    if sample:
        entry = None
        if score:
            entry = dict(chosen_logprob=0.0, top_scores=[[retained[0], -0.0]])
        pending = dict(token=retained[0], score=entry)
    cut = dict(prompt_len=spec.prompt_len, generated_count=int(sample), kv_cursor=1,
               protected_end=0, pending_sample=pending,
               phase="generation" if sample else "prompt",
               state_digest=sha(bytes(state)))
    receipt = dict(attempt=asdict(ATT), owner_epoch=7, cut=cut,
                   rng_algo=engine.plan["generation"]["rng_algo"], rng_state=0,
                   lookback_includes_pending=False)
    assert frozen["receipt"] == receipt
    m = manifest(engine, receipt, frozen["codec"], state, spec, retained)
    target = dict(slot=dict(slot=1, generation=1), owner_epoch=8)
    body = dict(**target, manifest=m, state=state, maps=maps,
                spec=dict(asdict(spec), ext=list(spec.ext)))
    bad = dict(m, integrity=dict(m["integrity"], section_bytes=[0] * 5))
    with pytest.raises(ValueError, match="digest or length"):
        call(engine, "resume_manifest", import_slot_inactive=dict(body, manifest=bad))
    corrupted = [state[0] ^ 1, *state[1:]]
    with pytest.raises(ValueError, match="checkpoint"):
        call(engine, "resume_manifest",
             import_slot_inactive=dict(body, state=corrupted))
    assert 1 not in engine.slots
    assert call(engine, "resume_manifest", import_slot_inactive=body) == dict(
        applied=target
    )
    with pytest.raises(ValueError, match="epoch"):
        call(engine, "slot_activate", activate_slot=dict(target, owner_epoch=9))
    with pytest.raises(ValueError, match="epoch"):
        call(engine, "slot_thaw", abort_import=dict(target, owner_epoch=7))
    with pytest.raises(ValueError, match="epoch"):
        call(engine, "slot_thaw", thaw_slot=dict(**src, owner_epoch=8))
    release = engine.run_batch(c.StepSubmit(2, [c.ReleaseOp(c.SlotRef(1, 1))]))
    assert release.op_statuses[0].status == p.OpStatusKind.FAILED
    assert call(engine, "slot_thaw", abort_import=target) == dict(applied=target)
    assert 1 not in engine.slots and engine.slots.require(REF).frozen
    source = dict(**src, owner_epoch=7)
    assert call(engine, "slot_thaw", thaw_slot=source) == dict(applied=source)
    assert not engine.slots.require(REF).frozen
    assert engine.slots.require(REF).producer == 0
    with pytest.raises(ValueError, match="journal"):
        call(engine, "slot_freeze", freeze_slot=dict(req, owner_epoch=8))
    target = dict(slot=dict(slot=1, generation=2), owner_epoch=9)
    call(engine, "resume_manifest", import_slot_inactive=dict(body, **target))
    assert call(engine, "slot_activate", activate_slot=target) == dict(applied=target)
    restored = engine.slots.require(c.SlotRef(1, 2))
    assert not restored.staged_inactive and restored.owner_epoch == 9
    assert (restored.position, restored.generated, restored.last_sampled_token) == (
        1, int(sample), req["pending"]
    )
    assert engine.last_stream == other.generation


@pytest.mark.parametrize("import_only", [False, True])
def test_import_checks_ordered_retained_history_and_consumes_pending_once(import_only):
    engine = DummyModelEngine.from_kwargs(
        state_only=True, elastic_pd=True, forced_tokens=[11, 12, 13, 14],
    )
    engine.select(plan(engine.offer(NONCE)))
    spec = SPEC if import_only else replace(SPEC, ext=extension(
        engine.registry, "generation", "std.penalties",
        c.encode_std_penalties(1.1, 0.0, 0.0, 1),
    ))
    retained = engine.run_batch(
        c.StepSubmit(1, [acquire(spec=spec)], batch(member()))
    ).results[0].tokens.copy()
    for pos in (1, 2):
        step = batch(member(p.StepAction.DECODE, pos=pos), p.ExecMode.DECODE,
                     [retained[-1]])
        done = engine.run_batch(c.StepSubmit(pos + 1, [], step))
        retained.extend(done.results[0].tokens)
    assert retained == [11, 12, 13]
    req = dict(freeze_request(1, retained), kv_cursor=3)
    frozen = call(engine, "slot_freeze", freeze_slot=req)["frozen"]
    state = call(engine, "cut_receipt", export_slot_state=dict(slot=asdict(REF)))
    raw = state["exported"]["state"]
    target = c.SlotRef(1, 1)
    owner = dict(slot=asdict(target), owner_epoch=8)
    source = engine
    if import_only:
        engine = DummyModelEngine.from_kwargs(
            state_only=True, elastic_pd=True, forced_tokens=[11, 12, 13, 14],
        )
        selected = plan(engine.offer(NONCE))
        selected["extensions"] = [
            d for d in selected["extensions"]
            if d["name"] not in ("slot_freeze", "elastic_cut")
        ]
        engine.select(selected)
        source.shutdown()

    def restore(tokens):
        m = manifest(engine, frozen["receipt"], frozen["codec"], raw, spec, tokens)
        body = dict(**owner, manifest=m, state=raw, maps=[],
                    spec=dict(asdict(spec), ext=list(spec.ext)))
        call(engine, "resume_manifest", import_slot_inactive=body)

    with pytest.raises(ValueError, match="penalties"):
        restore([12, 11, 13])
    restore(retained)
    call(engine, "slot_activate", activate_slot=owner)
    step = batch(member(p.StepAction.DECODE, ref=target, pos=3), p.ExecMode.DECODE, [13])
    assert engine.run_batch(c.StepSubmit(4, [], step)).results[0].tokens == [14]
    st = engine.slots.require(target)
    if not import_only:
        assert st.prompt_token_ids == {10}
        assert st.generated_tokens == [11, 12, 13, 14]
        assert st.generated_token_counts == {11: 1, 12: 1, 13: 1, 14: 1}
    engine.shutdown()


def test_import_before_first_prompt_row_preserves_empty_fixed_maps(dsv):
    dsv.prepare()
    dsv.run_batch(c.StepSubmit(1, [acquire()]))
    req = dict(freeze_request(SPEC.prompt_len, []), kv_cursor=0)
    frozen = call(dsv, "slot_freeze", freeze_slot=req)["frozen"]
    state = call(dsv, "cut_receipt", export_slot_state=dict(slot=asdict(REF)))
    raw = state["exported"]["state"]
    m = manifest(dsv, frozen["receipt"], frozen["codec"], raw, SPEC, [])
    assert m["memory"]["pages_per_kind"] == 0
    target = dict(slot=dict(slot=1, generation=1), owner_epoch=8)
    maps = [dict(kind=k, region=k + 1, pages=[]) for k in m["memory"]["kinds"]]
    body = dict(
        **target, manifest=m, state=raw, maps=maps,
        spec=dict(asdict(SPEC), ext=list(SPEC.ext)),
    )
    wrong = [dict(maps[0], region=maps[1]["region"]), maps[1]]
    with pytest.raises((KeyError, ValueError)):
        call(dsv, "resume_manifest", import_slot_inactive=dict(body, maps=wrong))
    assert 1 not in dsv.slots
    call(dsv, "resume_manifest", import_slot_inactive=body)
    call(dsv, "slot_activate", activate_slot=target)
    st = dsv.slots.require(c.SlotRef(1, 1))
    assert not st.mappings and st.position == st.generated == 0
    assert st.last_sampled_token is None and not st.staged_inactive
    ops = [
        c.MapPagesOp(st.ref, k, k + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [3])
        for k in m["memory"]["kinds"]
    ]
    done = dsv.run_batch(c.StepSubmit(2, ops))
    assert [op.status for op in done.op_statuses] == [p.OpStatusKind.OK] * len(ops)
    assert st.page_phys_tables == {k: [3] for k in m["memory"]["kinds"]}


def test_incomplete_bindings_cannot_strand_a_frozen_slot():
    engine = DummyModelEngine.from_kwargs(state_only=True, elastic_pd=True)
    selected = plan(engine.offer(NONCE))
    selected["extensions"] = [
        d for d in selected["extensions"] if d["name"] != "slot_thaw"
    ]
    engine.select(selected)
    result = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    req = freeze_request(1, result.results[0].tokens)
    with pytest.raises(ValueError, match="incomplete continuation"):
        call(engine, "slot_freeze", freeze_slot=req)
    assert not engine.slots.require(REF).frozen
    engine.shutdown()


def test_extent_round_trip_invalidates_profile_until_prepared(dsv):
    dsv.prepare()
    initial = call(dsv, "profile_activation", profile={})
    generation = initial["mapping_generation"]
    span = dict(region_id=1, region_gen=1, begin=2, end=4,
                mapping_generation=generation)
    excluded = call(dsv, "profile_activation", exclude_extent=span)
    assert excluded["mapping_generation"] == generation + 1
    with pytest.raises(ValueError, match="stale"):
        call(dsv, "profile_activation", include_extent=span)
    span["mapping_generation"] += 1
    included = call(dsv, "profile_activation", include_extent=span)
    assert included["mapping_generation"] == generation + 2
    with pytest.raises(ValueError, match="unprepared"):
        call(dsv, "profile_activation", profile={})
    dsv.prepare()
    assert call(dsv, "profile_activation", profile={})["mapping_generation"] == (
        generation + 2
    )


@pytest.mark.parametrize("action", ["prepare_profile", "reconfigure_profile"])
@pytest.mark.parametrize("roles", [["consume"], ["produce", "consume"], []])
def test_profile_receipt_requires_exact_resident_role(action, roles):
    class WrongRole(DummyModelEngine):
        def profile_control(self, op, params):
            result = super().profile_control(op, params)
            if op == action:
                result["resident_profile"]["roles"] = roles
            return result

    runner = WrongRole.from_kwargs(state_only=True, elastic_pd=True)
    try:
        runner.select(plan(runner.offer(NONCE)))
        initial = call(runner, "profile_activation", profile={})
        request = dict(role="produce", profile_generation=1, mapping_generation=1, require_graph=False, required_aux_ids=[])
        with pytest.raises(ValueError, match="resident role"):
            call(runner, "profile_activation", **{action: request})
        assert call(runner, "profile_activation", profile={}) == initial
    finally:
        runner.shutdown()


def test_rejected_profile_limits_leave_resident_generation_usable(engine):
    initial = call(engine, "profile_activation", profile={})
    request = dict(
        role="produce",
        profile_generation=initial["profile_generation"],
        mapping_generation=initial["mapping_generation"],
        require_graph=False,
        required_aux_ids=[],
    )
    for limits in (dict(max_rows=0), dict(max_members=True), dict(max_rows=2**32)):
        with pytest.raises(ValueError):
            call(engine, "profile_activation", reconfigure_profile=request | limits)
        assert call(engine, "profile_activation", profile={}) == initial
    request.update(max_rows=1, max_members=1)
    preview = call(engine, "profile_activation", prepare_profile=request)
    assert call(engine, "profile_activation", profile={}) == initial
    assert call(engine, "profile_activation", reconfigure_profile=request) == preview


def test_resident_profile_switch(engine):
    current = call(engine, "profile_activation", profile={})
    mapping = current["mapping_generation"]
    assert mapping > 0 and any(current["replica"])
    for role, cap in (("produce", "text_prefill"), ("consume", "decode")):
        generation = current["profile_generation"]
        request = dict(role=role, profile_generation=generation,
                       mapping_generation=mapping, require_graph=False, required_aux_ids=[])
        current = call(engine, "profile_activation", reconfigure_profile=request)
        assert current["profile_generation"] == generation + 1
        assert current["mapping_generation"] == mapping
        assert current["profile"] == role and cap in current["ready"]
        assert any(current["receipt"]) and current["limits"]["modes"]
        with pytest.raises(ValueError):
            call(engine, "profile_activation", reconfigure_profile=request)


def test_fixed_page_cut_thaws_and_advances_over_the_control_socket():
    with session(DummyModelEngine.from_kwargs(elastic_pd=True)) as m:
        m.select()
        m.bind()
        m.activate()
        mapping = c.MapPagesOp(REF, 0, 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [0])
        m.submit(c.StepSubmit(1, [acquire(), mapping], batch(member())))
        retained = m.pop().results[0].tokens
        req = freeze_request(1, retained)
        frozen = rpc(m, "slot_freeze", "ext_reply", freeze_slot=req)["result"]["frozen"]
        src = dict(slot=asdict(REF))
        exported = rpc(m, "cut_receipt", "ext_reply", export_slot_state=src)
        state = exported["result"]["exported"]["state"]
        assert sha(bytes(state)) == frozen["receipt"]["cut"]["state_digest"]
        parts = json.loads(bytes(state))["model"]["pages"]
        assert len(parts) == 2 and all(len(bytes.fromhex(v)) == 8 for v in parts)
        rpc(m, "slot_thaw", "ext_reply", thaw_slot=dict(src, owner_epoch=7))
        token = retained[0]
        decode = member(p.StepAction.DECODE, pos=1)
        m.submit(c.StepSubmit(2, [], batch(decode, p.ExecMode.DECODE, [token])))
        assert m.pop().results[0].committed_pos == 2


def test_prompt_at_end_stays_runnable_on_unapplied_error():
    with session(DummyModelEngine.from_kwargs(state_only=True, elastic_pd=True)) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire()], batch(replace(member(), flags=0))))
        assert m.pop().results[0].status == p.MemberStatus.OK
        err = rpc(m, "slot_freeze", "error", freeze_slot=freeze_request(1, []))
        assert err["code"] == sc.FAULT_CODE_UNSUPPORTED_FEATURE
        assert err["mutation_status"] == "unapplied"
        assert "AlreadyComplete" in err["detail"]
        assert m.call("health", "health_ok")["ready"]


def test_tp_commit_loss_is_indeterminate_on_control_socket():
    class LostCommit(DummyModelEngine):
        def elastic_phase(self, phase, params):
            value = super().elastic_phase(phase, params)
            if phase == "commit":
                raise ConnectionError("lost commit acknowledgement")
            return value

    options = dict(state_only=True, elastic_pd=True)
    proxy = TpEngineProxy(
        "dummy", 2, options, direct_engine=LostCommit.from_kwargs(tp_size=2, **options),
        in_process_rank0=True, use_shm=False,
    )
    with session(proxy) as m:
        m.select()
        m.bind()
        m.activate()
        err = rpc(m, "profile_activation", "error", reconfigure_profile=dict(
            role="produce", profile_generation=1, mapping_generation=1, require_graph=False, required_aux_ids=[]
        ))
        assert err["mutation_status"] == "indeterminate"
        assert err["code"] == sc.FAULT_CODE_INTERNAL
        assert err["scope"] == "session"
        assert not proxy.health()[0]


def test_tp4_profile_disagreement_rolls_back_all_ranks_before_retry():
    class DivergingRank(DummyModelEngine):
        def profile_control(self, action, params):
            result = super().profile_control(action, params)
            if action == "reconfigure_profile" and params.get("max_rows") == 12:
                result["resident_profile"]["max_rows"] = 11
            return result

    options = dict(state_only=True, elastic_pd=True)
    proxy = TpEngineProxy(
        "dummy", 4, options,
        direct_engine=DivergingRank.from_kwargs(tp_size=4, **options),
        in_process_rank0=True, use_shm=False,
    )
    try:
        proxy.select(plan(proxy.offer(NONCE)))
        initial = call(proxy, "profile_activation", profile={})
        request = dict(role="produce", profile_generation=1, mapping_generation=1, require_graph=False, required_aux_ids=[])
        with pytest.raises(ValueError, match="TP cut disagreement"):
            call(proxy, "profile_activation", reconfigure_profile=dict(request, max_rows=12))
        assert call(proxy, "profile_activation", profile={}) == initial
        result = call(proxy, "profile_activation", reconfigure_profile=request)
        assert result["profile_generation"] == 2
        assert call(proxy, "profile_activation", profile={}) == result
    finally:
        proxy.shutdown(drain=False)


@pytest.mark.parametrize("rows,vision,kv", [(16384, True, 32), (2048, False, 44)])
def test_dual_role_text_envelope(monkeypatch, rows, vision, kv):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS", raising=False)
    runner = DeepSeekV41KeelEngine.from_kwargs(
        config=_tiny_cfg(), max_seqs=3, max_batch_tokens=rows, device="cpu",
        dry_run=True, enable_cuda_graph=True, enable_vision=vision,
        adaptive_spec_widths=[[96, 4], [384, 3], [512, 2]], available_kv_bytes=kv << 30,
    )
    with session(runner) as m:
        m.select()
        m.bind()
        m.activate()
        assert plan_adaptive_widths(runner) == "96:4,384:3,512:2"
        assert runner.private_reserve() >= 4608 << 20
        profile = rpc(m, "profile_activation", "ext_reply", profile={})["result"]
        request = dict(profile_generation=profile["profile_generation"],
                       mapping_generation=profile["mapping_generation"],
                       role="produce", require_graph=False, required_aux_ids=["vision"] if vision else [])
        result = rpc(m, "profile_activation", "ext_reply",
                     reconfigure_profile=request)["result"]
        assert result["limits"]["rows"] == rows
        assert ("vision" in result["ready"]) == vision
        # A dry runner has no graph to certify.
        request.update(role="consume", required_aux_ids=[],
                       profile_generation=result["profile_generation"])
        err = rpc(m, "profile_activation", "error", reconfigure_profile=request)
        assert err["mutation_status"] == "unapplied"
