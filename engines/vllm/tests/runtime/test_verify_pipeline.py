# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for depth-2 pipelines (spec_depth2_draft, prefill_depth2) and host_verify."""

from __future__ import annotations

import hashlib
from collections import deque
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.contract import HOST_VERIFY_SCHEMA_DIGEST
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    PendingStepHandle,
    _DraftRequiresVerifySyncError,
    _SkippedMemberResult,
)
from vllm.keel.models.deepseek_v41.kernel_types import MemberResult
from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers
from vllm.keel.runtime.coordinator import EngineCoordinator
from vllm.keel.runtime.engine_base import AttachedKvPool


def _tiny_cfg() -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        dict(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            max_position_embeddings=256,
            page_tokens=4,
            sliding_window=16,
            compress_ratios=[0, 1, 1],
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            num_draft_layers=1,
            max_spec_tokens=4,
            engram_layer_ids=[],
        )
    )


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


def _open_dry_engine(
    monkeypatch: pytest.MonkeyPatch | None = None,
    *,
    enable_draft: bool = True,
    max_seqs: int = 8,
    max_batch_tokens: int = 128,
    drop_features: set[str] | None = None,
) -> tuple[DeepSeekV41KeelEngine, dict]:
    cfg = _tiny_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=max_seqs,
        max_batch_tokens=max_batch_tokens,
        enable_draft=enable_draft,
        dry_run=True,
        device="cpu",
    )
    eng.load_weights()
    offer = eng.offer(list(range(16)))
    exts = list(offer["extensions"])
    if drop_features:
        exts = [
            d
            for d in exts
            if f"{d['namespace']}.{d['name']}" not in drop_features
        ]
    keys = ("identity", "roles", "generation", "aux", "limits")
    plan = {k: offer[k] for k in keys}
    plan["extensions"] = exts
    for key in ("execution", "cache", "backing", "movement"):
        plan[key] = offer[key + "_options"][0]
    plan["resources"] = dict(
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
        requires_kv_preservation=plan["backing"]["ownership"] == "node_allocation",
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
    return eng, offer


def _acquire_and_prefill(
    eng: DeepSeekV41KeelEngine,
    *,
    ticket: int,
    slot: int,
    prompt: list[int],
    pages: list[int],
    budget: int = 16,
    temperature: float = 0.0,
    eos: int | None = None,
) -> tuple[c.SlotRef, c.StepDone]:
    ref = c.SlotRef(slot, 1)
    spec = c.GenerationSpec(
        len(prompt),
        1234 + slot,
        budget,
        temperature,
        1.0,
        -1,
        eos_token_ids=[eos] if eos is not None else [],
    )
    ops_list = [
        c.AcquireOp(
            ref,
            slot + 1,
            c.AttemptId(slot + 1, 1, 1, 1, 1),
            p.ExecutionRole.GENERATE,
            0,
            spec,
        ),
        *[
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
        ],
    ]
    member = _wire_member(
        slot_ref=ref,
        action=p.StepAction.PREFILL,
        input_source=p.InputSource.TOKENS,
        spec_width=0,
        position=0,
        protected_prefix_end=0,
        flags=p.MEMBER_FLAG_SAMPLE,
        max_output=1,
        tokens_offset=0,
        tokens_len=len(prompt),
    )
    batch = _wire_batch(
        shape=p.StepShape(p.ExecMode.PREFILL, 1, len(prompt), 0, 0, 0),
        verify_width=None,
        physical_row_budget=len(prompt),
        members=[member],
        tokens=list(prompt),
    )
    submit = c.StepSubmit(ticket=ticket, ops=ops_list, step=batch)
    done = eng.run_batch(submit)
    assert done.results[0].status == p.MemberStatus.OK
    return ref, done


def test_offer_advertises_capabilities_and_env_escape_hatches(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", "7")
    eng, offer = _open_dry_engine(enable_draft=True)
    execution = offer["execution_options"][0]
    assert execution["max_host_verify_width"] == 7
    assert execution["speculation"]["split_draft_verify"]["max_width"] == 5
    by_name = {f"{d['namespace']}.{d['name']}": d for d in offer["extensions"]}
    assert "vendor.keel.prefill_depth2" in by_name
    assert "vendor.keel.spec_depth2_draft" in by_name
    assert "vendor.keel.host_verify" in by_name
    assert by_name["vendor.keel.prefill_depth2"]["schema_digest"] == hashlib.sha256(
        b"vendor.keel.prefill_depth2:step:v1"
    ).hexdigest()
    assert by_name["vendor.keel.spec_depth2_draft"]["schema_digest"] == hashlib.sha256(
        b"vendor.keel.spec_depth2_draft:step:v1"
    ).hexdigest()
    assert by_name["vendor.keel.host_verify"]["schema_digest"] == HOST_VERIFY_SCHEMA_DIGEST
    eng.shutdown()

    # Env escape hatches disable each marker independently.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_SPEC_DEPTH2_DRAFT", "false")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_HOST_VERIFY", "off")
    eng_off, offer_off = _open_dry_engine(enable_draft=True)
    names_off = {f"{d['namespace']}.{d['name']}" for d in offer_off["extensions"]}
    assert "vendor.keel.prefill_depth2" not in names_off
    assert "vendor.keel.spec_depth2_draft" not in names_off
    assert "vendor.keel.host_verify" not in names_off
    assert "max_host_verify_width" not in offer_off["execution_options"][0]
    eng_off.shutdown()

    # Without draft layers, only prefill_depth2 is advertised.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_SPEC_DEPTH2_DRAFT")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_HOST_VERIFY")
    eng_nd, offer_nd = _open_dry_engine(enable_draft=False)
    names_nd = {f"{d['namespace']}.{d['name']}" for d in offer_nd["extensions"]}
    assert "vendor.keel.prefill_depth2" in names_nd
    assert "vendor.keel.spec_depth2_draft" not in names_nd
    assert "vendor.keel.host_verify" not in names_nd
    eng_nd.shutdown()


@pytest.mark.parametrize(("host_k", "neural_k"), [(3, 3), (7, 5)])
def test_host_verify_matches_chained_verify_and_supports_mixed_batch(
    monkeypatch, host_k, neural_k
):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", str(max(5, host_k)))
    # Engine A: standard chained SPEC_DRAFT -> SPEC_VERIFY.
    eng_a, _ = _open_dry_engine()
    ref_a, pf_a = _acquire_and_prefill(
        eng_a, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3]
    )
    anchor_a = pf_a.results[0].tokens[0]
    draft_a = eng_a.run_batch(
        c.StepSubmit(
            ticket=2,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, 3, 0, 3, 0),
                verify_width=None,
                physical_row_budget=3,
                members=[
                    _wire_member(
                        slot_ref=ref_a,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=0,
                        max_output=3,
                        chained=c.ChainedInput(ref_a, 1, p.ChainResultKind.LAST_SAMPLED),
                    )
                ],
            ),
        )
    )
    proposals = list(draft_a.results[0].tokens)
    assert len(proposals) == 3
    verify_a = eng_a.run_batch(
        c.StepSubmit(
            ticket=3,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
                verify_width=None,
                physical_row_budget=4,
                members=[
                    _wire_member(
                        slot_ref=ref_a,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.CHAINED,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        chained=c.ChainedInput(ref_a, 2, p.ChainResultKind.DRAFT_PROPOSAL),
                    )
                ],
            ),
        )
    )

    # Engine B: skip SPEC_DRAFT completely and pass the same proposals via host_verify!
    eng_b, _ = _open_dry_engine()
    ref_b, pf_b = _acquire_and_prefill(
        eng_b, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3]
    )
    assert pf_b.results[0].tokens[0] == anchor_a
    verify_b = eng_b.run_batch(
        c.StepSubmit(
            ticket=2,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
                verify_width=None,
                physical_row_budget=4,
                members=[
                    _wire_member(
                        slot_ref=ref_b,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        tokens_offset=0,
                        tokens_len=4,
                    )
                ],
                tokens=[anchor_a, *proposals],
            ),
        )
    )
    ra, rb = verify_a.results[0], verify_b.results[0]
    assert rb.status == p.MemberStatus.OK
    assert rb.tokens == ra.tokens
    assert rb.committed_pos == ra.committed_pos
    assert rb.accepted_proposals == ra.accepted_proposals

    # Mixed batch: slot 0 uses host_verify (TOKENS), slot 1 uses chained neural draft (CHAINED).
    ref_b1, pf_b1 = _acquire_and_prefill(
        eng_b, ticket=3, slot=1, prompt=[9, 10, 11, 12], pages=[4, 5, 6, 7]
    )
    anchor_b0 = rb.tokens[-1]
    pos_b0 = rb.committed_pos
    rows = host_k + neural_k + 2
    eng_b.run_batch(
        c.StepSubmit(
            ticket=4,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, neural_k, 0, neural_k, 0),
                verify_width=None,
                physical_row_budget=neural_k,
                members=[
                    _wire_member(
                        slot_ref=ref_b1,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=neural_k,
                        position=4,
                        protected_prefix_end=0,
                        flags=0,
                        max_output=neural_k,
                        chained=c.ChainedInput(ref_b1, 3, p.ChainResultKind.LAST_SAMPLED),
                    )
                ],
            ),
        )
    )
    mixed = eng_b.run_batch(
        c.StepSubmit(
            ticket=5,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 2, rows, 0, host_k, 0),
                verify_width=neural_k + 1 if host_k != neural_k else None,
                physical_row_budget=rows,
                members=[
                    _wire_member(
                        slot_ref=ref_b,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=host_k,
                        position=pos_b0,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=host_k + 1,
                        tokens_offset=0,
                        tokens_len=host_k + 1,
                    ),
                    _wire_member(
                        slot_ref=ref_b1,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.CHAINED,
                        spec_width=neural_k,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=neural_k + 1,
                        chained=c.ChainedInput(ref_b1, 4, p.ChainResultKind.DRAFT_PROPOSAL),
                    ),
                ],
                tokens=[anchor_b0, *range(1, host_k + 1)],
            ),
        )
    )
    assert [r.status for r in mixed.results] == [p.MemberStatus.OK, p.MemberStatus.OK]
    assert mixed.results[0].committed_pos > pos_b0
    assert mixed.results[1].committed_pos > 4
    eng_a.shutdown()
    eng_b.shutdown()


def test_host_verify_validation_rejects_unnegotiated_or_bad_anchor():
    # Without negotiated vendor.keel.host_verify, unchained Verify faults cleanly.
    eng_no, _ = _open_dry_engine(drop_features={"vendor.keel.host_verify"})
    ref, pf = _acquire_and_prefill(
        eng_no, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3]
    )
    anchor = pf.results[0].tokens[0]
    done = eng_no.run_batch(
        c.StepSubmit(
            ticket=2,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
                verify_width=None,
                physical_row_budget=4,
                members=[
                    _wire_member(
                        slot_ref=ref,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        tokens_offset=0,
                        tokens_len=4,
                    )
                ],
                tokens=[anchor, 1, 2, 3],
            ),
        )
    )
    assert done.results[0].status == p.MemberStatus.FAULT
    eng_no.shutdown()

    # With host_verify negotiated, mismatched anchor token faults cleanly.
    eng_ok, _ = _open_dry_engine()
    ref2, pf2 = _acquire_and_prefill(
        eng_ok, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3]
    )
    bad_anchor = (pf2.results[0].tokens[0] + 1) % 256
    done_bad = eng_ok.run_batch(
        c.StepSubmit(
            ticket=2,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3, 0),
                verify_width=None,
                physical_row_budget=4,
                members=[
                    _wire_member(
                        slot_ref=ref2,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        tokens_offset=0,
                        tokens_len=4,
                    )
                ],
                tokens=[bad_anchor, 1, 2, 3],
            ),
        )
    )
    assert done_bad.results[0].status == p.MemberStatus.FAULT
    eng_ok.shutdown()


def test_dependent_draft_after_verify_resolves_cursor_and_skips_finished_slot():
    eng, _ = _open_dry_engine()
    # Slot 0: hits max_new_tokens=2 during Verify; Slot 1: stays alive.
    ref0, pf0 = _acquire_and_prefill(
        eng, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3], budget=2
    )
    ref1, pf1 = _acquire_and_prefill(
        eng, ticket=2, slot=1, prompt=[9, 10, 11, 12], pages=[4, 5, 6, 7], budget=16
    )
    raw_verify = c.encode_step_submit(
        c.StepSubmit(
            ticket=3,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 2, 8, 0, 3, 0),
                verify_width=None,
                physical_row_budget=8,
                members=[
                    _wire_member(
                        slot_ref=ref0,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        tokens_offset=0,
                        tokens_len=4,
                    ),
                    _wire_member(
                        slot_ref=ref1,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=3,
                        position=4,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        max_output=4,
                        tokens_offset=4,
                        tokens_len=4,
                    ),
                ],
                tokens=[
                    pf0.results[0].tokens[0],
                    1,
                    2,
                    3,
                    pf1.results[0].tokens[0],
                    4,
                    5,
                    6,
                ],
            ),
        )
    )
    # Dependent Draft carries upper-bound reservation position (4 + 4 = 8) + DEPENDENT_POS.
    raw_dep_draft = c.encode_step_submit(
        c.StepSubmit(
            ticket=4,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 2, 6, 0, 3, 0),
                verify_width=None,
                physical_row_budget=6,
                members=[
                    _wire_member(
                        slot_ref=ref0,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=3,
                        position=8,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_DEPENDENT_POS,
                        max_output=3,
                        chained=c.ChainedInput(ref0, 3, p.ChainResultKind.LAST_SAMPLED),
                    ),
                    _wire_member(
                        slot_ref=ref1,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=3,
                        position=8,
                        protected_prefix_end=0,
                        flags=p.MEMBER_FLAG_DEPENDENT_POS,
                        max_output=3,
                        chained=c.ChainedInput(ref1, 3, p.ChainResultKind.LAST_SAMPLED),
                    ),
                ],
            ),
        )
    )
    done_raws = eng.run_batches_raw_pipelined([raw_verify, raw_dep_draft])
    done_v = c.decode_step_done(done_raws[0])
    done_d = c.decode_step_done(done_raws[1])

    # Slot 0 reached budget=2 during Verify -> dependent Draft skipped cleanly.
    assert done_v.results[0].finish_reason == p.FinishReason.LENGTH
    assert done_d.results[0].status == p.MemberStatus.SKIPPED
    assert done_d.results[0].tokens == []

    # Slot 1 stayed alive -> dependent Draft resolved exact post-Verify cursor and drafted 3 tokens.
    assert done_v.results[1].status == p.MemberStatus.OK
    assert done_d.results[1].status == p.MemberStatus.OK
    assert done_d.results[1].committed_pos == done_v.results[1].committed_pos
    assert len(done_d.results[1].tokens) == 3
    eng.shutdown()


def test_overlapped_verify_draft_zero_sync_lifecycle_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exercise the zero-sync Verify(t)->Draft(t+1) overlap state machine, invalidation, and rollback."""
    eng, _ = _open_dry_engine()
    ref0, pf0 = _acquire_and_prefill(
        eng, ticket=1, slot=0, prompt=[5, 6, 7, 8], pages=[0, 1, 2, 3], budget=2
    )
    ref1, pf1 = _acquire_and_prefill(
        eng, ticket=2, slot=1, prompt=[9, 10, 11, 12], pages=[4, 5, 6, 7], budget=16
    )

    # Simulate CUDA zero-sync mode without requiring model weights.
    eng.dry_run = False
    eng.device = torch.device("cuda")
    eng.enable_cuda_graph = True
    eng._slot_gpu_last_sampled[0] = True
    eng._slot_gpu_last_sampled[1] = True

    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.engine.has_native_filtered_sampling",
        lambda: True,
    )

    launch_order: list[str] = []

    def fake_verify(step, *, collect_results=True, async_d2h=False):
        launch_order.append("verify_launch")
        eng._last_async_verify_count = len(step.members)

        def finalize():
            launch_order.append("verify_finalize")
            st0 = eng.slots.get(0)
            st1 = eng.slots.get(1)
            # Slot 0 finishes on LENGTH -> invalidates overlapped draft on slot 0.
            st0.position = 5
            st0.generated = 2
            st0.finished = True
            st0.finish_reason = p.FinishReason.LENGTH
            st0.last_sampled_token = 42
            if 0 in eng._overlapped_draft_slots:
                eng._verify_invalidated_draft_slots.add(0)
            eng._slot_gpu_draft_valid[0] = False
            # Slot 1 commits 2 tokens (pos 4 -> 6) and remains alive.
            st1.position = 6
            st1.generated = 3
            st1.last_sampled_token = 77
            return [
                MemberResult(slot=0, committed_pos=5, finish=p.FinishReason.LENGTH, tokens=[42]),
                MemberResult(slot=1, committed_pos=6, accepted_drafts=1, tokens=[55, 77]),
            ]

        return PendingStepHandle(
            step=step,
            active_slots=frozenset({0, 1}),
            d2h_event=None,
            finalize=finalize,
        )

    rollback_once = {"armed": True}

    def fake_draft(step, *, collect_results=True, async_d2h=False):
        if eng._draft_require_gpu_verify_cg and rollback_once["armed"]:
            rollback_once["armed"] = False
            launch_order.append("draft_rollback")
            raise _DraftRequiresVerifySyncError("simulated missing draft bucket")
        launch_order.append(
            "draft_overlap_launch" if eng._draft_require_gpu_verify_cg else "draft_sync_launch"
        )
        eng._last_async_draft_count = len(step.members)
        for m in step.members:
            eng._slot_gpu_draft_valid[m.slot] = True

        def finalize():
            launch_order.append("draft_finalize")
            out = []
            for m in step.members:
                st = eng.slots.get(m.slot)
                eng._overlapped_draft_slots.discard(m.slot)
                inv = m.slot in eng._verify_invalidated_draft_slots
                eng._verify_invalidated_draft_slots.discard(m.slot)
                if inv or st.finished:
                    st.draft_tokens.clear()
                    eng._slot_gpu_draft_valid[m.slot] = False
                    out.append(_SkippedMemberResult(slot=m.slot, committed_pos=st.position))
                else:
                    st.draft_tokens = [10, 11, 12]
                    out.append(
                        MemberResult(slot=m.slot, committed_pos=st.position, tokens=[10, 11, 12])
                    )
            return out

        return PendingStepHandle(
            step=step,
            active_slots=frozenset(m.slot for m in step.members),
            d2h_event=None,
            finalize=finalize,
        )

    monkeypatch.setattr(eng, "_execute_spec_verify", fake_verify)
    monkeypatch.setattr(eng, "_execute_spec_draft", fake_draft)

    def make_pair(t_v: int, t_d: int, slots_list: list[c.SlotRef], anchors: list[int], positions: list[int]):
        v_members = []
        toks = []
        for idx, (ref, anc, pos) in enumerate(zip(slots_list, anchors, positions)):
            v_members.append(
                _wire_member(
                    slot_ref=ref,
                    action=p.StepAction.VERIFY,
                    input_source=p.InputSource.TOKENS,
                    spec_width=3,
                    position=pos,
                    protected_prefix_end=0,
                    flags=p.MEMBER_FLAG_SAMPLE,
                    max_output=4,
                    tokens_offset=idx * 4,
                    tokens_len=4,
                )
            )
            toks.extend([anc, 1, 2, 3])
        d_members = [
            _wire_member(
                slot_ref=ref,
                action=p.StepAction.DRAFT,
                input_source=p.InputSource.CHAINED,
                spec_width=3,
                position=pos + 4,
                protected_prefix_end=0,
                flags=p.MEMBER_FLAG_DEPENDENT_POS,
                max_output=3,
                chained=c.ChainedInput(ref, t_v, p.ChainResultKind.LAST_SAMPLED),
            )
            for ref, pos in zip(slots_list, positions)
        ]
        raw_v = c.encode_step_submit(
            c.StepSubmit(
                ticket=t_v,
                ops=[],
                step=_wire_batch(
                    shape=p.StepShape(p.ExecMode.SPEC_VERIFY, len(slots_list), len(slots_list) * 4, 0, 3, 0),
                    verify_width=None,
                    physical_row_budget=len(slots_list) * 4,
                    members=v_members,
                    tokens=toks,
                ),
            )
        )
        raw_d = c.encode_step_submit(
            c.StepSubmit(
                ticket=t_d,
                ops=[],
                step=_wire_batch(
                    shape=p.StepShape(p.ExecMode.SPEC_DRAFT, len(slots_list), len(slots_list) * 3, 0, 3, 0),
                    verify_width=None,
                    physical_row_budget=len(slots_list) * 3,
                    members=d_members,
                ),
            )
        )
        return raw_v, raw_d

    # First pair exercises _DraftRequiresVerifySyncError atomic rollback -> sync retire -> retry.
    raw_v1, raw_d1 = make_pair(
        3, 4, [ref0, ref1], [pf0.results[0].tokens[0], pf1.results[0].tokens[0]], [4, 4]
    )
    res1 = [c.decode_step_done(b) for b in eng.run_batches_raw_pipelined([raw_v1, raw_d1])]
    assert launch_order == [
        "verify_launch",
        "draft_rollback",
        "verify_finalize",
        "draft_sync_launch",
        "draft_finalize",
    ]
    assert res1[0].results[0].finish_reason == p.FinishReason.LENGTH
    assert res1[1].results[0].status == p.MemberStatus.SKIPPED
    assert res1[1].results[1].status == p.MemberStatus.OK
    assert res1[1].results[1].committed_pos == 6

    # Second pair exercises true zero-sync overlap (draft launches BEFORE verify finalizes!),
    # plus graceful invalidation of slot 0 on LENGTH while preserving slot 1's valid GPU draft.
    launch_order.clear()
    eng.slots.get(0).finished = False
    eng.slots.get(0).finish_reason = None
    eng.slots.get(0).position = 4
    eng.slots.get(0).generated = 1
    eng.slots.get(1).position = 4
    eng.slots.get(1).generated = 1
    raw_v2, raw_d2 = make_pair(5, 6, [ref0, ref1], [42, 77], [4, 4])
    res2 = [c.decode_step_done(b) for b in eng.run_batches_raw_pipelined([raw_v2, raw_d2])]
    assert launch_order == [
        "verify_launch",
        "draft_overlap_launch",
        "verify_finalize",
        "draft_finalize",
    ]
    assert eng._last_zero_sync_overlaps == 1
    assert res2[1].results[0].status == p.MemberStatus.SKIPPED
    assert res2[1].results[0].tokens == []
    assert not eng._slot_gpu_draft_valid[0]
    assert res2[1].results[1].status == p.MemberStatus.OK
    assert res2[1].results[1].committed_pos == 6
    assert res2[1].results[1].tokens == [10, 11, 12]
    assert eng._slot_gpu_draft_valid[1]
    assert not eng._overlapped_draft_slots
    assert not eng._verify_invalidated_draft_slots
    eng.device = torch.device("cpu")
    eng.dry_run = True
    eng.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_resolve_dependent_mtp_positions_on_cuda():
    """Verify on-device MTP cursor resolution from workspace.swa_draft_valid_end on GPU."""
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
    # Simulate Verify(t) updating swa_draft_valid_end on GPU to post-acceptance cursors.
    ws.swa_draft_valid_end[2] = 17
    ws.swa_draft_valid_end[5] = 43
    bufs = StaticGraphStepBuffers(
        mode="mtp",
        bucket_reqs=4,
        cfg=cfg,
        workspace=ws,
        stochastic=False,
    )
    assert bufs.populate_mtp(
        member_slots=[2, 5],
        member_positions=[21, 47],  # Stale upper-bound host positions
        anchor_tokens=[1, 2],
        flat_ids=[1, 0, 0, 0, 0, 2, 0, 0, 0, 0],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        input_source_flags=[1, 1],
    )
    eng.cuda_graph_runner._resolve_dependent_mtp_positions(bufs, ws, 2, 5)
    torch.cuda.synchronize()
    assert bufs.committed_tokens[:2].cpu().tolist() == [17, 43]
    assert bufs.seq_lens[:2].cpu().tolist() == [22, 48]
    assert bufs.query_spans[:2, 2].cpu().tolist() == [17, 43]
    assert bufs.anchor_positions[:2].cpu().tolist() == [17, 43]
    assert bufs.positions_i32[:10].cpu().tolist() == [17, 18, 19, 20, 21, 43, 44, 45, 46, 47]
    eng.shutdown()


def test_coordinator_prefill_depth2_bundles_only_disjoint_prefills():
    def make_prefill_raw(ticket: int, slot: int, *, with_acquire: bool = False) -> bytes:
        ref = c.SlotRef(slot, 1)
        ops = []
        if with_acquire:
            ops.append(
                c.AcquireOp(
                    ref,
                    slot + 1,
                    c.AttemptId(slot + 1, 1, 1, 1, 1),
                    p.ExecutionRole.GENERATE,
                    0,
                    c.GenerationSpec(4, 0, 8, 0.0, 1.0, -1),
                )
            )
        else:
            ops.append(
                c.MapPagesOp(
                    ref,
                    0,
                    0,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    [slot],
                )
            )
        return c.encode_step_submit(
            c.StepSubmit(
                ticket=ticket,
                ops=ops,
                step=_wire_batch(
                    shape=p.StepShape(p.ExecMode.PREFILL, 1, 4, 0, 0, 0),
                    verify_width=None,
                    physical_row_budget=4,
                    members=[
                        _wire_member(
                            slot_ref=ref,
                            action=p.StepAction.PREFILL,
                            input_source=p.InputSource.TOKENS,
                            spec_width=0,
                            position=0,
                            protected_prefix_end=0,
                            flags=p.MEMBER_FLAG_SAMPLE,
                            max_output=1,
                            tokens_offset=0,
                            tokens_len=4,
                        )
                    ],
                    tokens=[1, 2, 3, 4],
                ),
            )
        )

    def run_coord(raw_list: list[bytes], *, prefill_depth2: bool) -> list[int]:
        bundles: list[int] = []
        queue = deque((sc.RING_TAG_STEP_SUBMIT, 0, raw) for raw in raw_list)

        class FakeReader:
            def try_pop_many_raw(self, n: int):
                out = []
                while queue and len(out) < n:
                    out.append(queue.popleft())
                return out

        class FakeWriter:
            max_payload = 1 << 20

            def try_push(self, tag, flags, data):
                return True

        class FakeEngine:
            def run_batches_raw_pipelined(self, steps):
                bundles.append(len(steps))
                return [c.encode_step_done(c.StepDone(i + 1)) for i in range(len(steps))]

        coord = EngineCoordinator.__new__(EngineCoordinator)
        coord.conn = SimpleNamespace(_cmd_reader=FakeReader(), _evt_writer=FakeWriter())
        coord.plan = {
            "limits": {"max_unconsumed_bytes": 1 << 20, "max_unretired_tickets": 4},
            "execution": {"device_cursor_resolution": True},
            "aux": {"independent_execution": False},
        }
        coord.engine = FakeEngine()
        coord.request = False
        coord.prefill_depth2 = prefill_depth2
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
        coord._data()
        return bundles

    # 1. Two disjoint MapPagesOp+PREFILL tickets bundle at depth 2 when negotiated.
    assert run_coord(
        [make_prefill_raw(1, slot=0), make_prefill_raw(2, slot=1)],
        prefill_depth2=True,
    ) == [2]

    # 2. Overlapping slots with MEMBER_FLAG_SAMPLE stay unbundled [1, 1].
    assert run_coord(
        [make_prefill_raw(1, slot=0), make_prefill_raw(2, slot=0)],
        prefill_depth2=True,
    ) == [1, 1]

    # 3. Disjoint AcquireOp + PREFILL now pipelines at depth 2 when negotiated.
    assert run_coord(
        [make_prefill_raw(1, slot=0, with_acquire=True), make_prefill_raw(2, slot=1)],
        prefill_depth2=True,
    ) == [2]

    # 4. Without negotiated vendor.keel.prefill_depth2, disjoint prefills stay [1, 1].
    assert run_coord(
        [make_prefill_raw(1, slot=0), make_prefill_raw(2, slot=1)],
        prefill_depth2=False,
    ) == [1, 1]


def test_async_record272_verify_requires_tp_confirm_and_blocks_premature_step_done(
    monkeypatch: pytest.MonkeyPatch,
):
    """Delayed follower Record272 failure must block StepDone under deferred confirm."""
    from vllm.keel.runtime.tp_worker import (
        _TP_STATUS_ERR,
        _TP_STATUS_OK,
        TpEngineProxy,
    )

    # 1. Verify TpEngineProxy forces sync SWMR confirmation whenever rank 0's
    #    pending Verify carries an async Record272 job (requires_tp_confirm=True).
    proxy = TpEngineProxy.__new__(TpEngineProxy)
    proxy._tp_size = 2
    proxy._remote_ranks_mask = 0b10
    proxy._transport_failed = False
    proxy._closed = False
    proxy.last_ticket = 100
    proxy._workers = []
    proxy._direct = None
    proxy._bubble_tracer = None
    proxy._swmr_deferred_confirm = True
    proxy._rpc_timeout_s = 5.0
    proxy._swmr_confirm_deadline = 0.0
    proxy._swmr_unconfirmed = deque()
    proxy._pending_tickets = deque([100])
    proxy._remote_trace_tokens = deque()
    proxy._swmr_seq = 1
    proxy._swmr = SimpleNamespace(base_addr=0, req_cap=4096)
    proxy._fast_ipc = SimpleNamespace(
        tp_shm_write_batch=lambda *a, **k: 16,
        tp_shm_publish_req=lambda *a, **k: None,
        tp_shm_try_wait_all_done=lambda *a, **k: None,
    )
    proxy._check_transport = lambda: None
    proxy._check_worker_connections = lambda: None
    proxy._match_receipts = lambda submits, out, drained=False: out
    proxy._abort_transport = lambda: setattr(proxy, "_transport_failed", True)

    # Simulate a delayed follower Record272 error arriving when rank 0 confirms seq=2.
    def _wait_swmr_done(seq: int, *, expect_full_r0: bool):
        return 1, [(_TP_STATUS_OK, b""), (_TP_STATUS_ERR, b"RuntimeError@record272")]

    proxy._wait_swmr_done = _wait_swmr_done
    proxy._poll_unconfirmed_swmr_nonblocking = lambda: None

    # Rank 0 engine with pending async Verify carrying lookup_job > 0.
    step_done_bytes = c.encode_step_done(c.StepDone(100))

    class _Rank0Stub:
        def pending_step_requires_tp_confirm(self) -> bool:
            return True

        def has_pending_step(self) -> bool:
            return True

        def submit_pipelined_steps_raw(self, raw_submits, **kw):
            return [step_done_bytes]

    proxy._rank0_engine = _Rank0Stub()
    proxy.has_pending_step = lambda: True

    raw_next = c.encode_step_submit(
        c.StepSubmit(
            ticket=101,
            ops=[],
            step=_wire_batch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 2, 0, 1, 0),
                verify_width=2,
                physical_row_budget=2,
                members=[
                    _wire_member(
                        slot_ref=c.SlotRef(0, 1),
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.TOKENS,
                        spec_width=1,
                        position=1,
                        protected_prefix_end=0,
                        flags=0,
                        max_output=2,
                        tokens_offset=0,
                        tokens_len=2,
                    )
                ],
                tokens=[1, 2],
            ),
        )
    )

    with pytest.raises(RuntimeError, match="TP failed on rank 1"):
        proxy.submit_pipelined_steps_raw([raw_next])
    assert proxy._transport_failed is True

    # 2. Exercise real DeepSeekV41KeelEngine._execute_spec_verify return paths
    #    (async CG and trunk-logits delayed return) with lookup_job > 0 vs 0.
    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource as KernelInputSource,
    )
    from vllm.keel.models.deepseek_v41.kernel_types import (
        StepBatch as KernelStepBatch,
    )
    from vllm.keel.models.deepseek_v41.kernel_types import (
        StepMember as KernelStepMember,
    )
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyOutput

    eng, _ = _open_dry_engine()
    try:
        _ref, _ = _acquire_and_prefill(
            eng, ticket=1, slot=0, prompt=[1, 2, 3, 4], pages=[0, 1, 2, 3]
        )
        st = eng.slots.get(0)
        assert st is not None
        eng.dry_run = False
        eng.device = torch.device("cuda:0")
        eng.enable_cuda_graph = True
        eng.enable_draft = True
        st.position = 4
        st.last_sampled_token = 5
        st.draft_tokens = [6]
        st.draft_width = 1
        eng._has_required_kv_pages = lambda *_a, **_k: True
        eng._slot_gpu_last_sampled[0] = False
        eng._slot_gpu_draft_valid[0] = False
        eng._cached_native_filt = True

        engram_ctrl = SimpleNamespace(
            enabled=True,
            has_record272_lookup=True,
            pending_record272_job=42,
            record272_available=True,
            wait_async_record272_step=lambda *a, **k: None,
        )
        eng.model = SimpleNamespace(engram=engram_ctrl, draft=None)
        eng.workspace = SimpleNamespace(
            device=torch.device("cpu"),
            max_verify_rows=64,
            swa_ring_cap=32,
            slot_page_table_mla=torch.zeros((8, 4), dtype=torch.int32),
            engram_lookback_tokens=torch.zeros((8, 3), dtype=torch.int32),
            lookback_depth=3,
        )
        eng.cuda_graph_runner = SimpleNamespace(
            select_bucket=lambda mode, b: 1,
            has_verify_rec272=lambda: True,
            has_verify_trunk_logits_bucket=lambda b: True,
            max_verify_width=lambda b, trunk, reg: 2,
            has_graph=lambda *a, **k: True,
            is_failed=lambda *a, **k: False,
            clear=lambda: None,
        )
        eng.mtp_executor = SimpleNamespace(
            clear_slot=lambda s: None,
            confidence_slots=None,
            _slot_has_q_logits=set(),
            _slot_q_logits={},
        )
        lookup_spec = (
            3,
            torch.zeros((1, 3), dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32),
        )

        # 2a. Normal async Verify CG with lookup_job > 0 -> requires_tp_confirm=True.
        fake_ev = SimpleNamespace(synchronize=lambda: None, query=lambda: True)
        eng.verify_executor = SimpleNamespace(
            execute=lambda **_k: SpecVerifyOutput(
                accepted_counts=[],
                next_tokens=[],
                emitted_tokens_per_req=[],
                committed_positions=[],
                gpu_last_sampled_updated=True,
                d2h_pin=torch.zeros((2, 1), dtype=torch.int32),
                d2h_event=fake_ev,
                mask_publication=None,
            )
        )
        step = KernelStepBatch(
            mode=p.ExecMode.SPEC_VERIFY,
            members=[
                KernelStepMember(
                    slot=0,
                    input_source=KernelInputSource.TOKENS,
                    spec_width=1,
                    position=4,
                    flags=0,
                    tokens_offset=0,
                    tokens_len=2,
                )
            ],
            tokens=[5, 6],
            lookup=lookup_spec,
        )
        handle = eng._execute_spec_verify(step, async_d2h=True, collect_results=True)
        assert isinstance(handle, PendingStepHandle)
        assert handle.requires_tp_confirm is True

        # With lookup_job == 0 and no mask_publication -> requires_tp_confirm=False.
        engram_ctrl.pending_record272_job = 0
        handle_no_job = eng._execute_spec_verify(
            step, async_d2h=True, collect_results=True
        )
        assert isinstance(handle_no_job, PendingStepHandle)
        assert handle_no_job.requires_tp_confirm is False

        # 2b. Trunk-logits delayed return with lookup_job > 0 -> confirmed.
        engram_ctrl.pending_record272_job = 42
        st.logprobs = 1
        eng.verify_executor = SimpleNamespace(
            _native_topk_lp_avail=True,
            hx_handle=0,
            execute=lambda **_k: SpecVerifyOutput(
                accepted_counts=[1],
                next_tokens=[7],
                emitted_tokens_per_req=[[6, 7]],
                committed_positions=[6],
                gpu_last_sampled_updated=False,
                mask_publication=None,
            ),
        )
        step_lp = KernelStepBatch(
            mode=p.ExecMode.SPEC_VERIFY,
            members=[
                KernelStepMember(
                    slot=0,
                    input_source=KernelInputSource.USE_DRAFT_BUFFER,
                    spec_width=1,
                    position=4,
                    flags=p.MEMBER_FLAG_SCORES,
                    tokens_offset=0,
                    tokens_len=0,
                )
            ],
            tokens=[],
            lookup=lookup_spec,
        )
        eng._verify_require_gpu_draft_cg = True
        try:
            handle_tl = eng._execute_spec_verify(
                step_lp, async_d2h=True, collect_results=True
            )
        finally:
            eng._verify_require_gpu_draft_cg = False
        assert isinstance(handle_tl, PendingStepHandle)
        assert handle_tl.requires_tp_confirm is True
    finally:
        eng.shutdown()


def test_fused_engram_step_guard_preserves_primary_on_abort_failure(monkeypatch):
    """FusedSpecEngramCoordinator.step_guard preserves primary on abort_step error."""
    from vllm.keel.models.deepseek_v41.fused_spec_engram import (
        FusedSpecEngramCoordinator,
        FusedSpecEngramStepToken,
    )

    coord = FusedSpecEngramCoordinator(torch.device("cpu"), num_slots=2, timeout_ms=100)
    fake_token = FusedSpecEngramStepToken(
        seq=1,
        slot_idx=1,
        job_id=7,
        store_handle=11,
        lookup=SimpleNamespace(_native_handle=11),
        engram_ctrl=SimpleNamespace(
            _rec272_last_job_id=7,
            _rec272_job_owner=None,
            wait_async_record272_step=lambda *a, **k: (_ for _ in ()).throw(
                TimeoutError("engram worker timed out")
            ),
            record272_reads_submitted=lambda: None,
        ),
        replayed=False,
    )
    fake_token.engram_ctrl._rec272_job_owner = fake_token.lookup
    monkeypatch.setattr(coord, "prepare_and_submit_step", lambda **kw: fake_token)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.fused_spec_engram.abort_fused_engram_handoff",
        lambda handle: 0,
    )

    with (
        pytest.raises(RuntimeError, match="primary reload boom") as exc_info,
        coord.step_guard(
            engram_ctrl=fake_token.engram_ctrl,
            workspace=SimpleNamespace(max_seqs=4),
            member_slots=[0],
            num_reqs=1,
            verify_width=6,
        ),
    ):
        raise RuntimeError("primary reload boom")

    assert coord.cleanup_failure_count == 1
    cleanup = getattr(exc_info.value, "_keel_cleanup_errors", [])
    assert len(cleanup) == 1
    assert cleanup[0]["stage"] == "fused_engram_abort_step"
    assert cleanup[0]["type"] == "TimeoutError"
