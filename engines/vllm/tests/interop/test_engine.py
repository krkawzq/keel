# SPDX-License-Identifier: Apache-2.0
"""Placement and step interoperability through real coordinator and TP receipts."""

from __future__ import annotations

import os
import struct
from dataclasses import replace
from typing import Any

import pytest

from tests.keel.helpers.assembly import dry_engine, mapped_pages
from tests.keel.helpers.contracts import extension, media_task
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
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    _compute_cache_compat,
    _compute_compat_tags,
)
from vllm.keel.models.deepseek_v41.graph_precapture import _parse_precapture_spec_widths
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.tp_worker import TpEngineProxy, intersect_shapes, merge_offers


def _tiny_deepseek_v41_config(
    *,
    page_tokens: int = 64,
    num_draft_layers: int = 2,
    engram_layer_ids: list[int] | None = None,
    weight_block_size: list[int] | None = None,
    expert_dtype: str = "fp4",
) -> DeepSeekV41Config:
    raw: dict[str, Any] = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": num_draft_layers,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [3, 4, 5],
            "dspark_markov_rank": 16,
            "engram_layer_ids": engram_layer_ids or [],
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": weight_block_size or [32, 32],
                "expert_dtype": expert_dtype,
            },
        },
    }
    return DeepSeekV41Config.from_dict(raw, page_tokens=page_tokens)


def test_mixed_four_members_preserve_order():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    refs = [c.SlotRef(i, 1) for i in (2, 0, 3, 1)]
    ops = [replace(acquire(ref), stream_id=i + 1) for i, ref in enumerate(refs)]
    members = [replace(member(ref=ref), tokens_offset=i) for i, ref in enumerate(refs)]
    shape = p.StepShape(p.ExecMode.MIXED, 4, 4, 0, 0, 0)
    step = c.StepBatch(shape, 4, None, members, [1, 2, 3, 4], 0, b"")
    done = engine.run_batch(c.StepSubmit(1, ops, step))
    assert [r.slot_ref for r in done.results] == refs
    assert all(r.committed_pos == 1 and len(r.tokens) == 1 for r in done.results)
    members[1] = replace(
        member(p.StepAction.DECODE, ref=refs[1], pos=1, producer=1), tokens_offset=0
    )
    step = replace(step, members=members)
    done = engine.run_batch(c.StepSubmit(2, [], step))
    assert done.results[1].committed_pos == 2
    assert all(
        r.status != p.MemberStatus.OK for i, r in enumerate(done.results) if i != 1
    )


def test_mixed_input_source_negotiation():
    with session(DummyModelEngine()) as m:
        m.select()
        assert "mixed" in m.plan["execution"]["modes"]
        m.bind()
        m.activate()
        m.submit(
            c.StepSubmit(1, [acquire(), pages()], batch(member(), p.ExecMode.MIXED)),
            c.StepSubmit(
                2,
                [],
                batch(member(p.StepAction.DECODE, pos=1, producer=1), p.ExecMode.MIXED),
            ),
        )
        assert [m.pop().results[0].committed_pos for _ in range(2)] == [1, 2]
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.parametrize(
    "field",
    [
        "tokenizer_id",
        "weights_fingerprint",
        "numerical_config",
        "control_tokens_digest",
    ],
)
def test_tp_group_consistency_intersection_and_rejection(field):
    offers = [
        DummyModelEngine.from_kwargs(tp_size=2, rank=i, max_seqs=8 + i).offer(NONCE)
        for i in range(2)
    ]
    assert merge_offers(offers, 2)["limits"]["max_active_requests"] == 8
    offers[1]["identity"][field] = "other"
    with pytest.raises(ValueError):
        merge_offers(offers, 2)


def test_tp_prepare_aggregation_and_fault_non_masking():
    shape = p.StepShape(p.ExecMode.DECODE, 4, 4, 128, 0, 1)
    assert (
        intersect_shapes([[shape.to_dict()], [replace(shape, variant=2).to_dict()]])
        == []
    )
    proxy = TpEngineProxy("dummy", 2, in_process_rank0=True)
    with session(proxy) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [c.ReleaseOp(REF)]))
        assert m.pop().op_statuses[0].status != p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=False)


def test_section3_cache_compat_domain_consistency_and_precision_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P (with ViT) and D (no ViT) share domain compat while isolating precisions."""
    cfg = _tiny_deepseek_v41_config()

    monkeypatch.setenv("KEEL_VISION_PRECISION", "bf16")
    eng_p = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_vision=True, enable_draft=True, device="cpu"
    )
    eng_d = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_vision=False, enable_draft=True, device="cpu"
    )
    eng_d_nodraft = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_vision=False, enable_draft=False, device="cpu"
    )
    for e in (eng_p, eng_d, eng_d_nodraft):
        e.load_weights()

    caps_p = eng_p.offer(NONCE)["identity"]
    caps_d = eng_d.offer(NONCE)["identity"]
    caps_d_nodraft = eng_d_nodraft.offer(NONCE)["identity"]

    # P (with ViT) and pure D (without ViT) MUST match for seamless PD handoff!
    assert caps_p["handoff_fingerprint"] == caps_d["handoff_fingerprint"]
    assert caps_p["prefix_fingerprint"] == caps_d["prefix_fingerprint"]
    assert caps_p["handoff_fingerprint"] == caps_d["handoff_fingerprint"]
    assert len(caps_p["prefix_fingerprint"]) == 32
    assert len(caps_p["handoff_fingerprint"]) == 32

    # Draft vs no-draft share EveryPage prefix_cache_compat, but isolate handoff_compat (swa_state).
    assert caps_p["prefix_fingerprint"] == caps_d_nodraft["prefix_fingerprint"]
    assert caps_p["handoff_fingerprint"] != caps_d_nodraft["handoff_fingerprint"]

    # Switching KEEL_VISION_PRECISION isolates precision domains!
    monkeypatch.setenv("KEEL_VISION_PRECISION", "fp8")
    caps_p_fp8 = eng_p.offer(NONCE)["identity"]
    caps_d_fp8 = eng_d.offer(NONCE)["identity"]
    assert caps_p_fp8["handoff_fingerprint"] == caps_d_fp8["handoff_fingerprint"]
    assert caps_p_fp8["handoff_fingerprint"] != caps_p["handoff_fingerprint"]
    assert caps_p_fp8["prefix_fingerprint"] != caps_p["prefix_fingerprint"]

    # Block-128 FP8 isolates prefill_bf16_attn_proj; MXFP8 (32, 32)+fp4 does not (dequant at load).
    cfg_b128 = _tiny_deepseek_v41_config(weight_block_size=[128, 128], expert_dtype="fp8")
    t_mxfp8_a = _compute_cache_compat(
        cfg, 4, "m", True, False, "snap", prefill_bf16_attn_proj=False
    )
    t_mxfp8_b = _compute_cache_compat(
        cfg, 4, "m", True, False, "snap", prefill_bf16_attn_proj=True
    )
    assert t_mxfp8_a == t_mxfp8_b
    t_b128_a = _compute_cache_compat(
        cfg_b128, 4, "m", True, False, "snap", prefill_bf16_attn_proj=False
    )
    t_b128_b = _compute_cache_compat(
        cfg_b128, 4, "m", True, False, "snap", prefill_bf16_attn_proj=True
    )
    assert t_b128_a != t_b128_b

    # Numerically relevant config fields (e.g. engram_layer_ids) change compat fingerprint.
    cfg_eng = _tiny_deepseek_v41_config(engram_layer_ids=[1, 3])
    assert _compute_compat_tags(
        cfg, 4, "m", True, False, "snap"
    ) != _compute_compat_tags(cfg_eng, 4, "m", True, False, "snap")


# ---------------------------------------------------------------------------
# §4. Speculative Capacity (`max_spec_tokens`) & Strict K Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5])
def test_spec_capacity_strict_k(width):
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    first = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
    assert first.results[0].tokens
    draft = member(p.StepAction.DRAFT, k=width, pos=1, producer=1)
    step = batch(draft, p.ExecMode.SPEC_DRAFT)
    limit = engine.plan["execution"]["speculation"]["split_draft_verify"]["max_width"]
    if width > limit:
        with pytest.raises(ValueError):
            engine._member(draft, step)
        return
    done = engine.run_batch(c.StepSubmit(2, [], step))
    assert len(done.results[0].tokens) == width
    verify = member(p.StepAction.VERIFY, k=width, pos=1, producer=2)
    result = engine.run_batch(
        c.StepSubmit(3, [], batch(verify, p.ExecMode.SPEC_VERIFY))
    ).results[0]
    assert (
        result.status == p.MemberStatus.OK
        and len(result.tokens) == result.accepted_proposals + 1
    )


def test_reattach_prepare_report_and_page_sentinels(monkeypatch):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS", "2,4,3")
    assert _parse_precapture_spec_widths(None, max_spec_tokens=4) == (4, 3, 2)
    assert _parse_precapture_spec_widths((1, 3), max_spec_tokens=4) == (3, 1)
    with session(dry_engine()) as m:
        m.select()
        m.bind()
        m.activate("reattach")
        for fd in m.fds[1:]:
            assert os.pread(fd, 8, 0) == b"preserve"
        m.call("shutdown", "shutdown_ack", drain=True)


def test_vision_batch_item_failure_and_identity():
    eng = dry_engine(enable_vision=True)
    with session(eng) as m:
        m.select()
        m.bind()
        fd = create_sealed_memfd("vision", 4096)
        m.fds.append(fd)
        spec = p.AuxBufferAttach(9, 1, "media-input", 4096, p.AccessRights(True, False))
        m.call("attach_buffer", "buffer_attached", [fd], **spec.to_dict())
        m.activate()
        task = media_task(eng.registry, 3)
        m.submit(task)
        assert all(r.status == p.AuxItemStatus.OK for r in m.pop().items)
        keys = [replace(k, content_digest=bytes([99]) * 32) for k in task.artifact_keys]
        m.submit(replace(task, ticket=2, artifact_keys=keys))
        assert all(r.status == p.AuxItemStatus.FAILED for r in m.pop().items)
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.parametrize("flags", [0, 1, 2, 3])
def test_prefill_boundaries_and_super_batch_readiness(flags):
    eng = DeepSeekV41KeelEngine(
        config=_tiny_deepseek_v41_config(),
        max_batch_tokens=16384,
        max_seqs=4,
        dry_run=True,
        device="cpu",
    )
    with session(eng) as m:
        m.select()
        assert m.plan["execution"]["max_rows"] == 16384
        m.bind()
        m.activate()
        ext = extension(
            eng.registry,
            "member",
            "vendor.deepseek_v41.prefill",
            struct.pack("<IIQQ", flags, 0, 117, 129),
        )
        entry = replace(member(length=257), ext_len=len(ext))
        ops = [
            acquire(spec=replace(SPEC, prompt_len=257)),
            *mapped_pages(pages=range(5)),
        ]
        m.submit(c.StepSubmit(1, ops, replace(batch(entry), ext=ext)))
        done = m.pop()
        assert done.results[0].committed_pos == 257 and len(done.results[0].tokens) == 1
        m.call("shutdown", "shutdown_ack", drain=True)
