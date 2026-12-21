# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Keel-native DeepSeek V4.1 FP8 + FP4-KV assembly."""

from __future__ import annotations

import fcntl
import os
import struct
from dataclasses import replace

import pytest
import torch

from tests.keel.helpers.assembly import (
    _mini_v41_config,
    dry_engine,
    mapped_pages,
)
from tests.keel.helpers.contracts import extension, media_task
from tests.keel.helpers.coordinator import (
    FIXED,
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
from vllm.keel.ipc.protocol import (
    MEMBER_FLAG_SAMPLE,
    AuxBufferAttach,
    Coverage,
    ExecMode,
    FinishReason,
    KvLayout,
)
from vllm.keel.ipc.shm_ring import (
    F_ADD_SEALS,
    F_SEAL_SHRINK,
    create_sealed_memfd,
    memfd_create,
)
from vllm.keel.models.deepseek_v41.config import (
    INDEX_K_MXFP4_BYTES_PER_TOKEN,
    MLA_NVFP4_BYTES_PER_TOKEN,
    SWA_MXFP8_BYTES_PER_TOKEN,
    DeepSeekV41Config,
)
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.model import make_checkpoint_mapper
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
    DeepSeekV41Workspace,
    build_kv_kind_specs,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import create_engine, list_engines
from vllm.keel.runtime.extensions import Registry, descriptor, policy
from vllm.keel.runtime.tp_worker import TpEngineProxy
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


def test_config_enforces_fp8_and_fp4_kv_invariants() -> None:
    raw = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 129280,
            "hidden_size": 7168,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "n_mtp_layers": 3,
            "sliding_window": 2048,
            "compress_ratios": [0, 0, 0] + [1] * 9 + [2] * 28,
            "kv_source_layer_ids": [3, 12, 20],
            "index_source_layer_ids": [3, 12, 20, 28, 36],
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
    }
    cfg = DeepSeekV41Config.from_dict(raw, page_tokens=64)
    assert cfg.mla_bytes_per_token == MLA_NVFP4_BYTES_PER_TOKEN == 288
    assert cfg.index_k_bytes_per_token == INDEX_K_MXFP4_BYTES_PER_TOKEN == 68
    assert cfg.swa_bytes_per_token == SWA_MXFP8_BYTES_PER_TOKEN == 528
    assert cfg.kv_source_layer_ids == (3, 12, 20)
    assert cfg.layer_compress_ratio(3) == 1
    assert cfg.layer_compress_ratio(12) == 2
    assert cfg.c2_kv_source_layer_ids == (12, 20)
    assert cfg.total_layers == 43
    assert cfg.swa_blocks_per_slot * 32 >= cfg.sliding_window + cfg.max_spec_tokens + 32

    bad = {
        "text_config": {
            "num_hidden_layers": 4,
            "quantization_config": {"quant_method": "awq"},
        }
    }
    with pytest.raises(ValueError, match="FP8"):
        DeepSeekV41Config.from_dict(bad)


def test_kv_kind_specs_and_workspace_swa_snapshot_roundtrip() -> None:
    cfg = _mini_v41_config(page_tokens=64)
    specs = build_kv_kind_specs(
        cfg,
        ranks=[{"rank": 0, "available_kv_bytes": 16 * 1024 * 1024}],
        include_draft=True,
    )
    assert [s["id"] for s in specs] == [KIND_MLA_LATENT, KIND_INDEX_K, KIND_SWA_STATE]
    assert specs[0]["coverage"] == Coverage.EVERY_PAGE.value
    assert specs[0]["ranks"][0]["layout"] == KvLayout.LAYER_MAJOR.value
    assert specs[0]["schema"].get("replicated") is True
    assert specs[1]["coverage"] == Coverage.EVERY_PAGE.value
    assert specs[1]["ranks"][0]["layout"] == KvLayout.LAYER_MAJOR.value
    assert specs[1]["schema"].get("replicated") is True
    assert specs[2]["coverage"] == Coverage.HANDOFF.value
    assert specs[2]["ranks"][0]["layout"] == KvLayout.SLOT_MAJOR.value
    assert not specs[2]["schema"].get("replicated", False)

    # TP=4 keeps all 4 ranks for GPU workspaces while marking mla_latent & index_k replicated.
    tp4_specs = build_kv_kind_specs(
        cfg,
        ranks=[{"rank": r, "gpu_ordinal": r} for r in range(4)],
        include_draft=True,
    )
    assert len(tp4_specs[0]["ranks"]) == 4
    assert len(tp4_specs[1]["ranks"]) == 4
    assert len(tp4_specs[2]["ranks"]) == 4
    assert tp4_specs[0]["schema"] == {"storage": "fixed", "align": 4, "replicated": True}
    assert tp4_specs[1]["schema"] == {"storage": "fixed", "align": 4, "replicated": True}
    assert tp4_specs[2]["schema"] == {"storage": "fixed", "align": 4}

    # Non-single-KV-head config does NOT mark every_page kinds as replicated.
    sharded_cfg = DeepSeekV41Config.from_dict(
        {
            **cfg.raw_text_config,
            "num_key_value_heads": 8,
        },
        page_tokens=64,
    )
    sharded_specs = build_kv_kind_specs(
        sharded_cfg,
        ranks=[{"rank": r, "gpu_ordinal": r} for r in range(4)],
        include_draft=True,
    )
    assert sharded_specs[0]["schema"] == {"storage": "fixed", "align": 4}
    assert sharded_specs[1]["schema"] == {"storage": "fixed", "align": 4}
    assert sharded_specs[2]["schema"] == {"storage": "fixed", "align": 4}

    # Part lengths for C1 (64 rows) and C2 (32 rows) match exact NVFP4/MXFP4 byte widths.
    mla_parts = [p["len"] for p in specs[0]["ranks"][0]["parts"]]
    idx_parts = [p["len"] for p in specs[1]["ranks"][0]["parts"]]
    assert mla_parts == [64 * 288, 32 * 288]
    assert idx_parts == [64 * 68, 32 * 68]

    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    snap_bytes = specs[2]["ranks"][0]["slot_bytes"]
    state_pool = torch.zeros((4, snap_bytes), dtype=torch.uint8)
    ws.bind_swa_state_pool(state_pool)

    # Populate slot 1's planar SWA rings, valid ranges, C2 pending state, and Engram lookback.
    expected_swa = []
    for ring in ws.swa_rings:
        pat = torch.randint(0, 255, ring[1].shape, dtype=torch.uint8)
        ring[1].copy_(pat)
        expected_swa.append(pat.clone())
    expected_c2_lat = torch.randn_like(ws.c2_pending_latent[3][1])
    expected_c2_gate = torch.randn_like(ws.c2_pending_gate[3][1])
    ws.c2_pending_latent[3][1].copy_(expected_c2_lat)
    ws.c2_pending_gate[3][1].copy_(expected_c2_gate)
    ws.c2_pending_pos[3][1] = 94
    ws.swa_early_valid_begin[1] = 17
    ws.swa_early_valid_end[1] = 95
    ws.swa_late_valid_begin[1] = 20
    ws.swa_late_valid_end[1] = 95
    ws.swa_draft_valid_begin[1] = 30
    ws.swa_draft_valid_end[1] = 95
    ws.rng_counter[1] = 7
    ws.engram_lookback[1] = torch.tensor([11, 22, 33], dtype=torch.int32)

    # Save into state_slot 2, wipe slot 1, then restore into slot 3.
    ws.save_slot_state(slot=1, state_slot=2, position=95)
    ws.reset_slot(1)
    assert int(ws.swa_valid_start[1].item()) == 0
    assert int(ws.c2_pending_pos[3][1].item()) == -1

    ws.load_slot_state(slot=3, state_slot=2, position=95)
    assert int(ws.swa_early_valid_begin[3].item()) == 17
    assert int(ws.swa_early_valid_end[3].item()) == 95
    assert int(ws.swa_late_valid_begin[3].item()) == 20
    assert int(ws.swa_draft_valid_begin[3].item()) == 30
    assert int(ws.rng_counter[3].item()) == 7
    assert ws.engram_lookback[3].tolist() == [11, 22, 33]
    for lid, exp in enumerate(expected_swa):
        if lid >= cfg.num_hidden_layers:
            v_beg, v_end = 30, 95
        elif lid >= cfg.last_kv_source_layer_id:
            v_beg, v_end = 20, 95
        else:
            v_beg, v_end = 17, 95
        scale_base = ws.swa_ring_cap * 512
        for position in (v_beg, (v_beg + v_end) // 2, v_end - 1):
            r_slot = position % ws.swa_ring_cap
            assert torch.equal(
                ws.swa_rings[lid][3, r_slot * 512 : (r_slot + 1) * 512],
                exp[r_slot * 512 : (r_slot + 1) * 512],
            )
            assert torch.equal(
                ws.swa_rings[lid][3, scale_base + r_slot * 16 : scale_base + (r_slot + 1) * 16],
                exp[scale_base + r_slot * 16 : scale_base + (r_slot + 1) * 16],
            )
    assert torch.allclose(ws.c2_pending_latent[3][3], expected_c2_lat)
    assert torch.allclose(ws.c2_pending_gate[3][3], expected_c2_gate)
    assert int(ws.c2_pending_pos[3][3].item()) == 94

    # Loading at a mismatched position falls back to truncated-SWA valid_begin = valid_end = position.
    ws.load_slot_state(slot=2, state_slot=2, position=120, prev_tokens=(99, 100))
    assert int(ws.swa_early_valid_begin[2].item()) == 120
    assert int(ws.swa_early_valid_end[2].item()) == 120
    assert ws.engram_lookback[2].tolist() == [-1, 99, 100]
    ws.load_slot_state(slot=2, state_slot=2, position=120)
    assert ws.engram_lookback[2].tolist() == [-1, -1, -1]
    ws.load_slot_state(slot=2, state_slot=2, position=95, prev_tokens=(99, -1, 100))
    assert ws.engram_lookback[2].tolist() == [-1, 99, 100]

    # In-place truncate of a live slot preserves intact SWA ring entries [17, 64),
    # while truncating a cold slot (slot 0) resets SWA ranges to [64, 64).
    ws.truncate_slot(slot=3, position=64, prev_tokens=(5, 6, 7))
    assert int(ws.swa_early_valid_begin[3].item()) == 17
    assert int(ws.swa_early_valid_end[3].item()) == 64
    assert ws.engram_lookback[3].tolist() == [5, 6, 7]
    ws.truncate_slot(slot=0, position=64, prev_tokens=(5, 6, 7))
    assert int(ws.swa_early_valid_begin[0].item()) == 64
    assert int(ws.swa_early_valid_end[0].item()) == 64
    assert ws.engram_lookback[0].tolist() == [5, 6, 7]


def test_step_metadata_builder_prefill_decode_verify_draft_and_mixed() -> None:
    cfg = _mini_v41_config(page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    page_tables = {
        (0, KIND_MLA_LATENT): [2, 5],
        (0, KIND_INDEX_K): [2, 5],
        (1, KIND_MLA_LATENT): [7, 9],
        (1, KIND_INDEX_K): [7, 9],
    }

    # Prefill with 2 requests (lengths 4 and 3).
    positions, meta = builder.build(
        mode="prefill",
        member_slots=[0, 1],
        member_positions=[0, 0],
        member_query_lens=[4, 3],
        page_tables=page_tables,
    )
    assert positions.tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert meta.swa_metadata.num_decodes == 0
    assert meta.swa_metadata.num_prefill_tokens == 7
    assert meta.swa_metadata.query_spans.tolist() == [[0, 4, 0], [4, 3, 0]]
    assert meta.swa_metadata.row_requests.tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert meta.swa_metadata.req_slot_ids.tolist() == [0, 1]
    assert meta.swa_metadata.page_counts.tolist() == [2, 2]
    assert meta.swa_metadata.committed_tokens.tolist() == [0, 0]
    assert meta.swa_metadata.query_tiles is not None
    assert meta.swa_metadata.query_tiles.tolist() == [[0, 0, 4], [1, 4, 3]]
    assert meta.swa_metadata.prefill_swa_staging_rings is not None
    assert meta.swa_metadata.prefill_swa_staging_rings.shape[0] == 2
    # Layer 1 is C1 (rows_per_page=64): slot 0 uses phys page 2 -> slots 128..131.
    assert meta.mla_metadata_by_source[1].slot_mapping[:4].tolist() == [128, 129, 130, 131]
    # Layer 3 is C2 (rows_per_page=32): only odd positions close a pair -> [-1, 64, -1, 65].
    assert meta.mla_metadata_by_source[3].slot_mapping[:4].tolist() == [-1, 64, -1, 65]
    # Indexer metadata is a real DeepseekV32IndexerMetadata with prefill chunk info.
    idx1 = meta.indexer_metadata_by_source[1]
    assert isinstance(idx1, DeepseekV32IndexerMetadata)
    assert idx1.num_prefills == 2 and idx1.prefill is not None
    assert idx1.prefill.chunks[0].total_seq_lens == 7

    # Truncated SWA + Decode: slot 0 truncated at position 10, currently at position 12.
    ws.truncate_slot(0, position=10)
    _, dec_meta = builder.build(
        mode="decode",
        member_slots=[0],
        member_positions=[12],
        member_query_lens=[1],
        page_tables=page_tables,
    )
    assert dec_meta.swa_metadata.decode_swa_lens.tolist() == [3]  # positions 10, 11, 12
    assert dec_meta.indexer_metadata_by_source[1].decode is not None

    # Verify with M+1=4 tokens per request -> 2D per-token compressed context lens [B, 4].
    _, ver_meta = builder.build(
        mode="verify",
        member_slots=[0, 1],
        member_positions=[10, 20],
        member_query_lens=[4, 4],
        page_tables=page_tables,
    )
    ver_idx_c2 = ver_meta.indexer_metadata_by_source[3].decode
    assert ver_idx_c2 is not None
    assert ver_idx_c2.seq_lens.shape == (2, 4)

    # Mixed batch (1 decode + 1 prefill) populates both decode & prefill indexer metadata.
    _, mix_meta = builder.build(
        mode="mixed",
        member_slots=[0, 1],
        member_positions=[15, 0],
        member_query_lens=[1, 4],
        page_tables=page_tables,
        num_decodes_override=1,
    )
    mix_idx = mix_meta.indexer_metadata_by_source[1]
    assert mix_idx.num_decodes == 1 and mix_idx.num_prefills == 1
    assert mix_idx.decode is not None and mix_idx.prefill is not None
    assert mix_meta.swa_metadata.decode_view is not None
    assert mix_meta.swa_metadata.prefill_view is not None
    assert mix_meta.swa_metadata.decode_view.query_spans.tolist() == [[0, 1, 15]]
    assert mix_meta.swa_metadata.prefill_view.query_spans.tolist() == [[0, 4, 0]]


def test_deepseek_v41_engine_registry_and_dry_run_lifecycle() -> None:
    assert "deepseek_v41" in list_engines()
    cfg = _mini_v41_config(page_tokens=64)
    engine = create_engine(
        "deepseek_v41",
        config=cfg,
        rank=0,
        tp_size=1,
        max_seqs=4,
        max_batch_tokens=64,
        page_tokens=64,
        dry_run=True,
        device="cpu",
    )
    assert isinstance(engine, DeepSeekV41KeelEngine)
    with session(engine) as m:
        m.select()
        assert m.offer["identity"]["engine_name"] == "vllm-keel-deepseek-v41"
        assert m.offer["identity"]["model_id"] == "deepseek-flash"
        assert len(m.offer["kv_kinds"]) == 3
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), *mapped_pages()], batch(member())))
        first = m.pop()
        assert first.results[0].tokens == [11]
        m.submit(
            c.StepSubmit(
                2,
                [],
                batch(member(p.StepAction.DECODE, pos=1, producer=1), ExecMode.DECODE),
            )
        )
        assert m.pop().results[0].tokens == [12]
        m.submit(c.StepSubmit(3, [c.ReleaseOp(REF)]))
        assert m.pop().op_statuses[0].status == p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)


def test_checkpoint_name_mapping_for_main_and_draft() -> None:
    cfg = _mini_v41_config()
    mapper = make_checkpoint_mapper(cfg)
    dummy = torch.zeros(1)
    samples = [
        ("embed.weight", dummy),
        ("head.weight", dummy),
        ("layers.0.hc_attn_fn", dummy),
        ("layers.0.ffn.gate.bias", dummy),
        ("layers.0.ffn.shared_experts.w2.weight", dummy),
        ("layers.0.ffn.experts.3.w1.scale", dummy),
        ("layers.0.attn.wq_a.scale", dummy),
    ]
    mapped = {name for name, _ in mapper.apply(samples)}
    assert "embed_tokens.weight" in mapped
    assert "lm_head.weight" in mapped
    assert "layers.0.mhc.hc_attn_fn" in mapped
    assert "layers.0.ffn.gate.e_score_correction_bias" in mapped
    assert "layers.0.ffn.shared_experts.down_proj.weight" in mapped
    assert "layers.0.ffn.experts.3.w1.weight_scale" in mapped
    assert "layers.0.attn.wq_a.weight_scale_inv" in mapped


def test_vision_prefetch_and_chunked_media_injection():
    eng = dry_engine(enable_vision=True)
    with session(eng) as m:
        m.select()
        m.bind()
        fd = create_sealed_memfd("rgb", 4096)
        m.fds.append(fd)
        attach = AuxBufferAttach(9, 1, "media-input", 4096, p.AccessRights(True, False))
        m.call("attach_buffer", "buffer_attached", [fd], **attach.to_dict())
        m.activate()
        task = media_task(eng.registry, 1)
        m.submit(task)
        assert m.pop().items[0].status == p.AuxItemStatus.OK
        key = task.artifact_keys[0]
        for i in range(2):
            span = c.ArtifactSpan(key.artifact_id, 0, 2, 2 * i, 2)
            raw = extension(
                eng.registry,
                "member",
                "std.artifact_span",
                c.encode_std_artifact_spans([span]),
            )
            entry = replace(
                member(pos=2 * i, length=2),
                flags=MEMBER_FLAG_SAMPLE if i else 0,
                ext_len=len(raw),
            )
            ops = (
                [acquire(spec=replace(SPEC, prompt_len=4)), *mapped_pages()]
                if not i
                else []
            )
            m.submit(
                c.StepSubmit(
                    i + 2, ops, replace(batch(entry, ExecMode.CHUNKED_PREFILL), ext=raw)
                )
            )
            result = m.pop().results[0]
            assert (
                result.committed_pos == 2 * (i + 1)
                and result.status == p.MemberStatus.OK
            )
        m.submit(replace(task, ticket=4, input_slices=[], metadata=b""))
        assert m.pop().items[0].status == p.AuxItemStatus.EVICTED
        m.call("shutdown", "shutdown_ack", drain=True)


def test_engram_mixed_reorder_and_late_row_slicing():
    from vllm.keel.models.deepseek_v41.engine import _build_engram_row_indices
    from vllm.keel.models.deepseek_v41.kernel_types import StepEngramRef

    ref = StepEngramRef(0, 1, 1, 1, 256, 10, 0, 2640, 2640, 10)
    assert ref.bytes_per_head() == 264
    assert _build_engram_row_indices(
        ref,
        ordered_spans=[(7, 4, 0, 3), (2, 0, 3, 2)],
        total_acquired_tokens=10,
        total_all_tokens=7,
        total_valid_tokens=5,
    ) == [7, 8, 9, 2, 3]
    eng = dry_engine()
    eng.load_weights()
    eng.select(plan(eng.offer(NONCE)))
    payload = struct.pack("<8I4Q", 0, 1, 1, 1, 1, 256, 10, 0, 0, 2640, 2640, 10)
    raw = extension(eng.registry, "step", "vendor.deepseek_v41.engram", payload)
    assert eng.registry.decode(raw, "step") == {"vendor.deepseek_v41.engram": payload}
    with pytest.raises(ValueError):
        eng.registry.decode(raw, "member")
    eng.shutdown()


def test_engine_extra_sampling_truncate_rng_and_spec_verify_early_stop():
    eng = dry_engine()
    with session(eng) as m:
        m.select()
        m.bind()
        m.activate()
        ext = extension(
            eng.registry, "generation", "std.min_p", c.encode_std_min_p(0.25)
        )
        spec = replace(SPEC, ext=ext, stop_token_ids=[12])
        m.submit(
            c.StepSubmit(1, [acquire(spec=spec), *mapped_pages()], batch(member()))
        )
        assert m.pop().results[0].tokens == [11]
        assert eng.slots.get(0).min_p == 0.25
        m.submit(
            c.StepSubmit(
                2,
                [],
                batch(member(p.StepAction.DECODE, pos=1, producer=1), ExecMode.DECODE),
            )
        )
        assert m.pop().results[0].finish_reason == FinishReason.STOP
        rewind = c.RestoreOp(REF, 1, 0, 0, 0, 8, 73, 0)
        m.submit(c.StepSubmit(3, [rewind]))
        assert m.pop().op_statuses[0].status == p.OpStatusKind.OK
        assert eng.slots.get(0).sampling.seed == 73 and eng.slots.get(0).generated == 0
        m.call("shutdown", "shutdown_ack", drain=True)


def test_coordinator_and_tp_worker_fd_cleanup_and_idle_timeout():
    count = lambda: len(os.listdir("/proc/self/fd"))
    before = count()
    with session(DummyModelEngine()) as m:
        m.select()
        fd = create_sealed_memfd("short", 128)
        m.fds.append(fd)
        spec = AuxBufferAttach(1, 1, "media-input", 4096, p.AccessRights(True, False))
        reply = m.call("attach_buffer", "error", [fd], **spec.to_dict())
        assert reply["mutation_status"] == "unapplied"
    assert count() == before


def test_tp2_binary_run_batch_and_fault_propagation():
    with session(TpEngineProxy("dummy", 2)) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), pages()], batch(member())))
        assert m.pop().results[0].tokens
        m.submit(c.StepSubmit(2, [c.ReleaseOp(c.SlotRef(0, 42))]))
        assert m.pop().op_statuses[0].status != p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)


def test_thinking_budget_grammar_and_logprobs_in_engine():
    eng = dry_engine()
    eng.load_weights()
    offer = eng.offer(NONCE)
    reg = Registry(offer["extensions"] + [descriptor("std.constraint", "generation")])
    ext = extension(
        reg, "generation", "vendor.deepseek_v41.reasoning", struct.pack("<III", 1, 77, 2)
    )
    ext += extension(reg, "generation", "std.scores", struct.pack("<HBBI", 3, 1, 1, 0))
    ext += extension(
        reg,
        "generation",
        "std.constraint",
        struct.pack("<BBBBIII16s", 1, 1, 0, 0, 0xFFFFFFFF, 0, 0, b"\x00" * 16),
    )
    caps = dict(offer["generation"], supports_constraints=["json_object"])
    pol = policy(replace(SPEC, ext=ext), reg, 256, caps)
    assert pol.constraint is not None and pol.constraint["type"] == "json_object"
    assert pol.starts_in_reasoning
    assert (
        pol.thinking_budget == 2
        and pol.thinking_end_token_id == 77
        and pol.logprobs == 3
    )
    with pytest.raises(ValueError):
        policy(
            replace(SPEC, ext=ext),
            reg,
            256,
            dict(offer["generation"], supports_constraints=[]),
        )
    eng.shutdown()


def test_static_engram_graph_buffers_copy_and_bind() -> None:
    import dataclasses

    from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
    from vllm.keel.models.deepseek_v41.engram import KeelEngramController
    from vllm.keel.models.deepseek_v41.kernel_types import StepEngramRef
    from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    cfg = dataclasses.replace(
        _mini_v41_config(page_tokens=64),
        engram_layer_ids=(1, 3),
        engram_raw_config={
            "engram_max_ngram_size": 3,
            "engram_n_heads": 1,
            "engram_head_dim": 64,
        },
    )
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu")
    )
    bufs = StaticGraphStepBuffers(
        mode="decode",
        bucket_reqs=4,
        cfg=cfg,
        workspace=ws,
        ctx_regime=0,
        enable_engram=True,
        engram_n_hash_cols=2,
        engram_head_dim=64,
    )
    assert bufs.engram_rows is not None
    assert bufs.engram_mask is not None
    assert tuple(bufs.engram_rows.shape) == (len(cfg.engram_layer_ids), 4, 2 * 64)
    assert tuple(bufs.engram_mask.shape) == (4,)

    # Stage 2 active decode tokens in BF16 format into a memfd and copy into static bucket=4 buffers.
    fd = memfd_create("test_static_engram")
    os.ftruncate(fd, 65536)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK)
    staging = AuxSharedBufferMapping(fd, 65536, readonly=False, close_fd=True)
    try:
        n_layers = len(cfg.engram_layer_ids)
        rows = torch.ones((n_layers, 2, 2, 64), dtype=torch.bfloat16) * 3.0
        raw = rows.view(torch.uint8).reshape(-1)
        staging.uint8_tensor()[0:2] = torch.tensor([1, 0], dtype=torch.uint8)
        staging.uint8_tensor()[64 : 64 + raw.numel()] = raw

        ref = StepEngramRef(
            format=1,  # Bf16
            buf_id=1,
            num_layers=n_layers,
            n_hash_cols=2,
            head_dim=64,
            num_tokens=2,
            rows_offset=64,
            rows_byte_len=int(raw.numel()),
            mask_offset=0,
            mask_byte_len=2,
        )
        ctrl = KeelEngramController(
            cfg,
            None,
            max_batch_tokens=64,
            device=torch.device("cpu"),
        )
        ctrl.copy_into_static_buffers(
            ref,
            staging,
            bufs.engram_rows,
            bufs.engram_mask,
            num_reqs=2,
        )
        assert bufs.engram_mask.tolist() == [True, False, False, False]
        assert float(bufs.engram_rows[0, 0, 0].item()) == 3.0
        assert float(bufs.engram_rows[0, 2, 0].item()) == 0.0

        # bind_static_inputs binds fixed-address tensors without touching host staging.
        ctrl.bind_static_inputs(bufs.engram_rows, bufs.engram_mask)
        assert ctrl._active_rows is not None
        assert ctrl._active_mask is not None
        assert ctrl._active_rows.data_ptr() == bufs.engram_rows.data_ptr()
        assert ctrl._active_mask.data_ptr() == bufs.engram_mask.data_ptr()
    finally:
        staging.close()


def test_slave_kv_budget_override() -> None:
    from vllm.keel.cli import build_parser

    parser = build_parser()
    args = ["--model-impl", "deepseek_v41"]
    assert parser.parse_args(args).available_kv_bytes is None
    override = parser.parse_args(args + ["--available-kv-bytes", "1234"])
    assert override.available_kv_bytes == 1234


def test_stale_frontier_cut_identifies_failed_save_without_losing_slot(monkeypatch, caplog):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER", "1")
    with session(dry_engine(enable_draft=False)) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), *mapped_pages()], batch(member())))
        assert m.pop().results[0].committed_pos == 1
        target = c.SaveTarget(2, FIXED, 0, 3, 1, 0, 0)
        m.submit(c.StepSubmit(2, [c.SaveOp(REF, 0, False, [target])]))
        status = m.pop().op_statuses[0]
        assert (status.op_index, status.fault_code) == (0, 7)
        assert "op=SaveOp" in caplog.text
        assert "cursor=1 cut=0" in caplog.text
        m.submit(c.StepSubmit(3, [c.SaveOp(REF, 1, False, [target]), c.ReleaseOp(REF)]))
        assert all(x.status == p.OpStatusKind.OK for x in m.pop().op_statuses)


def test_reusable_frontier_uses_new_request_sampling(monkeypatch):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER", "1")
    engine = dry_engine(enable_draft=False)
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), *mapped_pages()], batch(member())))
        assert m.pop().results[0].tokens
        target = c.SaveTarget(2, FIXED, 0, 3, 1, 0, 0)
        m.submit(c.StepSubmit(2, [c.SaveOp(REF, 1, False, [target]), c.ReleaseOp(REF)]))
        assert all(x.status == p.OpStatusKind.OK for x in m.pop().op_statuses)
        ref = c.SlotRef(0, 2)
        spec = replace(SPEC, seed=89, prompt_len=2)
        load = c.RestoreOp(
            ref,
            2,
            1,
            1,
            0,
            8,
            89,
            0,
            snapshots=[c.SnapshotRef(2, FIXED, 0, 3, 1, 0, 0)],
        )
        m.submit(
            c.StepSubmit(
                3,
                [acquire(ref, spec), *mapped_pages(ref), load],
                batch(replace(member(ref=ref, pos=1), protected_prefix_end=1)),
            )
        )
        done = m.pop()
        assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
        assert done.results[0].status == p.MemberStatus.OK and done.results[0].tokens
        for ticket, handoff in [(4, False), (6, True)]:
            stale = c.SlotRef(1, ticket)
            wrong_cut = replace(load, slot_ref=stale, cursor_c=2, handoff=handoff)
            m.submit(c.StepSubmit(ticket, [acquire(stale, spec), wrong_cut]))
            statuses = m.pop().op_statuses
            assert [s.status for s in statuses] == [
                p.OpStatusKind.OK,
                p.OpStatusKind.FAILED,
            ]
            assert engine.slots.get(stale.slot).position == 0
            m.submit(c.StepSubmit(ticket + 1, [c.ReleaseOp(stale)]))
            assert m.pop().op_statuses[0].status == p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)
