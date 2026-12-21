# SPDX-License-Identifier: Apache-2.0
"""Prefill and decode scheduling across engine handoffs."""

from __future__ import annotations

import struct
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
import torch

from tests.keel.helpers.contracts import extension, media_task
from tests.keel.helpers.coordinator import (
    FIXED,
    NONCE,
    REF,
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
    ExecMode,
)
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_SWA_STATE,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams


def _tiny_cfg(*, page_tokens: int = 64, sliding_window: int = 128) -> DeepSeekV41Config:
    raw = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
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
            "sliding_window": sliding_window,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [3, 4, 5],
            "dspark_markov_rank": 16,
            "engram_layer_ids": [],
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4",
            },
        },
    }
    return DeepSeekV41Config.from_dict(raw, page_tokens=page_tokens)


def test_truncate_slot_preserves_intact_live_swa_ring_and_clears_cold_or_out_of_ring() -> None:
    cfg = _tiny_cfg(sliding_window=128)
    ws = DeepSeekV41Workspace(
        cfg,
        max_seqs=4,
        max_batch_tokens=256,
        device=torch.device("cpu"),
        include_draft=True,
    )

    # 1. Cold slot (cur_beg=0, cur_end=0) -> truncate to 192 sets empty [192, 192).
    ws.truncate_slot(0, 192, prev_tokens=(10, 11, 12))
    assert int(ws.swa_early_valid_begin[0].item()) == 192
    assert int(ws.swa_early_valid_end[0].item()) == 192
    assert int(ws.swa_late_valid_begin[0].item()) == 192
    assert int(ws.swa_late_valid_end[0].item()) == 192
    assert int(ws.swa_draft_valid_begin[0].item()) == 192
    assert int(ws.swa_draft_valid_end[0].item()) == 192
    assert ws.engram_lookback[0].tolist() == [10, 11, 12]

    # 2. Live slot at [392, 520) (ring_cap=160 -> physical ring intact for [360, 520)):
    #    In-place rollback by 3 tokens to 517 preserves [392, 517) (125 live tokens!).
    for beg_t, end_t in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        beg_t[1] = 392
        end_t[1] = 520
    ws.c2_pending_pos[3][1] = 519
    ws.truncate_slot(1, 517, prev_tokens=(20, 21, 22))
    assert int(ws.swa_early_valid_begin[1].item()) == 392
    assert int(ws.swa_early_valid_end[1].item()) == 517
    assert int(ws.swa_late_valid_begin[1].item()) == 392
    assert int(ws.swa_late_valid_end[1].item()) == 517
    assert int(ws.swa_draft_valid_begin[1].item()) == 392
    assert int(ws.swa_draft_valid_end[1].item()) == 517
    assert int(ws.c2_pending_pos[3][1].item()) == -1

    # 3. Live slot at [200, 520) rolled back beyond physical ring overwrite floor (520 - ring_cap):
    #    Rollback strictly below ring_floor collapses cleanly to empty [pos, pos).
    ring_floor = 520 - ws.swa_ring_cap
    beyond_pos = ring_floor - 10
    ws.swa_early_valid_begin[2] = 200
    ws.swa_early_valid_end[2] = 520
    ws.truncate_slot(2, beyond_pos)
    assert int(ws.swa_early_valid_begin[2].item()) == beyond_pos
    assert int(ws.swa_early_valid_end[2].item()) == beyond_pos

    # 4. Live slot at [200, 520) rolled back within ring floor to ring_floor + 40:
    #    Preserves [ring_floor, ring_floor + 40) (clamped safely to physical ring floor).
    within_pos = ring_floor + 40
    ws.swa_early_valid_begin[3] = 200
    ws.swa_early_valid_end[3] = 520
    ws.truncate_slot(3, within_pos)
    assert int(ws.swa_early_valid_begin[3].item()) == ring_floor
    assert int(ws.swa_early_valid_end[3].item()) == within_pos


def test_capabilities_expose_swa_replay_and_filter_spec_verify_buckets() -> None:
    cfg = _tiny_cfg(page_tokens=64, sliding_window=128)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=512,
        max_batch_tokens=256,
        dry_run=True,
        enable_draft=True,
        device="cpu",
    )
    eng.load_weights()
    offer = eng.offer(NONCE)
    assert eng.cfg.sliding_window == 128
    assert (
        next(iter(offer["execution_options"][0]["speculation"].values()))["max_width"]
        == 5
    )
    verify_buckets = [
        b for b in eng._default_buckets() if b.mode == ExecMode.SPEC_VERIFY
    ]
    assert len(verify_buckets) == 1 and max(verify_buckets[0].rows) == 128


def test_batched_save_state_and_restore():
    from vllm.keel.models.dummy import DummyModelEngine

    with session(DummyModelEngine()) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire(), pages()], batch(member())))
        tok = m.pop().results[0].tokens[0]
        target = c.SaveTarget(2, FIXED, 0, 3, 1, 0, 0)
        snap = c.SnapshotRef(2, FIXED, 0, 3, 1, 0, 0)
        op = c.RestoreOp(
            REF,
            1,
            1,
            0,
            1,
            8,
            16,
            0,
            pending_token=tok,
            handoff=True,
            snapshots=[snap],
            history_tokens=[tok],
        )
        m.submit(c.StepSubmit(2, [c.SaveOp(REF, 1, True, [target]), op]))
        assert [x.status for x in m.pop().op_statuses] == [p.OpStatusKind.OK] * 2
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.parametrize("count", [1, 3])
def test_single_and_batch_prefetch_media_reject_invalid_buffer(count):
    eng = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=4, dry_run=True, enable_vision=True, device="cpu"
    )
    eng.load_weights()
    eng.select(plan(eng.offer(NONCE)))
    try:
        cmd = media_task(eng.registry, count)
        result = eng.run_aux(cmd)
        assert result.readers_released and len(result.items) == count
        assert all(x.status == p.AuxItemStatus.FAILED for x in result.items)
        assert not eng.artifacts
    finally:
        eng.shutdown()


def test_prefix_replay_warms_swa_window_with_cached_kv_write_protection() -> None:
    cfg = _tiny_cfg(page_tokens=64, sliding_window=128)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=2,
        max_batch_tokens=256,
        dry_run=True,
        enable_draft=False,
        device="cpu",
    )
    eng.load_weights()
    assert eng.workspace is not None

    # Attach synthetic MLA & Indexer KV pools (4 pages) with sentinel bytes on cached pages 0..2.
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla = torch.full((4, rpp * cfg.mla_bytes_per_token), 0x5A, dtype=torch.uint8)
        idx = torch.full(
            (4, rpp * cfg.index_k_bytes_per_token), 0xA5, dtype=torch.uint8
        )
        mla_parts.append(mla)
        idx_parts.append(idx)
    eng.workspace.bind_mla_latent_pool(mla_parts)
    eng.workspace.bind_index_k_pool(idx_parts)
    from tests.keel.helpers.contracts import admit_graph_slot, init_graph_slots
    from vllm.keel.runtime.extensions import Registry

    offer = eng.offer(NONCE)
    init_graph_slots(eng, 4)
    eng.plan = plan(offer)
    eng.registry = Registry(offer["extensions"])
    prompt = [i % 200 + 1 for i in range(200)]
    ops = admit_graph_slot(0, SamplingParams(), [0, 1, 2, 3], 4)
    ops[0] = replace(ops[0], spec=replace(ops[0].spec, prompt_len=200))
    raw = extension(
        eng.registry,
        "restore",
        "vendor.deepseek_v41.engram_lookback",
        struct.pack("<QI3I", 72, 3, *prompt[69:72]),
    )
    ops.append(c.RestoreOp(REF, 200, 72, 192, 0, 4, 1, 0, ext=raw))
    raw = extension(
        eng.registry,
        "member",
        "vendor.deepseek_v41.prefill",
        struct.pack("<IIQQ", 3, 0, 60, 60),
    )
    m = replace(member(pos=72, length=128), ext_len=len(raw), protected_prefix_end=192)
    step = replace(batch(m, tokens=prompt[72:]), ext=raw)
    done = eng.run_batch(c.StepSubmit(1, ops, step))
    assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
    res = done.results[0]
    assert (
        res.status == p.MemberStatus.OK
        and res.committed_pos == 200
        and len(res.tokens) == 1
    )

    # Full 128-token SWA window [72, 200) is now warmed up!
    assert int(eng.workspace.swa_early_valid_begin[0].item()) == 72
    assert int(eng.workspace.swa_early_valid_end[0].item()) == 200
    assert int(eng.workspace.swa_late_valid_begin[0].item()) == 72
    assert int(eng.workspace.swa_late_valid_end[0].item()) == 200

    # Shared cached pages 0, 1, 2 remain 100% untouched (sentinel bytes intact)!
    for mla in mla_parts:
        assert bool((mla[:3] == 0x5A).all().item())
    for idx in idx_parts:
        assert bool((idx[:3] == 0xA5).all().item())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_truncate_and_batched_save_load_state_roundtrip() -> None:
    cfg = _tiny_cfg(page_tokens=64, sliding_window=128)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=4,
        max_batch_tokens=256,
        dry_run=True,
        enable_draft=True,
        device="cuda:0",
    )
    eng.load_weights()
    assert eng.workspace is not None
    ws = eng.workspace

    # Bind host-pinned snapshot pool (simulates PD handoff staging pool).
    snap_pool = torch.zeros(
        (4, ws.snapshot_layout.total_bytes), dtype=torch.uint8, pin_memory=True
    )
    ws.bind_swa_state_pool(snap_pool)
    eng._attached_pools[3] = MagicMock()
    eng._pool_by_kind[KIND_SWA_STATE] = 3

    # Populate two live slots on CUDA with distinct SWA patterns & valid ranges.
    for slot, pos_end, pat_byte in ((0, 200, 0x33), (1, 300, 0x77)):
        ws.swa_early_valid_begin[slot] = pos_end - 128
        ws.swa_early_valid_end[slot] = pos_end
        ws.swa_late_valid_begin[slot] = pos_end - 128
        ws.swa_late_valid_end[slot] = pos_end
        ws.swa_draft_valid_begin[slot] = pos_end - 128
        ws.swa_draft_valid_end[slot] = pos_end
        for ring in ws.swa_rings:
            ring[slot].fill_(pat_byte)
        ws.c2_pending_pos[3][slot] = pos_end - 1

    # In-place CUDA truncate_slot rollback by 4 tokens preserves live ring [pos_end-128, pos_end-4).
    ws.truncate_slot(0, 196, prev_tokens=(1, 2, 3))
    assert int(ws.swa_early_valid_begin[0].item()) == 72
    assert int(ws.swa_early_valid_end[0].item()) == 196
    assert int(ws.swa_late_valid_begin[0].item()) == 72
    assert int(ws.swa_late_valid_end[0].item()) == 196
    assert int(ws.c2_pending_pos[3][0].item()) == -1

    ws.reset_slots_batch([0, 1, 2, 3])
    # Re-establish live metadata & ring patterns after AcquireOp reset.
    ws.swa_early_valid_begin[0] = 72
    ws.swa_early_valid_end[0] = 196
    ws.swa_late_valid_begin[0] = 72
    ws.swa_late_valid_end[0] = 196
    ws.swa_draft_valid_begin[0] = 72
    ws.swa_draft_valid_end[0] = 196
    ws.swa_early_valid_begin[1] = 172
    ws.swa_early_valid_end[1] = 300
    ws.swa_late_valid_begin[1] = 172
    ws.swa_late_valid_end[1] = 300
    ws.swa_draft_valid_begin[1] = 172
    ws.swa_draft_valid_end[1] = 300
    for ring in ws.swa_rings:
        ring[0].fill_(0x33)
        ring[1].fill_(0x77)

    for i, pos in enumerate([196, 300]):
        ws.save_slot_state(i, i, pos, sync=False)
    torch.cuda.current_stream().synchronize()
    for i, pos in enumerate([196, 300]):
        ws.load_slot_state(i + 2, i, pos)
    assert int(ws.swa_early_valid_begin[2].item()) == 72
    assert int(ws.swa_early_valid_end[2].item()) == 196
    assert int(ws.swa_early_valid_begin[3].item()) == 172
    assert int(ws.swa_early_valid_end[3].item()) == 300
    for ring in ws.swa_rings:
        scale_base = ws.swa_ring_cap * 512
        for position in (72, 134, 195):
            r_slot = position % ws.swa_ring_cap
            assert bool(
                (ring[2, r_slot * 512 : (r_slot + 1) * 512] == 0x33).all().item()
            )
            assert bool(
                (
                    ring[2, scale_base + r_slot * 16 : scale_base + (r_slot + 1) * 16]
                    == 0x33
                )
                .all()
                .item()
            )
        for position in (172, 236, 299):
            r_slot = position % ws.swa_ring_cap
            assert bool(
                (ring[3, r_slot * 512 : (r_slot + 1) * 512] == 0x77).all().item()
            )
            assert bool(
                (
                    ring[3, scale_base + r_slot * 16 : scale_base + (r_slot + 1) * 16]
                    == 0x77
                )
                .all()
                .item()
            )
