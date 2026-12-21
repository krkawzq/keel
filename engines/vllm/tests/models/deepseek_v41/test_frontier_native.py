# SPDX-License-Identifier: Apache-2.0
"""Native KV frontier restore, isolation and speculative decoding."""

from __future__ import annotations

import struct
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.keel.ipc.protocol import MEMBER_FLAG_SAMPLE, ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.graph_precapture import precapture_engine_cuda_graphs
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepBucket,
    StepMember,
)
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
    compute_frontier_group_bounds,
)
from vllm.keel.runtime.extensions import SamplingParams

CUDA_OK = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 9
REQUIRES_SM90 = pytest.mark.skipif(
    not CUDA_OK, reason="SM90a Hopper GPU with compiled keel_deepseek_v41 _C.so required"
)


def _flash_cfg(*, vocab_size: int = 256, hidden_size: int = 5120) -> DeepSeekV41Config:
    """Flash exact layer geometry: 40 main + 3 draft, C2={2,8,14}, C1={20}, B=64, W=128."""
    compress_ratios = tuple(2 if lid < 20 else 1 for lid in range(40))
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=40,
        num_attention_heads=64,
        q_lora_rank=1536,
        o_lora_rank=512,
        o_groups=4,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=16384,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=4,
        compress_ratios=compress_ratios,
        kv_source_layer_ids=(2, 8, 14, 20),
        index_source_layer_ids=(2, 8, 14, 20),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer_id=20,
        candidate_topk_blocks=64,
        candidate_block_size=32,
        n_routed_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=1024,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp4",
        weight_block_size=(32, 32),
        engram_layer_ids=(),
        engram_raw_config={},
        num_draft_layers=3,
        dspark_target_layer_ids=(14, 27, 40),
        dspark_n_routed_experts=8,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=64,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=4,
    )


def _unique_swa_row_bytes(lid: int, pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic unique non-zero 512B data + 16B scale for (layer_id, abs_pos)."""
    d_idx = torch.arange(ops.SWA_DATA_BYTES, dtype=torch.int64, device=device)
    data = ((lid * 131 + pos * 37 + d_idx * 17 + 11) % 251 + 1).to(torch.uint8)
    s_idx = torch.arange(ops.SWA_SCALE_BYTES, dtype=torch.int64, device=device)
    # Valid UE8M0 exponents in [120, 135] (non-zero, well-behaved finite scales).
    scale = (120 + ((lid * 29 + pos * 13 + s_idx * 7 + 3) % 16)).to(torch.uint8)
    return data, scale


def _populate_ring_range(
    ws: DeepSeekV41Workspace,
    slot: int,
    layer_ids: range | list[int],
    pos_begin: int,
    pos_end: int,
) -> None:
    """Fill unique per-(layer, pos) data & scales into ws.swa_rings for [pos_begin, pos_end)."""
    ring_cap = ws.swa_ring_cap
    scale_base = ring_cap * ops.SWA_DATA_BYTES
    for lid in layer_ids:
        ring = ws.swa_rings[lid][slot]
        for pos in range(pos_begin, pos_end):
            r_slot = pos % ring_cap
            d, s = _unique_swa_row_bytes(lid, pos, ws.device)
            ring[r_slot * ops.SWA_DATA_BYTES : (r_slot + 1) * ops.SWA_DATA_BYTES].copy_(d)
            ring[
                scale_base + r_slot * ops.SWA_SCALE_BYTES : scale_base + (r_slot + 1) * ops.SWA_SCALE_BYTES
            ].copy_(s)


def _populate_c2_pending(
    ws: DeepSeekV41Workspace,
    slot: int,
    pending_pos: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Fill unique non-zero FP32 latent & gate for all 3 C2 source layers."""
    ref: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for lid in ws.c2_layer_ids:
        idx = torch.arange(ws.cfg.head_dim, dtype=torch.float32, device=ws.device)
        lat = (lid + 1) * 0.1 + (pending_pos % 97) * 0.01 + idx * 1e-3 + 0.5
        gate = -(lid + 1) * 0.05 + (pending_pos % 53) * 0.02 - idx * 5e-4 - 0.25
        ws.c2_pending_latent[lid][slot].copy_(lat)
        ws.c2_pending_gate[lid][slot].copy_(gate)
        ws.c2_pending_pos[lid][slot] = int(pending_pos)
        ref[lid] = (lat.clone(), gate.clone())
    return ref


def _poison_slot_rings_and_state(
    ws: DeepSeekV41Workspace,
    slot: int,
    *,
    poison_byte: int = 0xA5,
    rng_counter_val: int = 77777,
) -> None:
    """Fill a destination slot with non-zero poison in rings, C2, scratch, lookback, and RNG."""
    for ring in ws.swa_rings:
        ring[slot].fill_(poison_byte)
    ws.swa_early_valid_begin[slot] = 9999
    ws.swa_early_valid_end[slot] = 9999
    ws.swa_late_valid_begin[slot] = 9999
    ws.swa_late_valid_end[slot] = 9999
    ws.swa_draft_valid_begin[slot] = 9999
    ws.swa_draft_valid_end[slot] = 9999
    ws.rng_counter[slot] = rng_counter_val
    ws.engram_lookback[slot].fill_(4242)
    for lid in ws.c2_layer_ids:
        ws.c2_pending_latent[lid][slot].fill_(123.5)
        ws.c2_pending_gate[lid][slot].fill_(-456.25)
        ws.c2_pending_pos[lid][slot] = 31337
        ws.c2_pending_scratch_pos[lid][slot] = 31339


def _assert_ring_matches_range_and_poison(
    ws: DeepSeekV41Workspace,
    slot: int,
    layer_ids: range | list[int],
    expected_beg: int,
    expected_end: int,
    *,
    poison_byte: int = 0xA5,
) -> None:
    """Assert every valid position has exact unique bytes and EVERY other ring slot retains poison."""
    ring_cap = ws.swa_ring_cap
    scale_base = ring_cap * ops.SWA_DATA_BYTES
    valid_ring_slots = {p % ring_cap: p for p in range(expected_beg, expected_end)}
    poison_data = torch.full((ops.SWA_DATA_BYTES,), poison_byte, dtype=torch.uint8, device=ws.device)
    poison_scale = torch.full((ops.SWA_SCALE_BYTES,), poison_byte, dtype=torch.uint8, device=ws.device)

    for lid in layer_ids:
        ring = ws.swa_rings[lid][slot]
        for r_slot in range(ring_cap):
            d_slice = ring[r_slot * ops.SWA_DATA_BYTES : (r_slot + 1) * ops.SWA_DATA_BYTES]
            s_slice = ring[
                scale_base + r_slot * ops.SWA_SCALE_BYTES : scale_base + (r_slot + 1) * ops.SWA_SCALE_BYTES
            ]
            if r_slot in valid_ring_slots:
                exp_d, exp_s = _unique_swa_row_bytes(lid, valid_ring_slots[r_slot], ws.device)
                assert torch.equal(d_slice, exp_d), f"Data mismatch lid={lid} pos={valid_ring_slots[r_slot]}"
                assert torch.equal(s_slice, exp_s), f"Scale mismatch lid={lid} pos={valid_ring_slots[r_slot]}"
            else:
                assert torch.equal(d_slice, poison_data), f"Poison clobbered in data lid={lid} r_slot={r_slot}"
                assert torch.equal(s_slice, poison_scale), f"Poison clobbered in scale lid={lid} r_slot={r_slot}"


def _make_workspace_with_pool(
    cfg: DeepSeekV41Config,
    *,
    max_seqs: int = 4,
    num_state_slots: int = 4,
    device: torch.device,
) -> DeepSeekV41Workspace:
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=max_seqs, max_batch_tokens=512, device=device, include_draft=True
    )
    pool = torch.full(
        (num_state_slots, ws.snapshot_layout.total_bytes),
        0xD3,
        dtype=torch.uint8,
        device=device,
    )
    ws.bind_swa_state_pool(pool)
    return ws


# =============================================================================
# K1 Tests: Per-group Clipped SWA Restore, Metadata/C2, Zero-Unused, Parity
# =============================================================================


@pytest.mark.gpu
@REQUIRES_SM90
def test_exact_cut_f8255_c8255_p8287_and_native_vs_ref_parity() -> None:
    """Vector 1: F=8255, C=8255, P=8287 -> 43 layers [8127, 8255), C2 pending=8254, RNG untouched."""
    assert ops.has_native_op("frontier_load_meta_c2")
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = _make_workspace_with_pool(cfg, max_seqs=4, device=device)
    assert ws.swa_ring_cap == 192
    assert ws.snapshot_layout.total_bytes == 2_918_720

    # Populate source slot 0 at F=8255 with full 128-row window [8127, 8255) and C2 pending=8254.
    _populate_ring_range(ws, 0, range(43), 8127, 8255)
    ws.swa_early_valid_begin[0] = 8127
    ws.swa_early_valid_end[0] = 8255
    ws.swa_late_valid_begin[0] = 8127
    ws.swa_late_valid_end[0] = 8255
    ws.swa_draft_valid_begin[0] = 8127
    ws.swa_draft_valid_end[0] = 8255
    ws.rng_counter[0] = 987654
    ws.update_engram_lookback(0, [11, 22, 33])
    c2_ref = _populate_c2_pending(ws, 0, 8254)

    ws.save_slot_state(0, state_slot=0, position=8255, sync=True, zero_unused=True)
    snap_before = ws.swa_state_pool[0].clone()

    early_r, late_r, draft_r = compute_frontier_group_bounds(
        cut_pos=8255,
        prompt_len=8287,
        saved_early=(8127, 8255),
        saved_late=(8127, 8255),
        saved_draft=(8127, 8255),
    )
    assert early_r == (8127, 8255)
    assert late_r == (8127, 8255)
    assert draft_r == (8127, 8255)

    # Restore via native frontier_load_meta_c2 into slot 1, and pure-Python ref into slot 2.
    _poison_slot_rings_and_state(ws, 1, poison_byte=0xA5, rng_counter_val=11111)
    _poison_slot_rings_and_state(ws, 2, poison_byte=0xA5, rng_counter_val=22222)
    ws.load_frontier_state(
        1,
        state_slot=0,
        early_range=early_r,
        late_range=late_r,
        draft_range=draft_r,
        copy_c2_pending=True,
        expected_c2_pos=8254,
        prev_tokens=(901, 902, 903),
        use_native_meta=True,
    )
    ws.load_frontier_state(
        2,
        state_slot=0,
        early_range=early_r,
        late_range=late_r,
        draft_range=draft_r,
        copy_c2_pending=True,
        expected_c2_pos=8254,
        prev_tokens=(901, 902, 903),
        use_native_meta=False,
    )
    torch.cuda.synchronize()

    # Source snapshot is strictly read-only.
    assert torch.equal(ws.swa_state_pool[0], snap_before)

    # Native and pure-Python reference match bit-for-bit across all 43 rings, bounds, C2, lookback.
    for slot_id, exp_rng in ((1, 11111), (2, 22222)):
        assert int(ws.swa_early_valid_begin[slot_id].item()) == 8127
        assert int(ws.swa_early_valid_end[slot_id].item()) == 8255
        assert int(ws.swa_late_valid_begin[slot_id].item()) == 8127
        assert int(ws.swa_late_valid_end[slot_id].item()) == 8255
        assert int(ws.swa_draft_valid_begin[slot_id].item()) == 8127
        assert int(ws.swa_draft_valid_end[slot_id].item()) == 8255
        assert int(ws.rng_counter[slot_id].item()) == exp_rng
        assert ws.engram_lookback[slot_id].cpu().tolist() == [901, 902, 903]
        assert ws._engram_lookback_host[slot_id] == [901, 902, 903]
        _assert_ring_matches_range_and_poison(ws, slot_id, range(43), 8127, 8255, poison_byte=0xA5)
        for lid in ws.c2_layer_ids:
            assert int(ws.c2_pending_pos[lid][slot_id].item()) == 8254
            assert int(ws.c2_pending_scratch_pos[lid][slot_id].item()) == -1
            assert torch.equal(ws.c2_pending_latent[lid][slot_id], c2_ref[lid][0])
            assert torch.equal(ws.c2_pending_gate[lid][slot_id], c2_ref[lid][1])

    for lid in range(43):
        assert torch.equal(ws.swa_rings[lid][1], ws.swa_rings[lid][2])


@pytest.mark.gpu
@REQUIRES_SM90
def test_divergent_odd_cut_f8255_c8220_and_c2_mismatch_guard() -> None:
    """Vector 2: F=8255, common=8221 without pending -> C=8220, [8127, 8220), all 3 C2 cleared."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = _make_workspace_with_pool(cfg, max_seqs=4, device=device)

    _populate_ring_range(ws, 0, range(43), 8127, 8255)
    for vb, ve in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        vb[0], ve[0] = 8127, 8255
    _populate_c2_pending(ws, 0, 8254)
    ws.save_slot_state(0, state_slot=0, position=8255, sync=True, zero_unused=True)

    # Common ends at 8221 (odd), exact pending unavailable -> planner rounds down to C=8220.
    early_r, late_r, draft_r = compute_frontier_group_bounds(
        cut_pos=8220,
        prompt_len=8300,
        saved_early=(8127, 8255),
        saved_late=(8127, 8255),
        saved_draft=(8127, 8255),
    )
    assert early_r == late_r == draft_r == (8127, 8220)

    _poison_slot_rings_and_state(ws, 1, poison_byte=0xB7, rng_counter_val=55555)
    ws.load_frontier_state(
        1,
        state_slot=0,
        early_range=early_r,
        late_range=late_r,
        draft_range=draft_r,
        copy_c2_pending=False,
        expected_c2_pos=-1,
        prev_tokens=(701, 702),
    )
    torch.cuda.synchronize()

    assert int(ws.rng_counter[1].item()) == 55555
    assert ws.engram_lookback[1].cpu().tolist() == [-1, 701, 702]
    _assert_ring_matches_range_and_poison(ws, 1, range(43), 8127, 8220, poison_byte=0xB7)
    for lid in ws.c2_layer_ids:
        assert int(ws.c2_pending_pos[lid][1].item()) == -1
        assert int(ws.c2_pending_scratch_pos[lid][1].item()) == -1
        assert torch.all(ws.c2_pending_latent[lid][1] == 0.0)
        assert torch.all(ws.c2_pending_gate[lid][1] == 0.0)

    # Belt-and-suspenders: even if caller mistakenly requests copy_c2_pending=True with
    # expected_c2_pos=8220 against an F=8255 snapshot, kernel refuses to relabel F's pending.
    _poison_slot_rings_and_state(ws, 2, poison_byte=0xC3, rng_counter_val=66666)
    ws.load_frontier_state(
        2,
        state_slot=0,
        early_range=early_r,
        late_range=late_r,
        draft_range=draft_r,
        copy_c2_pending=True,
        expected_c2_pos=8220,
        prev_tokens=(801,),
    )
    torch.cuda.synchronize()
    for lid in ws.c2_layer_ids:
        assert int(ws.c2_pending_pos[lid][2].item()) == -1
        assert int(ws.c2_pending_scratch_pos[lid][2].item()) == -1

    # Single-layer C2 mismatch in snapshot -> ALL 3 layers atomically cleared.
    corrupt_snap = ws.swa_state_pool[0].clone()
    layout = ws.snapshot_layout
    # Corrupt only the 2nd C2 layer's pending pos from 8254 to 8252.
    pos_off_l1 = layout.c2_offset + 1 * layout.c2_layer_bytes + layout.c2_latent_bytes + layout.c2_gate_bytes
    corrupt_snap[pos_off_l1 : pos_off_l1 + 4].copy_(
        torch.frombuffer(bytearray(struct.pack("<i", 8252)), dtype=torch.uint8).to(device)
    )
    _poison_slot_rings_and_state(ws, 3, poison_byte=0xE1, rng_counter_val=77777)
    ws.load_frontier_state(
        3,
        src_snapshot=corrupt_snap,
        early_range=(8127, 8255),
        late_range=(8127, 8255),
        draft_range=(8127, 8255),
        copy_c2_pending=True,
        expected_c2_pos=8254,
        prev_tokens=(),
    )
    torch.cuda.synchronize()
    for lid in ws.c2_layer_ids:
        assert int(ws.c2_pending_pos[lid][3].item()) == -1
        assert int(ws.c2_pending_scratch_pos[lid][3].item()) == -1


@pytest.mark.gpu
@REQUIRES_SM90
def test_interior_c8150_zero_c8064_and_tail140_n140_vs_n141() -> None:
    """Vectors 3, 4, 5, 6: F=8192 with C=8150 (86 rows), C=8064 (0 rows), N=140 (all), N=141 (Early only)."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = _make_workspace_with_pool(cfg, max_seqs=6, device=device)

    _populate_ring_range(ws, 0, range(43), 8064, 8192)
    for vb, ve in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        vb[0], ve[0] = 8064, 8192
    ws.save_slot_state(0, state_slot=0, position=8192, sync=True, zero_unused=True)

    # Vector 3: F=8192, C=8150, P=8200 -> [8064, 8150) (86 rows), [8150, 8192) untouched poison.
    e3, l3, d3 = compute_frontier_group_bounds(
        cut_pos=8150, prompt_len=8200,
        saved_early=(8064, 8192), saved_late=(8064, 8192), saved_draft=(8064, 8192),
    )
    assert e3 == l3 == d3 == (8064, 8150)
    _poison_slot_rings_and_state(ws, 1, poison_byte=0xA5)
    ws.load_frontier_state(1, state_slot=0, early_range=e3, late_range=l3, draft_range=d3)
    torch.cuda.synchronize()
    _assert_ring_matches_range_and_poison(ws, 1, range(43), 8064, 8150, poison_byte=0xA5)

    # Vector 4: F=8192, C=8064 -> 0 rows, no wraparound stale read.
    e4, l4, d4 = compute_frontier_group_bounds(
        cut_pos=8064, prompt_len=8100,
        saved_early=(8064, 8192), saved_late=(8064, 8192), saved_draft=(8064, 8192),
    )
    assert e4 == l4 == d4 == (8064, 8064)
    _poison_slot_rings_and_state(ws, 2, poison_byte=0xC9)
    ws.load_frontier_state(2, state_slot=0, early_range=e4, late_range=l4, draft_range=d4)
    torch.cuda.synchronize()
    _assert_ring_matches_range_and_poison(ws, 2, range(43), 8064, 8064, poison_byte=0xC9)

    # Vector 5: F=C=8192, P=8332 (N=140) -> all 3 groups restored [8064, 8192).
    e5, l5, d5 = compute_frontier_group_bounds(
        cut_pos=8192, prompt_len=8332,
        saved_early=(8064, 8192), saved_late=(8064, 8192), saved_draft=(8064, 8192),
    )
    assert e5 == l5 == d5 == (8064, 8192)
    _poison_slot_rings_and_state(ws, 3, poison_byte=0xB3)
    ws.load_frontier_state(3, state_slot=0, early_range=e5, late_range=l5, draft_range=d5)
    torch.cuda.synchronize()
    _assert_ring_matches_range_and_poison(ws, 3, range(43), 8064, 8192, poison_byte=0xB3)

    # Vector 6: F=C=8192, P=8333 (N=141) -> Early [8064, 8192), Late & Draft empty [8193, 8193).
    e6, l6, d6 = compute_frontier_group_bounds(
        cut_pos=8192, prompt_len=8333,
        saved_early=(8064, 8192), saved_late=(8064, 8192), saved_draft=(8064, 8192),
    )
    assert e6 == (8064, 8192)
    assert l6 == (8193, 8193)
    assert d6 == (8193, 8193)
    _poison_slot_rings_and_state(ws, 4, poison_byte=0xE7)
    ws.load_frontier_state(4, state_slot=0, early_range=e6, late_range=l6, draft_range=d6)
    torch.cuda.synchronize()
    assert int(ws.swa_early_valid_begin[4].item()) == 8064
    assert int(ws.swa_early_valid_end[4].item()) == 8192
    assert int(ws.swa_late_valid_begin[4].item()) == 8193
    assert int(ws.swa_late_valid_end[4].item()) == 8193
    assert int(ws.swa_draft_valid_begin[4].item()) == 8193
    assert int(ws.swa_draft_valid_end[4].item()) == 8193
    _assert_ring_matches_range_and_poison(ws, 4, range(0, 20), 8064, 8192, poison_byte=0xE7)
    _assert_ring_matches_range_and_poison(ws, 4, range(20, 43), 8193, 8193, poison_byte=0xE7)

    # Longer N (180, 255, 256, 257) obey the identical Early-only rule with L = P - 140.
    for n_val in (180, 255, 256, 257):
        ep, lp, dp = compute_frontier_group_bounds(
            cut_pos=8192, prompt_len=8192 + n_val,
            saved_early=(8064, 8192), saved_late=(8064, 8192), saved_draft=(8064, 8192),
        )
        assert ep == (8064, 8192)
        assert lp == dp == (8192 + n_val - 140, 8192 + n_val - 140)


@pytest.mark.gpu
@REQUIRES_SM90
def test_cold_start_short_window_zero_unused_export_and_pd_handoff() -> None:
    """Vector 7: C=8192 no history + 32 rows -> [8192, 8224), zero_unused export, exact P/D load."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = _make_workspace_with_pool(cfg, max_seqs=4, device=device)

    # Poison slot 0 first (simulating prior occupant), then populate ONLY [8192, 8224).
    _poison_slot_rings_and_state(ws, 0, poison_byte=0xEE, rng_counter_val=424242)
    _populate_ring_range(ws, 0, range(43), 8192, 8224)
    for vb, ve in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        vb[0], ve[0] = 8192, 8224
    for lid in ws.c2_layer_ids:
        ws.c2_pending_pos[lid][0] = -1
    ws.update_engram_lookback(0, [51, 52, 53])

    # Destination snapshot slot starts filled with 0xD3 poison.
    ws.save_slot_state(0, state_slot=0, position=8224, sync=True, zero_unused=True)

    # Verify EVERY unused compact SWA slot (96 slots per layer!) and invalid C2 bytes are strictly 0x00.
    layout = ws.snapshot_layout
    snap = ws.swa_state_pool[0]
    valid_compact = {p % layout.swa_ring_cap for p in range(8192, 8224)}
    snap_scale_base = layout.swa_ring_cap * ops.SWA_DATA_BYTES
    for lid in range(43):
        lbase = layout.swa_offset + lid * layout.swa_layer_bytes
        for s_slot in range(layout.swa_ring_cap):
            d_sl = snap[lbase + s_slot * ops.SWA_DATA_BYTES : lbase + (s_slot + 1) * ops.SWA_DATA_BYTES]
            s_sl = snap[
                lbase + snap_scale_base + s_slot * ops.SWA_SCALE_BYTES : lbase + snap_scale_base + (s_slot + 1) * ops.SWA_SCALE_BYTES
            ]
            if s_slot not in valid_compact:
                assert torch.all(d_sl == 0), f"Prior occupant leaked in compact data lid={lid} slot={s_slot}"
                assert torch.all(s_sl == 0), f"Prior occupant leaked in compact scale lid={lid} slot={s_slot}"
    for l_idx in range(layout.num_c2_layers):
        cbase = layout.c2_offset + l_idx * layout.c2_layer_bytes
        assert torch.all(snap[cbase : cbase + layout.c2_latent_bytes + layout.c2_gate_bytes] == 0)

    # Exact same-request P/D handoff (handoff_load_meta_c2 unchanged) preserves short range, RNG, lookback.
    _poison_slot_rings_and_state(ws, 1, poison_byte=0x99, rng_counter_val=1)
    ws.load_slot_state(1, state_slot=0, position=8224)
    torch.cuda.synchronize()
    assert int(ws.swa_early_valid_begin[1].item()) == 8192
    assert int(ws.swa_early_valid_end[1].item()) == 8224
    assert int(ws.swa_late_valid_begin[1].item()) == 8192
    assert int(ws.swa_late_valid_end[1].item()) == 8224
    assert int(ws.swa_draft_valid_begin[1].item()) == 8192
    assert int(ws.swa_draft_valid_end[1].item()) == 8224
    assert int(ws.rng_counter[1].item()) == 424242
    assert ws.engram_lookback[1].cpu().tolist() == [51, 52, 53]
    _assert_ring_matches_range_and_poison(ws, 1, range(43), 8192, 8224, poison_byte=0x99)


@pytest.mark.gpu
@REQUIRES_SM90
def test_slots_bounds_wraparound_offsets_and_forked_readers() -> None:
    """Slot 0 & last slot, adjacent alternating slots, 0/1/127/128 rows, dual wraparound, two forked readers."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    max_seqs = 8
    ws = _make_workspace_with_pool(cfg, max_seqs=max_seqs, num_state_slots=4, device=device)

    # Sweep row counts 0, 1, 127, 128 across non-zero offsets crossing both 128 and 192 wraparounds.
    cases = [
        (0, 190, 190),      # 0 rows, slot 0
        (max_seqs - 1, 191, 192),   # 1 row crossing 192, last slot
        (2, 129, 256),      # 127 rows crossing 192 and 256, alternating slot
        (3, 321, 449),      # 128 rows crossing 384 (2*192) and 384 (3*128), adjacent slot
    ]
    for idx, (dst_slot, beg, end) in enumerate(cases):
        src_slot = 5
        _poison_slot_rings_and_state(ws, src_slot, poison_byte=0x71)
        _populate_ring_range(ws, src_slot, range(43), beg, end)
        for vb, ve in (
            (ws.swa_early_valid_begin, ws.swa_early_valid_end),
            (ws.swa_late_valid_begin, ws.swa_late_valid_end),
            (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
        ):
            vb[src_slot], ve[src_slot] = beg, end
        ws.save_slot_state(src_slot, state_slot=idx, position=end, sync=True, zero_unused=True)

        # Poison dst_slot and its neighbor; verify neighbor is untouched after restore.
        neighbor = dst_slot - 1 if dst_slot > 0 else 1
        _poison_slot_rings_and_state(ws, dst_slot, poison_byte=0xA5, rng_counter_val=100 + idx)
        _poison_slot_rings_and_state(ws, neighbor, poison_byte=0x5D, rng_counter_val=200 + idx)
        neighbor_snap = [r[neighbor].clone() for r in ws.swa_rings]

        ws.load_frontier_state(
            dst_slot,
            state_slot=idx,
            early_range=(beg, end),
            late_range=(beg, end),
            draft_range=(beg, end),
        )
        torch.cuda.synchronize()
        _assert_ring_matches_range_and_poison(ws, dst_slot, range(43), beg, end, poison_byte=0xA5)
        assert int(ws.rng_counter[dst_slot].item()) == 100 + idx
        assert int(ws.rng_counter[neighbor].item()) == 200 + idx
        for lid in range(43):
            assert torch.equal(ws.swa_rings[lid][neighbor], neighbor_snap[lid])

    # Two forked readers loading different clipped cuts from ONE shared read-only snapshot.
    _populate_ring_range(ws, 0, range(43), 8127, 8255)
    for vb, ve in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        vb[0], ve[0] = 8127, 8255
    ws.save_slot_state(0, state_slot=0, position=8255, sync=True, zero_unused=True)
    shared_before = ws.swa_state_pool[0].clone()

    _poison_slot_rings_and_state(ws, 1, poison_byte=0xA1, rng_counter_val=1001)
    _poison_slot_rings_and_state(ws, 2, poison_byte=0xB2, rng_counter_val=2002)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(streams[0]):
        ws.load_frontier_state(
            1, state_slot=0, early_range=(8127, 8150), late_range=(8127, 8150), draft_range=(8127, 8150),
            prev_tokens=(1, 2, 3),
        )
    with torch.cuda.stream(streams[1]):
        ws.load_frontier_state(
            2, state_slot=0, early_range=(8127, 8220), late_range=(8225, 8225), draft_range=(8225, 8225),
            prev_tokens=(4, 5, 6),
        )
    torch.cuda.synchronize()

    assert torch.equal(ws.swa_state_pool[0], shared_before)
    _assert_ring_matches_range_and_poison(ws, 1, range(43), 8127, 8150, poison_byte=0xA1)
    _assert_ring_matches_range_and_poison(ws, 2, range(0, 20), 8127, 8220, poison_byte=0xB2)
    _assert_ring_matches_range_and_poison(ws, 2, range(20, 43), 8225, 8225, poison_byte=0xB2)


# =============================================================================
# K2 Tests: Plane-Aware Private Tail Copy & pos < R Read-Only Long-KV Guard
# =============================================================================


@pytest.mark.gpu
@REQUIRES_SM90
def test_plane_aware_private_tail_copy_and_isolation() -> None:
    """Plane-aware MLA (256+32 B) & Index K (64+4 B) tail copy across t=0..63; source & neighbors untouched."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=128, device=device)

    num_pages = 6
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        q = cfg.page_tokens // cr
        # Fill every byte uniquely per (lid, page, byte_offset) with non-zero values.
        mla_p = torch.empty((num_pages, q * 288), dtype=torch.uint8, device=device)
        idx_p = torch.empty((num_pages, q * 68), dtype=torch.uint8, device=device)
        b_m = torch.arange(q * 288, dtype=torch.int64, device=device)
        b_i = torch.arange(q * 68, dtype=torch.int64, device=device)
        for pg in range(num_pages):
            mla_p[pg] = ((lid * 31 + pg * 73 + b_m * 13 + 7) % 251 + 1).to(torch.uint8)
            idx_p[pg] = ((lid * 19 + pg * 59 + b_i * 11 + 5) % 251 + 1).to(torch.uint8)
        mla_parts.append(mla_p)
        idx_parts.append(idx_p)
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)

    src_page = 2
    dst_page = 4
    mla_staging = torch.full((46_080,), 0xD7, dtype=torch.uint8, device=device)
    idx_staging = torch.full((10_880,), 0xE3, dtype=torch.uint8, device=device)

    for tail_tokens in (0, 1, 2, 22, 31, 32, 62, 63, 64):
        src_mla_before = {lid: ws.mla_latent_caches[lid][src_page].clone() for lid in cfg.kv_source_layer_ids}
        src_idx_before = {lid: ws.index_k_caches[lid][src_page].clone() for lid in cfg.kv_source_layer_ids}
        nbr_mla_before = {
            (lid, pg): ws.mla_latent_caches[lid][pg].clone()
            for lid in cfg.kv_source_layer_ids
            for pg in (0, 1, 3, 5)
        }
        nbr_idx_before = {
            (lid, pg): ws.index_k_caches[lid][pg].clone()
            for lid in cfg.kv_source_layer_ids
            for pg in (0, 1, 3, 5)
        }

        # 1. Direct pool-to-pool copy with zero_unused=True.
        for lid in cfg.kv_source_layer_ids:
            ws.mla_latent_caches[lid][dst_page].fill_(0xA5)
            ws.index_k_caches[lid][dst_page].fill_(0xB6)
        ws.copy_private_tail_pages(src_page, dst_page, src_page, dst_page, tail_tokens, zero_unused=True)

        # 2. Export to flat frontier staging (zero_unused=True) and import back into dst_page.
        mla_staging.fill_(0xD7)
        idx_staging.fill_(0xE3)
        ws.export_private_tail_buffers(src_page, src_page, tail_tokens, mla_staging, idx_staging, zero_unused=True)
        torch.cuda.synchronize()

        for lid in cfg.kv_source_layer_ids:
            cr = cfg.layer_compress_ratio(lid)
            q = cfg.page_tokens // cr
            rows = tail_tokens // cr

            # Verify MLA planes: data [0, rows*256), scales [256*q, 256*q + rows*32), rest zero.
            dst_m = ws.mla_latent_caches[lid][dst_page]
            src_m = src_mla_before[lid]
            if rows > 0:
                assert torch.equal(dst_m[: rows * 256], src_m[: rows * 256])
                assert torch.equal(dst_m[256 * q : 256 * q + rows * 32], src_m[256 * q : 256 * q + rows * 32])
            if rows < q:
                assert torch.all(dst_m[rows * 256 : 256 * q] == 0)
                assert torch.all(dst_m[256 * q + rows * 32 : 288 * q] == 0)

            # Verify Index K planes: data [0, rows*64), scales [64*q, 64*q + rows*4), rest zero.
            dst_i = ws.index_k_caches[lid][dst_page].view(-1)
            src_i = src_idx_before[lid].view(-1)
            if rows > 0:
                assert torch.equal(dst_i[: rows * 64], src_i[: rows * 64])
                assert torch.equal(dst_i[64 * q : 64 * q + rows * 4], src_i[64 * q : 64 * q + rows * 4])
            if rows < q:
                assert torch.all(dst_i[rows * 64 : 64 * q] == 0)
                assert torch.all(dst_i[64 * q + rows * 4 : 68 * q] == 0)

            # Source page and all neighboring pages remain 100% byte-identical!
            assert torch.equal(ws.mla_latent_caches[lid][src_page], src_mla_before[lid])
            assert torch.equal(ws.index_k_caches[lid][src_page], src_idx_before[lid])
            for pg in (0, 1, 3, 5):
                assert torch.equal(ws.mla_latent_caches[lid][pg], nbr_mla_before[(lid, pg)])
                assert torch.equal(ws.index_k_caches[lid][pg], nbr_idx_before[(lid, pg)])

        # Verify staging round-trip matches pool-to-pool copy bit-for-bit.
        expected_mla = {lid: ws.mla_latent_caches[lid][dst_page].clone() for lid in cfg.kv_source_layer_ids}
        expected_idx = {lid: ws.index_k_caches[lid][dst_page].clone() for lid in cfg.kv_source_layer_ids}
        for lid in cfg.kv_source_layer_ids:
            ws.mla_latent_caches[lid][dst_page].fill_(0x5A)
            ws.index_k_caches[lid][dst_page].fill_(0x6B)
        ws.import_private_tail_buffers(mla_staging, idx_staging, tail_tokens, dst_page, dst_page, zero_unused=True)
        torch.cuda.synchronize()
        for lid in cfg.kv_source_layer_ids:
            assert torch.equal(ws.mla_latent_caches[lid][dst_page], expected_mla[lid])
            assert torch.equal(ws.index_k_caches[lid][dst_page], expected_idx[lid])


@pytest.mark.gpu
@REQUIRES_SM90
def test_readonly_long_kv_guard_r8192_c8190_and_cross_chunk_c2() -> None:
    """Vector 8: R=P=8192, C=8190 (2 read-only rows) -> zero MLA & Index K writes, C2 merge intact."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=64, device=device)

    # Allocate 130 pages so logical page 127 (tokens 8128..8191) and 128 (8192..8255) exist.
    num_pages = 130
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        q = cfg.page_tokens // cr
        mla_parts.append(torch.full((num_pages, q * 288), 0xA5 + (lid % 7), dtype=torch.uint8, device=device))
        idx_parts.append(torch.full((num_pages, q * 68), 0xB3 + (lid % 7), dtype=torch.uint8, device=device))
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)

    pages = list(range(num_pages))
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, pages)
    ws.set_slot_pages(0, KIND_INDEX_K, 0, pages)

    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    _, positions, step_meta = builder.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[8190],
        member_query_lens=[2],
        flat_tokens=[10, 11],
        page_tables=None,  # exercises native C++ pack_prefill_pinned path
        member_cached_tokens=[8192],
    )
    torch.cuda.synchronize()
    # Both C1 and C2 index_k slot mappings MUST be -1 for pos < R=8192.
    for src_lid in cfg.kv_source_layer_ids:
        assert step_meta.indexer_metadata_by_source[src_lid].slot_mapping.cpu().tolist() == [-1, -1]
    assert step_meta.swa_metadata.req_cached_tokens is not None
    assert step_meta.swa_metadata.req_cached_tokens.cpu().tolist() == [8192]

    # Also verify Python _compute_compressed_slot_mapping_list agrees.
    pt_dict = {(0, KIND_INDEX_K): pages}
    for cr in (1, 2):
        assert builder._compute_compressed_slot_mapping_list(
            [0], [8190], [2], KIND_INDEX_K, pt_dict, cr, cfg.page_tokens // cr, member_cached_tokens=[8192]
        ) == [-1, -1]

    # Run compress_norm_b1_insert (both C1 & C2) and BOTH Index K kernels (T=2 fused + general).
    g = torch.Generator(device=device).manual_seed(1234)
    cos_sin = torch.randn((8256, 64), dtype=torch.float32, device=device, generator=g)
    norm_w = torch.ones((512,), dtype=torch.bfloat16, device=device)
    kv_c1 = torch.randn((2, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv_c2 = torch.randn((2, 1024), dtype=torch.bfloat16, device=device, generator=g)
    wk_w = torch.randn((128, 512), dtype=torch.bfloat16, device=device, generator=g)
    k_norm_w = torch.ones((128,), dtype=torch.bfloat16, device=device)

    mla_before = {lid: ws.mla_latent_caches[lid].clone() for lid in cfg.kv_source_layer_ids}
    idx_before = {lid: ws.index_k_caches[lid].clone() for lid in cfg.kv_source_layer_ids}

    latent_c1_out = torch.empty((2, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=1,
        kv_score=kv_c1,
        norm_weight=norm_w,
        rms_eps=1e-6,
        positions=positions,
        cos_sin_cache=cos_sin,
        query_spans=step_meta.swa_metadata.query_spans,
        row_requests=step_meta.swa_metadata.row_requests,
        req_slot_ids=step_meta.swa_metadata.req_slot_ids,
        page_table=step_meta.swa_metadata.page_table,
        tokens_per_page=64,
        latent_cache=ws.mla_latent_caches[20],
        latent_page_stride_bytes=ws.mla_latent_page_stride_bytes(20),
        latent_out_bf16=latent_c1_out,
        req_cached_tokens=step_meta.swa_metadata.req_cached_tokens,
    )

    latent_c2_2row = torch.empty((2, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=2,
        kv_score=kv_c2,
        norm_weight=norm_w,
        rms_eps=1e-6,
        positions=positions,
        cos_sin_cache=cos_sin,
        query_spans=step_meta.swa_metadata.query_spans,
        row_requests=step_meta.swa_metadata.row_requests,
        req_slot_ids=step_meta.swa_metadata.req_slot_ids,
        page_table=step_meta.swa_metadata.page_table,
        tokens_per_page=64,
        latent_cache=ws.mla_latent_caches[2],
        latent_page_stride_bytes=ws.mla_latent_page_stride_bytes(2),
        c2_pending_in_latent=ws.c2_pending_latent[2],
        c2_pending_in_gate=ws.c2_pending_gate[2],
        c2_pending_in_pos=ws.c2_pending_pos[2],
        c2_pending_out_latent=ws.c2_pending_scratch_latent[2],
        c2_pending_out_gate=ws.c2_pending_scratch_gate[2],
        c2_pending_out_pos=ws.c2_pending_scratch_pos[2],
        latent_out_bf16=latent_c2_2row,
        req_cached_tokens=step_meta.swa_metadata.req_cached_tokens,
    )

    # Test BOTH Index K write paths (fused small-T <= 8 and general store).
    for src_lid, lat_t in ((20, latent_c1_out), (2, latent_c2_2row)):
        cr = cfg.layer_compress_ratio(src_lid)
        smap = step_meta.indexer_metadata_by_source[src_lid].slot_mapping
        torch.ops.keel_deepseek_v41.indexer_wk_norm_rope_mxfp4_store(
            lat_t, wk_w, positions, cos_sin, k_norm_w, 1e-6, ws.index_k_caches[src_lid], smap, cr
        )
        k_pre = torch.matmul(lat_t, wk_w.t())
        ops.indexer_k_norm_rope_mxfp4_store(
            k_pre, positions, cos_sin, k_norm_w, 1e-6, ws.index_k_caches[src_lid], smap, compress_ratio=cr
        )
    torch.cuda.synchronize()

    # ZERO bytes modified in MLA or Index K caches!
    for lid in cfg.kv_source_layer_ids:
        assert torch.equal(ws.mla_latent_caches[lid], mla_before[lid])
        assert torch.equal(ws.index_k_caches[lid], idx_before[lid])
    assert latent_c1_out.abs().sum().item() > 0.0
    assert latent_c2_2row[1].abs().sum().item() > 0.0

    # Cross-chunk C2 merge under pos < R: chunk 1 = [8190, 8191), chunk 2 = [8191, 8192).
    _, pos_a, meta_a = builder.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[8190], member_query_lens=[1],
        flat_tokens=[10], page_tables=None, member_cached_tokens=[8192],
    )
    lat_a = torch.empty((1, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=2, kv_score=kv_c2[:1], norm_weight=norm_w, rms_eps=1e-6,
        positions=pos_a, cos_sin_cache=cos_sin,
        query_spans=meta_a.swa_metadata.query_spans, row_requests=meta_a.swa_metadata.row_requests,
        req_slot_ids=meta_a.swa_metadata.req_slot_ids, page_table=meta_a.swa_metadata.page_table,
        tokens_per_page=64, latent_cache=ws.mla_latent_caches[2],
        latent_page_stride_bytes=ws.mla_latent_page_stride_bytes(2),
        c2_pending_in_latent=ws.c2_pending_latent[2], c2_pending_in_gate=ws.c2_pending_gate[2],
        c2_pending_in_pos=ws.c2_pending_pos[2],
        c2_pending_out_latent=ws.c2_pending_scratch_latent[2],
        c2_pending_out_gate=ws.c2_pending_scratch_gate[2],
        c2_pending_out_pos=ws.c2_pending_scratch_pos[2],
        latent_out_bf16=lat_a, req_cached_tokens=meta_a.swa_metadata.req_cached_tokens,
    )
    ops.commit_c2_pending(
        meta_a.swa_metadata.req_slot_ids,
        ws.c2_pending_scratch_latent[2], ws.c2_pending_scratch_gate[2], ws.c2_pending_scratch_pos[2],
        ws.c2_pending_latent[2], ws.c2_pending_gate[2], ws.c2_pending_pos[2],
    )
    assert int(ws.c2_pending_pos[2][0].item()) == 8190

    _, pos_b, meta_b = builder.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[8191], member_query_lens=[1],
        flat_tokens=[11], page_tables=None, member_cached_tokens=[8192],
    )
    lat_b = torch.empty((1, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=2, kv_score=kv_c2[1:2], norm_weight=norm_w, rms_eps=1e-6,
        positions=pos_b, cos_sin_cache=cos_sin,
        query_spans=meta_b.swa_metadata.query_spans, row_requests=meta_b.swa_metadata.row_requests,
        req_slot_ids=meta_b.swa_metadata.req_slot_ids, page_table=meta_b.swa_metadata.page_table,
        tokens_per_page=64, latent_cache=ws.mla_latent_caches[2],
        latent_page_stride_bytes=ws.mla_latent_page_stride_bytes(2),
        c2_pending_in_latent=ws.c2_pending_latent[2], c2_pending_in_gate=ws.c2_pending_gate[2],
        c2_pending_in_pos=ws.c2_pending_pos[2],
        c2_pending_out_latent=ws.c2_pending_scratch_latent[2],
        c2_pending_out_gate=ws.c2_pending_scratch_gate[2],
        c2_pending_out_pos=ws.c2_pending_scratch_pos[2],
        latent_out_bf16=lat_b, req_cached_tokens=meta_b.swa_metadata.req_cached_tokens,
    )
    ops.commit_c2_pending(
        meta_b.swa_metadata.req_slot_ids,
        ws.c2_pending_scratch_latent[2], ws.c2_pending_scratch_gate[2], ws.c2_pending_scratch_pos[2],
        ws.c2_pending_latent[2], ws.c2_pending_gate[2], ws.c2_pending_pos[2],
    )
    torch.cuda.synchronize()
    assert int(ws.c2_pending_pos[2][0].item()) == -1
    assert torch.equal(lat_b[0], latent_c2_2row[1])
    assert torch.equal(ws.mla_latent_caches[2], mla_before[2])

    # Mixed crossing chunk [8190, 8194) with R=8192: page 127 stays byte-identical, page 128 written!
    _, pos_x, meta_x = builder.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[8190], member_query_lens=[4],
        flat_tokens=[10, 11, 12, 13], page_tables=None, member_cached_tokens=[8192],
    )
    assert meta_x.indexer_metadata_by_source[20].slot_mapping.cpu().tolist() == [-1, -1, 128 * 64, 128 * 64 + 1]
    assert meta_x.indexer_metadata_by_source[2].slot_mapping.cpu().tolist() == [-1, -1, -1, 128 * 32]
    kv_c2_4 = torch.randn((4, 1024), dtype=torch.bfloat16, device=device, generator=g)
    lat_x = torch.empty((4, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=2, kv_score=kv_c2_4, norm_weight=norm_w, rms_eps=1e-6,
        positions=pos_x, cos_sin_cache=cos_sin,
        query_spans=meta_x.swa_metadata.query_spans, row_requests=meta_x.swa_metadata.row_requests,
        req_slot_ids=meta_x.swa_metadata.req_slot_ids, page_table=meta_x.swa_metadata.page_table,
        tokens_per_page=64, latent_cache=ws.mla_latent_caches[2],
        latent_page_stride_bytes=ws.mla_latent_page_stride_bytes(2),
        latent_out_bf16=lat_x, req_cached_tokens=meta_x.swa_metadata.req_cached_tokens,
    )
    torch.ops.keel_deepseek_v41.indexer_wk_norm_rope_mxfp4_store(
        lat_x, wk_w, pos_x, cos_sin, k_norm_w, 1e-6,
        ws.index_k_caches[2], meta_x.indexer_metadata_by_source[2].slot_mapping, 2,
    )
    torch.cuda.synchronize()
    assert torch.equal(ws.mla_latent_caches[2][127], mla_before[2][127])
    assert torch.equal(ws.index_k_caches[2][127], idx_before[2][127])
    assert not torch.equal(ws.mla_latent_caches[2][128], mla_before[2][128])
    assert not torch.equal(ws.index_k_caches[2][128], idx_before[2][128])


# =============================================================================
# K3 Tests: Tail140 Draft Seed, swa_prefill_commit, Sparse MLA, SpecVerify, Decode
# =============================================================================


@pytest.mark.gpu
@REQUIRES_SM90
def test_tail140_draft_seed_single_139plus1_12plus128_and_ragged() -> None:
    """Vector 9: Tail140 single chunk, 139+1, 12+128, swa_prefill_commit <=128, and ragged crossing L."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=6, max_batch_tokens=512, device=device, include_draft=True)
    assert ws.swa_ring_cap == 192
    assert hasattr(torch.ops.keel_deepseek_v41, "draft_seed_norm_rope_quant_insert")

    g = torch.Generator(device=device).manual_seed(2026)
    all_kv = torch.randn((140, 3, 512), dtype=torch.bfloat16, device=device, generator=g)
    w0 = torch.randn((512,), dtype=torch.bfloat16, device=device, generator=g).abs() + 0.5
    w1 = torch.randn((512,), dtype=torch.bfloat16, device=device, generator=g).abs() + 0.5
    w2 = torch.randn((512,), dtype=torch.bfloat16, device=device, generator=g).abs() + 0.5
    cos_sin = torch.randn((8400, 64), dtype=torch.float32, device=device, generator=g)

    # Poison slots 0 (single 140), 1 (139+1), 2 (12+128).
    for s in (0, 1, 2):
        _poison_slot_rings_and_state(ws, s, poison_byte=0xA5)
        ws.swa_draft_valid_begin[s] = 8193
        ws.swa_draft_valid_end[s] = 8193

    def _run_seed(slot: int, start_idx: int, end_idx: int, min_write_pos: int) -> None:
        n = end_idx - start_idx
        pos = torch.arange(8193 + start_idx, 8193 + end_idx, dtype=torch.int64, device=device)
        req_slots = torch.tensor([slot], dtype=torch.int32, device=device)
        row_reqs = torch.zeros((n,), dtype=torch.int32, device=device)
        min_wp = torch.tensor([min_write_pos], dtype=torch.int32, device=device)
        torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
            all_kv[start_idx:end_idx].contiguous(),
            w0, w1, w2, 1e-6, pos, cos_sin,
            ws.swa_rings[40], ws.swa_rings[41], ws.swa_rings[42],
            req_slots, row_reqs, min_wp,
            ws.swa_ring_cap, ws.swa_ring_stride_bytes,
        )
        ws.advance_swa_ranges_batch(
            req_slots,
            torch.tensor([8193 + start_idx], dtype=torch.int32, device=device),
            torch.tensor([8193 + end_idx], dtype=torch.int32, device=device),
            groups=("draft",),
        )

    # 1. Single 140-row chunk [8193, 8333) with req_min_write_pos=8205.
    _run_seed(0, 0, 140, 8205)
    # 2. Split 139 + 1: [8193, 8332) (min=8204), then [8332, 8333) (min=8332).
    _run_seed(1, 0, 139, 8204)
    assert int(ws.swa_draft_valid_begin[1].item()) == 8204
    assert int(ws.swa_draft_valid_end[1].item()) == 8332
    _run_seed(1, 139, 140, 8332)
    # 3. Split 12 + 128: [8193, 8205) (min=8193), then [8205, 8333) (min=8205).
    _run_seed(2, 0, 12, 8193)
    assert int(ws.swa_draft_valid_begin[2].item()) == 8193
    assert int(ws.swa_draft_valid_end[2].item()) == 8205
    _run_seed(2, 12, 140, 8205)
    torch.cuda.synchronize()

    # All three converge to exact valid interval [8205, 8333) and bit-identical bytes across all 128 valid rows!
    scale_base = ws.swa_ring_cap * ops.SWA_DATA_BYTES
    for s in (0, 1, 2):
        assert int(ws.swa_draft_valid_begin[s].item()) == 8205
        assert int(ws.swa_draft_valid_end[s].item()) == 8333
    for lid in (40, 41, 42):
        # Single-chunk slot 0 MUST NOT have written leading 12 warmup rows [8193, 8205).
        for p_skip in range(8193, 8205):
            rs = p_skip % ws.swa_ring_cap
            assert torch.all(
                ws.swa_rings[lid][0, rs * ops.SWA_DATA_BYTES : (rs + 1) * ops.SWA_DATA_BYTES] == 0xA5
            )
        # All 128 valid rows [8205, 8333) are bit-identical across single 140, 139+1, and 12+128!
        for p in range(8205, 8333):
            rs = p % ws.swa_ring_cap
            d0 = ws.swa_rings[lid][0, rs * ops.SWA_DATA_BYTES : (rs + 1) * ops.SWA_DATA_BYTES]
            s0 = ws.swa_rings[lid][0, scale_base + rs * ops.SWA_SCALE_BYTES : scale_base + (rs + 1) * ops.SWA_SCALE_BYTES]
            for s_other in (1, 2):
                d_o = ws.swa_rings[lid][s_other, rs * ops.SWA_DATA_BYTES : (rs + 1) * ops.SWA_DATA_BYTES]
                s_o = ws.swa_rings[lid][s_other, scale_base + rs * ops.SWA_SCALE_BYTES : scale_base + (rs + 1) * ops.SWA_SCALE_BYTES]
                assert torch.equal(d0, d_o)
                assert torch.equal(s0, s_o)

    # 4. Verify swa_prefill_commit commits ONLY latest min(chunk_len=140, 128) = 128 rows [8205, 8333).
    staging = torch.full((1, ws.swa_ring_stride_bytes), 0x33, dtype=torch.uint8, device=device)
    for p in range(8193, 8333):
        rs = p % ws.swa_ring_cap
        d, sc = _unique_swa_row_bytes(25, p, device)
        staging[0, rs * ops.SWA_DATA_BYTES : (rs + 1) * ops.SWA_DATA_BYTES].copy_(d)
        staging[0, scale_base + rs * ops.SWA_SCALE_BYTES : scale_base + (rs + 1) * ops.SWA_SCALE_BYTES].copy_(sc)
    _poison_slot_rings_and_state(ws, 3, poison_byte=0xC7)
    ops.swa_prefill_commit(
        staging_rings=staging,
        dst_rings=ws.swa_rings[25],
        dst_slot_ids=torch.tensor([3], dtype=torch.int32, device=device),
        query_spans=torch.tensor([[0, 140, 8193]], dtype=torch.int32, device=device),
        staging_cap=ws.swa_ring_cap,
        staging_stride_bytes=ws.swa_ring_stride_bytes,
        dst_cap=ws.swa_ring_cap,
        dst_stride_bytes=ws.swa_ring_stride_bytes,
    )
    torch.cuda.synchronize()
    _assert_ring_matches_range_and_poison(ws, 3, [25], 8205, 8333, poison_byte=0xC7)

    # 5. Ragged batch crossing L = max(C, P - 140):
    # Req 0 (slot 3): Early-only [0, 200), L=500 -> 0 late rows
    # Req 1 (slot 4): Crosses L mid-chunk [100, 240), L=170 -> 70 late/draft rows [170, 240), min_write=170
    # Req 2 (slot 5): Full Tail140 [8192, 8333) (N=141), L=8193 -> 140 late/draft rows [8193, 8333), min_write=8205
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    pt = {
        (3, KIND_MLA_LATENT): list(range(4)), (3, KIND_INDEX_K): list(range(4)),
        (4, KIND_MLA_LATENT): list(range(4)), (4, KIND_INDEX_K): list(range(4)),
        (5, KIND_MLA_LATENT): list(range(131)), (5, KIND_INDEX_K): list(range(131)),
    }
    plan = builder.build_prefill_stage_plan(
        member_slots=[3, 4, 5],
        member_positions=[0, 100, 8192],
        member_query_lens=[200, 140, 141],
        member_wants_sample=[False, False, True],
        page_tables=pt,
        member_late_from=[500, 170, 8193],
        member_seed_from=[500, 170, 8193],
        enable_draft_seed=True,
    )
    assert plan is not None
    assert plan.draft_seed_matches_late is True
    assert plan.late_req_spans == [(4, 170, 240), (5, 8193, 8333)]
    assert plan.draft_seed_spans == [(4, 170, 240), (5, 8193, 8333)]
    assert plan.draft_seed_min_write_pos is not None
    assert plan.draft_seed_min_write_pos.cpu().tolist() == [170, 8205]
    assert plan.late_row_indices.numel() == 70 + 140


@pytest.mark.gpu
@REQUIRES_SM90
def test_sparse_mla_poison_invariance_empty_short_clipped_and_mtp() -> None:
    """Verify SM90a sparse_mla_forward never reads outside [valid_begin, valid_end) across empty/short/clipped/MTP."""
    device = torch.device("cuda:0")
    ring_cap = 192
    ring_stride = ops.align_up(ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    tp = 4
    n_heads = 64 // tp

    g = torch.Generator(device=device).manual_seed(303)
    rope = torch.randn((8400, 64), dtype=torch.float32, device=device, generator=g)
    sink = torch.randn((n_heads,), dtype=torch.float32, device=device, generator=g)

    def _run_case(
        mode: int,
        first_pos: int,
        qlen: int,
        hist_beg: int,
        hist_end: int,
        poison_byte: int,
    ) -> torch.Tensor:
        hist_rings = torch.full((1, ring_stride), poison_byte, dtype=torch.uint8, device=device)
        curr_rings = torch.full((1, ring_stride), poison_byte, dtype=torch.uint8, device=device)
        slot0 = torch.tensor([0], dtype=torch.int32, device=device)

        # Write real MXFP8 rows strictly into [hist_beg, hist_end) of hist_rings.
        if hist_end > hist_beg:
            n_h = hist_end - hist_beg
            g_h = torch.Generator(device=device).manual_seed(9001)
            kv_h = torch.randn((n_h, 512), dtype=torch.bfloat16, device=device, generator=g_h) * 0.25
            pos_h = torch.arange(hist_beg, hist_end, dtype=torch.int64, device=device)
            rr_h = torch.zeros((n_h,), dtype=torch.int32, device=device)
            ops.swa_rope_quant_insert(kv_h, None, pos_h, rope, hist_rings, slot0, rr_h, ring_cap, ring_stride)

        # Write current step rows [first_pos, first_pos + qlen).
        g_c = torch.Generator(device=device).manual_seed(9002)
        q = torch.randn((qlen, n_heads, 512), dtype=torch.bfloat16, device=device, generator=g_c) * 0.25
        kv_c = torch.randn((qlen, 512), dtype=torch.bfloat16, device=device, generator=g_c) * 0.25
        pos_c = torch.arange(first_pos, first_pos + qlen, dtype=torch.int64, device=device)
        rr_c = torch.zeros((qlen,), dtype=torch.int32, device=device)
        ops.swa_rope_quant_insert(kv_c, q, pos_c, rope, curr_rings, slot0, rr_c, ring_cap, ring_stride)

        spans = torch.tensor([[0, qlen, first_pos]], dtype=torch.int32, device=device)
        vb = torch.tensor([hist_beg], dtype=torch.int32, device=device)
        ve = torch.tensor([hist_end], dtype=torch.int32, device=device)
        ws_bytes, _ = ops.sparse_mla_workspace_info(
            mode, ops.LONG_KV_NONE, tp, qlen, 256, ops.CTX_BF16_RAW
        )
        ws_buf = torch.empty(max(1, ws_bytes), dtype=torch.uint8, device=device)
        out = torch.empty((qlen, n_heads, 512), dtype=torch.bfloat16, device=device)
        ops.sparse_mla_forward(
            mode=mode,
            long_kv=ops.LONG_KV_NONE,
            tp=tp,
            ctx_form=ops.CTX_BF16_RAW,
            max_rows=qlen,
            max_visible=256,
            q=q,
            sink=sink,
            rope=rope,
            query_spans=spans,
            row_requests=rr_c,
            swa_hist_rings=hist_rings,
            swa_hist_slot_ids=slot0,
            swa_hist_valid_begin=vb,
            swa_hist_valid_end=ve,
            swa_curr_rings=curr_rings,
            swa_curr_slot_ids=slot0,
            swa_hist_cap=ring_cap,
            swa_curr_cap=ring_cap,
            swa_hist_stride_bytes=ring_stride,
            swa_curr_stride_bytes=ring_stride,
            page_table=None,
            page_counts=None,
            committed_tokens=None,
            tokens_per_page=64,
            latent_cache=None,
            latent_page_stride_bytes=0,
            topk_positions=None,
            topk_counts=None,
            query_tiles=None,
            device_rows=None,
            device_requests=None,
            workspace=ws_buf,
            out_bf16=out,
        )
        torch.cuda.synchronize()
        return out

    # Poison 0x7F encodes NaN in E4M3; any stray read outside [hist_beg, hist_end) produces NaN or diff!
    scenarios = [
        (ops.MLA_MODE_DECODE, 8192, 1, 8192, 8192),   # empty window (cold start at 8192)
        (ops.MLA_MODE_DECODE, 8224, 1, 8192, 8224),   # short window [8192, 8224) (32 rows)
        (ops.MLA_MODE_PREFILL, 8150, 8, 8064, 8150),  # clipped interior window [8064, 8150) (86 rows)
        (ops.MLA_MODE_MTP, 8224, 5, 8192, 8224),      # MTP short window [8192, 8224)
        (ops.MLA_MODE_MTP, 8192, 5, 8192, 8192),      # MTP empty window [8192, 8192)
    ]
    for mode, first_pos, qlen, h_beg, h_end in scenarios:
        out_a = _run_case(mode, first_pos, qlen, h_beg, h_end, poison_byte=0x7F)
        out_b = _run_case(mode, first_pos, qlen, h_beg, h_end, poison_byte=0x3C)
        assert torch.isfinite(out_a).all(), f"NaN/Inf leaked from poisoned invalid SWA rows in mode={mode}"
        assert torch.equal(out_a, out_b), f"Poison byte changed output for mode={mode} [{h_beg},{h_end})"


@pytest.mark.gpu
@REQUIRES_SM90
def test_spec_verify_accept_0_to_k_isolation_and_snapshot() -> None:
    """SpecVerify acceptance 0..K: unaccepted speculative rows never enter snapshots or C2 state."""
    device = torch.device("cuda:0")
    cfg = _flash_cfg()
    ws = _make_workspace_with_pool(cfg, max_seqs=6, num_state_slots=6, device=device)

    k_max = 4
    block_size = k_max + 1  # 5 rows (anchor + 4 drafts)
    for first_pos in (8192, 8193):  # test both even and odd starting anchor
        for acc in range(k_max + 1):  # 0 (all-reject) .. 4 (all-accept)
            slot = acc
            _poison_slot_rings_and_state(ws, slot, poison_byte=0xA5)
            # Pre-existing valid history [8120, first_pos).
            _populate_ring_range(ws, slot, range(43), 8120, first_pos)
            for vb, ve in (
                (ws.swa_early_valid_begin, ws.swa_early_valid_end),
                (ws.swa_late_valid_begin, ws.swa_late_valid_end),
                (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
            ):
                vb[slot], ve[slot] = 8120, first_pos

            # SpecVerify writes all 5 rows [first_pos, first_pos + 5) into physical rings,
            # with distinct non-zero poison-tagged bytes on unaccepted rows >= first_pos + 1 + acc.
            _populate_ring_range(ws, slot, range(43), first_pos, first_pos + block_size)

            # Populate verify C2 checkpoints for the 5 rows.
            spans = torch.tensor([[0, block_size, first_pos]], dtype=torch.int32, device=device)
            req_slots = torch.tensor([slot], dtype=torch.int32, device=device)
            acc_t = torch.tensor([acc], dtype=torch.int32, device=device)
            for lid in ws.c2_layer_ids:
                for r in range(block_size):
                    p = first_pos + r
                    if p % 2 == 0:
                        ws.c2_ckpt_pos[lid][r] = p
                        ws.c2_ckpt_latent[lid][r].fill_(float(p) + lid * 0.1)
                        ws.c2_ckpt_gate[lid][r].fill_(-float(p) * 0.01)
                    else:
                        ws.c2_ckpt_pos[lid][r] = -1
                        ws.c2_ckpt_latent[lid][r].zero_()
                        ws.c2_ckpt_gate[lid][r].zero_()
                ops.commit_verify_c2_pending(
                    accepted_counts=acc_t,
                    query_spans=spans,
                    req_slot_ids=req_slots,
                    c2_ckpt_latent=ws.c2_ckpt_latent[lid],
                    c2_ckpt_gate=ws.c2_ckpt_gate[lid],
                    c2_ckpt_pos=ws.c2_ckpt_pos[lid],
                    c2_dst_latent=ws.c2_pending_latent[lid],
                    c2_dst_gate=ws.c2_pending_gate[lid],
                    c2_dst_pos=ws.c2_pending_pos[lid],
                )

            # Advance SWA ranges with accepted_counts = acc -> new_end = first_pos + 1 + acc.
            first_t = torch.tensor([first_pos], dtype=torch.int32, device=device)
            ws.advance_swa_ranges_batch(
                req_slots, first_t, first_t, groups=("early", "late", "draft"), accepted_counts=acc_t
            )
            new_end = first_pos + 1 + acc
            exp_beg = max(8120, new_end - 128)
            ws.save_slot_state(slot, state_slot=acc, position=new_end, sync=True, zero_unused=True)
            torch.cuda.synchronize()

            assert int(ws.swa_early_valid_begin[slot].item()) == exp_beg
            assert int(ws.swa_early_valid_end[slot].item()) == new_end
            assert int(ws.swa_late_valid_begin[slot].item()) == exp_beg
            assert int(ws.swa_late_valid_end[slot].item()) == new_end
            assert int(ws.swa_draft_valid_begin[slot].item()) == exp_beg
            assert int(ws.swa_draft_valid_end[slot].item()) == new_end

            # Verify C2 pending matches exact last accepted token parity!
            last_acc_pos = first_pos + acc
            exp_c2_pos = last_acc_pos if (last_acc_pos % 2 == 0) else -1
            for lid in ws.c2_layer_ids:
                assert int(ws.c2_pending_pos[lid][slot].item()) == exp_c2_pos

            # Verify unaccepted speculative rows [new_end, first_pos + 5) NEVER entered the exported snapshot!
            layout = ws.snapshot_layout
            snap = ws.swa_state_pool[acc]
            for unacc_p in range(new_end, first_pos + block_size):
                s_slot = unacc_p % layout.swa_ring_cap
                for lid in (0, 20, 42):
                    lbase = layout.swa_offset + lid * layout.swa_layer_bytes
                    d_sl = snap[lbase + s_slot * ops.SWA_DATA_BYTES : lbase + (s_slot + 1) * ops.SWA_DATA_BYTES]
                    assert torch.all(d_sl == 0), f"Unaccepted spec row {unacc_p} leaked into snapshot lid={lid}!"


class _GpuDecodeTestTrunk(torch.nn.Module):
    """Lightweight SM90 GPU trunk returning deterministic hidden & 3*H dspark_aux for DECODE tests."""

    def __init__(self, cfg: DeepSeekV41Config, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        g = torch.Generator(device=device).manual_seed(777)
        self._embed = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.1
        self._lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.1
        self.lm_head = SimpleNamespace(weight=self._lm_w)
        self.engram = SimpleNamespace(enabled=False)
        self.draft: _GpuDecodeTestDraft | None = None

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        engram_ref: Any = None,
        engram_staging: Any = None,
        static_engram_inputs: Any = None,
        member_media_spans: Any = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (step_meta, engram_ref, engram_staging, static_engram_inputs, member_media_spans, apply_final_norm)
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.01).unsqueeze(-1).to(torch.bfloat16)
        h = self._embed.index_select(0, ids) + pos_f
        aux = torch.cat([h, h * 0.5, h * 0.25], dim=-1) if capture_dspark_aux else None
        return h, aux

    def compute_sharded_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.matmul(hidden.float(), self._lm_w.float().t())

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_sharded_logits_from_hidden(hidden)

    def compute_sharded_greedy_argmax_from_hidden(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_sharded_logits_from_hidden(hidden)
        vals, ids = logits.max(dim=-1)
        return vals.contiguous(), (ids.to(torch.int32) + int(vocab_begin)).contiguous()

    def compute_sharded_greedy_argmax(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compute_sharded_greedy_argmax_from_hidden(hidden, vocab_begin=vocab_begin)


class _GpuDecodeTestDraft(torch.nn.Module):
    """Real 3-layer CUDA draft context seeder using draft_seed_norm_rope_quant_insert."""

    def __init__(self, cfg: DeepSeekV41Config, ws: DeepSeekV41Workspace, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.ws = ws
        g = torch.Generator(device=device).manual_seed(888)
        self._main_w = torch.randn((cfg.hidden_size, 3 * cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.05
        self._ctx_w = torch.randn((3 * cfg.head_dim, cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g) * 0.05
        self._nw0 = torch.ones((512,), dtype=torch.bfloat16, device=device)
        self._nw1 = torch.ones((512,), dtype=torch.bfloat16, device=device)
        self._nw2 = torch.ones((512,), dtype=torch.bfloat16, device=device)
        self._cos_sin = torch.randn((16384, 64), dtype=torch.float32, device=device, generator=g)
        self.autoregressive_calls = 0

    def combine_target_aux(self, aux: torch.Tensor) -> torch.Tensor:
        return torch.matmul(aux, self._main_w.t())

    def seed_context_kv_planar(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        req_slot_ids: torch.Tensor,
        row_requests: torch.Tensor,
    ) -> None:
        all_kv = torch.matmul(main_x, self._ctx_w.t()).view(main_x.shape[0], 3, 512).contiguous()
        torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
            all_kv,
            self._nw0, self._nw1, self._nw2,
            1e-6,
            positions,
            self._cos_sin,
            self.ws.swa_rings[self.cfg.num_hidden_layers + 0],
            self.ws.swa_rings[self.cfg.num_hidden_layers + 1],
            self.ws.swa_rings[self.cfg.num_hidden_layers + 2],
            req_slot_ids,
            row_requests,
            None,
            self.ws.swa_ring_cap,
            self.ws.swa_ring_stride_bytes,
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        self.autoregressive_calls += 1
        raise AssertionError("Ordinary DECODE must NOT run autoregressive draft forward!")


@pytest.mark.gpu
@REQUIRES_SM90
def test_ordinary_decode_maintains_draft_swa_eager_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary DECODE (spec_width=0) maintains 3-layer Draft SWA in eager & CG replay, zero eager fallback."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", "4")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FAST_PRECAPTURE", "1")
    device = torch.device("cuda:0")
    cfg = _flash_cfg(vocab_size=ops.VOCAB_SIZE, hidden_size=256)

    def _build_engine(enable_cg: bool) -> tuple[DeepSeekV41KeelEngine, _GpuDecodeTestDraft]:
        eng = DeepSeekV41KeelEngine(
            config=cfg,
            max_seqs=6,
            max_batch_tokens=64,
            page_tokens=64,
            dry_run=False,
            device="cuda:0",
            enable_draft=True,
            enable_cuda_graph=enable_cg,
        )
        eng.workspace = DeepSeekV41Workspace(
            cfg, max_seqs=6, max_batch_tokens=64, device=device, include_draft=True
        )
        eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
        # Bind tiny MLA & Index K pools so pages resolve cleanly.
        mla_parts = [
            torch.zeros((8, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * 288), dtype=torch.uint8, device=device)
            for lid in cfg.kv_source_layer_ids
        ]
        idx_parts = [
            torch.zeros((8, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * 68), dtype=torch.uint8, device=device)
            for lid in cfg.kv_source_layer_ids
        ]
        eng.workspace.bind_mla_latent_pool(mla_parts)
        eng.workspace.bind_index_k_pool(idx_parts)
        from tests.keel.helpers.contracts import init_graph_slots

        init_graph_slots(eng, 8)
        eng._pool_by_kind[KIND_MLA_LATENT] = KIND_MLA_LATENT
        eng._pool_by_kind[KIND_INDEX_K] = KIND_INDEX_K

        trunk = _GpuDecodeTestTrunk(cfg, device)
        draft = _GpuDecodeTestDraft(cfg, eng.workspace, device)
        trunk.draft = draft
        eng.model = trunk  # type: ignore[assignment]
        return eng, draft

    eng_eager, draft_eager = _build_engine(enable_cg=False)
    eng_cg, draft_cg = _build_engine(enable_cg=True)

    try:
        # Register & precapture DECODE bucket=4 on eng_cg so live replay uses precaptured graph with zero fallback.
        bucket = StepBucket(mode=ExecMode.DECODE, rows=[4], contexts=[512])
        eng_cg.cuda_graph_runner.register_buckets([bucket])
        captured = precapture_engine_cuda_graphs(
            eng_cg, [bucket], ctx_regimes=(0,), temperatures=(0.0,)
        )
        assert captured >= 1

        # Acquire 2 active slots (slot 0 and slot 2) inside bucket=4 (leaving 2 padded slots!)
        # and poison inactive slot 5 to confirm padded rows never corrupt unrelated slots.
        from tests.keel.helpers.contracts import slot_ops

        for eng in (eng_eager, eng_cg):
            ws = eng.workspace
            assert ws is not None
            for s in (0, 2, 5):
                _poison_slot_rings_and_state(ws, s, poison_byte=0xA5)
            for s, pos0 in ((0, 10), (2, 20)):
                slot_ops(eng, s, SamplingParams(temperature=0.0), [s, s + 1], 16)
                st = eng.slots.get(s)
                assert st is not None
                st.position = pos0
                for vb, ve in (
                    (ws.swa_early_valid_begin, ws.swa_early_valid_end),
                    (ws.swa_late_valid_begin, ws.swa_late_valid_end),
                    (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
                ):
                    vb[s], ve[s] = 0, pos0

        # Execute 3 ordinary DECODE steps (spec_width=0) on both eager and CUDA Graph engines!
        for step_idx in range(3):
            batch = StepBatch(
                mode=ExecMode.DECODE,
                members=[
                    StepMember(
                        slot=0, input_source=InputSource.TOKENS, spec_width=0,
                        position=10 + step_idx, flags=MEMBER_FLAG_SAMPLE, tokens_offset=0, tokens_len=1,
                    ),
                    StepMember(
                        slot=2, input_source=InputSource.TOKENS, spec_width=0,
                        position=20 + step_idx, flags=MEMBER_FLAG_SAMPLE, tokens_offset=1, tokens_len=1,
                    ),
                ],
                tokens=[30 + step_idx, 50 + step_idx],
            )
            res_e = eng_eager.execute_step(batch)
            res_c = eng_cg.execute_step(batch)
            assert [r.tokens for r in res_e] == [r.tokens for r in res_c]

        torch.cuda.synchronize()

        # Zero autoregressive draft steps, zero eager fallback on CG engine!
        assert draft_eager.autoregressive_calls == 0
        assert draft_cg.autoregressive_calls == 0
        assert eng_cg.cuda_graph_runner.replay_count >= 3

        assert eng_eager.workspace is not None and eng_cg.workspace is not None
        ws_e, ws_c = eng_eager.workspace, eng_cg.workspace

        # Both engines advanced early/late/draft in lockstep to 13 and 23, with bit-exact 3-layer draft SWA!
        for s, exp_end in ((0, 13), (2, 23)):
            for ws in (ws_e, ws_c):
                assert int(ws.swa_early_valid_end[s].item()) == exp_end
                assert int(ws.swa_late_valid_end[s].item()) == exp_end
                assert int(ws.swa_draft_valid_end[s].item()) == exp_end
            for d_idx in range(3):
                lid = cfg.num_hidden_layers + d_idx
                # Exact bit-for-bit equality between eager and CUDA Graph DECODE draft rings!
                assert torch.equal(ws_e.swa_rings[lid][s], ws_c.swa_rings[lid][s])
                # Verify the 3 written rows actually replaced the 0xA5 poison!
                for p in range(exp_end - 3, exp_end):
                    rs = p % ws_c.swa_ring_cap
                    row = ws_c.swa_rings[lid][s, rs * ops.SWA_DATA_BYTES : (rs + 1) * ops.SWA_DATA_BYTES]
                    assert not torch.all(row == 0xA5)

        # Inactive slot 5 remained 100% untouched poison!
        for d_idx in range(3):
            lid = cfg.num_hidden_layers + d_idx
            assert torch.all(ws_c.swa_rings[lid][5] == 0xA5)
    finally:
        eng_eager.shutdown()
        eng_cg.shutdown()


def test_frontier_restore_validates_snapshot_before_mutating_slot() -> None:
    ws = DeepSeekV41Workspace(
        _flash_cfg(), max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    ws.swa_early_valid_begin.fill_(71)
    source = torch.zeros(ws.snapshot_layout.total_bytes, dtype=torch.uint8)
    for slot, snapshot, end in ((0, source[:-1], 1), (-1, source, 1), (1, source, 129)):
        with pytest.raises(ValueError):
            ws.load_frontier_state(
                slot, src_snapshot=snapshot, early_range=(0, end),
                late_range=(0, 0), draft_range=(0, 0),
            )
        assert ws.swa_early_valid_begin.tolist() == [71, 71]
