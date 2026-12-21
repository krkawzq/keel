# SPDX-License-Identifier: Apache-2.0
"""Long-Context Indexer & Zero-Copy Page-Table Verification Suite.

Covers:
- Zero-copy `slot_id` page-table indexing in `gather_step_workspace_state`,
  `indexer_full_scan`, `indexer_c1_rescore`, `compress_norm_b1_insert`, and
  `StaticGraphStepBuffers` (including CUDA Graph capture/replay).
- `G=16/32` TMA warp-specialized Prefill C1 Rescore (TP1 & TP2 bit-exact
  parity, low-overlap sub-split stress test, mixed-request causal boundaries).
- Hierarchical Page-Envelope builder/invalidation/rebuild, zero false
  pruning on `env_valid == 0` pages, `strict` 100% lossless mode, and `topm`
  high-recall / 100% needle recall mode (C2 & L20, Prefill & Decode, TP1 & TP2,
  and CUDA Graph capture/replay).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any

import pytest
import torch

from tests.keel.helpers.long_context import (
    _make_clustered_mxfp4_index_data,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.step_context import (
    GATHER_FLAG_PAGE_TABLE,
    GATHER_FLAG_ZERO_COPY_IDX_PT,
    GATHER_FLAG_ZERO_COPY_MLA_PT,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(0)[0] != 9,
        reason="Requires Hopper SM90 GPU",
    ),
]


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


def _decode_mxfp4_k_page_ref(k_cache_page: torch.Tensor, rows_per_page: int) -> torch.Tensor:
    """Reference float32 dequantization of one planar 68 B/row MXFP4 index K page."""
    flat = k_cache_page.reshape(-1)
    data = flat[: rows_per_page * 64].view(rows_per_page, 64)
    scales_u8 = flat[rows_per_page * 64 : rows_per_page * 68].view(rows_per_page, 4)

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=k_cache_page.device,
    )
    lo = lut[(data & 0x0F).to(torch.long)]
    hi = lut[((data >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(rows_per_page, 128)

    s_u32 = scales_u8.to(torch.int32)
    s_f32 = torch.where(
        s_u32 == 0,
        torch.zeros_like(s_u32, dtype=torch.float32),
        (s_u32 << 23).view(torch.float32),
    )
    s_exp = s_f32.repeat_interleave(32, dim=-1)
    return vals * s_exp


def _decode_e4m3_u8(u8: torch.Tensor) -> torch.Tensor:
    return u8.view(torch.float8_e4m3fn).to(torch.float32)


# ============================================================================
# Zero-copy slot_id page-table indexing tests
# ============================================================================


@pytest.mark.slow
def test_gather_zero_copy_flags_parity():
    ns = _native_ns()
    device = torch.device("cuda:0")
    max_seqs = 32
    max_pages = 256
    req_cap = 17
    num_reqs = 16
    row_cap = 16
    page_tokens = 64

    ws_pt_mla = torch.randint(0, 4096, (max_seqs, max_pages), dtype=torch.int32, device=device)
    ws_pt_idx = torch.randint(0, 4096, (max_seqs, max_pages), dtype=torch.int32, device=device)
    ws_pc_mla = torch.full((max_seqs,), max_pages, dtype=torch.int32, device=device)
    ws_pc_idx = torch.full((max_seqs,), max_pages, dtype=torch.int32, device=device)

    slots = torch.tensor(
        [3, 19, 0, 27, 5, 11, 22, 8, 14, 30, 1, 17, 25, 6, 12, 29, -1],
        dtype=torch.int32,
        device=device,
    )
    positions_i32 = torch.arange(100, 100 + row_cap, dtype=torch.int32, device=device)
    row_requests = torch.arange(row_cap, dtype=torch.int32, device=device)
    query_spans = torch.zeros((req_cap, 3), dtype=torch.int32, device=device)
    for b in range(num_reqs):
        query_spans[b, 0] = b
        query_spans[b, 1] = 1
        query_spans[b, 2] = 100 + b
    dev_rows = torch.tensor([row_cap], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([num_reqs], dtype=torch.int32, device=device)
    src_flags = torch.zeros((req_cap,), dtype=torch.int32, device=device)
    z_ws = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    z_i64 = torch.zeros((max_seqs,), dtype=torch.int64, device=device)
    last_tok = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    draft_tok = torch.zeros((max_seqs, 5), dtype=torch.int32, device=device)

    def _run(flags: int):
        out_pt_mla = torch.full((req_cap, max_pages), -7, dtype=torch.int32, device=device)
        out_pt_idx = torch.full((req_cap, max_pages), -9, dtype=torch.int32, device=device)
        out_pc_mla = torch.zeros((req_cap,), dtype=torch.int32, device=device)
        out_pc_idx = torch.zeros((req_cap,), dtype=torch.int32, device=device)
        out_idx1 = torch.full((row_cap,), -1, dtype=torch.int64, device=device)
        out_idx2 = torch.full((row_cap,), -1, dtype=torch.int64, device=device)
        out_safe = torch.zeros((req_cap,), dtype=torch.int64, device=device)
        out_pos = torch.zeros((row_cap,), dtype=torch.int64, device=device)
        out_ids = torch.zeros((row_cap,), dtype=torch.int32, device=device)
        out_z = [torch.zeros((req_cap,), dtype=torch.int32, device=device) for _ in range(6)]
        out_rng_s = torch.zeros((req_cap,), dtype=torch.int64, device=device)
        out_rng_c = torch.zeros((req_cap,), dtype=torch.int64, device=device)
        g_flags = torch.tensor([flags], dtype=torch.int32, device=device)
        ns.gather_step_workspace_state(
            slots, positions_i32, row_requests, query_spans, dev_rows, dev_reqs,
            g_flags, src_flags,
            z_ws, z_ws, z_ws, z_ws, z_ws, z_ws, z_i64, z_i64, None, last_tok, draft_tok,
            ws_pt_mla, ws_pt_idx, ws_pc_mla, ws_pc_idx,
            out_safe, out_pos, out_ids, None, None,
            out_z[0], out_z[1], out_z[2], out_z[3], out_z[4], out_z[5],
            out_rng_s, out_rng_c, None,
            out_pt_mla, out_pc_mla, out_idx1, 1, out_idx2, 2, page_tokens,
            out_pt_idx, out_pc_idx, None, None, 16,
        )
        return out_pt_mla, out_pt_idx, out_pc_mla, out_pc_idx, out_idx1, out_idx2

    ref = _run(GATHER_FLAG_PAGE_TABLE)
    zc_idx = _run(GATHER_FLAG_PAGE_TABLE | GATHER_FLAG_ZERO_COPY_IDX_PT)
    zc_both = _run(
        GATHER_FLAG_PAGE_TABLE | GATHER_FLAG_ZERO_COPY_IDX_PT | GATHER_FLAG_ZERO_COPY_MLA_PT
    )

    # IDX zero-copy: MLA copied identically, IDX untouched (-9), counts + slot mappings bit-exact!
    assert torch.equal(zc_idx[0], ref[0])
    assert torch.all(zc_idx[1] == -9)
    assert torch.equal(zc_idx[2], ref[2])
    assert torch.equal(zc_idx[3], ref[3])
    assert torch.equal(zc_idx[4], ref[4])
    assert torch.equal(zc_idx[5], ref[5])

    # Both MLA + IDX zero-copy: neither table copied, counts + slot mappings still bit-exact!
    assert torch.all(zc_both[0] == -7)
    assert torch.all(zc_both[1] == -9)
    assert torch.equal(zc_both[2], ref[2])
    assert torch.equal(zc_both[3], ref[3])
    assert torch.equal(zc_both[4], ref[4])
    assert torch.equal(zc_both[5], ref[5])


@pytest.mark.slow
def test_indexer_full_scan_and_c1_rescore_req_slot_ids_parity():
    ns = _native_ns()
    device = torch.device("cuda:0")
    max_seqs = 32
    num_reqs = 4
    rows_per_req = 4
    T = num_reqs * rows_per_req + 2  # include 2 padded sentinel rows
    max_pages = 128
    rows_per_page = 64

    num_phys_pages = 600
    k_cache = torch.randint(0, 256, (num_phys_pages, rows_per_page, 68), dtype=torch.uint8, device=device)
    q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=device)
    q_scale = torch.randint(120, 132, (T, 32, 4), dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    weights = torch.randn((T, 32), dtype=torch.float32, device=device)

    ws_pt = torch.full((max_seqs, max_pages), -1, dtype=torch.int32, device=device)
    slots = [23, 5, 31, 11]
    for s in slots:
        ws_pt[s] = torch.randint(0, num_phys_pages, (max_pages,), dtype=torch.int32, device=device)

    # Dense copied page table [num_reqs + 1, max_pages] with sentinel row at index num_reqs.
    req_slot_ids = torch.tensor(slots + [-1], dtype=torch.int32, device=device)
    dense_pt = torch.full((num_reqs + 1, max_pages), -1, dtype=torch.int32, device=device)
    for r, s in enumerate(slots):
        dense_pt[r] = ws_pt[s]

    row_reqs = torch.tensor(
        [r for r in range(num_reqs) for _ in range(rows_per_req)] + [num_reqs, num_reqs],
        dtype=torch.int32,
        device=device,
    )
    limits = torch.tensor(
        [6000 + 37 * i for i in range(num_reqs * rows_per_req)] + [0, 0],
        dtype=torch.int32,
        device=device,
    )

    # 1. Full scan (L20 candidate source: both topk + cand_blocks)
    topk_ref = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    cand_ref = torch.full((T, 2048), -2, dtype=torch.int32, device=device)
    pos_ref = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    cnt_ref = torch.full((T,), -2, dtype=torch.int32, device=device)
    ns.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, dense_pt, row_reqs, limits,
        topk_ref, cand_ref, rows_per_page, 8, max_pages * rows_per_page,
        None, pos_ref, cnt_ref, False, 4, None,
    )

    topk_zc = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    cand_zc = torch.full((T, 2048), -2, dtype=torch.int32, device=device)
    pos_zc = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    cnt_zc = torch.full((T,), -2, dtype=torch.int32, device=device)
    ns.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, ws_pt, row_reqs, limits,
        topk_zc, cand_zc, rows_per_page, 8, max_pages * rows_per_page,
        None, pos_zc, cnt_zc, False, 4, req_slot_ids,
    )
    assert torch.equal(topk_zc, topk_ref)
    assert torch.equal(cand_zc, cand_ref)
    assert torch.equal(pos_zc, pos_ref)
    assert torch.equal(cnt_zc, cnt_ref)

    # 2. C1 Rescore parity with req_slot_ids
    res_ref = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    res_zc = torch.full((T, 512), -2, dtype=torch.int32, device=device)
    ns.indexer_c1_rescore(
        q_quant, q_scale, weights, k_cache, dense_pt, row_reqs, limits,
        cand_ref, res_ref, rows_per_page, 8, None, None, None, None,
    )
    ns.indexer_c1_rescore(
        q_quant, q_scale, weights, k_cache, ws_pt, row_reqs, limits,
        cand_ref, res_zc, rows_per_page, 8, None, None, None, req_slot_ids,
    )
    assert torch.equal(res_zc, res_ref)


@pytest.mark.slow
def test_compressor_slot_indexed_page_table_parity():
    ns = _native_ns()
    device = torch.device("cuda:0")
    max_seqs = 16
    num_reqs = 4
    max_pages = 32
    tokens_per_page = 64
    head_dim = 512

    slots = [13, 2, 9, 6]
    ws_pt = torch.full((max_seqs, max_pages), -1, dtype=torch.int32, device=device)
    dense_pt = torch.full((num_reqs, max_pages), -1, dtype=torch.int32, device=device)
    next_p = 0
    for r, s in enumerate(slots):
        pages = torch.arange(next_p, next_p + 4, dtype=torch.int32, device=device)
        next_p += 4
        ws_pt[s, :4] = pages
        dense_pt[r, :4] = pages

    kv_score = torch.randn((num_reqs, head_dim * 2), dtype=torch.bfloat16, device=device)
    norm_w = torch.ones((head_dim,), dtype=torch.bfloat16, device=device)
    cos_sin = torch.zeros((256, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0
    query_spans = torch.tensor(
        [[0, 1, 1], [1, 1, 3], [2, 1, 5], [3, 1, 7]], dtype=torch.int32, device=device
    )
    positions = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device=device)
    row_requests = torch.arange(num_reqs, dtype=torch.int32, device=device)
    req_slots = torch.tensor(slots, dtype=torch.int32, device=device)
    page_stride = (tokens_per_page // 2) * 288

    def _run(pt: torch.Tensor, by_slot: bool) -> torch.Tensor:
        mla_cache = torch.zeros((next_p, page_stride), dtype=torch.uint8, device=device)
        pend_in_lat = torch.zeros((max_seqs, head_dim), dtype=torch.float32, device=device)
        pend_in_gate = torch.zeros((max_seqs, head_dim), dtype=torch.float32, device=device)
        pend_in_pos = torch.full((max_seqs,), -1, dtype=torch.int32, device=device)
        for b, s in enumerate(slots):
            pend_in_lat[s] = float(b + 1)
            pend_in_gate[s] = 0.5
            pend_in_pos[s] = int(query_spans[b, 2].item()) - 1
        pend_out_lat = pend_in_lat.clone()
        pend_out_gate = pend_in_gate.clone()
        pend_out_pos = pend_in_pos.clone()
        latent_out = torch.empty((num_reqs, head_dim), dtype=torch.bfloat16, device=device)
        ns.compress_norm_b1_insert(
            2, kv_score, norm_w, 1e-6, positions, cos_sin, query_spans, row_requests,
            req_slots, pt, tokens_per_page, mla_cache, page_stride,
            pend_in_lat, pend_in_gate, pend_in_pos,
            pend_out_lat, pend_out_gate, pend_out_pos,
            None, None, None, latent_out, None, by_slot,
        )
        return mla_cache

    out_dense = _run(dense_pt, False)
    out_slot = _run(ws_pt, True)
    assert torch.equal(out_slot, out_dense)


def _mini_cfg(*, max_pos: int = 16384, page_tokens: int = 64) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        q_lora_rank=64,
        o_lora_rank=64,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1, 1, 2, 1, 2, 1),
        kv_source_layer_ids=(0, 2, 4),
        index_source_layer_ids=(0, 2, 4),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer_id=0,
        candidate_topk_blocks=16,
        candidate_block_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=(1,),
        engram_raw_config={},
        num_draft_layers=2,
        dspark_target_layer_ids=(3, 4, 5),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=page_tokens,
        max_spec_tokens=4,
    )


@pytest.mark.slow
def test_static_graph_step_buffers_zero_copy_idx_pt():
    cfg = _mini_cfg(max_pos=16384, page_tokens=64)
    device = torch.device("cuda:0")
    ws = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=64, device=device, include_draft=False)
    for slot, base in ((2, 100), (5, 200), (9, 300)):
        ws.set_slot_pages(slot, KIND_MLA_LATENT, 0, [base, base + 1, base + 2])
        ws.set_slot_pages(slot, KIND_INDEX_K, 0, [base + 50, base + 51, base + 52])

    # ctx_regime=0 keeps backward-compatible copied page_table_idx.
    buf0 = StaticGraphStepBuffers(
        mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0
    )
    assert buf0._zero_copy_idx_pt is False
    assert buf0.step_meta.swa_metadata.page_table_idx_is_slot_indexed is False

    # ctx_regime=2 enables zero-copy workspace slot_page_table_idx automatically!
    buf2 = StaticGraphStepBuffers(
        mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=2
    )
    assert buf2._zero_copy_idx_pt is True
    assert buf2.page_table_idx is ws.slot_page_table_idx
    assert buf2.step_meta.swa_metadata.page_table_idx_is_slot_indexed is True

    ok = buf2.populate_decode(
        member_slots=[2, 5, 9],
        member_positions=[120, 121, 122],
        flat_tokens=[10, 20, 30],
        temperatures=[0.0, 0.0, 0.0],
    )
    assert ok is True
    assert int(buf2.gather_flags.item()) & GATHER_FLAG_ZERO_COPY_IDX_PT

    # Explicit page_tables dict is rejected cleanly so workspace.slot_page_table_idx is never mutated.
    ok_explicit = buf2.populate_decode(
        member_slots=[2, 5, 9],
        member_positions=[120, 121, 122],
        flat_tokens=[10, 20, 30],
        temperatures=[0.0, 0.0, 0.0],
        page_tables={(2, KIND_MLA_LATENT): [1], (2, KIND_INDEX_K): [2]},
    )
    assert ok_explicit is False

    # Capture & replay gather_workspace_state inside a CUDA Graph!
    buf2.populate_decode(
        member_slots=[2, 5, 9],
        member_positions=[120, 121, 122],
        flat_tokens=[10, 20, 30],
        temperatures=[0.0, 0.0, 0.0],
    )
    buf2.gather_workspace_state()
    ref_idx_map = buf2.idx_slot_mapping_by_cr[2].clone()
    ref_pc_idx = buf2.page_counts_idx.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        buf2.gather_workspace_state()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf2.idx_slot_mapping_by_cr[2], ref_idx_map)
    assert torch.equal(buf2.page_counts_idx, ref_pc_idx)


# ============================================================================
# G=16/32 TMA Warp-Specialized Prefill C1 Rescore tests
# ============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("num_rows", [512, 1024, 2048])
@pytest.mark.parametrize("overlap_mode", ["high_overlap", "low_overlap_subsplit"])
def test_c1_rescore_g16_g32_bit_exact_tp1(num_rows: int, overlap_mode: str, monkeypatch):
    ns = _native_ns()
    device = torch.device("cuda:0")
    torch.manual_seed(42 + num_rows)

    tokens_per_page = 64
    num_pages = 512
    max_cand = 2048
    max_blocks = (num_pages * tokens_per_page) // 8

    k_cache = torch.randint(0, 256, (num_pages, tokens_per_page, 68), dtype=torch.uint8, device=device)
    q_quant = torch.randint(0, 256, (num_rows, 32, 64), dtype=torch.uint8, device=device)
    q_scale = torch.randint(120, 132, (num_rows, 32, 4), dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    weights = torch.randn((num_rows, 32), dtype=torch.float32, device=device)

    # 2 requests to exercise group splitting across request boundaries.
    r0_len = num_rows // 2 + 13
    row_reqs = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    row_reqs[r0_len:] = 1
    page_table = torch.stack(
        [
            torch.arange(num_pages, dtype=torch.int32, device=device),
            torch.flip(torch.arange(num_pages, dtype=torch.int32, device=device), dims=[0]),
        ],
        dim=0,
    )
    limits = torch.full((num_rows,), num_pages * tokens_per_page, dtype=torch.int32, device=device)
    limits[:16] = torch.arange(400, 400 + 16 * 16, 16, dtype=torch.int32, device=device)

    if overlap_mode == "high_overlap":
        # Strictly unique sorted candidate blocks with ~95% neighbor overlap.
        cand_blocks = torch.empty((num_rows, max_cand), dtype=torch.int32, device=device)
        for r in range(num_rows):
            shift = ((r // 16) * 8) % (max_blocks - max_cand)
            cand_blocks[r] = torch.arange(shift, shift + max_cand, dtype=torch.int32, device=device)
    else:
        # Stress test: strictly unique disjoint subsets per row -> union > 4096 forces sub-split!
        cand_blocks = torch.empty((num_rows, max_cand), dtype=torch.int32, device=device)
        for r in range(num_rows):
            perm = torch.randperm(max_blocks, device=device, dtype=torch.int32)[:max_cand]
            cand_blocks[r], _ = torch.sort(perm)

    ws = torch.empty((48 * 1024 * 1024,), dtype=torch.uint8, device=device)

    def _run_g(g_str: str):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_C1_RESCORE_G", g_str)
        out_idx = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        out_pos = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        out_cnt = torch.full((num_rows,), -2, dtype=torch.int32, device=device)
        ns.indexer_c1_rescore(
            q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            cand_blocks, out_idx, tokens_per_page, 8, ws, out_pos, out_cnt,
        )
        torch.cuda.synchronize()
        return out_idx, out_pos, out_cnt

    ref8 = _run_g("8")
    out16 = _run_g("16")
    out32 = _run_g("32")

    assert torch.equal(out16[0], ref8[0]), "G=16 topk_indices mismatch vs G=8"
    assert torch.equal(out16[1], ref8[1]), "G=16 topk_positions mismatch vs G=8"
    assert torch.equal(out16[2], ref8[2]), "G=16 topk_counts mismatch vs G=8"
    assert torch.equal(out32[0], ref8[0]), "G=32 topk_indices mismatch vs G=8"
    assert torch.equal(out32[1], ref8[1]), "G=32 topk_positions mismatch vs G=8"
    assert torch.equal(out32[2], ref8[2]), "G=32 topk_counts mismatch vs G=8"


def _tp2_c1_rescore_worker(rank: int, tp_size: int, q_in: Any, q_out: Any) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    ns = _native_ns()

    num_rows = 1024
    tokens_per_page = 64
    num_pages = 256
    max_cand = 2048
    handle = ns.indexer_tp_create(rank, tp_size, num_rows)
    blob = ns.indexer_tp_export_blob(handle).cpu().numpy()
    q_out.put((rank, blob))
    all_blobs = torch.from_numpy(q_in.get()).contiguous()
    ns.indexer_tp_import_blobs(handle, all_blobs)

    g = torch.Generator(device=device)
    g.manual_seed(777)
    k_cache = torch.randint(0, 256, (num_pages, tokens_per_page, 68), generator=g, dtype=torch.uint8, device=device)
    q_quant = torch.randint(0, 256, (num_rows, 32, 64), generator=g, dtype=torch.uint8, device=device)
    q_scale = torch.randint(120, 132, (num_rows, 32, 4), generator=g, dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    weights = torch.randn((num_rows, 32), generator=g, dtype=torch.float32, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    row_reqs = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    limits = torch.full((num_rows,), num_pages * tokens_per_page, dtype=torch.int32, device=device)
    cand_blocks = torch.arange(0, max_cand, dtype=torch.int32, device=device).unsqueeze(0).expand(num_rows, -1).contiguous()
    ws = torch.empty((48 * 1024 * 1024,), dtype=torch.uint8, device=device)

    results = {}
    for g_str in ("8", "16", "32"):
        os.environ["KEEL_DEEPSEEK_V41_C1_RESCORE_G"] = g_str
        out_idx = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        ns.indexer_c1_rescore_tp_sharded(
            handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            cand_blocks, out_idx, tokens_per_page, 8, ws, None, None,
        )
        torch.cuda.synchronize()
        results[g_str] = out_idx.cpu().numpy()

    ns.indexer_tp_close(handle)
    q_out.put((rank, results))


@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 Hopper GPUs for TP2")
def test_c1_rescore_g16_g32_bit_exact_tp2():
    import numpy as np
    ctx = mp.get_context("spawn")
    q_in = [ctx.Queue() for _ in range(2)]
    q_out = ctx.Queue()
    procs = [
        ctx.Process(target=_tp2_c1_rescore_worker, args=(r, 2, q_in[r], q_out))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    blobs = {}
    for _ in range(2):
        r, b = q_out.get(timeout=60)
        blobs[r] = b
    all_blobs = np.stack([blobs[0], blobs[1]], axis=0)
    for r in range(2):
        q_in[r].put(all_blobs)
    outs = {}
    for _ in range(2):
        r, res = q_out.get(timeout=120)
        outs[r] = res
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    for g_str in ("16", "32"):
        assert np.array_equal(outs[0][g_str], outs[0]["8"]), f"TP2 rank0 G={g_str} mismatch vs G=8"
        assert np.array_equal(outs[1][g_str], outs[0]["8"]), f"TP2 rank1 G={g_str} mismatch vs G=8"


# ============================================================================
# Hierarchical Page-Envelope coarse-to-fine pruning tests
# ============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("rows_per_page", [32, 64])
def test_page_envelope_mathematical_bounds(rows_per_page: int):
    ns = _native_ns()
    device = torch.device("cuda:0")
    torch.manual_seed(99 + rows_per_page)
    num_pages = 128

    k_cache = torch.randint(0, 256, (num_pages, rows_per_page, 68), dtype=torch.uint8, device=device)
    # Use realistic finite UE8M0 scales (115..135) so values don't overflow FP32.
    scale_plane = k_cache.view(num_pages, -1)[:, rows_per_page * 64 : rows_per_page * 68]
    scale_plane.copy_(
        torch.randint(115, 136, scale_plane.shape, dtype=torch.uint8, device=device)
    )

    env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=device)

    ns.indexer_rebuild_page_envelopes(
        k_cache, rows_per_page, env_data, env_scales, env_valid, None, True
    )
    torch.cuda.synchronize()
    assert torch.all(env_valid == 1)

    for p in range(0, num_pages, 4):
        k_dq = _decode_mxfp4_k_page_ref(k_cache[p], rows_per_page)  # [rpp, 128]
        mid_dq = _decode_e4m3_u8(env_data[p, :128]) * env_scales[p, 0]
        rad_dq = _decode_e4m3_u8(env_data[p, 128:256]) * env_scales[p, 1]
        lo = (mid_dq - rad_dq).unsqueeze(0)
        hi = (mid_dq + rad_dq).unsqueeze(0)
        # Strict containment: k_j[d] in [mid_dq[d] - rad_dq[d], mid_dq[d] + rad_dq[d]]!
        tol = 1e-6 * (k_dq.abs() + 1.0)
        assert bool(((k_dq >= lo - tol) & (k_dq <= hi + tol)).all().item()), (
            f"Envelope bound violated on page {p}"
        )


@pytest.mark.slow
def test_page_envelope_invalidation_and_handoff_zero_false_pruning():
    ns = _native_ns()
    device = torch.device("cuda:0")
    rows_per_page = 32
    L = 131072
    num_pages = L // rows_per_page

    # Place needles inside pages that will be marked env_valid == 0 (simulating unbuilt/restored pages)!
    unbuilt_pages = [17, 513, 1999, 3210]
    needles = [p * rows_per_page + 11 for p in unbuilt_pages]
    q_quant, q_scale, weights, k_cache, page_table = _make_clustered_mxfp4_index_data(
        num_tokens_q=8, num_kv_rows=L, rows_per_page=rows_per_page,
        device=device, seed=2026, needle_positions=needles,
    )
    env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=device)
    ns.indexer_rebuild_page_envelopes(
        k_cache, rows_per_page, env_data, env_scales, env_valid, None, True
    )
    assert int(env_valid.sum().item()) == num_pages

    # Simulate partial writes touching `unbuilt_pages` (non-closing row 5): MUST invalidate env_valid!
    partial_slots = torch.tensor(
        [p * rows_per_page + 5 for p in unbuilt_pages], dtype=torch.int64, device=device
    )
    ns.indexer_invalidate_page_envelopes(partial_slots, rows_per_page, env_valid)
    ns.indexer_update_page_envelopes(k_cache, partial_slots, rows_per_page, env_data, env_scales, env_valid)
    for p in unbuilt_pages:
        assert int(env_valid[p].item()) == 0
    assert int(env_valid.sum().item()) == num_pages - len(unbuilt_pages)

    # Corrupt env_data of unbuilt pages to -max so if they were EVER scored via envelope they'd be pruned!
    env_data[unbuilt_pages].fill_(0xFE)
    env_scales[unbuilt_pages, 0] = -1e6
    env_scales[unbuilt_pages, 1] = 0.0

    row_reqs = torch.zeros((8,), dtype=torch.int32, device=device)
    limits = torch.full((8,), L, dtype=torch.int32, device=device)
    ws = torch.empty((48 * 1024 * 1024,), dtype=torch.uint8, device=device)
    out_topm = torch.full((8, 512), -1, dtype=torch.int32, device=device)
    ns.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
        out_topm, None, rows_per_page, 8, L, ws, None, None, False, 1, None,
        env_data, env_scales, env_valid, 2, 65536, 0.15, 0.25, 256, 8,
    )
    torch.cuda.synchronize()
    row0_set = set(out_topm[0].cpu().tolist())
    for npos in needles:
        assert npos in row0_set, f"Unbuilt page needle {npos} was falsely pruned!"

    # Closing row rebuilds envelope and restores env_valid == 1.
    closing_slots = torch.tensor(
        [p * rows_per_page + (rows_per_page - 1) for p in unbuilt_pages], dtype=torch.int64, device=device
    )
    ns.indexer_update_page_envelopes(k_cache, closing_slots, rows_per_page, env_data, env_scales, env_valid)
    for p in unbuilt_pages:
        assert int(env_valid[p].item()) == 1


@pytest.mark.slow
@pytest.mark.parametrize("rows_per_page,is_source", [(32, False), (64, True)])
@pytest.mark.parametrize("num_rows,allow_g32", [(8, False), (64, True)])
def test_page_envelope_strict_and_topm_parity_tp1(
    rows_per_page: int, is_source: bool, num_rows: int, allow_g32: bool
):
    ns = _native_ns()
    device = torch.device("cuda:0")
    L = 131072
    num_pages = L // rows_per_page
    needles = [1234, 41234, 88888, 120555]

    q_quant, q_scale, weights, k_cache, page_table = _make_clustered_mxfp4_index_data(
        num_tokens_q=num_rows, num_kv_rows=L, rows_per_page=rows_per_page,
        device=device, seed=31415 + rows_per_page + num_rows, needle_positions=needles,
    )
    env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=device)
    ns.indexer_rebuild_page_envelopes(
        k_cache, rows_per_page, env_data, env_scales, env_valid, None, True
    )

    row_reqs = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    limits = torch.full((num_rows,), L, dtype=torch.int32, device=device)
    ws = torch.empty((48 * 1024 * 1024,), dtype=torch.uint8, device=device)

    def _run(mode: int):
        out_idx = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        out_cand = torch.full((num_rows, 2048), -2, dtype=torch.int32, device=device) if is_source else None
        out_pos = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        out_cnt = torch.full((num_rows,), -2, dtype=torch.int32, device=device)
        ns.indexer_full_scan(
            q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            out_idx, out_cand, rows_per_page, 8, L, ws, out_pos, out_cnt,
            allow_g32, 0, None,
            env_data if mode != 0 else None,
            env_scales if mode != 0 else None,
            env_valid if mode != 0 else None,
            mode, 65536, 0.20, 0.25, 256, 8,
        )
        torch.cuda.synchronize()
        return out_idx, out_cand, out_pos, out_cnt

    ref = _run(0)
    strict = _run(1)
    topm = _run(2)

    # Strict mode: 100.00% lossless exact FP32 recall!
    # Compare against exact single-row FP32 reference (baseline G=32/MR5 uses FP16 score staging at >32K).
    if num_rows <= 8:
        assert torch.equal(strict[0], ref[0]), "Strict mode topk_indices mismatch vs exact full scan!"
        if is_source:
            assert torch.equal(strict[1], ref[1]), "Strict mode candidate_blocks mismatch vs exact full scan!"
    else:
        for r_chk in (0, 5, 27, num_rows - 1):
            ref_r1 = torch.full((1, 512), -2, dtype=torch.int32, device=device)
            cand_r1 = torch.full((1, 2048), -2, dtype=torch.int32, device=device) if is_source else None
            ns.indexer_full_scan(
                q_quant[r_chk : r_chk + 1].contiguous(),
                q_scale[r_chk : r_chk + 1].contiguous(),
                weights[r_chk : r_chk + 1].contiguous(),
                k_cache, page_table, row_reqs[:1], limits[:1],
                ref_r1, cand_r1, rows_per_page, 8, L, ws, None, None, False, 1, None,
            )
            torch.cuda.synchronize()
            assert torch.equal(strict[0][r_chk], ref_r1[0]), f"Strict row {r_chk} mismatch vs exact FP32!"
            if is_source:
                assert torch.equal(strict[1][r_chk], cand_r1[0]), f"Strict cand row {r_chk} mismatch vs exact FP32!"

    # TopM mode: >= 99.0% Top-512 recall AND 100% single-token needle recall!
    ref_cpu = ref[0].cpu().tolist()
    topm_cpu = topm[0].cpu().tolist()
    recalls = []
    for r in range(num_rows):
        s_ref = set(ref_cpu[r])
        s_tm = set(topm_cpu[r])
        recalls.append(len(s_ref & s_tm) / 512.0)
        for npos in needles:
            assert npos in s_tm, f"Needle {npos} missed on row {r}"
    mean_recall = sum(recalls) / len(recalls)
    assert mean_recall >= 0.99, f"TopM recall too low: {mean_recall:.4f}"

    # Verify CUDA Graph capture/replay determinism in topm mode!
    out_g = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
    cand_g = torch.full((num_rows, 2048), -2, dtype=torch.int32, device=device) if is_source else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ns.indexer_full_scan(
            q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            out_g, cand_g, rows_per_page, 8, L, ws, None, None,
            allow_g32, 0, None, env_data, env_scales, env_valid,
            2, 65536, 0.20, 0.25, 256, 8,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, topm[0])


def _tp2_envelope_worker(rank: int, tp_size: int, q_in: Any, q_out: Any) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    ns = _native_ns()

    num_rows = 64
    rows_per_page = 32
    L = 131072
    num_pages = L // rows_per_page
    needles = [2048 + 7, 65536 + 19, 100000 + 3]

    handle = ns.indexer_tp_create(rank, tp_size, num_rows)
    blob = ns.indexer_tp_export_blob(handle).cpu().numpy()
    q_out.put((rank, blob))
    all_blobs = torch.from_numpy(q_in.get()).contiguous()
    ns.indexer_tp_import_blobs(handle, all_blobs)

    q_quant, q_scale, weights, k_cache, page_table = _make_clustered_mxfp4_index_data(
        num_tokens_q=num_rows, num_kv_rows=L, rows_per_page=rows_per_page,
        device=device, seed=8888, needle_positions=needles,
    )
    env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=device)
    ns.indexer_rebuild_page_envelopes(
        k_cache, rows_per_page, env_data, env_scales, env_valid, None, True
    )

    row_reqs = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    limits = torch.full((num_rows,), L, dtype=torch.int32, device=device)
    ws = torch.empty((48 * 1024 * 1024,), dtype=torch.uint8, device=device)

    outs = {}
    for mode in (0, 1, 2):
        out_idx = torch.full((num_rows, 512), -2, dtype=torch.int32, device=device)
        ns.indexer_full_scan_tp_sharded(
            handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            out_idx, None, rows_per_page, 8, L, ws, None, None, True, 0, None,
            env_data if mode != 0 else None,
            env_scales if mode != 0 else None,
            env_valid if mode != 0 else None,
            mode, 65536, 0.20, 0.25, 256, 8,
        )
        torch.cuda.synchronize()
        outs[mode] = out_idx.cpu().numpy()

    # Exact FP32 single-row reference on sample rows (mode=0 at L=131K TP2 uses FP16 staging).
    ref_r1 = {}
    for r_chk in (0, 17, 63):
        o = torch.full((1, 512), -2, dtype=torch.int32, device=device)
        ns.indexer_full_scan(
            q_quant[r_chk : r_chk + 1].contiguous(),
            q_scale[r_chk : r_chk + 1].contiguous(),
            weights[r_chk : r_chk + 1].contiguous(),
            k_cache, page_table, row_reqs[:1], limits[:1],
            o, None, rows_per_page, 8, L, ws, None, None, False, 1, None,
        )
        torch.cuda.synchronize()
        ref_r1[r_chk] = o[0].cpu().numpy()
    outs["ref_r1"] = ref_r1

    ns.indexer_tp_close(handle)
    q_out.put((rank, outs))


@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 Hopper GPUs for TP2")
def test_page_envelope_tp2_strict_and_topm():
    import numpy as np
    ctx = mp.get_context("spawn")
    q_in = [ctx.Queue() for _ in range(2)]
    q_out = ctx.Queue()
    procs = [
        ctx.Process(target=_tp2_envelope_worker, args=(r, 2, q_in[r], q_out))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    blobs = {}
    for _ in range(2):
        r, b = q_out.get(timeout=60)
        blobs[r] = b
    all_blobs = np.stack([blobs[0], blobs[1]], axis=0)
    for r in range(2):
        q_in[r].put(all_blobs)
    outs = {}
    for _ in range(2):
        r, res = q_out.get(timeout=120)
        outs[r] = res
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    # Strict mode: 100% bit-exact parity across both ranks AND exact FP32 reference!
    assert np.array_equal(outs[0][1], outs[1][1])
    for r_chk, ref_row in outs[0]["ref_r1"].items():
        assert np.array_equal(outs[0][1][r_chk], ref_row)
    # TopM mode: identical across ranks, >= 99% recall + 100% needle recall!
    assert np.array_equal(outs[0][2], outs[1][2])
    ref_cpu = outs[0][1].tolist()
    tm_cpu = outs[0][2].tolist()
    recalls = [len(set(ref_cpu[r]) & set(tm_cpu[r])) / 512.0 for r in range(len(ref_cpu))]
    assert sum(recalls) / len(recalls) >= 0.99
    for npos in (2048 + 7, 65536 + 19, 100000 + 3):
        assert npos in set(tm_cpu[0])
