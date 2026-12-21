# SPDX-License-Identifier: Apache-2.0
"""SM90a native end-to-end tests linking KV write ops, Sparse MLA, and Spec/HX."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_ops(),
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 _C.so",
    ),
]


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _ref_attention_bf16_raw(
    *,
    q: torch.Tensor,
    sink: torch.Tensor,
    rope: torch.Tensor,
    mode: int,
    query_spans: torch.Tensor,
    row_requests: torch.Tensor,
    swa_hist_rings: torch.Tensor,
    swa_hist_slot_ids: torch.Tensor,
    swa_hist_valid_begin: torch.Tensor,
    swa_hist_valid_end: torch.Tensor,
    swa_curr_rings: torch.Tensor,
    swa_curr_slot_ids: torch.Tensor,
    swa_hist_cap: int,
    swa_curr_cap: int,
    long_kv: int,
    page_table: torch.Tensor | None,
    tokens_per_page: int,
    latent_cache: torch.Tensor | None,
    topk_positions: torch.Tensor | None,
    topk_counts: torch.Tensor | None,
) -> torch.Tensor:
    out_cpu = torch.empty_like(q, device="cpu")
    ops.sparse_mla_forward(
        mode=mode,
        long_kv=long_kv,
        tp=64 // q.shape[1],
        ctx_form=ops.CTX_BF16_RAW,
        max_rows=q.shape[0],
        max_visible=2048,
        q=q.cpu(),
        sink=sink.cpu(),
        rope=rope.cpu(),
        query_spans=query_spans.cpu(),
        row_requests=row_requests.cpu(),
        swa_hist_rings=swa_hist_rings.cpu(),
        swa_hist_slot_ids=swa_hist_slot_ids.cpu(),
        swa_hist_valid_begin=swa_hist_valid_begin.cpu(),
        swa_hist_valid_end=swa_hist_valid_end.cpu(),
        swa_curr_rings=swa_curr_rings.cpu(),
        swa_curr_slot_ids=swa_curr_slot_ids.cpu(),
        swa_hist_cap=swa_hist_cap,
        swa_curr_cap=swa_curr_cap,
        swa_hist_stride_bytes=swa_hist_rings.shape[1],
        swa_curr_stride_bytes=swa_curr_rings.shape[1],
        page_table=page_table.cpu() if page_table is not None else None,
        page_counts=None,
        committed_tokens=None,
        tokens_per_page=tokens_per_page,
        latent_cache=latent_cache.cpu() if latent_cache is not None else None,
        latent_page_stride_bytes=latent_cache.shape[1] if latent_cache is not None else 0,
        topk_positions=topk_positions.cpu() if topk_positions is not None else None,
        topk_counts=topk_counts.cpu() if topk_counts is not None else None,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
        workspace=torch.empty(0, dtype=torch.uint8),
        out_bf16=out_cpu,
        out_fp8=None,
        out_fp8_scales=None,
    )
    return out_cpu.to(q.device)


def test_native_ops_loaded() -> None:
    assert ops.has_native_ops()
    for name in (
        "sparse_mla_prepare",
        "sparse_mla_forward",
        "pack_indexer_topk",
        "swa_rope_quant_insert",
        "swa_prefill_commit",
        "compress_norm_b1_insert",
        "commit_c2_pending",
        "commit_verify_c2_pending",
        "hx_create",
        "markov_prepare",
        "markov_draft_step",
        "verify_accept_step",
        "sample_decode_step",
    ):
        assert ops.has_native_op(name), f"missing native op {name}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2, ops.LONG_KV_C1])
def test_kv_write_to_native_sparse_mla_all_4_modes(tp: int, long_kv: int) -> None:
    """End-to-end chain: KV write ops -> pack_indexer_topk + sparse_mla -> Sm90NativeSparseMlaBackend."""
    torch.manual_seed(42 + tp * 10 + long_kv)
    device = torch.device("cuda")
    n_heads = 64 // tp
    tokens_per_page = 64
    ratio = 1 if long_kv == ops.LONG_KV_C1 else (2 if long_kv == ops.LONG_KV_C2 else 0)
    rows_per_page = tokens_per_page // ratio if ratio > 0 else 0
    latent_stride = rows_per_page * 288 if ratio > 0 else 0

    ring_cap = 136
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    rope = _make_cos_sin(1024, device)
    sink = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.2

    num_slots = 4
    hist_len = 140
    swa_rings = torch.zeros((num_slots, ring_stride), dtype=torch.uint8, device=device)
    latent_cache = (
        torch.zeros((16, latent_stride), dtype=torch.uint8, device=device)
        if ratio > 0
        else None
    )
    page_table_all = torch.tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        dtype=torch.int32,
        device=device,
    )

    c2_in_l = torch.zeros((num_slots, 512), dtype=torch.float32, device=device)
    c2_in_g = torch.zeros((num_slots, 512), dtype=torch.float32, device=device)
    c2_in_p = torch.full((num_slots,), -1, dtype=torch.int32, device=device)
    c2_out_l = torch.zeros_like(c2_in_l)
    c2_out_g = torch.zeros_like(c2_in_g)
    c2_out_p = torch.full_like(c2_in_p, -1)
    norm_w = torch.ones(512, dtype=torch.bfloat16, device=device)

    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    staging_cap = 160
    staging_stride = ((staging_cap * 528 + 511) // 512) * 512
    staging_rings = torch.zeros((2, staging_stride), dtype=torch.uint8, device=device)
    hist_spans = torch.tensor(
        [[0, hist_len, 0], [hist_len, hist_len, 0]], dtype=torch.int32, device=device
    )
    hist_row_reqs = torch.cat(
        [
            torch.zeros(hist_len, dtype=torch.int32, device=device),
            torch.ones(hist_len, dtype=torch.int32, device=device),
        ]
    )
    hist_pos = torch.cat(
        [
            torch.arange(hist_len, dtype=torch.int32, device=device),
            torch.arange(hist_len, dtype=torch.int32, device=device),
        ]
    )
    hist_kv = torch.randn((2 * hist_len, 512), dtype=torch.bfloat16, device=device) * 0.5
    ops.swa_rope_quant_insert(
        hist_kv,
        None,
        hist_pos,
        rope,
        staging_rings,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        hist_row_reqs,
        staging_cap,
        staging_stride,
    )
    ops.swa_prefill_commit(
        staging_rings,
        swa_rings,
        req_slots,
        hist_spans,
        staging_cap,
        staging_stride,
        ring_cap,
        ring_stride,
    )
    if ratio > 0 and latent_cache is not None:
        kv_score = (
            torch.randn((2 * hist_len, 512 * ratio), dtype=torch.bfloat16, device=device)
            * 0.5
        )
        latent_out = torch.empty((2 * hist_len, 512), dtype=torch.bfloat16, device=device)
        ops.compress_norm_b1_insert(
            compress_ratio=ratio,
            kv_score=kv_score,
            norm_weight=norm_w,
            rms_eps=1e-20,
            positions=hist_pos,
            cos_sin_cache=rope,
            query_spans=hist_spans,
            row_requests=hist_row_reqs,
            req_slot_ids=req_slots,
            page_table=page_table_all[:2],
            tokens_per_page=tokens_per_page,
            latent_cache=latent_cache,
            latent_page_stride_bytes=latent_stride,
            c2_pending_in_latent=c2_in_l if ratio == 2 else None,
            c2_pending_in_gate=c2_in_g if ratio == 2 else None,
            c2_pending_in_pos=c2_in_p if ratio == 2 else None,
            c2_pending_out_latent=c2_out_l if ratio == 2 else None,
            c2_pending_out_gate=c2_out_g if ratio == 2 else None,
            c2_pending_out_pos=c2_out_p if ratio == 2 else None,
            c2_ckpt_latent=None,
            c2_ckpt_gate=None,
            c2_ckpt_pos=None,
            latent_out_bf16=latent_out,
        )
        if ratio == 2:
            ops.commit_c2_pending(
                req_slots, c2_out_l, c2_out_g, c2_out_p, c2_in_l, c2_in_g, c2_in_p
            )

    backend = Sm90NativeSparseMlaBackend(tp_size=tp)
    valid_begin = torch.tensor([hist_len - 128, hist_len - 128], dtype=torch.int32, device=device)
    valid_end = torch.tensor([hist_len, hist_len], dtype=torch.int32, device=device)

    mode_specs = [
        ("decode", ops.MLA_MODE_DECODE, [1, 1]),
        ("verify", ops.MLA_MODE_VERIFY, [5, 3]),
        ("prefill", ops.MLA_MODE_PREFILL, [16, 12]),
    ]
    if long_kv == ops.LONG_KV_NONE:
        mode_specs.append(("mtp", ops.MLA_MODE_MTP, [5, 5]))

    for mode_name, mode_id, qlens in mode_specs:
        total_t = sum(qlens)
        spans_list = []
        row_reqs_list = []
        pos_list = []
        cur_row = 0
        for b, ql in enumerate(qlens):
            spans_list.append([cur_row, ql, hist_len])
            row_reqs_list.extend([b] * ql)
            pos_list.extend(range(hist_len, hist_len + ql))
            cur_row += ql

        query_spans = torch.tensor(spans_list, dtype=torch.int32, device=device)
        row_requests = torch.tensor(row_reqs_list, dtype=torch.int32, device=device)
        positions = torch.tensor(pos_list, dtype=torch.int32, device=device)

        q = torch.randn((total_t, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.3
        kv_new = torch.randn((total_t, 512), dtype=torch.bfloat16, device=device) * 0.5

        if mode_name == "prefill":
            prefill_cap = 128
            prefill_stride = ((prefill_cap * 528 + 511) // 512) * 512
            curr_rings = torch.zeros((2, prefill_stride), dtype=torch.uint8, device=device)
            curr_slot_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
            ops.swa_rope_quant_insert(
                kv_new, q, positions, rope, curr_rings, curr_slot_ids, row_requests, prefill_cap, prefill_stride
            )
            hist_rings_arg = swa_rings
            curr_cap_arg = prefill_cap
        else:
            curr_rings = swa_rings.clone()
            curr_slot_ids = req_slots
            ops.swa_rope_quant_insert(
                kv_new, q, positions, rope, curr_rings, curr_slot_ids, row_requests, ring_cap, ring_stride
            )
            hist_rings_arg = curr_rings
            curr_cap_arg = ring_cap

        raw_topk = torch.full((total_t, 512), -1, dtype=torch.int32, device=device)
        if ratio > 0:
            max_comp = hist_len // ratio
            k_valid = min(32, max_comp)
            for r in range(total_t):
                perm = torch.randperm(max_comp, device=device)[:k_valid].to(torch.int32)
                raw_topk[r, :k_valid] = perm

        packed_pos = torch.empty_like(raw_topk)
        packed_cnt = torch.empty((total_t,), dtype=torch.int32, device=device)
        if ratio > 0:
            ops.pack_indexer_topk(raw_topk, packed_pos, packed_cnt)

        swa_meta = SimpleNamespace(
            req_slot_ids=req_slots,
            swa_ring_cap=ring_cap,
            swa_ring_stride_bytes=ring_stride,
            swa_early_valid_begin=valid_begin,
            swa_early_valid_end=valid_end,
            swa_late_valid_begin=valid_begin,
            swa_late_valid_end=valid_end,
            swa_draft_valid_begin=valid_begin,
            swa_draft_valid_end=valid_end,
            prefill_swa_staging_rings=curr_rings if mode_name == "prefill" else None,
            prefill_swa_staging_slot_ids=curr_slot_ids if mode_name == "prefill" else None,
            prefill_swa_staging_cap=curr_cap_arg if mode_name == "prefill" else 0,
            prefill_swa_staging_stride_bytes=curr_rings.shape[1] if mode_name == "prefill" else 0,
            tokens_per_page=tokens_per_page,
            max_visible_tokens=hist_len + max(qlens),
            query_spans=query_spans,
            row_requests=row_requests,
            page_table=page_table_all[:2] if ratio > 0 else None,
            page_counts=torch.tensor([4, 4], dtype=torch.int32, device=device) if ratio > 0 else None,
            committed_tokens=torch.tensor([hist_len, hist_len], dtype=torch.int32, device=device)
            if ratio > 0
            else None,
            query_tiles=None,
            device_rows=None,
            device_requests=None,
        )

        out = torch.empty((total_t, n_heads, 512), dtype=torch.bfloat16, device=device)
        if mode_name == "prefill":
            backend.forward_prefill(
                q=q,
                swa_cache=hist_rings_arg,
                mla_cache=latent_cache,
                swa_metadata=swa_meta,
                mla_metadata=None,
                topk_indices=raw_topk if ratio > 0 else None,
                compress_ratio=ratio,
                window_size=128,
                scale=1.0 / math.sqrt(512.0),
                attn_sink=sink,
                n_local_heads=n_heads,
                prefill_chunk_size=4,
                output=out,
                rope=rope,
            )
        elif mode_name == "decode":
            backend.forward_decode(
                q=q,
                swa_cache=hist_rings_arg,
                mla_cache=latent_cache,
                swa_metadata=swa_meta,
                mla_metadata=None,
                topk_indices=raw_topk if ratio > 0 else None,
                compress_ratio=ratio,
                scale=1.0 / math.sqrt(512.0),
                attn_sink=sink,
                n_local_heads=n_heads,
                output=out,
                rope=rope,
            )
        elif mode_name == "verify":
            backend.forward_verify(
                q=q,
                swa_cache=hist_rings_arg,
                mla_cache=latent_cache,
                swa_metadata=swa_meta,
                mla_metadata=None,
                topk_indices=raw_topk if ratio > 0 else None,
                compress_ratio=ratio,
                scale=1.0 / math.sqrt(512.0),
                attn_sink=sink,
                n_local_heads=n_heads,
                output=out,
                rope=rope,
            )
        else:
            backend.forward_mtp(
                q=q,
                swa_cache=hist_rings_arg,
                swa_metadata=swa_meta,
                scale=1.0 / math.sqrt(512.0),
                attn_sink=sink,
                n_local_heads=n_heads,
                output=out,
                rope=rope,
            )

        ref = _ref_attention_bf16_raw(
            q=q,
            sink=sink,
            rope=rope,
            mode=mode_id,
            query_spans=query_spans,
            row_requests=row_requests,
            swa_hist_rings=swa_rings,
            swa_hist_slot_ids=req_slots,
            swa_hist_valid_begin=valid_begin,
            swa_hist_valid_end=valid_end,
            swa_curr_rings=curr_rings,
            swa_curr_slot_ids=curr_slot_ids,
            swa_hist_cap=ring_cap,
            swa_curr_cap=curr_cap_arg,
            long_kv=long_kv,
            page_table=page_table_all[:2] if ratio > 0 else None,
            tokens_per_page=tokens_per_page,
            latent_cache=latent_cache,
            topk_positions=packed_pos if ratio > 0 else None,
            topk_counts=packed_cnt if ratio > 0 else None,
        )
        diff = (out.float() - ref.float()).abs()
        rel_rms = diff.pow(2).mean().sqrt().item() / max(ref.float().pow(2).mean().sqrt().item(), 1e-6)
        assert rel_rms < 0.01, f"tp={tp} long_kv={long_kv} mode={mode_name} rel_rms={rel_rms:.6f}"
        assert diff.max().item() < 0.05, f"tp={tp} long_kv={long_kv} mode={mode_name} max_abs={diff.max().item():.6f}"


def test_native_mla_cuda_graph_capture_and_replay() -> None:
    """Verify Sm90NativeSparseMlaBackend.forward_verify captures and replays cleanly in a CUDA Graph."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    tp = 4
    n_heads = 16
    ring_cap = 136
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    rope = _make_cos_sin(512, device)
    sink = torch.zeros(n_heads, device=device, dtype=torch.float32)

    swa_rings = torch.zeros((4, ring_stride), dtype=torch.uint8, device=device)
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    query_spans = torch.tensor([[0, 5, 16], [5, 5, 24]], dtype=torch.int32, device=device)
    row_requests = torch.tensor([0] * 5 + [1] * 5, dtype=torch.int32, device=device)
    positions = torch.tensor(list(range(16, 21)) + list(range(24, 29)), dtype=torch.int32, device=device)
    q = torch.randn((10, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.25
    kv = torch.randn((10, 512), dtype=torch.bfloat16, device=device) * 0.5
    ops.swa_rope_quant_insert(kv, q, positions, rope, swa_rings, req_slots, row_requests, ring_cap, ring_stride)

    valid_begin = torch.tensor([0, 0], dtype=torch.int32, device=device)
    valid_end = torch.tensor([16, 24], dtype=torch.int32, device=device)
    device_rows = torch.tensor([10], dtype=torch.int32, device=device)
    device_reqs = torch.tensor([2], dtype=torch.int32, device=device)

    swa_meta = SimpleNamespace(
        req_slot_ids=req_slots,
        swa_ring_cap=ring_cap,
        swa_ring_stride_bytes=ring_stride,
        swa_early_valid_begin=valid_begin,
        swa_early_valid_end=valid_end,
        swa_late_valid_begin=valid_begin,
        swa_late_valid_end=valid_end,
        swa_draft_valid_begin=valid_begin,
        swa_draft_valid_end=valid_end,
        prefill_swa_staging_rings=None,
        prefill_swa_staging_slot_ids=None,
        prefill_swa_staging_cap=0,
        prefill_swa_staging_stride_bytes=0,
        tokens_per_page=64,
        max_visible_tokens=256,
        query_spans=query_spans,
        row_requests=row_requests,
        page_table=None,
        page_counts=None,
        committed_tokens=None,
        query_tiles=None,
        device_rows=device_rows,
        device_requests=device_reqs,
    )

    backend = Sm90NativeSparseMlaBackend(tp_size=tp)
    backend.prepare(max_rows=10, max_visible=256, device=device)

    eager_out = torch.empty((10, n_heads, 512), dtype=torch.bfloat16, device=device)
    backend.forward_verify(
        q=q,
        swa_cache=swa_rings,
        mla_cache=None,
        swa_metadata=swa_meta,
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=0,
        scale=1.0 / math.sqrt(512.0),
        attn_sink=sink,
        n_local_heads=n_heads,
        output=eager_out,
        rope=rope,
    )
    torch.cuda.synchronize()

    graph_out = torch.zeros_like(eager_out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        backend.forward_verify(
            q=q,
            swa_cache=swa_rings,
            mla_cache=None,
            swa_metadata=swa_meta,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=0,
            scale=1.0 / math.sqrt(512.0),
            attn_sink=sink,
            n_local_heads=n_heads,
            output=graph_out,
            rope=rope,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager_out, graph_out)


@pytest.mark.parametrize(
    "tp,long_kv,B,rows_per_req,overlap",
    [
        # TP4 & TP8 SWA Verify (SwapMr DirectSwa n0 & 3-WG h1)
        (4, ops.LONG_KV_NONE, 32, 5, 1.0),
        (4, ops.LONG_KV_NONE, 128, 5, 1.0),
        (8, ops.LONG_KV_NONE, 64, 5, 1.0),
        (8, ops.LONG_KV_NONE, 128, 5, 1.0),
        # TP4 & TP8 C2/C1 Verify across SwapMrLong (cluster & 3-WG h1) and 4-WG RowsS16
        (4, ops.LONG_KV_C2, 32, 5, 0.77),
        (4, ops.LONG_KV_C2, 64, 5, 0.77),
        (4, ops.LONG_KV_C2, 128, 5, 0.77),
        (4, ops.LONG_KV_C1, 128, 5, 0.77),
        (8, ops.LONG_KV_C2, 32, 5, 0.77),
        (8, ops.LONG_KV_C2, 64, 5, 0.77),
        (8, ops.LONG_KV_C2, 128, 5, 0.77),
        (8, ops.LONG_KV_C1, 64, 5, 0.77),
        # Edge overlap cases + mixed row counts (R=3) + degenerate R=1 Verify guard
        (4, ops.LONG_KV_C2, 128, 5, 0.0),
        (4, ops.LONG_KV_C2, 128, 5, 1.0),
        (4, ops.LONG_KV_C2, 80, 3, 0.5),
        (8, ops.LONG_KV_C2, 64, 1, 1.0),
    ],
)
def test_native_mla_verify_multi_row_accuracy_and_graph(
    tp: int, long_kv: int, B: int, rows_per_req: int, overlap: float
) -> None:
    """Verify multi-row SWA and C1/C2 Verify routes match FP32 ref and replay deterministically."""
    torch.manual_seed(4100 + tp * 100 + long_kv * 31 + B + rows_per_req)
    device = torch.device("cuda")
    n_heads = 64 // tp
    T = B * rows_per_req
    hist_len = 256 if long_kv == ops.LONG_KV_NONE else 1536
    tokens_per_page = 64
    ratio = {ops.LONG_KV_NONE: 0, ops.LONG_KV_C1: 1, ops.LONG_KV_C2: 2}[long_kv]
    ring_cap = 144
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    rope = _make_cos_sin(hist_len + rows_per_req + 16, device)
    sink = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.25

    # Populate 2 unique request KV slots and alias all B requests across them so
    # full-batch grids launch cleanly without gigabytes of test KV memory.
    num_unique = 2
    swa_rings = torch.zeros((num_unique, ring_stride), dtype=torch.uint8, device=device)
    uniq_slots = torch.arange(num_unique, dtype=torch.int32, device=device)
    hist_kv = torch.randn((num_unique * hist_len, 512), dtype=torch.bfloat16, device=device) * 0.5
    hist_pos = torch.arange(hist_len, dtype=torch.int32, device=device).repeat(num_unique)
    hist_row_reqs = torch.repeat_interleave(uniq_slots, hist_len)
    ops.swa_rope_quant_insert(
        hist_kv, None, hist_pos, rope, swa_rings, uniq_slots, hist_row_reqs, ring_cap, ring_stride
    )

    latent_cache = None
    page_table = None
    page_counts = None
    committed_tokens = None
    if ratio > 0:
        pages_per_req = (hist_len + tokens_per_page - 1) // tokens_per_page
        latent_stride = (tokens_per_page // ratio) * 288
        latent_cache = torch.zeros((num_unique * pages_per_req, latent_stride), dtype=torch.uint8, device=device)
        uniq_pt = torch.arange(num_unique * pages_per_req, dtype=torch.int32, device=device).view(
            num_unique, pages_per_req
        )
        kv_score = torch.randn((num_unique * hist_len, 512 * ratio), dtype=torch.bfloat16, device=device) * 0.5
        norm_w = torch.ones(512, dtype=torch.bfloat16, device=device)
        hist_spans = torch.tensor(
            [[u * hist_len, hist_len, 0] for u in range(num_unique)], dtype=torch.int32, device=device
        )
        c2_in_l = torch.zeros((num_unique, 512), dtype=torch.float32, device=device) if ratio == 2 else None
        c2_in_g = torch.zeros((num_unique, 512), dtype=torch.float32, device=device) if ratio == 2 else None
        c2_in_p = torch.full((num_unique,), -1, dtype=torch.int32, device=device) if ratio == 2 else None
        c2_out_l = torch.empty_like(c2_in_l) if ratio == 2 else None
        c2_out_g = torch.empty_like(c2_in_g) if ratio == 2 else None
        c2_out_p = torch.empty_like(c2_in_p) if ratio == 2 else None
        ops.compress_norm_b1_insert(
            compress_ratio=ratio,
            kv_score=kv_score,
            norm_weight=norm_w,
            rms_eps=1e-20,
            positions=hist_pos,
            cos_sin_cache=rope,
            query_spans=hist_spans,
            row_requests=hist_row_reqs,
            req_slot_ids=uniq_slots,
            page_table=uniq_pt,
            tokens_per_page=tokens_per_page,
            latent_cache=latent_cache,
            latent_page_stride_bytes=latent_stride,
            c2_pending_in_latent=c2_in_l,
            c2_pending_in_gate=c2_in_g,
            c2_pending_in_pos=c2_in_p,
            c2_pending_out_latent=c2_out_l,
            c2_pending_out_gate=c2_out_g,
            c2_pending_out_pos=c2_out_p,
            c2_ckpt_latent=None,
            c2_ckpt_gate=None,
            c2_ckpt_pos=None,
            latent_out_bf16=torch.empty((num_unique * hist_len, 512), dtype=torch.bfloat16, device=device),
        )
        page_table = uniq_pt[torch.arange(B, device=device) % num_unique].contiguous()
        page_counts = torch.full((B,), pages_per_req, dtype=torch.int32, device=device)
        committed_tokens = torch.full((B,), hist_len, dtype=torch.int32, device=device)

    req_slots = (torch.arange(B, dtype=torch.int32, device=device) % num_unique).contiguous()
    query_spans = torch.tensor(
        [[b * rows_per_req, rows_per_req, hist_len] for b in range(B)], dtype=torch.int32, device=device
    )
    row_requests = torch.repeat_interleave(torch.arange(B, dtype=torch.int32, device=device), rows_per_req)

    q = torch.randn((T, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.3
    kv_new = torch.randn((num_unique * rows_per_req, 512), dtype=torch.bfloat16, device=device) * 0.5
    curr_rings = swa_rings.clone()
    ops.swa_rope_quant_insert(
        kv_new,
        None,
        (hist_len + torch.arange(rows_per_req, dtype=torch.int32, device=device)).repeat(num_unique),
        rope,
        curr_rings,
        uniq_slots,
        torch.repeat_interleave(uniq_slots, rows_per_req),
        ring_cap,
        ring_stride,
    )
    valid_begin = torch.full((B,), hist_len - 128, dtype=torch.int32, device=device)
    valid_end = torch.full((B,), hist_len, dtype=torch.int32, device=device)

    topk_pos = None
    topk_cnt = None
    if ratio > 0:
        max_comp = hist_len // ratio
        K = min(512, max_comp)
        shared_k = int(round(K * overlap))
        uniq_k = K - shared_k
        gen = torch.Generator(device="cpu").manual_seed(777 + B)
        pos_cpu = torch.empty((T, 512), dtype=torch.int32)
        for b in range(B):
            perm = torch.randperm(max_comp, generator=gen, dtype=torch.int32)
            base = perm[:shared_k]
            off = shared_k
            for r in range(rows_per_req):
                if uniq_k > 0:
                    if off + uniq_k <= max_comp:
                        extra = perm[off : off + uniq_k]
                        off += uniq_k
                    else:
                        extra = perm[shared_k : shared_k + uniq_k]
                    row_idx = torch.cat([base, extra], dim=0)
                else:
                    row_idx = base.clone()
                row_idx, _ = torch.sort(row_idx)
                pos_cpu[b * rows_per_req + r, :K] = row_idx
                if K < 512:
                    pos_cpu[b * rows_per_req + r, K:] = 0
        topk_pos = pos_cpu.to(device)
        topk_cnt = torch.full((T,), K, dtype=torch.int32, device=device)

    ws_bytes, flag_stride = ops.sparse_mla_workspace_info(
        ops.MLA_MODE_VERIFY, long_kv, tp, T, hist_len + rows_per_req, ops.CTX_BF16_RAW
    )
    assert flag_stride == 0, f"Expected shared_scratch compatible (flag_stride==0), got {flag_stride}"
    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    out = torch.empty((T, n_heads, 512), dtype=torch.bfloat16, device=device)

    def _run() -> None:
        ops.sparse_mla_forward(
            mode=ops.MLA_MODE_VERIFY,
            long_kv=long_kv,
            tp=tp,
            ctx_form=ops.CTX_BF16_RAW,
            max_rows=T,
            max_visible=hist_len + rows_per_req,
            q=q,
            sink=sink,
            rope=rope,
            query_spans=query_spans,
            row_requests=row_requests,
            swa_hist_rings=curr_rings,
            swa_hist_slot_ids=req_slots,
            swa_hist_valid_begin=valid_begin,
            swa_hist_valid_end=valid_end,
            swa_curr_rings=curr_rings,
            swa_curr_slot_ids=req_slots,
            swa_hist_cap=ring_cap,
            swa_curr_cap=ring_cap,
            swa_hist_stride_bytes=ring_stride,
            swa_curr_stride_bytes=ring_stride,
            page_table=page_table,
            page_counts=page_counts,
            committed_tokens=committed_tokens,
            tokens_per_page=tokens_per_page,
            latent_cache=latent_cache,
            latent_page_stride_bytes=latent_cache.shape[1] if latent_cache is not None else 0,
            topk_positions=topk_pos,
            topk_counts=topk_cnt,
            query_tiles=None,
            device_rows=None,
            device_requests=None,
            workspace=workspace,
            out_bf16=out,
        )

    _run()
    torch.cuda.synchronize()
    eager_ref = out.clone()

    # Check numerical accuracy on first 2 requests against exact FP32 causal reference.
    check_b = min(2, B)
    check_t = check_b * rows_per_req
    ref = _ref_attention_bf16_raw(
        q=q[:check_t],
        sink=sink,
        rope=rope,
        mode=ops.MLA_MODE_VERIFY,
        query_spans=query_spans[:check_b],
        row_requests=row_requests[:check_t],
        swa_hist_rings=swa_rings,
        swa_hist_slot_ids=req_slots[:check_b],
        swa_hist_valid_begin=valid_begin[:check_b],
        swa_hist_valid_end=valid_end[:check_b],
        swa_curr_rings=curr_rings,
        swa_curr_slot_ids=req_slots[:check_b],
        swa_hist_cap=ring_cap,
        swa_curr_cap=ring_cap,
        long_kv=long_kv,
        page_table=page_table[:check_b] if page_table is not None else None,
        tokens_per_page=tokens_per_page,
        latent_cache=latent_cache,
        topk_positions=topk_pos[:check_t] if topk_pos is not None else None,
        topk_counts=topk_cnt[:check_t] if topk_cnt is not None else None,
    )
    diff = (eager_ref[:check_t].float() - ref.float()).abs()
    rel_rms = diff.pow(2).mean().sqrt().item() / max(ref.float().pow(2).mean().sqrt().item(), 1e-6)
    assert rel_rms < 0.01, f"tp={tp} lk={long_kv} B={B} R={rows_per_req} ov={overlap} rel_rms={rel_rms:.6f}"
    assert diff.max().item() < 0.05, f"max_abs={diff.max().item():.6f}"

    # Verify 50-iter CUDA Graph replay bitwise determinism.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run()
    for _ in range(50):
        out.zero_()
        g.replay()
        assert torch.equal(out, eager_ref), "CUDA Graph replay diverged from eager output"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2])
def test_native_mla_prefill_dual_producer_and_decode_b128(tp: int, long_kv: int) -> None:
    """Verify dual-producer 4-WG RowsS16 Prefill (T=512) and single-split SwapS16 Decode (B=128)."""
    torch.manual_seed(5100 + tp * 17 + long_kv)
    device = torch.device("cuda")
    n_heads = 64 // tp
    ratio = 2 if long_kv == ops.LONG_KV_C2 else 0
    tokens_per_page = 64
    hist_len = 1536 if ratio > 0 else 256
    T_prefill = 512
    rope = _make_cos_sin(hist_len + T_prefill + 16, device)
    sink = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.25

    ring_cap = 144
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    swa_rings = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    slot0 = torch.tensor([0], dtype=torch.int32, device=device)
    hist_kv = torch.randn((hist_len, 512), dtype=torch.bfloat16, device=device) * 0.5
    hist_pos = torch.arange(hist_len, dtype=torch.int32, device=device)
    ops.swa_rope_quant_insert(
        hist_kv, None, hist_pos, rope, swa_rings, slot0, torch.zeros(hist_len, dtype=torch.int32, device=device),
        ring_cap, ring_stride,
    )

    latent_cache = None
    page_table = None
    page_counts = None
    committed_tokens = None
    if ratio > 0:
        pages_per_req = (hist_len + tokens_per_page - 1) // tokens_per_page
        latent_stride = (tokens_per_page // ratio) * 288
        latent_cache = torch.zeros((pages_per_req, latent_stride), dtype=torch.uint8, device=device)
        page_table = torch.arange(pages_per_req, dtype=torch.int32, device=device).view(1, pages_per_req)
        kv_score = torch.randn((hist_len, 512 * ratio), dtype=torch.bfloat16, device=device) * 0.5
        ops.compress_norm_b1_insert(
            compress_ratio=ratio,
            kv_score=kv_score,
            norm_weight=torch.ones(512, dtype=torch.bfloat16, device=device),
            rms_eps=1e-20,
            positions=hist_pos,
            cos_sin_cache=rope,
            query_spans=torch.tensor([[0, hist_len, 0]], dtype=torch.int32, device=device),
            row_requests=torch.zeros(hist_len, dtype=torch.int32, device=device),
            req_slot_ids=slot0,
            page_table=page_table,
            tokens_per_page=tokens_per_page,
            latent_cache=latent_cache,
            latent_page_stride_bytes=latent_stride,
            c2_pending_in_latent=torch.zeros((1, 512), dtype=torch.float32, device=device),
            c2_pending_in_gate=torch.zeros((1, 512), dtype=torch.float32, device=device),
            c2_pending_in_pos=torch.full((1,), -1, dtype=torch.int32, device=device),
            c2_pending_out_latent=torch.empty((1, 512), dtype=torch.float32, device=device),
            c2_pending_out_gate=torch.empty((1, 512), dtype=torch.float32, device=device),
            c2_pending_out_pos=torch.empty((1,), dtype=torch.int32, device=device),
            c2_ckpt_latent=None,
            c2_ckpt_gate=None,
            c2_ckpt_pos=None,
            latent_out_bf16=torch.empty((hist_len, 512), dtype=torch.bfloat16, device=device),
        )
        page_counts = torch.tensor([pages_per_req], dtype=torch.int32, device=device)
        committed_tokens = torch.tensor([hist_len], dtype=torch.int32, device=device)

    # 1. Prefill T=512 via 4-WG RowsS16
    prefill_cap = T_prefill
    prefill_stride = ((prefill_cap * 528 + 511) // 512) * 512
    curr_rings = torch.zeros((1, prefill_stride), dtype=torch.uint8, device=device)
    q_pre = torch.randn((T_prefill, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.3
    kv_pre = torch.randn((T_prefill, 512), dtype=torch.bfloat16, device=device) * 0.5
    pos_pre = hist_len + torch.arange(T_prefill, dtype=torch.int32, device=device)
    rr_pre = torch.zeros(T_prefill, dtype=torch.int32, device=device)
    ops.swa_rope_quant_insert(kv_pre, q_pre, pos_pre, rope, curr_rings, slot0, rr_pre, prefill_cap, prefill_stride)

    spans_pre = torch.tensor([[0, T_prefill, hist_len]], dtype=torch.int32, device=device)
    vb_pre = torch.tensor([hist_len - 128], dtype=torch.int32, device=device)
    ve_pre = torch.tensor([hist_len], dtype=torch.int32, device=device)
    topk_pos = None
    topk_cnt = None
    if ratio > 0:
        max_comp = hist_len // ratio
        base_perm = torch.randperm(max_comp, device=device)[:512].to(torch.int32)
        base_perm, _ = torch.sort(base_perm)
        topk_pos = base_perm.unsqueeze(0).expand(T_prefill, 512).contiguous()
        topk_cnt = torch.full((T_prefill,), 512, dtype=torch.int32, device=device)

    ws_bytes, flag_stride = ops.sparse_mla_workspace_info(
        ops.MLA_MODE_PREFILL, long_kv, tp, T_prefill, hist_len + T_prefill, ops.CTX_BF16_RAW
    )
    assert flag_stride == 0
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    out_pre = torch.empty((T_prefill, n_heads, 512), dtype=torch.bfloat16, device=device)
    ops.sparse_mla_forward(
        mode=ops.MLA_MODE_PREFILL,
        long_kv=long_kv,
        tp=tp,
        ctx_form=ops.CTX_BF16_RAW,
        max_rows=T_prefill,
        max_visible=hist_len + T_prefill,
        q=q_pre,
        sink=sink,
        rope=rope,
        query_spans=spans_pre,
        row_requests=rr_pre,
        swa_hist_rings=swa_rings,
        swa_hist_slot_ids=slot0,
        swa_hist_valid_begin=vb_pre,
        swa_hist_valid_end=ve_pre,
        swa_curr_rings=curr_rings,
        swa_curr_slot_ids=slot0,
        swa_hist_cap=ring_cap,
        swa_curr_cap=prefill_cap,
        swa_hist_stride_bytes=ring_stride,
        swa_curr_stride_bytes=prefill_stride,
        page_table=page_table,
        page_counts=page_counts,
        committed_tokens=committed_tokens,
        tokens_per_page=tokens_per_page,
        latent_cache=latent_cache,
        latent_page_stride_bytes=latent_cache.shape[1] if latent_cache is not None else 0,
        topk_positions=topk_pos,
        topk_counts=topk_cnt,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
        workspace=ws,
        out_bf16=out_pre,
    )
    torch.cuda.synchronize()
    # Check first 16 rows against exact FP32 reference.
    ref_pre = _ref_attention_bf16_raw(
        q=q_pre[:16],
        sink=sink,
        rope=rope,
        mode=ops.MLA_MODE_PREFILL,
        query_spans=torch.tensor([[0, 16, hist_len]], dtype=torch.int32, device=device),
        row_requests=rr_pre[:16],
        swa_hist_rings=swa_rings,
        swa_hist_slot_ids=slot0,
        swa_hist_valid_begin=vb_pre,
        swa_hist_valid_end=ve_pre,
        swa_curr_rings=curr_rings,
        swa_curr_slot_ids=slot0,
        swa_hist_cap=ring_cap,
        swa_curr_cap=prefill_cap,
        long_kv=long_kv,
        page_table=page_table,
        tokens_per_page=tokens_per_page,
        latent_cache=latent_cache,
        topk_positions=topk_pos[:16] if topk_pos is not None else None,
        topk_counts=topk_cnt[:16] if topk_cnt is not None else None,
    )
    diff = (out_pre[:16].float() - ref_pre.float()).abs()
    rel_rms = diff.pow(2).mean().sqrt().item() / max(ref_pre.float().pow(2).mean().sqrt().item(), 1e-6)
    assert rel_rms < 0.01 and diff.max().item() < 0.05

    # 2. Decode B=128 via single-split SwapS16 (flag_stride == 0)
    B_dec = 128
    ws_dec_bytes, dec_flag = ops.sparse_mla_workspace_info(
        ops.MLA_MODE_DECODE, long_kv, tp, B_dec, hist_len + 1, ops.CTX_BF16_RAW
    )
    assert dec_flag == 0
    ws_dec = torch.empty(ws_dec_bytes, dtype=torch.uint8, device=device)
    q_dec = torch.randn((B_dec, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.3
    out_dec = torch.empty((B_dec, n_heads, 512), dtype=torch.bfloat16, device=device)
    spans_dec = torch.tensor([[b, 1, hist_len] for b in range(B_dec)], dtype=torch.int32, device=device)
    rr_dec = torch.arange(B_dec, dtype=torch.int32, device=device)
    slots_dec = torch.zeros(B_dec, dtype=torch.int32, device=device)
    ops.sparse_mla_forward(
        mode=ops.MLA_MODE_DECODE,
        long_kv=long_kv,
        tp=tp,
        ctx_form=ops.CTX_BF16_RAW,
        max_rows=B_dec,
        max_visible=hist_len + 1,
        q=q_dec,
        sink=sink,
        rope=rope,
        query_spans=spans_dec,
        row_requests=rr_dec,
        swa_hist_rings=swa_rings,
        swa_hist_slot_ids=slots_dec,
        swa_hist_valid_begin=torch.full((B_dec,), hist_len - 128, dtype=torch.int32, device=device),
        swa_hist_valid_end=torch.full((B_dec,), hist_len, dtype=torch.int32, device=device),
        swa_curr_rings=swa_rings,
        swa_curr_slot_ids=slots_dec,
        swa_hist_cap=ring_cap,
        swa_curr_cap=ring_cap,
        swa_hist_stride_bytes=ring_stride,
        swa_curr_stride_bytes=ring_stride,
        page_table=page_table.expand(B_dec, -1).contiguous() if page_table is not None else None,
        page_counts=page_counts.expand(B_dec).contiguous() if page_counts is not None else None,
        committed_tokens=committed_tokens.expand(B_dec).contiguous() if committed_tokens is not None else None,
        tokens_per_page=tokens_per_page,
        latent_cache=latent_cache,
        latent_page_stride_bytes=latent_cache.shape[1] if latent_cache is not None else 0,
        topk_positions=topk_pos[:B_dec].contiguous() if topk_pos is not None else None,
        topk_counts=topk_cnt[:B_dec].contiguous() if topk_cnt is not None else None,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
        workspace=ws_dec,
        out_bf16=out_dec,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_dec).all()


def test_native_spec_markov_and_verify_via_ops() -> None:
    """Exercise ops.markov_draft_step & ops.verify_accept_step native CUDA path."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    B = 4
    V = ops.VOCAB_SIZE

    base_logits = torch.randn((B * 5, V), dtype=torch.float32, device=device) * 0.5
    w1 = torch.randn((V, 256), dtype=torch.bfloat16, device=device) * 0.05
    w2 = torch.randn((V, 256), dtype=torch.bfloat16, device=device) * 0.05
    anchors = torch.tensor([10, 200, 3000, 40000], dtype=torch.int32, device=device)

    plan_greedy = ops.markov_prepare(tp=1, temperature=False)
    draft_out = torch.zeros((B, 5), dtype=torch.int32, device=device)
    ops.markov_draft_step(
        plan_handle=plan_greedy,
        hx_handle=-1,
        base_logits=base_logits,
        w1=w1,
        w2=w2,
        anchors=anchors,
        device_req_count=None,
        temperatures=None,
        draft_temperatures=None,
        rng_seed=None,
        rng_counter=None,
        anchor_positions=None,
        skip_last_proposal=False,
        draft_tokens_out=draft_out,
        q_stats_out=None,
        q_logits_out=None,
        q_workspace=None,
    )

    prev = anchors.long()
    for step_i in range(5):
        bias = w1[prev].float() @ w2.float().T
        logits_i = base_logits[step_i::5] + bias
        expected = logits_i.argmax(dim=-1).to(torch.int32)
        assert torch.equal(draft_out[:, step_i], expected), f"Markov greedy mismatch at step {step_i}"
        prev = expected.long()

    target_accept = [0, 2, 4, 3]
    spans = torch.tensor([[b * 5, 5, 100 + b] for b in range(B)], dtype=torch.int32, device=device)
    target_logits = torch.full((B * 5, V), -10.0, dtype=torch.float32, device=device)
    expected_next = []
    for b, acc in enumerate(target_accept):
        for j in range(5):
            if j < acc:
                tok = int(draft_out[b, j].item())
            else:
                tok = (int(draft_out[b, min(j, 3)].item()) + 77) % V
            target_logits[b * 5 + j, tok] = 10.0
            if j == acc:
                expected_next.append(tok)

    acc_out = torch.zeros((B,), dtype=torch.int32, device=device)
    next_out = torch.zeros((B,), dtype=torch.int32, device=device)
    rng_cnt = torch.zeros((B,), dtype=torch.int64, device=device)
    ops.verify_accept_step(
        hx_handle=-1,
        tp=1,
        target_logits=target_logits,
        query_spans=spans,
        draft_tokens=draft_out,
        device_req_count=None,
        temperatures=None,
        draft_temperatures=None,
        rng_seed=None,
        rng_counter=rng_cnt,
        q_stats=None,
        q_logits=None,
        accepted_counts_out=acc_out,
        next_tokens_out=next_out,
    )
    assert acc_out.cpu().tolist() == target_accept
    assert next_out.cpu().tolist() == expected_next
    assert rng_cnt.cpu().tolist() == [1] * B


def test_unified_stage2_ops_registered() -> None:
    """Confirm all 7 SM90a operator families are registered in the single unified _C.so."""
    assert ops.has_native_ops()
    ns = torch.ops.keel_deepseek_v41
    expected = [
        "sparse_mla_forward",
        "pack_indexer_topk",
        "swa_rope_quant_insert",
        "swa_prefill_commit",
        "swa_snapshot_pack",
        "swa_snapshot_unpack",
        "compress_norm_b1_insert",
        "markov_draft_step",
        "verify_accept_step",
        "sample_decode_step",
        "mhc_prepare",
        "mhc_expand_pre",
        "mhc_fused_post_pre",
        "mhc_junction_tp_step",
        "mhc_final_collapse",
        "indexer_c1_rescore",
        "indexer_k_norm_rope_mxfp4_store",
        "indexer_q_rope_mxfp4_quant",
        "moe_router_topk",
        "moe_combine_add",
        "moe_shared_mlp_small_t",
        "attn_k5_small_t",
        "attn_wqb_small_t",
        "attn_wo_ab_small_t",
    ]
    for name in expected:
        assert hasattr(ns, name), f"Missing op keel_deepseek_v41::{name} in unified _C.so"


def test_native_kv_ops_prefix_protection_tail_guard_and_swa_snapshot_pack_unpack() -> None:
    """Verify CUDA req_min_write_pos, req_cached_tokens, and single-launch SWA snapshot pack/unpack."""
    torch.manual_seed(41)
    device = torch.device("cuda")
    rope = _make_cos_sin(512, device)

    # 1. Race-free tail guard: write 300 rows into a 160-row ring with req_min_write_pos = 172
    #    (only trailing 128 positions [172, 300) may write; earlier positions must remain zero).
    ring_cap_a = 160
    ring_stride_a = ((ring_cap_a * 528 + 511) // 512) * 512
    ring_a = torch.zeros((2, ring_stride_a), dtype=torch.uint8, device=device)
    kv_300 = torch.randn((300, 512), dtype=torch.bfloat16, device=device) * 0.5
    pos_300 = torch.arange(0, 300, dtype=torch.int64, device=device)
    ops.swa_rope_quant_insert(
        kv=kv_300,
        q=None,
        positions=pos_300,
        cos_sin_cache=rope,
        swa_rings=ring_a,
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_requests=torch.zeros((300,), dtype=torch.int32, device=device),
        ring_cap=ring_cap_a,
        ring_stride_bytes=ring_stride_a,
        req_min_write_pos=torch.tensor([172], dtype=torch.int32, device=device),
    )
    # Slots 12..139 correspond to [172, 300) % 160 -> populated; slots 140..159 must stay 0!
    for untouched_slot in (140, 150, 159):
        assert int(ring_a[0, untouched_slot * 512 : (untouched_slot + 1) * 512].abs().sum().item()) == 0
    # Trailing positions [172, 300) match exact single-row writes.
    ring_ref = torch.zeros_like(ring_a)
    ops.swa_rope_quant_insert(
        kv=kv_300[172:].contiguous(),
        q=None,
        positions=pos_300[172:].contiguous(),
        cos_sin_cache=rope,
        swa_rings=ring_ref,
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_requests=torch.zeros((128,), dtype=torch.int32, device=device),
        ring_cap=ring_cap_a,
        ring_stride_bytes=ring_stride_a,
    )
    assert torch.equal(ring_a, ring_ref)

    # 2. Single-launch GPU swa_snapshot_pack -> swa_snapshot_unpack across ring_cap 160 -> 224!
    ring_cap_b = 224
    ring_stride_b = ((ring_cap_b * 528 + 511) // 512) * 512
    rings_a = [ring_a, torch.zeros_like(ring_a)]
    rings_b = [
        torch.zeros((2, ring_stride_b), dtype=torch.uint8, device=device),
        torch.zeros((2, ring_stride_b), dtype=torch.uint8, device=device),
    ]
    ptrs_a = torch.tensor([r.data_ptr() for r in rings_a], dtype=torch.int64, device=device)
    ptrs_b = torch.tensor([r.data_ptr() for r in rings_b], dtype=torch.int64, device=device)
    compact_cap = 128
    compact_stride = ((compact_cap * 528 + 511) // 512) * 512
    snap_region = torch.zeros((2 * compact_stride,), dtype=torch.uint8, device=device)
    layer_beg = torch.tensor([172, 300], dtype=torch.int32, device=device)  # layer 1 missing/empty
    layer_end = torch.tensor([300, 300], dtype=torch.int32, device=device)

    ops.swa_snapshot_pack(
        swa_rings=rings_a,
        ring_ptrs_u64=ptrs_a,
        layer_valid_begin=layer_beg,
        layer_valid_end=layer_end,
        slot=0,
        ring_cap=ring_cap_a,
        ring_stride_bytes=ring_stride_a,
        snapshot_swa_region=snap_region,
        compact_cap=compact_cap,
        compact_layer_stride_bytes=compact_stride,
    )
    ops.swa_snapshot_unpack(
        snapshot_swa_region=snap_region,
        compact_cap=compact_cap,
        compact_layer_stride_bytes=compact_stride,
        swa_rings=rings_b,
        ring_ptrs_u64=ptrs_b,
        layer_valid_begin=layer_beg,
        layer_valid_end=layer_end,
        slot=1,
        ring_cap=ring_cap_b,
        ring_stride_bytes=ring_stride_b,
    )
    for p in (172, 200, 299):
        sa = p % ring_cap_a
        sb = p % ring_cap_b
        assert torch.equal(
            rings_a[0][0, sa * 512 : (sa + 1) * 512],
            rings_b[0][1, sb * 512 : (sb + 1) * 512],
        )
        assert torch.equal(
            rings_a[0][0, ring_cap_a * 512 + sa * 16 : ring_cap_a * 512 + (sa + 1) * 16],
            rings_b[0][1, ring_cap_b * 512 + sb * 16 : ring_cap_b * 512 + (sb + 1) * 16],
        )
    assert int(rings_b[1][1].sum().item()) == 0

    # 3. Prefix protection: req_cached_tokens=32 prevents overwriting B1 NVFP4 rows [0, 32).
    page_stride = 64 * 288
    latent_cache = torch.full((2, page_stride), 0xAB, dtype=torch.uint8, device=device)
    kv_score = torch.randn((64, 512), dtype=torch.bfloat16, device=device)
    norm_w = torch.ones((512,), dtype=torch.bfloat16, device=device)
    latent_out = torch.empty((64, 512), dtype=torch.bfloat16, device=device)
    ops.compress_norm_b1_insert(
        compress_ratio=1,
        kv_score=kv_score,
        norm_weight=norm_w,
        rms_eps=1e-6,
        positions=torch.arange(0, 64, dtype=torch.int64, device=device),
        cos_sin_cache=rope,
        query_spans=torch.tensor([[0, 64, 0]], dtype=torch.int32, device=device),
        row_requests=torch.zeros((64,), dtype=torch.int32, device=device),
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        page_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        tokens_per_page=64,
        latent_cache=latent_cache,
        latent_page_stride_bytes=page_stride,
        latent_out_bf16=latent_out,
        req_cached_tokens=torch.tensor([32], dtype=torch.int32, device=device),
    )
    # Rows 0..31 untouched sentinel 0xAB; rows 32..63 written!
    assert torch.all(latent_cache[0, : 32 * 256] == 0xAB)
    assert not torch.all(latent_cache[0, 32 * 256 : 64 * 256] == 0xAB)


def test_native_layer20_half_prefill_140_token_staging_no_wrap_clobber() -> None:
    """Verify Stage-2 Layer 20 T_late=140 uses staging ring cleanly even with ring_cap=136."""
    torch.manual_seed(99)
    device = torch.device("cuda")
    tp = 4
    n_heads = 16
    hist_ring_cap = 136
    hist_ring_stride = ((hist_ring_cap * 528 + 511) // 512) * 512
    t_late = 140
    first_pos = 160
    staging_cap = ((t_late + 31) // 32) * 32  # 160 >= 140
    staging_stride = ((staging_cap * 528 + 511) // 512) * 512

    rope = _make_cos_sin(512, device)
    sink = torch.zeros(n_heads, dtype=torch.float32, device=device)

    # Persistent ring holds prior Late history [32, 160); Stage 1 did NOT touch it.
    hist_rings = torch.zeros((2, hist_ring_stride), dtype=torch.uint8, device=device)
    hist_kv = torch.randn((128, 512), dtype=torch.bfloat16, device=device) * 0.4
    ops.swa_rope_quant_insert(
        kv=hist_kv,
        q=None,
        positions=torch.arange(32, 160, dtype=torch.int64, device=device),
        cos_sin_cache=rope,
        swa_rings=hist_rings,
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_requests=torch.zeros((128,), dtype=torch.int32, device=device),
        ring_cap=hist_ring_cap,
        ring_stride_bytes=hist_ring_stride,
    )

    # Stage 2 writes all 140 rows [160, 300) into staging ring (no aliasing with ring_cap=136!).
    staging_rings = torch.zeros((1, staging_stride), dtype=torch.uint8, device=device)
    q_late = torch.randn((t_late, n_heads, 512), dtype=torch.bfloat16, device=device) * 0.3
    kv_late = torch.randn((t_late, 512), dtype=torch.bfloat16, device=device) * 0.4
    pos_late = torch.arange(first_pos, first_pos + t_late, dtype=torch.int64, device=device)
    ops.swa_rope_quant_insert(
        kv=kv_late,
        q=q_late,
        positions=pos_late,
        cos_sin_cache=rope,
        swa_rings=staging_rings,
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_requests=torch.zeros((t_late,), dtype=torch.int32, device=device),
        ring_cap=staging_cap,
        ring_stride_bytes=staging_stride,
    )

    query_spans = torch.tensor([[0, t_late, first_pos]], dtype=torch.int32, device=device)
    row_requests = torch.zeros((t_late,), dtype=torch.int32, device=device)
    req_slots = torch.tensor([0], dtype=torch.int32, device=device)
    valid_begin = torch.tensor([32], dtype=torch.int32, device=device)
    valid_end = torch.tensor([160], dtype=torch.int32, device=device)

    swa_meta = SimpleNamespace(
        req_slot_ids=req_slots,
        swa_ring_cap=hist_ring_cap,
        swa_ring_stride_bytes=hist_ring_stride,
        swa_early_valid_begin=valid_begin,
        swa_early_valid_end=valid_end,
        swa_late_valid_begin=valid_begin,
        swa_late_valid_end=valid_end,
        swa_draft_valid_begin=valid_begin,
        swa_draft_valid_end=valid_end,
        prefill_swa_staging_rings=staging_rings,
        prefill_swa_staging_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        prefill_swa_staging_cap=staging_cap,
        prefill_swa_staging_stride_bytes=staging_stride,
        tokens_per_page=64,
        max_visible_tokens=first_pos + t_late,
        query_spans=query_spans,
        row_requests=row_requests,
        page_table=None,
        page_counts=None,
        committed_tokens=None,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=tp)
    backend.prepare(max_rows=256, max_visible=512, device=device)
    out = torch.empty((t_late, n_heads, 512), dtype=torch.bfloat16, device=device)
    backend.forward_prefill(
        q=q_late,
        swa_cache=hist_rings,
        mla_cache=None,
        swa_metadata=swa_meta,
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=0,
        window_size=128,
        scale=1.0 / math.sqrt(512.0),
        attn_sink=sink,
        n_local_heads=n_heads,
        prefill_chunk_size=4,
        output=out,
        rope=rope,
        layer_group="late",
    )
    hist_rings_orig = hist_rings.clone()
    # Commit trailing 128 rows [172, 300) into persistent ring AFTER attention.
    ops.swa_prefill_commit(
        staging_rings=staging_rings,
        dst_rings=hist_rings,
        dst_slot_ids=req_slots,
        query_spans=query_spans,
        staging_cap=staging_cap,
        staging_stride_bytes=staging_stride,
        dst_cap=hist_ring_cap,
        dst_stride_bytes=hist_ring_stride,
    )

    ref = _ref_attention_bf16_raw(
        q=q_late,
        sink=sink,
        rope=rope,
        mode=ops.MLA_MODE_PREFILL,
        query_spans=query_spans,
        row_requests=row_requests,
        swa_hist_rings=hist_rings_orig,
        swa_hist_slot_ids=req_slots,
        swa_hist_valid_begin=valid_begin,
        swa_hist_valid_end=valid_end,
        swa_curr_rings=staging_rings,
        swa_curr_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        swa_hist_cap=hist_ring_cap,
        swa_curr_cap=staging_cap,
        long_kv=ops.LONG_KV_NONE,
        page_table=None,
        tokens_per_page=64,
        latent_cache=None,
        topk_positions=None,
        topk_counts=None,
    )
    diff = (out.float() - ref.float()).abs()
    rel_rms = diff.pow(2).mean().sqrt().item() / max(ref.float().pow(2).mean().sqrt().item(), 1e-6)
    assert rel_rms < 0.01, f"Layer 20 T_late=140 staging rel_rms={rel_rms:.6f}"
    # Verify rows 0..11 ([160, 172)) specifically did NOT suffer ring_cap=136 wrap clobber!
    early12_rel = (
        diff[:12].pow(2).mean().sqrt().item()
        / max(ref[:12].float().pow(2).mean().sqrt().item(), 1e-6)
    )
    assert early12_rel < 0.01, f"Rows 0..11 wrap clobber detected: rel_rms={early12_rel:.6f}"
    # Verify committed trailing 128 rows [172, 300) landed cleanly in hist_rings!
    for p in (172, 235, 299):
        s_slot = p % staging_cap
        d_slot = p % hist_ring_cap
        assert torch.equal(
            hist_rings[0, d_slot * 512 : (d_slot + 1) * 512],
            staging_rings[0, s_slot * 512 : (s_slot + 1) * 512],
        )
