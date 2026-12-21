# SPDX-License-Identifier: Apache-2.0
"""Decode shadow parity at 128K.

- Per-index-group pre-gathered flat FP16 Shadow KV + 1-Warp 2D TMA
  `RowsS16ShadowDecode<16, 5>` (3 Consumer WGs + Split-KV + overflow fallback +
  CTX_FP8_BLK128 + CUDA Graph dynamic replay).
- B=1..12 Full-Scan MR5 Split-K (`tma_stream_mr5`) & 4-GPU TP4
  B=1..66 C1 Rescore (`rescore_tp_fused_split_mr5`) 100% bit-exact parity.
- Small-T (T <= 32) fused K5 + SWA (`mhc_attn_k5_small_t_swa`) parity
  & CUDA Graph capture/replay.
- Zero-copy slot-indexed MLA page table (`GATHER_FLAG_ZERO_COPY_MLA_PT`,
  `build_mla_views_batch`, `sparse_mla_forward`, `compress_norm_b1_insert`).
- Page-Envelope `strict` delta-only pruning (Path A & Path B 100%
  lossless parity vs Full-Scan), fused K-store `env_valid` invalidation, and
  `MIN_CTX=131072` default guard.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.long_context import _make_clustered_mxfp4_index_data
from tests.keel.helpers.mla import (
    _ref_mla_row,
    requires_sm90,
)
from tests.keel.helpers.paged_mla import _build_realkv_div_case
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import _resolve_indexer_envelope_config
from vllm.keel.models.deepseek_v41.mla_kernels import (
    CTX_BF16_AND_FP8_BLK128,
    Sm90NativeSparseMlaBackend,
)

pytestmark = pytest.mark.gpu


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


# ============================================================================
# Decode/Verify Flat FP16 Shadow KV + RowsS16ShadowDecode<16, 5>
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_C2, ops.LONG_KV_C1])
@pytest.mark.parametrize("B,R", [(1, 1), (1, 5), (8, 5), (16, 4), (48, 5), (64, 5), (80, 5), (128, 5)])
def test_decode_shadow_parity_r1_r4_r5(
    monkeypatch: pytest.MonkeyPatch, long_kv: int, B: int, R: int
) -> None:
    """Verify RowsS16ShadowDecode<16,5> (both fused splits=1 and Split-KV) matches
    baseline RowsS16/SwapS16 and FP32 reference across R in {1, 4, 5} and B=1..128."""
    device = torch.device("cuda:0")
    ctx = 16384 if B >= 64 else 32768
    kwargs, out_ref_base, ref_meta = _build_realkv_div_case(
        long_kv=long_kv,
        B=B,
        R=R,
        ctx=ctx,
        tp_size=4,
        device=device,
        overlap=0.65,
        seed=19100 + long_kv * 1000 + B * 7 + R,
    )

    backend_base = Sm90NativeSparseMlaBackend(tp_size=4)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    backend_base._dispatch(**kwargs)
    torch.cuda.synchronize()
    out_base = out_ref_base.clone()

    for splits_cfg in ("1", ""):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
        if splits_cfg:
            monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", splits_cfg)
        else:
            monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", raising=False)
        backend_sh = Sm90NativeSparseMlaBackend(tp_size=4)
        out_sh = torch.empty_like(out_base)
        kw_sh = dict(kwargs)
        kw_sh["output"] = out_sh
        kw_sh["topk_generation"] = 1
        backend_sh._dispatch(**kw_sh)
        # Second call with same topk_generation exercises shadow reuse.
        out_sh2 = torch.empty_like(out_base)
        kw_sh["output"] = out_sh2
        backend_sh._dispatch(**kw_sh)
        torch.cuda.synchronize()

        assert torch.isfinite(out_sh.float()).all()
        assert torch.equal(out_sh, out_sh2), "Reused decode shadow KV must be bit-exact"

        cos_vs_base = cosine_similarity(out_sh, out_base)
        max_diff_base = (out_sh.float() - out_base.float()).abs().max().item()
        assert cos_vs_base >= 0.99995, (
            f"Shadow vs base mismatch lkv={long_kv} B={B} R={R} splits='{splits_cfg}': "
            f"cos={cos_vs_base:.6f} max_diff={max_diff_base:.4f}"
        )
        assert max_diff_base <= 0.04, (
            f"Shadow vs base max_diff too large lkv={long_kv} B={B} R={R} splits='{splits_cfg}': "
            f"max_diff={max_diff_base:.4f}"
        )

        # Check FP32 reference on sampled requests (covering Row 4 explicitly).
        probe_reqs = sorted({0, B // 2, B - 1})
        for req_i in probe_reqs:
            for loc_r in range(R):
                ref = _ref_mla_row(ref_meta, req_i, loc_r)
                got = out_sh[req_i * R + loc_r]
                c = cosine_similarity(got, ref)
                assert c >= 0.9999, (
                    f"Shadow vs FP32 ref failed lkv={long_kv} B={B} R={R} req={req_i} row={loc_r} "
                    f"splits='{splits_cfg}' cos={c:.6f}"
                )


@requires_sm90
@pytest.mark.parametrize("splits", [1, 4])
def test_decode_shadow_overflow_fallback(
    monkeypatch: pytest.MonkeyPatch, splits: int
) -> None:
    """Force union size nu > max_u on R=5 low-overlap requests to verify per-request
    native NVFP4 fallback (union_counts[req] == -1) matches baseline."""
    device = torch.device("cuda:0")
    B, R, ctx = 8, 5, 32768
    kwargs, out_base, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2,
        B=B,
        R=R,
        ctx=ctx,
        tp_size=4,
        device=device,
        overlap=0.15,  # union ~ 1800 > max_u=512
        seed=19200 + splits,
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    Sm90NativeSparseMlaBackend(tp_size=4)._dispatch(**kwargs)
    torch.cuda.synchronize()
    out_ref = out_base.clone()

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_MAX_U", "512")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", str(splits))
    backend_sh = Sm90NativeSparseMlaBackend(tp_size=4)
    out_sh = torch.empty_like(out_ref)
    kw_sh = dict(kwargs)
    kw_sh["output"] = out_sh
    backend_sh._dispatch(**kw_sh)
    torch.cuda.synchronize()

    assert backend_sh._decode_shadow_counts is not None
    assert (backend_sh._decode_shadow_counts[:B] == -1).any().item(), (
        "Expected at least one request to overflow max_u=512"
    )
    cos = cosine_similarity(out_sh, out_ref)
    max_diff = (out_sh.float() - out_ref.float()).abs().max().item()
    assert cos >= 0.99995 and max_diff <= 0.04, f"Overflow fallback mismatch: cos={cos:.6f} max={max_diff:.4f}"


@requires_sm90
@pytest.mark.parametrize("splits", [1, 4])
def test_decode_shadow_fp8_blk128(
    monkeypatch: pytest.MonkeyPatch, splits: int
) -> None:
    """Verify CTX_FP8_BLK128 and CTX_BF16_AND_FP8_BLK128 handoff for fused & Split-KV shadow MLA."""
    ns = _native_ns()
    device = torch.device("cuda:0")
    B, R, ctx = 16, 5, 16384
    kwargs, out_bf16_ref, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2, B=B, R=R, ctx=ctx, tp_size=4, device=device, overlap=0.65, seed=19300 + splits
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False)._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref_bf16 = out_bf16_ref.clone()

    # Exercise direct native call with explicit out_fp8/out_fp8_scales for CTX_BF16_AND_FP8_BLK128.
    T = B * R
    row_width = 16 * 512
    scale_rows = ((T + 127) // 128) * 128
    out_bf16 = torch.empty_like(ref_bf16)
    out_fp8 = torch.empty((T, row_width), dtype=torch.float8_e4m3fn, device=device)
    out_sc = torch.full((row_width // 128, scale_rows), 99.0, dtype=torch.float32, device=device)

    max_u = 1280
    sh_kv = torch.empty((B * max_u, 512), dtype=torch.float16, device=device)
    sh_cnt = torch.empty((B,), dtype=torch.int32, device=device)
    sh_msk = torch.empty((B * max_u,), dtype=torch.uint8, device=device)
    ws_bytes = int(ns.mla_decode_shadow_split_workspace_bytes(4, T, splits))
    sh_ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
    mla_ws = torch.zeros((4 * 1024 * 1024,), dtype=torch.uint8, device=device)

    meta = kwargs["swa_metadata"]
    mla_cache = kwargs["mla_cache"]
    stride_b = int(mla_cache.stride(0)) if mla_cache.ndim == 2 else int(mla_cache.shape[1] * mla_cache.shape[2])
    ns.mla_gather_topk_union_shadow_kv(
        mla_cache, stride_b, meta.page_table, meta.page_counts, meta.committed_tokens,
        meta.query_spans, kwargs["topk_positions"], kwargs["topk_counts"],
        int(meta.tokens_per_page), 2, max_u, sh_kv, sh_cnt, sh_msk,
        None, None, None, T,
    )
    ns.sparse_mla_forward(
        ops.MLA_MODE_VERIFY, ops.LONG_KV_C2, 4, CTX_BF16_AND_FP8_BLK128, T, ctx,
        kwargs["q"], kwargs["attn_sink"], kwargs["rope"], meta.query_spans, meta.row_requests,
        kwargs["swa_cache"], meta.req_slot_ids, meta.swa_early_valid_begin, meta.swa_early_valid_end,
        kwargs["swa_cache"], meta.req_slot_ids,
        int(meta.swa_ring_cap), int(meta.swa_ring_cap),
        int(meta.swa_ring_stride_bytes), int(meta.swa_ring_stride_bytes),
        meta.page_table, meta.page_counts, meta.committed_tokens, int(meta.tokens_per_page),
        mla_cache, stride_b, kwargs["topk_positions"], kwargs["topk_counts"],
        None, None, None, mla_ws, out_bf16, out_fp8, out_sc,
        None, 0, 0, False, None, None, None, None, False, None,
        sh_kv, sh_cnt, sh_msk, sh_ws, splits,
    )
    torch.cuda.synchronize()

    assert cosine_similarity(out_bf16, ref_bf16) >= 0.99995
    # Verify tail scales [T, scale_rows) were zeroed cleanly.
    assert (out_sc[:, T:] == 0.0).all().item(), "Tail K128 scales must be zeroed"
    # Dequantize FP8 K128 and check parity vs out_bf16.
    dq = (
        out_fp8.float().view(T, row_width // 128, 128)
        * out_sc[:, :T].t().unsqueeze(-1)
    ).reshape(T, 16, 512)
    assert cosine_similarity(dq, out_bf16) >= 0.9985


@requires_sm90
def test_decode_shadow_cuda_graph_dynamic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDA Graph capture (0 allocations) and dynamic device_rows/device_requests replay."""
    device = torch.device("cuda:0")
    B_cap, R, ctx = 16, 5, 16384
    kwargs, out_eager, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2, B=B_cap, R=R, ctx=ctx, tp_size=4, device=device, overlap=0.65, seed=19400
    )
    meta = kwargs["swa_metadata"]
    dev_rows = torch.tensor([B_cap * R], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([B_cap], dtype=torch.int32, device=device)
    meta.device_rows = dev_rows
    meta.device_requests = dev_reqs

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", raising=False)
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend.prepare(max_rows=B_cap * R, max_visible=ctx, device=device)

    # Warmup outside capture.
    kw_cg = dict(kwargs)
    kw_cg["output"] = out_eager
    kw_cg["topk_generation"] = 10
    backend._dispatch(**kw_cg)
    torch.cuda.synchronize()
    ref_full = out_eager.clone()

    # Capture 2-layer reuse graph (1 gather + 2 shadow MLA launches).
    out_g1 = torch.empty_like(out_eager)
    out_g2 = torch.empty_like(out_eager)
    backend.clear_step_views()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kw1 = dict(kwargs, output=out_g1, topk_generation=11)
        kw2 = dict(kwargs, output=out_g2, topk_generation=11)
        backend._dispatch(**kw1)
        backend._dispatch(**kw2)
    torch.cuda.synchronize()

    # Replay at full B=16.
    out_g1.zero_()
    out_g2.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g1, out_g2)
    assert torch.equal(out_g1, ref_full)

    # Dynamic shrink to B=6 (30 rows) without re-capturing.
    dev_reqs.fill_(6)
    dev_rows.fill_(6 * R)
    out_g1.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g1[: 6 * R], ref_full[: 6 * R])


# ============================================================================
# Small-B Full-Scan MR5 Split-K & TP4 B=1..66 C1 Rescore Split-MR5
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("B", [1, 4, 8, 12])
def test_small_b_full_scan_mr5_split_parity(
    monkeypatch: pytest.MonkeyPatch, B: int
) -> None:
    """Verify B=1..12 R=5 Full-Scan MR5 Split-K is 100% bit-exact vs baseline."""
    device = torch.device("cuda:0")
    R = 5
    T = B * R
    rows_per_page = 32  # C2: 64 tok/page / 2
    ctx_rows = 32768  # 64K tokens in C2
    num_pages = ctx_rows // rows_per_page

    q_u8, q_sc, weights, k_cache, pt1 = _make_clustered_mxfp4_index_data(
        num_tokens_q=T, num_kv_rows=ctx_rows, rows_per_page=rows_per_page, device=device, seed=19500 + B
    )
    pt = pt1.expand(B, num_pages).contiguous()
    row_to_req = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(R)
    row_vis = torch.full((T,), ctx_rows, dtype=torch.int32, device=device)

    ws_bytes = ops.indexer_full_scan_workspace_bytes(T, ctx_rows, 0)
    ws = torch.empty((max(ws_bytes, 1024),), dtype=torch.uint8, device=device)
    out_base = torch.empty((T, 512), dtype=torch.int32, device=device)
    out_mr5 = torch.empty((T, 512), dtype=torch.int32, device=device)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_SMALL_B_MR5_SPLIT", "0")
    ops.indexer_full_scan(
        q_quant=q_u8, q_scale=q_sc, weights=weights, index_k_cache=k_cache,
        page_table=pt, row_requests=row_to_req, row_causal_limits=row_vis,
        topk_indices_out=out_base, rows_per_page=rows_per_page,
        max_visible_hint=ctx_rows, workspace=ws,
    )
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_SMALL_B_MR5_SPLIT", "1")
    ops.indexer_full_scan(
        q_quant=q_u8, q_scale=q_sc, weights=weights, index_k_cache=k_cache,
        page_table=pt, row_requests=row_to_req, row_causal_limits=row_vis,
        topk_indices_out=out_mr5, rows_per_page=rows_per_page,
        max_visible_hint=ctx_rows, workspace=ws,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_mr5, out_base), f"Small-B Full-Scan MR5 Split-K mismatch at B={B}"


def _tp4_rescore_worker(rank: int, world_size: int, port: int, batch_sizes: list[int]) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world_size)
    tp_handle = -1
    try:
        device = torch.device(f"cuda:{rank}")
        ns = _native_ns()
        tp_handle = int(ns.indexer_tp_create(rank, world_size, 512))
        my_blob = ns.indexer_tp_export_blob(tp_handle).cpu().contiguous()
        all_blobs_list = [torch.empty_like(my_blob) for _ in range(world_size)]
        torch.distributed.all_gather(all_blobs_list, my_blob)
        all_blobs = torch.stack(all_blobs_list, dim=0).cpu().contiguous()
        ns.indexer_tp_import_blobs(tp_handle, all_blobs)
        torch.distributed.barrier()

        rows_per_page = 64  # C1
        ctx_rows = 32768
        num_pages = ctx_rows // rows_per_page
        cand_block_size = 8

        for B in batch_sizes:
            for R in (4, 5):
                T = B * R
                q_u8, q_sc, weights, k_cache, pt1 = _make_clustered_mxfp4_index_data(
                    num_tokens_q=T, num_kv_rows=ctx_rows, rows_per_page=rows_per_page,
                    device=device, seed=19600 + B * 13 + R,
                )
                pt = pt1.expand(B, num_pages).contiguous()
                row_to_req = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(R)
                row_vis = torch.full((T,), ctx_rows, dtype=torch.int32, device=device)

                # Build realistic 256-block C1 candidate lists (256 * 8 = 2048 keys) with ~65% overlap.
                g = torch.Generator(device=device).manual_seed(19700 + B * 11 + R)
                max_blk = ctx_rows // cand_block_size
                cand_w = 256
                cand = torch.full((B, R, cand_w), -1, dtype=torch.int32, device=device)
                for b in range(B):
                    base_c = torch.sort(torch.randperm(max_blk, device=device, generator=g)[:cand_w].to(torch.int32))[0]
                    cand[b, 0] = base_c
                    for r in range(1, R):
                        extra = torch.randperm(max_blk, device=device, generator=g)[:90].to(torch.int32)
                        merged = torch.unique(torch.cat([base_c[:166], extra]), sorted=True)
                        k_m = min(cand_w, int(merged.numel()))
                        cand[b, r, :k_m] = merged[:k_m]
                cand_flat = cand.reshape(T, cand_w).contiguous()

                os.environ["KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5"] = "1"
                ws_bytes = ops.indexer_c1_rescore_workspace_bytes(T, cand_w)
                ws = torch.empty((max(ws_bytes, 1024),), dtype=torch.uint8, device=device)
                out_base = torch.empty((T, 512), dtype=torch.int32, device=device)
                out_split = torch.empty((T, 512), dtype=torch.int32, device=device)

                os.environ["KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5"] = "0"
                ns.indexer_c1_rescore_tp_sharded(
                    tp_handle, q_u8, q_sc, weights, k_cache, pt, row_to_req, row_vis,
                    cand_flat, out_base, rows_per_page, cand_block_size, ws, None, None, None,
                )
                torch.cuda.synchronize()
                torch.distributed.barrier()

                os.environ["KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5"] = "1"
                ns.indexer_c1_rescore_tp_sharded(
                    tp_handle, q_u8, q_sc, weights, k_cache, pt, row_to_req, row_vis,
                    cand_flat, out_split, rows_per_page, cand_block_size, ws, None, None, None,
                )
                torch.cuda.synchronize()
                torch.distributed.barrier()

                if not torch.equal(out_split, out_base):
                    diff = (out_split != out_base).sum().item()
                    raise AssertionError(
                        f"TP4 C1 Rescore split_mr5 mismatch on rank {rank} B={B} R={R}: {diff} differing entries"
                    )
    finally:
        if tp_handle >= 0:
            try:
                _native_ns().indexer_tp_close(tp_handle)
            except Exception:
                pass
        torch.distributed.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_sm90
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4x SM90 GPUs for TP4 test")
def test_c1_rescore_split_mr5_tp4_parity() -> None:
    """Verify 4-GPU TP4 B=1..64 R=4,5 C1 Rescore Split-MR5 is 100% bit-exact vs baseline."""
    port = free_port()
    mp.spawn(_tp4_rescore_worker, args=(4, port, [1, 8, 16, 48, 64]), nprocs=4, join=True)


# ============================================================================
# Small-T (T <= 32) Fused K5 + SWA
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("T", [1, 5, 8, 9, 16, 17, 20, 32])
def test_small_t_k5_swa_parity_and_cuda_graph(T: int) -> None:
    """Verify mhc_attn_k5_small_t_swa is bit-exact vs attn_k5_small_t + swa_rope_quant_insert."""
    ns = _native_ns()
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(19800 + T)

    H = 5120
    q_rank = 1536
    kv_rank = 512
    N = q_rank + kv_rank
    x = (torch.randn((T, H), generator=g, device=device) * 0.2).to(torch.bfloat16)
    w_fp8 = torch.randn((N, H), generator=g, device=device).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
    w_sc = (0.05 + 0.05 * torch.rand((N // 128, H // 128), generator=g, device=device)).to(torch.float32)
    q_norm_w = (0.8 + 0.4 * torch.rand((q_rank,), generator=g, device=device)).to(torch.bfloat16)
    kv_norm_w = (0.8 + 0.4 * torch.rand((kv_rank,), generator=g, device=device)).to(torch.bfloat16)

    ring_cap = 136
    num_slots = 40
    ring_bytes = ring_cap * 528
    rings_ref = torch.zeros((num_slots, ring_bytes), dtype=torch.uint8, device=device)
    rings_fused = torch.zeros_like(rings_ref)
    cos_sin = torch.zeros((512, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 0.8
    cos_sin[:, 32:] = 0.6
    positions = torch.arange(10, 10 + T, dtype=torch.int32, device=device)
    slot_ids = torch.arange(T, dtype=torch.int32, device=device)
    row_reqs = torch.arange(T, dtype=torch.int32, device=device)

    # Reference: attn_k5_small_t + standalone swa_rope_quant_insert.
    qr_ref, kv_ref = ns.attn_k5_small_t(x, w_fp8, w_sc, q_norm_w, kv_norm_w, 1e-6, False)
    ns.swa_rope_quant_insert(
        kv_ref, None, positions, cos_sin, rings_ref, slot_ids, row_reqs, ring_cap, ring_bytes, None
    )

    # Fused Small-T K5 + SWA.
    qr_fused, kv_fused = ns.mhc_attn_k5_small_t_swa(
        x, w_fp8, w_sc, q_norm_w, kv_norm_w, 1e-6, False,
        positions, cos_sin, rings_fused, slot_ids, row_reqs, ring_cap, ring_bytes, None, None, None,
    )
    torch.cuda.synchronize()

    assert torch.equal(qr_fused, qr_ref), f"T={T} qr mismatch"
    assert torch.equal(kv_fused, kv_ref), f"T={T} kv mismatch"
    assert torch.equal(rings_fused, rings_ref), f"T={T} swa_rings mismatch"

    # CUDA Graph capture/replay smoke check.
    if T in (1, 16, 32):
        rings_cg = torch.zeros_like(rings_ref)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            qr_cg, kv_cg = ns.mhc_attn_k5_small_t_swa(
                x, w_fp8, w_sc, q_norm_w, kv_norm_w, 1e-6, False,
                positions, cos_sin, rings_cg, slot_ids, row_reqs, ring_cap, ring_bytes, None, None, None,
            )
        rings_cg.zero_()
        qr_cg.zero_()
        kv_cg.zero_()
        cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(qr_cg, qr_ref)
        assert torch.equal(kv_cg, kv_ref)
        assert torch.equal(rings_cg, rings_ref)


# ============================================================================
# Zero-Copy Slot-Indexed MLA Page Table
# ============================================================================


@requires_sm90
def test_zero_copy_mla_pt_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify slot-indexed page_table (page_table_slot_ids) in sparse_mla_forward
    matches dense request-indexed page_table bit-for-bit."""
    device = torch.device("cuda:0")
    B, R, ctx = 16, 5, 16384
    kwargs, out_dense, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2, B=B, R=R, ctx=ctx, tp_size=4, device=device, overlap=0.65, seed=19900
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    Sm90NativeSparseMlaBackend(tp_size=4)._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref = out_dense.clone()

    # Scatter request page-table rows into non-contiguous slot_ids in a larger [64, max_pages] table.
    meta = kwargs["swa_metadata"]
    dense_pt = meta.page_table
    max_slots = 64
    slot_pt = torch.full((max_slots, dense_pt.shape[1]), 999999, dtype=torch.int32, device=device)
    perm_slots = torch.tensor([7, 31, 2, 45, 19, 0, 58, 12, 39, 5, 24, 61, 14, 49, 9, 33], dtype=torch.int32, device=device)
    for i in range(B):
        slot_pt[int(perm_slots[i])] = dense_pt[i]

    # Also relocate SWA ring slots to match perm_slots (since req_slot_ids indexes both).
    swa_cache_orig = kwargs["swa_cache"]
    swa_cache_slot = torch.zeros((max_slots, swa_cache_orig.shape[1]), dtype=swa_cache_orig.dtype, device=device)
    orig_slots = meta.req_slot_ids
    for i in range(B):
        swa_cache_slot[int(perm_slots[i])] = swa_cache_orig[int(orig_slots[i])]

    meta.page_table = slot_pt
    meta.req_slot_ids = perm_slots
    meta.page_table_mla_is_slot_indexed = True
    kwargs["swa_cache"] = swa_cache_slot

    for sh_mode in ("0", "1"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", sh_mode)
        out_zc = torch.empty_like(ref)
        kw_zc = dict(kwargs, output=out_zc)
        Sm90NativeSparseMlaBackend(tp_size=4)._dispatch(**kw_zc)
        torch.cuda.synchronize()
        assert cosine_similarity(out_zc, ref) >= 0.99995, f"Zero-copy MLA PT failed for shadow={sh_mode}"
        if sh_mode == "0":
            assert torch.equal(out_zc, ref), "Zero-copy MLA PT must be bit-exact on baseline path"


# ============================================================================
# Page-Envelope strict delta-only pruning + fused invalidate + MIN_CTX
# ============================================================================


@requires_sm90
def test_envelope_defaults_and_fused_invalidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE=off & MIN_CTX=131072, and fused
    env_valid invalidation in indexer_k_norm_rope_mxfp4_store / wk_store."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_MIN_CTX", raising=False)
    mode, min_ctx, _, _, _, _ = _resolve_indexer_envelope_config()
    assert mode == 0
    assert min_ctx == 131072

    ns = _native_ns()
    device = torch.device("cuda:0")
    num_pages = 16
    rpp = 32
    k_cache = torch.zeros((num_pages, rpp, 68), dtype=torch.uint8, device=device)
    env_valid = torch.ones((num_pages,), dtype=torch.uint8, device=device)

    T = 8
    k_in = torch.randn((T, 128), dtype=torch.bfloat16, device=device)
    pos = torch.arange(T, dtype=torch.int32, device=device)
    cos_sin = torch.zeros((64, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0
    rms_w = torch.ones((128,), dtype=torch.float32, device=device)
    # Write into pages 2, 5, 11 (slots = page * rpp + offset).
    target_pages = [2, 5, 11]
    slots = torch.tensor(
        [2 * rpp + 0, 2 * rpp + 3, 5 * rpp + 7, 5 * rpp + 15, 11 * rpp + 1, 11 * rpp + 20, -1, -1],
        dtype=torch.int64,
        device=device,
    )
    ns.indexer_k_norm_rope_mxfp4_store(
        k_in, pos, cos_sin, rms_w, 1e-6, k_cache, slots, 1, env_valid
    )
    torch.cuda.synchronize()
    for p in range(num_pages):
        expected = 0 if p in target_pages else 1
        assert int(env_valid[p].item()) == expected, f"Page {p}: expected env_valid={expected}"


@requires_sm90
@pytest.mark.parametrize("path_kind", ["decode_c2", "prefill_l20"])
def test_envelope_strict_delta_only_lossless(path_kind: str) -> None:
    """Verify Page-Envelope `strict` mode (delta-only Pass 2 + merge) is 100% lossless
    vs Full-Scan on both Path A (Decode C2) and Path B (Prefill / L20)."""
    ns = _native_ns()
    device = torch.device("cuda:0")

    if path_kind == "decode_c2":
        B, R = 4, 5
        T = B * R
        rows_per_page = 32
        ctx_rows = 32768
        num_pages = ctx_rows // rows_per_page
        needles = [123, 4567, 16000, 31999]
        allow_g32 = False
    else:
        B, R = 1, 64
        T = B * R
        rows_per_page = 64
        ctx_rows = 16384
        num_pages = ctx_rows // rows_per_page
        needles = [77, 3333, 9999, 15500]
        allow_g32 = True

    q_u8, q_sc, weights, k_cache, pt1 = _make_clustered_mxfp4_index_data(
        num_tokens_q=T,
        num_kv_rows=ctx_rows,
        rows_per_page=rows_per_page,
        device=device,
        seed=19950 + (0 if path_kind == "decode_c2" else 1),
        needle_positions=needles,
    )
    pt = pt1.expand(B, num_pages).contiguous()
    row_to_req = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(R)
    row_vis = torch.full((T,), ctx_rows, dtype=torch.int32, device=device)

    ws_bytes = ops.indexer_full_scan_workspace_bytes(T, ctx_rows, 0)
    ws = torch.empty((max(ws_bytes, 4 * 1024 * 1024),), dtype=torch.uint8, device=device)
    ref_topk = torch.empty((T, 512), dtype=torch.int32, device=device)
    ops.indexer_full_scan(
        q_quant=q_u8, q_scale=q_sc, weights=weights, index_k_cache=k_cache,
        page_table=pt, row_requests=row_to_req, row_causal_limits=row_vis,
        topk_indices_out=ref_topk, rows_per_page=rows_per_page,
        max_visible_hint=ctx_rows, workspace=ws,
    )

    env_data = torch.empty((num_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.empty((num_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=device)
    ns.indexer_rebuild_page_envelopes(
        k_cache, rows_per_page, env_data, env_scales, env_valid, None, True
    )
    # Mark a few pages invalid to also verify invalid pages are never pruned.
    env_valid[0] = 0
    env_valid[num_pages // 2] = 0

    out_strict = torch.empty((T, 512), dtype=torch.int32, device=device)
    ns.indexer_full_scan(
        q_u8, q_sc, weights, k_cache, pt, row_to_req, row_vis,
        out_strict, None, rows_per_page, 8, ctx_rows, ws, None, None,
        allow_g32, R if not allow_g32 else 0, None,
        env_data, env_scales, env_valid, 1, 1024, 0.20, 0.25, 64, 4,
    )
    torch.cuda.synchronize()

    # Exact set equality on every row (strict mode must be 100% lossless vs Full-Scan).
    for r in range(T):
        ref_set = set(int(x) for x in ref_topk[r].tolist() if x >= 0)
        got_set = set(int(x) for x in out_strict[r].tolist() if x >= 0)
        assert got_set == ref_set, (
            f"{path_kind} strict envelope row {r}: missing={len(ref_set - got_set)} extra={len(got_set - ref_set)}"
        )
