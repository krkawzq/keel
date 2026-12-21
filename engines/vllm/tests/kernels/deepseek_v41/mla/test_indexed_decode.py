# SPDX-License-Identifier: Apache-2.0
"""Indexed decode and prefill dispatch.

- RowsS16ShadowDecode<16, 4> (R <= 4), RowsS16ShadowDecodeHg2<6, 1> (B=40..66,
  HG=2, zero o_part), deduplicated gather_topk_union + L2 .wb store, and aux_stream overlap.
- RowsS16ShadowDecodeHg2<6, {2,4,8}> DSMEM Cluster Split-KV for B=1..16 (R <= 6 / K=5).
- Runtime max_vis use_fp16_scores on 256K-configured tables, TP4 per_row_cap=320 &
  RESCORE_SPLIT_MR5 parity, parallel env_build_groups + Stage-2 TMA + L20 DirectBlk.
- TP4 row_cap=16384 single-chunk 16K Prefill, chunked streaming fused wq_b+RoPE+MXFP4,
  and Prefill G=16/32 TMA C1 Rescore bit-exact parity.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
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
from vllm.keel.models.deepseek_v41.mla_kernels import (
    Sm90NativeSparseMlaBackend,
)

pytestmark = pytest.mark.gpu


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


# ============================================================================
# ShadowDecode <16,4>, <HG2,1>, and <HG2,{2,4,8}> Cluster Split-KV
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_C2, ops.LONG_KV_C1])
@pytest.mark.parametrize(
    "B,R,hg,splits",
    [
        (80, 3, "1", "1"),
        (96, 4, "1", "1"),
        (128, 4, "1", "1"),
        (40, 5, "2", "1"),
        (48, 4, "2", "1"),
        (64, 5, "2", "1"),
        (66, 5, "2", "1"),
        (1, 5, "2", "8"),
        (1, 6, "2", "8"),
        (8, 5, "2", "8"),
        (8, 6, "2", "8"),
        (16, 5, "2", "4"),
        (16, 6, "2", "4"),
        (24, 5, "2", "2"),
    ],
)
def test_decode_shadow_variants_parity(
    monkeypatch: pytest.MonkeyPatch,
    long_kv: int,
    B: int,
    R: int,
    hg: str,
    splits: str,
) -> None:
    """Verify RowsS16ShadowDecode<16,4> and RowsS16ShadowDecodeHg2<6,{1,2,4,8}>
    match FP32 reference (and baseline for R<=5) across C1/C2 and R=3..6."""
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
        seed=20100 + long_kv * 1000 + B * 13 + R * 3 + int(splits),
    )

    out_base = None
    if R <= 5:
        backend_base = Sm90NativeSparseMlaBackend(tp_size=4)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
        backend_base._dispatch(**kwargs)
        torch.cuda.synchronize()
        out_base = out_ref_base.clone()

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_HG", hg)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", splits)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_DEDUP_UNION", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_STORE_WB", "1" if B <= 64 else "0")

    backend_sh = Sm90NativeSparseMlaBackend(tp_size=4)
    out_sh = torch.empty_like(out_ref_base)
    kw_sh = dict(kwargs)
    kw_sh["output"] = out_sh
    kw_sh["topk_generation"] = 1
    backend_sh._dispatch(**kw_sh)

    out_sh2 = torch.empty_like(out_ref_base)
    kw_sh["output"] = out_sh2
    backend_sh._dispatch(**kw_sh)
    torch.cuda.synchronize()

    assert torch.isfinite(out_sh.float()).all()
    assert torch.equal(out_sh, out_sh2), "Reused shadow KV must be bit-exact"

    if out_base is not None:
        cos_vs_base = cosine_similarity(out_sh, out_base)
        max_diff_base = (out_sh.float() - out_base.float()).abs().max().item()
        assert cos_vs_base >= 0.99995, (
            f"Shadow vs base mismatch lkv={long_kv} B={B} R={R} hg={hg} splits={splits}: "
            f"cos={cos_vs_base:.6f} max_diff={max_diff_base:.4f}"
        )
        assert max_diff_base <= 0.04, (
            f"Shadow vs base max_diff too large lkv={long_kv} B={B} R={R} hg={hg} splits={splits}: "
            f"max_diff={max_diff_base:.4f}"
        )

    probe_reqs = sorted({0, B // 2, B - 1})
    for req_i in probe_reqs:
        for loc_r in range(R):
            ref = _ref_mla_row(ref_meta, req_i, loc_r)
            got = out_sh[req_i * R + loc_r]
            c = cosine_similarity(got, ref)
            assert c >= 0.9999, (
                f"Shadow vs FP32 ref failed lkv={long_kv} B={B} R={R} req={req_i} row={loc_r} "
                f"hg={hg} splits={splits} cos={c:.6f}"
            )


@requires_sm90
@pytest.mark.parametrize("B,R,hg,splits", [(64, 5, "2", "1"), (80, 4, "1", "1"), (8, 6, "2", "8"), (16, 5, "2", "4")])
def test_shadow_fp8_blk128_and_overflow_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch, B: int, R: int, hg: str, splits: str
) -> None:
    """Verify FP8_BLK128 output mode, overflow fallback (max_u=512), and CUDA Graph replay."""
    device = torch.device("cuda:0")
    kwargs, out_ref_base, ref_meta = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2,
        B=B,
        R=R,
        ctx=16384,
        tp_size=4,
        device=device,
        overlap=0.20,  # forces union overflow when max_u=512
        seed=20200 + B * 17 + R * 5 + int(splits),
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_HG", hg)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", splits)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_MAX_U", "512")

    backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)
    out_eager = torch.empty_like(out_ref_base)
    kw = dict(kwargs)
    kw["output"] = out_eager
    kw["topk_generation"] = 1
    backend._dispatch(**kw)
    torch.cuda.synchronize()
    assert torch.isfinite(out_eager.float()).all()

    for req_i in sorted({0, B - 1}):
        for loc_r in range(R):
            ref = _ref_mla_row(ref_meta, req_i, loc_r)
            assert cosine_similarity(out_eager[req_i * R + loc_r], ref) >= 0.9998

    # CUDA Graph capture & replay with normal max_u=2560
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_MAX_U", "2560")
    backend_cg = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)
    out_cg = torch.empty_like(out_ref_base)
    kw_cg = dict(kwargs)
    kw_cg["output"] = out_cg
    kw_cg["topk_generation"] = None
    backend_cg._dispatch(**kw_cg)
    torch.cuda.synchronize()
    ref_cg = out_cg.clone()

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            backend_cg._dispatch(**kw_cg)
    torch.cuda.synchronize()

    out_cg.zero_()
    with torch.cuda.stream(s):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, ref_cg), "CUDA Graph replay must be bit-exact with eager"


@requires_sm90
def test_gather_dedup_and_wb_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deduplicated build_union (DEDUP_UNION=1 vs 0) and L2 .wb vs .cs produce
    bit-identical shadow_kv, union_counts, and union_masks."""
    ns = _native_ns()
    device = torch.device("cuda:0")
    B, R = 16, 5
    kwargs, _, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2, B=B, R=R, ctx=32768, tp_size=4, device=device, overlap=0.6, seed=20301
    )
    swa_meta = kwargs["swa_metadata"]
    mla_cache = kwargs["mla_cache"]
    packed_pos = kwargs["topk_positions"]
    packed_cnt = kwargs["topk_counts"]
    stride = int(mla_cache.stride(0)) if mla_cache.ndim == 2 else int(mla_cache.shape[1] * mla_cache.shape[2])
    max_u = 2560

    def _run(dedup: str, wb: str):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_DEDUP_UNION", dedup)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_STORE_WB", wb)
        kv = torch.empty((B * max_u, 512), dtype=torch.float16, device=device)
        cnt = torch.empty((B,), dtype=torch.int32, device=device)
        msk = torch.empty((B * max_u,), dtype=torch.uint8, device=device)
        ns.mla_gather_topk_union_shadow_kv(
            mla_cache, stride, swa_meta.page_table, swa_meta.page_counts,
            swa_meta.committed_tokens, swa_meta.query_spans, packed_pos, packed_cnt,
            64, 2, max_u, kv, cnt, msk, None, swa_meta.device_rows, swa_meta.device_requests, B * R,
        )
        torch.cuda.synchronize()
        return kv, cnt, msk

    kv0, cnt0, msk0 = _run("0", "0")
    kv1, cnt1, msk1 = _run("1", "1")
    assert torch.equal(cnt0, cnt1)
    for b in range(B):
        nu = int(cnt0[b].item())
        assert nu > 0
        off = b * max_u
        assert torch.equal(msk0[off : off + nu], msk1[off : off + nu])
        assert torch.equal(
            kv0[off : off + nu].view(torch.uint16),
            kv1[off : off + nu].view(torch.uint16),
        )


# ============================================================================
# Chunked Streaming Fused wq_b+RoPE+MXFP4 Quant
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("T", [2048, 4096, 8192, 16384])
def test_chunked_fused_wqb_rope_mxfp4_parity(
    monkeypatch: pytest.MonkeyPatch, T: int
) -> None:
    """Verify chunked streaming indexer_wq_b_rope_mxfp4_quant matches unchunked
    bit-for-bit across T=2K..16K."""
    ns = _native_ns()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(20400 + T)
    qr = torch.randn((T, 1280), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    w_bf16 = torch.randn((4096, 1280), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    w_fp8 = w_bf16.to(torch.float8_e4m3fn)
    w_scale = torch.ones((4096 // 128, 1280 // 128), dtype=torch.float32, device=device)
    positions = torch.arange(T, dtype=torch.int64, device=device)
    cos_sin = torch.randn((T + 64, 64), dtype=torch.float32, device=device, generator=gen)
    weights = torch.randn((T, 32), dtype=torch.bfloat16, device=device, generator=gen) * 0.2

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_WQB_CHUNK_T", "32768")
    q_ref, qs_ref, w_ref = ns.indexer_wq_b_rope_mxfp4_quant(
        qr, w_fp8, w_scale, positions, cos_sin, weights, 0.125, 32.0 ** -0.5
    )

    for chunk_t in ("2048", "4096"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_WQB_CHUNK_T", chunk_t)
        q_c, qs_c, w_c = ns.indexer_wq_b_rope_mxfp4_quant(
            qr, w_fp8, w_scale, positions, cos_sin, weights, 0.125, 32.0 ** -0.5
        )
        torch.cuda.synchronize()
        assert torch.equal(q_c, q_ref), f"q_packed mismatch for T={T} chunk_t={chunk_t}"
        assert torch.equal(qs_c, qs_ref), f"q_scale mismatch for T={T} chunk_t={chunk_t}"
        assert torch.equal(w_c, w_ref), f"weights_out mismatch for T={T} chunk_t={chunk_t}"


# ============================================================================
# Page-Envelope Parallel BuildGroups + Stage2 TMA + L20 DirectBlk
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("is_source", [False, True])
@pytest.mark.parametrize("B,R", [(8, 5), (32, 5)])
def test_page_envelope_stage2_tma_and_l20_direct_blk(
    monkeypatch: pytest.MonkeyPatch, is_source: bool, B: int, R: int
) -> None:
    """Verify Page-Envelope strict (100% lossless) and topm (>=99% recall + 100% needle)
    with parallel env_build_groups, Stage-2 TMA, and L20 DirectBlk."""
    ns = _native_ns()
    device = torch.device("cuda:0")
    rpp = 64
    ctx = 65536
    num_pages_req = ctx // rpp
    T = B * R
    needle = [12345, 45678]
    q_quant, q_scale, weights, k_cache, _ = _make_clustered_mxfp4_index_data(
        num_tokens_q=T,
        num_kv_rows=ctx,
        rows_per_page=rpp,
        device=device,
        seed=20500 + int(is_source) * 100 + B,
        needle_positions=needle,
    )
    page_table = (
        torch.arange(num_pages_req, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(B, -1)
        .contiguous()
    )
    row_reqs = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(R)
    row_lims = torch.full((T,), ctx, dtype=torch.int32, device=device)
    needle_pos = [needle[0]] * B
    num_total_pages = k_cache.shape[0]
    env_data = torch.empty((num_total_pages, 256), dtype=torch.uint8, device=device)
    env_scales = torch.empty((num_total_pages, 2), dtype=torch.float32, device=device)
    env_valid = torch.zeros((num_total_pages,), dtype=torch.uint8, device=device)
    ns.indexer_rebuild_page_envelopes(k_cache, rpp, env_data, env_scales, env_valid, None, False)

    ws_bytes = max(48 * 1024 * 1024, int(ns.indexer_full_scan_workspace_bytes(T, ctx, 2048 if is_source else 0)))
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

    tk_ref = torch.empty((T, 512), dtype=torch.int32, device=device)
    cb_ref = torch.empty((T, 2048), dtype=torch.int32, device=device) if is_source else None
    ns.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
        tk_ref, cb_ref, rpp, 8, ctx, ws, None, None, False, R,
    )
    torch.cuda.synchronize()

    # Exact Path-B strict baseline (FP32) + exact single-row FP32 check
    # (Baseline MR5 full_scan at 64K uses FP16 staging which can differ on ties).
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_L20_DIRECT_BLK", "0")
    tk_pathb = torch.empty_like(tk_ref)
    cb_pathb = torch.empty_like(cb_ref) if is_source else None
    ns.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
        tk_pathb, cb_pathb, rpp, 8, ctx, ws, None, None, False, R, None,
        env_data, env_scales, env_valid, 1, 16384, 0.20, 0.25, 128, 8,
    )
    torch.cuda.synchronize()

    for tma_flag in ("1", "0"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_STAGE2_TMA", tma_flag)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_L20_DIRECT_BLK", "1")
        # Strict mode: 100% lossless exact FP32 parity vs Path-B strict & single-row exact FP32
        tk_st = torch.empty_like(tk_ref)
        cb_st = torch.empty_like(cb_ref) if is_source else None
        ns.indexer_full_scan(
            q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
            tk_st, cb_st, rpp, 8, ctx, ws, None, None, False, R, None,
            env_data, env_scales, env_valid, 1, 16384, 0.20, 0.25, 128, 8,
        )
        torch.cuda.synchronize()
        assert torch.equal(tk_st, tk_pathb), f"Strict envelope pos mismatch vs Path-B is_source={is_source} tma={tma_flag}"
        if is_source:
            assert torch.equal(cb_st, cb_pathb), f"Strict envelope blk mismatch vs Path-B tma={tma_flag}"
        for r_chk in (0, min(13, T - 1), max(0, T - 2), T - 1):
            tk_r1 = torch.empty((1, 512), dtype=torch.int32, device=device)
            cb_r1 = torch.empty((1, 2048), dtype=torch.int32, device=device) if is_source else None
            b_chk = int(row_reqs[r_chk].item())
            ns.indexer_full_scan(
                q_quant[r_chk : r_chk + 1].contiguous(),
                q_scale[r_chk : r_chk + 1].contiguous(),
                weights[r_chk : r_chk + 1].contiguous(),
                k_cache, page_table[b_chk : b_chk + 1].contiguous(),
                torch.zeros((1,), dtype=torch.int32, device=device),
                row_lims[r_chk : r_chk + 1].contiguous(),
                tk_r1, cb_r1, rpp, 8, ctx, ws, None, None, False, 1, None,
            )
            torch.cuda.synchronize()
            assert torch.equal(tk_st[r_chk], tk_r1[0]), f"Strict pos row {r_chk} mismatch vs exact FP32"
            if is_source:
                assert torch.equal(cb_st[r_chk], cb_r1[0]), f"Strict blk row {r_chk} mismatch vs exact FP32"

        # TopM mode: >= 99% recall + 100% needle recall
        tk_tm = torch.empty_like(tk_ref)
        cb_tm = torch.empty_like(cb_ref) if is_source else None
        ns.indexer_full_scan(
            q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
            tk_tm, cb_tm, rpp, 8, ctx, ws, None, None, False, R, None,
            env_data, env_scales, env_valid, 2, 16384, 0.20, 0.25, 128, 8,
        )
        torch.cuda.synchronize()
        ref_cpu = tk_ref.cpu().tolist()
        tm_cpu = tk_tm.cpu().tolist()
        recalls = [len(set(ref_cpu[i]) & set(tm_cpu[i])) / 512.0 for i in range(T)]
        assert sum(recalls) / len(recalls) >= 0.99, f"TopM recall too low: {sum(recalls)/len(recalls):.4f}"
        for b in range(B):
            np_i = int(needle_pos[b])
            for r in range(R):
                assert np_i in tm_cpu[b * R + r], f"Needle missed req={b} r={r}"


# ============================================================================
# 4-GPU TP4 Tests: (runtime fp16, per_row_cap=320, RESCORE_SPLIT_MR5) & (16K row_cap, G=16/32)
# ============================================================================


def _tp4_worker(rank: int, world_size: int, port: int, suite: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    ns = _native_ns()

    def _sync_ok(err: str | None) -> None:
        buf = [err]
        out = [None] * world_size
        dist.all_gather_object(out, buf[0])
        errs = [e for e in out if e is not None]
        if errs:
            raise AssertionError("; ".join(errs))

    handle = 0
    try:
        row_cap = 16384 if suite == "prefill_16k" else 2048
        handle = int(ns.indexer_tp_create(rank, world_size, row_cap))
        blob = ns.indexer_tp_export_blob(handle).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(world_size)]
        dist.all_gather(gathered, blob)
        ns.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())
        dist.barrier()

        if suite == "runtime_fp16_and_rescore":
            # 1) Runtime max_vis check on a 256K-configured table running at 128K (B=32, R=5 -> T=160)
            rpp = 64
            ctx = 131072      # 128K runtime!
            B, R = 32, 5
            T = B * R
            gen = torch.Generator(device=dev).manual_seed(20601)
            q_quant, q_scale, weights, k_cache, pt1 = _make_clustered_mxfp4_index_data(
                num_tokens_q=T, num_kv_rows=ctx, rows_per_page=rpp,
                device=dev, seed=20601, needle_positions=[12345, 99999],
            )
            pool_pages = k_cache.shape[0]
            page_table = torch.cat([pt1, pt1], dim=1).expand(B, -1).contiguous()  # 256K capacity table!
            row_reqs = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R)
            row_lims = torch.full((T,), ctx, dtype=torch.int32, device=dev)

            ws_bytes = max(64 * 1024 * 1024, int(ns.indexer_full_scan_workspace_bytes(T, ctx, 2048)))
            ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

            os.environ["KEEL_DEEPSEEK_V41_INDEXER_FP16_RUNTIME"] = "1"
            tk_tp4 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cb_tp4 = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            ns.indexer_full_scan_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                tk_tp4, cb_tp4, rpp, 8, ctx, ws, None, None, False, R,
            )
            tk_tp1 = torch.empty_like(tk_tp4)
            cb_tp1 = torch.empty_like(cb_tp4)
            ns.indexer_full_scan(
                q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                tk_tp1, cb_tp1, rpp, 8, ctx, ws, None, None, False, R,
            )
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_FP16_RUNTIME"] = "0"
            tk_fp16 = torch.empty_like(tk_tp4)
            cb_fp16 = torch.empty_like(cb_tp4)
            ns.indexer_full_scan_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                tk_fp16, cb_fp16, rpp, 8, ctx, ws, None, None, False, R,
            )
            torch.cuda.synchronize()
            ok = torch.equal(tk_tp4, tk_tp1) and torch.equal(cb_tp4, cb_tp1)
            # Default FP16 staging on 256K-cap@128K must keep >= 99% Top-512 recall vs exact FP32.
            recalls = [
                len(set(tk_fp16[i].tolist()) & set(tk_tp1[i].tolist())) / 512.0
                for i in range(0, T, 10)
            ]
            mean_rec = sum(recalls) / len(recalls)
            ok = ok and (mean_rec >= 0.99)
            _sync_ok(None if ok else f"rank {rank}: 256K-cap@128K mismatch (fp16 recall={mean_rec:.4f})")

            # 2) C1 Rescore with per_row_cap=320 (B=64, R=5 -> T=320) + RESCORE_SPLIT_MR5=0 vs 1
            B2, R2 = 64, 5
            T2 = B2 * R2
            q2 = torch.randint(0, 256, (T2, 32, 64), dtype=torch.uint8, device=dev, generator=gen)
            qs2 = torch.randint(120, 132, (T2, 32, 4), dtype=torch.uint8, device=dev, generator=gen).view(torch.int32).squeeze(-1)
            w2 = torch.randn((T2, 32), dtype=torch.float32, device=dev, generator=gen)
            pt2 = torch.randint(0, pool_pages, (B2, 2048), dtype=torch.int32, device=dev, generator=gen)
            rr2 = torch.arange(B2, dtype=torch.int32, device=dev).repeat_interleave(R2)
            rl2 = torch.full((T2,), ctx, dtype=torch.int32, device=dev)
            cand2 = torch.arange(2048, dtype=torch.int32, device=dev).unsqueeze(0).expand(T2, -1).contiguous()

            os.environ["KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5"] = "0"
            tk_r0 = torch.empty((T2, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore_tp_sharded(
                handle, q2, qs2, w2, k_cache, pt2, rr2, rl2, cand2, tk_r0, rpp, 8, ws
            )
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5"] = "1"
            tk_r1 = torch.empty((T2, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore_tp_sharded(
                handle, q2, qs2, w2, k_cache, pt2, rr2, rl2, cand2, tk_r1, rpp, 8, ws
            )
            tk_r_tp1 = torch.empty((T2, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore(
                q2, qs2, w2, k_cache, pt2, rr2, rl2, cand2, tk_r_tp1, rpp, 8, ws
            )
            torch.cuda.synchronize()
            ok2 = torch.equal(tk_r0, tk_r_tp1) and torch.equal(tk_r1, tk_r_tp1)
            _sync_ok(None if ok2 else f"rank {rank}: C1 rescore T=320 mismatch vs TP1")

        elif suite == "prefill_16k":
            # TP4 row_cap=16384 single-chunk Prefill 16K Full-Scan + G=8/16/32 TMA C1 Rescore!
            rpp = 64
            T = 16384
            ctx = 32768
            gen = torch.Generator(device=dev).manual_seed(20701)
            pool_pages = ctx // rpp
            k_cache = torch.randint(0, 256, (pool_pages, rpp, 68), dtype=torch.uint8, device=dev, generator=gen)
            # Keep MXFP4 E8M0 scale bytes in realistic exponent range [120, 130) so FP16 score staging does not saturate.
            k_cache[:, :, 64:] = torch.randint(120, 130, (pool_pages, rpp, 4), dtype=torch.uint8, device=dev, generator=gen)
            q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=gen)
            q_scale = torch.randint(120, 132, (T, 32, 4), dtype=torch.uint8, device=dev, generator=gen).view(torch.int32).squeeze(-1)
            weights = torch.randn((T, 32), dtype=torch.float32, device=dev, generator=gen)
            page_table = torch.arange(pool_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
            row_reqs = torch.zeros((T,), dtype=torch.int32, device=dev)
            row_lims = torch.arange(ctx - T + 1, ctx + 1, dtype=torch.int32, device=dev)

            ws_bytes = max(64 * 1024 * 1024, int(ns.indexer_full_scan_workspace_bytes(T, ctx, 2048)))
            ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

            tk_fs = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cb_fs = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            ns.indexer_full_scan_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                tk_fs, cb_fs, rpp, 8, ctx, ws, None, None, True, T,
            )

            os.environ["KEEL_DEEPSEEK_V41_C1_RESCORE_G"] = "8"
            tk_g8 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                cb_fs, tk_g8, rpp, 8, ws
            )
            os.environ["KEEL_DEEPSEEK_V41_C1_RESCORE_G"] = "16"
            tk_g16 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                cb_fs, tk_g16, rpp, 8, ws
            )
            os.environ["KEEL_DEEPSEEK_V41_C1_RESCORE_G"] = "32"
            tk_g32 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            ns.indexer_c1_rescore_tp_sharded(
                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, row_lims,
                cb_fs, tk_g32, rpp, 8, ws
            )
            torch.cuda.synchronize()
            ok = torch.equal(tk_g8, tk_g16) and torch.equal(tk_g8, tk_g32)
            _sync_ok(None if ok else f"rank {rank}: Prefill 16K G=16/32 mismatch vs G=8")
    finally:
        if handle > 0:
            ns.indexer_tp_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_sm90
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 GPUs for TP4 test")
@pytest.mark.parametrize("suite", ["runtime_fp16_and_rescore", "prefill_16k"])
def test_tp4_indexer_mixed_prefix_and_prefill(suite: str) -> None:
    mp.spawn(_tp4_worker, args=(4, free_port(), suite), nprocs=4, join=True)


@requires_sm90
def test_aux_stream_pregather_and_envelope_min_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify aux_stream shadow pre-gather matches synchronous dispatch bit-for-bit,
    and active Page-Envelope defaults to MIN_CTX=131072."""
    from vllm.keel.models.deepseek_v41.attention import _resolve_indexer_envelope_config

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_MIN_CTX", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE", "topm")
    mode, min_ctx, _, _, _, _ = _resolve_indexer_envelope_config()
    assert mode == 2 and min_ctx == 131072

    device = torch.device("cuda:0")
    B, R = 80, 5
    kwargs, out_sync, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C2, B=B, R=R, ctx=16384, tp_size=4,
        device=device, overlap=0.7, seed=20801,
    )
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "auto")
    b_sync = Sm90NativeSparseMlaBackend(tp_size=4)
    kw1 = dict(kwargs)
    kw1["topk_generation"] = 42
    b_sync._dispatch(**kw1)

    b_ovl = Sm90NativeSparseMlaBackend(tp_size=4)
    out_ovl = torch.empty_like(out_sync)
    aux_stream = torch.cuda.Stream(device=device)
    main_stream = torch.cuda.current_stream(device=device)
    aux_stream.wait_stream(main_stream)
    with torch.cuda.stream(aux_stream):
        did = b_ovl.try_pregather_decode_shadow_kv(
            mode_str="verify",
            compress_ratio=2,
            num_rows=B * R,
            mla_cache=kwargs["mla_cache"],
            swa_metadata=kwargs["swa_metadata"],
            mla_metadata=None,
            packed_pos=kwargs["topk_positions"],
            packed_cnt=kwargs["topk_counts"],
            topk_generation=42,
            device=device,
            stream=aux_stream,
        )
    main_stream.wait_stream(aux_stream)
    assert did is True
    kw2 = dict(kwargs)
    kw2["output"] = out_ovl
    kw2["topk_generation"] = 42
    b_ovl._dispatch(**kw2)
    torch.cuda.synchronize()
    assert torch.equal(out_ovl, out_sync)
