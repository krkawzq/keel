# SPDX-License-Identifier: Apache-2.0
"""SM90a model dispatch, numerical accuracy and graph replay."""

from __future__ import annotations

import multiprocessing as mp
from types import SimpleNamespace

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import (
    _ensure_packed_topk_buffers,
    _get_step_causal_limits,
)
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_ops(),
        reason="CUDA + compiled keel_deepseek_v41 _C.so required",
    ),
]


def _ref_quantize_grouped_bf16_fp8(
    grouped_x: torch.Tensor,
    block_k: int,
    tma_aligned_scales: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, n_groups, dim = grouped_x.shape
    num_blocks = dim // block_k
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    xf = grouped_x.float().view(num_tokens, n_groups, num_blocks, block_k)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-10)
    scales = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    q = (xf / scales.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    q = q.reshape(num_tokens, n_groups, dim)
    tma_t = ((num_tokens + 3) // 4) * 4
    if tma_aligned_scales:
        packed_k = (num_blocks + 3) // 4
        ue8m0 = (scales.view(torch.int32) >> 23) & 0xFF
        pad_cols = packed_k * 4 - num_blocks
        if pad_cols > 0:
            ue8m0 = torch.cat(
                [
                    ue8m0,
                    torch.zeros(
                        (num_tokens, n_groups, pad_cols),
                        dtype=torch.int32,
                        device=grouped_x.device,
                    ),
                ],
                dim=-1,
            )
        ue8m0 = ue8m0.view(num_tokens, n_groups, packed_k, 4)
        shifts = torch.arange(4, dtype=torch.int32, device=grouped_x.device) * 8
        packed = (ue8m0 << shifts).sum(dim=-1, dtype=torch.int32)
        s_buf = torch.zeros(
            (n_groups, packed_k, tma_t), dtype=torch.int32, device=grouped_x.device
        )
        s_buf[:, :, :num_tokens].copy_(packed.permute(1, 2, 0))
        return q, s_buf.permute(2, 0, 1)[:num_tokens]
    s_buf = torch.zeros(
        (n_groups, num_blocks, tma_t), dtype=torch.float32, device=grouped_x.device
    )
    s_buf[:, :, :num_tokens].copy_(scales.permute(1, 2, 0))
    return q, s_buf.permute(2, 0, 1)[:num_tokens]


# ---------------------------------------------------------------------------
# D3a: fill_short_context_packed_topk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("num_rows", [1, 7, 64, 513])
def test_fill_short_context_packed_topk_exact(
    pos_dtype: torch.dtype, compress_ratio: int, num_rows: int
) -> None:
    assert ops.has_native_fill_short_context_packed_topk()
    dev = torch.device("cuda:0")
    positions = torch.randint(0, 600 * compress_ratio, (num_rows,), dtype=pos_dtype, device=dev)
    positions[0] = 0
    if num_rows > 1:
        positions[1] = 512 * compress_ratio + 10

    idx_out = torch.full((num_rows, 512), -99, dtype=torch.int32, device=dev)
    pos_out = torch.full((num_rows, 512), -99, dtype=torch.int32, device=dev)
    cnt_out = torch.full((num_rows,), -99, dtype=torch.int32, device=dev)

    ops.fill_short_context_packed_topk(
        positions,
        idx_out,
        pos_out,
        cnt_out,
        compress_ratio=compress_ratio,
        top_k=512,
    )

    ref_pos = torch.empty_like(pos_out)
    ref_cnt = torch.empty_like(cnt_out)
    ops.pack_indexer_topk(idx_out, ref_pos, ref_cnt)

    expected_cnt = ((positions.to(torch.int32) + 1) // compress_ratio).clamp(0, 512)
    assert torch.equal(cnt_out, expected_cnt)
    assert torch.equal(cnt_out, ref_cnt)
    assert torch.equal(pos_out, ref_pos)
    for r in range(min(num_rows, 8)):
        c = int(expected_cnt[r].item())
        if c > 0:
            assert torch.equal(idx_out[r, :c], torch.arange(c, dtype=torch.int32, device=dev))
            assert torch.equal(pos_out[r, :c], torch.arange(c, dtype=torch.int32, device=dev))
        if c < 512:
            assert (idx_out[r, c:] == -1).all()
            assert (pos_out[r, c:] == 0).all()


def test_fill_short_context_packed_topk_cuda_graph_determinism() -> None:
    dev = torch.device("cuda:0")
    T = 64
    positions = torch.randint(0, 500, (T,), dtype=torch.int32, device=dev)
    idx_out = torch.empty((T, 512), dtype=torch.int32, device=dev)
    pos_out = torch.empty((T, 512), dtype=torch.int32, device=dev)
    cnt_out = torch.empty((T,), dtype=torch.int32, device=dev)

    ops.fill_short_context_packed_topk(positions, idx_out, pos_out, cnt_out, compress_ratio=1, top_k=512)
    ref_pos = pos_out.clone()
    ref_cnt = cnt_out.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.fill_short_context_packed_topk(positions, idx_out, pos_out, cnt_out, compress_ratio=1, top_k=512)

    for _ in range(55):
        pos_out.fill_(-7)
        cnt_out.fill_(-7)
        g.replay()
        assert torch.equal(pos_out, ref_pos)
        assert torch.equal(cnt_out, ref_cnt)


# ---------------------------------------------------------------------------
# D3b: attn_dual_rmsnorm_split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [1, 17, 64, 513, 2048])
def test_attn_dual_rmsnorm_split_accuracy_and_graph(T: int) -> None:
    assert ops.has_native_dual_rmsnorm_split()
    dev = torch.device("cuda:0")
    q_dim, kv_dim = 1280, 512
    torch.manual_seed(42 + T)
    qr_kv = torch.randn((T, q_dim + kv_dim), dtype=torch.bfloat16, device=dev)
    qw = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
    eps = 1e-20

    qr_cu, kv_cu = ops.attn_dual_rmsnorm_split(qr_kv, qw, kvw, rms_eps=eps)

    qr_in, kv_in = qr_kv.split([q_dim, kv_dim], dim=-1)
    q_ref = (
        qr_in.float()
        * torch.rsqrt(qr_in.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        * qw.float()
    ).to(torch.bfloat16)
    kv_ref = (
        kv_in.float()
        * torch.rsqrt(kv_in.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        * kvw.float()
    ).to(torch.bfloat16)

    torch.testing.assert_close(qr_cu, q_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(kv_cu, kv_ref, rtol=1e-2, atol=1e-2)

    if T == 64:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            qr_g, kv_g = ops.attn_dual_rmsnorm_split(qr_kv, qw, kvw, rms_eps=eps)
        for _ in range(55):
            g.replay()
            assert torch.equal(qr_g, qr_cu)
            assert torch.equal(kv_g, kv_cu)


# ---------------------------------------------------------------------------
# D3c: quantize_grouped_bf16_to_fp8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_k", [128, 32])
@pytest.mark.parametrize("tma_aligned", [True, False])
@pytest.mark.parametrize("G", [1, 2])
@pytest.mark.parametrize("T", [1, 3, 17, 128, 513])
def test_quantize_grouped_bf16_to_fp8_exact(
    block_k: int, tma_aligned: bool, G: int, T: int
) -> None:
    assert ops.has_native_quantize_grouped_fp8()
    dev = torch.device("cuda:0")
    torch.manual_seed(100 + T + G * 13 + block_k)
    gx = torch.randn((T, G, 4096), dtype=torch.bfloat16, device=dev) * 3.5

    q_cu, s_cu = ops.quantize_grouped_bf16_to_fp8(gx, block_k, tma_aligned)
    q_ref, s_ref = _ref_quantize_grouped_bf16_fp8(gx, block_k, tma_aligned)

    assert q_cu.shape == q_ref.shape and q_cu.dtype == q_ref.dtype
    assert s_cu.shape == s_ref.shape and s_cu.dtype == s_ref.dtype
    assert s_cu.stride() == s_ref.stride()
    assert torch.equal(s_cu, s_ref)
    assert torch.equal(q_cu.view(torch.uint8), q_ref.view(torch.uint8))


def test_quantize_grouped_bf16_to_fp8_cuda_graph() -> None:
    dev = torch.device("cuda:0")
    gx = torch.randn((64, 2, 4096), dtype=torch.bfloat16, device=dev)
    q_ref, s_ref = ops.quantize_grouped_bf16_to_fp8(gx, 128, True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_g, s_g = ops.quantize_grouped_bf16_to_fp8(gx, 128, True)
    for _ in range(55):
        g.replay()
        assert torch.equal(q_g.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_g, s_ref)


# ---------------------------------------------------------------------------
# Packed topk bypass, causal limits cache, batched MLA views
# ---------------------------------------------------------------------------


def test_helpers_and_mixed_no_thrash() -> None:
    dev = torch.device("cuda:0")
    ws = SimpleNamespace(topk_indices_buffer=torch.full((64, 512), -1, dtype=torch.int32, device=dev))
    pos, cnt = _ensure_packed_topk_buffers(ws)
    assert pos.shape == (64, 512) and cnt.shape == (64,)
    pos2, cnt2 = _ensure_packed_topk_buffers(ws)
    assert pos2.data_ptr() == pos.data_ptr() and cnt2.data_ptr() == cnt.data_ptr()

    positions = torch.arange(32, dtype=torch.int64, device=dev)
    l1 = _get_step_causal_limits(ws, positions, 32, 1)
    l2 = _get_step_causal_limits(ws, positions, 32, 2)
    assert torch.equal(l1, torch.arange(1, 33, dtype=torch.int32, device=dev))
    assert torch.equal(l2, torch.arange(1, 33, dtype=torch.int32, device=dev) // 2)
    # step_meta.row_causal_limits_by_cr provides fixed-address CG reuse
    # instead of caching by positions.data_ptr() on workspace.
    fixed_l1 = torch.arange(1, 33, dtype=torch.int32, device=dev)
    step_meta = SimpleNamespace(row_causal_limits_by_cr={1: fixed_l1})
    l1_meta = _get_step_causal_limits(ws, positions, 32, 1, step_meta=step_meta)
    assert l1_meta.data_ptr() == fixed_l1.data_ptr()

    # Verify fallback _pack_topk 2-slot cache does not thrash in Mixed mode.
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    topk = torch.full((16, 512), -1, dtype=torch.int32, device=dev)
    topk[:, :10] = torch.arange(10, dtype=torch.int32, device=dev)
    p_dec, c_dec = backend._pack_topk(topk[:4], 4, topk_generation=7)
    p_pf, c_pf = backend._pack_topk(topk[4:16], 12, topk_generation=7)
    p_dec2, c_dec2 = backend._pack_topk(topk[:4], 4, topk_generation=7)
    p_pf2, c_pf2 = backend._pack_topk(topk[4:16], 12, topk_generation=7)
    assert p_dec2.data_ptr() == p_dec.data_ptr()
    assert p_pf2.data_ptr() == p_pf.data_ptr()
    assert torch.equal(c_dec2, torch.full((4,), 10, dtype=torch.int32, device=dev))
    assert torch.equal(c_pf2, torch.full((12,), 10, dtype=torch.int32, device=dev))


def test_batched_mla_views_bit_exact_and_cuda_graph() -> None:
    assert ops.has_native_batch_mla_views()
    dev = torch.device("cuda:0")
    B = 8
    num_layers = 6
    cut_layer = 3
    cap = 192
    stride = cap * 528
    n_heads = 16

    torch.manual_seed(77)
    swa_rings = [torch.randint(0, 127, (B, stride), dtype=torch.uint8, device=dev) for _ in range(num_layers)]
    q = torch.randn((B, n_heads, 512), dtype=torch.bfloat16, device=dev)
    rope = torch.randn((256, 64), dtype=torch.float32, device=dev)
    sink = torch.zeros((n_heads,), dtype=torch.float32, device=dev)
    query_spans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    query_spans[:, 0] = torch.arange(B, dtype=torch.int32, device=dev)
    query_spans[:, 1] = 1
    query_spans[:, 2] = 64
    row_requests = torch.arange(B, dtype=torch.int32, device=dev)
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    vb_e = torch.zeros((B,), dtype=torch.int32, device=dev)
    ve_e = torch.full((B,), 64, dtype=torch.int32, device=dev)
    vb_l = torch.full((B,), 8, dtype=torch.int32, device=dev)
    ve_l = torch.full((B,), 64, dtype=torch.int32, device=dev)
    pt = torch.zeros((B, 4), dtype=torch.int32, device=dev)
    pc = torch.ones((B,), dtype=torch.int32, device=dev)
    ct = torch.full((B,), 64, dtype=torch.int32, device=dev)
    latent = torch.randint(0, 127, (4, 64, 288), dtype=torch.uint8, device=dev)
    pos_packed = torch.zeros((B, 512), dtype=torch.int32, device=dev)
    pos_packed[:, :32] = torch.arange(32, dtype=torch.int32, device=dev)
    cnt_packed = torch.full((B,), 32, dtype=torch.int32, device=dev)

    swa_meta = SimpleNamespace(
        query_spans=query_spans,
        row_requests=row_requests,
        req_slot_ids=req_slot_ids,
        swa_early_valid_begin=vb_e,
        swa_early_valid_end=ve_e,
        swa_late_valid_begin=vb_l,
        swa_late_valid_end=ve_l,
        swa_draft_valid_begin=vb_e,
        swa_draft_valid_end=ve_e,
        swa_ring_cap=cap,
        swa_ring_stride_bytes=stride,
        prefill_swa_staging_rings=None,
        prefill_swa_staging_slot_ids=None,
        prefill_swa_staging_cap=0,
        prefill_swa_staging_stride_bytes=0,
        page_table=pt,
        page_counts=pc,
        committed_tokens=ct,
        tokens_per_page=64,
        max_visible_tokens=256,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
    )

    backend_ref = Sm90NativeSparseMlaBackend(tp_size=4)
    backend_batched = Sm90NativeSparseMlaBackend(tp_size=4)
    backend_ref.prepare(max_rows=B, max_visible=256, device=dev)
    backend_batched.prepare(max_rows=B, max_visible=256, device=dev)
    backend_batched.register_swa_rings(swa_rings)

    outs_ref = [torch.empty_like(q) for _ in range(num_layers)]
    outs_bat = [torch.empty_like(q) for _ in range(num_layers)]

    for lid in range(num_layers):
        cr = 0 if lid == 0 else (2 if lid < cut_layer else 1)
        backend_ref.forward_decode(
            q=q,
            swa_cache=swa_rings[lid],
            mla_cache=latent if cr > 0 else None,
            swa_metadata=swa_meta,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=cr,
            scale=512**-0.5,
            attn_sink=sink,
            n_local_heads=n_heads,
            output=outs_ref[lid],
            rope=rope,
            layer_group="early" if lid < cut_layer else "late",
            topk_positions=pos_packed if cr > 0 else None,
            topk_counts=cnt_packed if cr > 0 else None,
        )

    backend_batched.prepare_step_views(swa_rings, swa_meta, cut_layer=cut_layer)
    for lid in range(num_layers):
        cr = 0 if lid == 0 else (2 if lid < cut_layer else 1)
        backend_batched.forward_decode(
            q=q,
            swa_cache=swa_rings[lid],
            mla_cache=latent if cr > 0 else None,
            swa_metadata=swa_meta,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=cr,
            scale=512**-0.5,
            attn_sink=sink,
            n_local_heads=n_heads,
            output=outs_bat[lid],
            rope=rope,
            layer_group="early" if lid < cut_layer else "late",
            topk_positions=pos_packed if cr > 0 else None,
            topk_counts=cnt_packed if cr > 0 else None,
        )
    backend_batched.clear_step_views()

    for lid in range(num_layers):
        assert torch.equal(outs_bat[lid], outs_ref[lid]), f"Mismatch at layer {lid}"

    # Verify CUDA Graph capture + 55 replays with batched views.
    outs_g = [torch.empty_like(q) for _ in range(num_layers)]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        backend_batched.prepare_step_views(swa_rings, swa_meta, cut_layer=cut_layer)
        for lid in range(num_layers):
            cr = 0 if lid == 0 else (2 if lid < cut_layer else 1)
            backend_batched.forward_decode(
                q=q,
                swa_cache=swa_rings[lid],
                mla_cache=latent if cr > 0 else None,
                swa_metadata=swa_meta,
                mla_metadata=None,
                topk_indices=None,
                compress_ratio=cr,
                scale=512**-0.5,
                attn_sink=sink,
                n_local_heads=n_heads,
                output=outs_g[lid],
                rope=rope,
                layer_group="early" if lid < cut_layer else "late",
                topk_positions=pos_packed if cr > 0 else None,
                topk_counts=cnt_packed if cr > 0 else None,
            )
        backend_batched.clear_step_views()

    for _ in range(55):
        for t in outs_g:
            t.zero_()
        g.replay()
        for lid in range(num_layers):
            assert torch.equal(outs_g[lid], outs_ref[lid])


# ---------------------------------------------------------------------------
# TP4 mhc_final_collapse_tp_step accuracy & CUDA Graph determinism
# ---------------------------------------------------------------------------


def _tp4_final_collapse_worker(
    rank: int, tp: int, queues: list, result_q: mp.Queue, barrier: mp.Barrier
) -> None:
    try:
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        max_rows = 256
        handle = ops.mhc_comm_create(rank, tp, max_rows, True, True)
        for kind in (0, 1):
            while True:
                blob = ops.mhc_comm_export_blob(handle, kind)
                for q in queues:
                    q.put((rank, blob.numpy().tobytes()))
                barrier.wait()
                gathered = [None] * tp
                for _ in range(tp):
                    r, data = queues[rank].get()
                    gathered[r] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                blobs_2d = torch.stack(gathered, dim=0).contiguous()
                rc = ops.mhc_comm_import_blobs(handle, kind, blobs_2d)
                barrier.wait()
                if rc == 0:
                    break
                assert rc == 1, f"rank {rank} kind={kind} rc={rc}"

        H = 5120
        for T in (1, 16, 64, 128):  # Covers both Oneshot (<=64) and Exchange (>64)
            gen = torch.Generator(device="cpu").manual_seed(9000 + T)
            partials = [
                (torch.randn((T, H), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)
                for _ in range(tp)
            ]
            x_full = sum(p.float() for p in partials).to(torch.bfloat16).to(dev)
            x_p = partials[rank].to(dev)
            res = (torch.randn((T, 4, H), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)
            pm = torch.full((T, 4), 0.25, dtype=torch.float32, device=dev)
            rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
            prm = torch.full((T, 4), 0.25, dtype=torch.float32, device=dev)

            aux_ref = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            aux_tp = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            ref_c, _ = ops.mhc_final_collapse_native(x_full, res, pm, rm, prm, capture_aux=True, aux_out=aux_ref)
            tp_c, _ = ops.mhc_final_collapse_tp_step(handle, x_p, res, pm, rm, prm, capture_aux=True, aux_out=aux_tp)
            torch.cuda.synchronize()
            barrier.wait()

            torch.testing.assert_close(tp_c, ref_c, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(aux_tp, aux_ref, rtol=1e-2, atol=2e-2)

            if T in (16, 128):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    tp_g, _ = ops.mhc_final_collapse_tp_step(handle, x_p, res, pm, rm, prm, capture_aux=True)
                barrier.wait()
                for _ in range(55):
                    g.replay()
                    torch.cuda.synchronize()
                    barrier.wait()
                    assert torch.equal(tp_g, tp_c)

        ops.mhc_comm_close(handle)
        result_q.put((rank, None))
    except Exception as exc:
        result_q.put((rank, repr(exc)))


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs for TP4 IPC test")
def test_mhc_final_collapse_tp4_accuracy_and_graph() -> None:
    assert ops.has_native_mhc_final_collapse_tp_step()
    ctx = mp.get_context("spawn")
    tp = 4
    queues = [ctx.Queue() for _ in range(tp)]
    result_q = ctx.Queue()
    barrier = ctx.Barrier(tp)
    procs = [
        ctx.Process(target=_tp4_final_collapse_worker, args=(r, tp, queues, result_q, barrier))
        for r in range(tp)
    ]
    for p in procs:
        p.start()
    errors = []
    for _ in range(tp):
        r, err = result_q.get(timeout=120)
        if err is not None:
            errors.append((r, err))
    for p in procs:
        p.join(timeout=30)
    assert not errors, f"TP4 final collapse worker errors: {errors}"


# ---------------------------------------------------------------------------
# mHC split_mixes stress without parameter recordStream
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_mhc_split_mixes_stress() -> None:
    dev = torch.device("cuda:0")
    T, H = 32, 5120
    torch.manual_seed(123)
    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.1
    res = torch.randn((T, 4, H), dtype=torch.bfloat16, device=dev) * 0.1
    pm = torch.full((T, 4), 0.25, dtype=torch.float32, device=dev)
    rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
    prm = torch.full((T, 4), 0.25, dtype=torch.float32, device=dev)
    hc_fn = torch.randn((24, 4 * H), dtype=torch.float32, device=dev) * 0.01
    hc_sc = torch.ones((3,), dtype=torch.float32, device=dev) * 0.1
    hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
    nw = torch.ones((H,), dtype=torch.bfloat16, device=dev)

    ops.mhc_prepare()
    r0, p0, rm0, n0, pr0, _ = ops.mhc_fused_post_pre(
        x, res, pm, rm, prm, hc_fn, hc_sc, hc_bs, nw, split_mixes=False
    )
    for _ in range(100):
        r1, p1, rm1, n1, pr1, _ = ops.mhc_fused_post_pre(
            x, res, pm, rm, prm, hc_fn, hc_sc, hc_bs, nw, split_mixes=True
        )
        ops.mhc_sync_mixes()
        assert torch.equal(r1, r0)
        assert torch.equal(n1, n0)
        torch.testing.assert_close(p1, p0, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(rm1, rm0, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(pr1, pr0, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Dispatch boundary & model wiring checks
# ---------------------------------------------------------------------------


def test_dispatch_rules_and_mhc_layer19_wiring() -> None:
    from vllm.keel.models.deepseek_v41.attention import KeelDeepSeekV41Attention
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM
    from vllm.keel.models.deepseek_v41.moe import KeelSharedMLP

    # K5 T=33..95 hole closed for FP8 fallback; BF16 fallback stays T==1.
    attn_fp8 = SimpleNamespace(
        fused_wqa_wkv=SimpleNamespace(weight=torch.empty((1,), dtype=torch.float8_e4m3fn)),
        _is_k5_bf16_fallback=lambda: False,
    )
    for t in (1, 16, 32, 33, 48, 64, 80, 95, 96, 128, 256):
        assert KeelDeepSeekV41Attention._should_use_native_k5(attn_fp8, t), f"K5 FP8 hole at T={t}"
    assert not KeelDeepSeekV41Attention._should_use_native_k5(attn_fp8, 257)

    attn_bf16 = SimpleNamespace(_is_k5_bf16_fallback=lambda: True)
    for t in (1, 2, 5, 8, 16):
        assert KeelDeepSeekV41Attention._should_use_native_k5(attn_bf16, t)
    assert not KeelDeepSeekV41Attention._should_use_native_k5(attn_bf16, 17)

    # KeelSharedMLP T=9..64 hole closed for both BF16 (1..256) and FP8 (1..512) fallbacks.
    mlp_bf16 = SimpleNamespace(
        BF16_FALLBACK_MAX_T=KeelSharedMLP.BF16_FALLBACK_MAX_T,
        FP8_FALLBACK_MAX_T=KeelSharedMLP.FP8_FALLBACK_MAX_T,
        _is_bf16_fallback=lambda: True,
    )
    for t in (1, 8, 9, 16, 24, 32, 48, 64, 128, 256):
        assert KeelSharedMLP._is_native_token_count(mlp_bf16, t), f"SharedMLP BF16 hole at T={t}"
    assert not KeelSharedMLP._is_native_token_count(mlp_bf16, 512)

    mlp_fp8 = SimpleNamespace(
        BF16_FALLBACK_MAX_T=KeelSharedMLP.BF16_FALLBACK_MAX_T,
        FP8_FALLBACK_MAX_T=KeelSharedMLP.FP8_FALLBACK_MAX_T,
        _is_bf16_fallback=lambda: False,
    )
    for t in (1, 9, 32, 48, 64, 256, 512):
        assert KeelSharedMLP._is_native_token_count(mlp_fp8, t), f"SharedMLP FP8 hole at T={t}"

    # set_mhc_comm_handle fuses Layer 19->20 AND Layer 39 final collapse on Trunk.
    def _mock_layer():
        return SimpleNamespace(
            mhc_comm_handle=-1,
            attn=SimpleNamespace(wo_b=SimpleNamespace(reduce_results=True)),
            ffn=SimpleNamespace(reduce_results=True),
            mhc_reduce_attn_entry=False,
            mhc_reduce_ffn_entry=False,
        )

    mock_model = SimpleNamespace(
        cfg=SimpleNamespace(last_kv_source_layer_id=20),
        layers=[_mock_layer() for _ in range(40)],
        draft=SimpleNamespace(layers=[_mock_layer() for _ in range(3)]),
        _mhc_comm_handle=-1,
    )
    KeelDeepSeekV41ForCausalLM.set_mhc_comm_handle(mock_model, 1)
    assert mock_model.layers[19].ffn.reduce_results is False
    assert mock_model.layers[20].mhc_reduce_attn_entry is True
    assert mock_model.layers[39].ffn.reduce_results is False
    # fuses Draft Layer 2's final AR into mhc_final_collapse_tp_step when native support is present.
    assert mock_model.draft.layers[2].ffn.reduce_results is (
        not ops.has_native_mhc_final_collapse_tp_step()
    )


# ---------------------------------------------------------------------------
# In-Graph Fork-Join Async Engram wkv & 3-Subgraph forward_trunk_layers
# ---------------------------------------------------------------------------


class _MiniEngramLayer(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, device: torch.device, replicated: bool = True):
        super().__init__()
        self.wkv_is_replicated = replicated
        self.wkv_weight = torch.nn.Parameter(
            torch.randn((5 * hidden_size, in_dim), dtype=torch.bfloat16, device=device) * 0.02
        )
        self.q_weight = torch.nn.Parameter(torch.ones((4, hidden_size), dtype=torch.bfloat16, device=device))
        self.k_weight = torch.nn.Parameter(torch.ones((4, hidden_size), dtype=torch.bfloat16, device=device))
        self.qk_weight_f32 = (self.q_weight.float() * self.k_weight.float()).contiguous()

    def wkv(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.wkv_weight)


class _MiniEngramRuntime:
    def __init__(self, layer_ids: list[int], in_dim: int, hidden_size: int, device: torch.device, replicated: bool = True):
        self.enabled = True
        self.device = device
        self.layers = {
            lid: _MiniEngramLayer(in_dim, hidden_size, device, replicated=replicated)
            for lid in layer_ids
        }
        self.layer_index = {lid: i for i, lid in enumerate(layer_ids)}
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._h2d_done = torch.cuda.Event()
        self._wkv_fork = {lid: torch.cuda.Event() for lid in layer_ids}
        self._wkv_done = {lid: torch.cuda.Event() for lid in layer_ids}
        self._wkv_outputs: dict[int, torch.Tensor] = {}
        self._active_rows: torch.Tensor | None = None
        self._active_mask: torch.Tensor | None = None
        self._h2d_waited = True
        self.async_launch_counts: dict[int, int] = {lid: 0 for lid in layer_ids}
        self.async_consume_counts: dict[int, int] = {lid: 0 for lid in layer_ids}

    def bind_static_inputs(self, static_rows: torch.Tensor, static_mask: torch.Tensor) -> None:
        self._active_rows = static_rows
        self._active_mask = static_mask
        self._wkv_outputs.clear()
        self._h2d_waited = True

    def launch_wkv_async(self, layer_id: int) -> None:
        mod = self.layers.get(layer_id)
        if mod is None or self._active_rows is None or layer_id in self._wkv_outputs:
            return
        l_idx = self.layer_index[layer_id]
        fork_ev = self._wkv_fork[layer_id]
        ev = self._wkv_done[layer_id]
        cur_stream = torch.cuda.current_stream(self.device)
        fork_ev.record(cur_stream)
        self._h2d_stream.wait_event(fork_ev)
        with torch.cuda.stream(self._h2d_stream):
            kv = mod.wkv(self._active_rows[l_idx])
            ev.record(self._h2d_stream)
        self._wkv_outputs[layer_id] = kv
        self.async_launch_counts[layer_id] += 1

    def layer_fused_inputs(self, layer_id: int):
        mod = self.layers.get(layer_id)
        if mod is None or self._active_rows is None:
            return None
        l_idx = self.layer_index[layer_id]
        cur_stream = torch.cuda.current_stream(self.device)
        if layer_id in self._wkv_outputs:
            kv = self._wkv_outputs.pop(layer_id)
            cur_stream.wait_event(self._wkv_done[layer_id])
            kv.record_stream(cur_stream)
            if self._active_mask is not None:
                self._active_mask.record_stream(cur_stream)
            self.async_consume_counts[layer_id] += 1
        else:
            kv = mod.wkv(self._active_rows[l_idx])
        return kv, mod.q_weight, mod.k_weight, self._active_mask, mod.qk_weight_f32

    def layer_fn(self, layer_id: int):
        return None


class _MiniMhcLayer(torch.nn.Module):
    """Minimal GPU layer running real SM90a mHC fused post+pre with split_mixes + Engram."""

    def __init__(self, layer_id: int, hidden_size: int, device: torch.device):
        super().__init__()
        self.layer_id = layer_id
        self.ffn = SimpleNamespace(reduce_results=True)
        self.hc_fn = torch.nn.Parameter(
            torch.randn((24, 4 * hidden_size), dtype=torch.float32, device=device) * 0.005
        )
        self.hc_fn_broadcast = torch.nn.Parameter(
            self.hc_fn.detach().view(24, 4, hidden_size).sum(dim=1).contiguous()
        )
        self.hc_sc = torch.nn.Parameter(torch.full((3,), 0.1, dtype=torch.float32, device=device))
        self.hc_bs = torch.nn.Parameter(torch.zeros((24,), dtype=torch.float32, device=device))
        self.nw = torch.nn.Parameter(torch.ones((hidden_size,), dtype=torch.bfloat16, device=device))
        self.scale = torch.nn.Parameter(
            torch.full((hidden_size,), 0.9 + 0.003 * layer_id, dtype=torch.bfloat16, device=device)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        step_meta,
        *,
        pre_mix=None,
        post_mix=None,
        res_mix=None,
        residual=None,
        engram_fn=None,
        engram_fused=None,
        capture_previous_aux: bool = False,
        aux_out=None,
        split_mixes: bool = False,
    ):
        if residual is None:
            residual, post_mix, res_mix, norm_x, pre_mix = ops.mhc_expand_pre(
                hidden_states,
                self.hc_fn_broadcast,
                self.hc_sc,
                self.hc_bs,
                self.nw,
                split_mixes=split_mixes,
            )
        else:
            eg_kv = eg_q = eg_k = eg_mask = eg_w = None
            if engram_fused is not None:
                eg_kv, eg_q, eg_k, eg_mask, eg_w = engram_fused
            residual, post_mix, res_mix, norm_x, pre_mix, _ = ops.mhc_fused_post_pre(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                self.hc_fn,
                self.hc_sc,
                self.hc_bs,
                self.nw,
                engram_kv=eg_kv,
                engram_q_weight=eg_q,
                engram_k_weight=eg_k,
                engram_token_mask=eg_mask,
                engram_weight=eg_w,
                capture_aux=capture_previous_aux,
                aux_out=aux_out,
                split_mixes=split_mixes,
            )
        out = norm_x * self.scale
        return out, residual, post_mix, res_mix, pre_mix, None


def _build_mini_trunk_harness(num_layers: int = 16, hidden_size: int = 5120, replicated: bool = True):
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    engram = _MiniEngramRuntime([1, 14], in_dim=256, hidden_size=hidden_size, device=dev, replicated=replicated)
    layers = torch.nn.ModuleList([_MiniMhcLayer(i, hidden_size, dev) for i in range(num_layers)])
    embed_w = torch.randn((64, hidden_size), dtype=torch.bfloat16, device=dev) * 0.05
    norm_w = torch.ones((hidden_size,), dtype=torch.bfloat16, device=dev) * 1.05

    class _MiniTrunk(torch.nn.Module):
        pass

    m = _MiniTrunk()
    m.cfg = SimpleNamespace(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        last_kv_source_layer_id=8,
        dspark_target_layer_ids=(1, 14, num_layers),
    )
    m.workspace = SimpleNamespace(device=dev, swa_rings=None)
    m.mla_backend = SimpleNamespace()
    m.engram = engram
    m.vision = None
    m.layers = layers
    m.embed_tokens = lambda ids: torch.nn.functional.embedding(ids, embed_w)
    m.norm = lambda x: x * norm_w
    m._target_aux_set = set(m.cfg.dspark_target_layer_ids)
    m._target_aux_slot = {lid: pos for pos, lid in enumerate(m.cfg.dspark_target_layer_ids)}
    m._engram_layer_set = set(engram.layers.keys())
    m._engram_fork_events = {lid: torch.cuda.Event() for lid in m._engram_layer_set}
    m._mhc_comm_handle = -1

    # Bind the real methods directly onto the harness.
    for meth_name in (
        "_engram_wkv_is_replicated",
        "_launch_engram_wkv_fork_join",
        "_can_async_engram_layer",
        "_engram_args",
        "_prepare_trunk_mla_views",
        "forward_trunk",
        "forward_trunk_layers",
    ):
        setattr(m, meth_name, getattr(KeelDeepSeekV41ForCausalLM, meth_name).__get__(m, _MiniTrunk))
    return m


def test_async_engram_wkv_gating() -> None:
    m_rep = _build_mini_trunk_harness(num_layers=16, hidden_size=5120, replicated=True)
    assert m_rep._can_async_engram_layer(1, is_cuda=True, in_graph=True, static_engram=True) is True
    assert m_rep._can_async_engram_layer(14, is_cuda=True, in_graph=True, static_engram=True) is True
    assert m_rep._can_async_engram_layer(2, is_cuda=True, in_graph=True, static_engram=True) is False

    m_col = _build_mini_trunk_harness(num_layers=16, hidden_size=5120, replicated=False)
    assert m_col._can_async_engram_layer(1, is_cuda=True, in_graph=True, static_engram=True) is False
    assert m_col._can_async_engram_layer(14, is_cuda=True, in_graph=True, static_engram=True) is False

    # Safe no-op when _active_rows is None (must not fork aux stream during CG capture).
    m_rep.engram._active_rows = None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m_rep._launch_engram_wkv_fork_join(1)
    g.replay()
    torch.cuda.synchronize()
    assert m_rep.engram.async_launch_counts[1] == 0


def test_fork_join_engram_wkv_cuda_graph_replay() -> None:
    ops.mhc_prepare()
    dev = torch.device("cuda:0")
    T = 16
    m = _build_mini_trunk_harness(num_layers=16, hidden_size=5120, replicated=True)
    step_meta = SimpleNamespace(prefill_plan=None, swa_metadata=None, mode="decode")

    input_ids = torch.arange(T, dtype=torch.long, device=dev)
    positions = torch.arange(T, dtype=torch.long, device=dev)
    static_rows = torch.randn((2, T, 256), dtype=torch.bfloat16, device=dev) * 0.1
    static_mask = torch.ones((T,), dtype=torch.bool, device=dev)
    static_mask[-2:] = False

    # Warmup eager + reference output.
    ref_out, ref_aux = m.forward_trunk(
        input_ids,
        positions,
        step_meta,
        static_engram_inputs=(static_rows, static_mask),
        capture_dspark_aux=True,
        apply_final_norm=True,
    )
    torch.cuda.synchronize()
    assert m.engram.async_launch_counts[1] == 1 and m.engram.async_consume_counts[1] == 1
    assert m.engram.async_launch_counts[14] == 1 and m.engram.async_consume_counts[14] == 1

    # Capture monolithic CUDA Graph with in-graph fork-join async engram wkv on L1 & L14.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_out, cg_aux = m.forward_trunk(
            input_ids,
            positions,
            step_meta,
            static_engram_inputs=(static_rows, static_mask),
            capture_dspark_aux=True,
            apply_final_norm=True,
        )
    assert m.engram.async_launch_counts[1] == 2 and m.engram.async_consume_counts[1] == 2
    assert m.engram.async_launch_counts[14] == 2 and m.engram.async_consume_counts[14] == 2

    for _ in range(55):
        g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(cg_out, ref_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cg_aux, ref_aux, rtol=1e-3, atol=1e-3)

    # Mutate static Engram inputs in place and verify replay picks up updated wkv!
    new_rows = torch.randn((2, T, 256), dtype=torch.bfloat16, device=dev) * 0.15
    static_rows.copy_(new_rows)
    g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_aux2 = m.forward_trunk(
        input_ids,
        positions,
        step_meta,
        static_engram_inputs=(static_rows, static_mask),
        capture_dspark_aux=True,
        apply_final_norm=True,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(cg_out, ref_out2, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cg_aux, ref_aux2, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("apply_final_norm", [True, False])
def test_forward_trunk_layers_3subgraph_cuda_graph_parity(apply_final_norm: bool) -> None:
    ops.mhc_prepare()
    dev = torch.device("cuda:0")
    T, H = 16, 5120
    m = _build_mini_trunk_harness(num_layers=16, hidden_size=H, replicated=True)
    step_meta = SimpleNamespace(prefill_plan=None, swa_metadata=None, mode="decode")

    input_ids = torch.arange(T, dtype=torch.long, device=dev)
    positions = torch.arange(T, dtype=torch.long, device=dev)
    static_rows = torch.randn((2, T, 256), dtype=torch.bfloat16, device=dev) * 0.1
    static_mask = torch.ones((T,), dtype=torch.bool, device=dev)

    # Monolithic reference.
    ref_out, ref_aux = m.forward_trunk(
        input_ids,
        positions,
        step_meta,
        static_engram_inputs=(static_rows, static_mask),
        capture_dspark_aux=True,
        apply_final_norm=apply_final_norm,
    )
    torch.cuda.synchronize()

    # Eager 3-stage split: [0,1) -> [1,14) -> [14,16).
    x0 = m.embed_tokens(input_ids)
    aux_buf = torch.empty((T, 3 * H), dtype=torch.bfloat16, device=dev)
    m.engram.bind_static_inputs(static_rows, static_mask)
    h1, res1, pm1, rm1, prm1, aux_buf = m.forward_trunk_layers(
        x0, positions, step_meta,
        start_layer=0, end_layer=1, dspark_aux_buf=aux_buf, prepare_mla_views=False,
    )
    h2, res2, pm2, rm2, prm2, aux_buf = m.forward_trunk_layers(
        h1, positions, step_meta,
        start_layer=1, end_layer=14,
        residual=res1, post_mix=pm1, res_mix=rm1, pre_mix=prm1,
        dspark_aux_buf=aux_buf, prepare_mla_views=False,
    )
    out_split, _, _, _, _, aux_split = m.forward_trunk_layers(
        h2, positions, step_meta,
        start_layer=14, end_layer=16,
        residual=res2, post_mix=pm2, res_mix=rm2, pre_mix=prm2,
        dspark_aux_buf=aux_buf, apply_final_collapse=True,
        apply_final_norm=apply_final_norm, prepare_mla_views=False,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_split, ref_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(aux_split, ref_aux, rtol=1e-3, atol=1e-3)

    # Capture 3 independent CUDA Graphs (each sub-graph strictly fork-join closed!).
    cg_aux = torch.empty((T, 3 * H), dtype=torch.bfloat16, device=dev)
    g1, g2, g3 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        gh1, gres1, gpm1, grm1, gprm1, _ = m.forward_trunk_layers(
            x0, positions, step_meta,
            start_layer=0, end_layer=1, dspark_aux_buf=cg_aux, prepare_mla_views=False,
        )
    with torch.cuda.graph(g2):
        gh2, gres2, gpm2, grm2, gprm2, _ = m.forward_trunk_layers(
            gh1, positions, step_meta,
            start_layer=1, end_layer=14,
            residual=gres1, post_mix=gpm1, res_mix=grm1, pre_mix=gprm1,
            dspark_aux_buf=cg_aux, static_engram_inputs=(static_rows, static_mask),
            prepare_mla_views=False,
        )
    with torch.cuda.graph(g3):
        gout, _, _, _, _, _ = m.forward_trunk_layers(
            gh2, positions, step_meta,
            start_layer=14, end_layer=16,
            residual=gres2, post_mix=gpm2, res_mix=grm2, pre_mix=gprm2,
            dspark_aux_buf=cg_aux, apply_final_collapse=True,
            apply_final_norm=apply_final_norm, static_engram_inputs=(static_rows, static_mask),
            prepare_mla_views=False,
        )

    for _ in range(55):
        g1.replay()
        g2.replay()
        g3.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(gout, ref_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cg_aux, ref_aux, rtol=1e-3, atol=1e-3)
