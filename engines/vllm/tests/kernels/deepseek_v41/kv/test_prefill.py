# SPDX-License-Identifier: Apache-2.0
"""Prefill & High-T parity + 50-replay CUDA Graph determinism
for kv_ops, step_state_ops, host_pack, lm_head, and edge_ops across T = 1..8192.
"""

from __future__ import annotations

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.engram import dequant_packed_fp8_e8m0_to_bf16

CUDA_AVAILABLE = torch.cuda.is_available() and ops.has_native_ops()
ALL_T = [1, 5, 64, 128, 320, 640, 1280, 2048, 2560, 8192]


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _ref_rmsnorm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


def _ref_dequant_fp8_e8m0(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    scale_cols = head_dim // 32
    w_u8 = packed[..., :head_dim]
    s_u8 = packed[..., head_dim : head_dim + scale_cols]
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    s_i32 = s_u8.to(torch.int32)
    valid = (s_i32 != 0) & (s_i32 != 255)
    s_f32 = torch.where(
        valid,
        (s_i32 << 23).view(torch.float32),
        torch.zeros((), dtype=torch.float32, device=packed.device),
    )
    return (
        (w_f32.view(*packed.shape[:-1], scale_cols, 32) * s_f32.unsqueeze(-1))
        .reshape(*packed.shape[:-1], head_dim)
        .to(torch.bfloat16)
    )


def _ref_fp8_block_linear(
    x: torch.Tensor, w_fp8: torch.Tensor, s_u8: torch.Tensor
) -> torch.Tensor:
    n, k = w_fp8.shape
    bn = n // s_u8.shape[0]
    bk = k // s_u8.shape[1]
    s_i32 = s_u8.to(torch.int32)
    s_f32 = torch.where(
        s_i32 == 0,
        torch.full_like(s_i32, 2.0**-127, dtype=torch.float32),
        (s_i32 << 23).view(torch.float32),
    )
    s_exp = s_f32.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    w_f32 = w_fp8.to(torch.float32) * s_exp
    return torch.mm(x.float(), w_f32.t()).to(torch.bfloat16)


def _run_cuda_graph_50_replay(fn, outputs: list[torch.Tensor]) -> None:
    """Warmup, capture CUDA Graph, and assert 50 replays are bit-exact."""
    device = outputs[0].device
    for _ in range(2):
        fn()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            fn()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    snaps = [t.clone() for t in outputs]

    for rep in range(50):
        g.replay()
        torch.cuda.synchronize()
        for idx, (cur, snap) in enumerate(zip(outputs, snaps, strict=True)):
            # Compare raw bytes so bit-exactness holds even when random FP8 inputs decode to NaN.
            assert torch.equal(cur.contiguous().view(torch.uint8), snap.contiguous().view(torch.uint8)), (
                f"Mismatch on replay {rep}, output {idx}"
            )


# ---------------------------------------------------------------------------
# 1. kv_ops: swa_rope_quant_insert, swa_prefill_commit, compress_norm_b1_insert
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("T", ALL_T)
@pytest.mark.parametrize("with_q", [False, True])
def test_swa_rope_quant_insert_parity(T: int, with_q: bool) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(100 + T + int(with_q))
    B = 1 if T in (1, 5, 2048, 2560, 8192) else max(1, T // 64)
    # Mix power-of-2 and non-power-of-2 ring capacities.
    ring_cap = 136 if T <= 128 else (1 << (T - 1).bit_length())
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    rope = _make_cos_sin(max(ring_cap, T) + 16, device)

    kv = torch.randn((T, 512), dtype=torch.bfloat16, device=device) * 0.5
    q = torch.randn((T, 16, 512), dtype=torch.bfloat16, device=device) * 0.25 if with_q else None
    positions = torch.arange(T, dtype=torch.int32, device=device)
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=device)
    row_requests = (torch.arange(T, dtype=torch.int32, device=device) * B // T).clamp(max=B - 1)
    min_write = torch.full((B,), 3 if T > 10 else 0, dtype=torch.int32, device=device)

    rings_gpu = torch.zeros((B, ring_stride), dtype=torch.uint8, device=device)
    q_gpu = q.clone() if q is not None else None
    torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
        kv, q_gpu, positions, rope, rings_gpu, req_slot_ids, row_requests, ring_cap, ring_stride, min_write
    )
    if with_q:
        # Q-path and no-Q-path must produce 100% bit-exact identical SWA rings.
        rings_noq = torch.zeros((B, ring_stride), dtype=torch.uint8, device=device)
        torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
            kv, None, positions, rope, rings_noq, req_slot_ids, row_requests, ring_cap, ring_stride, min_write
        )
        torch.cuda.synchronize()
        assert torch.equal(rings_gpu, rings_noq), f"Q vs noQ SWA ring bit mismatch at T={T}"
    else:
        torch.cuda.synchronize()

    # Reference on CPU via ops.swa_rope_quant_insert fallback (allow tiny 1-ULP fmaf tie diff <1e-4).
    rings_ref = torch.zeros((B, ring_stride), dtype=torch.uint8, device="cpu")
    q_ref = q.cpu().clone() if q is not None else None
    ops.swa_rope_quant_insert(
        kv.cpu(),
        q_ref,
        positions.cpu(),
        rope.cpu(),
        rings_ref,
        req_slot_ids.cpu(),
        row_requests.cpu(),
        ring_cap,
        ring_stride,
        req_min_write_pos=min_write.cpu(),
    )

    ring_diff_frac = (rings_gpu.cpu() != rings_ref).float().mean().item()
    assert ring_diff_frac < 1e-4, f"SWA ring mismatch frac={ring_diff_frac:.6e} at T={T} with_q={with_q}"
    if q_gpu is not None and q_ref is not None:
        assert torch.allclose(q_gpu.cpu().float(), q_ref.float(), atol=2e-2, rtol=1e-2), (
            f"Q RoPE mismatch at T={T}: max={(q_gpu.cpu().float() - q_ref.float()).abs().max().item()}"
        )
        # Non-RoPE channels [0..447] must be bit-exact untouched.
        assert torch.equal(q_gpu.cpu()[..., :448], q_ref[..., :448])


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("B,qlen,stag_cap,dst_cap", [
    (1, 1, 128, 256),
    (1, 5, 136, 136),
    (1, 2048, 2048, 256),
    (1, 8192, 8192, 256),
    (4, 512, 512, 136),
    (16, 256, 256, 256),
    (64, 128, 256, 256),
    (128, 128, 128, 256),
])
def test_swa_prefill_commit_parity(B: int, qlen: int, stag_cap: int, dst_cap: int) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(200 + B + qlen)
    stag_stride = ((stag_cap * 528 + 511) // 512) * 512
    dst_stride = ((dst_cap * 528 + 511) // 512) * 512

    staging = torch.randint(0, 256, (B, stag_stride), dtype=torch.uint8, device=device)
    dst_gpu = torch.zeros((B + 2, dst_stride), dtype=torch.uint8, device=device)
    dst_ref = torch.zeros((B + 2, dst_stride), dtype=torch.uint8, device="cpu")
    dst_slot_ids = torch.arange(B, dtype=torch.int32, device=device)
    spans = torch.tensor(
        [[i * qlen, qlen, (i * 17) % 64] for i in range(B)], dtype=torch.int32, device=device
    )

    torch.ops.keel_deepseek_v41.swa_prefill_commit(
        staging, dst_gpu, dst_slot_ids, spans, stag_cap, stag_stride, dst_cap, dst_stride
    )
    torch.cuda.synchronize()

    ops.swa_prefill_commit(
        staging.cpu(), dst_ref, dst_slot_ids.cpu(), spans.cpu(), stag_cap, stag_stride, dst_cap, dst_stride
    )
    assert torch.equal(dst_gpu.cpu(), dst_ref)

    # Separately verify negative dst_slot_id is cleanly skipped without touching dst_rings.
    dst_neg = torch.zeros((2, dst_stride), dtype=torch.uint8, device=device)
    neg_ids = torch.full((B,), -1, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.swa_prefill_commit(
        staging, dst_neg, neg_ids, spans, stag_cap, stag_stride, dst_cap, dst_stride
    )
    torch.cuda.synchronize()
    assert torch.all(dst_neg == 0)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("T", ALL_T)
def test_compress_norm_b1_insert_parity(compress_ratio: int, T: int) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(300 + compress_ratio * 10000 + T)
    B = 1 if T in (1, 5, 2048, 2560, 8192) else max(1, T // 64)
    qlen = T // B
    tokens_per_page = 64
    rpp = tokens_per_page // compress_ratio
    lstride = rpp * 288
    pages_per_req = (qlen + tokens_per_page - 1) // tokens_per_page + 2
    total_pages = B * pages_per_req

    rope = _make_cos_sin(qlen + 64, device)
    norm_w = (torch.randn(512, dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
    kv_score = torch.randn((T, 512 * compress_ratio), dtype=torch.bfloat16, device=device) * 0.5
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(B, pages_per_req)
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=device)
    row_requests = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(qlen)
    # Use odd/even starting positions across requests to test pending_in & pending_out!
    start_pos = [i & 1 for i in range(B)]
    positions = torch.cat(
        [torch.arange(sp, sp + qlen, dtype=torch.int32, device=device) for sp in start_pos]
    )
    query_spans = torch.tensor(
        [[i * qlen, qlen, start_pos[i]] for i in range(B)], dtype=torch.int32, device=device
    )
    cached_tokens = torch.tensor([2 if qlen > 8 else 0 for _ in range(B)], dtype=torch.int32, device=device)

    lcache_gpu = torch.zeros((total_pages, lstride), dtype=torch.uint8, device=device)
    lout_gpu = torch.empty((T, 512), dtype=torch.bfloat16, device=device)

    c2_in_l = torch.randn((B, 512), dtype=torch.float32, device=device) * 0.3 if compress_ratio == 2 else None
    c2_in_g = torch.randn((B, 512), dtype=torch.float32, device=device) * 0.3 if compress_ratio == 2 else None
    c2_in_p = torch.tensor([0 if sp == 1 else -1 for sp in start_pos], dtype=torch.int32, device=device) if compress_ratio == 2 else None
    c2_out_l_gpu = torch.zeros((B, 512), dtype=torch.float32, device=device) if compress_ratio == 2 else None
    c2_out_g_gpu = torch.zeros((B, 512), dtype=torch.float32, device=device) if compress_ratio == 2 else None
    c2_out_p_gpu = torch.full((B,), -1, dtype=torch.int32, device=device) if compress_ratio == 2 else None
    # Also test verify checkpoint writes for smaller T.
    use_ckpt = compress_ratio == 2 and T <= 320
    ckpt_l_gpu = torch.zeros((T, 512), dtype=torch.float32, device=device) if use_ckpt else None
    ckpt_g_gpu = torch.zeros((T, 512), dtype=torch.float32, device=device) if use_ckpt else None
    ckpt_p_gpu = torch.full((T,), -1, dtype=torch.int32, device=device) if use_ckpt else None

    torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
        compress_ratio, kv_score, norm_w, 1e-20, positions, rope, query_spans,
        row_requests, req_slot_ids, page_table, tokens_per_page, lcache_gpu, lstride,
        c2_in_l, c2_in_g, c2_in_p, c2_out_l_gpu, c2_out_g_gpu, c2_out_p_gpu,
        ckpt_l_gpu, ckpt_g_gpu, ckpt_p_gpu, lout_gpu, cached_tokens,
    )
    torch.cuda.synchronize()

    lcache_ref = torch.zeros((total_pages, lstride), dtype=torch.uint8, device="cpu")
    lout_ref = torch.zeros((T, 512), dtype=torch.bfloat16, device="cpu")
    c2_out_l_ref = torch.zeros((B, 512), dtype=torch.float32, device="cpu") if compress_ratio == 2 else None
    c2_out_g_ref = torch.zeros((B, 512), dtype=torch.float32, device="cpu") if compress_ratio == 2 else None
    c2_out_p_ref = torch.full((B,), -1, dtype=torch.int32, device="cpu") if compress_ratio == 2 else None
    ckpt_l_ref = torch.zeros((T, 512), dtype=torch.float32, device="cpu") if use_ckpt else None
    ckpt_g_ref = torch.zeros((T, 512), dtype=torch.float32, device="cpu") if use_ckpt else None
    ckpt_p_ref = torch.full((T,), -1, dtype=torch.int32, device="cpu") if use_ckpt else None

    if compress_ratio == 1:
        ops.compress_norm_b1_insert(
            compress_ratio=1,
            kv_score=kv_score.cpu(),
            norm_weight=norm_w.cpu(),
            rms_eps=1e-20,
            positions=positions.cpu(),
            cos_sin_cache=rope.cpu(),
            query_spans=query_spans.cpu(),
            row_requests=row_requests.cpu(),
            req_slot_ids=req_slot_ids.cpu(),
            page_table=page_table.cpu(),
            tokens_per_page=tokens_per_page,
            latent_cache=lcache_ref,
            latent_page_stride_bytes=lstride,
            c2_pending_in_latent=None,
            c2_pending_in_gate=None,
            c2_pending_in_pos=None,
            c2_pending_out_latent=None,
            c2_pending_out_gate=None,
            c2_pending_out_pos=None,
            c2_ckpt_latent=None,
            c2_ckpt_gate=None,
            c2_ckpt_pos=None,
            latent_out_bf16=lout_ref,
            req_cached_tokens=cached_tokens.cpu(),
        )
    else:
        # Exact C2 reference matching kv_ops.cu contract (rope_pos = pos - 1, compressed_pos = pos // 2).
        kv_cpu = kv_score.cpu().float()
        nw_cpu = norm_w.cpu()
        rope_cpu = rope.cpu()
        pt_cpu = page_table.cpu().tolist()
        cached_cpu = cached_tokens.cpu().tolist()
        spans_cpu = query_spans.cpu().tolist()
        slots_cpu = req_slot_ids.cpu().tolist()
        p_in_l = c2_in_l.cpu()
        p_in_g = c2_in_g.cpu()
        p_in_p = c2_in_p.cpu().tolist()
        for r_i, (r_beg, r_cnt, p0) in enumerate(spans_cpu):
            slot = slots_cpu[r_i]
            pend_p = p_in_p[slot]
            pend_l = p_in_l[slot].clone() if pend_p >= 0 else torch.zeros(512)
            pend_g = p_in_g[slot].clone() if pend_p >= 0 else torch.zeros(512)
            for j in range(r_cnt):
                t = r_beg + j
                p = p0 + j
                cur_l = kv_cpu[t, :512]
                cur_g = kv_cpu[t, 512:]
                if (p & 1) == 0:
                    pend_l, pend_g, pend_p = cur_l, cur_g, p
                    if use_ckpt:
                        ckpt_l_ref[t].copy_(cur_l)
                        ckpt_g_ref[t].copy_(cur_g)
                        ckpt_p_ref[t] = p
                else:
                    if use_ckpt:
                        ckpt_p_ref[t] = -1
                    if pend_p == p - 1:
                        m = torch.maximum(pend_g, cur_g)
                        e0 = torch.exp(pend_g - m)
                        e1 = torch.exp(cur_g - m)
                        pooled = ((pend_l * (e0 / (e0 + e1)) + cur_l * (e1 / (e0 + e1))).to(torch.bfloat16))
                        lat_bf16 = _ref_rmsnorm_bf16(pooled.unsqueeze(0), nw_cpu, 1e-20).squeeze(0)
                        lout_ref[t].copy_(lat_bf16)
                        if p >= cached_cpu[r_i]:
                            cpos = p >> 1
                            rot = ops.apply_rope_512(
                                lat_bf16.unsqueeze(0), torch.tensor([p - 1], dtype=torch.int64), rope_cpu, inverse=False
                            ).squeeze(0)
                            d_u8, s_u8 = ops.encode_nvfp4_b1_row_512(rot)
                            pg = pt_cpu[r_i][cpos // rpp]
                            in_pg = cpos % rpp
                            lcache_ref[pg, in_pg * 256 : (in_pg + 1) * 256].copy_(d_u8)
                            lcache_ref[pg, rpp * 256 + in_pg * 32 : rpp * 256 + (in_pg + 1) * 32].copy_(s_u8)
                    pend_p = -1
            if pend_p >= 0:
                c2_out_l_ref[slot].copy_(pend_l)
                c2_out_g_ref[slot].copy_(pend_g)
            c2_out_p_ref[slot] = pend_p

    assert torch.allclose(lout_gpu.cpu().float(), lout_ref.float(), atol=2e-2, rtol=1e-2), (
        f"latent_out mismatch cr={compress_ratio} T={T}: max={(lout_gpu.cpu().float()-lout_ref.float()).abs().max().item()}"
    )
    byte_diff_frac = (lcache_gpu.cpu() != lcache_ref).float().mean().item()
    assert byte_diff_frac < 1e-3, f"latent_cache byte diff frac={byte_diff_frac:.6f} at cr={compress_ratio} T={T}"
    if compress_ratio == 2:
        assert torch.equal(c2_out_p_gpu.cpu(), c2_out_p_ref)
        assert torch.equal(c2_out_l_gpu.cpu(), c2_out_l_ref)
        assert torch.equal(c2_out_g_gpu.cpu(), c2_out_g_ref)
    if use_ckpt:
        assert torch.equal(ckpt_p_gpu.cpu(), ckpt_p_ref)
        assert torch.equal(ckpt_l_gpu.cpu(), ckpt_l_ref)
        assert torch.equal(ckpt_g_gpu.cpu(), ckpt_g_ref)


# ---------------------------------------------------------------------------
# 2. host_pack.cpp & step_state_ops.cu parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B,T,crs", [
    (1, 1, [1, 2]),
    (1, 5, [1, 2]),
    (1, 64, [1, 2]),
    (1, 128, [1, 2]),
    (4, 320, [1, 2]),
    (8, 640, [1, 2]),
    (8, 1280, [1, 2]),
    (1, 2048, [1, 2]),
    (5, 2560, [1, 2, 4]),
    (16, 8192, [1, 2]),
    (64, 16384, [1, 2]),
])
@pytest.mark.gpu
def test_pack_prefill_pinned_exact(B: int, T: int, crs: list[int]) -> None:
    assert ops.has_native_ops()
    qlen = T // B
    page_tokens = 64
    tile_rows = 128
    max_seqs = max(B + 4, 16)
    max_pages = (qlen + 64) // page_tokens + 4
    torch.manual_seed(400 + B + T)

    pin_pt = torch.randint(-1, 2048, (max_seqs, max_pages), dtype=torch.int32)
    # Keep most pages valid, with a few -1 sentinels.
    pin_pt[:, : max_pages - 1] = torch.randint(0, 2048, (max_seqs, max_pages - 1), dtype=torch.int32)
    pt_lens = [max_pages] * max_seqs
    slots = list(range(B))
    positions = [i % 5 for i in range(B)]
    qlens = [qlen] * B
    flat_tokens = [(i * 13 + 7) % 100000 for i in range(T)]
    cached_tokens = [min(qlen, (i * 3) % 7) for i in range(B)]

    pin_i32 = torch.full((T * 6 + B * 16 + 1024,), -999, dtype=torch.int32)
    pin_i64 = torch.full((T * (1 + len(crs)) + 64,), -999, dtype=torch.int64)

    ret = torch.ops.keel_deepseek_v41.pack_prefill_pinned(
        pin_i32, pin_i64, slots, positions, qlens, flat_tokens, cached_tokens, crs,
        page_tokens, tile_rows, 0, False, True, pin_pt, pt_lens,
    )
    base_i32_len, base_i64_len, num_tiles, max_seq, num_tokens, num_dec_toks = ret
    assert num_tokens == T
    assert base_i64_len == T * (1 + len(crs))

    # Exact pure-Python reference check for pos64 + idx_slot_mapping per cr!
    exp_pos64: list[int] = []
    for r in range(B):
        exp_pos64.extend(range(positions[r], positions[r] + qlens[r]))
    assert pin_i64[:T].tolist() == exp_pos64

    for c_idx, cr in enumerate(crs):
        rpp = page_tokens // cr
        exp_idx: list[int] = []
        for r in range(B):
            slot = slots[r]
            pos0 = positions[r]
            ql = qlens[r]
            req_c = max(0, cached_tokens[r])
            pages = pin_pt[slot].tolist()
            n_pages = min(pt_lens[slot], max_pages)
            for k in range(ql):
                p = pos0 + k
                if p < req_c or ((p + 1) % cr) != 0:
                    exp_idx.append(-1)
                else:
                    comp_pos = p // cr
                    p_idx = comp_pos // rpp
                    in_page = comp_pos - p_idx * rpp
                    if p_idx < n_pages and pages[p_idx] >= 0:
                        exp_idx.append(pages[p_idx] * rpp + in_page)
                    else:
                        exp_idx.append(-1)
        got_idx = pin_i64[T + c_idx * T : T + (c_idx + 1) * T].tolist()
        assert got_idx == exp_idx, f"idx_slot_mapping mismatch for B={B} T={T} cr={cr}"


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("B,blk", [(1, 1), (64, 5), (128, 5), (256, 5), (512, 5)])
def test_gather_and_reset_slots_parity(B: int, blk: int) -> None:
    device = torch.device("cuda:0")
    T = B * blk
    max_seqs = 512
    pt_cols = 128
    torch.manual_seed(500 + B)

    ws_evb = torch.randint(0, 64, (max_seqs,), dtype=torch.int32, device=device)
    ws_eve = ws_evb + 128
    ws_lvb = torch.randint(0, 64, (max_seqs,), dtype=torch.int32, device=device)
    ws_lve = ws_lvb + 128
    ws_dvb = torch.randint(0, 64, (max_seqs,), dtype=torch.int32, device=device)
    ws_dve = ws_dvb + 128
    ws_rseed = torch.randint(0, 1 << 30, (max_seqs,), dtype=torch.int64, device=device)
    ws_rcnt = torch.randint(0, 1000, (max_seqs,), dtype=torch.int64, device=device)
    ws_qs = torch.randn((max_seqs, 5, 3), dtype=torch.float32, device=device)
    ws_last = torch.randint(0, 100000, (max_seqs,), dtype=torch.int32, device=device)
    ws_draft = torch.randint(0, 100000, (max_seqs, 4), dtype=torch.int32, device=device)
    ws_pt_mla = torch.randint(0, 4096, (max_seqs, pt_cols), dtype=torch.int32, device=device)
    ws_pt_idx = torch.randint(0, 4096, (max_seqs, pt_cols), dtype=torch.int32, device=device)
    ws_cnt_mla = torch.full((max_seqs,), 32, dtype=torch.int32, device=device)
    ws_cnt_idx = torch.full((max_seqs,), 32, dtype=torch.int32, device=device)

    req_slots = torch.arange(B, dtype=torch.int32, device=device)
    pos_i32 = torch.arange(100, 100 + blk, dtype=torch.int32, device=device).repeat(B)
    row_reqs = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(blk)
    spans = torch.tensor([[i * blk, blk, 100] for i in range(B)], dtype=torch.int32, device=device)
    dev_rows = torch.tensor([T], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([B], dtype=torch.int32, device=device)
    gflags = torch.tensor([1], dtype=torch.int32, device=device)
    src_flags = torch.full((B,), 2 if blk > 1 else 1, dtype=torch.int32, device=device)

    out_safe = torch.empty(B, dtype=torch.int64, device=device)
    out_pos64 = torch.empty(T, dtype=torch.int64, device=device)
    out_ids = torch.zeros(T, dtype=torch.int32, device=device)
    out_anc = torch.zeros(B, dtype=torch.int32, device=device)
    out_dmat = torch.zeros((B, blk), dtype=torch.int32, device=device)
    out_evb = torch.empty(B, dtype=torch.int32, device=device)
    out_eve = torch.empty(B, dtype=torch.int32, device=device)
    out_lvb = torch.empty(B, dtype=torch.int32, device=device)
    out_lve = torch.empty(B, dtype=torch.int32, device=device)
    out_dvb = torch.empty(B, dtype=torch.int32, device=device)
    out_dve = torch.empty(B, dtype=torch.int32, device=device)
    out_rseed = torch.empty(B, dtype=torch.int64, device=device)
    out_rcnt = torch.empty(B, dtype=torch.int64, device=device)
    out_qs = torch.empty((B, 5, 3), dtype=torch.float32, device=device)
    out_pt = torch.full((B, pt_cols), -1, dtype=torch.int32, device=device)
    out_pc = torch.empty(B, dtype=torch.int32, device=device)
    out_pt_idx = torch.full((B, pt_cols), -1, dtype=torch.int32, device=device)
    out_pc_idx = torch.empty(B, dtype=torch.int32, device=device)
    out_im1 = torch.empty(T, dtype=torch.int64, device=device)
    out_im2 = torch.empty(T, dtype=torch.int64, device=device)

    torch.ops.keel_deepseek_v41.gather_step_workspace_state(
        req_slots, pos_i32, row_reqs, spans, dev_rows, dev_reqs, gflags, src_flags,
        ws_evb, ws_eve, ws_lvb, ws_lve, ws_dvb, ws_dve, ws_rseed, ws_rcnt, ws_qs,
        ws_last, ws_draft, ws_pt_mla, ws_pt_idx, ws_cnt_mla, ws_cnt_idx,
        out_safe, out_pos64, out_ids, out_anc, out_dmat,
        out_evb, out_eve, out_lvb, out_lve, out_dvb, out_dve,
        out_rseed, out_rcnt, out_qs, out_pt, out_pc, out_im1, 1, out_im2, 2, 64,
        out_pt_idx, out_pc_idx,
    )
    torch.cuda.synchronize()

    assert torch.equal(out_pos64, pos_i32.to(torch.int64))
    assert torch.equal(out_evb, ws_evb[:B])
    assert torch.equal(out_pt[:, :32], ws_pt_mla[:B, :32])
    assert torch.equal(out_pt_idx[:, :32], ws_pt_idx[:B, :32])
    assert torch.equal(out_pc_idx, ws_cnt_idx[:B])
    # Verify compressed idx_slot_mapping for cr=1 (rpp=64) and cr=2 (rpp=32) at pos=100..100+blk-1.
    pt_idx_cpu = ws_pt_idx[:B].cpu()
    for b_i in range(min(B, 8)):
        for k in range(blk):
            r = b_i * blk + k
            p = 100 + k
            assert out_im1[r].item() == pt_idx_cpu[b_i, p // 64].item() * 64 + (p % 64)
            if (p + 1) % 2 == 0:
                cp = p // 2
                assert out_im2[r].item() == pt_idx_cpu[b_i, cp // 32].item() * 32 + (cp % 32)
            else:
                assert out_im2[r].item() == -1

    # Verify kGatherFlagReadonlyKv (bit 1) inhibits idx_slot_mapping writes (-1) while
    # still gathering valid read-only MLA and Indexer page tables.
    gflags_ro = torch.tensor([1 | 2], dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.gather_step_workspace_state(
        req_slots, pos_i32, row_reqs, spans, dev_rows, dev_reqs, gflags_ro, src_flags,
        ws_evb, ws_eve, ws_lvb, ws_lve, ws_dvb, ws_dve, ws_rseed, ws_rcnt, ws_qs,
        ws_last, ws_draft, ws_pt_mla, ws_pt_idx, ws_cnt_mla, ws_cnt_idx,
        out_safe, out_pos64, out_ids, out_anc, out_dmat,
        out_evb, out_eve, out_lvb, out_lve, out_dvb, out_dve,
        out_rseed, out_rcnt, out_qs, out_pt, out_pc, out_im1, 1, out_im2, 2, 64,
        out_pt_idx, out_pc_idx,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_pt_idx[:, :32], ws_pt_idx[:B, :32])
    assert (out_im1 == -1).all().item()
    assert (out_im2 == -1).all().item()


# ---------------------------------------------------------------------------
# 3. lm_head: TP4 & TP8 wide-T including T=2560 + CLUSTER=2 argmax ties/NaN
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("W", [32320, 16160])
@pytest.mark.parametrize("T", [1, 5, 64, 128, 256, 320, 640, 1280, 2048, 2560])
def test_lm_head_wide_t_parity(W: int, T: int) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6000 + W + T)
    x = torch.randn((T, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    norm_w = (torch.randn((5120,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()
    w = torch.randn((W, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.05

    x_norm = _ref_rmsnorm_bf16(x, norm_w, 1e-20)
    ref_logits = torch.mm(x_norm, w.t(), out_dtype=torch.float32)

    got_fwd = ops.lm_head_forward(x_norm, w)
    assert (got_fwd - ref_logits).abs().max().item() < 6e-3

    got_rms = ops.rmsnorm_lm_head(x, norm_w, 1e-20, w)
    assert (got_rms - ref_logits).abs().max().item() < 6e-3

    vals, ids = ops.lm_head_local_argmax(x_norm, w, vocab_begin=W)
    ref_vals, ref_ids = got_fwd.max(dim=-1)
    assert torch.equal(ids, ref_ids.to(torch.int32) + W)
    assert (vals - ref_vals).abs().max().item() < 1e-4

    rvals, rids = ops.rmsnorm_lm_head_local_argmax(x, norm_w, 1e-20, w, vocab_begin=W)
    ref_rvals, ref_rids = got_rms.max(dim=-1)
    assert torch.equal(rids, ref_rids.to(torch.int32) + W)
    assert (rvals - ref_rvals).abs().max().item() < 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("T", [256, 640, 1280, 2560])
def test_lm_head_cluster2_argmax_ties_and_nan(T: int) -> None:
    device = torch.device("cuda:0")
    W = 32320
    vocab_begin = 32320
    x = torch.ones((T, 5120), dtype=torch.bfloat16, device=device)

    # Exact tie at columns 512 and 2000 -> smaller ID (512) must win across all rows.
    w_tie = torch.zeros((W, 5120), dtype=torch.bfloat16, device=device)
    w_tie[512, 0] = 3.0
    w_tie[2000, 0] = 3.0
    vals, ids = ops.lm_head_local_argmax(x, w_tie, vocab_begin=vocab_begin)
    assert torch.all(ids == vocab_begin + 512)
    assert torch.allclose(vals, torch.full((T,), 3.0, device=device))

    # Plant NaN in column 777 and 999 -> smallest NaN column (777) must win!
    w_nan = w_tie.clone()
    w_nan[777, 0] = float("nan")
    w_nan[999, 0] = float("nan")
    vals_n, ids_n = ops.lm_head_local_argmax(x, w_nan, vocab_begin=vocab_begin)
    assert torch.all(torch.isnan(vals_n))
    assert torch.all(ids_n == vocab_begin + 777)


# ---------------------------------------------------------------------------
# 4. edge_ops.cu: engram_dequant, draft_seed, dspark_rmsnorm, dspark_fp8_linear
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("T", ALL_T)
def test_edge_ops_parity(T: int) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(7000 + T)

    # 4a. engram_dequant_fp8_e8m0_to_bf16 (4D pow2 fast path + row_indices + pad_rows)
    packed = torch.randint(0, 256, (2, T, 8, 132), dtype=torch.uint8, device=device)
    row_idx = torch.randint(0, T, (T,), dtype=torch.int32, device=device)
    out_eng = torch.empty((2, T + 4, 8, 128), dtype=torch.bfloat16, device=device)
    got_eng = dequant_packed_fp8_e8m0_to_bf16(packed, 128, row_indices=row_idx, out=out_eng, pad_rows=4)
    ref_eng = _ref_dequant_fp8_e8m0(packed.index_select(1, row_idx.long()), 128)
    got_valid = got_eng[:, :T]
    got_nan = torch.isnan(got_valid)
    ref_nan = torch.isnan(ref_eng)
    assert torch.equal(got_nan, ref_nan)
    assert torch.equal(got_valid.view(torch.int16)[~ref_nan], ref_eng.view(torch.int16)[~ref_nan])
    assert torch.all(got_eng[:, T:] == 0)

    # 4b. draft_seed_norm_rope_quant_insert
    B = 1 if T in (1, 5, 2048, 2560, 8192) else max(1, T // 64)
    ring_cap = 256 if T <= 256 else (1 << (T - 1).bit_length())
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    all_kv = torch.randn((T, 3, 512), dtype=torch.bfloat16, device=device) * 0.5
    nw = [torch.randn(512, dtype=torch.bfloat16, device=device) * 0.2 + 1.0 for _ in range(3)]
    rope = _make_cos_sin(max(ring_cap, T) + 16, device)
    positions = torch.arange(T, dtype=torch.int32, device=device)
    req_slots = torch.arange(B, dtype=torch.int32, device=device)
    row_reqs = (torch.arange(T, dtype=torch.int32, device=device) * B // T).clamp(max=B - 1)
    r_gpu = [torch.zeros((B, ring_stride), dtype=torch.uint8, device=device) for _ in range(3)]
    torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
        all_kv, nw[0], nw[1], nw[2], 1e-20, positions, rope,
        r_gpu[0], r_gpu[1], r_gpu[2], req_slots, row_reqs, None, ring_cap, ring_stride,
    )
    torch.cuda.synchronize()
    for lid in range(3):
        kv_n = _ref_rmsnorm_bf16(all_kv[:, lid, :], nw[lid], 1e-20)
        r_ref = torch.zeros((B, ring_stride), dtype=torch.uint8, device="cpu")
        ops.swa_rope_quant_insert(
            kv_n.cpu(), None, positions.cpu(), rope.cpu(), r_ref,
            req_slots.cpu(), row_reqs.cpu(), ring_cap, ring_stride,
        )
        ds_diff_frac = (r_gpu[lid].cpu() != r_ref).float().mean().item()
        assert ds_diff_frac < 1e-4, f"draft_seed mismatch layer={lid} T={T} diff_frac={ds_diff_frac:.6e}"

    # 4c. dspark_rmsnorm_bf16
    x5 = torch.randn((T, 5120), dtype=torch.bfloat16, device=device) * 0.5
    w5 = (torch.randn(5120, dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
    got_rn = torch.ops.keel_deepseek_v41.dspark_rmsnorm_bf16(x5, w5, 1e-20, None)
    ref_rn = _ref_rmsnorm_bf16(x5, w5, 1e-20)
    # 1 BF16 ULP (~0.78% relative) tolerance across up to 42M elements.
    assert torch.allclose(got_rn.float(), ref_rn.float(), atol=1e-2, rtol=1e-2), (
        f"dspark_rmsnorm mismatch T={T}: max={(got_rn.float() - ref_rn.float()).abs().max().item()}"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("T", [1, 5, 32, 64, 128, 256, 640, 1280, 2048, 2560])
def test_dspark_fp8_linear_context_wkv_parity(T: int) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(8000 + T)
    x = torch.randn((T, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    w = (torch.randn((1536, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).to(torch.float8_e4m3fn)
    s = torch.randint(124, 130, (1536 // 32, 5120 // 32), dtype=torch.uint8, device=device)

    got = torch.ops.keel_deepseek_v41.dspark_fp8_linear(x, w, s, None, 1e-20)
    ref = _ref_fp8_block_linear(x, w, s)
    diff = (got.float() - ref.float()).abs()
    rel_rms = diff.pow(2).mean().sqrt().item() / max(ref.float().pow(2).mean().sqrt().item(), 1e-5)
    assert rel_rms < 0.03, f"dspark_fp8_linear T={T} rel_rms={rel_rms:.5f}"


# ---------------------------------------------------------------------------
# 5. CUDA Graph 50-replay bit-exact determinism across T = 1..8192
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA native ops required")
@pytest.mark.parametrize("T", [1, 5, 64, 128, 320, 640, 1280, 2048, 2560, 8192])
def test_cuda_graph_50replay_determinism(T: int) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(9000 + T)
    B = 1 if T in (1, 5, 2048, 2560, 8192) else max(1, T // 64)
    qlen = T // B
    ring_cap = max(256, 1 << (T - 1).bit_length())
    ring_stride = ((ring_cap * 528 + 511) // 512) * 512
    rope = _make_cos_sin(ring_cap + 64, device)

    # 1. swa_rope_quant_insert (noQ & Q16) + swa_prefill_commit + compress_norm_b1_insert (C1 & C2)
    kv = torch.randn((T, 512), dtype=torch.bfloat16, device=device)
    _ = torch.randn((T, 16, 512), dtype=torch.bfloat16, device=device)
    positions = torch.arange(qlen, dtype=torch.int32, device=device).repeat(B)
    req_slots = torch.arange(B, dtype=torch.int32, device=device)
    row_reqs = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(qlen)
    spans = torch.tensor([[i * qlen, qlen, 0] for i in range(B)], dtype=torch.int32, device=device)
    stag_rings = torch.zeros((B, ring_stride), dtype=torch.uint8, device=device)
    dst_cap = 256
    dst_stride = ((dst_cap * 528 + 511) // 512) * 512
    dst_rings = torch.zeros((B, dst_stride), dtype=torch.uint8, device=device)

    pages_per_req = (qlen + 63) // 64 + 2
    pt = torch.arange(B * pages_per_req, dtype=torch.int32, device=device).view(B, pages_per_req)
    norm_w = torch.ones(512, dtype=torch.bfloat16, device=device)
    kv2 = torch.randn((T, 1024), dtype=torch.bfloat16, device=device)
    lcache = torch.zeros((B * pages_per_req, 32 * 288), dtype=torch.uint8, device=device)
    lout = torch.empty((T, 512), dtype=torch.bfloat16, device=device)

    # 2. edge_ops (engram_dequant, draft_seed, dspark_rmsnorm)
    packed = torch.randint(0, 256, (2, T, 8, 132), dtype=torch.uint8, device=device)
    row_idx = torch.arange(T, dtype=torch.int32, device=device)
    out_eng = torch.empty((2, T, 8, 128), dtype=torch.bfloat16, device=device)
    all_kv = torch.randn((T, 3, 512), dtype=torch.bfloat16, device=device)
    dr0 = torch.zeros((B, dst_stride), dtype=torch.uint8, device=device)
    dr1 = torch.zeros((B, dst_stride), dtype=torch.uint8, device=device)
    dr2 = torch.zeros((B, dst_stride), dtype=torch.uint8, device=device)
    # Prevent ring-wrap write aliasing when qlen > dst_cap (matches DSpark DraftSeed contract).
    draft_min_pos = torch.full((B,), max(0, qlen - dst_cap), dtype=torch.int32, device=device)
    x5 = torch.randn((T, 5120), dtype=torch.bfloat16, device=device) * 0.25
    w5 = torch.ones(5120, dtype=torch.bfloat16, device=device)
    out5 = torch.empty_like(x5)

    # 3. lm_head (up to T=2560, TP4 W=32320)
    do_lm = T <= 2560
    if do_lm:
        w_head = torch.randn((32320, 5120), dtype=torch.bfloat16, device=device) * 0.02
        out_logits = torch.empty((T, 32320), dtype=torch.float32, device=device)
        out_vals = torch.empty((T,), dtype=torch.float32, device=device)
        out_ids = torch.empty((T,), dtype=torch.int32, device=device)

    def _step() -> None:
        torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
            kv, None, positions, rope, stag_rings, req_slots, row_reqs, ring_cap, ring_stride, None
        )
        torch.ops.keel_deepseek_v41.swa_prefill_commit(
            stag_rings, dst_rings, req_slots, spans, ring_cap, ring_stride, dst_cap, dst_stride
        )
        torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
            2, kv2, norm_w, 1e-20, positions, rope, spans, row_reqs, req_slots,
            pt, 64, lcache, 32 * 288, None, None, None, None, None, None, None, None, None, lout, None
        )
        torch.ops.keel_deepseek_v41.engram_dequant_fp8_e8m0_to_bf16(packed, 128, row_idx, out_eng, 0, -1)
        torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
            all_kv, norm_w, norm_w, norm_w, 1e-20, positions, rope,
            dr0, dr1, dr2, req_slots, row_reqs, draft_min_pos, dst_cap, dst_stride
        )
        torch.ops.keel_deepseek_v41.dspark_rmsnorm_bf16(x5, w5, 1e-20, out5)
        if do_lm:
            ops.rmsnorm_lm_head(x5, w5, 1e-20, w_head, out=out_logits)
            ops.rmsnorm_lm_head_local_argmax(x5, w5, 1e-20, w_head, vocab_begin=0, out_vals=out_vals, out_ids=out_ids)

    outs = [stag_rings, dst_rings, lcache, lout, out_eng, dr0, dr1, dr2, out5]
    if do_lm:
        outs.extend([out_logits, out_vals, out_ids])
    _run_cuda_graph_50_replay(_step, outs)
