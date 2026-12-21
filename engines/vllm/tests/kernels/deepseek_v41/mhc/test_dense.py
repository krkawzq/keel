# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Medium-T (T=80..480) & Prefill Dense AttnProj + mHC tests.

Covers:
1. Single-GPU AttnProj numerical & PDL-chain parity across all tile &
   epilogue dispatch regimes (T=1..4096):
   - Fused Q+KV DualRMSNorm (1 tok/CTA for T<=512, 4 tok/CTA for T>512) in both
     attn_k5_small_t, mhc_attn_k5_from_fp8, and attn_dual_rmsnorm_split.
   - K5 WS tile dispatch (64x64sk <=64, 64x64 <=256, 128x64 <=512, 128x128 >=1024).
   - WQB_rope PDL activation quant + tile dispatch (64x128_2w <=128 & 257..384,
     64x256 129..256, 128x128 >384).
   - WO_AB L2-hot static staging (T<=512) + WO_A (64x128_1w <=64, 128x128 >=640)
     + WO_B (128x64 <=128, 64x64 129..192, 128x128 193..384 & >=2048).
   - Back-to-back CUDA Graph PDL chain (K5 -> WQB_rope -> WO_AB) parity.
2. Multi-GPU TP4 mHC bit-exact & cross-rank parity across all regimes:
   - Extended Oneshot (T=80, 96, 112 with 16-SM headroom)
   - Fused P2P ch4 (T=113, 128, 160, 192 on Attn->FFN)
   - 2-kernel Exchange with raised soft_cap=256 (T=240..384, 512..2048)
   - Fused P2P ch2 Lb2 (T=384..496)
   - Zero-dead-loop interleaved streaming-FP8 dbuf (T=2048, 4096)
3. 60-replay TP4 CUDA Graph zero-deadlock stress test across regimes
   (T=80, 96, 112, 160, 240, 320, 480, 1280, 4096) with concurrent side-stream load.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port

pytestmark = pytest.mark.gpu

H = 5120
STREAMS = 4
NUM_BLOCKS = H // 128


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _ref_fp8_quant_128(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, D = x_bf16.shape
    t_al = _align128(T)
    x_f32 = x_bf16.to(torch.float32).view(T, D // 128, 128)
    amax = x_f32.abs().amax(dim=-1)
    scale = torch.clamp(amax, min=1e-10) * (1.0 / 448.0)
    inv_scale = 1.0 / scale
    q = (x_f32 * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8).reshape(T, D)
    scale_t = torch.zeros((D // 128, t_al), dtype=torch.int32, device=x_bf16.device)
    scale_t[:, :T] = scale.transpose(0, 1).contiguous().view(torch.int32)
    return q.contiguous(), scale_t


def _dequant_prealigned_k128(w_fp8: torch.Tensor, sc_k128: torch.Tensor) -> torch.Tensor:
    """Dequantize [N, K] E4M3 with prealigned transposed [K/128, N/32] FP32 scales."""
    N, K = w_fp8.shape
    w_f32 = w_fp8.to(torch.float32).view(N // 32, 32, K // 128, 128)
    sc = sc_k128.transpose(0, 1).view(N // 32, 1, K // 128, 1)
    return (w_f32 * sc).reshape(N, K)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * rrms) * w.to(torch.float32)).to(torch.bfloat16)


def _ref_rope_interleaved(q: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, head_dim: int, nope_dim: int) -> torch.Tensor:
    T, N = q.shape
    n_heads = N // head_dim
    rope_dim = head_dim - nope_dim
    half = rope_dim // 2
    qh = q.view(T, n_heads, head_dim).clone()
    qr = qh[:, :, nope_dim:].to(torch.float32)
    cs = cos_sin[pos.to(torch.long)]  # [T, rope_dim]
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    ev = qr[..., 0::2]
    od = qr[..., 1::2]
    out_r = torch.empty_like(qr)
    out_r[..., 0::2] = ev * cos - od * sin
    out_r[..., 1::2] = od * cos + ev * sin
    qh[:, :, nope_dim:] = out_r.to(torch.bfloat16)
    return qh.view(T, N)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dual_rmsnorm_split_parity() -> None:
    from vllm.keel.models.deepseek_v41 import ops

    if not ops.has_native_ops():
        pytest.skip("native ops not built")
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1301)

    qw = (torch.randn((1280,), device=dev, generator=g) * 0.2 + 1.0).to(torch.bfloat16)
    kvw = (torch.randn((512,), device=dev, generator=g) * 0.2 + 1.0).to(torch.bfloat16)

    for T in (1, 5, 64, 65, 80, 128, 160, 240, 320, 480, 512, 513, 1024, 2048):
        x = (torch.randn((T, 1792), device=dev, generator=g) * 0.5).to(torch.bfloat16)
        qr, kv = kops.attn_dual_rmsnorm_split(x, qw, kvw, 1e-6)
        ref_qr = _ref_rmsnorm(x[:, :1280], qw, 1e-6)
        ref_kv = _ref_rmsnorm(x[:, 1280:], kvw, 1e-6)
        torch.testing.assert_close(qr, ref_qr, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kv, ref_kv, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_attn_proj_all_regimes_and_pdl_chain() -> None:
    from vllm.keel.models.deepseek_v41 import ops

    if not ops.has_native_ops():
        pytest.skip("native ops not built")
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1302)

    def _make_prealigned(N: int, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_fp8 = (torch.randn((N, K), device=dev, generator=g) * 0.25).to(torch.bfloat16).to(torch.float8_e4m3fn)
        sc = torch.rand((K // 128, N // 32), device=dev, generator=g) * 0.04 + 0.01
        w_f32 = _dequant_prealigned_k128(w_fp8, sc)
        return w_fp8.contiguous(), sc.contiguous(), w_f32

    w_k5, sc_k5, wf_k5 = _make_prealigned(1792, 5120)
    qw = (torch.randn((1280,), device=dev, generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    kvw = (torch.randn((512,), device=dev, generator=g) * 0.1 + 1.0).to(torch.bfloat16)

    w_wqb, sc_wqb, wf_wqb = _make_prealigned(8192, 1280)
    cos_sin = torch.randn((4096, 64), device=dev, generator=g, dtype=torch.float32)

    w_woa_2d, sc_woa, wf_woa = _make_prealigned(2048, 4096)
    w_woa = w_woa_2d.view(2, 1024, 4096).contiguous()
    w_wob, sc_wob, wf_wob = _make_prealigned(5120, 2048)

    test_ts = [40, 64, 80, 128, 160, 192, 240, 256, 320, 384, 480, 512, 640, 1024, 2048]
    for T in test_ts:
        x = (torch.randn((T, 5120), device=dev, generator=g) * 0.25).to(torch.bfloat16)
        pos = torch.arange(T, device=dev, dtype=torch.int32)

        # 1. K5 BF16 vs K5 from FP8 (bit-exact!) and vs FP32 reference
        qr_bf16, kv_bf16 = kops.attn_k5_small_t(x, w_k5, sc_k5, qw, kvw, 1e-6, True)
        x_fp8, x_sc = _ref_fp8_quant_128(x)
        qr_fp8, kv_fp8 = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, w_k5, sc_k5, qw, kvw, 1e-6)
        assert torch.equal(qr_bf16, qr_fp8), f"K5 qr mismatch BF16 vs FP8 at T={T}"
        assert torch.equal(kv_bf16, kv_fp8), f"K5 kv mismatch BF16 vs FP8 at T={T}"

        k5_ref_raw = (x.to(torch.float32) @ wf_k5.t()).to(torch.bfloat16)
        ref_qr = _ref_rmsnorm(k5_ref_raw[:, :1280], qw, 1e-6)
        ref_kv = _ref_rmsnorm(k5_ref_raw[:, 1280:], kvw, 1e-6)
        cos_q = torch.nn.functional.cosine_similarity(qr_fp8.float().flatten(), ref_qr.float().flatten(), dim=0).item()
        cos_kv = torch.nn.functional.cosine_similarity(kv_fp8.float().flatten(), ref_kv.float().flatten(), dim=0).item()
        assert cos_q > 0.999, f"K5 qr cosine={cos_q} at T={T}"
        assert cos_kv > 0.999, f"K5 kv cosine={cos_kv} at T={T}"

        # 2. WQB_rope vs FP32 reference
        q_out = kops.attn_wqb_rope(qr_fp8, w_wqb, sc_wqb, pos, cos_sin, 512, 448, True)
        q_ref = _ref_rope_interleaved((qr_fp8.float() @ wf_wqb.t()).to(torch.bfloat16), pos, cos_sin, 512, 448)
        cos_wqb = torch.nn.functional.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0).item()
        assert cos_wqb > 0.999, f"WQB_rope cosine={cos_wqb} at T={T}"

        # 3. WO_AB vs FP32 reference
        attn_in = (torch.randn((T, 2, 4096), device=dev, generator=g) * 0.25).to(torch.bfloat16)
        wo_out = kops.attn_wo_ab_small_t(attn_in, w_woa, sc_woa, w_wob, sc_wob, False, True)
        z0 = attn_in[:, 0, :].float() @ wf_woa[:1024].t()
        z1 = attn_in[:, 1, :].float() @ wf_woa[1024:].t()
        wo_ref = (torch.cat([z0, z1], dim=-1) @ wf_wob.t()).to(torch.bfloat16)
        cos_wo = torch.nn.functional.cosine_similarity(wo_out.float().flatten(), wo_ref.float().flatten(), dim=0).item()
        assert cos_wo > 0.998, f"WO_AB cosine={cos_wo} at T={T}"

    # 4. Back-to-back CUDA Graph PDL chain check across key medium-T sizes
    for T in (80, 160, 240, 320, 480, 640):
        x = (torch.randn((T, 5120), device=dev, generator=g) * 0.25).to(torch.bfloat16)
        attn_in = (torch.randn((T, 2, 4096), device=dev, generator=g) * 0.25).to(torch.bfloat16)
        pos = torch.arange(T, device=dev, dtype=torch.int32)

        def _chain() -> tuple[torch.Tensor, torch.Tensor]:
            qr, _ = kops.attn_k5_small_t(x, w_k5, sc_k5, qw, kvw, 1e-6, True)
            q = kops.attn_wqb_rope(qr, w_wqb, sc_wqb, pos, cos_sin, 512, 448, True)
            wo = kops.attn_wo_ab_small_t(attn_in, w_woa, sc_woa, w_wob, sc_wob, False, True)
            return q, wo

        eager_q, eager_wo = _chain()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_q, cg_wo = _chain()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_q, eager_q), f"CG PDL chain q mismatch at T={T}"
        assert torch.equal(cg_wo, eager_wo), f"CG PDL chain wo mismatch at T={T}"


def _make_comm(kops, rank: int, world: int, cap: int) -> int:
    kops.mhc_prepare()
    h = int(kops.mhc_comm_create(rank, world, cap, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(h, kind)
            blobs = [None] * world
            dist.all_gather_object(blobs, blob.numpy().tobytes())
            merged = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
            if int(kops.mhc_comm_import_blobs(h, kind, merged)) == 0:
                break
    dist.barrier()
    return h


def _tp4_parity_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank
    )
    try:
        from vllm.keel.models.deepseek_v41 import ops

        assert ops.has_native_ops()
        kops = torch.ops.keel_deepseek_v41
        # Every regime boundary:
        # Oneshot (5, 40, 64, 80, 96, 112), ch4 (113, 128, 160, 192),
        # 2-kern (240, 320, 512, 640, 1024, 1280), ch2 Lb2 (384, 480, 496),
        # dbuf (2048, 4096)
        ts_list = [5, 40, 64, 80, 96, 112, 113, 128, 160, 192, 240, 320, 384, 480, 496, 512, 640, 1024, 1280, 2048, 4096]
        max_t = max(ts_list)
        h = _make_comm(kops, rank, world, max_t)

        g_shared = torch.Generator(device=dev).manual_seed(1310)
        g_rank = torch.Generator(device=dev).manual_seed(1320 + rank)

        res_full = (torch.randn((max_t, STREAMS, H), device=dev, generator=g_shared) * 0.2).to(torch.bfloat16)
        pm_full = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g_shared), dim=-1)
        rm_full = torch.softmax(torch.randn((max_t, STREAMS, STREAMS), device=dev, generator=g_shared), dim=-1)
        pr_full = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g_shared), dim=-1)
        hc_fn = torch.randn((24, STREAMS * H), device=dev, generator=g_shared) * 0.02
        hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
        nw = (torch.randn((H,), device=dev, generator=g_shared) * 0.2 + 1.0).to(torch.bfloat16)
        x_full = (torch.randn((max_t, H), device=dev, generator=g_rank) * 0.2).to(torch.bfloat16)

        for T in ts_list:
            t_al = _align128(T)
            res_in = res_full[:T]
            pm, rm, pr = pm_full[:T], rm_full[:T], pr_full[:T]
            x_in = x_full[:T]

            # 1. Attn->FFN junction (BF16 + FP8 epilogue + cross-rank bitwise identity)
            ref_res, _, _, ref_norm, _, _ = kops.mhc_junction_tp_step(
                h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, defer_mixes=False,
            )
            kops.mhc_sync_mixes()
            ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)

            fp8_out = torch.full((T, H), 0xAB, dtype=torch.uint8, device=dev)
            sc_out = torch.full((NUM_BLOCKS, t_al), -7, dtype=torch.int32, device=dev)
            sentinel = torch.full((T, H), 2.5, dtype=torch.bfloat16, device=dev)
            out_res, _, _, _, _, _ = kops.mhc_junction_tp_step(
                h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, defer_mixes=False,
                normed_out=sentinel, fp8_out=fp8_out, fp8_scale_out=sc_out, skip_bf16_normed=True,
            )
            kops.mhc_sync_mixes()
            assert torch.equal(out_res, ref_res), f"Attn->FFN residual mismatch T={T}"
            assert torch.equal(fp8_out, ref_fp8), f"Attn->FFN fp8 mismatch T={T}"
            assert torch.equal(sc_out, ref_sc), f"Attn->FFN scale mismatch T={T}"
            assert torch.all(sentinel == 2.5), f"Attn->FFN skip_bf16 overwrote normed_out T={T}"

            if T in (80, 112, 128, 160, 192, 480, 1280, 4096):
                gathered = [None] * world
                dist.all_gather_object(gathered, fp8_out.cpu())
                for r in range(1, world):
                    assert torch.equal(gathered[0], gathered[r]), f"Attn->FFN rank {r} diverged T={T}"

            # 2. FFN->Attn combine (K=6, masked -1 slot with NaN payload + FP8 epilogue)
            K = 6
            slots = (torch.randn((T * K, H), device=dev, generator=g_rank) * 0.1).contiguous()
            topk = torch.randint(0, 384, (T, K), dtype=torch.int32, device=dev, generator=g_shared)
            topk[0, 0] = -1
            slots[0].fill_(float("nan"))
            topk[T - 1, K - 1] = -1
            slots[(T - 1) * K + (K - 1)].fill_(float("nan"))
            shared = (torch.randn((T, H), device=dev, generator=g_rank) * 0.1).to(torch.bfloat16)

            cref_res, _, _, cref_norm, _, _ = kops.mhc_junction_tp_step_combine(
                h, slots, topk, shared, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, defer_mixes=False,
            )
            kops.mhc_sync_mixes()
            cref_fp8, cref_sc = _ref_fp8_quant_128(cref_norm)

            cfp8 = torch.full((T, H), 0xCD, dtype=torch.uint8, device=dev)
            csc = torch.full((NUM_BLOCKS, t_al), -9, dtype=torch.int32, device=dev)
            csentinel = torch.full((T, H), -1.75, dtype=torch.bfloat16, device=dev)
            cout_res, _, _, _, _, _ = kops.mhc_junction_tp_step_combine(
                h, slots, topk, shared, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, defer_mixes=False,
                normed_out=csentinel, fp8_out=cfp8, fp8_scale_out=csc, skip_bf16_normed=True,
            )
            kops.mhc_sync_mixes()
            assert torch.equal(cout_res, cref_res), f"FFN->Attn residual mismatch T={T}"
            assert torch.equal(cfp8, cref_fp8), f"FFN->Attn fp8 mismatch T={T}"
            assert torch.equal(csc, cref_sc), f"FFN->Attn scale mismatch T={T}"
            assert torch.all(csentinel == -1.75), f"FFN->Attn skip_bf16 overwrote normed_out T={T}"

            if T in (80, 112, 160, 384, 480, 1024, 1280, 4096):
                gathered = [None] * world
                dist.all_gather_object(gathered, cfp8.cpu())
                for r in range(1, world):
                    assert torch.equal(gathered[0], gathered[r]), f"FFN->Attn rank {r} diverged T={T}"

        # 3. 60-replay CUDA Graph zero-deadlock stress test with concurrent side-stream GEMM load
        side_stream = torch.cuda.Stream(device=dev)
        a_gemm = torch.randn((512, 2048), dtype=torch.bfloat16, device=dev)
        b_gemm = torch.randn((2048, 512), dtype=torch.bfloat16, device=dev)
        for T in (80, 96, 112, 160, 240, 320, 480, 1280, 4096):
            t_al = _align128(T)
            res_in = res_full[:T]
            pm, rm, pr = pm_full[:T], rm_full[:T], pr_full[:T]
            x_in = x_full[:T]
            slots = (torch.randn((T * 6, H), device=dev, generator=g_rank) * 0.1).contiguous()
            topk = torch.randint(0, 384, (T, 6), dtype=torch.int32, device=dev, generator=g_shared)
            shared = (torch.randn((T, H), device=dev, generator=g_rank) * 0.1).to(torch.bfloat16)

            res_buf = torch.empty_like(res_in)
            norm_buf = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            pm_buf = torch.empty_like(pm)
            rm_buf = torch.empty_like(rm)
            pr_buf = torch.empty_like(pr)
            fp8_buf = torch.empty((T, H), dtype=torch.uint8, device=dev)
            sc_buf = torch.empty((NUM_BLOCKS, t_al), dtype=torch.int32, device=dev)

            def _step():
                kops.mhc_junction_tp_step(
                    h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    split_mixes=True, defer_mixes=True,
                    residual_out=res_buf, normed_out=norm_buf,
                    post_mix_out=pm_buf, res_mix_out=rm_buf, next_pre_mix_out=pr_buf,
                )
                kops.mhc_launch_deferred_mixes()
                kops.mhc_junction_tp_step_combine(
                    h, slots, topk, shared, res_buf, pm_buf, rm_buf, pr_buf,
                    hc_fn, hc_sc, hc_bs, nw,
                    split_mixes=True, defer_mixes=True,
                    fp8_out=fp8_buf, fp8_scale_out=sc_buf, skip_bf16_normed=True,
                )
                kops.mhc_launch_deferred_mixes()
                kops.mhc_sync_mixes()

            _step()
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _step()
            torch.cuda.synchronize()
            dist.barrier()
            for _ in range(60):
                with torch.cuda.stream(side_stream):
                    _ = a_gemm @ b_gemm
                g.replay()
            torch.cuda.synchronize()
            dist.barrier()

        kops.mhc_comm_close(h)
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required")
def test_tp4_mhc_parity_and_cg_stress() -> None:
    port = free_port()
    mp.spawn(_tp4_parity_worker, args=(4, port), nprocs=4, join=True)
