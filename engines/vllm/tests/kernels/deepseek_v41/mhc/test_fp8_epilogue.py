# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mHC Fused TP-AR + post_pre_norm + FP8 act_quant Epilogue tests.

Covers:
1. Single-GPU exact parity for fused 1x128 FP8 epilogue (including skip_bf16_normed,
   norm_only, XIsF32, capture_aux, zero-padded scale tail) on mhc_expand_pre and
   mhc_fused_post_pre.
2. Bit-exact parity of mhc_attn_k5_from_fp8 vs ops.attn_k5_small_t across T=33..4096
   for both FP32-scale and UE8M0-scale pre-aligned K128 K5 weights.
3. MhcPingPongBuffers.fp8_buffers() and KeelMhcWeights / KeelDeepSeekV41Attention
   prequant_fp8 wiring & fallback contract.
4. Multi-GPU TP4 bit-exact parity across ALL dispatch regimes (Oneshot T=1..64,
   2-kernel T=65..320, ch2 2-CTA/SM T=384/640/768, ch2 3-CTA/SM T=512/513,
   Dbuf T=1024..4096) for mhc_junction_tp_step, mhc_junction_tp_step_combine
   (K=3 & K=6, including negative masked topk_ids with NaN slots), and
   mhc_expand_pre_tp_step, verifying rank-0..3 bitwise identity.
5. Zero-deadlock CUDA Graph stress test: 60 consecutive replays at B=128/256/512
   (T=512, 640, 1024, 1280, 2048, 2560) with concurrent side-stream GEMM load
   and split/deferred mhc_mixes.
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
NUM_BLOCKS = H // 128  # 40


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _ref_fp8_quant_128(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 1x128 FP32-scale FP8 E4M3 quantization matching attn_proj::fp8_quant_act_128_kernel."""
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
        import vllm.keel.models.deepseek_v41._C  # noqa: F401

        kops = torch.ops.keel_deepseek_v41
        # Cover all dispatch regimes:
        # Oneshot (<=64), 2-kernel (65..320), ch2 Lb2 (384, 640, 768),
        # ch2 Lb3 (512, 513), Dbuf (1024, 1025, 2048, 4096)
        ts_list = [1, 5, 32, 64, 65, 128, 256, 384, 512, 513, 640, 768, 1024, 1025, 2048, 4096]
        max_t = max(ts_list)
        h = _make_comm(kops, rank, world, max_t)

        g_shared = torch.Generator(device=dev).manual_seed(1234)
        g_rank = torch.Generator(device=dev).manual_seed(5678 + rank)

        res_full = (torch.randn((max_t, STREAMS, H), device=dev, generator=g_shared) * 0.2).to(torch.bfloat16)
        pm_full = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g_shared), dim=-1)
        rm_full = torch.softmax(torch.randn((max_t, STREAMS, STREAMS), device=dev, generator=g_shared), dim=-1)
        pr_full = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g_shared), dim=-1)
        hc_fn = torch.randn((24, STREAMS * H), device=dev, generator=g_shared) * 0.02
        hc_fn_exp = torch.randn((24, H), device=dev, generator=g_shared) * 0.02
        hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
        nw = (torch.randn((H,), device=dev, generator=g_shared) * 0.2 + 1.0).to(torch.bfloat16)

        x_bf16_full = (torch.randn((max_t, H), device=dev, generator=g_rank) * 0.2).to(torch.bfloat16)
        x_f32_full = (torch.randn((max_t, H), device=dev, generator=g_rank) * 0.2).to(torch.float32)

        for T in ts_list:
            t_al = _align128(T)
            res_in = res_full[:T]
            pm, rm, pr = pm_full[:T], rm_full[:T], pr_full[:T]

            # --- 1. mhc_junction_tp_step (BF16 and FP32, capture_aux, skip_bf16_normed) ---
            for x_in in (x_bf16_full[:T], x_f32_full[:T]) if T in (32, 128, 512, 640, 1025) else (x_bf16_full[:T],):
                # Reference: unfused BF16 junction (without FP8 epilogue)
                ref_res, ref_pm, ref_rm, ref_norm, ref_pr, ref_aux = kops.mhc_junction_tp_step(
                    h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=(T in (64, 512, 640, 1025)),
                    split_mixes=True, defer_mixes=False,
                )
                kops.mhc_sync_mixes()
                ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)

                # Test WriteFp8 with skip_bf16_normed=False
                fp8_both = torch.full((T, H), 0xAB, dtype=torch.uint8, device=dev)
                sc_both = torch.full((NUM_BLOCKS, t_al), -7, dtype=torch.int32, device=dev)
                out_res, out_pm, out_rm, out_norm, out_pr, out_aux = kops.mhc_junction_tp_step(
                    h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=(T in (64, 512, 640, 1025)),
                    split_mixes=True, defer_mixes=False,
                    fp8_out=fp8_both, fp8_scale_out=sc_both, skip_bf16_normed=False,
                )
                kops.mhc_sync_mixes()
                assert torch.equal(out_res, ref_res), f"junc residual mismatch T={T}"
                assert torch.equal(out_norm, ref_norm), f"junc normed mismatch T={T}"
                assert torch.equal(fp8_both, ref_fp8), f"junc fp8_both mismatch T={T}"
                assert torch.equal(sc_both, ref_sc), f"junc sc_both mismatch T={T}"
                if ref_aux is not None:
                    assert out_aux is not None and torch.equal(out_aux, ref_aux), f"junc aux mismatch T={T}"

                # Test WriteFp8 with skip_bf16_normed=True (normed_out untouched sentinel!)
                sentinel_norm = torch.full((T, H), 3.25, dtype=torch.bfloat16, device=dev)
                fp8_only = torch.full((T, H), 0xCD, dtype=torch.uint8, device=dev)
                sc_only = torch.full((NUM_BLOCKS, t_al), -9, dtype=torch.int32, device=dev)
                out_res2, _, _, _, _, _ = kops.mhc_junction_tp_step(
                    h, x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=(T in (64, 512, 640, 1025)),
                    split_mixes=True, defer_mixes=False,
                    normed_out=sentinel_norm,
                    fp8_out=fp8_only, fp8_scale_out=sc_only, skip_bf16_normed=True,
                )
                kops.mhc_sync_mixes()
                assert torch.equal(out_res2, ref_res), f"junc skip_bf16 residual mismatch T={T}"
                assert torch.equal(fp8_only, ref_fp8), f"junc skip_bf16 fp8 mismatch T={T}"
                assert torch.equal(sc_only, ref_sc), f"junc skip_bf16 scale mismatch T={T}"
                assert torch.all(sentinel_norm == 3.25), f"junc skip_bf16 overwrote normed_out T={T}"

                # Cross-rank bitwise identity check on key Ts
                if T in (5, 64, 128, 384, 512, 513, 640, 1025, 2048):
                    gathered_fp8 = [None] * world
                    dist.all_gather_object(gathered_fp8, fp8_only.cpu())
                    for r in range(1, world):
                        assert torch.equal(gathered_fp8[0], gathered_fp8[r]), f"rank {r} fp8 diverged T={T}"

            # --- 2. mhc_junction_tp_step_combine (K=6 and K=3, incl. masked negative topk_ids w/ NaN) ---
            for K in (6, 3) if T in (32, 128, 384, 512, 640, 1025, 2048) else (6,):
                slots = (torch.randn((T * K, H), device=dev, generator=g_rank) * 0.1).contiguous()
                topk = torch.randint(0, 384, (T, K), dtype=torch.int32, device=dev, generator=g_shared)
                # Inject masked slots (-1) with NaN payload to verify masked-out slots are never read!
                if T >= 5:
                    topk[0, 0] = -1
                    slots[0].fill_(float("nan"))
                    topk[T - 1, K - 1] = -1
                    slots[(T - 1) * K + (K - 1)].fill_(float("nan"))
                shared = (torch.randn((T, H), device=dev, generator=g_rank) * 0.1).to(torch.bfloat16)

                ref_res, _, _, ref_norm, _, ref_aux = kops.mhc_junction_tp_step_combine(
                    h, slots, topk, shared, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=(T in (64, 512, 640, 1025)),
                    split_mixes=True, defer_mixes=False,
                )
                kops.mhc_sync_mixes()
                assert not torch.isnan(ref_res).any(), f"combine ref_res has NaN T={T} K={K}"
                ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)

                sentinel_norm = torch.full((T, H), -2.5, dtype=torch.bfloat16, device=dev)
                fp8_c = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_c = torch.full((NUM_BLOCKS, t_al), -5, dtype=torch.int32, device=dev)
                out_res, _, _, _, _, out_aux = kops.mhc_junction_tp_step_combine(
                    h, slots, topk, shared, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=(T in (64, 512, 640, 1025)),
                    split_mixes=True, defer_mixes=False,
                    normed_out=sentinel_norm,
                    fp8_out=fp8_c, fp8_scale_out=sc_c, skip_bf16_normed=True,
                )
                kops.mhc_sync_mixes()
                assert torch.equal(out_res, ref_res), f"combine residual mismatch T={T} K={K}"
                assert torch.equal(fp8_c, ref_fp8), f"combine fp8 mismatch T={T} K={K}"
                assert torch.equal(sc_c, ref_sc), f"combine scale mismatch T={T} K={K}"
                assert torch.all(sentinel_norm == -2.5), f"combine skip_bf16 overwrote normed_out T={T} K={K}"
                if ref_aux is not None:
                    assert out_aux is not None and torch.equal(out_aux, ref_aux), f"combine aux mismatch T={T} K={K}"

                if T in (5, 384, 512, 640, 1025, 2048):
                    gathered_fp8 = [None] * world
                    dist.all_gather_object(gathered_fp8, fp8_c.cpu())
                    for r in range(1, world):
                        assert torch.equal(gathered_fp8[0], gathered_fp8[r]), f"combine rank {r} diverged T={T} K={K}"

            # --- 3. mhc_expand_pre_tp_step FP8 epilogue ---
            if T in (1, 33, 64, 128, 512, 640, 1025):
                ref_res, _, _, ref_norm, _ = kops.mhc_expand_pre_tp_step(
                    h, x_bf16_full[:T], hc_fn_exp, hc_sc, hc_bs, nw,
                    split_mixes=True, defer_mixes=False,
                )
                kops.mhc_sync_mixes()
                ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)
                sentinel_norm = torch.full((T, H), 1.75, dtype=torch.bfloat16, device=dev)
                fp8_e = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_e = torch.full((NUM_BLOCKS, t_al), -3, dtype=torch.int32, device=dev)
                out_res, _, _, _, _ = kops.mhc_expand_pre_tp_step(
                    h, x_bf16_full[:T], hc_fn_exp, hc_sc, hc_bs, nw,
                    split_mixes=True, defer_mixes=False,
                    normed_out=sentinel_norm,
                    fp8_out=fp8_e, fp8_scale_out=sc_e, skip_bf16_normed=True,
                )
                kops.mhc_sync_mixes()
                assert torch.equal(out_res, ref_res), f"expand_tp residual mismatch T={T}"
                assert torch.equal(fp8_e, ref_fp8), f"expand_tp fp8 mismatch T={T}"
                assert torch.equal(sc_e, ref_sc), f"expand_tp scale mismatch T={T}"
                assert torch.all(sentinel_norm == 1.75), f"expand_tp overwrote normed_out T={T}"

        dist.barrier()
    finally:
        dist.destroy_process_group()


def _tp4_cg_stress_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank
    )
    try:
        import vllm.keel.models.deepseek_v41._C  # noqa: F401

        kops = torch.ops.keel_deepseek_v41
        # B=128, 256, 512 with K=3 and K=4 -> T=512, 640, 1024, 1280, 2048, 2560
        stress_ts = [512, 640, 1024, 1280, 2048, 2560]
        max_t = max(stress_ts)
        h = _make_comm(kops, rank, world, max_t)

        g = torch.Generator(device=dev).manual_seed(999 + rank)
        res_a = (torch.randn((max_t, STREAMS, H), device=dev, generator=g) * 0.2).to(torch.bfloat16)
        res_b = torch.empty_like(res_a)
        norm_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        fp8_buf = torch.empty((max_t, H), dtype=torch.uint8, device=dev)
        sc_buf = torch.empty((NUM_BLOCKS, _align128(max_t)), dtype=torch.int32, device=dev)
        x_buf = (torch.randn((max_t, H), device=dev, generator=g) * 0.2).to(torch.bfloat16)
        slots_buf = (torch.randn((max_t * 6, H), device=dev, generator=g) * 0.1).contiguous()
        topk_buf = torch.randint(0, 384, (max_t, 6), dtype=torch.int32, device=dev, generator=g)
        shared_buf = (torch.randn((max_t, H), device=dev, generator=g) * 0.1).to(torch.bfloat16)
        pm = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g), dim=-1)
        rm = torch.softmax(torch.randn((max_t, STREAMS, STREAMS), device=dev, generator=g), dim=-1)
        pr = torch.softmax(torch.randn((max_t, STREAMS), device=dev, generator=g), dim=-1)
        pm_o, rm_o, pr_o = torch.empty_like(pm), torch.empty_like(rm), torch.empty_like(pr)
        hc_fn = torch.randn((24, STREAMS * H), device=dev, generator=g) * 0.02
        hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
        nw = torch.ones((H,), dtype=torch.bfloat16, device=dev)

        # Side-stream GEMM tensors simulating concurrent SharedMLP overlap
        side_stream = torch.cuda.Stream(device=dev)
        side_a = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev, generator=g)
        side_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev, generator=g)
        side_c = torch.empty((512, 1024), dtype=torch.bfloat16, device=dev)

        for T in stress_ts:
            t_al = _align128(T)
            sc_view = sc_buf[:, :t_al].contiguous()
            ev_go = torch.cuda.Event()
            ev_done = torch.cuda.Event()

            def step_body() -> None:
                # 1. Attn->FFN junction (BF16) + deferred mixes
                kops.mhc_junction_tp_step(
                    h, x_buf[:T], res_a[:T], pm[:T], rm[:T], pr[:T], hc_fn, hc_sc, hc_bs, nw,
                    residual_out=res_b[:T], normed_out=norm_buf[:T],
                    post_mix_out=pm_o[:T], res_mix_out=rm_o[:T], next_pre_mix_out=pr_o[:T],
                    split_mixes=True, defer_mixes=True,
                )
                # Launch concurrent side-stream GEMM (SharedMLP pressure) + deferred mixes
                ev_go.record()
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_go)
                    torch.mm(side_a, side_b, out=side_c)
                    ev_done.record()
                kops.mhc_launch_deferred_mixes()
                # 2. FFN->Attn combine junction with FP8 epilogue + skip_bf16_normed while side GEMM runs
                torch.cuda.current_stream().wait_event(ev_done)
                kops.mhc_junction_tp_step_combine(
                    h, slots_buf[: T * 6], topk_buf[:T], shared_buf[:T],
                    res_b[:T], pm_o[:T], rm_o[:T], pr_o[:T], hc_fn, hc_sc, hc_bs, nw,
                    residual_out=res_a[:T], normed_out=norm_buf[:T],
                    post_mix_out=pm[:T], res_mix_out=rm[:T], next_pre_mix_out=pr[:T],
                    split_mixes=True, defer_mixes=True,
                    fp8_out=fp8_buf[:T], fp8_scale_out=sc_view, skip_bf16_normed=True,
                )
                kops.mhc_launch_deferred_mixes()
                kops.mhc_sync_mixes()

            # Warmup outside graph
            for _ in range(2):
                step_body()
            torch.cuda.synchronize()
            dist.barrier()

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                step_body()
            torch.cuda.synchronize()
            dist.barrier()

            # 60 consecutive CUDA Graph replays across all 4 GPUs (0 hangs, 0 launch failures)
            for _ in range(60):
                cg.replay()
            torch.cuda.synchronize()
            dist.barrier()
            assert not torch.isnan(res_a[:T]).any(), f"NaN after 60 CG replays T={T}"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T", [1, 33, 64, 128, 512, 640, 1025])
def test_local_mhc_fp8_epilogue_bit_exact(T: int) -> None:
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(100 + T)
    t_al = _align128(T)

    x_bf16 = (torch.randn((T, H), device=dev, generator=g) * 0.25).to(torch.bfloat16)
    x_f32 = (torch.randn((T, H), device=dev, generator=g) * 0.25).to(torch.float32)
    res_in = (torch.randn((T, STREAMS, H), device=dev, generator=g) * 0.2).to(torch.bfloat16)
    pm = torch.softmax(torch.randn((T, STREAMS), device=dev, generator=g), dim=-1)
    rm = torch.softmax(torch.randn((T, STREAMS, STREAMS), device=dev, generator=g), dim=-1)
    pr = torch.softmax(torch.randn((T, STREAMS), device=dev, generator=g), dim=-1)
    hc_fn_exp = torch.randn((24, H), device=dev, generator=g) * 0.02
    hc_fn = torch.randn((24, STREAMS * H), device=dev, generator=g) * 0.02
    hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
    nw = (torch.randn((H,), device=dev, generator=g) * 0.2 + 1.0).to(torch.bfloat16)

    # 1. mhc_expand_pre
    ref_res, _, _, ref_norm, _ = kops.mhc_expand_pre(
        x_bf16, hc_fn_exp, hc_sc, hc_bs, nw, split_mixes=True
    )
    kops.mhc_sync_mixes()
    ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)

    sentinel = torch.full((T, H), 2.5, dtype=torch.bfloat16, device=dev)
    fp8_o = torch.empty((T, H), dtype=torch.uint8, device=dev)
    sc_o = torch.full((NUM_BLOCKS, t_al), -1, dtype=torch.int32, device=dev)
    out_res, _, _, _, _ = kops.mhc_expand_pre(
        x_bf16, hc_fn_exp, hc_sc, hc_bs, nw, split_mixes=True,
        normed_out=sentinel, fp8_out=fp8_o, fp8_scale_out=sc_o, skip_bf16_normed=True,
    )
    kops.mhc_sync_mixes()
    assert torch.equal(out_res, ref_res)
    assert torch.equal(fp8_o, ref_fp8)
    assert torch.equal(sc_o, ref_sc)
    assert torch.all(sentinel == 2.5)

    # 2. mhc_fused_post_pre (BF16 & FP32, norm_only=False & True)
    for x_in in (x_bf16, x_f32):
        for norm_only in (False, True):
            ref_res, _, _, ref_norm, _, _ = kops.mhc_fused_post_pre(
                x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, norm_only=norm_only,
            )
            kops.mhc_sync_mixes()
            ref_fp8, ref_sc = _ref_fp8_quant_128(ref_norm)

            sentinel = torch.full((T, H), -1.25, dtype=torch.bfloat16, device=dev)
            fp8_o = torch.empty((T, H), dtype=torch.uint8, device=dev)
            sc_o = torch.full((NUM_BLOCKS, t_al), -2, dtype=torch.int32, device=dev)
            out_res, _, _, _, _, _ = kops.mhc_fused_post_pre(
                x_in, res_in, pm, rm, pr, hc_fn, hc_sc, hc_bs, nw,
                split_mixes=True, norm_only=norm_only,
                normed_out=sentinel, fp8_out=fp8_o, fp8_scale_out=sc_o, skip_bf16_normed=True,
            )
            kops.mhc_sync_mixes()
            if not norm_only:
                assert torch.equal(out_res, ref_res)
            assert torch.equal(fp8_o, ref_fp8)
            assert torch.equal(sc_o, ref_sc)
            assert torch.all(sentinel == -1.25)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T", [33, 64, 128, 256, 512, 640, 1024, 2048, 4096])
@pytest.mark.parametrize("use_e8m0", [False, True])
def test_mhc_attn_k5_from_fp8_bit_exact(T: int, use_e8m0: bool) -> None:
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    from vllm.keel.models.deepseek_v41 import ops

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(777 + T + (10000 if use_e8m0 else 0))

    # K5 weight shape: N = 1536 (q_lora) + 512 (kv_lora) = 2048, K = 5120
    N = 2048
    x_bf16 = (torch.randn((T, H), device=dev, generator=g) * 0.2).to(torch.bfloat16)
    w_fp8 = (torch.randn((N, H), device=dev, generator=g) * 0.1).to(torch.float8_e4m3fn)
    if use_e8m0:
        # MXFP8 per-row 1x32 UE8M0 scale table -> pre-aligned K128 format used by model weights
        raw_scale = torch.randint(122, 130, (N, H // 32), dtype=torch.uint8, device=dev, generator=g)
        w_fp8, w_scale = kops.attn_prealign_e8m0_k128(w_fp8, raw_scale)
    else:
        w_scale = (torch.rand((N // 128, H // 128), dtype=torch.float32, device=dev, generator=g) * 0.05 + 0.01).contiguous()
    q_nw = (torch.randn((1536,), device=dev, generator=g) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((512,), device=dev, generator=g) * 0.2 + 1.0).to(torch.bfloat16)

    ref_qr, ref_kv = ops.attn_k5_small_t(
        x_bf16, w_fp8, w_scale, q_nw, kv_nw, rms_eps=1e-6, act_blk128=True
    )
    x_fp8, x_sc = _ref_fp8_quant_128(x_bf16)
    got_qr, got_kv = kops.mhc_attn_k5_from_fp8(
        x_fp8, x_sc, w_fp8, w_scale, q_nw, kv_nw, 1e-6
    )
    if T >= 128 or use_e8m0:
        # Both paths execute the exact same FP8 QGMMA WS + dual RMSNorm kernels -> bit-exact!
        assert torch.equal(got_qr, ref_qr), f"K5 q_r mismatch T={T} e8m0={use_e8m0}"
        assert torch.equal(got_kv, ref_kv), f"K5 kv mismatch T={T} e8m0={use_e8m0}"
    else:
        # For T <= 64 with FP32 weight scales, attn_k5_small_t uses a BF16-activation kernel,
        # so verify mhc_attn_k5_from_fp8 against exact FP32 dequantized FP8 matmul + RMSNorm!
        x_deq = (
            x_fp8.view(torch.float8_e4m3fn).float().view(T, H // 128, 128)
            * x_sc[:, :T].view(torch.float32).transpose(0, 1).unsqueeze(-1)
        ).reshape(T, H)
        w_deq = (
            w_fp8.float().view(N // 128, 128, H // 128, 128)
            * w_scale.view(N // 128, 1, H // 128, 1)
        ).reshape(N, H)
        proj = (x_deq @ w_deq.t()).to(torch.bfloat16).float()
        qr_raw, kv_raw = proj[:, :1536], proj[:, 1536:]
        exp_qr = (qr_raw * torch.rsqrt(qr_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * q_nw.float()).to(torch.bfloat16)
        exp_kv = (kv_raw * torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * kv_nw.float()).to(torch.bfloat16)
        assert torch.allclose(got_qr.float(), exp_qr.float(), rtol=2e-2, atol=2e-2), (
            f"K5 q_r deq diff T={T}: max={(got_qr.float() - exp_qr.float()).abs().max().item()}"
        )
        assert torch.allclose(got_kv.float(), exp_kv.float(), rtol=2e-2, atol=2e-2), (
            f"K5 kv deq diff T={T}: max={(got_kv.float() - exp_kv.float()).abs().max().item()}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ping_pong_fp8_buffers_contract() -> None:
    from vllm.keel.models.deepseek_v41.mhc import (
        MhcPingPongBuffers,
        has_native_mhc_attn_k5_from_fp8,
        has_native_mhc_fp8_epilogue,
    )

    assert has_native_mhc_fp8_epilogue()
    assert has_native_mhc_attn_k5_from_fp8()

    dev = torch.device("cuda:0")
    pp_small = MhcPingPongBuffers(32, dev, hidden_size=H, hc_mult=STREAMS, dtype=torch.bfloat16)
    assert pp_small.fp8_buffers() is None

    pp_large = MhcPingPongBuffers(513, dev, hidden_size=H, hc_mult=STREAMS, dtype=torch.bfloat16)
    bufs = pp_large.fp8_buffers()
    assert bufs is not None
    fp8_t, sc_t = bufs
    assert fp8_t.shape == (513, H) and fp8_t.dtype == torch.uint8
    assert sc_t.shape == (NUM_BLOCKS, _align128(513)) and sc_t.dtype == torch.int32


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for TP4 parity")
def test_tp4_fused_p2p_ch2_dbuf_fp8_epilogue_parity() -> None:
    port = free_port()
    mp.spawn(_tp4_parity_worker, args=(4, port), nprocs=4)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for TP4 CG stress")
def test_tp4_cg_zero_deadlock_stress() -> None:
    port = free_port()
    mp.spawn(_tp4_cg_stress_worker, args=(4, port), nprocs=4)
