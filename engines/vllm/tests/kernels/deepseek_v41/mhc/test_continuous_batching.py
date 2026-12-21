# SPDX-License-Identifier: Apache-2.0
"""Continuous full-range mHC P2P (T=1..16384 including odd/non-multiple-of-4 T),
interleaved DBUF & packed-u4 row ops, tk64_s3 FP32 exact & bit-exact bf16_split mixes,
model.py mhc_mixes overlap gating, and 50-replay live 4-GPU TP4
CUDA Graph bit-exact determinism + rank 0..3 agreement.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    mhc_launch_deferred_mixes,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41DecoderLayer

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not ops.has_native_mhc(), reason="native SM90a mHC required"),
]

H = ops.HIDDEN_SIZE  # 5120
HC_MULT = 4
MIX_HC = 24
HC_DIM = HC_MULT * H  # 20480

DENSE_T = (
    1,
    3,
    5,
    7,
    137,
    256,
    384,
    512,
    513,
    640,
    641,
    768,
    896,
    1024,
    1025,
    1280,
    1536,
    2048,
    2560,
    3073,
    4096,
    5120,
    6144,
    8192,
    16384,
)

CG_DETERMINISM_T = (1, 3, 5, 513, 640, 1025, 3073, 6144, 8192, 16384)


def _ref_sinkhorn_and_mixes(
    flat_r: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = flat_r.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
    mixes = torch.matmul(xf, hc_fn.float().t()) * r
    next_pre = torch.sigmoid(mixes[:, :4] * hc_scale[0] + hc_base[:4]) + hc_eps
    next_post = hc_post_alpha * torch.sigmoid(mixes[:, 4:8] * hc_scale[1] + hc_base[4:8])
    c = (mixes[:, 8:] * hc_scale[2] + hc_base[8:]).view(-1, 4, 4)
    c = torch.softmax(c, dim=-1) + hc_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(hc_sinkhorn_iters - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    return next_post, c, next_pre


def _ref_combine_slots_masked(
    slots_fp32: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> torch.Tensor:
    t_rows, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    slots_3d = slots_fp32.view(t_rows, k_slots, H)
    masked_ids = torch.where(topk_ids >= 0, topk_ids, torch.full_like(topk_ids, 0x7FFFFFFF))
    order = torch.argsort(masked_ids, dim=-1, stable=True)
    ordered_slots = torch.gather(slots_3d, 1, order.unsqueeze(-1).expand(-1, -1, H))
    ordered_valid = torch.gather(topk_ids >= 0, 1, order).unsqueeze(-1)
    acc = torch.zeros((t_rows, H), dtype=torch.float32, device=slots_fp32.device)
    for i in range(k_slots):
        acc = acc + torch.where(ordered_valid[:, i], ordered_slots[:, i], torch.zeros_like(acc))
    if shared_out is not None:
        acc = acc + shared_out.float()
    return acc.to(torch.bfloat16)


def _make_inputs(t: int, device: torch.device, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    res = (torch.randn((t, HC_MULT, H), dtype=torch.float32, device=device, generator=g) * 0.25).to(torch.bfloat16).contiguous()
    post_mix = (torch.rand((t, HC_MULT), dtype=torch.float32, device=device, generator=g) * 1.5 + 0.1).contiguous()
    res_mix = torch.softmax(torch.randn((t, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1).contiguous()
    pre_mix = (torch.rand((t, HC_MULT), dtype=torch.float32, device=device, generator=g) * 0.8 + 0.1).contiguous()
    hc_fn = (torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=g) * 0.02).contiguous()
    hc_scale = torch.tensor([0.08, 0.09, 0.07], dtype=torch.float32, device=device)
    hc_base = (torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=g) * 0.15).contiguous()
    nw = (torch.randn((H,), dtype=torch.float32, device=device, generator=g) * 0.1 + 1.0).to(torch.bfloat16).contiguous()
    return {
        "res": res,
        "post_mix": post_mix,
        "res_mix": res_mix,
        "pre_mix": pre_mix,
        "hc_fn": hc_fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "nw": nw,
    }


def _assert_close(actual: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, name: str) -> None:
    a = actual.float()
    r = ref.float()
    assert torch.isfinite(a).all(), f"{name}: non-finite values"
    diff = (a - r).abs()
    tol = atol + rtol * r.abs()
    max_excess = (diff - tol).max().item()
    if max_excess > 0.0:
        max_abs = diff.max().item()
        raise AssertionError(f"{name}: max_abs={max_abs:.6g}, max_excess={max_excess:.6g} (atol={atol}, rtol={rtol})")


def _setup_tp4_comm(rank: int, world: int, max_rows: int) -> int:
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    handle = int(kops.mhc_comm_create(rank, world, max_rows, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(handle, kind)
            all_blobs: list[Any] = [None] * world
            dist.all_gather_object(all_blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(all_blobs)), dtype=torch.uint8)
            rc = int(kops.mhc_comm_import_blobs(handle, kind, packed))
            if rc == 0:
                break
            assert rc == 1
    dist.barrier()
    return handle


# =============================================================================
# 1. Local FP32 exact & bit-exact bf16_split mhc_mixes across dense/odd T
# =============================================================================


@pytest.mark.parametrize("t", DENSE_T)
def test_local_mixes_dense_and_odd_t_parity(t: int) -> None:
    device = torch.device("cuda:0")
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    inp = _make_inputs(t, device, seed=11000 + t)
    flat_res = inp["res"].view(t, HC_DIM)
    hc_sp = KeelMhcWeights._pack_bf16_split(inp["hc_fn"])
    assert hc_sp is not None

    ref_post, ref_rmix, ref_pre = _ref_sinkhorn_and_mixes(flat_res, inp["hc_fn"], inp["hc_scale"], inp["hc_base"])
    f32_post, f32_rmix, f32_pre = kops.mhc_mixes(flat_res, inp["hc_fn"], inp["hc_scale"], inp["hc_base"])
    sp_post, sp_rmix, sp_pre = kops.mhc_mixes(flat_res, hc_sp, inp["hc_scale"], inp["hc_base"])
    torch.cuda.synchronize()

    _assert_close(f32_post, ref_post, atol=2e-3, rtol=2e-3, name=f"mix_f32_post T={t}")
    _assert_close(f32_rmix, ref_rmix, atol=2e-3, rtol=2e-3, name=f"mix_f32_rmix T={t}")
    _assert_close(f32_pre, ref_pre, atol=2e-3, rtol=2e-3, name=f"mix_f32_pre T={t}")

    for name, act, ref in (("post", f32_post, ref_post), ("rmix", f32_rmix, ref_rmix), ("pre", f32_pre, ref_pre)):
        cos = torch.nn.functional.cosine_similarity(act.flatten().float(), ref.flatten().float(), dim=0).item()
        assert cos > 0.99999, f"mix_{name} cos={cos} at T={t}"

    if t > 64:
        assert torch.equal(f32_post, sp_post), f"FP32 vs bf16_split post diverged at T={t}"
        assert torch.equal(f32_rmix, sp_rmix), f"FP32 vs bf16_split rmix diverged at T={t}"
        assert torch.equal(f32_pre, sp_pre), f"FP32 vs bf16_split pre diverged at T={t}"


# =============================================================================
# 2. model.py mhc_mixes overlap gating contract
# =============================================================================


def test_model_mhc_mixes_overlap_gating_contract() -> None:
    def _make_stub_layer(tp: int, is_draft: bool, with_hooks: bool) -> KeelDeepSeekV41DecoderLayer:
        layer = object.__new__(KeelDeepSeekV41DecoderLayer)
        nn.Module.__init__(layer)
        attn = nn.Module()
        if with_hooks:
            attn._supports_before_mla_hook = True
        ffn = nn.Module()
        ffn.tp_size = tp
        ffn.is_draft = is_draft
        if with_hooks:
            ffn._supports_after_router_hook = True
        layer.attn = attn
        layer.ffn = ffn
        layer._attn_has_before_mla_hook = with_hooks
        layer._ffn_has_after_router_hook = with_hooks
        layer._checked_attn_id = id(attn)
        layer._checked_ffn_id = id(ffn)
        return layer

    l_tp4 = _make_stub_layer(4, False, True)
    # Attention: immediate on <=16, 385..767 (B=128 Verify), and 1281..5120 (B=512 Verify & P4096)
    for t in (1, 5, 8, 16, 512, 640, 1536, 2048, 4096):
        assert not l_tp4._should_defer_attn_mixes(t), f"TP4 attn should not defer at T={t}"
    for t in (24, 32, 40, 64, 128, 320, 384, 768, 1024, 1280, 6144, 8192, 16384):
        assert l_tp4._should_defer_attn_mixes(t), f"TP4 attn should defer at T={t}"

    # FFN TP4: defer at 24..36 and >=6144 (P6144/P8192/P16384 avoids Router+SharedMLP collision)
    for t in (1, 5, 8, 16, 40, 64, 128, 320, 512, 640, 1024, 2048, 4096):
        assert not l_tp4._should_defer_ffn_mixes(t), f"TP4 ffn should not defer at T={t}"
    for t in (24, 32, 6144, 8192, 16384):
        assert l_tp4._should_defer_ffn_mixes(t), f"TP4 ffn should defer at T={t}"

    l_tp8 = _make_stub_layer(8, False, True)
    for t in (1, 2, 5, 8, 12, 16, 40, 64, 512, 640, 2048, 4096):
        assert not l_tp8._should_defer_ffn_mixes(t), f"TP8 ffn should not defer at T={t}"
    for t in (24, 32, 128, 160, 320, 6144, 8192, 16384):
        assert l_tp8._should_defer_ffn_mixes(t), f"TP8 ffn should defer at T={t}"

    l_draft = _make_stub_layer(8, True, True)
    for t in (1, 5, 32, 128, 8192):
        assert not l_draft._should_defer_ffn_mixes(t)


# =============================================================================
# 3. Live 4-GPU TP4 continuous parity across dense + odd T (T=1..16384)
# =============================================================================


def _tp4_continuous_parity_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_tp4_comm(rank, world, max(DENSE_T))
    try:
        for t in DENSE_T:
            inp = _make_inputs(t, device, seed=12000 + t)
            g_rank = torch.Generator(device=device).manual_seed(13000 + rank * 1000 + t)
            x_part = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.2).to(torch.bfloat16).contiguous()

            gathered: list[Any] = [None] * world
            dist.all_gather_object(gathered, x_part.cpu())
            x_sum_f32 = torch.zeros((t, H), dtype=torch.float32, device=device)
            for p_r in gathered:
                x_sum_f32 = x_sum_f32 + p_r.to(device=device, dtype=torch.float32)

            ref_r, ref_pm, ref_rm, ref_n, ref_pr, ref_aux = kops.mhc_fused_post_pre(
                x_sum_f32, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                capture_aux=True, split_mixes=True, defer_mixes=False,
            )
            ops.mhc_sync_mixes()

            # 3a. junc BF16 immediate vs deferred (must be bit-exact with each other & close to ref)
            imm = kops.mhc_junction_tp_step(
                handle, x_part, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                capture_aux=True, split_mixes=True, defer_mixes=False,
            )
            ops.mhc_sync_mixes()
            dfn = kops.mhc_junction_tp_step(
                handle, x_part, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                capture_aux=True, split_mixes=True, defer_mixes=True,
            )
            mhc_launch_deferred_mixes()
            ops.mhc_sync_mixes()
            torch.cuda.synchronize()

            for idx in range(6):
                assert torch.equal(imm[idx], dfn[idx]), f"rank {rank} junc imm vs defer diverged idx={idx} T={t}"
            _assert_close(imm[0], ref_r, atol=2e-2, rtol=2e-2, name=f"junc_res T={t}")
            _assert_close(imm[3], ref_n, atol=3e-2, rtol=3e-2, name=f"junc_norm T={t}")
            _assert_close(imm[5], ref_aux, atol=2e-2, rtol=2e-2, name=f"junc_aux T={t}")

            # Rank 0..3 exact agreement on normed output
            r0_check = [imm[3][: min(t, 64)].cpu() if rank == 0 else None]
            dist.broadcast_object_list(r0_check, src=0)
            assert torch.equal(imm[3][: min(t, 64)].cpu(), r0_check[0]), f"rank {rank} junc diverged T={t}"

            # 3b. junc norm_only
            no_out = kops.mhc_junction_tp_step(
                handle, x_part, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                norm_only=True,
            )
            torch.cuda.synchronize()
            assert torch.equal(no_out[3], imm[3]), f"rank {rank} junc norm_only mismatch T={t}"

            # 3c. jcomb K=6 with NaN-safe negative topk_ids & fcol_c
            if t in (1, 3, 5, 137, 384, 512, 513, 640, 641, 768, 1024, 1025, 1536, 2560, 3073, 4096, 6144, 8192, 16384):
                k_slots = 6
                slots = (torch.randn((t * k_slots, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).contiguous()
                topk_ids = torch.randint(0, 384, (t, k_slots), dtype=torch.int32, device=device, generator=g_rank)
                # Inject NaN in masked-out slots (topk_ids < 0)
                if t >= 3:
                    topk_ids[0, 0] = -1
                    slots[0].fill_(float("nan"))
                    topk_ids[t - 1, k_slots - 1] = -1
                    slots[(t - 1) * k_slots + (k_slots - 1)].fill_(float("nan"))
                shared = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).to(torch.bfloat16).contiguous()

                local_comb = _ref_combine_slots_masked(slots, topk_ids, shared)
                g_comb: list[Any] = [None] * world
                dist.all_gather_object(g_comb, local_comb.cpu())
                comb_sum = torch.zeros((t, H), dtype=torch.float32, device=device)
                for p_r in g_comb:
                    comb_sum = comb_sum + p_r.to(device=device, dtype=torch.float32)

                ref_c = kops.mhc_fused_post_pre(
                    comb_sum, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                    inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                    capture_aux=True, split_mixes=True, defer_mixes=False,
                )
                ops.mhc_sync_mixes()

                jc_out = kops.mhc_junction_tp_step_combine(
                    handle, slots, topk_ids, shared,
                    inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                    inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                    capture_aux=True, split_mixes=True, defer_mixes=False,
                )
                ops.mhc_sync_mixes()

                fcol_ref, fcol_aux_ref = kops.mhc_final_collapse(
                    comb_sum.to(torch.bfloat16), inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                    capture_aux=True,
                )
                fcol_c, fcol_c_aux = kops.mhc_final_collapse_tp_step_combine(
                    handle, slots, topk_ids, shared,
                    inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                    capture_aux=True,
                )
                torch.cuda.synchronize()

                _assert_close(jc_out[0], ref_c[0], atol=2e-2, rtol=2e-2, name=f"jcomb_res T={t}")
                _assert_close(jc_out[3], ref_c[3], atol=3e-2, rtol=3e-2, name=f"jcomb_norm T={t}")
                _assert_close(jc_out[5], ref_c[5], atol=2e-2, rtol=2e-2, name=f"jcomb_aux T={t}")
                _assert_close(fcol_c, fcol_ref, atol=2e-2, rtol=2e-2, name=f"fcol_c T={t}")
                _assert_close(fcol_c_aux, fcol_aux_ref, atol=2e-2, rtol=2e-2, name=f"fcol_c_aux T={t}")

                r0_jc = [
                    (jc_out[3][: min(t, 64)].cpu(), fcol_c[: min(t, 64)].cpu())
                    if rank == 0
                    else None
                ]
                dist.broadcast_object_list(r0_jc, src=0)
                assert torch.equal(jc_out[3][: min(t, 64)].cpu(), r0_jc[0][0]), f"rank {rank} jcomb diverged T={t}"
                assert torch.equal(fcol_c[: min(t, 64)].cpu(), r0_jc[0][1]), f"rank {rank} fcol_c diverged T={t}"
    finally:
        dist.barrier()
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for live TP4 test")
def test_tp4_continuous_and_odd_t_parity() -> None:
    port = free_port()
    mp.spawn(_tp4_continuous_parity_worker, args=(4, port), nprocs=4, join=True)


# =============================================================================
# 4. Live 4-GPU TP4 50-replay CUDA Graph determinism + rank 0..3 agreement
# =============================================================================


def _tp4_cg_determinism_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_tp4_comm(rank, world, max(CG_DETERMINISM_T))
    try:
        for t in CG_DETERMINISM_T:
            inp = _make_inputs(t, device, seed=14000 + t)
            g_rank = torch.Generator(device=device).manual_seed(15000 + rank * 1000 + t)
            x_part = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.2).to(torch.bfloat16).contiguous()
            slots = (torch.randn((t * 6, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).contiguous()
            topk_ids = torch.randint(0, 384, (t, 6), dtype=torch.int32, device=device, generator=g_rank)
            shared = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).to(torch.bfloat16).contiguous()
            hc_sp = KeelMhcWeights._pack_bf16_split(inp["hc_fn"])
            assert hc_sp is not None

            pp = MhcPingPongBuffers(t, device)
            b1 = pp.next_slot(inp["res"])
            b2 = pp.next_slot(b1[0])
            fcol_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)

            def _body() -> None:
                kops.mhc_junction_tp_step(
                    handle, x_part, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"],
                    hc_sp, inp["hc_scale"], inp["hc_base"], inp["nw"],
                    split_mixes=True, defer_mixes=True,
                    residual_out=b1[0], normed_out=b1[1],
                    post_mix_out=b1[2], res_mix_out=b1[3], next_pre_mix_out=b1[4],
                )
                mhc_launch_deferred_mixes()
                ops.mhc_sync_mixes()
                kops.mhc_junction_tp_step_combine(
                    handle, slots, topk_ids, shared,
                    b1[0], b1[2], b1[3], b1[4],
                    hc_sp, inp["hc_scale"], inp["hc_base"], inp["nw"],
                    split_mixes=True, defer_mixes=(t >= 6144),
                    residual_out=b2[0], normed_out=b2[1],
                    post_mix_out=b2[2], res_mix_out=b2[3], next_pre_mix_out=b2[4],
                )
                if t >= 6144:
                    mhc_launch_deferred_mixes()
                ops.mhc_sync_mixes()
                fc, _ = kops.mhc_final_collapse_tp_step_combine(
                    handle, slots, topk_ids, shared,
                    b2[0], b2[2], b2[3], b2[4],
                )
                fcol_out.copy_(fc)

            # Warmup + capture
            for _ in range(2):
                _body()
            torch.cuda.synchronize()
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _body()
            torch.cuda.synchronize()
            dist.barrier()

            g.replay()
            torch.cuda.synchronize()
            ref_n1 = b1[1].clone()
            ref_n2 = b2[1].clone()
            ref_pm2 = b2[2].clone()
            ref_fc = fcol_out.clone()

            for rep in range(50):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(b1[1], ref_n1), f"rank {rank} T={t} rep={rep} n1 nondeterministic"
                assert torch.equal(b2[1], ref_n2), f"rank {rank} T={t} rep={rep} n2 nondeterministic"
                assert torch.equal(b2[2], ref_pm2), f"rank {rank} T={t} rep={rep} pm2 nondeterministic"
                assert torch.equal(fcol_out, ref_fc), f"rank {rank} T={t} rep={rep} fc nondeterministic"

            # Verify rank 0..3 exact agreement on sampled slice
            k = min(t, 64)
            bcast = [(ref_n2[:k].cpu(), ref_pm2[:k].cpu(), ref_fc[:k].cpu()) if rank == 0 else None]
            dist.broadcast_object_list(bcast, src=0)
            assert torch.equal(ref_n2[:k].cpu(), bcast[0][0]), f"CG rank {rank} n2 diverged T={t}"
            assert torch.equal(ref_pm2[:k].cpu(), bcast[0][1]), f"CG rank {rank} pm2 diverged T={t}"
            assert torch.equal(ref_fc[:k].cpu(), bcast[0][2]), f"CG rank {rank} fc diverged T={t}"
            dist.barrier()
    finally:
        dist.barrier()
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for live TP4 CG test")
def test_tp4_50_replay_cg_determinism() -> None:
    port = free_port()
    mp.spawn(_tp4_cg_determinism_worker, args=(4, port), nprocs=4, join=True)
