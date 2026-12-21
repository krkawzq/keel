# SPDX-License-Identifier: Apache-2.0
"""MoE dispatch, mHC overlap and sharded sampling parity."""

from __future__ import annotations

import os
import struct
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import moe, ops
from vllm.keel.models.deepseek_v41.sampling import build_local_banned_bitmask

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 9
            and ops.has_native_attn_proj()
            and ops.has_native_fp4_moe()
            and ops.has_native_op("verify_accept_filtered_step")
        ),
        reason="Requires SM90a CUDA GPU with native keel_deepseek_v41 kernels",
    ),
]

H = 5120
E_MAIN = 384
K_MAIN = 6
E_DRAFT = 128
K_DRAFT = 3
D_TP4 = 576
SWIGLU_LIMIT = 10.0

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _dequant_ue8m0_blk32(w_fp8: torch.Tensor, exp_u8: torch.Tensor) -> torch.Tensor:
    wf = w_fp8.to(torch.float32)
    n, k = wf.shape
    s = torch.ldexp(torch.ones_like(exp_u8, dtype=torch.float32), exp_u8.to(torch.int32) - 127)
    return (wf.view(n // 32, 32, k // 32, 32) * s.view(n // 32, 1, k // 32, 1)).reshape(n, k)


def _dequant_mxfp4_2d(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], -1)
    sc = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def _moe_fp32_ref_rows(
    x_bf16: torch.Tensor,
    wts: torch.Tensor,
    ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    sample_rows: torch.Tensor,
) -> torch.Tensor:
    x_f32 = x_bf16.index_select(0, sample_rows).float()
    wts_s = wts.index_select(0, sample_rows)
    ids_s = ids.index_select(0, sample_rows)
    out = torch.zeros((sample_rows.numel(), H), device=x_bf16.device, dtype=torch.float32)
    for e in torch.unique(ids_s).tolist():
        tok_idx, k_idx = torch.nonzero(ids_s == e, as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        w13_e = _dequant_mxfp4_2d(w13_u8[e], w13_s[e])
        w2_e = _dequant_mxfp4_2d(w2_u8[e], w2_s[e])
        d_inter = w2_e.shape[1]
        gu = x_f32[tok_idx] @ w13_e.t()
        g = gu[:, :d_inter].clamp(max=SWIGLU_LIMIT)
        u = gu[:, d_inter:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u * wts_s[tok_idx, k_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, h @ w2_e.t())
    return out


def _ordered_score_f32(val: float) -> int:
    if val != val:  # NaN
        return 0xFFFFFFFF
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    if (bits & 0x7FFFFFFF) == 0:
        bits = 0
    return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)


# ---------------------------------------------------------------------------
# MoE WGMMA serialization, Hybrid32 M=1/M=2, Dyn128, sort_only<=512
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "E,K,T",
    [
        (E_MAIN, K_MAIN, 160),
        (E_MAIN, K_MAIN, 320),
        (E_MAIN, K_MAIN, 384),
        (E_MAIN, K_MAIN, 448),
        (E_MAIN, K_MAIN, 512),
        (E_MAIN, K_MAIN, 640),
        (E_MAIN, K_MAIN, 1024),
        (E_DRAFT, K_DRAFT, 384),
        (E_DRAFT, K_DRAFT, 512),
    ],
)
def test_moe_wgmma_and_sort_only_parity(E: int, K: int, T: int) -> None:
    torch.manual_seed(2000 + E + T)
    dev = torch.device("cuda")
    op = torch.ops.keel_deepseek_v41
    w13 = torch.randint(0, 256, (E, 2 * D_TP4, H // 2), dtype=torch.uint8, device=dev)
    s13 = torch.randint(123, 128, (E, 2 * D_TP4, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, D_TP4 // 2), dtype=torch.uint8, device=dev)
    s2 = torch.randint(123, 128, (E, H, D_TP4 // 32), dtype=torch.uint8, device=dev)
    b1_w13, b1_w2 = op.moe_fp4_pack_weights(w13, s13, w2, s2, 4)
    op.moe_fp4_prepare(4, max(T, 1024), True)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    gate_w = torch.randn(E, H, dtype=torch.bfloat16, device=dev) * 0.05
    bias = torch.randn(E, dtype=torch.float32, device=dev) * 0.02
    x_sc = (x.abs().amax(dim=-1).float().clamp(min=1e-6) / 448.0).contiguous()
    x_fp8 = (x.float() / x_sc.unsqueeze(1)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()

    tw, ti = op.moe_fp4_router_prep(
        x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", None, None, None, x_fp8, x_sc
    )
    out = op.moe_fp4_routed_prepped(
        x, tw, ti, b1_w13, b1_w2, 4, E, None, None, None, True, False, 0, x_fp8, x_sc, False
    )
    assert out.shape == (T, H)
    assert torch.isfinite(out).all()

    sample_rows = torch.linspace(0, T - 1, steps=min(16, T), device=dev).long()
    ref = _moe_fp32_ref_rows(x, tw, ti, w13, s13, w2, s2, sample_rows)
    assert cosine_similarity(out.index_select(0, sample_rows), ref) > 0.992


def test_moe_h_fp8_parity_subprocess() -> None:
    """Verify KEEL_DEEPSEEK_V41_MOE_H_FP8=1 matches FP32 reference across Hybrid32 and Dyn128."""
    code = r"""
import torch, torch.nn.functional as F
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
op = torch.ops.keel_deepseek_v41
dev = torch.device("cuda")
H, E, K, D = 5120, 384, 6, 576
lut = torch.tensor([0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0], device=dev)
def deq(w, s):
    vals = torch.stack([lut[(w & 15).long()], lut[((w >> 4) & 15).long()]], dim=-1).reshape(*w.shape[:-1], -1)
    sc = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.int() - 127).repeat_interleave(32, dim=-1)
    return vals * sc
torch.manual_seed(2020)
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), dtype=torch.uint8, device=dev)
s13 = torch.randint(123, 128, (E, 2 * D, H // 32), dtype=torch.uint8, device=dev)
w2 = torch.randint(0, 256, (E, H, D // 2), dtype=torch.uint8, device=dev)
s2 = torch.randint(123, 128, (E, H, D // 32), dtype=torch.uint8, device=dev)
b1_w13, b1_w2 = op.moe_fp4_pack_weights(w13, s13, w2, s2, 4)
op.moe_fp4_prepare(4, 2048, True)
gate_w = torch.randn(E, H, dtype=torch.bfloat16, device=dev) * 0.05
bias = torch.randn(E, dtype=torch.float32, device=dev) * 0.02
for T in (160, 320, 640, 1536):
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    x_sc = (x.abs().amax(dim=-1).float().clamp(min=1e-6) / 448.0).contiguous()
    x_fp8 = (x.float() / x_sc.unsqueeze(1)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    tw, ti = op.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", None, None, None, x_fp8, x_sc)
    out = op.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, 4, E, None, None, None, True, False, 0, x_fp8, x_sc, False)
    rows = torch.linspace(0, T - 1, steps=8, device=dev).long()
    xf = x.index_select(0, rows).float()
    ws = tw.index_select(0, rows)
    is_ = ti.index_select(0, rows)
    ref = torch.zeros((8, H), device=dev, dtype=torch.float32)
    for e in torch.unique(is_).tolist():
        ti_r, ki_r = torch.nonzero(is_ == e, as_tuple=True)
        gu = xf[ti_r] @ deq(w13[e], s13[e]).t()
        h = F.silu(gu[:, :D].clamp(max=10.0)) * gu[:, D:].clamp(-10.0, 10.0) * ws[ti_r, ki_r].unsqueeze(-1)
        ref.index_add_(0, ti_r, h @ deq(w2[e], s2[e]).t())
    got = out.index_select(0, rows).float()
    cos = float((got.reshape(-1) @ ref.reshape(-1)) / (got.norm() * ref.norm() + 1e-12))
    assert cos > 0.990, f"h_fp8 T={T} cos={cos}"
"""
    env = os.environ.copy()
    env["KEEL_DEEPSEEK_V41_MOE_H_FP8"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# WO_A 64x128 T<=640, mHC mixes f16/lc, SharedMLP reserve_sms, TP4 ch2/ch4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [384, 400, 480, 512, 640])
def test_wo_a_64x128_high_t_parity(T: int) -> None:
    torch.manual_seed(2100 + T)
    dev = torch.device("cuda")
    h_local, head_dim, g_local, o_rank = 16, 512, 2, 1024
    k_group = (h_local // g_local) * head_dim  # 4096
    n_a = g_local * o_rank  # 2048
    x = torch.randn(T, h_local, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
    wa = (torch.randn(n_a, k_group, device=dev) * 0.25).to(torch.float8_e4m3fn)
    sa = torch.randint(123, 128, (n_a // 32, k_group // 32), dtype=torch.uint8, device=dev)
    wb = (torch.randn(H, n_a, device=dev) * 0.25).to(torch.float8_e4m3fn)
    sb = torch.randint(123, 128, (H // 32, n_a // 32), dtype=torch.uint8, device=dev)

    wa_3d = wa.view(g_local, o_rank, k_group).contiguous()
    sa_3d = sa.view(g_local, o_rank // 32, k_group // 32).contiguous()
    y_native = ops.attn_wo_ab_small_t(x, wa_3d, sa_3d, wb, sb, act_blk128=True)
    wa_ref = _dequant_ue8m0_blk32(wa, sa).view(g_local, o_rank, k_group)
    wb_ref = _dequant_ue8m0_blk32(wb, sb)
    ref_mid = torch.einsum("tgk,grk->tgr", x.float().view(T, g_local, k_group), wa_ref).to(torch.bfloat16).reshape(T, n_a)
    ref_out = ref_mid.float() @ wb_ref.t()
    assert cosine_similarity(y_native, ref_out) > 0.995


@pytest.mark.parametrize("T", [384, 480, 640])
def test_mhc_mixes_lc_and_f16_priority_parity(T: int) -> None:
    torch.manual_seed(2120 + T)
    dev = torch.device("cuda")
    op = torch.ops.keel_deepseek_v41
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.25
    pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
    pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=dev) * 0.01
    hc_fn_f16 = hc_fn.to(torch.float16).contiguous()
    hc_sc = torch.ones(3, dtype=torch.float32, device=dev) * 0.01
    hc_bs = torch.zeros(24, dtype=torch.float32, device=dev)
    nw = torch.ones(H, dtype=torch.bfloat16, device=dev)

    r_ref, pm_ref, rm_ref, n_ref, pre_ref, _ = op.mhc_fused_post_pre(
        x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
        None, None, False, False,
    )
    r_lc, pm_lc, rm_lc, n_lc, pre_lc, _ = op.mhc_fused_post_pre(
        x, res, pm, rm, pre, hc_fn_f16, hc_sc, hc_bs, nw,
        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
        None, None, True, False,
    )
    op.mhc_sync_mixes()
    assert torch.equal(r_ref, r_lc)
    assert torch.equal(n_ref, n_lc)
    assert (pm_ref - pm_lc).abs().max().item() < 6e-4
    assert (rm_ref - rm_lc).abs().max().item() < 6e-4
    assert (pre_ref - pre_lc).abs().max().item() < 6e-4

    # Also test mhc_mixes directly with fp32 hc_fn (exercises cached hc_fn_f16 priority & low_contention <= 640)
    pm_m, rm_m, pre_m = op.mhc_mixes(r_ref.view(T, 4 * H), hc_fn, hc_sc, hc_bs, 1e-6, 1e-6, 1.0, 20)
    assert (pm_ref - pm_m).abs().max().item() < 6e-4
    assert (rm_ref - rm_m).abs().max().item() < 6e-4
    assert (pre_ref - pre_m).abs().max().item() < 6e-4


def test_shared_mlp_reserve_sms_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_SHARED_MLP_RESERVE_SMS", raising=False)
    # Main TP4, num_tokens > 128
    overlap, use_side, reserve_default = moe.KeelDeepSeekV41MoE._fp4_shared_overlap_plan(320, 4, False)
    assert overlap is True and use_side is True
    assert reserve_default >= 0

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_SHARED_MLP_RESERVE_SMS", "12")
    overlap2, use_side2, reserve_override = moe.KeelDeepSeekV41MoE._fp4_shared_overlap_plan(320, 4, False)
    assert overlap2 is True and use_side2 is True
    assert reserve_override == 12


def _tp4_mhc_worker(rank: int, world: int, port: int, overlap_env: str, out_q) -> None:
    os.environ["KEEL_DEEPSEEK_V41_MHC_CH4_OVERLAP"] = overlap_env
    os.environ["KEEL_DEEPSEEK_V41_MHC_CH2_HIGH_T"] = "1"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    op = torch.ops.keel_deepseek_v41
    handle = int(op.mhc_comm_create(rank, world, 1024, True, True))
    try:
        for kind in (0, 1):
            while True:
                blob = op.mhc_comm_export_blob(handle, kind)
                blobs = [None] * world
                dist.all_gather_object(blobs, blob.numpy().tobytes())
                packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
                if int(op.mhc_comm_import_blobs(handle, kind, packed)) == 0:
                    break
        dist.barrier()

        torch.manual_seed(2150)
        hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=dev) * 0.01
        hc_sc = torch.ones(3, dtype=torch.float32, device=dev) * 0.01
        hc_bs = torch.zeros(24, dtype=torch.float32, device=dev)
        nw = torch.ones(H, dtype=torch.bfloat16, device=dev)

        hashes = {}
        # Cover ch4 (T=160, 240, 320) and ch2 high-T (T=480, 640), with & without aux + fp8
        for T in (160, 240, 320, 480, 640):
            torch.manual_seed(2200 + T + rank)
            x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.2
            torch.manual_seed(2300 + T)
            res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.2
            pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
            rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
            pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
            t_aligned = ((T + 127) // 128) * 128
            fp8_out = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=dev)
            fp8_sc = torch.empty(40, t_aligned, dtype=torch.float32, device=dev)

            # Run 3 consecutive epochs to stress parity flip & local-flag reuse
            for _ in range(3):
                r_out, _, _, n_out, _, _ = op.mhc_junction_tp_step(
                    handle, x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                    None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                    2, None, None, True, None, None, None, None, None, True,
                    False, fp8_out, fp8_sc,
                )
            op.mhc_sync_mixes()
            torch.cuda.synchronize()
            if rank == 0:
                import hashlib
                hashes[("step", T)] = tuple(
                    hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    for t in (r_out, n_out, fp8_out, fp8_sc)
                )

            # Combine path (T=160, 320, 640)
            if T in (160, 320, 640):
                torch.manual_seed(2400 + T + rank)
                slots = torch.randn(T * K_MAIN, H, dtype=torch.bfloat16, device=dev) * 0.1
                torch.manual_seed(2500 + T)
                ids = torch.randint(0, E_MAIN, (T, K_MAIN), dtype=torch.int32, device=dev)
                sh = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.1
                for _ in range(2):
                    rc_out, _, _, nc_out, _, _ = op.mhc_junction_tp_step_combine(
                        handle, slots, ids, sh, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                        2, None, None, True, None, None, None, None, None, True,
                        False, fp8_out, fp8_sc,
                    )
                op.mhc_sync_mixes()
                torch.cuda.synchronize()
                if rank == 0:
                    import hashlib
                    hashes[("combine", T)] = tuple(
                        hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                        for t in (rc_out, nc_out, fp8_out, fp8_sc)
                    )

        if rank == 0:
            out_q.put(hashes)
    finally:
        op.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 CUDA GPUs for TP4 test")
def test_tp4_mhc_ch2_t640_and_ch4_overlap_bit_exact() -> None:
    """Verify ch4 OverlapPrefetch=true is 100% bit-exact vs OverlapPrefetch=false and ch2 T=640 works cleanly."""
    ctx = mp.get_context("spawn")
    results = {}
    for flag in ("0", "1"):
        q = ctx.Queue()
        port = free_port()
        procs = [
            ctx.Process(target=_tp4_mhc_worker, args=(r, 4, port, flag, q))
            for r in range(4)
        ]
        for p in procs:
            p.start()
        res = q.get(timeout=180)
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0, f"TP4 mHC worker failed (flag={flag}, exit={p.exitcode})"
        results[flag] = res

    for key in results["0"]:
        assert results["0"][key] == results["1"][key], (
            f"ch4 overlap bit-exact mismatch on {key}: {results['0'][key]} != {results['1'][key]}"
        )


# ---------------------------------------------------------------------------
# LMHead .wb + local_row_max_ord, anchored verify_filtered + decoupled C=4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [5, 16, 40, 80, 128, 160, 256, 320, 384, 512, 640])
@pytest.mark.parametrize("use_rmsnorm", [False, True])
def test_lm_head_local_row_max_ord_exact(T: int, use_rmsnorm: bool) -> None:
    dev = torch.device("cuda:0")
    W = 32320
    vocab_begin = W
    torch.manual_seed(2600 + T)
    x = torch.randn((T, H), device=dev, dtype=torch.bfloat16)
    w = torch.randn((W, H), device=dev, dtype=torch.bfloat16) * 0.02
    nw = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    # Include a negative-only row by making row 0 negative dot product on a small test, plus banned_bitmask
    banned_ids = (vocab_begin + 0, vocab_begin + 13, vocab_begin + 4095, vocab_begin + W - 1)
    bm = build_local_banned_bitmask(banned_ids, vocab_begin, W, dev)

    if use_rmsnorm:
        logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
            x, nw, 1e-6, w, None, 0, 0, None, None, None, None, None, True, 0, bm, vocab_begin
        )
    else:
        logits = torch.ops.keel_deepseek_v41.lm_head_forward(
            x, w, None, 0, 0, None, None, None, None, None, True, 0, bm, vocab_begin
        )

    ord_got = torch.ops.keel_deepseek_v41.lm_head_lookup_row_max_ord(logits)
    assert ord_got.shape == (T,)
    got_u32 = [int(v) & 0xFFFFFFFF for v in ord_got.cpu().tolist()]

    fin = torch.isfinite(logits)
    masked = torch.where(fin, logits, torch.tensor(float("-inf"), device=dev, dtype=torch.float32))
    ref_max = masked.max(dim=-1).values.cpu().tolist()
    has_fin = fin.any(dim=-1).cpu().tolist()
    exp_u32 = [_ordered_score_f32(v) if ok else 0 for v, ok in zip(ref_max, has_fin)]
    assert got_u32 == exp_u32, f"local_row_max_ord mismatch at T={T}, use_rmsnorm={use_rmsnorm}"

    # Verify in-place PyTorch mutation invalidates the side-channel cache
    logits.add_(0.0)
    assert torch.ops.keel_deepseek_v41.lm_head_lookup_row_max_ord(logits).numel() == 0

    # Verify apply_logits_mask_penalties_sharded invalidates the side-channel cache
    logits2 = torch.ops.keel_deepseek_v41.lm_head_forward(x, w)
    assert torch.ops.keel_deepseek_v41.lm_head_lookup_row_max_ord(logits2).numel() == T
    banned_tok = torch.full((T, 1), vocab_begin + 3, dtype=torch.int32, device=dev)
    torch.ops.keel_deepseek_v41.apply_logits_mask_penalties_sharded(
        logits2, vocab_begin, None, None, None, None, banned_tok, float("-inf"),
        None, True, True, None, None, None, None, None, False, None, None,
    )
    assert torch.ops.keel_deepseek_v41.lm_head_lookup_row_max_ord(logits2).numel() == 0


def test_verify_filtered_tp1_anchored_and_decoupled_parity() -> None:
    """Compare (anchored Pass 1 + fused 128-bin hist + decoupled C=4) vs baseline on T=640 mixed batch."""
    script = r"""
import os, json, torch
from vllm.keel.models.deepseek_v41 import _C as _keel_c  # noqa: F401

dev = torch.device("cuda:0")
B, V, W = 128, 5, 32320
T = B * V
torch.manual_seed(2700)
x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
nw = torch.ones((5120,), device=dev, dtype=torch.bfloat16)
w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.03
# Scale rows so batch mixes peaked (fast path), flat high-entropy (fused hist0 + C=4 decoupled fallback),
# min_p, top_k, greedy, and extreme-temperature LSE overflow!
row_scale = torch.ones((T, 1), device=dev, dtype=torch.bfloat16)
row_scale[0:200] = 6.0      # peaked -> 1-pass fast path
row_scale[200:360] = 0.05   # flat high-entropy -> fused 128-bin hist + C=4 decoupled fallback!
row_scale[360:640] = 1.0    # mixed
logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x * row_scale, nw, 1e-6, w)

qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
for b in range(B):
    qspans[b, 0] = b * V
    qspans[b, 1] = V
    qspans[b, 2] = 64 + b
drafts = torch.randint(0, W, (B, V), dtype=torch.int32, device=dev)
req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
temps[110:118] = 0.0        # greedy
temps[118:122] = 1e-35      # extreme tiny temp -> Base-2 LSE overflow check!
dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
tk = torch.zeros((B,), dtype=torch.int32, device=dev)
tk[90:100] = 50             # top_k
tp = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
mp_t = torch.zeros((B,), dtype=torch.float32, device=dev)
mp_t[100:110] = 0.05        # min_p
seeds = torch.arange(5000, 5000 + B, dtype=torch.int64, device=dev)
ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
acc = torch.full((B,), -1, dtype=torch.int32, device=dev)
nxt = torch.full((B,), -1, dtype=torch.int32, device=dev)

torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
    -1, 1, logits, qspans, drafts, req_cnt,
    temps, dtemps, tk, tp, mp_t, seeds, ctrs,
    None, None, acc, nxt, None, True,
    None, True, True, None, None, None, None, 0, None, None, None, None, None,
)
torch.cuda.synchronize()
print(json.dumps({"acc": acc.cpu().tolist(), "nxt": nxt.cpu().tolist()}))
"""
    import json

    outputs = {}
    for label, overrides in [
        ("baseline", {"KEEL_DEEPSEEK_V41_VERIFY_ROW_MAX_FAST": "0", "KEEL_DEEPSEEK_V41_VERIFY_DECOUPLED_FALLBACK": "0"}),
        ("decoupled", {"KEEL_DEEPSEEK_V41_VERIFY_ROW_MAX_FAST": "1", "KEEL_DEEPSEEK_V41_VERIFY_DECOUPLED_FALLBACK": "1"}),
    ]:
        env = os.environ.copy()
        env.update(overrides)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"{label} failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        outputs[label] = json.loads(proc.stdout.strip().splitlines()[-1])

    assert outputs["decoupled"] == outputs["baseline"], (
        f"TP1 mismatch vs baseline: "
        f"acc_diffs={[(i, a, b) for i, (a, b) in enumerate(zip(outputs['decoupled']['acc'], outputs['baseline']['acc'])) if a != b][:10]}, "
        f"nxt_diffs={[(i, a, b) for i, (a, b) in enumerate(zip(outputs['decoupled']['nxt'], outputs['baseline']['nxt'])) if a != b][:10]}"
    )


def _tp4_verify_worker(
    rank: int, world_size: int, fast_env: str, q_in, q_out
) -> None:
    os.environ["KEEL_DEEPSEEK_V41_VERIFY_ROW_MAX_FAST"] = fast_env
    os.environ["KEEL_DEEPSEEK_V41_VERIFY_DECOUPLED_FALLBACK"] = fast_env
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    W = 32320
    hx = torch.ops.keel_deepseek_v41.hx_create(rank, world_size, 1024, True)
    try:
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx)
        q_out.put((rank, bytes(blob.cpu().numpy().tobytes())))
        blobs = q_in.get()
        all_blobs = torch.stack(
            [torch.frombuffer(bytearray(h), dtype=torch.uint8).clone() for h in blobs],
            dim=0,
        )
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, all_blobs)
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        torch.cuda.synchronize()

        results = {}
        nw = torch.ones((H,), device=dev, dtype=torch.bfloat16)
        torch.manual_seed(2800 + rank)
        w = torch.randn((W, H), device=dev, dtype=torch.bfloat16) * 0.03

        # Cover inline C=4 (B=8, T=40), decoupled C=1->C=4 (B=32, T=160 and B=128, T=640)
        for B in (8, 32, 128):
            V = 5
            T = B * V
            torch.manual_seed(2900 + B)
            x = torch.randn((T, H), device=dev, dtype=torch.bfloat16)
            # Mix peaked rows (fast path) and flat high-entropy rows (fused 128-bin hist + decoupled C=4!)
            scale = torch.ones((T, 1), device=dev, dtype=torch.bfloat16)
            scale[: T // 2] = 5.0
            scale[T // 2 :] = 0.05
            x_scaled = (x * scale).contiguous()

            qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
            for b in range(B):
                qspans[b, 0] = b * V
                qspans[b, 1] = V
                qspans[b, 2] = 128 + b
            torch.manual_seed(3000 + B)
            drafts = torch.randint(0, W * world_size, (B, V), dtype=torch.int32, device=dev)
            req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
            temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
            dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
            tk = torch.zeros((B,), dtype=torch.int32, device=dev)
            tp = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
            mp_t = torch.zeros((B,), dtype=torch.float32, device=dev)
            seeds = torch.arange(6000, 6000 + B, dtype=torch.int64, device=dev)
            ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
            acc = torch.full((B,), -1, dtype=torch.int32, device=dev)
            nxt = torch.full((B,), -1, dtype=torch.int32, device=dev)

            # Run 3 async iterations back-to-back without CUDA_LAUNCH_BLOCKING
            for _ in range(3):
                logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x_scaled, nw, 1e-6, w)
                torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
                    hx, world_size, logits, qspans, drafts, req_cnt,
                    temps, dtemps, tk, tp, mp_t, seeds, ctrs,
                    None, None, acc, nxt, None, True,
                    None, True, True, None, None, None, None, 0, None, None, None, None, None,
                )
            torch.cuda.synchronize()
            results[("eager", B)] = (acc.cpu().tolist(), nxt.cpu().tolist())

            # CUDA Graph capture + replay verification on B=32 (T=160)
            if B == 32:
                s_cap = torch.cuda.Stream(device=dev)
                torch.cuda.synchronize()
                ctrs_g = torch.zeros((B,), dtype=torch.int64, device=dev)
                acc_g = torch.full((B,), -1, dtype=torch.int32, device=dev)
                nxt_g = torch.full((B,), -1, dtype=torch.int32, device=dev)
                with torch.cuda.stream(s_cap):
                    # Warmup once on capture stream
                    lg_w = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x_scaled, nw, 1e-6, w)
                    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
                        hx, world_size, lg_w, qspans, drafts, req_cnt,
                        temps, dtemps, tk, tp, mp_t, seeds, ctrs_g,
                        None, None, acc_g, nxt_g, None, True,
                        None, True, True, None, None, None, None, 0, None, None, None, None, None,
                    )
                s_cap.synchronize()
                ctrs_g.zero_()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s_cap):
                    lg_g = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x_scaled, nw, 1e-6, w)
                    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
                        hx, world_size, lg_g, qspans, drafts, req_cnt,
                        temps, dtemps, tk, tp, mp_t, seeds, ctrs_g,
                        None, None, acc_g, nxt_g, None, True,
                        None, True, True, None, None, None, None, 0, None, None, None, None, None,
                    )
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                results[("graph", B)] = (acc_g.cpu().tolist(), nxt_g.cpu().tolist())

        q_out.put((rank, results))
    finally:
        torch.ops.keel_deepseek_v41.hx_close(hx)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 CUDA GPUs for TP4 test")
def test_tp4_verify_filtered_async_and_graph_parity() -> None:
    """TP4 async (no CUDA_LAUNCH_BLOCKING) + CUDA Graph bit-exact parity of vs baseline."""
    ctx = mp.get_context("spawn")
    all_mode_results = {}
    for flag in ("0", "1"):
        q_to_main = ctx.Queue()
        q_to_ranks = [ctx.Queue() for _ in range(4)]
        procs = [
            ctx.Process(target=_tp4_verify_worker, args=(r, 4, flag, q_to_ranks[r], q_to_main))
            for r in range(4)
        ]
        for p in procs:
            p.start()
        blobs = [None] * 4
        for _ in range(4):
            r, b = q_to_main.get(timeout=120)
            blobs[r] = b
        for r in range(4):
            q_to_ranks[r].put(blobs)
        per_rank = {}
        for _ in range(4):
            r, res = q_to_main.get(timeout=180)
            per_rank[r] = res
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0, f"TP4 verify worker failed (flag={flag}, exit={p.exitcode})"
        # All 4 ranks must agree bit-exactly
        for r in range(1, 4):
            assert per_rank[r] == per_rank[0], f"TP4 rank {r} diverged from rank 0 (flag={flag})"
        all_mode_results[flag] = per_rank[0]

    assert all_mode_results["1"] == all_mode_results["0"], (
        "TP4 async/graph verify_filtered diverged from baseline!"
    )
