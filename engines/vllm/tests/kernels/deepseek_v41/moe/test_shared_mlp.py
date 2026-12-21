# SPDX-License-Identifier: Apache-2.0
"""Shared MLP accuracy and inactive tail isolation."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.native import has_native_ops
from vllm.keel.models.deepseek_v41 import ops

_HAS_MOE = has_native_ops("moe_shared_mlp_small_t", "moe_fp4_router_prep", "moe_fp4_routed_prepped")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _HAS_MOE,
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 MoE ops",
    ),
]


def _ref_shared_mlp(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_dn: torch.Tensor,
    s_dn: torch.Tensor,
    swiglu_limit: float,
    out_fp32: bool,
) -> torch.Tensor:
    i_local = w_gu.shape[0] // 2

    def _deq(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        wf = w.view(torch.float8_e4m3fn).float()
        if s.dtype in (torch.uint8, torch.float8_e8m0fnu):
            sf = torch.ldexp(
                torch.ones_like(s, dtype=torch.float32),
                s.view(torch.uint8).to(torch.int32) - 127,
            )
        else:
            sf = s.float()
        sf = sf.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
        return wf * sf

    wgu_f = _deq(w_gu, s_gu)
    wdn_f = _deq(w_dn, s_dn)
    gu = (x.float() @ wgu_f.t()).bfloat16().float()
    g, u = gu[:, :i_local], gu[:, i_local:]
    if swiglu_limit > 0.0:
        g = g.clamp(max=swiglu_limit)
        u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
    h = (F.silu(g) * u).bfloat16().float()
    out = h @ wdn_f.t()
    return out if out_fp32 else out.bfloat16()


@pytest.mark.parametrize("i_local", [576, 288])
@pytest.mark.parametrize("scale_kind", ["e8m0", "fp32"])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_shared_mlp_accuracy_and_poisoned_tail(
    i_local: int, scale_kind: str, out_fp32: bool
) -> None:
    """Verify SMEM-MMA, scalar, preloaded-MMA, and QGMMA shared MLP paths across T=1..128."""
    device = torch.device("cuda")
    h_dim = 5120
    torch.manual_seed(11000 + i_local + (1 if scale_kind == "fp32" else 0))

    w_gu = (torch.randn(2 * i_local, h_dim, device=device) * 0.4).to(
        torch.float8_e4m3fn
    ).contiguous()
    w_dn = (torch.randn(h_dim, i_local, device=device) * 0.4).to(
        torch.float8_e4m3fn
    ).contiguous()
    if scale_kind == "e8m0":
        s_gu = (
            torch.randint(120, 127, (2 * i_local // 32, h_dim // 32), dtype=torch.uint8, device=device)
            .view(torch.float8_e8m0fnu)
            .contiguous()
        )
        s_dn = (
            torch.randint(120, 127, (h_dim // 32, i_local // 32), dtype=torch.uint8, device=device)
            .view(torch.float8_e8m0fnu)
            .contiguous()
        )
    else:
        s_gu = (torch.rand(2 * i_local // 32, h_dim // 32, dtype=torch.float32, device=device) * 0.1 + 0.05).contiguous()
        s_dn = (torch.rand(h_dim // 32, i_local // 32, dtype=torch.float32, device=device) * 0.1 + 0.05).contiguous()

    for T in (1, 2, 5, 8, 16, 32, 40, 64, 128):
        x_full = torch.full((T + 7, h_dim), float("nan"), dtype=torch.bfloat16, device=device)
        x_full[T + 2 : T + 5].fill_(float("inf"))
        x_full[:T].copy_(torch.randn(T, h_dim, dtype=torch.bfloat16, device=device) * 0.25)
        x = x_full[:T]

        out1 = ops.moe_shared_mlp_small_t(
            x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=7.0, out_fp32=out_fp32
        )
        out_pre = torch.empty(
            (T, h_dim), dtype=torch.float32 if out_fp32 else torch.bfloat16, device=device
        )
        ret = ops.moe_shared_mlp_small_t(
            x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=7.0, out=out_pre, out_fp32=out_fp32
        )
        assert ret.data_ptr() == out_pre.data_ptr()
        assert torch.isfinite(out1).all(), f"Non-finite output I={i_local} T={T} scale={scale_kind}"
        assert torch.equal(out1, out_pre), f"Nondeterministic shared MLP I={i_local} T={T}"

        ref = _ref_shared_mlp(x, w_gu, s_gu, w_dn, s_dn, 7.0, out_fp32)
        cos = F.cosine_similarity(
            out1.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        # QGMMA (T>=65 or TP4 T>=33) uses FP8 activation quant; BF16/scalar paths are tighter.
        min_cos = 0.997 if (T >= 33 and (i_local > 384 or T >= 65)) else 0.9998
        assert cos > min_cos, f"Shared MLP accuracy I={i_local} T={T} scale={scale_kind}: cos={cos}"


@pytest.mark.parametrize("i_local", [576, 288])
@pytest.mark.parametrize("T", [1, 5, 8, 16, 40, 64])
def test_shared_mlp_55_replay_cg_determinism(i_local: int, T: int) -> None:
    """55-replay CUDA Graph determinism for all Shared MLP dispatch regimes."""
    device = torch.device("cuda")
    h_dim = 5120
    torch.manual_seed(12000 + i_local + T)
    w_gu = (torch.randn(2 * i_local, h_dim, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    w_dn = (torch.randn(h_dim, i_local, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.randint(120, 127, (2 * i_local // 32, h_dim // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()
    s_dn = torch.randint(120, 127, (h_dim // 32, i_local // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()
    x = (torch.randn(T, h_dim, dtype=torch.bfloat16, device=device) * 0.25).contiguous()

    ref = ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
    torch.cuda.synchronize()

    out_buf = torch.empty_like(ref)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0, out=out_buf)
    torch.cuda.synchronize()

    for rep in range(55):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, ref), f"Shared MLP CG det mismatch rep={rep} I={i_local} T={T}"


@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("T", [1, 2, 5, 8, 16, 32])
def test_router_fused_tail_bit_exact(E: int, K: int, scoring_func: str, T: int) -> None:
    """Single-kernel FusedTail=true moe_router_topk must be bit-exact with router_prep."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    h_dim = 5120
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(T), dtype=torch.uint8, device=device)

    torch.manual_seed(13000 + E + T)
    x_full = torch.full((T + 5, h_dim), float("nan"), dtype=torch.bfloat16, device=device)
    x_full[:T].copy_(torch.randn(T, h_dim, dtype=torch.bfloat16, device=device) * 0.3)
    x = x_full[:T]
    gw = (torch.randn(E, h_dim, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    for use_bias in (True, False):
        b = bias if use_bias else None
        tw_r, ti_r = ops.moe_router_topk(x, gw, b, top_k=K, scoring_func=scoring_func)
        tw_p, ti_p = ns.moe_fp4_router_prep(
            x, gw, b, K, True, 1.5, scoring_func, scratch
        )
        assert torch.equal(ti_r, ti_p), f"Router topk_ids mismatch E={E} T={T} fn={scoring_func}"
        assert torch.equal(tw_r, tw_p), f"Router topk_weights mismatch E={E} T={T} fn={scoring_func}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_decode3_adaptive_evict_and_noinline_fused_combine(tp: int, E: int, K: int) -> None:
    """Verify adaptive evict-first (T<=160 vs T>160) & __noinline__ fused combine across T=1..640."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    h_dim = 5120
    i_local = 2304 // tp
    t_list = (1, 5, 8, 16, 40, 128, 160, 320, 640)
    max_t = max(t_list)

    ops.moe_fp4_prepare(tp, max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)

    torch.manual_seed(14000 + tp * 10 + E)
    w13 = torch.randint(0, 256, (E, 2 * i_local, h_dim // 2), dtype=torch.uint8, device=device)
    w13_s = torch.randint(120, 126, (E, 2 * i_local, h_dim // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, h_dim, i_local // 2), dtype=torch.uint8, device=device)
    w2_s = torch.randint(120, 126, (E, h_dim, i_local // 32), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    del w13, w13_s, w2, w2_s

    gw = (torch.randn(E, h_dim, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    for T in t_list:
        x = (torch.randn(T, h_dim, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        sh = (torch.randn(T, h_dim, dtype=torch.bfloat16, device=device) * 0.2).contiguous()
        tw, ti = ns.moe_fp4_router_prep(x, gw, bias, K, True, 1.5, "sqrtsoftplus", scratch)
        slots = ns.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, False, False
        )
        ref = ops.moe_combine_slots(slots, ti, sh)
        got = ns.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, sh, None, True, False
        )
        hight_min_t = (80 if tp == 4 else 192) if E == 384 else (240 if tp == 4 else 256)
        if T < hight_min_t:
            assert torch.equal(got, ref), f"Bit mismatch tp={tp} E={E} T={T}"
        else:
            # High-T B1->FP8 uses BF16 intermediate slots for fused_combine=True
            # vs FP32 slots for fused_combine=False (<= 1 BF16 ULP rounding difference).
            g32, r32 = got.float(), ref.float()
            cos = torch.nn.functional.cosine_similarity(g32.flatten(), r32.flatten(), dim=0).item()
            rel = (g32 - r32).norm().item() / max(r32.norm().item(), 1e-6)
            assert cos >= 0.99995 and rel <= 0.005, (
                f"High-T BF16/FP32 slot parity mismatch tp={tp} E={E} T={T}: cos={cos:.6f} rel={rel:.6f}"
            )
            got2 = ns.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, sh, None, True, False
            )
            assert torch.equal(got, got2), f"High-T fused_combine non-deterministic tp={tp} E={E} T={T}"


@pytest.mark.parametrize("i_local", [576, 288])
@pytest.mark.parametrize("T", [1, 5, 8, 16, 40])
def test_shared_mlp_pdl_chain_coherence(i_local: int, T: int) -> None:
    """Verify Shared MLP strictly obeys PDL coherence after mhc_fused_post_pre."""
    if not ops.has_native_mhc():
        pytest.skip("native mHC required for PDL chain test")
    device = torch.device("cuda")
    h_dim = 5120
    torch.manual_seed(15000 + i_local + T)

    res = torch.randn((T, 4, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    pm = torch.rand((T, 4), dtype=torch.float32, device=device)
    rm = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).expand(T, 4, 4).contiguous()
    prem = torch.rand((T, 4), dtype=torch.float32, device=device)
    hfn = torch.randn((24, 20480), dtype=torch.float32, device=device) * 0.01
    hsc = torch.ones((3,), dtype=torch.float32, device=device) * 0.1
    hbs = torch.zeros((24,), dtype=torch.float32, device=device)
    nw = torch.ones((h_dim,), dtype=torch.bfloat16, device=device)

    x_a = torch.randn((T, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    x_b = torch.randn((T, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    w_gu = (torch.randn(2 * i_local, h_dim, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    w_dn = (torch.randn(h_dim, i_local, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.randint(120, 127, (2 * i_local // 32, h_dim // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()
    s_dn = torch.randint(120, 127, (h_dim // 32, i_local // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()

    _, _, _, n_a, _, _ = ops.mhc_fused_post_pre(
        x_a, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
    )
    torch.cuda.synchronize()
    ref_a = ops.moe_shared_mlp_small_t(n_a, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
    _, _, _, n_b, _, _ = ops.mhc_fused_post_pre(
        x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
    )
    torch.cuda.synchronize()
    ref_b = ops.moe_shared_mlp_small_t(n_b, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
    torch.cuda.synchronize()

    for _ in range(30):
        _, _, _, na, _, _ = ops.mhc_fused_post_pre(
            x_a, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        out_a = ops.moe_shared_mlp_small_t(na, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        _, _, _, nb, _, _ = ops.mhc_fused_post_pre(
            x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        out_b = ops.moe_shared_mlp_small_t(nb, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        assert torch.equal(out_a, ref_a)
        assert torch.equal(out_b, ref_b)
