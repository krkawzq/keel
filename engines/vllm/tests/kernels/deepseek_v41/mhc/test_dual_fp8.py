# SPDX-License-Identifier: Apache-2.0
"""Dual FP8 epilogues and downstream router and LM head projections."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.dspark import KeelDSparkDraftModel
from vllm.keel.models.deepseek_v41.mhc import (
    MhcPingPongBuffers,
    has_native_mhc_fp8_tok_epilogue,
)

pytestmark = pytest.mark.gpu

H = 5120
E_MAIN = 384
K_MAIN = 6
E_DRAFT = 128
K_DRAFT = 3
TP4 = 4
I_LOCAL_TP4 = 2304 // TP4  # 576
I_SHARED_TP4 = 512
VOCAB_TP4 = 32320

requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("mhc_fused_post_pre")
        and ops.has_native_op("moe_shared_mlp_prequant_k128")
        and ops.has_native_op("moe_fp4_routed")
        and ops.has_native_op("moe_router_topk")
        and ops.has_native_op("lm_head_forward")
        and ops.has_native_op("dspark_fp8_linear")
        and ops.has_native_op("attn_prealign_e8m0_k128")
    ),
    reason="Requires Hopper (SM90+) GPU with native ops",
)


def _ref_router_topk(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    scoring_func: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = hidden.float() @ weight.float().t()
    if scoring_func == "sqrtsoftplus":
        scores = torch.sqrt(torch.nn.functional.softplus(logits))
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        raise ValueError(scoring_func)
    sel_scores = scores + bias.float().unsqueeze(0) if bias is not None else scores
    _, topk_ids = torch.topk(sel_scores, k=top_k, dim=-1, sorted=True)
    topk_w = scores.gather(1, topk_ids)
    if renormalize:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * routed_scaling_factor
    return topk_w, topk_ids.to(torch.int32)


def _dequant_e8m0_blk32(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    N, K = w_fp8.shape
    exp = (scale_u8.to(torch.int32) - 127).to(torch.float32)
    sc = torch.exp2(exp)
    if sc.shape[0] == N // 32:
        sc = sc.repeat_interleave(32, dim=0)
    sc = sc.repeat_interleave(32, dim=1)
    return w_fp8.float() * sc


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(
        torch.dot(af, bf) / (af.norm().clamp(min=1e-12) * bf.norm().clamp(min=1e-12))
    )


def _make_fp4_weights(
    E: int, tp_size: int, device: torch.device, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    i_local = 2304 // tp_size
    w13_u8 = torch.randint(
        0, 256, (E, 2 * i_local, H // 2), dtype=torch.uint8, device=device, generator=gen
    )
    # Keep scales modest (~2^-12..2^-6) so random weights never overflow FP16/BF16.
    w13s_u8 = torch.randint(
        115, 121, (E, 2 * i_local, H // 32), dtype=torch.uint8, device=device, generator=gen
    )
    w2_u8 = torch.randint(
        0, 256, (E, H, i_local // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2s_u8 = torch.randint(
        115, 121, (E, H, i_local // 32), dtype=torch.uint8, device=device, generator=gen
    )
    return torch.ops.keel_deepseek_v41.moe_fp4_pack_weights(w13_u8, w13s_u8, w2_u8, w2s_u8, tp_size)


# ==============================================================================
# 1. mHC ffn_entry Dual FP8 Epilogue -> SharedMLP + FP4 High-T MoE
# ==============================================================================


@requires_sm90
@pytest.mark.parametrize("norm_only", [True, False])
def test_mhc_dual_fp8_epilogue_bit_exact_parity(norm_only: bool) -> None:
    assert has_native_mhc_fp8_tok_epilogue()
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1506 + int(norm_only))
    kops = torch.ops.keel_deepseek_v41

    rms_w = (torch.randn(H, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=device, generator=gen) * 0.01
    hc_scale = torch.randn(3, dtype=torch.float32, device=device, generator=gen) * 0.1 + 0.5
    hc_base = torch.randn(24, dtype=torch.float32, device=device, generator=gen) * 0.1

    w13_fp8_raw = torch.randn(2 * I_SHARED_TP4, H, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    w13_sc_raw = torch.randint(
        118, 124, ((2 * I_SHARED_TP4) // 32, H // 32), dtype=torch.uint8, device=device, generator=gen
    )
    w2_fp8_raw = torch.randn(H, I_SHARED_TP4, device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    w2_sc_raw = torch.randint(
        118, 124, (H // 32, I_SHARED_TP4 // 32), dtype=torch.uint8, device=device, generator=gen
    )
    w13_fp8, w13_sc = kops.attn_prealign_e8m0_k128(w13_fp8_raw, w13_sc_raw)
    w2_fp8, w2_sc = kops.attn_prealign_e8m0_k128(w2_fp8_raw, w2_sc_raw)

    b1_w13, b1_w2 = _make_fp4_weights(E_MAIN, TP4, device, gen)
    kops.moe_fp4_prepare(TP4, 512, True)

    for T in [64, 80, 160, 256, 320, 384, 512]:
        x = torch.randn(T, H, device=device, generator=gen).to(torch.bfloat16)
        residual = torch.randn(T, 4, H, device=device, generator=gen).to(torch.bfloat16)
        post_mix = torch.rand(T, 4, dtype=torch.float32, device=device, generator=gen) * 0.5
        res_mix = torch.softmax(
            torch.randn(T, 4, 4, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        pre_mix = torch.softmax(
            torch.randn(T, 4, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        res_base = torch.empty_like(residual)
        res_fuse = torch.empty_like(residual)
        ffn_base = torch.empty(T, H, dtype=torch.bfloat16, device=device)
        ffn_fuse = torch.empty(T, H, dtype=torch.bfloat16, device=device)
        pm_b, rm_b, npm_b = (
            torch.empty_like(post_mix),
            torch.empty_like(res_mix),
            torch.empty_like(pre_mix),
        )
        pm_f, rm_f, npm_f = (
            torch.empty_like(post_mix),
            torch.empty_like(res_mix),
            torch.empty_like(pre_mix),
        )

        t_aligned = ((T + 127) // 128) * 128
        fp8_k128 = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=device)
        sc_k128 = torch.empty(H // 128, t_aligned, dtype=torch.float32, device=device)
        fp8_tok = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=device)
        sc_tok = torch.empty(T, dtype=torch.float32, device=device)

        kops.mhc_fused_post_pre(
            x, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, rms_w,
            residual_out=res_base, normed_out=ffn_base,
            post_mix_out=pm_b, res_mix_out=rm_b, next_pre_mix_out=npm_b,
            norm_only=norm_only,
        )
        kops.mhc_fused_post_pre(
            x, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, rms_w,
            residual_out=res_fuse, normed_out=ffn_fuse,
            post_mix_out=pm_f, res_mix_out=rm_f, next_pre_mix_out=npm_f,
            norm_only=norm_only,
            fp8_out=fp8_k128, fp8_scale_out=sc_k128,
            fp8_tok_out=fp8_tok, fp8_tok_scale_out=sc_tok,
        )

        if not norm_only:
            assert torch.equal(res_base, res_fuse), f"residual mismatch at T={T}"
        assert torch.equal(ffn_base, ffn_fuse), f"ffn_in mismatch at T={T}"

        sh_base = kops.moe_shared_mlp_small_t(
            ffn_base, w13_fp8, w13_sc, w2_fp8, w2_sc, 10.0, None, False
        )
        sh_fuse = kops.moe_shared_mlp_prequant_k128(
            fp8_k128, sc_k128, w13_fp8, w13_sc, w2_fp8, w2_sc, 10.0, None, False
        )
        assert torch.isfinite(sh_fuse.float()).all()
        assert torch.equal(sh_base, sh_fuse), (
            f"SharedMLP prequant mismatch at T={T}: "
            f"max_diff={(sh_base - sh_fuse).abs().max().item()}"
        )

        topk_ids = torch.randint(
            0, E_MAIN, (T, K_MAIN), dtype=torch.int32, device=device, generator=gen
        )
        topk_w = torch.softmax(
            torch.randn(T, K_MAIN, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        moe_base = kops.moe_fp4_routed(
            ffn_base, topk_w, topk_ids, b1_w13, b1_w2, TP4, E_MAIN, None, 0, None, None
        )
        moe_fuse = kops.moe_fp4_routed(
            ffn_fuse, topk_w, topk_ids, b1_w13, b1_w2, TP4, E_MAIN, None, 0, fp8_tok, sc_tok
        )
        assert torch.isfinite(moe_fuse.float()).all()
        assert torch.equal(moe_base, moe_fuse), (
            f"FP4 MoE prequant mismatch at T={T}: "
            f"max_diff={(moe_base - moe_fuse).abs().max().item()}"
        )


@requires_sm90
def test_ping_pong_fp8_tok_buffers_and_cudagraph() -> None:
    device = torch.device("cuda")
    kops = torch.ops.keel_deepseek_v41

    pp = MhcPingPongBuffers(rows=320, hc_mult=4, hidden_size=H, dtype=torch.bfloat16, device=device)
    tok_bufs = pp.fp8_tok_buffers()
    assert tok_bufs is not None
    fp8_tok, sc_tok = tok_bufs
    assert fp8_tok.shape == (320, H) and fp8_tok.dtype == torch.uint8
    assert sc_tok.shape == (320,) and sc_tok.dtype == torch.float32
    tok_bufs2 = pp.fp8_tok_buffers()
    assert tok_bufs2 is not None
    assert tok_bufs2[0] is fp8_tok and tok_bufs2[1] is sc_tok

    pp_small = MhcPingPongBuffers(
        rows=80, hc_mult=4, hidden_size=H, dtype=torch.bfloat16, device=device
    )
    assert pp_small.fp8_tok_buffers() is None

    # CUDA Graph capture + 20 replays across T=160, 320, 512
    gen = torch.Generator(device=device).manual_seed(15060)
    rms_w = (torch.randn(H, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=device, generator=gen) * 0.01
    hc_scale = torch.randn(3, dtype=torch.float32, device=device, generator=gen) * 0.1 + 0.5
    hc_base = torch.randn(24, dtype=torch.float32, device=device, generator=gen) * 0.1
    w13_fp8, w13_sc = kops.attn_prealign_e8m0_k128(
        torch.randn(2 * I_SHARED_TP4, H, device=device, generator=gen).to(torch.float8_e4m3fn),
        torch.randint(118, 124, ((2 * I_SHARED_TP4) // 32, H // 32), dtype=torch.uint8, device=device, generator=gen),
    )
    w2_fp8, w2_sc = kops.attn_prealign_e8m0_k128(
        torch.randn(H, I_SHARED_TP4, device=device, generator=gen).to(torch.float8_e4m3fn),
        torch.randint(118, 124, (H // 32, I_SHARED_TP4 // 32), dtype=torch.uint8, device=device, generator=gen),
    )
    b1_w13, b1_w2 = _make_fp4_weights(E_DRAFT, TP4, device, gen)
    kops.moe_fp4_prepare(TP4, 512, True)

    for T in [160, 320, 512]:
        x = torch.randn(T, H, device=device, generator=gen).to(torch.bfloat16)
        residual = torch.randn(T, 4, H, device=device, generator=gen).to(torch.bfloat16)
        post_mix = torch.rand(T, 4, dtype=torch.float32, device=device, generator=gen) * 0.5
        res_mix = torch.softmax(
            torch.randn(T, 4, 4, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        pre_mix = torch.softmax(
            torch.randn(T, 4, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        res_out = torch.empty_like(residual)
        ffn_in = torch.empty(T, H, dtype=torch.bfloat16, device=device)
        pm_out, rm_out, npm_out = (
            torch.empty_like(post_mix),
            torch.empty_like(res_mix),
            torch.empty_like(pre_mix),
        )
        t_al = ((T + 127) // 128) * 128
        fp8_k128 = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=device)
        sc_k128 = torch.empty(H // 128, t_al, dtype=torch.float32, device=device)
        fp8_t = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=device)
        sc_t = torch.empty(T, dtype=torch.float32, device=device)
        topk_ids = torch.randint(
            0, E_DRAFT, (T, K_DRAFT), dtype=torch.int32, device=device, generator=gen
        )
        topk_w = torch.softmax(
            torch.randn(T, K_DRAFT, dtype=torch.float32, device=device, generator=gen), dim=-1
        )
        sh_out = torch.empty(T, H, dtype=torch.bfloat16, device=device)
        moe_dst = torch.empty(T * K_DRAFT, H, dtype=torch.float32, device=device)

        def _step() -> None:
            kops.mhc_fused_post_pre(
                x, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, rms_w,
                residual_out=res_out, normed_out=ffn_in,
                post_mix_out=pm_out, res_mix_out=rm_out, next_pre_mix_out=npm_out,
                norm_only=True,
                fp8_out=fp8_k128, fp8_scale_out=sc_k128,
                fp8_tok_out=fp8_t, fp8_tok_scale_out=sc_t,
            )
            kops.moe_shared_mlp_prequant_k128(
                fp8_k128, sc_k128, w13_fp8, w13_sc, w2_fp8, w2_sc, 10.0, sh_out, False
            )
            moe_out = kops.moe_fp4_routed(
                ffn_in, topk_w, topk_ids, b1_w13, b1_w2, TP4, E_DRAFT, None, 0, fp8_t, sc_t
            )
            moe_dst.copy_(moe_out)

        # Warmup eager + reference snapshot
        for _ in range(3):
            _step()
        torch.cuda.synchronize()
        ref_sh = sh_out.clone()
        ref_moe = moe_dst.clone()

        sh_out.zero_()
        moe_dst.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _step()
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(sh_out, ref_sh), f"CG SharedMLP mismatch at T={T}"
        assert torch.equal(moe_dst, ref_moe), (
            f"CG FP4 MoE mismatch at T={T}: max_diff={(moe_dst - ref_moe).abs().max().item()}"
        )


# ==============================================================================
# 2. Router WGMMA Extended to T=65..256
# ==============================================================================


@requires_sm90
@pytest.mark.parametrize(
    "E,K,scoring_func",
    [(E_MAIN, K_MAIN, "sqrtsoftplus"), (E_DRAFT, K_DRAFT, "sigmoid")],
)
def test_router_wgmma_t65_to_256_parity_and_cudagraph(
    E: int, K: int, scoring_func: str
) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1507 + E)
    kops = torch.ops.keel_deepseek_v41

    w_gate = (torch.randn(E, H, device=device, generator=gen) * 0.05).to(torch.bfloat16)
    bias = torch.randn(E, dtype=torch.float32, device=device, generator=gen) * 0.05

    for T in [65, 80, 96, 128, 160, 200, 256, 320]:
        x = (torch.randn(T, H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        ref_w, ref_ids = _ref_router_topk(x, w_gate, bias, K, True, 1.5, scoring_func)
        got_w, got_ids = kops.moe_router_topk(x, w_gate, bias, K, True, 1.5, scoring_func)
        # Allow tiny BF16 tie differences at most in 0.5% of slots, though typically 100% exact
        id_match = (got_ids == ref_ids).float().mean().item()
        assert id_match >= 0.995, f"Router ID mismatch at E={E}, T={T}: match={id_match:.4f}"
        exact_rows = (got_ids == ref_ids).all(dim=-1)
        if exact_rows.any():
            w_diff = (got_w[exact_rows] - ref_w[exact_rows]).abs().max().item()
            assert w_diff < 2e-3, f"Router weight diff at E={E}, T={T}: {w_diff}"

    # CUDA Graph replay determinism at T=80 and T=160
    for T in [80, 160]:
        x = (torch.randn(T, H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        ref_w, ref_ids = kops.moe_router_topk(x, w_gate, bias, K, True, 1.5, scoring_func)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_w, cg_ids = kops.moe_router_topk(x, w_gate, bias, K, True, 1.5, scoring_func)
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_ids, ref_ids)
        assert torch.equal(cg_w, ref_w)


# ==============================================================================
# 3. LM Head kWgmSwap80, Odd-M-Tile 257..384, Greedy T=320
# ==============================================================================


@requires_sm90
def test_lm_head_odd_tile_and_swap80_parity_and_cudagraph() -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1503)
    kops = torch.ops.keel_deepseek_v41

    w = (torch.randn(VOCAB_TP4, H, device=device, generator=gen) * 0.04).to(torch.bfloat16)
    norm_w = (torch.randn(H, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)

    for T in [1, 64, 80, 128, 160, 256, 260, 288, 320, 352, 384, 512]:
        x = (torch.randn(T, H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        logits = kops.lm_head_forward(x, w, None)
        arg_val, arg_idx = kops.lm_head_local_argmax(x, w, 0)

        # Reference FP32 GEMM
        ref = torch.mm(x.float(), w.float().t())
        max_err = (logits - ref).abs().max().item()
        assert max_err < 0.05, f"LM Head logits err at T={T}: {max_err}"

        # Exact self-consistency between full logits and fused argmax
        ref_val, ref_idx = logits.max(dim=-1)
        assert torch.equal(arg_idx, ref_idx.to(torch.int32)), f"argmax idx mismatch at T={T}"
        assert (arg_val - ref_val).abs().max().item() == 0.0, f"argmax val mismatch at T={T}"

    # Also verify fused rmsnorm_lm_head + rmsnorm_lm_head_local_argmax at key T cliffs
    for T in [80, 260, 320, 384]:
        x = (torch.randn(T, H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        logits = kops.rmsnorm_lm_head(x, norm_w, 1e-6, w, None)
        arg_val, arg_idx = kops.rmsnorm_lm_head_local_argmax(x, norm_w, 1e-6, w, 0)
        ref_val, ref_idx = logits.max(dim=-1)
        assert torch.equal(arg_idx, ref_idx.to(torch.int32)), f"rmsnorm argmax mismatch at T={T}"
        assert (arg_val - ref_val).abs().max().item() == 0.0

        # CUDA Graph capture + 20 replays
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_logits = kops.lm_head_forward(x, w, None)
            cg_val, cg_idx = kops.lm_head_local_argmax(x, w, 0)
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        expected_logits = kops.lm_head_forward(x, w, None)
        assert torch.equal(cg_logits, expected_logits), f"CG logits mismatch at T={T}"
        assert torch.equal(cg_idx, expected_logits.argmax(dim=-1).to(torch.int32))
        assert (cg_val - expected_logits.max(dim=-1).values).abs().max().item() == 0.0


# ==============================================================================
# 4. DSpark Edge Ops K128 Prealign & Cutoff Removal
# ==============================================================================


@requires_sm90
def test_dspark_prealign_k128_parity_and_cudagraph() -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1508)
    kops = torch.ops.keel_deepseek_v41

    # main_proj: [5120, 15360] + RMSNorm (MXFP8 32x32 block scales)
    w_main_raw = torch.randn(H, 3 * H, device=device, generator=gen).to(torch.float8_e4m3fn)
    s_main_raw = torch.randint(
        118, 124, (H // 32, (3 * H) // 32), dtype=torch.uint8, device=device, generator=gen
    )
    w_main_al, s_main_al = kops.attn_prealign_e8m0_k128(w_main_raw, s_main_raw)
    w_main_ref = _dequant_e8m0_blk32(w_main_raw, s_main_raw)
    main_norm_w = (torch.randn(H, device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)

    # context_wkv_proj: [1536, 5120] (MXFP8 32x32 block scales)
    w_ctx_raw = torch.randn(1536, H, device=device, generator=gen).to(torch.float8_e4m3fn)
    s_ctx_raw = torch.randint(
        118, 124, (1536 // 32, H // 32), dtype=torch.uint8, device=device, generator=gen
    )
    w_ctx_al, s_ctx_al = kops.attn_prealign_e8m0_k128(w_ctx_raw, s_ctx_raw)
    w_ctx_ref = _dequant_e8m0_blk32(w_ctx_raw, s_ctx_raw)

    for T in [1, 16, 64, 80, 160, 320, 384, 512]:
        aux = (torch.randn(T, 3 * H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        out_al = kops.dspark_fp8_linear(aux, w_main_al, s_main_al, main_norm_w, 1e-6)
        out_raw = kops.dspark_fp8_linear(aux, w_main_raw, s_main_raw, main_norm_w, 1e-6)
        out_ref = _ref_rmsnorm(aux.float() @ w_main_ref.t(), main_norm_w, 1e-6)
        assert torch.isfinite(out_al.float()).all()
        if T >= 80:
            assert torch.equal(out_al, out_raw), f"main_proj prealign vs raw diff at T={T}"
        assert _cos_sim(out_al, out_ref) >= 0.997, f"main_proj cos_sim low at T={T}"

        mx = (torch.randn(T, H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        ctx_al = kops.dspark_fp8_linear(mx, w_ctx_al, s_ctx_al, None, 1e-6)
        ctx_raw = kops.dspark_fp8_linear(mx, w_ctx_raw, s_ctx_raw, None, 1e-6)
        ctx_ref = (mx.float() @ w_ctx_ref.t()).to(torch.bfloat16)
        assert torch.isfinite(ctx_al.float()).all()
        if T >= 80:
            assert torch.equal(ctx_al, ctx_raw), f"ctx_proj prealign vs raw diff at T={T}"
        assert _cos_sim(ctx_al, ctx_ref) >= 0.997, f"ctx_proj cos_sim low at T={T}"

    # Verify KeelDSparkDraftModel.snapshot_small_t_fp8_weights + cutoff removal
    class _FakeFp8Linear(nn.Module):
        def __init__(self, w: torch.Tensor, s: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.weight_scale_inv = nn.Parameter(s, requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Should use native dspark_fp8_linear, not Python fallback")

    class _FakeNorm(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.variance_epsilon = 1e-6

    stub = object.__new__(KeelDSparkDraftModel)
    nn.Module.__init__(stub)
    stub.cfg = types.SimpleNamespace(
        hidden_size=H, dspark_target_layer_ids=(1, 2, 3), rms_norm_eps=1e-6
    )
    stub.num_draft_layers = 3
    stub.main_proj = _FakeFp8Linear(w_main_raw, s_main_raw)
    stub.context_wkv_proj = _FakeFp8Linear(w_ctx_raw, s_ctx_raw)
    stub.main_norm = _FakeNorm(main_norm_w)
    stub._small_t_context_wkv = None
    stub._small_t_main_proj = None

    stub.snapshot_small_t_fp8_weights()
    assert stub._small_t_main_proj is not None
    assert stub._small_t_context_wkv is not None
    assert stub._small_t_main_proj[1].dtype == torch.float32
    assert stub._small_t_main_proj[1].shape == ((3 * H) // 128, H // 32)
    assert stub._small_t_context_wkv[1].dtype == torch.float32
    assert stub._small_t_context_wkv[1].shape == (H // 128, 1536 // 32)

    for T in [1, 80, 160, 320, 512]:
        aux = (torch.randn(T, 3 * H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        main_x = stub.combine_target_aux(aux)
        assert main_x.shape == (T, H) and torch.isfinite(main_x.float()).all()
        ctx_wkv = stub._project_context_wkv(main_x)
        assert ctx_wkv.shape == (T, 1536) and torch.isfinite(ctx_wkv.float()).all()

    # CUDA Graph replay at T=80, 160, 320, 512
    for T in [80, 160, 320, 512]:
        aux = (torch.randn(T, 3 * H, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        ref_m = stub.combine_target_aux(aux)
        ref_c = stub._project_context_wkv(ref_m)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_m = stub.combine_target_aux(aux)
            cg_c = stub._project_context_wkv(cg_m)
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_m, ref_m), f"DSpark CG main_proj mismatch at T={T}"
        assert torch.equal(cg_c, ref_c), f"DSpark CG ctx_wkv mismatch at T={T}"
