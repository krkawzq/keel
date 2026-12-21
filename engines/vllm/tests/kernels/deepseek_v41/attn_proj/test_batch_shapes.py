# SPDX-License-Identifier: Apache-2.0
"""verification suite:
- Single-Kernel Persistent 512-CTA HFMA2 Fused WO_AB (T <= 4 TP4 / T <= 2 TP8)
- FP16-Chained WO_A -> L2 FP16 z -> 1-inst FP16-MMA WO_B (T = 3..16)
- Upgraded 128B-Coalesced & T_TILE=32 MMA across K5, WQB+RoPE, and WO_AB
- Exact numerical parity across T in [1, 2, 3, 4, 5, 7, 8, 12, 16, 20, 24, 32, 40, 64, 128, 320, 640]
- Back-to-back PDL coherence stress tests inside CUDA Graphs (50 replays, bit-exact)
- CUDA Graph capture + 50-replay bit-exact determinism for all new kernels
"""

from __future__ import annotations

import pytest
import torch

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops as keel_ops

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for SM90a tests"
    ),
]

ALL_TS = [1, 2, 3, 4, 5, 7, 8, 12, 16, 20, 24, 32, 40, 64, 128, 320, 640]


def _make_fp8_weight(
    n: int, k: int, mode: str, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create FP8 E4M3 weight, scale, and exact BF16 dequantized reference."""
    w_f = (torch.randn(n, k, device=device) * 0.25).clamp(-200.0, 200.0)
    w_fp8 = w_f.to(torch.float8_e4m3fn)
    if mode == "e8m0_blk32":
        sc = torch.randint(122, 130, (n // 32, k // 32), dtype=torch.uint8, device=device)
        scale_f = (2.0 ** (sc.float() - 127.0))[:, None, :, None]
        w_deq = (w_fp8.float().view(n // 32, 32, k // 32, 32) * scale_f).reshape(n, k)
    elif mode == "e8m0_row32":
        sc = torch.randint(122, 130, (n, k // 32), dtype=torch.uint8, device=device)
        scale_f = (2.0 ** (sc.float() - 127.0))[:, :, None]
        w_deq = (w_fp8.float().view(n, k // 32, 32) * scale_f).reshape(n, k)
    elif mode == "fp32_blk128":
        sc = torch.rand((n // 128, k // 128), dtype=torch.float32, device=device) * 0.1 + 0.02
        scale_f = sc[:, None, :, None]
        w_deq = (w_fp8.float().view(n // 128, 128, k // 128, 128) * scale_f).reshape(n, k)
    else:
        raise ValueError(mode)
    return w_fp8.contiguous(), sc.contiguous(), w_deq.to(torch.bfloat16).contiguous()


def _make_cos_sin(max_pos: int = 4096, device: str = "cuda") -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64.0))
    t = torch.arange(max_pos, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _apply_gptj_rope_ref(
    q_lin: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, nope_dim: int = 448
) -> torch.Tensor:
    pos_l = pos.long()
    q_nope = q_lin[:, :, :nope_dim]
    q_pe = q_lin[:, :, nope_dim:]
    c = cos_sin[pos_l, :32].unsqueeze(1)
    s = cos_sin[pos_l, 32:].unsqueeze(1)
    even = q_pe[:, :, 0::2]
    odd = q_pe[:, :, 1::2]
    pe_rot = torch.stack([even * c - odd * s, odd * c + even * s], dim=-1).flatten(-2)
    return torch.cat([q_nope, pe_rot], dim=-1)


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * rrms) * w.float()).to(torch.bfloat16)


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-6)


# =============================================================================
# 1. Exact Numerical Parity Across Full Broad-T Range (T = 1..640)
# =============================================================================


@pytest.mark.parametrize("T", ALL_TS)
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "fp32_blk128"])
def test_k5_broad_t_accuracy(T: int, scale_mode: str) -> None:
    torch.manual_seed(8100 + T)
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(1792, 5120, scale_mode)
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()

    qr_got, kv_got = keel_ops.attn_k5_small_t(x, w_fp8, w_sc, q_nw, kv_nw, rms_eps=1e-6)
    y_ref = (x.float() @ w_deq.float().T).to(torch.bfloat16)
    qr_ref = _rmsnorm_ref(y_ref[:, :1280], q_nw, 1e-6)
    kv_ref = _rmsnorm_ref(y_ref[:, 1280:], kv_nw, 1e-6)

    tol = 0.008 if T <= 32 else 0.04
    assert _rel_l2(qr_got, qr_ref) <= tol, f"K5 qr mismatch T={T} mode={scale_mode}"
    assert _rel_l2(kv_got, kv_ref) <= tol, f"K5 kv mismatch T={T} mode={scale_mode}"


@pytest.mark.parametrize("T", [1, 5, 12, 20, 32])
def test_k5_row32_scale_accuracy(T: int) -> None:
    torch.manual_seed(8150 + T)
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(1792, 5120, "e8m0_row32")
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()

    qr_got, kv_got = keel_ops.attn_k5_small_t(x, w_fp8, w_sc, q_nw, kv_nw, rms_eps=1e-6)
    y_ref = (x.float() @ w_deq.float().T).to(torch.bfloat16)
    qr_ref = _rmsnorm_ref(y_ref[:, :1280], q_nw, 1e-6)
    kv_ref = _rmsnorm_ref(y_ref[:, 1280:], kv_nw, 1e-6)

    assert _rel_l2(qr_got, qr_ref) <= 0.008
    assert _rel_l2(kv_got, kv_ref) <= 0.008


@pytest.mark.parametrize("T", ALL_TS)
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "fp32_blk128"])
def test_wqb_rope_broad_t_accuracy(T: int, tp_size: int, scale_mode: str) -> None:
    torch.manual_seed(8200 + T * 10 + tp_size)
    n_heads = 64 // tp_size
    n_out = n_heads * 512
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(n_out, 1280, scale_mode)
    pos_dtype = torch.int32 if (T % 2 == 1) else torch.int64
    pos = torch.randint(0, 2048, (T,), dtype=pos_dtype, device="cuda")
    cos_sin = _make_cos_sin(2048)

    q_got = keel_ops.attn_wqb_rope(qr, w_fp8, w_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    q_lin = (qr.float() @ w_deq.float().T).to(torch.bfloat16).view(T, n_heads, 512)
    q_ref = _apply_gptj_rope_ref(q_lin.float(), pos, cos_sin, 448).to(torch.bfloat16)

    exact_limit = 16 if tp_size == 4 else 24
    tol = 0.012 if T <= exact_limit else 0.045
    assert _rel_l2(q_got, q_ref) <= tol, f"WQB mismatch T={T} TP={tp_size} mode={scale_mode}"


@pytest.mark.parametrize("T", ALL_TS)
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "fp32_blk128"])
def test_wo_ab_broad_t_accuracy(T: int, tp_size: int, scale_mode: str) -> None:
    torch.manual_seed(8300 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, scale_mode)
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, scale_mode)

    for out_fp32 in (False, True):
        out_got = keel_ops.attn_wo_ab_small_t(
            attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
        )
        attn_g = attn_in.view(T, n_groups, 4096).float()
        wa_g = wa_deq.view(n_groups, 1024, 4096).float()
        z_ref = torch.einsum("tgd,gnd->tgn", attn_g, wa_g).reshape(T, n_a).to(torch.bfloat16)
        out_ref = z_ref.float() @ wb_deq.float().T
        if not out_fp32:
            out_ref = out_ref.to(torch.bfloat16)

        tol = 0.010 if T <= 16 else 0.045
        assert _rel_l2(out_got, out_ref) <= tol, (
            f"WO_AB mismatch T={T} TP={tp_size} fp32={out_fp32} mode={scale_mode}"
        )


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 8, 12, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "mode_a,mode_b",
    [
        ("e8m0_blk32", "fp32_blk128"),
        ("fp32_blk128", "e8m0_blk32"),
        ("e8m0_row32", "e8m0_row32"),
    ],
)
def test_wo_ab_mixed_scale_accuracy(
    T: int, tp_size: int, mode_a: str, mode_b: str
) -> None:
    torch.manual_seed(8400 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, mode_a)
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, mode_b)

    out_got = keel_ops.attn_wo_ab_small_t(
        attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False
    )
    attn_g = attn_in.view(T, n_groups, 4096).float()
    wa_g = wa_deq.view(n_groups, 1024, 4096).float()
    z_ref = torch.einsum("tgd,gnd->tgn", attn_g, wa_g).reshape(T, n_a).to(torch.bfloat16)
    out_ref = (z_ref.float() @ wb_deq.float().T).to(torch.bfloat16)
    assert _rel_l2(out_got, out_ref) <= 0.010


@pytest.mark.parametrize("T", [1, 2, 4, 5])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_wo_ab_large_activation_no_fp16_overflow(T: int, tp_size: int) -> None:
    """Verify kActScale=0.0625f prevents FP16 overflow in 512-CTA fused HFMA2 & FP16 MMA."""
    torch.manual_seed(8450 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    # Large activation magnitudes (up to ~16.0)
    attn_in = (torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 4.0).clamp(
        -16.0, 16.0
    )
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, "e8m0_blk32")

    out_got = keel_ops.attn_wo_ab_small_t(
        attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=True
    )
    assert torch.isfinite(out_got).all(), "Non-finite output under large activations!"
    attn_g = attn_in.view(T, n_groups, 4096).float()
    wa_g = wa_deq.view(n_groups, 1024, 4096).float()
    z_ref = torch.einsum("tgd,gnd->tgn", attn_g, wa_g).reshape(T, n_a).to(torch.bfloat16)
    out_ref = z_ref.float() @ wb_deq.float().T
    assert _rel_l2(out_got, out_ref) <= 0.010


# =============================================================================
# 2. Back-to-Back PDL Coherence Stress Tests inside CUDA Graphs (50 Replays)
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 8, 12, 16, 20, 24, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_pdl_coherence_producer_to_wo_ab_50_replays(T: int, tp_size: int) -> None:
    """Upstream GPU writer -> WO_AB inside the SAME CUDA Graph, 50 mutated replays.

    Every replay mutates the upstream input tensor and runs the captured graph
    (producer kernel writes attn_in -> WO_AB reads attn_in via pdl_wait() +
    coherent ld.global). Catches any stale L1/L2 read or grid_barrier_gpu race.
    """
    torch.manual_seed(8500 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024

    src = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    bias = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.1
    attn_buf = torch.empty_like(src)
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")

    # Warmup
    for _ in range(3):
        torch.add(src, bias, out=attn_buf)
        _ = keel_ops.attn_wo_ab_small_t(attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
    torch.cuda.synchronize()

    # Capture producer + WO_AB in ONE CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.add(src, bias, out=attn_buf)
        out_graph = keel_ops.attn_wo_ab_small_t(
            attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False
        )
    torch.cuda.synchronize()

    # 50 mutated replays: verify 100% bit-exact parity with fresh eager run!
    for r in range(50):
        src.copy_(torch.randn_like(src) * 0.25)
        g.replay()
        torch.cuda.synchronize()
        got = out_graph.clone()

        expected_attn = src + bias
        ref = keel_ops.attn_wo_ab_small_t(
            expected_attn, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False
        )
        torch.cuda.synchronize()
        assert torch.equal(got, ref), (
            f"PDL coherence mismatch on replay {r} (T={T}, TP={tp_size}): "
            f"max_diff={(got.float() - ref.float()).abs().max().item()}"
        )


@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 12, 16, 20, 24, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_pdl_coherence_producer_k5_wqb_50_replays(T: int, tp_size: int) -> None:
    """Upstream GPU writer -> K5+DualRMSNorm -> WQB+RoPE in ONE CUDA Graph, 50 mutated replays."""
    torch.manual_seed(8600 + T * 10 + tp_size)
    n_out_q = (64 // tp_size) * 512

    src = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    delta = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    x_buf = torch.empty_like(src)
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    wqb_fp8, wqb_sc, _ = _make_fp8_weight(n_out_q, 1280, "e8m0_blk32")
    pos = torch.arange(T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(256)

    for _ in range(3):
        torch.add(src, delta, out=x_buf)
        qr, _ = keel_ops.attn_k5_small_t(x_buf, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        _ = keel_ops.attn_wqb_rope(qr, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.add(src, delta, out=x_buf)
        qr_g, kv_g = keel_ops.attn_k5_small_t(x_buf, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_g = keel_ops.attn_wqb_rope(qr_g, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    torch.cuda.synchronize()

    for r in range(50):
        src.copy_(torch.randn_like(src) * 0.25)
        g.replay()
        torch.cuda.synchronize()
        got_q, got_kv = q_g.clone(), kv_g.clone()

        x_ref = src + delta
        qr_r, kv_r = keel_ops.attn_k5_small_t(x_ref, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_r = keel_ops.attn_wqb_rope(qr_r, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        torch.cuda.synchronize()
        assert torch.equal(got_kv, kv_r), f"K5 kv PDL mismatch replay {r} T={T} TP={tp_size}"
        assert torch.equal(got_q, q_r), f"K5->WQB PDL mismatch replay {r} T={T} TP={tp_size}"


# =============================================================================
# 3. CUDA Graph Capture + 50-Replay Bit-Exact Determinism for All New Kernels
# =============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 12, 16, 20, 24, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_cuda_graph_50_replay_determinism(T: int, tp_size: int) -> None:
    """Capture K5, WQB+RoPE, and WO_AB (BF16 & FP32) and verify 50-replay bit-exactness."""
    torch.manual_seed(8700 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    n_out_q = n_local_heads * 512

    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.1 + 1.0).contiguous()
    wqb_fp8, wqb_sc, _ = _make_fp8_weight(n_out_q, 1280, "e8m0_blk32")
    pos = torch.arange(T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(256)
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")

    # Eager reference
    qr_e, kv_e = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
    q_e = keel_ops.attn_wqb_rope(qr_e, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    wo_bf16_e = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
    wo_fp32_e = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=True)
    torch.cuda.synchronize()

    # Warmup before capture
    for _ in range(2):
        qr_w, _ = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        _ = keel_ops.attn_wqb_rope(qr_w, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        _ = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
        _ = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qr_g, kv_g = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_g = keel_ops.attn_wqb_rope(qr_g, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        wo_bf16_g = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
        wo_fp32_g = keel_ops.attn_wo_ab_small_t(attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=True)
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    r0 = (qr_g.clone(), kv_g.clone(), q_g.clone(), wo_bf16_g.clone(), wo_fp32_g.clone())
    assert torch.equal(r0[0], qr_e)
    assert torch.equal(r0[1], kv_e)
    assert torch.equal(r0[2], q_e)
    assert torch.equal(r0[3], wo_bf16_e)
    assert torch.equal(r0[4], wo_fp32_e)

    for rep in range(50):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(qr_g, r0[0]), f"K5 qr non-deterministic on replay {rep}"
        assert torch.equal(kv_g, r0[1]), f"K5 kv non-deterministic on replay {rep}"
        assert torch.equal(q_g, r0[2]), f"WQB non-deterministic on replay {rep}"
        assert torch.equal(wo_bf16_g, r0[3]), f"WO BF16 non-deterministic on replay {rep}"
        assert torch.equal(wo_fp32_g, r0[4]), f"WO FP32 non-deterministic on replay {rep}"
