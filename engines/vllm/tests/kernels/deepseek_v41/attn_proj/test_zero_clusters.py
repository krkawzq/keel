# SPDX-License-Identifier: Apache-2.0
"""verification suite: Zero-Cluster W8A16 MMA attention projections
(K5+DualRMSNorm, WQB+RoPE, WO_AB), strict PDL coherence (SparseMLA -> WO_AB,
Producer -> WO_AB, Producer -> K5 -> WQB+RoPE), and 50-replay CUDA Graph determinism.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops as keel_ops

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for SM90a tests"
    ),
]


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


def _make_sparse_mla_inputs(T: int, tp_size: int, device: str = "cuda"):
    """Build valid SparseMLA (B=1, qpr=T, ctx=256 SWA) inputs for PDL chain testing."""
    h_local = 64 // tp_size
    ctx = 256
    tpp = 64
    max_pages = ctx // tpp
    ring_cap = 512
    ring_stride = ring_cap * 528
    topk = 512

    q = (torch.randn((T, h_local, 512), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sink = torch.zeros((h_local,), dtype=torch.float32, device=device)
    rope = _make_cos_sin(ctx + 32, device=device)
    spans = torch.tensor([[0, T, ctx - T]], dtype=torch.int32, device=device)
    rr = torch.zeros((T,), dtype=torch.int32, device=device)
    ring = torch.randint(0, 127, (1, ring_stride), dtype=torch.uint8, device=device)
    slots = torch.zeros((1,), dtype=torch.int32, device=device)
    vb = torch.zeros((1,), dtype=torch.int32, device=device)
    ve = torch.full((1,), ctx, dtype=torch.int32, device=device)
    pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
    pc = torch.full((1,), max_pages, dtype=torch.int32, device=device)
    ct = torch.full((1,), ctx, dtype=torch.int32, device=device)
    mla_cache = torch.zeros((max_pages + 4, 64 * 288), dtype=torch.uint8, device=device)
    tp_pos = torch.arange(ctx, dtype=torch.int32, device=device).unsqueeze(0).expand(T, -1)
    tp_pos = F.pad(tp_pos, (0, topk - ctx), value=0).contiguous()
    tp_cnt = torch.full((T,), ctx, dtype=torch.int32, device=device)
    dev_rows = torch.tensor([T], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([1], dtype=torch.int32, device=device)
    ws = torch.zeros((8 * 1024 * 1024,), dtype=torch.uint8, device=device)
    return dict(
        mode=0 if T == 1 else 1,
        long_kv=0,
        tp=tp_size,
        T=T,
        ctx=ctx,
        q=q,
        sink=sink,
        rope=rope,
        spans=spans,
        rr=rr,
        ring=ring,
        slots=slots,
        vb=vb,
        ve=ve,
        ring_cap=ring_cap,
        ring_stride=ring_stride,
        pt=pt,
        pc=pc,
        ct=ct,
        tpp=tpp,
        mla_cache=mla_cache,
        tp_pos=tp_pos,
        tp_cnt=tp_cnt,
        dev_rows=dev_rows,
        dev_reqs=dev_reqs,
        ws=ws,
    )


def _run_sparse_mla(cfg: dict, out: torch.Tensor, pdl: bool = True) -> None:
    torch.ops.keel_deepseek_v41.sparse_mla_forward(
        cfg["mode"], cfg["long_kv"], cfg["tp"], 0, cfg["T"], cfg["ctx"],
        cfg["q"], cfg["sink"], cfg["rope"], cfg["spans"], cfg["rr"],
        cfg["ring"], cfg["slots"], cfg["vb"], cfg["ve"],
        cfg["ring"], cfg["slots"], cfg["ring_cap"], cfg["ring_cap"],
        cfg["ring_stride"], cfg["ring_stride"],
        cfg["pt"], cfg["pc"], cfg["ct"], cfg["tpp"],
        cfg["mla_cache"], 64 * 288, cfg["tp_pos"], cfg["tp_cnt"],
        None, cfg["dev_rows"], cfg["dev_reqs"], cfg["ws"], out,
        None, None, None, 0, 0, pdl,
    )


# =============================================================================
# 1. Zero-Cluster W8A16 Accuracy across T = 1..64, UE8M0 & FP32 Scales, TP4 & TP8
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 9, 12, 16, 32, 64])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "e8m0_row32", "fp32_blk128"])
def test_k5_zero_cluster_accuracy(T: int, scale_mode: str) -> None:
    torch.manual_seed(7100 + T)
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(1792, 5120, scale_mode)
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    eps = 1e-6

    qr_got, kv_got = keel_ops.attn_k5_small_t(x, w_fp8, w_sc, q_nw, kv_nw, rms_eps=eps)
    assert torch.isfinite(qr_got).all() and torch.isfinite(kv_got).all()

    raw = F.linear(x.float(), w_deq.float())
    q_raw, kv_raw = raw.split([1280, 512], dim=-1)
    q_ref = (q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + eps)) * q_nw.float()
    kv_ref = (kv_raw * torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + eps)) * kv_nw.float()

    # T <= 16 uses Zero-Quant W8A16 (BF16 GEMV/MMA) -> tight < 0.008 tolerance!
    tol = 0.008 if T <= 16 else 0.035
    rel_q = (qr_got.float() - q_ref).norm() / (q_ref.norm() + 1e-6)
    rel_kv = (kv_got.float() - kv_ref).norm() / (kv_ref.norm() + 1e-6)
    assert rel_q < tol, f"K5 Q mismatch T={T} {scale_mode}: rel={rel_q:.5f}"
    assert rel_kv < tol, f"K5 KV mismatch T={T} {scale_mode}: rel={rel_kv:.5f}"


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 9, 12, 16, 32, 64])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "e8m0_row32", "fp32_blk128"])
def test_wo_ab_zero_cluster_accuracy(
    T: int, tp_size: int, out_fp32: bool, scale_mode: str
) -> None:
    torch.manual_seed(7200 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, scale_mode)
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, scale_mode)

    out_got = keel_ops.attn_wo_ab_small_t(
        attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
    )
    assert out_got.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert torch.isfinite(out_got).all()

    grouped_x = attn_in.float().reshape(T, n_groups, 4096)
    wa_3d = wa_deq.float().view(n_groups, 1024, 4096)
    z_ref = torch.einsum("tgd,grd->tgr", grouped_x, wa_3d).reshape(T, n_a)
    out_ref = F.linear(z_ref, wb_deq.float())

    rel = (out_got.float() - out_ref).norm() / (out_ref.norm() + 1e-6)
    tol = 0.010 if T <= 16 else 0.045
    assert rel < tol, (
        f"WO_AB mismatch T={T} TP={tp_size} fp32={out_fp32} {scale_mode}: rel={rel:.5f}"
    )


@pytest.mark.parametrize("T", [1, 5, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize(
    "wa_mode,wb_mode",
    [("e8m0_blk32", "fp32_blk128"), ("fp32_blk128", "e8m0_row32")],
)
def test_wo_ab_mixed_scales(
    T: int, tp_size: int, out_fp32: bool, wa_mode: str, wb_mode: str
) -> None:
    torch.manual_seed(7250 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, wa_mode)
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, wb_mode)

    out_got = keel_ops.attn_wo_ab_small_t(
        attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
    )
    grouped_x = attn_in.float().reshape(T, n_groups, 4096)
    wa_3d = wa_deq.float().view(n_groups, 1024, 4096)
    z_ref = torch.einsum("tgd,grd->tgr", grouped_x, wa_3d).reshape(T, n_a)
    out_ref = F.linear(z_ref, wb_deq.float())

    rel = (out_got.float() - out_ref).norm() / (out_ref.norm() + 1e-6)
    assert rel < 0.010, f"WO_AB mixed-scale mismatch T={T} TP={tp_size}: rel={rel:.5f}"


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 9, 12, 16, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "e8m0_row32", "fp32_blk128"])
def test_wqb_and_rope_zero_cluster_accuracy(
    T: int, tp_size: int, scale_mode: str
) -> None:
    torch.manual_seed(7300 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(n_local_heads * 512, 1280, scale_mode)
    cos_sin = _make_cos_sin(1024)

    q_lin_ref = F.linear(qr.float(), w_deq.float()).view(T, n_local_heads, 512)

    tol = 0.012 if T <= 16 else 0.035

    # Plain WQB (without RoPE)
    q_plain = keel_ops.attn_wqb_small_t(qr, w_fp8, w_sc, head_dim=512)
    rel_plain = (q_plain.float() - q_lin_ref).norm() / (q_lin_ref.norm() + 1e-6)
    assert rel_plain < tol, f"WQB plain mismatch T={T} TP={tp_size} {scale_mode}: rel={rel_plain:.5f}"

    # Fused WQB + RoPE (both int64 and int32 positions)
    for pos_dtype in (torch.int64, torch.int32):
        pos = torch.arange(50, 50 + T, dtype=pos_dtype, device="cuda")
        q_got = keel_ops.attn_wqb_rope(qr, w_fp8, w_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        q_ref = _apply_gptj_rope_ref(q_lin_ref, pos, cos_sin, nope_dim=448)
        rel = (q_got.float() - q_ref).norm() / (q_ref.norm() + 1e-6)
        assert rel < tol, (
            f"WQB+RoPE mismatch T={T} TP={tp_size} {scale_mode} {pos_dtype}: rel={rel:.5f}"
        )


# =============================================================================
# 2. Strict PDL Coherence (SparseMLA -> WO_AB, Producer -> WO_AB, Producer -> K5 -> WQB)
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_pdl_coherence_sparse_mla_to_wo_ab(
    T: int, tp_size: int, out_fp32: bool
) -> None:
    """Verify SparseMLA (pdl=True) -> WO_AB back-to-back PDL coherence with poisoned buffer."""
    torch.manual_seed(7400 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024

    cfg = _make_sparse_mla_inputs(T, tp_size)
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")

    attn_buf = torch.empty((T, n_local_heads, 512), dtype=torch.bfloat16, device="cuda")

    # Synchronized reference
    attn_buf.fill_(123.0)
    _run_sparse_mla(cfg, attn_buf, pdl=False)
    torch.cuda.synchronize()
    wo_ref = keel_ops.attn_wo_ab_small_t(
        attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
    )
    torch.cuda.synchronize()
    assert torch.isfinite(wo_ref).all(), "SparseMLA->WO_AB ref produced non-finite values"

    # Back-to-back PDL chain with poison fill before every iteration
    for _ in range(10):
        attn_buf.fill_(123.0)
        _run_sparse_mla(cfg, attn_buf, pdl=True)
        wo_got = keel_ops.attn_wo_ab_small_t(
            attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
        )
        torch.cuda.synchronize()
        assert torch.equal(wo_got, wo_ref), (
            f"SparseMLA->WO_AB PDL violation T={T} TP={tp_size} fp32={out_fp32}"
        )


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_pdl_coherence_producer_to_k5_wqb_and_wo_ab(T: int, tp_size: int) -> None:
    """Verify Producer -> K5+DualRMSNorm -> WQB+RoPE and Producer -> WO_AB strict coherence."""
    torch.manual_seed(7500 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    heavy = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")

    # 2A. Producer -> K5+DualRMSNorm -> WQB+RoPE
    x_src = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    x_buf = torch.full_like(x_src, 88.0)
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    wqb_fp8, wqb_sc, _ = _make_fp8_weight(n_local_heads * 512, 1280, "e8m0_blk32")
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    pos = torch.arange(15, 15 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(256)

    x_buf.copy_(x_src)
    torch.cuda.synchronize()
    qr_ref, kv_ref = keel_ops.attn_k5_small_t(x_buf, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
    torch.cuda.synchronize()
    q_ref = keel_ops.attn_wqb_rope(qr_ref, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    torch.cuda.synchronize()

    for _ in range(10):
        x_buf.fill_(88.0)
        _ = heavy @ heavy
        x_buf.copy_(x_src)
        qr_got, kv_got = keel_ops.attn_k5_small_t(x_buf, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_got = keel_ops.attn_wqb_rope(qr_got, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        torch.cuda.synchronize()
        assert torch.equal(kv_got, kv_ref), f"Producer->K5 KV PDL violation T={T} TP={tp_size}"
        assert torch.equal(q_got, q_ref), f"Producer->K5->WQB PDL violation T={T} TP={tp_size}"

    # Producer -> WO_AB (both BF16 and FP32 output)
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")
    a_src = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    a_buf = torch.full_like(a_src, 77.0)

    for out_fp32 in (False, True):
        a_buf.copy_(a_src)
        torch.cuda.synchronize()
        ref_wo = keel_ops.attn_wo_ab_small_t(
            a_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
        )
        torch.cuda.synchronize()
        for _ in range(10):
            a_buf.fill_(77.0)
            _ = heavy @ heavy
            a_buf.copy_(a_src)
            got_wo = keel_ops.attn_wo_ab_small_t(
                a_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
            )
            torch.cuda.synchronize()
            assert torch.equal(got_wo, ref_wo), (
                f"Producer->WO_AB PDL violation T={T} TP={tp_size} fp32={out_fp32}"
            )


# =============================================================================
# 3. 50-Replay CUDA Graph Bit-Exact Determinism
# =============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("T", [1, 2, 5, 8, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_cuda_graph_50_replay_determinism(T: int, tp_size: int) -> None:
    """Capture K5->WQB+RoPE and SparseMLA(pdl=True)->WO_AB in CUDA Graph and verify 50 replays."""
    torch.manual_seed(7600 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024

    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    wqb_fp8, wqb_sc, _ = _make_fp8_weight(n_local_heads * 512, 1280, "e8m0_blk32")
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    pos = torch.arange(20, 20 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(256)
    cfg = _make_sparse_mla_inputs(T, tp_size)

    attn_buf = torch.empty((T, n_local_heads, 512), dtype=torch.bfloat16, device="cuda")

    def run_pipeline():
        qr, kv = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_out = keel_ops.attn_wqb_rope(qr, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        _run_sparse_mla(cfg, attn_buf, pdl=True)
        wo_bf16 = keel_ops.attn_wo_ab_small_t(attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
        wo_fp32 = keel_ops.attn_wo_ab_small_t(attn_buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=True)
        return kv, q_out, wo_bf16, wo_fp32

    # Warmup outside graph
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        ref_kv, ref_q, ref_wo16, ref_wo32 = run_pipeline()
    torch.cuda.synchronize()
    ref_kv = ref_kv.clone()
    ref_q = ref_q.clone()
    ref_wo16 = ref_wo16.clone()
    ref_wo32 = ref_wo32.clone()

    # Capture in CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        g_kv, g_q, g_wo16, g_wo32 = run_pipeline()
    torch.cuda.synchronize()

    # 50 replays: every replay must be bit-exact with eager reference!
    for rep in range(50):
        g_kv.zero_()
        g_q.zero_()
        g_wo16.zero_()
        g_wo32.zero_()
        attn_buf.fill_(99.0)
        with torch.cuda.stream(s):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_kv, ref_kv), f"Graph K5 KV drift rep={rep} T={T} TP={tp_size}"
        assert torch.equal(g_q, ref_q), f"Graph WQB+RoPE drift rep={rep} T={T} TP={tp_size}"
        assert torch.equal(g_wo16, ref_wo16), f"Graph WO_AB bf16 drift rep={rep} T={T} TP={tp_size}"
        assert torch.equal(g_wo32, ref_wo32), f"Graph WO_AB fp32 drift rep={rep} T={T} TP={tp_size}"
