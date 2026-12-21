# SPDX-License-Identifier: Apache-2.0
"""verification suite: AttnProj (WO_AB / K5+DualRMSNorm / WQB),
fused native Indexer/Compressor projections, and fused TP split-exchange-merge Indexer.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port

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


def _dequant_mxfp4_q(q_packed: torch.Tensor, q_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize [T, 32, 64] uint8 + [T, 32] int32 -> [T, 32, 128] float32."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=q_packed.device,
    )
    lo = (q_packed & 0x0F).long()
    hi = ((q_packed >> 4) & 0x0F).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(q_packed.shape[0], 32, 4, 32)
    sc_u8 = q_scale.view(torch.uint8).reshape(q_packed.shape[0], 32, 4)
    sc = 2.0 ** (sc_u8.float() - 127.0)
    return (vals * sc.unsqueeze(-1)).reshape(q_packed.shape[0], 32, 128)


# =============================================================================
# 1. AttnProj Accuracy (K5+DualRMSNorm, WQB+RoPE, WO_AB) across T = 1..64
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12, 16, 32, 64])
@pytest.mark.parametrize("scale_mode", ["e8m0_blk32", "e8m0_row32", "fp32_blk128"])
def test_k5_fused_dual_rmsnorm_accuracy(T: int, scale_mode: str) -> None:
    torch.manual_seed(100 + T)
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(1792, 5120, scale_mode)
    q_nw = (torch.randn(1280, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    kv_nw = (torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0).contiguous()
    eps = 1e-6

    qr_got, kv_got = keel_ops.attn_k5_small_t(x, w_fp8, w_sc, q_nw, kv_nw, rms_eps=eps)

    raw = F.linear(x.float(), w_deq.float())
    q_raw, kv_raw = raw.split([1280, 512], dim=-1)
    q_ref = (q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + eps)) * q_nw.float()
    kv_ref = (kv_raw * torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + eps)) * kv_nw.float()

    # In-CTA MXFP8 activation quantization (T >= 2) has ~1.5-2.5% rel_l2 vs unquantized FP32.
    tol = 0.006 if T == 1 else 0.035
    rel_q = (qr_got.float() - q_ref).norm() / (q_ref.norm() + 1e-6)
    rel_kv = (kv_got.float() - kv_ref).norm() / (kv_ref.norm() + 1e-6)
    assert rel_q < tol, f"K5 Q mismatch T={T} {scale_mode}: rel={rel_q:.5f}"
    assert rel_kv < tol, f"K5 KV mismatch T={T} {scale_mode}: rel={rel_kv:.5f}"


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12, 16, 32])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_wo_ab_accuracy(T: int, tp_size: int, out_fp32: bool) -> None:
    torch.manual_seed(200 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024
    attn_in = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa_fp8, wa_sc, wa_deq = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, wb_deq = _make_fp8_weight(5120, n_a, "e8m0_blk32")

    out_got = keel_ops.attn_wo_ab_small_t(
        attn_in, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=out_fp32
    )
    assert out_got.dtype == (torch.float32 if out_fp32 else torch.bfloat16)

    grouped_x = attn_in.float().reshape(T, n_groups, 4096)
    wa_3d = wa_deq.float().view(n_groups, 1024, 4096)
    z_ref = torch.einsum("tgd,grd->tgr", grouped_x, wa_3d).reshape(T, n_a)
    out_ref = F.linear(z_ref, wb_deq.float())

    rel = (out_got.float() - out_ref).norm() / (out_ref.norm() + 1e-6)
    tol = 0.008 if T <= 2 else 0.045
    assert rel < tol, f"WO_AB mismatch T={T} TP={tp_size} fp32={out_fp32}: rel={rel:.5f}"


@pytest.mark.parametrize("T", [1, 2, 5, 8, 16])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_wqb_rope_accuracy(T: int, tp_size: int) -> None:
    torch.manual_seed(300 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.25
    w_fp8, w_sc, w_deq = _make_fp8_weight(n_local_heads * 512, 1280, "e8m0_blk32")
    pos = torch.arange(50, 50 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(1024)

    q_got = keel_ops.attn_wqb_rope(qr, w_fp8, w_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    q_lin = F.linear(qr.float(), w_deq.float()).view(T, n_local_heads, 512)
    q_nope = q_lin[:, :, :448]
    q_pe = q_lin[:, :, 448:]
    c = cos_sin[pos, :32].unsqueeze(1)
    s = cos_sin[pos, 32:].unsqueeze(1)
    even = q_pe[:, :, 0::2]
    odd = q_pe[:, :, 1::2]
    pe_rot = torch.stack([even * c - odd * s, odd * c + even * s], dim=-1).flatten(-2)
    q_ref = torch.cat([q_nope, pe_rot], dim=-1)

    rel = (q_got.float() - q_ref).norm() / (q_ref.norm() + 1e-6)
    assert rel < 0.015, f"WQB+RoPE mismatch T={T} TP={tp_size}: rel={rel:.5f}"


# =============================================================================
# 2. Strict PDL Coherence (Producer -> WO_AB, K5+DualRMSNorm -> WQB+RoPE)
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 5, 8])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_pdl_coherence_wo_ab_and_k5_wqb(T: int, tp_size: int) -> None:
    torch.manual_seed(400 + T * 10 + tp_size)
    n_local_heads = 64 // tp_size
    n_groups = 8 // tp_size
    n_a = n_groups * 1024

    # 2A. Poison -> delayed fill -> immediate WO_AB (must wait via PDL_WAIT!)
    wa_fp8, wa_sc, _ = _make_fp8_weight(n_a, 4096, "e8m0_blk32")
    wb_fp8, wb_sc, _ = _make_fp8_weight(5120, n_a, "e8m0_blk32")
    src = torch.randn(T, n_local_heads, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    buf = torch.full_like(src, 77.0)
    heavy = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")

    # Reference with explicit host sync
    buf.copy_(src)
    torch.cuda.synchronize()
    ref_wo = keel_ops.attn_wo_ab_small_t(buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
    torch.cuda.synchronize()

    # Back-to-back without sync: poison -> heavy compute -> overwrite buf -> WO_AB
    for _ in range(10):
        buf.fill_(77.0)
        _ = heavy @ heavy
        buf.copy_(src)
        got_wo = keel_ops.attn_wo_ab_small_t(buf, wa_fp8, wa_sc, wb_fp8, wb_sc, out_fp32=False)
        torch.cuda.synchronize()
        assert torch.equal(got_wo, ref_wo), f"WO_AB PDL coherence violation T={T} TP={tp_size}"

    # K5+DualRMSNorm (1-kernel EPI_MODE=5) -> immediate WQB+RoPE
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    wqb_fp8, wqb_sc, _ = _make_fp8_weight(n_local_heads * 512, 1280, "e8m0_blk32")
    q_nw = torch.ones(1280, dtype=torch.bfloat16, device="cuda")
    kv_nw = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(10, 10 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(256)

    qr_ref, _ = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
    torch.cuda.synchronize()
    q_ref = keel_ops.attn_wqb_rope(qr_ref, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
    torch.cuda.synchronize()

    for _ in range(10):
        qr_got, _ = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        q_got = keel_ops.attn_wqb_rope(qr_got, wqb_fp8, wqb_sc, pos, cos_sin, head_dim=512, nope_dim=448)
        torch.cuda.synchronize()
        assert torch.equal(q_got, q_ref), f"K5->WQB PDL coherence violation T={T} TP={tp_size}"


# =============================================================================
# 3. Fused Native Indexer & Compressor Projections Accuracy
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 5, 8, 16, 32, 64])
@pytest.mark.parametrize("N,out_fp32", [(32, False), (512, True), (1024, True), (512, False)])
def test_indexer_bf16_linear_small_t_accuracy(T: int, N: int, out_fp32: bool) -> None:
    torch.manual_seed(500 + T + N)
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.2
    w = torch.randn(N, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    got = torch.ops.keel_deepseek_v41.indexer_bf16_linear_small_t(x, w, out_fp32)
    ref = torch.mm(x, w.T, out_dtype=torch.float32) if out_fp32 else F.linear(x, w)
    assert got.dtype == ref.dtype
    rel = (got.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel < 2.5e-3, f"bf16_linear fail T={T} N={N} fp32={out_fp32} rel={rel:.6f}"


@pytest.mark.parametrize("T", [1, 2, 5, 8, 16])
@pytest.mark.parametrize("cr", [1, 2])
@pytest.mark.parametrize("norm_fp32", [False, True])
def test_indexer_wk_norm_rope_mxfp4_store_accuracy(T: int, cr: int, norm_fp32: bool) -> None:
    torch.manual_seed(600 + T * 10 + cr)
    op = torch.ops.keel_deepseek_v41
    lat = torch.randn(T, 512, dtype=torch.bfloat16, device="cuda") * 0.3
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device="cuda") * 0.1
    rw = torch.randn(128, dtype=torch.float32 if norm_fp32 else torch.bfloat16, device="cuda") * 0.4 + 1.0
    pos = torch.arange(100, 100 + T, dtype=torch.int64, device="cuda")
    slots = torch.arange(T, dtype=torch.int64, device="cuda")
    if T >= 3:
        slots[1] = -1  # Verify negative slot skip!
    cos_sin = _make_cos_sin(512)

    kc_ref = torch.full((4, 64, 68), 0xA5, dtype=torch.uint8, device="cuda")
    kc_got = kc_ref.clone()
    k_pre = F.linear(lat, wk)
    op.indexer_k_norm_rope_mxfp4_store(k_pre, pos, cos_sin, rw, 1e-6, kc_ref, slots, cr)
    op.indexer_wk_norm_rope_mxfp4_store(lat, wk, pos, cos_sin, rw, 1e-6, kc_got, slots, cr)

    # Skipped slots must remain untouched 0xA5; written slots must match tightly.
    scale_diff = (kc_ref[:, :, 64:].int() - kc_got[:, :, 64:].int()).abs().max().item()
    byte_eq = (kc_ref == kc_got).float().mean().item()
    assert scale_diff <= 1 and byte_eq > 0.99, f"wk_store fail T={T} cr={cr} sc_diff={scale_diff} eq={byte_eq}"


@pytest.mark.parametrize("T", [1, 2, 5, 8, 16])
@pytest.mark.parametrize("w_mode", ["bf16", "e8m0_blk32", "e8m0_row32", "fp32_blk128"])
def test_indexer_wq_b_rope_mxfp4_quant_accuracy(T: int, w_mode: str) -> None:
    torch.manual_seed(700 + T)
    op = torch.ops.keel_deepseek_v41
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.3
    wts = torch.randn(T, 32, dtype=torch.bfloat16, device="cuda") * 0.5
    pos = torch.arange(200, 200 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(512)

    if w_mode == "bf16":
        w = torch.randn(4096, 1280, dtype=torch.bfloat16, device="cuda") * 0.1
        w_sc = None
        w_deq = w
    else:
        w, w_sc, w_deq = _make_fp8_weight(4096, 1280, w_mode)

    q_lin = F.linear(qr, w_deq).view(T, 32, 128)
    qp_ref, qs_ref, wo_ref = op.indexer_q_rope_mxfp4_quant(pos, q_lin, cos_sin, wts, 128**-0.5, 32**-0.5)
    qp_got, qs_got, wo_got = op.indexer_wq_b_rope_mxfp4_quant(qr, w, w_sc, pos, cos_sin, wts, 128**-0.5, 32**-0.5)

    assert torch.equal(wo_ref, wo_got), "weights_out must be bit-exact"
    deq_ref = _dequant_mxfp4_q(qp_ref, qs_ref)
    deq_got = _dequant_mxfp4_q(qp_got, qs_got)
    cos_sim = F.cosine_similarity(deq_ref.flatten(), deq_got.flatten(), dim=0).item()
    if w_mode == "bf16":
        assert cos_sim > 0.9995, f"BF16 wq_b quant cos_sim={cos_sim:.6f}"
        assert (qp_ref == qp_got).float().mean().item() > 0.98
    else:
        assert cos_sim > 0.995, f"FP8 ({w_mode}) wq_b quant cos_sim={cos_sim:.6f}"


# =============================================================================
# 4. Indexer Selector Zoom Histogram & Adversarial Distributions Parity
# =============================================================================


@pytest.mark.parametrize("dist_mode", ["relu_sparse", "log_outlier", "heavy_ties", "all_zeros"])
@pytest.mark.parametrize("is_source", [False, True])
def test_indexer_adversarial_gathered_tp1_parity(dist_mode: str, is_source: bool) -> None:
    """Verify bit-exact TP1 parity on adversarial distributions exercising the 2-pass zoom histogram."""
    torch.manual_seed(800)
    op = torch.ops.keel_deepseek_v41
    tp_size = 4
    T = 5
    rows_per_page = 64
    ctx = 32768
    num_pages = ctx // rows_per_page
    max_cand = 2048 if is_source else 0

    q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device="cuda")
    q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
    k_cache = torch.randint(0, 256, (num_pages, rows_per_page, 68), dtype=torch.uint8, device="cuda")

    if dist_mode == "relu_sparse":
        weights = torch.randn(T, 32, dtype=torch.float32, device="cuda") * 0.05
        # Make 85% of K rows zero -> heavy ReLU zeros!
        mask = torch.rand(num_pages, rows_per_page, device="cuda") < 0.85
        k_cache[mask, :64] = 0
    elif dist_mode == "log_outlier":
        weights = torch.full((T, 32), 0.01, dtype=torch.float32, device="cuda")
        # 1 tiny exponent outlier + tight cluster of normal values
        k_cache[:, :, 64:] = 127
        k_cache[0, 0, 64:] = 95
        k_cache[num_pages - 1, rows_per_page - 1, 64:] = 140
    elif dist_mode == "heavy_ties":
        weights = torch.full((T, 32), 0.05, dtype=torch.float32, device="cuda")
        # Identical values across half the cache
        k_cache[: num_pages // 2, :, :64] = 0x11
        k_cache[: num_pages // 2, :, 64:] = 127
    else:  # all_zeros
        weights = torch.zeros(T, 32, dtype=torch.float32, device="cuda")
        k_cache.zero_()

    page_table = torch.arange(num_pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    row_reqs = torch.zeros(T, dtype=torch.int32, device="cuda")
    limits = torch.tensor([ctx - 4 + i for i in range(T)], dtype=torch.int32, device="cuda")

    ws_bytes = max(op.indexer_full_scan_workspace_bytes(T, ctx, max_cand), 64 << 20)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")

    # TP=1 reference
    topk_ref = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    cand_ref = torch.empty((T, 2048), dtype=torch.int32, device="cuda") if is_source else None
    pos_ref = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    cnt_ref = torch.empty((T,), dtype=torch.int32, device="cuda")
    op.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
        topk_ref, cand_ref, rows_per_page, 8, ctx, ws, pos_ref, cnt_ref,
    )

    # Sharded TP=4 local shards + merge_gathered
    g_pos_e = torch.empty((tp_size, T, 512), dtype=torch.int64, device="cuda")
    g_pos_c = torch.empty((tp_size, T), dtype=torch.int32, device="cuda")
    g_blk_e = torch.empty((tp_size, T, 2048), dtype=torch.int64, device="cuda") if is_source else None
    g_blk_c = torch.empty((tp_size, T), dtype=torch.int32, device="cuda") if is_source else None
    for r in range(tp_size):
        op.indexer_full_scan_local_shard(
            r, tp_size, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
            g_pos_e[r], g_pos_c[r],
            g_blk_e[r] if is_source else None, g_blk_c[r] if is_source else None,
            max_cand, rows_per_page, 8, ctx, ws,
        )

    topk_got = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    cand_got = torch.empty((T, 2048), dtype=torch.int32, device="cuda") if is_source else None
    pos_got = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    cnt_got = torch.empty((T,), dtype=torch.int32, device="cuda")
    op.indexer_merge_gathered_entries(
        g_pos_e, g_pos_c, g_blk_e, g_blk_c, topk_got, cand_got, pos_got, cnt_got
    )

    assert torch.equal(topk_got, topk_ref), f"topk mismatch on {dist_mode} src={is_source}"
    assert torch.equal(pos_got, pos_ref) and torch.equal(cnt_got, cnt_ref)
    if is_source:
        assert torch.equal(cand_got, cand_ref), f"cand_blocks mismatch on {dist_mode}"


# =============================================================================
# 5. Live NVLink TP4 & TP8 Bit-Exact TP1 Parity + CUDA Graph 50-Replay Determinism
# =============================================================================


def _nvlink_parity_worker(rank: int, tp_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41

    handle = int(op.indexer_tp_create(rank, tp_size, 64))
    blob = op.indexer_tp_export_blob(handle).to(device=f"cuda:{rank}")
    gathered = [torch.empty_like(blob) for _ in range(tp_size)]
    dist.all_gather(gathered, blob)
    op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

    try:
        rows_per_page = 64
        for ctx, T, mode in [
            (4096, 5, "relu_sparse"),
            (131072, 1, "relu_sparse"),
            (131072, 5, "relu_sparse"),
            (131072, 5, "log_outlier"),
            (131072, 16, "heavy_ties"),
        ]:
            torch.manual_seed(9000 + ctx + T)
            num_pages = ctx // rows_per_page
            q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=f"cuda:{rank}")
            q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=f"cuda:{rank}")
            k_cache = torch.randint(0, 256, (num_pages, rows_per_page, 68), dtype=torch.uint8, device=f"cuda:{rank}")
            if mode == "relu_sparse":
                weights = torch.randn(T, 32, dtype=torch.float32, device=f"cuda:{rank}") * 0.05
                k_cache[torch.rand(num_pages, rows_per_page, device=f"cuda:{rank}") < 0.85, :64] = 0
            elif mode == "log_outlier":
                weights = torch.full((T, 32), 0.02, dtype=torch.float32, device=f"cuda:{rank}")
                k_cache[:, :, 64:] = 127
                k_cache[0, 0, 64:] = 90
                k_cache[num_pages - 1, rows_per_page - 1, 64:] = 142
            else:
                weights = torch.full((T, 32), 0.04, dtype=torch.float32, device=f"cuda:{rank}")
                k_cache[: num_pages // 2, :, :64] = 0x22
                k_cache[: num_pages // 2, :, 64:] = 127

            page_table = torch.arange(num_pages, dtype=torch.int32, device=f"cuda:{rank}").unsqueeze(0)
            row_reqs = torch.zeros(T, dtype=torch.int32, device=f"cuda:{rank}")
            limits = torch.tensor([ctx - T + 1 + i for i in range(T)], dtype=torch.int32, device=f"cuda:{rank}")
            ws_bytes = max(op.indexer_full_scan_workspace_bytes(T, ctx, 2048), 64 << 20)
            ws = torch.empty(ws_bytes, dtype=torch.uint8, device=f"cuda:{rank}")

            for is_source in (False, True):
                topk_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cand_ref = torch.empty((T, 2048), dtype=torch.int32, device=f"cuda:{rank}") if is_source else None
                pos_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cnt_ref = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                op.indexer_full_scan(
                    q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                    topk_ref, cand_ref, rows_per_page, 8, ctx, ws, pos_ref, cnt_ref,
                )

                topk_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cand_tp = torch.empty((T, 2048), dtype=torch.int32, device=f"cuda:{rank}") if is_source else None
                pos_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cnt_tp = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                dist.barrier()
                op.indexer_full_scan_tp_sharded(
                    handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                    topk_tp, cand_tp, rows_per_page, 8, ctx, ws, pos_tp, cnt_tp,
                )
                torch.cuda.synchronize()
                assert torch.equal(topk_tp, topk_ref), f"TP{tp_size} FS topk mismatch ctx={ctx} T={T} {mode} src={is_source}"
                assert torch.equal(pos_tp, pos_ref) and torch.equal(cnt_tp, cnt_ref)
                if is_source:
                    assert torch.equal(cand_tp, cand_ref), f"TP{tp_size} FS cand mismatch ctx={ctx} T={T} {mode}"

                    # Also verify C1 Rescore TP-sharded bit-exact parity!
                    res_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rpos_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rcnt_ref = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                    op.indexer_c1_rescore(
                        q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                        cand_tp, res_ref, rows_per_page, 8, ws, rpos_ref, rcnt_ref,
                    )
                    res_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rpos_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rcnt_tp = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                    dist.barrier()
                    op.indexer_c1_rescore_tp_sharded(
                        handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                        cand_tp, res_tp, rows_per_page, 8, ws, rpos_tp, rcnt_tp,
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(res_tp, res_ref), f"TP{tp_size} Rescore mismatch ctx={ctx} T={T} {mode}"
                    assert torch.equal(rpos_tp, rpos_ref) and torch.equal(rcnt_tp, rcnt_ref)

                    # CUDA Graph 50-replay determinism at 128K T=5 relu_sparse!
                    if ctx == 131072 and T == 5 and mode == "relu_sparse":
                        dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            op.indexer_full_scan_tp_sharded(
                                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                                topk_tp, cand_tp, rows_per_page, 8, ctx, ws, pos_tp, cnt_tp,
                            )
                            op.indexer_c1_rescore_tp_sharded(
                                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                                cand_tp, res_tp, rows_per_page, 8, ws, rpos_tp, rcnt_tp,
                            )
                        torch.cuda.synchronize()
                        dist.barrier()
                        for rep in range(50):
                            g.replay()
                        torch.cuda.synchronize()
                        assert torch.equal(topk_tp, topk_ref)
                        assert torch.equal(cand_tp, cand_ref)
                        assert torch.equal(res_tp, res_ref)
    finally:
        dist.barrier()
        op.indexer_tp_close(handle)
        dist.destroy_process_group()


@pytest.mark.parametrize("tp_size", [4, 8])
def test_indexer_live_nvlink_tp_parity_and_cudagraph(tp_size: int) -> None:
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"Requires {tp_size} GPUs, found {torch.cuda.device_count()}")
    port = free_port()
    mp.spawn(_nvlink_parity_worker, args=(tp_size, port), nprocs=tp_size, join=True)


# =============================================================================
# 6. CUDA Graph 50-Replay Bit-Exact Determinism for All Single-GPU Ops
# =============================================================================


@pytest.mark.slow
def test_single_gpu_cudagraph_50_replay_determinism() -> None:
    torch.manual_seed(999)
    op = torch.ops.keel_deepseek_v41
    T = 5
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.25
    wk5_fp8, wk5_sc, _ = _make_fp8_weight(1792, 5120, "e8m0_blk32")
    q_nw = torch.ones(1280, dtype=torch.bfloat16, device="cuda")
    kv_nw = torch.ones(512, dtype=torch.bfloat16, device="cuda")

    attn_tp4 = torch.randn(T, 16, 512, dtype=torch.bfloat16, device="cuda") * 0.25
    wa4_fp8, wa4_sc, _ = _make_fp8_weight(2048, 4096, "e8m0_blk32")
    wb4_fp8, wb4_sc, _ = _make_fp8_weight(5120, 2048, "e8m0_blk32")

    w_wp = torch.randn(32, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    w_c2 = torch.randn(1024, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    lat = torch.randn(T, 512, dtype=torch.bfloat16, device="cuda") * 0.3
    w_wk = torch.randn(128, 512, dtype=torch.bfloat16, device="cuda") * 0.1
    k_nw = torch.ones(128, dtype=torch.bfloat16, device="cuda")
    kc = torch.zeros(4, 64, 68, dtype=torch.uint8, device="cuda")
    w_wqb = torch.randn(4096, 1280, dtype=torch.bfloat16, device="cuda") * 0.1
    pos = torch.arange(100, 100 + T, dtype=torch.int64, device="cuda")
    slots = torch.arange(T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(512)

    def run_all():
        qr, kv = keel_ops.attn_k5_small_t(x, wk5_fp8, wk5_sc, q_nw, kv_nw, rms_eps=1e-6)
        wo = keel_ops.attn_wo_ab_small_t(attn_tp4, wa4_fp8, wa4_sc, wb4_fp8, wb4_sc, out_fp32=False)
        wp = op.indexer_bf16_linear_small_t(x, w_wp, False)
        c2 = op.indexer_bf16_linear_small_t(x, w_c2, True)
        op.indexer_wk_norm_rope_mxfp4_store(lat, w_wk, pos, cos_sin, k_nw, 1e-6, kc, slots, 1)
        qp, qs, wout = op.indexer_wq_b_rope_mxfp4_quant(qr, w_wqb, None, pos, cos_sin, wp, 128**-0.5, 32**-0.5)
        return qr, kv, wo, wp, c2, qp, qs, wout

    # Warmup (ensures cudaFuncSetAttribute before capture)
    ref = run_all()
    torch.cuda.synchronize()
    kc_ref = kc.clone()

    kc.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = run_all()
    torch.cuda.synchronize()

    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()

    for idx, (got_t, ref_t) in enumerate(zip(outs, ref)):
        assert torch.equal(got_t, ref_t), f"CUDA Graph determinism mismatch on output {idx}"
    assert torch.equal(kc, kc_ref), "CUDA Graph determinism mismatch on k_cache"
