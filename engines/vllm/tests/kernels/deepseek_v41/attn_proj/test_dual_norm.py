# SPDX-License-Identifier: Apache-2.0
"""Dual normalization, projection parity and graph replay."""

from __future__ import annotations

import os
import pathlib

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port

pytestmark = pytest.mark.gpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
_EXT_SO = _REPO_ROOT / "vllm" / "keel" / "models" / "deepseek_v41" / "_C.so"

HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
KV_LORA_RANK = 512
O_LORA_RANK = 1024
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
RMS_NORM_EPS = 1e-6

INDEX_HEADS = 32
INDEX_TOPK = 512
INDEX_K_ROW_BYTES = 68
CAND_BLOCK_SIZE = 8
MAX_CAND_BLOCKS = 2048


def _load_ops():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not _EXT_SO.is_file():
        pytest.skip(f"DeepSeek V4.1 _C.so not found at {_EXT_SO}")
    torch.ops.load_library(str(_EXT_SO))
    return torch.ops.keel_deepseek_v41


@pytest.fixture(scope="module", autouse=True)
def _ensure_loaded():
    _load_ops()


def _make_fp8_w(
    n: int,
    k: int,
    scale_mode: str,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_f = torch.randn((n, k), dtype=torch.float32, device=device, generator=gen) * 0.25
    if scale_mode == "ue8m0_block32":
        bn, bk = 32, 32
        w_blk = w_f.view(n // bn, bn, k // bk, bk)
        amax = w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-4)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 126)
        scale_f = torch.pow(2.0, exp)
        scale_t = (exp + 127.0).to(torch.uint8).contiguous()
        q = (w_blk / scale_f[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = q.reshape(n, k).contiguous()
        w_ref = (w_fp8.float().view(n // bn, bn, k // bk, bk) * scale_f[:, None, :, None]).reshape(n, k)
    elif scale_mode == "ue8m0_row32":
        bk = 32
        w_blk = w_f.view(n, k // bk, bk)
        amax = w_blk.abs().amax(dim=-1).clamp(min=1e-4)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 126)
        scale_f = torch.pow(2.0, exp)
        scale_t = (exp + 127.0).to(torch.uint8).contiguous()
        q = (w_blk / scale_f[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = q.reshape(n, k).contiguous()
        w_ref = (w_fp8.float().view(n, k // bk, bk) * scale_f[:, :, None]).reshape(n, k)
    elif scale_mode == "fp32_block128":
        bn, bk = 128, 128
        w_blk = w_f.view(n // bn, bn, k // bk, bk)
        amax = w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-4)
        scale_f = (amax / 448.0).contiguous()
        q = (w_blk / scale_f[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = q.reshape(n, k).contiguous()
        w_ref = (w_fp8.float().view(n // bn, bn, k // bk, bk) * scale_f[:, None, :, None]).reshape(n, k)
        scale_t = scale_f
    else:
        raise ValueError(scale_mode)
    return w_fp8, scale_t, w_ref


def _quant_mxfp8_1x32(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    xf = x.float().reshape(-1, orig[-1] // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126.0, 126.0)
    scale = torch.pow(2.0, exp)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(orig)


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    inv = 1.0 / (10000.0 ** (torch.arange(0, ROPE_DIM, 2, device=device, dtype=torch.float32) / ROPE_DIM))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


def _ref_rope_interleaved(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    cs = cos_sin[positions.long()]
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half:].unsqueeze(1)
    xf = x.float()
    out = torch.empty_like(xf)
    out[..., 0::2] = xf[..., 0::2] * c - xf[..., 1::2] * s
    out[..., 1::2] = xf[..., 1::2] * c + xf[..., 0::2] * s
    return out.to(x.dtype)


def _assert_close_dual(actual: torch.Tensor, ref_exact: torch.Tensor, ref_mxfp8: torch.Tensor, *, rel_tol: float = 1.2e-2):
    assert actual.shape == ref_exact.shape and actual.dtype == ref_exact.dtype
    a = actual.float()
    assert torch.isfinite(a).all(), "Non-finite output"
    re = ref_exact.float()
    rm = ref_mxfp8.float()
    rel_e = ((a - re).norm() / (re.norm() + 1e-8)).item()
    rel_m = ((a - rm).norm() / (rm.norm() + 1e-8)).item()
    assert min(rel_e, rel_m) < rel_tol, f"rel_l2 too high: exact={rel_e:.5f}, mxfp8={rel_m:.5f}"


def _assert_cg_deterministic_55(fn, get_outputs):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ref = tuple(t.clone() for t in get_outputs())

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for step in range(55):
        g.replay()
        torch.cuda.synchronize()
        cur = get_outputs()
        for idx, (r, c) in enumerate(zip(ref, cur)):
            assert torch.equal(r, c), f"CG replay {step} diverged at output {idx}"


# =============================================================================
# 1. AttnProj Accuracy (K5, WQB+RoPE, WO_AB) across T=1..64
# =============================================================================


@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "ue8m0_row32", "fp32_block128"])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 7, 8, 9, 16, 32])
def test_k5_dual_rmsnorm_accuracy(scale_mode: str, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6100 + T * 13 + hash(scale_mode) % 97)
    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w, s, w_ref = _make_fp8_w(Q_LORA_RANK + KV_LORA_RANK, HIDDEN_SIZE, scale_mode, device, gen)
    qw = (torch.randn((Q_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()
    kvw = (torch.randn((KV_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()

    q_out, kv_out = op.attn_k5_small_t(x, w, s, qw, kvw, RMS_NORM_EPS)
    torch.cuda.synchronize()

    y_ex = x.float() @ w_ref.T
    y_mx = _quant_mxfp8_1x32(x) @ w_ref.T
    _assert_close_dual(q_out, _ref_rmsnorm(y_ex[:, :Q_LORA_RANK].to(torch.bfloat16), qw),
                       _ref_rmsnorm(y_mx[:, :Q_LORA_RANK].to(torch.bfloat16), qw))
    _assert_close_dual(kv_out, _ref_rmsnorm(y_ex[:, Q_LORA_RANK:].to(torch.bfloat16), kvw),
                       _ref_rmsnorm(y_mx[:, Q_LORA_RANK:].to(torch.bfloat16), kvw))


@pytest.mark.parametrize("h_local", [16, 8])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "fp32_block128"])
@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12, 16, 32])
def test_wqb_rope_accuracy(h_local: int, scale_mode: str, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6200 + h_local * 50 + T)
    q_c = (torch.randn((T, Q_LORA_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w, s, w_ref = _make_fp8_w(h_local * HEAD_DIM, Q_LORA_RANK, scale_mode, device, gen)
    cos_sin = _make_cos_sin(256, device)
    positions = torch.arange(T, dtype=torch.int64, device=device)

    q_out = op.attn_wqb_rope(q_c, w, s, positions, cos_sin, HEAD_DIM, NOPE_DIM)
    torch.cuda.synchronize()

    def _ref(xm):
        y = (xm @ w_ref.T).view(T, h_local, HEAD_DIM).to(torch.bfloat16)
        out = y.clone()
        out[..., NOPE_DIM:] = _ref_rope_interleaved(y[..., NOPE_DIM:], cos_sin, positions)
        return out

    _assert_close_dual(q_out, _ref(q_c.float()), _ref(_quant_mxfp8_1x32(q_c)))


@pytest.mark.parametrize("tp,h_local,g_local", [(4, 16, 2), (8, 8, 1)])
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12, 16, 32])
def test_wo_ab_accuracy(tp: int, h_local: int, g_local: int, out_fp32: bool, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6300 + tp * 100 + T + (1 if out_fp32 else 0))
    attn_out = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    k_g = (h_local // g_local) * HEAD_DIM
    wa_list, sa_list, waref_list = [], [], []
    for _ in range(g_local):
        wa, sa, wr = _make_fp8_w(O_LORA_RANK, k_g, "ue8m0_block32", device, gen)
        wa_list.append(wa)
        sa_list.append(sa)
        waref_list.append(wr)
    w_a = torch.stack(wa_list, dim=0).contiguous()
    s_a = torch.stack(sa_list, dim=0).contiguous()
    w_a_ref = torch.stack(waref_list, dim=0)
    w_b, s_b, w_b_ref = _make_fp8_w(HIDDEN_SIZE, g_local * O_LORA_RANK, "ue8m0_block32", device, gen)

    out = op.attn_wo_ab_small_t(attn_out, w_a, s_a, w_b, s_b, out_fp32)
    torch.cuda.synchronize()

    z_ex = torch.einsum("tgk,gnk->tgn", attn_out.float().view(T, g_local, k_g), w_a_ref).reshape(T, g_local * O_LORA_RANK)
    y_ex = z_ex.to(torch.bfloat16).float() @ w_b_ref.T
    a_mx = _quant_mxfp8_1x32(attn_out.view(T, g_local * k_g)).view(T, g_local, k_g)
    z_mx = torch.einsum("tgk,gnk->tgn", a_mx, w_a_ref).reshape(T, g_local * O_LORA_RANK)
    y_mx = _quant_mxfp8_1x32(z_mx.to(torch.bfloat16)) @ w_b_ref.T
    dt = torch.float32 if out_fp32 else torch.bfloat16
    _assert_close_dual(out, y_ex.to(dt), y_mx.to(dt), rel_tol=5e-3)


# =============================================================================
# 2. Strict PDL Coherence & 55-Replay CG (K5->WQB and SparseMLA->WO_A->WO_B)
# =============================================================================


@pytest.mark.parametrize("tp,h_local,g_local", [(4, 16, 2), (8, 8, 1)])
@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 16])
def test_sparse_mla_to_wo_ab_pdl_coherence_and_cg_55(tp: int, h_local: int, g_local: int, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6400 + tp * 100 + T)

    ctx = 2048
    tpp = 64
    max_pages = ctx // tpp
    ring_cap = 256
    ring_stride = ring_cap * 528
    batch = 1 if T in (1, 2, 3, 5) else T
    qpr = T // batch
    mode = 0 if qpr == 1 else 1

    q = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    sink = torch.zeros((h_local,), dtype=torch.float32, device=device)
    rope = _make_cos_sin(ctx + 16, device)
    spans = torch.zeros((batch, 3), dtype=torch.int32, device=device)
    spans[:, 0] = torch.arange(batch, dtype=torch.int32, device=device) * qpr
    spans[:, 1] = qpr
    spans[:, 2] = ctx - qpr
    rr = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(qpr)

    ring = torch.zeros((batch, ring_stride), dtype=torch.uint8, device=device)
    swa_fp8 = (torch.randn((batch, ring_cap * 512), dtype=torch.float32, device=device, generator=gen) * 0.5).clamp(-2.0, 2.0).to(torch.float8_e4m3fn).view(torch.uint8)
    ring[:, : ring_cap * 512] = swa_fp8
    ring[:, ring_cap * 512 :] = 126
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    vb = torch.full((batch,), ctx - 256, dtype=torch.int32, device=device)
    ve = torch.full((batch,), ctx - qpr, dtype=torch.int32, device=device)
    pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    pc = torch.full((batch,), max_pages, dtype=torch.int32, device=device)
    ct = torch.full((batch,), ctx, dtype=torch.int32, device=device)
    mla_c1 = torch.zeros((max_pages + 4, 64 * 288), dtype=torch.uint8, device=device)
    tp_pos = torch.linspace(0, ctx - 1, INDEX_TOPK, dtype=torch.int32, device=device).unsqueeze(0).expand(T, -1).contiguous()
    tp_cnt = torch.full((T,), INDEX_TOPK, dtype=torch.int32, device=device)
    dev_rows = torch.tensor([T], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([batch], dtype=torch.int32, device=device)
    ws = torch.zeros((8 * 1024 * 1024,), dtype=torch.uint8, device=device)

    k_g = (h_local // g_local) * HEAD_DIM
    wa_list, sa_list = [], []
    for _ in range(g_local):
        wa, sa, _ = _make_fp8_w(O_LORA_RANK, k_g, "ue8m0_block32", device, gen)
        wa_list.append(wa)
        sa_list.append(sa)
    w_a = torch.stack(wa_list, dim=0).contiguous()
    s_a = torch.stack(sa_list, dim=0).contiguous()
    w_b, s_b, _ = _make_fp8_w(HIDDEN_SIZE, g_local * O_LORA_RANK, "ue8m0_block32", device, gen)

    attn_sync = torch.full((T, h_local, HEAD_DIM), -77.0, dtype=torch.bfloat16, device=device)
    op.sparse_mla_forward(
        mode, 1, tp, 0, T, ctx, q, sink, rope, spans, rr,
        ring, slots, vb, ve, ring, slots, ring_cap, ring_cap, ring_stride, ring_stride,
        pt, pc, ct, tpp, mla_c1, 64 * 288, tp_pos, tp_cnt,
        None, dev_rows, dev_reqs, ws, attn_sync, None, None, None, 0, 0, False,
    )
    torch.cuda.synchronize()
    wo_sync = op.attn_wo_ab_small_t(attn_sync, w_a, s_a, w_b, s_b, False)
    torch.cuda.synchronize()

    attn_pdl = torch.full((T, h_local, HEAD_DIM), 1234.0, dtype=torch.bfloat16, device=device)
    holder: list[torch.Tensor] = []

    def run_pdl():
        op.sparse_mla_forward(
            mode, 1, tp, 0, T, ctx, q, sink, rope, spans, rr,
            ring, slots, vb, ve, ring, slots, ring_cap, ring_cap, ring_stride, ring_stride,
            pt, pc, ct, tpp, mla_c1, 64 * 288, tp_pos, tp_cnt,
            None, dev_rows, dev_reqs, ws, attn_pdl, None, None, None, 0, 0, False,
        )
        wo = op.attn_wo_ab_small_t(attn_pdl, w_a, s_a, w_b, s_b, False)
        holder.clear()
        holder.append(wo)

    run_pdl()
    torch.cuda.synchronize()
    assert torch.equal(attn_pdl, attn_sync), "SparseMLA output diverged"
    assert torch.equal(holder[0], wo_sync), f"SparseMLA->WO_A->WO_B PDL coherence failed (tp={tp}, T={T})"
    _assert_cg_deterministic_55(run_pdl, lambda: (holder[0],))


@pytest.mark.parametrize("h_local", [16, 8])
@pytest.mark.parametrize("T", [1, 2, 5, 8, 16])
def test_k5_to_wqb_pdl_coherence_and_cg_55(h_local: int, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6500 + h_local * 100 + T)
    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w_k5, s_k5, _ = _make_fp8_w(Q_LORA_RANK + KV_LORA_RANK, HIDDEN_SIZE, "ue8m0_block32", device, gen)
    qw = (torch.randn((Q_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()
    kvw = (torch.randn((KV_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()
    w_wqb, s_wqb, _ = _make_fp8_w(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device, gen)
    cos_sin = _make_cos_sin(256, device)
    positions = torch.arange(T, dtype=torch.int64, device=device)

    qr_sync, kv_sync = op.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS)
    torch.cuda.synchronize()
    q_sync = op.attn_wqb_rope(qr_sync, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, NOPE_DIM)
    torch.cuda.synchronize()

    holder: list[torch.Tensor] = []

    def run_pdl():
        qr, kv = op.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS)
        q = op.attn_wqb_rope(qr, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, NOPE_DIM)
        holder.clear()
        holder.extend([q, kv])

    run_pdl()
    torch.cuda.synchronize()
    assert torch.equal(holder[0], q_sync), f"K5->DualRMSNorm->WQB PDL coherence failed (h={h_local}, T={T})"
    assert torch.equal(holder[1], kv_sync)
    _assert_cg_deterministic_55(run_pdl, lambda: (holder[0], holder[1]))


# =============================================================================
# 3. Indexer Bit-Exact Parity (Sub-Bin, CTA Bitonic, 1-Pass Pos Tie-Break)
# =============================================================================


def _make_indexer_case(
    device: torch.device,
    ctx_len: int,
    batch: int,
    q_per_req: int,
    *,
    mode: str = "rand",
    rows_per_page: int = 64,
    seed: int = 6600,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    T = batch * q_per_req
    pages_per_req = (ctx_len + rows_per_page - 1) // rows_per_page
    num_pages = pages_per_req + 8

    if mode == "zeros":
        k_cache = torch.zeros((num_pages, rows_per_page * INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device)
        k_cache[:, rows_per_page * 64 :] = 127
        q_q = torch.zeros((T, INDEX_HEADS, 64), dtype=torch.uint8, device=device)
    elif mode == "equal":
        k_cache = torch.full((num_pages, rows_per_page * INDEX_K_ROW_BYTES), 0x22, dtype=torch.uint8, device=device)
        k_cache[:, rows_per_page * 64 :] = 127
        q_q = torch.full((T, INDEX_HEADS, 64), 0x22, dtype=torch.uint8, device=device)
    elif mode == "heavy_zero":
        # ReLU-sparse scores: ~99.5% zero scores + ~300 positive scores spread across ctx_len
        k_data = torch.zeros((num_pages, rows_per_page * 64), dtype=torch.uint8, device=device)
        nz = torch.randint(0, num_pages * rows_per_page, (300,), device=device, generator=gen)
        k_data.view(-1, 64)[nz] = torch.randint(1, 255, (300, 64), dtype=torch.uint8, device=device, generator=gen)
        k_sc = torch.full((num_pages, rows_per_page * 4), 127, dtype=torch.uint8, device=device)
        k_cache = torch.cat([k_data, k_sc], dim=1).contiguous()
        q_q = torch.randint(0, 256, (T, INDEX_HEADS, 64), dtype=torch.uint8, device=device, generator=gen)
    elif mode == "narrow_cluster":
        # Tightly clustered positive scores triggering 32 < collected <= 256 CTA bitonic sort
        k_data = torch.full((num_pages, rows_per_page * 64), 0x22, dtype=torch.uint8, device=device)
        k_data[:, ::17] = torch.randint(0x20, 0x25, (num_pages, (rows_per_page * 64 + 16) // 17), dtype=torch.uint8, device=device, generator=gen)
        k_sc = torch.full((num_pages, rows_per_page * 4), 127, dtype=torch.uint8, device=device)
        k_cache = torch.cat([k_data, k_sc], dim=1).contiguous()
        q_q = torch.full((T, INDEX_HEADS, 64), 0x22, dtype=torch.uint8, device=device)
    else:
        k_data = torch.randint(0, 256, (num_pages, rows_per_page * 64), dtype=torch.uint8, device=device, generator=gen)
        k_sc = torch.randint(123, 131, (num_pages, rows_per_page * 4), dtype=torch.uint8, device=device, generator=gen)
        k_cache = torch.cat([k_data, k_sc], dim=1).contiguous()
        q_q = torch.randint(0, 256, (T, INDEX_HEADS, 64), dtype=torch.uint8, device=device, generator=gen)

    q_s = torch.full((T, INDEX_HEADS), 0x7F7F7F7F, dtype=torch.int32, device=device)
    q_w = (torch.rand((T, INDEX_HEADS), dtype=torch.float32, device=device, generator=gen) * 0.5 + 0.1).contiguous()
    page_table = torch.arange(pages_per_req, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    row_to_req = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(q_per_req).contiguous()
    causal_limits = torch.full((T,), ctx_len, dtype=torch.int32, device=device)
    if q_per_req > 1:
        offs = torch.arange(q_per_req, dtype=torch.int32, device=device).repeat(batch)
        causal_limits = (ctx_len - (q_per_req - 1) + offs).contiguous()
    return q_q, q_s, q_w, k_cache, page_table, row_to_req, causal_limits


@pytest.mark.parametrize(
    "ctx_len,batch,q_per_req,tp_size,is_source,mode",
    [
        (32768, 1, 5, 4, False, "heavy_zero"),
        (32768, 1, 5, 8, True, "narrow_cluster"),
        (131072, 1, 5, 4, False, "heavy_zero"),
        (131072, 1, 5, 4, True, "heavy_zero"),
        (131072, 1, 5, 8, False, "heavy_zero"),
        (131072, 1, 5, 8, True, "heavy_zero"),
        (131072, 1, 5, 4, True, "narrow_cluster"),
        (131072, 1, 5, 8, True, "narrow_cluster"),
        (131072, 8, 1, 8, True, "heavy_zero"),
        (131072, 32, 1, 4, False, "narrow_cluster"),
        (131072, 128, 1, 8, True, "rand"),
        (524288, 1, 5, 4, True, "heavy_zero"),
        (524288, 1, 5, 8, True, "heavy_zero"),
        (131072, 2, 5, 8, True, "equal"),
        (131072, 2, 5, 4, True, "zeros"),
    ],
)
def test_indexer_tp_sharded_bit_exact_vs_tp1(
    ctx_len: int, batch: int, q_per_req: int, tp_size: int, is_source: bool, mode: str
):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    T = batch * q_per_req
    rpp = 64

    q_q, q_s, q_w, k_cache, pt, r2r, cl = _make_indexer_case(
        device, ctx_len, batch, q_per_req, mode=mode, rows_per_page=rpp,
        seed=6700 + tp_size * 17 + T + hash(mode) % 97,
    )
    ws = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device=device)

    ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device) if is_source else None
    ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    op.indexer_full_scan(
        q_q, q_s, q_w, k_cache, pt, r2r, cl, ref_ti, ref_cand,
        rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt,
    )
    torch.cuda.synchronize()

    all_pos_e = torch.empty((tp_size, T, INDEX_TOPK), dtype=torch.int64, device=device)
    all_pos_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    all_blk_e = torch.empty((tp_size, T, MAX_CAND_BLOCKS), dtype=torch.int64, device=device) if is_source else None
    all_blk_c = torch.empty((tp_size, T), dtype=torch.int32, device=device) if is_source else None

    for r in range(tp_size):
        op.indexer_full_scan_local_shard(
            r, tp_size, q_q, q_s, q_w, k_cache, pt, r2r, cl,
            all_pos_e[r], all_pos_c[r],
            all_blk_e[r] if is_source else None,
            all_blk_c[r] if is_source else None,
            MAX_CAND_BLOCKS if is_source else 0,
            rpp, CAND_BLOCK_SIZE, ctx_len, ws,
        )
    torch.cuda.synchronize()

    got_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    got_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device) if is_source else None
    got_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    got_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    op.indexer_merge_gathered_entries(
        all_pos_e, all_pos_c, all_blk_e, all_blk_c,
        got_ti, got_cand, got_pos, got_cnt,
    )
    torch.cuda.synchronize()

    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_ti, ref_ti), f"topk mismatch (ctx={ctx_len}, tp={tp_size}, src={is_source}, mode={mode})"
    for row in range(T):
        c = int(ref_cnt[row].item())
        assert torch.equal(got_pos[row, :c], ref_pos[row, :c])
    if is_source:
        assert ref_cand is not None and got_cand is not None
        assert torch.equal(got_cand, ref_cand), f"cand mismatch (ctx={ctx_len}, tp={tp_size}, mode={mode})"


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("mode", ["rand", "heavy_zero", "narrow_cluster"])
@pytest.mark.parametrize("T", [1, 5, 16, 64])
def test_indexer_c1_rescore_tp_sharded_bit_exact_vs_tp1(tp_size: int, mode: str, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    ctx_len = 131072
    rpp = 64
    batch = 1 if T in (1, 5) else T
    qpr = T // batch

    q_q, q_s, q_w, k_cache, pt, r2r, cl = _make_indexer_case(
        device, ctx_len, batch, qpr, mode=mode, rows_per_page=rpp, seed=6800 + tp_size * 100 + T
    )
    cand_blocks = torch.linspace(0, ctx_len // CAND_BLOCK_SIZE - 1, MAX_CAND_BLOCKS, dtype=torch.int32, device=device)
    cand_blocks = cand_blocks.unsqueeze(0).expand(T, -1).contiguous()
    ws = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device=device)

    ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    op.indexer_c1_rescore(
        q_q, q_s, q_w, k_cache, pt, r2r, cl, cand_blocks,
        ref_ti, rpp, CAND_BLOCK_SIZE, ws, ref_pos, ref_cnt,
    )
    torch.cuda.synchronize()

    all_pos_e = torch.empty((tp_size, T, INDEX_TOPK), dtype=torch.int64, device=device)
    all_pos_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    for r in range(tp_size):
        op.indexer_c1_rescore_local_shard(
            r, tp_size, q_q, q_s, q_w, k_cache, pt, r2r, cl, cand_blocks,
            all_pos_e[r], all_pos_c[r], rpp, CAND_BLOCK_SIZE, ws,
        )
    torch.cuda.synchronize()

    got_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    got_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    got_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    op.indexer_merge_gathered_entries(all_pos_e, all_pos_c, None, None, got_ti, None, got_pos, got_cnt)
    torch.cuda.synchronize()

    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_ti, ref_ti), f"rescore topk mismatch (tp={tp_size}, mode={mode}, T={T})"


def _tp4_nvlink_worker(rank: int, world_size: int, port: int, so_path: str, err_q):
    try:
        import torch.distributed as dist

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.ops.load_library(so_path)
        op = torch.ops.keel_deepseek_v41

        ctx_len = 131072
        rpp = 64
        T = 5
        handle = int(op.indexer_tp_create(rank, world_size, 128))
        my_blob = op.indexer_tp_export_blob(handle).to(device)
        all_blobs = [torch.empty_like(my_blob) for _ in range(world_size)]
        dist.all_gather(all_blobs, my_blob)
        op.indexer_tp_import_blobs(handle, torch.cat(all_blobs, dim=0).cpu().contiguous())
        dist.barrier()

        ws = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=device)
        for mode_idx, mode in enumerate(("rand", "heavy_zero", "narrow_cluster")):
            q_q, q_s, q_w, k_cache, pt, r2r, cl = _make_indexer_case(
                device, ctx_len, 1, T, mode=mode, rows_per_page=rpp, seed=6900 + mode_idx
            )
            # TP=1 reference
            ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device)
            ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            op.indexer_full_scan(
                q_q, q_s, q_w, k_cache, pt, r2r, cl, ref_ti, ref_cand,
                rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt,
            )
            ref_res_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_res_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_res_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            op.indexer_c1_rescore(
                q_q, q_s, q_w, k_cache, pt, r2r, cl, ref_cand,
                ref_res_ti, rpp, CAND_BLOCK_SIZE, ws, ref_res_pos, ref_res_cnt,
            )
            torch.cuda.synchronize()

            got_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            got_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device)
            got_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            got_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            got_res_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            got_res_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            got_res_cnt = torch.empty((T,), dtype=torch.int32, device=device)

            def run_step():
                op.indexer_full_scan_tp_sharded(
                    handle, q_q, q_s, q_w, k_cache, pt, r2r, cl,
                    got_ti, got_cand, rpp, CAND_BLOCK_SIZE, ctx_len, ws, got_pos, got_cnt,
                )
                op.indexer_c1_rescore_tp_sharded(
                    handle, q_q, q_s, q_w, k_cache, pt, r2r, cl, got_cand,
                    got_res_ti, rpp, CAND_BLOCK_SIZE, ws, got_res_pos, got_res_cnt,
                )

            for _ in range(2):
                run_step()
            torch.cuda.synchronize()
            assert torch.equal(got_ti, ref_ti), f"rank={rank} mode={mode} full_scan topk mismatch"
            assert torch.equal(got_cand, ref_cand), f"rank={rank} mode={mode} full_scan cand mismatch"
            assert torch.equal(got_res_ti, ref_res_ti), f"rank={rank} mode={mode} rescore topk mismatch"

            # 55-replay CUDA Graph determinism across all 4 ranks
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_step()
            torch.cuda.synchronize()
            for step in range(55):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(got_ti, ref_ti), f"rank={rank} mode={mode} CG step={step} full_scan diverged"
                assert torch.equal(got_cand, ref_cand), f"rank={rank} mode={mode} CG step={step} cand diverged"
                assert torch.equal(got_res_ti, ref_res_ti), f"rank={rank} mode={mode} CG step={step} rescore diverged"
            dist.barrier()

        op.indexer_tp_close(handle)
        dist.destroy_process_group()
    except Exception as exc:
        err_q.put((rank, repr(exc)))


@pytest.mark.tp4
@pytest.mark.slow
def test_indexer_tp4_live_nvlink_bit_exact_and_cg_55():
    if torch.cuda.device_count() < 4:
        pytest.skip("Need 4 GPUs for live NVLink TP4 test")
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_nvlink_worker, args=(4, port, str(_EXT_SO), err_q), nprocs=4, join=True)
    if not err_q.empty():
        errs = []
        while not err_q.empty():
            errs.append(err_q.get())
        pytest.fail(f"TP4 live NVLink worker errors: {errs}")
