# SPDX-License-Identifier: Apache-2.0
"""Dependent kernel launches, attention dispatch and indexer sharding."""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import socket
from types import SimpleNamespace

import pytest
import torch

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
    ev = xf[..., 0::2]
    od = xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = ev * c - od * s
    out[..., 1::2] = od * c + ev * s
    return out.to(x.dtype)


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
# 1. SparseMLA -> WO_A -> WO_B PDL Coherence & 55-Replay CG Determinism
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("tp,h_local,g_local", [(4, 16, 2), (8, 8, 1)])
@pytest.mark.parametrize("T", [1, 5, 8, 16])
def test_sparse_mla_to_wo_ab_pdl_coherence_and_cg_55(tp: int, h_local: int, g_local: int, T: int):
    """Verify SparseMLA (PDL trigger) -> WO_A (PDL_WAIT+PDL_TRIGGER) -> WO_B (PDL_WAIT)
    produces bit-exact outputs vs host-synchronized execution and is 55-replay CG deterministic.
    """
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(5100 + tp * 100 + T)

    ctx = 2048
    tpp = 64
    max_pages = ctx // tpp
    ring_cap = 256
    ring_stride = ring_cap * 528
    batch = 1 if T in (1, 5) else T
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

    # Populate valid non-zero MXFP8 SWA ring (data + UE8M0 scales) and zero-init C1 latent cache
    # so SparseMLA outputs are rich, finite, and non-zero (exercises full SparseMLA -> WO_A PDL path).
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

    # ctx_form=0 is CTX_BF16_RAW (exact SparseMLA -> WO_A -> WO_B path)
    attn_sync = torch.full((T, h_local, HEAD_DIM), -77.0, dtype=torch.bfloat16, device=device)
    op.sparse_mla_forward(
        mode, 1, tp, 0, T, ctx,
        q, sink, rope, spans, rr,
        ring, slots, vb, ve, ring, slots, ring_cap, ring_cap, ring_stride, ring_stride,
        pt, pc, ct, tpp, mla_c1, 64 * 288, tp_pos, tp_cnt,
        None, dev_rows, dev_reqs, ws, attn_sync, None, None, None, 0, 0, False,
    )
    torch.cuda.synchronize()
    wo_sync = op.attn_wo_ab_small_t(attn_sync, w_a, s_a, w_b, s_b, False)
    torch.cuda.synchronize()
    assert torch.isfinite(attn_sync).all() and torch.isfinite(wo_sync).all()
    assert attn_sync.abs().max().item() > 1e-3 and wo_sync.abs().max().item() > 1e-3

    # Back-to-back PDL launch (no sync between SparseMLA and WO_A -> WO_B): poison attn_pdl first!
    attn_pdl = torch.full((T, h_local, HEAD_DIM), 1234.0, dtype=torch.bfloat16, device=device)
    holder: list[torch.Tensor] = []

    def run_pdl():
        op.sparse_mla_forward(
            mode, 1, tp, 0, T, ctx,
            q, sink, rope, spans, rr,
            ring, slots, vb, ve, ring, slots, ring_cap, ring_cap, ring_stride, ring_stride,
            pt, pc, ct, tpp, mla_c1, 64 * 288, tp_pos, tp_cnt,
            None, dev_rows, dev_reqs, ws, attn_pdl, None, None, None, 0, 0, False,
        )
        out_pdl = op.attn_wo_ab_small_t(attn_pdl, w_a, s_a, w_b, s_b, False)
        holder.clear()
        holder.extend([attn_pdl, out_pdl])

    run_pdl()
    torch.cuda.synchronize()

    # Bit-exact parity proves WO_A waited for SparseMLA and read coherent global data!
    assert torch.equal(holder[0], attn_sync), f"SparseMLA output mismatch (tp={tp}, T={T})"
    assert torch.equal(holder[1], wo_sync), f"PDL coherence failure: WO_AB read stale attn_out (tp={tp}, T={T})"

    _assert_cg_deterministic_55(run_pdl, lambda: tuple(holder))


# =============================================================================
# 2. AttnProj K5, WQB+RoPE, WO_AB Accuracy & 55-Replay CG (T = 1..64)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32, 64])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "fp32_block128"])
def test_k5_accuracy_and_cg(T: int, scale_mode: str):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(5200 + T + (0 if scale_mode == "ue8m0_block32" else 1000))
    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w, s, w_ref = _make_fp8_w(Q_LORA_RANK + KV_LORA_RANK, HIDDEN_SIZE, scale_mode, device, gen)
    qw = (torch.randn((Q_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()
    kvw = (torch.randn((KV_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0).contiguous()

    q_out, kv_out = op.attn_k5_small_t(x, w, s, qw, kvw, RMS_NORM_EPS)
    torch.cuda.synchronize()

    y_ref = x.float() @ w_ref.T
    q_ref = _ref_rmsnorm(y_ref[:, :Q_LORA_RANK].to(torch.bfloat16), qw)
    kv_ref = _ref_rmsnorm(y_ref[:, Q_LORA_RANK:].to(torch.bfloat16), kvw)

    assert torch.nn.functional.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0).item() > 0.995
    assert torch.nn.functional.cosine_similarity(kv_out.float().flatten(), kv_ref.float().flatten(), dim=0).item() > 0.995
    assert torch.isfinite(q_out).all() and torch.isfinite(kv_out).all()

    if scale_mode == "ue8m0_block32" and T in (1, 5, 16, 32):
        holder: list[torch.Tensor] = []

        def run():
            a, b = op.attn_k5_small_t(x, w, s, qw, kvw, RMS_NORM_EPS)
            holder.clear()
            holder.extend([a, b])

        _assert_cg_deterministic_55(run, lambda: tuple(holder))


@pytest.mark.gpu
@pytest.mark.parametrize("h_local", [16, 8])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32, 64])
def test_wqb_rope_accuracy_and_cg(h_local: int, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(5300 + h_local * 100 + T)
    q_c = (torch.randn((T, Q_LORA_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w, s, w_ref = _make_fp8_w(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device, gen)
    cos_sin = _make_cos_sin(256, device)
    positions = torch.arange(T, dtype=torch.int64, device=device)

    q_out = op.attn_wqb_rope(q_c, w, s, positions, cos_sin, HEAD_DIM, NOPE_DIM)
    torch.cuda.synchronize()

    y_ref = (q_c.float() @ w_ref.T).view(T, h_local, HEAD_DIM)
    nope_ref = y_ref[..., :NOPE_DIM]
    pe_ref = _ref_rope_interleaved(y_ref[..., NOPE_DIM:].to(torch.bfloat16), cos_sin, positions).float()
    assert torch.nn.functional.cosine_similarity(q_out[..., :NOPE_DIM].float().flatten(), nope_ref.flatten(), dim=0).item() > 0.995
    assert torch.nn.functional.cosine_similarity(q_out[..., NOPE_DIM:].float().flatten(), pe_ref.flatten(), dim=0).item() > 0.995

    if T in (1, 5, 16, 64):
        holder: list[torch.Tensor] = []

        def run():
            out = op.attn_wqb_rope(q_c, w, s, positions, cos_sin, HEAD_DIM, NOPE_DIM)
            holder.clear()
            holder.append(out)

        _assert_cg_deterministic_55(run, lambda: tuple(holder))


@pytest.mark.gpu
@pytest.mark.parametrize("tp_size,h_local,g_local", [(4, 16, 2), (8, 8, 1)])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32, 64])
def test_wo_ab_accuracy(tp_size: int, h_local: int, g_local: int, T: int):
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(5400 + tp_size * 100 + T)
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

    out = op.attn_wo_ab_small_t(attn_out, w_a, s_a, w_b, s_b, False)
    torch.cuda.synchronize()

    z_ref = torch.einsum("tgk,gnk->tgn", attn_out.float().view(T, g_local, k_g), w_a_ref).reshape(T, g_local * O_LORA_RANK)
    y_ref = z_ref.to(torch.bfloat16).float() @ w_b_ref.T
    assert torch.nn.functional.cosine_similarity(out.float().flatten(), y_ref.flatten(), dim=0).item() > 0.99
    assert torch.isfinite(out).all()


# =============================================================================
# 3. TP-Sharded Indexer Bit-Exact Parity vs TP=1 (TP4 & TP8, 32K/128K/512K)
# =============================================================================


def _make_indexer_case(
    device: torch.device,
    ctx_len: int,
    batch: int,
    q_per_req: int,
    *,
    rows_per_page: int = 64,
    equal_ties: bool = False,
    all_zeros: bool = False,
    seed: int = 5500,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    T = batch * q_per_req
    pages_per_req = (ctx_len + rows_per_page - 1) // rows_per_page
    # Share pages across requests for large B so 512K fits comfortably on 30 GB free HBM.
    num_pages = pages_per_req + 8
    if all_zeros:
        k_cache = torch.zeros((num_pages, rows_per_page * INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device)
        k_cache[:, rows_per_page * 64 :] = 127
    elif equal_ties:
        k_cache = torch.full((num_pages, rows_per_page * INDEX_K_ROW_BYTES), 0x22, dtype=torch.uint8, device=device)
        k_cache[:, rows_per_page * 64 :] = 127
    else:
        k_cache = torch.randint(0, 256, (num_pages, rows_per_page * INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device, generator=gen)
        k_cache[:, rows_per_page * 64 :] = torch.randint(
            122, 130, (num_pages, rows_per_page * 4), dtype=torch.uint8, device=device, generator=gen
        )

    page_table = torch.arange(pages_per_req, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    if all_zeros:
        q_quant = torch.zeros((T, INDEX_HEADS, 64), dtype=torch.uint8, device=device)
        q_scale = torch.full((T, INDEX_HEADS), 0x7F7F7F7F, dtype=torch.int32, device=device)
        q_weights = torch.zeros((T, INDEX_HEADS), dtype=torch.float32, device=device)
    elif equal_ties:
        q_quant = torch.full((T, INDEX_HEADS, 64), 0x22, dtype=torch.uint8, device=device)
        q_scale = torch.full((T, INDEX_HEADS), 0x7F7F7F7F, dtype=torch.int32, device=device)
        q_weights = torch.ones((T, INDEX_HEADS), dtype=torch.float32, device=device) * 0.1
    else:
        q_quant = torch.randint(0, 256, (T, INDEX_HEADS, 64), dtype=torch.uint8, device=device, generator=gen)
        q_scale = torch.randint(122, 130, (T, INDEX_HEADS, 4), dtype=torch.uint8, device=device, generator=gen).view(torch.int32).squeeze(-1).contiguous()
        q_weights = (torch.randn((T, INDEX_HEADS), dtype=torch.float32, device=device, generator=gen) * 0.25).contiguous()

    row_to_req = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(q_per_req)
    causal_limits = torch.empty((T,), dtype=torch.int32, device=device)
    for b in range(batch):
        for q_i in range(q_per_req):
            causal_limits[b * q_per_req + q_i] = max(1, ctx_len - (q_per_req - 1 - q_i))
    return q_quant, q_scale, q_weights, k_cache, page_table, row_to_req, causal_limits


@pytest.mark.gpu
@pytest.mark.parametrize(
    "ctx_len,batch,q_per_req,tp_size,is_source,tie_mode",
    [
        # 32K, 128K, 512K across TP4 & TP8, both plain (is_source=False) and source (is_source=True)
        (32768, 1, 5, 4, False, "rand"),
        (32768, 1, 5, 8, True, "rand"),
        (131072, 1, 1, 4, False, "rand"),
        (131072, 1, 5, 4, True, "rand"),
        (131072, 1, 5, 8, False, "rand"),
        (131072, 1, 5, 8, True, "rand"),
        (131072, 8, 1, 8, True, "rand"),
        (131072, 32, 1, 4, False, "rand"),
        (131072, 128, 1, 8, True, "rand"),
        (524288, 1, 5, 4, False, "rand"),
        (524288, 1, 5, 4, True, "rand"),
        (524288, 1, 5, 8, False, "rand"),
        (524288, 1, 5, 8, True, "rand"),
        (524288, 8, 1, 8, False, "rand"),
        # Stress: heavy equal ties & all-zero scores at 128K (source +inf pinning!)
        (131072, 2, 5, 8, True, "equal"),
        (131072, 2, 5, 4, True, "zeros"),
    ],
)
def test_indexer_tp_sharded_bit_exact_vs_tp1(
    ctx_len: int,
    batch: int,
    q_per_req: int,
    tp_size: int,
    is_source: bool,
    tie_mode: str,
):
    """100% bit-exact parity of TP4/TP8 sharded full-scan + merge vs TP=1 full-scan."""
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    T = batch * q_per_req
    rpp = 64

    q_q, q_s, q_w, k_cache, pt, r2r, cl = _make_indexer_case(
        device,
        ctx_len,
        batch,
        q_per_req,
        rows_per_page=rpp,
        equal_ties=(tie_mode == "equal"),
        all_zeros=(tie_mode == "zeros"),
        seed=5600 + tp_size * 10 + T + (1 if is_source else 0),
    )

    ws = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)

    # TP=1 ground truth
    ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device) if is_source else None
    ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    op.indexer_full_scan(
        q_q, q_s, q_w, k_cache, pt, r2r, cl, ref_ti, ref_cand,
        rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt,
    )
    torch.cuda.synchronize()

    # TP-sharded local scans + gathered merge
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

    assert torch.equal(got_cnt, ref_cnt), f"cnt mismatch: {got_cnt} vs {ref_cnt}"
    assert torch.equal(got_ti, ref_ti), f"topk_indices mismatch (ctx={ctx_len}, tp={tp_size}, src={is_source}, tie={tie_mode})"
    for row in range(T):
        c = int(ref_cnt[row].item())
        assert torch.equal(got_pos[row, :c], ref_pos[row, :c]), f"packed pos mismatch row={row}"
    if is_source:
        assert ref_cand is not None and got_cand is not None
        assert torch.equal(got_cand, ref_cand), f"candidate_blocks mismatch (ctx={ctx_len}, tp={tp_size}, tie={tie_mode})"


@pytest.mark.gpu
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 16, 64])
def test_indexer_c1_rescore_tp_sharded_bit_exact_vs_tp1(tp_size: int, T: int):
    """100% bit-exact parity of TP4/TP8 sharded C1 candidate rescore vs TP=1."""
    op = torch.ops.keel_deepseek_v41
    device = torch.device("cuda:0")
    ctx_len = 131072
    rpp = 64
    batch = 1 if T in (1, 5) else T
    qpr = T // batch

    q_q, q_s, q_w, k_cache, pt, r2r, cl = _make_indexer_case(
        device, ctx_len, batch, qpr, rows_per_page=rpp, seed=5700 + tp_size * 100 + T
    )
    num_blocks = ctx_len // CAND_BLOCK_SIZE
    cand_blocks = torch.linspace(0, num_blocks - 1, MAX_CAND_BLOCKS, dtype=torch.int32, device=device)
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
    op.indexer_merge_gathered_entries(
        all_pos_e, all_pos_c, None, None,
        got_ti, None, got_pos, got_cnt,
    )
    torch.cuda.synchronize()

    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_ti, ref_ti)
    for row in range(T):
        c = int(ref_cnt[row].item())
        assert torch.equal(got_pos[row, :c], ref_pos[row, :c])


def _tp4_nvlink_worker(rank: int, world_size: int, port: int, err_queue: mp.Queue) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        op = _load_ops()

        torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        tp_handle = op.indexer_tp_create(rank, world_size, 64)
        blob = op.indexer_tp_export_blob(tp_handle)
        blobs = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(blobs, blob.cpu().tolist())
        blobs_t = torch.tensor(blobs, dtype=torch.uint8, device="cpu").contiguous()
        op.indexer_tp_import_blobs(tp_handle, blobs_t)
        torch.distributed.barrier()

        ws = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)
        rpp = 64

        for ctx_len, batch, q_per_req, is_source in [
            (131072, 1, 5, False),
            (131072, 1, 5, True),
            (131072, 32, 1, True),
            (524288, 1, 5, True),
        ]:
            T = batch * q_per_req
            q_q, q_s, q_w, k_c, pt, r2r, cl = _make_indexer_case(
                device, ctx_len, batch, q_per_req, rows_per_page=rpp, seed=5800 + ctx_len + T + int(is_source)
            )
            ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device) if is_source else None
            ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            op.indexer_full_scan(
                q_q, q_s, q_w, k_c, pt, r2r, cl, ref_ti, ref_cand,
                rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt,
            )

            tp_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_cand = torch.empty((T, MAX_CAND_BLOCKS), dtype=torch.int32, device=device) if is_source else None
            tp_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            op.indexer_full_scan_tp_sharded(
                tp_handle, q_q, q_s, q_w, k_c, pt, r2r, cl, tp_ti, tp_cand,
                rpp, CAND_BLOCK_SIZE, ctx_len, ws, tp_pos, tp_cnt,
            )
            torch.cuda.synchronize()
            assert torch.equal(tp_cnt, ref_cnt), f"rank={rank} ctx={ctx_len} src={is_source} cnt mismatch"
            assert torch.equal(tp_ti, ref_ti), f"rank={rank} ctx={ctx_len} src={is_source} ti mismatch"
            if is_source:
                assert ref_cand is not None and tp_cand is not None
                assert torch.equal(tp_cand, ref_cand), f"rank={rank} ctx={ctx_len} cand mismatch"
            for row in range(T):
                c = int(ref_cnt[row].item())
                assert torch.equal(tp_pos[row, :c], ref_pos[row, :c]), f"rank={rank} pos mismatch row={row}"

            if ctx_len == 131072 and T == 5 and is_source:
                # 55-replay CUDA Graph determinism across all 4 GPUs!
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    op.indexer_full_scan_tp_sharded(
                        tp_handle, q_q, q_s, q_w, k_c, pt, r2r, cl, tp_ti, tp_cand,
                        rpp, CAND_BLOCK_SIZE, ctx_len, ws, tp_pos, tp_cnt,
                    )
                torch.distributed.barrier()
                for step in range(55):
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(tp_ti, ref_ti), f"rank={rank} CG step={step} ti diverged"
                    assert torch.equal(tp_cand, ref_cand), f"rank={rank} CG step={step} cand diverged"
                torch.distributed.barrier()

        op.indexer_tp_close(tp_handle)
        torch.distributed.destroy_process_group()
    except BaseException as exc:
        err_queue.put((rank, repr(exc)))
        raise


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_indexer_tp4_live_nvlink_bit_exact_and_cg_55():
    """4-GPU live NVLink indexer_full_scan_tp_sharded bit-exact vs TP=1 (128K/512K) + 55-replay CG."""
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for live TP4 NVLink exchange")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    err_q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_tp4_nvlink_worker, args=(r, 4, port, err_q))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    errs = []
    while not err_q.empty():
        errs.append(err_q.get_nowait())
    for p in procs:
        if p.is_alive():
            p.terminate()
    assert not errs and all(p.exitcode == 0 for p in procs), f"TP4 NVLink worker failures: {errs}"


# =============================================================================
# 4. attention.py Dispatch Threshold Unit Tests
# =============================================================================


@pytest.mark.gpu
def test_attention_dispatch_thresholds():
    """Verify dispatch thresholds in attention.py without full model init."""
    import ast

    attn_path = _REPO_ROOT / "vllm" / "keel" / "models" / "deepseek_v41" / "attention.py"
    src = attn_path.read_text()
    tree = ast.parse(src)

    methods: dict[str, str] = {}
    wanted = {
        "_should_use_native_k5",
        "_should_use_native_wqb",
        "_should_fuse_wqb_rope",
        "_should_use_native_wo",
        "_small_t_limit_k5",
        "_small_t_limit_wqb",
        "_small_t_limit_wo",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            methods[node.name] = ast.get_source_segment(src, node) or ""
    assert set(methods.keys()) == wanted

    ns: dict = {"torch": torch}
    class_src = "class _DummyAttn:\n" + "\n".join(
        "\n".join("    " + ln for ln in body.splitlines()) for body in methods.values()
    )
    exec(class_src, ns)
    DummyAttn = ns["_DummyAttn"]

    for tp_size in (4, 8):
        for bf16_fb in (True, False):
            obj = DummyAttn()
            obj.tp_size = tp_size
            obj.rope_head_dim = 64
            obj.nope_head_dim = 448
            obj.rotary_emb = SimpleNamespace(
                cos_sin_cache=torch.empty((8, 64), dtype=torch.float32, device="cuda:0")
            )
            obj._is_k5_bf16_fallback = lambda fb=bf16_fb: fb
            obj._is_wqb_bf16_fallback = lambda fb=bf16_fb: fb
            obj._is_wo_bf16_fallback = lambda fb=bf16_fb: fb

            k5_lim = 16 if bf16_fb else 256
            wqb_lim = (64 if tp_size <= 4 else 32) if bf16_fb else (512 if tp_size <= 4 else 640)
            wo_lim = 16 if bf16_fb else (256 if tp_size <= 4 else 384)

            assert obj._small_t_limit_k5() == k5_lim
            assert obj._small_t_limit_wqb() == wqb_lim
            assert obj._small_t_limit_wo() == wo_lim

            assert obj._should_use_native_k5(k5_lim) is True
            assert obj._should_use_native_k5(k5_lim + 1) is False
            assert obj._should_use_native_wqb(wqb_lim) is True
            assert obj._should_use_native_wqb(wqb_lim + 1) is False
            assert obj._should_use_native_wo(wo_lim) is True
            assert obj._should_use_native_wo(wo_lim + 1) is False

            pos = torch.arange(64, dtype=torch.int64, device="cuda:0")
            assert obj._should_fuse_wqb_rope(5, pos) is True
            assert obj._should_fuse_wqb_rope(64, pos) is True
            assert obj._should_fuse_wqb_rope(65, pos) is False
