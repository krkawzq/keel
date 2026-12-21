# SPDX-License-Identifier: Apache-2.0
"""Attention projections, indexer parity and sparse MLA boundaries."""

from __future__ import annotations

import os

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.native import has_native_ops

HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
KV_LORA_RANK = 512
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
O_LORA_RANK = 1024
RMS_NORM_EPS = 1e-20

INDEX_HEADS = 32
INDEX_TOPK = 512
CAND_BLOCKS = 2048
CAND_BLOCK_SIZE = 8
INDEX_K_ROW_BYTES = 68


_HAS_NATIVE = has_native_ops("indexer_full_scan_tp_sharded")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _HAS_NATIVE,
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 _C.so",
    ),
]


def _make_fp8_w(
    n: int,
    k: int,
    scale_mode: str,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_raw = (torch.randn((n, k), dtype=torch.float32, device=device, generator=gen) * 0.4).clamp(-448.0, 448.0)
    w_fp8 = w_raw.to(torch.float8_e4m3fn)
    w_f32 = w_fp8.float()
    if scale_mode == "ue8m0_block32":
        exp = torch.randint(123, 129, (n // 32, k // 32), dtype=torch.uint8, device=device, generator=gen)
        scale_f32 = torch.pow(2.0, exp.float() - 127.0)
        w_ref = (w_f32.view(n // 32, 32, k // 32, 32) * scale_f32.view(n // 32, 1, k // 32, 1)).reshape(n, k)
        return w_fp8.contiguous(), exp.contiguous(), w_ref
    if scale_mode == "fp32_block128":
        scale_f32 = torch.rand((n // 128, k // 128), dtype=torch.float32, device=device, generator=gen) * 0.08 + 0.02
        w_ref = (w_f32.view(n // 128, 128, k // 128, 128) * scale_f32.view(n // 128, 1, k // 128, 1)).reshape(n, k)
        return w_fp8.contiguous(), scale_f32.contiguous(), w_ref
    raise ValueError(scale_mode)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


def _ref_rope_interleaved(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    cs = cos_sin[positions.long()]  # [T, 64]
    cos = cs[:, :32].unsqueeze(1)
    sin = cs[:, 32:].unsqueeze(1)
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).reshape_as(xf).to(torch.bfloat16)


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _assert_cg_deterministic_55(run_fn, read_outputs_fn) -> None:
    """Capture run_fn in a CUDA Graph and assert 55 consecutive replays are bit-identical."""
    torch.cuda.synchronize()
    for _ in range(3):
        run_fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_fn()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    ref_outs = [t.clone() for t in read_outputs_fn()]

    for step in range(55):
        g.replay()
        if step in (0, 1, 2, 10, 27, 54):
            torch.cuda.synchronize()
            cur_outs = read_outputs_fn()
            for idx, (r, c) in enumerate(zip(ref_outs, cur_outs)):
                assert torch.equal(r, c), f"CG replay mismatch at step={step}, out={idx}"


# =============================================================================
# 1. AttnProj Zero-Quant / Zero-Cluster Multi-Row Tests
# =============================================================================

@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "fp32_block128"])
def test_attn_k5_accuracy(T: int, scale_mode: str):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(100 + T)
    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w, s, w_ref = _make_fp8_w(1792, HIDDEN_SIZE, scale_mode, device, gen)
    qw = (torch.rand((Q_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) + 0.5).contiguous()
    kvw = (torch.rand((KV_LORA_RANK,), dtype=torch.bfloat16, device=device, generator=gen) + 0.5).contiguous()

    q_out, kv_out = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, w, s, qw, kvw, RMS_NORM_EPS)
    torch.cuda.synchronize()

    y_ref = x.float() @ w_ref.T
    q_ref = _ref_rmsnorm(y_ref[:, :Q_LORA_RANK].to(torch.bfloat16), qw)
    kv_ref = _ref_rmsnorm(y_ref[:, Q_LORA_RANK:].to(torch.bfloat16), kvw)

    q_cos = torch.nn.functional.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0).item()
    kv_cos = torch.nn.functional.cosine_similarity(kv_out.float().flatten(), kv_ref.float().flatten(), dim=0).item()
    assert q_cos > 0.995, f"K5 q_cos={q_cos:.6f} (T={T}, mode={scale_mode})"
    assert kv_cos > 0.995, f"K5 kv_cos={kv_cos:.6f} (T={T}, mode={scale_mode})"
    assert torch.isfinite(q_out).all() and torch.isfinite(kv_out).all()


@pytest.mark.parametrize("tp_size,h_local,g_local", [(4, 16, 2), (8, 8, 1)])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "fp32_block128"])
def test_attn_wo_ab_accuracy(tp_size: int, h_local: int, g_local: int, T: int, scale_mode: str):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(200 + tp_size * 100 + T)
    attn_out = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    h_per_g = h_local // g_local
    k_g = h_per_g * HEAD_DIM

    w_a_list, s_a_list, w_a_ref_list = [], [], []
    for _ in range(g_local):
        wa, sa, waref = _make_fp8_w(O_LORA_RANK, k_g, scale_mode, device, gen)
        w_a_list.append(wa)
        s_a_list.append(sa)
        w_a_ref_list.append(waref)
    w_a_g = torch.stack(w_a_list, dim=0).contiguous()
    s_a_g = torch.stack(s_a_list, dim=0).contiguous()
    w_a_ref_g = torch.stack(w_a_ref_list, dim=0)
    w_b, s_b, w_b_ref = _make_fp8_w(HIDDEN_SIZE, g_local * O_LORA_RANK, scale_mode, device, gen)

    out = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_out, w_a_g, s_a_g, w_b, s_b, False)
    torch.cuda.synchronize()

    x_g = attn_out.float().view(T, g_local, k_g)
    z_ref = torch.einsum("tgk,gnk->tgn", x_g, w_a_ref_g).reshape(T, g_local * O_LORA_RANK)
    y_ref = z_ref.to(torch.bfloat16).float() @ w_b_ref.T

    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), y_ref.flatten(), dim=0).item()
    assert cos > 0.99, f"WO_AB cos={cos:.6f} (tp={tp_size}, T={T}, mode={scale_mode})"
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("h_local", [16, 8])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32])
def test_attn_wqb_rope_accuracy(h_local: int, T: int):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(300 + h_local * 10 + T)
    q_c = (torch.randn((T, Q_LORA_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    n_out = h_local * HEAD_DIM
    w, s, w_ref = _make_fp8_w(n_out, Q_LORA_RANK, "ue8m0_block32", device, gen)
    cos_sin = _make_cos_sin(256, device)
    positions = torch.arange(T, dtype=torch.int64, device=device)

    q_out = torch.ops.keel_deepseek_v41.attn_wqb_rope(q_c, w, s, positions, cos_sin, HEAD_DIM, NOPE_DIM)
    torch.cuda.synchronize()

    y_ref = (q_c.float() @ w_ref.T).view(T, h_local, HEAD_DIM)
    nope_ref = y_ref[..., :NOPE_DIM]
    pe_ref = _ref_rope_interleaved(y_ref[..., NOPE_DIM:].to(torch.bfloat16), cos_sin, positions).float()

    c_nope = torch.nn.functional.cosine_similarity(q_out[..., :NOPE_DIM].float().flatten(), nope_ref.flatten(), dim=0).item()
    c_pe = torch.nn.functional.cosine_similarity(q_out[..., NOPE_DIM:].float().flatten(), pe_ref.flatten(), dim=0).item()
    assert c_nope > 0.995 and c_pe > 0.995, f"WQB_RoPE c_nope={c_nope:.6f}, c_pe={c_pe:.6f}"


@pytest.mark.parametrize("T", [1, 5, 8, 16])
def test_attn_proj_cg_determinism_55(T: int):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(400 + T)
    h_local, g_local = 16, 2
    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w_k5, s_k5, _ = _make_fp8_w(1792, HIDDEN_SIZE, "ue8m0_block32", device, gen)
    qw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kvw = torch.ones((KV_LORA_RANK,), dtype=torch.bfloat16, device=device)
    w_q, s_q, _ = _make_fp8_w(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device, gen)
    cos_sin = _make_cos_sin(64, device)
    pos = torch.arange(T, dtype=torch.int64, device=device)
    attn_in = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    k_g = (h_local // g_local) * HEAD_DIM
    wa0, sa0, _ = _make_fp8_w(O_LORA_RANK, k_g, "ue8m0_block32", device, gen)
    wa1, sa1, _ = _make_fp8_w(O_LORA_RANK, k_g, "ue8m0_block32", device, gen)
    w_a = torch.stack([wa0, wa1], dim=0).contiguous()
    s_a = torch.stack([sa0, sa1], dim=0).contiguous()
    w_b, s_b, _ = _make_fp8_w(HIDDEN_SIZE, g_local * O_LORA_RANK, "ue8m0_block32", device, gen)

    holder: list[torch.Tensor] = []

    def run():
        q_c, kv_c = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS)
        q_out = torch.ops.keel_deepseek_v41.attn_wqb_rope(q_c, w_q, s_q, pos, cos_sin, HEAD_DIM, NOPE_DIM)
        wo_out = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_in, w_a, s_a, w_b, s_b, False)
        holder.clear()
        holder.extend([q_c, kv_c, q_out, wo_out])

    _assert_cg_deterministic_55(run, lambda: tuple(holder))


# =============================================================================
# 2. TP-Sharded 1/TP Indexer Bit-Exact Parity vs TP1 (1-GPU Local & 4-GPU NVLink)
# =============================================================================

def _make_indexer_inputs(
    device: torch.device,
    ctx_len: int,
    batch: int,
    q_per_req: int,
    *,
    rows_per_page: int = 32,
    equal_ties: bool = False,
    seed: int = 1234,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    T = batch * q_per_req
    pages_per_req = (ctx_len + rows_per_page - 1) // rows_per_page
    num_pages = max(pages_per_req + 16, 64)
    if equal_ties:
        k_cache = torch.full((num_pages, rows_per_page * INDEX_K_ROW_BYTES), 0x22, dtype=torch.uint8, device=device)
        k_cache[:, rows_per_page * 64 :] = 127
    else:
        k_cache = torch.randint(0, 256, (num_pages, rows_per_page * INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device, generator=gen)
        k_cache[:, rows_per_page * 64 :] = torch.randint(
            122, 130, (num_pages, rows_per_page * 4), dtype=torch.uint8, device=device, generator=gen
        )

    page_table = torch.arange(pages_per_req, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    if equal_ties:
        q_quant = torch.full((T, INDEX_HEADS, 64), 0x22, dtype=torch.uint8, device=device)
        q_scale = torch.full((T, INDEX_HEADS, 4), 127, dtype=torch.uint8, device=device)
        q_weights = torch.ones((T, INDEX_HEADS), dtype=torch.float32, device=device)
    else:
        q_quant = torch.randint(0, 256, (T, INDEX_HEADS, 64), dtype=torch.uint8, device=device, generator=gen)
        q_scale = torch.randint(123, 129, (T, INDEX_HEADS, 4), dtype=torch.uint8, device=device, generator=gen)
        q_weights = (torch.randn((T, INDEX_HEADS), dtype=torch.float32, device=device, generator=gen) * 0.2 + 0.5).contiguous()

    row_to_req = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(q_per_req)
    causal_limits = torch.empty((T,), dtype=torch.int32, device=device)
    for b in range(batch):
        for j in range(q_per_req):
            causal_limits[b * q_per_req + j] = max(1, ctx_len - (q_per_req - 1 - j))
    return k_cache, page_table, q_quant, q_scale, q_weights, row_to_req, causal_limits


@pytest.mark.parametrize(
    "ctx_len,batch,q_per_req,tp_size,equal_ties",
    [
        (256, 2, 1, 4, False),       # short-ctx (< 512)
        (32768, 1, 1, 4, False),     # 32K decode B=1
        (32768, 1, 5, 4, False),     # 32K verify B=1
        (131072, 1, 1, 4, False),    # 128K decode B=1
        (131072, 1, 5, 4, False),    # 128K verify B=1
        (131072, 4, 1, 8, False),    # 128K decode B=4 TP8
        (16384, 2, 5, 4, True),      # exact tie-breaking
    ],
)
def test_indexer_local_shard_merge_bit_exact(
    ctx_len: int, batch: int, q_per_req: int, tp_size: int, equal_ties: bool
):
    """Single-GPU verification that 1/TP local shard + gathered merge is 100% bit-exact vs TP1."""
    device = torch.device("cuda:0")
    deepseek_v41 = torch.ops.keel_deepseek_v41
    T = batch * q_per_req
    rpp = 64
    k_cache, pt, q_quant, q_scale, q_w, r2r, cl = _make_indexer_inputs(
        device, ctx_len, batch, q_per_req, rows_per_page=rpp, equal_ties=equal_ties
    )
    ws = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)

    # --- 1) C2 full-scan (K=512) ---
    ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    deepseek_v41.indexer_full_scan(
        q_quant, q_scale, q_w, k_cache, pt, r2r, cl, ref_ti, None, rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt
    )

    gathered_e = torch.empty((tp_size, T, INDEX_TOPK), dtype=torch.int64, device=device)
    gathered_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    for r in range(tp_size):
        deepseek_v41.indexer_full_scan_local_shard(
            r, tp_size, q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
            gathered_e[r], gathered_c[r], None, None, 0, rpp, CAND_BLOCK_SIZE, ctx_len, ws,
        )
    out_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    deepseek_v41.indexer_merge_gathered_entries(gathered_e, gathered_c, None, None, out_ti, None, out_pos, out_cnt)
    torch.cuda.synchronize()

    assert torch.equal(out_cnt, ref_cnt), f"C2 count mismatch: {out_cnt} vs {ref_cnt}"
    assert torch.equal(out_ti, ref_ti), "C2 topk_indices mismatch"
    for t in range(T):
        c = int(ref_cnt[t].item())
        assert torch.equal(out_pos[t, :c], ref_pos[t, :c]), f"C2 pos mismatch at row {t}"

    # --- 2) C1 source full-scan (K=512 pos + K=2048 cand blocks + newest-block pinning) ---
    ref_c1_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_c1_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_c1_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    ref_blk = torch.empty((T, CAND_BLOCKS), dtype=torch.int32, device=device)
    deepseek_v41.indexer_full_scan(
        q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
        ref_c1_ti, ref_blk, rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_c1_pos, ref_c1_cnt,
    )

    g_pos_e = torch.empty((tp_size, T, INDEX_TOPK), dtype=torch.int64, device=device)
    g_pos_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    g_blk_e = torch.empty((tp_size, T, CAND_BLOCKS), dtype=torch.int64, device=device)
    g_blk_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    for r in range(tp_size):
        deepseek_v41.indexer_full_scan_local_shard(
            r, tp_size, q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
            g_pos_e[r], g_pos_c[r], g_blk_e[r], g_blk_c[r], CAND_BLOCKS, rpp, CAND_BLOCK_SIZE, ctx_len, ws,
        )
    out_c1_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_c1_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_c1_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    out_blk = torch.empty((T, CAND_BLOCKS), dtype=torch.int32, device=device)
    deepseek_v41.indexer_merge_gathered_entries(
        g_pos_e, g_pos_c, g_blk_e, g_blk_c, out_c1_ti, out_blk, out_c1_pos, out_c1_cnt
    )
    torch.cuda.synchronize()

    assert torch.equal(out_c1_cnt, ref_c1_cnt)
    assert torch.equal(out_c1_ti, ref_c1_ti)
    assert torch.equal(out_blk, ref_blk), "C1s cand_blocks mismatch"
    for t in range(T):
        c = int(ref_c1_cnt[t].item())
        assert torch.equal(out_c1_pos[t, :c], ref_c1_pos[t, :c]), f"C1s pos mismatch at row {t}"

    # --- 3) C1 candidate rescore ---
    ref_rc_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_rc_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    ref_rc_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    deepseek_v41.indexer_c1_rescore(
        q_quant, q_scale, q_w, k_cache, pt, r2r, cl, ref_blk, ref_rc_ti, rpp, CAND_BLOCK_SIZE, ws, ref_rc_pos, ref_rc_cnt
    )
    g_rc_e = torch.empty((tp_size, T, INDEX_TOPK), dtype=torch.int64, device=device)
    g_rc_c = torch.empty((tp_size, T), dtype=torch.int32, device=device)
    for r in range(tp_size):
        deepseek_v41.indexer_c1_rescore_local_shard(
            r, tp_size, q_quant, q_scale, q_w, k_cache, pt, r2r, cl, ref_blk,
            g_rc_e[r], g_rc_c[r], rpp, CAND_BLOCK_SIZE, ws,
        )
    out_rc_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_rc_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    out_rc_cnt = torch.empty((T,), dtype=torch.int32, device=device)
    deepseek_v41.indexer_merge_gathered_entries(g_rc_e, g_rc_c, None, None, out_rc_ti, None, out_rc_pos, out_rc_cnt)
    torch.cuda.synchronize()

    assert torch.equal(out_rc_cnt, ref_rc_cnt)
    assert torch.equal(out_rc_ti, ref_rc_ti)
    for t in range(T):
        c = int(ref_rc_cnt[t].item())
        assert torch.equal(out_rc_pos[t, :c], ref_rc_pos[t, :c]), f"C1 rescore pos mismatch at row {t}"


def _tp4_nvlink_worker(rank: int, world_size: int, port: int, err_queue: mp.Queue) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        has_native_ops("indexer_full_scan_tp_sharded")
        deepseek_v41 = torch.ops.keel_deepseek_v41

        torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        tp_handle = deepseek_v41.indexer_tp_create(rank, world_size, 64)
        blob = deepseek_v41.indexer_tp_export_blob(tp_handle)
        blobs = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(blobs, blob.cpu().tolist())
        blobs_t = torch.tensor(blobs, dtype=torch.uint8, device="cpu").contiguous()
        deepseek_v41.indexer_tp_import_blobs(tp_handle, blobs_t)
        torch.distributed.barrier()

        ws = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=device)
        rpp = 64

        cases = [
            (256, 2, 1, False),      # short-ctx bypass
            (131072, 1, 1, False),   # 128K decode B=1
            (131072, 1, 5, False),   # 128K verify B=1
            (131072, 8, 1, False),   # 128K decode B=8
            (32768, 2, 5, True),     # exact tie-breaking
        ]
        for ctx_len, batch, q_per_req, equal_ties in cases:
            T = batch * q_per_req
            k_cache, pt, q_quant, q_scale, q_w, r2r, cl = _make_indexer_inputs(
                device, ctx_len, batch, q_per_req, rows_per_page=rpp, equal_ties=equal_ties, seed=777 + ctx_len + batch
            )
            ref_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            ref_blk = torch.empty((T, CAND_BLOCKS), dtype=torch.int32, device=device)
            deepseek_v41.indexer_full_scan(
                q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
                ref_ti, ref_blk, rpp, CAND_BLOCK_SIZE, ctx_len, ws, ref_pos, ref_cnt,
            )

            tp_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            tp_blk = torch.empty((T, CAND_BLOCKS), dtype=torch.int32, device=device)
            deepseek_v41.indexer_full_scan_tp_sharded(
                tp_handle, q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
                tp_ti, tp_blk, rpp, CAND_BLOCK_SIZE, ctx_len, ws, tp_pos, tp_cnt,
            )
            torch.cuda.synchronize()
            assert torch.equal(tp_cnt, ref_cnt), f"rank={rank} ctx={ctx_len} cnt mismatch"
            assert torch.equal(tp_ti, ref_ti), f"rank={rank} ctx={ctx_len} ti mismatch"
            assert torch.equal(tp_blk, ref_blk), f"rank={rank} ctx={ctx_len} blk mismatch"
            for t in range(T):
                c = int(ref_cnt[t].item())
                assert torch.equal(tp_pos[t, :c], ref_pos[t, :c]), f"rank={rank} ctx={ctx_len} pos mismatch row={t}"

            ref_rc_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_rc_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            ref_rc_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            deepseek_v41.indexer_c1_rescore(
                q_quant, q_scale, q_w, k_cache, pt, r2r, cl, ref_blk, ref_rc_ti, rpp, CAND_BLOCK_SIZE, ws, ref_rc_pos, ref_rc_cnt,
            )
            tp_rc_ti = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_rc_pos = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
            tp_rc_cnt = torch.empty((T,), dtype=torch.int32, device=device)
            deepseek_v41.indexer_c1_rescore_tp_sharded(
                tp_handle, q_quant, q_scale, q_w, k_cache, pt, r2r, cl, tp_blk, tp_rc_ti, rpp, CAND_BLOCK_SIZE, ws, tp_rc_pos, tp_rc_cnt,
            )
            torch.cuda.synchronize()
            assert torch.equal(tp_rc_cnt, ref_rc_cnt), f"rank={rank} ctx={ctx_len} rc_cnt mismatch"
            assert torch.equal(tp_rc_ti, ref_rc_ti), f"rank={rank} ctx={ctx_len} rc_ti mismatch"
            for t in range(T):
                c = int(ref_rc_cnt[t].item())
                assert torch.equal(tp_rc_pos[t, :c], ref_rc_pos[t, :c]), f"rank={rank} ctx={ctx_len} rc_pos mismatch"

        # 55-replay CUDA Graph determinism across all 4 GPUs (exercises 2-slot ping-pong!)
        k_cache, pt, q_quant, q_scale, q_w, r2r, cl = _make_indexer_inputs(device, 131072, 1, 5, rows_per_page=rpp, seed=999)
        cg_ti = torch.empty((5, INDEX_TOPK), dtype=torch.int32, device=device)
        cg_pos = torch.empty((5, INDEX_TOPK), dtype=torch.int32, device=device)
        cg_cnt = torch.empty((5,), dtype=torch.int32, device=device)
        cg_blk = torch.empty((5, CAND_BLOCKS), dtype=torch.int32, device=device)
        cg_rc_ti = torch.empty((5, INDEX_TOPK), dtype=torch.int32, device=device)
        cg_rc_pos = torch.empty((5, INDEX_TOPK), dtype=torch.int32, device=device)
        cg_rc_cnt = torch.empty((5,), dtype=torch.int32, device=device)

        def run_cg():
            deepseek_v41.indexer_full_scan_tp_sharded(
                tp_handle, q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
                cg_ti, cg_blk, rpp, CAND_BLOCK_SIZE, 131072, ws, cg_pos, cg_cnt,
            )
            deepseek_v41.indexer_c1_rescore_tp_sharded(
                tp_handle, q_quant, q_scale, q_w, k_cache, pt, r2r, cl,
                cg_blk, cg_rc_ti, rpp, CAND_BLOCK_SIZE, ws, cg_rc_pos, cg_rc_cnt,
            )

        torch.distributed.barrier()
        for _ in range(3):
            run_cg()
        torch.cuda.synchronize()
        torch.distributed.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_cg()
        torch.cuda.synchronize()
        torch.distributed.barrier()

        g.replay()
        torch.cuda.synchronize()
        ref_tuple = (cg_ti.clone(), cg_pos.clone(), cg_cnt.clone(), cg_blk.clone(), cg_rc_ti.clone(), cg_rc_pos.clone(), cg_rc_cnt.clone())

        for step in range(55):
            g.replay()
            if step in (0, 1, 2, 13, 54):
                torch.cuda.synchronize()
                for idx, (r_t, c_t) in enumerate(zip(ref_tuple, (cg_ti, cg_pos, cg_cnt, cg_blk, cg_rc_ti, cg_rc_pos, cg_rc_cnt))):
                    assert torch.equal(r_t, c_t), f"rank={rank} CG replay step={step} idx={idx} mismatch"

        torch.distributed.barrier()
        deepseek_v41.indexer_tp_close(tp_handle)
        torch.distributed.destroy_process_group()
    except Exception as exc:
        err_queue.put((rank, repr(exc)))
        raise


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    torch.cuda.device_count() < 4,
    reason="Requires 4 GPUs (CUDA_VISIBLE_DEVICES=0,1,2,3) for live TP4 NVLink exchange test",
)
def test_indexer_tp4_nvlink_bit_exact_and_cg_55():
    port = free_port()
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    mp.spawn(_tp4_nvlink_worker, args=(4, port, err_q), nprocs=4, join=True)
    assert err_q.empty(), f"TP4 worker failed: {err_q.get()}"


# =============================================================================
# 3. Side-Stream Overlap Bit-Exact Parity & 55-Replay CG Determinism
# =============================================================================

@pytest.mark.parametrize("T", [1, 5, 8, 16, 64])
def test_side_stream_wqb_swa_and_overlapped_bit_exact_and_cg_55(T: int):
    """Verify WQB_RoPE || swa_insert and Indexer || (K5+WQB+swa_insert) are bit-exact vs serial + CG safe."""
    from vllm.keel.models.deepseek_v41 import ops as keel_ops

    device = torch.device("cuda:0")
    deepseek_v41 = torch.ops.keel_deepseek_v41
    gen = torch.Generator(device=device).manual_seed(500 + T)
    h_local = 16
    ring_cap = 256
    ring_stride = ring_cap * 528

    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
    w_k5, s_k5, _ = _make_fp8_w(1792, HIDDEN_SIZE, "ue8m0_block32", device, gen)
    qw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kvw = torch.ones((KV_LORA_RANK,), dtype=torch.bfloat16, device=device)
    w_q, s_q, _ = _make_fp8_w(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device, gen)
    cos_sin = _make_cos_sin(256, device)
    pos = torch.arange(T, dtype=torch.int64, device=device)
    swa_rings_init = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    req_slot_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    row_requests = torch.zeros((T,), dtype=torch.int32, device=device)

    k_cache, pt, q_quant, q_scale, q_w, r2r, cl = _make_indexer_inputs(device, 8192, 1, T, rows_per_page=64, seed=555 + T)
    ws_idx = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

    # Serial reference
    swa_s = swa_rings_init.clone()
    idx_ti_s = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    idx_pos_s = torch.empty((T, INDEX_TOPK), dtype=torch.int32, device=device)
    idx_cnt_s = torch.empty((T,), dtype=torch.int32, device=device)
    deepseek_v41.indexer_full_scan(
        q_quant, q_scale, q_w, k_cache, pt, r2r, cl, idx_ti_s, None, 64, CAND_BLOCK_SIZE, 8192, ws_idx, idx_pos_s, idx_cnt_s
    )
    q_c_s, kv_c_s = deepseek_v41.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS)
    q_s = deepseek_v41.attn_wqb_rope(q_c_s, w_q, s_q, pos, cos_sin, HEAD_DIM, NOPE_DIM)
    keel_ops.swa_rope_quant_insert(
        kv=kv_c_s, q=None, positions=pos, cos_sin_cache=cos_sin,
        swa_rings=swa_s, req_slot_ids=req_slot_ids, row_requests=row_requests,
        ring_cap=ring_cap, ring_stride_bytes=ring_stride,
    )
    torch.cuda.synchronize()

    # Overlapped (Indexer on aux_stream || K5+WQB+SWA on main_stream)
    aux_stream = torch.cuda.Stream(device=device)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    swa_o = swa_rings_init.clone()
    idx_ti_o = torch.empty_like(idx_ti_s)
    idx_pos_o = torch.empty_like(idx_pos_s)
    idx_cnt_o = torch.empty_like(idx_cnt_s)
    holder: list[torch.Tensor] = []

    def run_ovl():
        main_s = torch.cuda.current_stream(device)
        ev_fork.record(main_s)
        aux_stream.wait_event(ev_fork)
        with torch.cuda.stream(aux_stream):
            deepseek_v41.indexer_full_scan(
                q_quant, q_scale, q_w, k_cache, pt, r2r, cl, idx_ti_o, None, 64, CAND_BLOCK_SIZE, 8192, ws_idx, idx_pos_o, idx_cnt_o
            )
            ev_join.record(aux_stream)
        q_c_o, kv_c_o = deepseek_v41.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS)
        q_o = deepseek_v41.attn_wqb_rope(q_c_o, w_q, s_q, pos, cos_sin, HEAD_DIM, NOPE_DIM)
        keel_ops.swa_rope_quant_insert(
            kv=kv_c_o, q=None, positions=pos, cos_sin_cache=cos_sin,
            swa_rings=swa_o, req_slot_ids=req_slot_ids, row_requests=row_requests,
            ring_cap=ring_cap, ring_stride_bytes=ring_stride,
        )
        main_s.wait_event(ev_join)
        holder.clear()
        holder.extend([q_c_o, kv_c_o, q_o, swa_o, idx_ti_o, idx_pos_o, idx_cnt_o])

    run_ovl()
    torch.cuda.synchronize()

    assert torch.equal(holder[0], q_c_s)
    assert torch.equal(holder[1], kv_c_s)
    assert torch.equal(holder[2], q_s)
    assert torch.equal(swa_o, swa_s)
    assert torch.equal(idx_ti_o, idx_ti_s)
    assert torch.equal(idx_cnt_o, idx_cnt_s)
    assert torch.equal(idx_pos_o, idx_pos_s)

    _assert_cg_deterministic_55(run_ovl, lambda: tuple(holder))


# =============================================================================
# 4. SparseMLA SwapMrLong Boundary & 55-Replay CG Determinism
# =============================================================================

@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("batch,q_per_req", [(1, 1), (1, 5), (8, 5), (12, 5), (16, 5), (32, 5)])
def test_sparse_mla_verify_swapmr_boundary_and_cg_55(tp: int, batch: int, q_per_req: int):
    """Test SparseMLA across the kSwapMrVerifyLongMinRows=60 (B>=12) boundary."""
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
    from vllm.keel.models.deepseek_v41.step_context import KeelSwaStepMetadata

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(800 + tp * 100 + batch * 10 + q_per_req)
    n_heads = 64 // tp
    T = batch * q_per_req
    ctx = 2048
    tpp = 64
    max_pages = (ctx + tpp - 1) // tpp
    ring_cap = 256
    ring_stride = ring_cap * 528

    backend = Sm90NativeSparseMlaBackend(tp_size=tp)
    swa_rings = [torch.zeros((batch, ring_stride), dtype=torch.uint8, device=device) for _ in range(3)]
    mla_c2 = torch.zeros((max_pages + 4, 32 * 288), dtype=torch.uint8, device=device)
    mla_c1 = torch.zeros((max_pages + 4, 64 * 288), dtype=torch.uint8, device=device)
    page_table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    page_counts = torch.full((batch,), max_pages, dtype=torch.int32, device=device)
    committed_tokens = torch.full((batch,), ctx, dtype=torch.int32, device=device)
    req_slot_ids = torch.arange(batch, dtype=torch.int32, device=device)
    row_requests = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(q_per_req)
    spans = torch.zeros((batch, 3), dtype=torch.int32, device=device)
    spans[:, 0] = torch.arange(batch, dtype=torch.int32, device=device) * q_per_req
    spans[:, 1] = q_per_req
    spans[:, 2] = ctx - q_per_req
    eb = torch.full((batch,), max(0, ctx - 256), dtype=torch.int32, device=device)
    ee = torch.full((batch,), ctx - q_per_req, dtype=torch.int32, device=device)

    swa_meta = KeelSwaStepMetadata(
        req_slot_ids=req_slot_ids,
        row_requests=row_requests,
        query_spans=spans,
        page_table=page_table,
        page_counts=page_counts,
        committed_tokens=committed_tokens,
        swa_early_valid_begin=eb,
        swa_early_valid_end=ee,
        swa_late_valid_begin=eb,
        swa_late_valid_end=ee,
        swa_draft_valid_begin=eb,
        swa_draft_valid_end=ee,
        tokens_per_page=tpp,
        swa_ring_cap=ring_cap,
        swa_ring_stride_bytes=ring_stride,
        max_visible_tokens=ctx,
        device_rows=torch.tensor([T], dtype=torch.int32, device=device),
        device_requests=torch.tensor([batch], dtype=torch.int32, device=device),
    )
    backend.prepare_step_views(swa_rings, swa_meta)

    q = (torch.randn((T, n_heads, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.2).contiguous()
    cos_sin = _make_cos_sin(ctx + 16, device)
    sink = torch.zeros((n_heads,), dtype=torch.float32, device=device)
    out_c2 = torch.empty((T, n_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
    out_c1 = torch.empty((T, n_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)

    base_c2 = torch.linspace(0, ctx // 2 - 1, INDEX_TOPK, dtype=torch.int32, device=device)
    base_c1 = torch.linspace(0, ctx - 1, INDEX_TOPK, dtype=torch.int32, device=device)
    tp_c2 = base_c2.unsqueeze(0).expand(T, -1).contiguous()
    tc_c2 = torch.full((T,), INDEX_TOPK, dtype=torch.int32, device=device)
    tp_c1 = base_c1.unsqueeze(0).expand(T, -1).contiguous()
    tc_c1 = torch.full((T,), INDEX_TOPK, dtype=torch.int32, device=device)
    dummy_ti = torch.zeros((T, INDEX_TOPK), dtype=torch.int32, device=device)

    fwd = backend.forward_decode if q_per_req == 1 else backend.forward_verify

    def run():
        fwd(
            q=q, swa_cache=swa_rings[1], mla_cache=mla_c2, swa_metadata=swa_meta,
            mla_metadata=None, topk_indices=dummy_ti, compress_ratio=2, scale=HEAD_DIM ** -0.5,
            attn_sink=sink, n_local_heads=n_heads, output=out_c2, rope=cos_sin,
            topk_positions=tp_c2, topk_counts=tc_c2,
        )
        fwd(
            q=q, swa_cache=swa_rings[2], mla_cache=mla_c1, swa_metadata=swa_meta,
            mla_metadata=None, topk_indices=dummy_ti, compress_ratio=1, scale=HEAD_DIM ** -0.5,
            attn_sink=sink, n_local_heads=n_heads, output=out_c1, rope=cos_sin,
            topk_positions=tp_c1, topk_counts=tc_c1,
        )

    run()
    torch.cuda.synchronize()
    assert torch.isfinite(out_c2).all() and torch.isfinite(out_c1).all()

    if (tp == 4 and batch in (1, 12, 16)) or (tp == 8 and batch == 16):
        _assert_cg_deterministic_55(run, lambda: (out_c2, out_c1))
