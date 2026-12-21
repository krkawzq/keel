# SPDX-License-Identifier: Apache-2.0
"""High-T MoE (h_fp8, Dyn128) and SparseMLA Prefill (FP8 QK^T)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 9
            and ops.has_native_fp4_moe()
            and ops.has_native_op("sparse_mla_forward")
        ),
        reason="Requires SM90a CUDA GPU with native FP4 MoE and SparseMLA kernels",
    ),
]

E_MAIN = 384
K_MAIN = 6
H_MAIN = 5120
D_TP4 = 576
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
NUM_HEADS = 64
SWIGLU_LIMIT = 10.0

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm() / (bf.norm() + 1e-12))


def _dequant_mxfp4_expert(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    sc = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def _moe_fp32_ref_sample(
    x_bf16: torch.Tensor,
    wts: torch.Tensor,
    ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    sample_rows: torch.Tensor,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    x_f32 = x_bf16.index_select(0, sample_rows).float()
    wts_s = wts.index_select(0, sample_rows)
    ids_s = ids.index_select(0, sample_rows)
    out = torch.zeros((sample_rows.numel(), H_MAIN), device=x_bf16.device, dtype=torch.float32)
    active = torch.unique(ids_s).tolist()
    for e in active:
        mask = ids_s == e
        tok_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        w13_e = _dequant_mxfp4_expert(w13_u8[e], w13_s[e])
        w2_e = _dequant_mxfp4_expert(w2_u8[e], w2_s[e])
        d_inter = w2_e.shape[1]
        gu = x_f32[tok_idx] @ w13_e.t()
        g = gu[:, :d_inter].clamp(max=SWIGLU_LIMIT)
        u = gu[:, d_inter:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u * wts_s[tok_idx, k_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, h @ w2_e.t())
    if shared_out is not None:
        out = out + shared_out.index_select(0, sample_rows).float()
    return out


def _make_routing(T: int, dist: str, seed: int = 1234) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed + T)
    if dist == "uniform":
        probs = torch.ones(E_MAIN, device="cuda", dtype=torch.float32) / E_MAIN
    else:
        ranks = torch.arange(1, E_MAIN + 1, device="cuda", dtype=torch.float32)
        probs = ranks.pow(-1.15)
        probs = probs / probs.sum()
    ids = torch.multinomial(probs.expand(T, E_MAIN), K_MAIN, replacement=False, generator=g).to(torch.int32)
    wts = torch.softmax(torch.randn((T, K_MAIN), device="cuda", dtype=torch.float32, generator=g), dim=-1)
    return ids.contiguous(), wts.contiguous()


@pytest.fixture(scope="module")
def moe_tp4_weights():
    torch.manual_seed(2026)
    ops.moe_fp4_prepare(4, 8192, alloc_scratch=True)
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D_TP4, H_MAIN // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D_TP4, H_MAIN // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E_MAIN, H_MAIN, D_TP4 // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H_MAIN, D_TP4 // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(8192), device="cuda", dtype=torch.uint8)
    return w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch


@pytest.mark.parametrize("T", [160, 320, 512, 1024, 4096, 8192])
@pytest.mark.parametrize("dist", ["uniform", "zipf"])
def test_moe_h_fp8_parity(moe_tp4_weights, monkeypatch, T: int, dist: str):
    w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch = moe_tp4_weights
    ns = torch.ops.keel_deepseek_v41
    gen = torch.Generator(device="cuda").manual_seed(700 + T)
    x = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids, wts = _make_routing(T, dist, seed=900)
    out_bf16 = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    out_fp8 = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "0")
    sl_bf16 = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, True)
    ns.moe_combine_slots(sl_bf16, ids, None, out_bf16, False)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "1")
    sl_fp8 = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, True)
    ns.moe_combine_slots(sl_fp8, ids, None, out_fp8, False)
    torch.cuda.synchronize()

    assert torch.isfinite(out_fp8).all()
    sample = torch.linspace(0, T - 1, min(T, 32), device="cuda").long()
    ref = _moe_fp32_ref_sample(x, wts, ids, w13, w13_s, w2, w2_s, sample)
    cos_ref = cosine_similarity(out_fp8.index_select(0, sample), ref)
    rel_ref = _rel_l2(out_fp8.index_select(0, sample), ref)
    cos_b = cosine_similarity(out_fp8, out_bf16)

    assert cos_ref > 0.995, f"T={T} {dist}: cos_ref={cos_ref:.6f}"
    assert rel_ref < 0.08, f"T={T} {dist}: rel_ref={rel_ref:.5f}"
    assert cos_b > 0.997, f"T={T} {dist}: cos(h_fp8, h_bf16)={cos_b:.6f}"


def test_moe_dyn128_boundary_expert_counts_and_direct_reduce(moe_tp4_weights, monkeypatch):
    """Verify Dyn128 dynamic BM (32/64/128) across exact tile-boundary expert counts."""
    w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch = moe_tp4_weights
    ns = torch.ops.keel_deepseek_v41
    T = 4096
    gen = torch.Generator(device="cuda").manual_seed(4096)
    x = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    shared = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    ids, wts = _make_routing(T, "uniform", seed=4096)

    # Force specific experts to hit exact BM=32/64/128 boundary token counts.
    boundary_counts = [1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256]
    ids_cpu = ids.cpu()
    # Keep experts 0..11 exclusively for controlled boundary counts.
    mask_reserved = ids_cpu < len(boundary_counts)
    ids_cpu[mask_reserved] = 100 + (ids_cpu[mask_reserved] % 200)
    # Deduplicate within each row after reassignment.
    for row in range(T):
        seen = set()
        for k in range(K_MAIN):
            e = int(ids_cpu[row, k])
            while e in seen or e < len(boundary_counts):
                e = (e + 1) % E_MAIN
            seen.add(e)
            ids_cpu[row, k] = e
    cursor = 0
    probe_rows = []
    for e_idx, cnt in enumerate(boundary_counts):
        for r in range(cursor, cursor + cnt):
            ids_cpu[r, 0] = e_idx
        probe_rows.extend([cursor, cursor + cnt - 1])
        cursor += cnt
    ids = ids_cpu.to(device="cuda", dtype=torch.int32).contiguous()
    sample = torch.tensor(sorted(set(probe_rows)), device="cuda", dtype=torch.long)

    ref = _moe_fp32_ref_sample(x, wts, ids, w13, w13_s, w2, w2_s, sample, shared_out=shared)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")

    for h_fp8 in ("0", "1"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", h_fp8)
        for bf16_slots in (True, False):
            out = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
            sl = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, bf16_slots)
            ns.moe_combine_slots(sl, ids, shared, out, False)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            cos_s = cosine_similarity(out.index_select(0, sample), ref)
            rel_s = _rel_l2(out.index_select(0, sample), ref)
            assert cos_s > 0.995, f"h_fp8={h_fp8} slots={bf16_slots}: cos={cos_s:.6f}"
            assert rel_s < 0.08, f"h_fp8={h_fp8} slots={bf16_slots}: rel={rel_s:.5f}"

    # Verify W2 Direct-Reduce BF16 path on Dyn128 (T=4096) with both H_FP8=0 and H_FP8=1.
    gate_w = (torch.randn((E_MAIN, H_MAIN), device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "1")
    for h_fp8 in ("0", "1"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", h_fp8)
        tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K_MAIN, True, 1.5, "sqrtsoftplus", scratch)
        ref_sl = ns.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, False)
        ref_out = ns.moe_combine_slots(ref_sl, ti, shared, None, False)
        tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K_MAIN, True, 1.5, "sqrtsoftplus", scratch)
        dr_out = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, 4, E_MAIN, scratch, shared, None, True, False, 0)
        torch.cuda.synchronize()
        assert torch.isfinite(dr_out).all()
        cos_dr = cosine_similarity(dr_out, ref_out)
        assert cos_dr > 0.9995, f"Dyn128 DR h_fp8={h_fp8}: cos={cos_dr:.6f}"


@pytest.mark.parametrize("T", [512, 4096])
def test_moe_h_fp8_cudagraph_determinism(moe_tp4_weights, monkeypatch, T: int):
    _, _, _, _, b1_w13, b1_w2, scratch = moe_tp4_weights
    ns = torch.ops.keel_deepseek_v41
    gen = torch.Generator(device="cuda").manual_seed(555 + T)
    x = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids, wts = _make_routing(T, "zipf", seed=555)
    out_eager = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    out_graph = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "1")
    sl_e = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, True)
    ns.moe_combine_slots(sl_e, ids, None, out_eager, False)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sl_g = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, True)
        ns.moe_combine_slots(sl_g, ids, None, out_graph, False)
    g.replay()
    torch.cuda.synchronize()
    first = out_graph.clone()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_graph, first)
    assert cosine_similarity(out_graph, out_eager) > 0.99999


@dataclass
class _StubSwaMeta:
    req_slot_ids: torch.Tensor
    query_spans: torch.Tensor
    row_requests: torch.Tensor
    swa_early_valid_begin: torch.Tensor
    swa_early_valid_end: torch.Tensor
    swa_late_valid_begin: torch.Tensor
    swa_late_valid_end: torch.Tensor
    swa_draft_valid_begin: torch.Tensor
    swa_draft_valid_end: torch.Tensor
    swa_ring_cap: int
    swa_ring_stride_bytes: int
    page_table: torch.Tensor
    page_counts: torch.Tensor
    committed_tokens: torch.Tensor
    tokens_per_page: int
    max_visible_tokens: int
    device_rows: torch.Tensor | None = None
    device_requests: torch.Tensor | None = None
    query_tiles: torch.Tensor | None = None
    prefill_swa_staging_rings: Any | None = None
    prefill_swa_staging_slot_ids: torch.Tensor | None = None
    prefill_swa_staging_cap: int = 0
    prefill_swa_staging_stride_bytes: int = 0


def _apply_rope_ref(q_bf16: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    cs = cos_sin.index_select(0, positions.long()).float()
    half = ROPE_DIM // 2
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half : 2 * half].unsqueeze(1)
    out = q_bf16.clone()
    tail = q_bf16[..., NOPE_DIM:].float()
    ev, od = tail[..., 0::2], tail[..., 1::2]
    rot = torch.empty_like(tail)
    rot[..., 0::2] = ev * c + od * s
    rot[..., 1::2] = od * c - ev * s
    out[..., NOPE_DIM:] = rot.to(torch.bfloat16)
    return out


def _build_prefill_mla_case(
    T: int,
    ctx_len: int,
    long_kv: int,
    *,
    outlier_scale: float = 1.0,
    seed: int = 4242,
):
    device = torch.device("cuda")
    heads = NUM_HEADS // 4
    gen = torch.Generator(device=device).manual_seed(seed + T + ctx_len + long_kv)
    page_tokens = 64
    swa_cap = max(160, ((T + 127) // 128) * 128)
    swa_stride = swa_cap * 528

    q = (torch.randn((T, heads, HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    if outlier_scale > 1.0:
        q[::17, 0, :64] = (q[::17, 0, :64].float() * outlier_scale).to(torch.bfloat16)
    sink = torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
    angles = torch.randn((ctx_len + T + 256, 32), dtype=torch.float32, device=device, generator=gen)
    rope = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    spans = torch.tensor([[0, T, ctx_len]], dtype=torch.int32, device=device)
    row_requests = torch.zeros((T,), dtype=torch.int32, device=device)
    req_slot_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    valid_begin = torch.tensor([max(0, ctx_len - 128)], dtype=torch.int32, device=device)
    valid_end = torch.tensor([ctx_len], dtype=torch.int32, device=device)

    swa_cache = torch.zeros((1, swa_stride), dtype=torch.uint8, device=device)
    k_raw = torch.randn((1, swa_cap, HEAD_DIM), device=device, generator=gen) * 0.25
    d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
    k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
    swa_cache[:, : swa_cap * 512].view(1, swa_cap, 512).copy_(d_u8)
    swa_cache[:, swa_cap * 512 :].view(1, swa_cap, 16).copy_(s_u8)

    num_pages = max(4, (ctx_len + T + page_tokens) // page_tokens)
    cr = 0 if long_kv == ops.LONG_KV_NONE else (1 if long_kv == ops.LONG_KV_C1 else 2)
    mla_cache = None
    topk_pos = None
    topk_cnt = None
    lat_dec = None
    rows_per_page = 64

    if cr > 0:
        rows_per_page = page_tokens // cr
        pool_pages = 32
        mla_cache = torch.zeros((pool_pages, rows_per_page * 288), dtype=torch.uint8, device=device)
        page_table = (torch.arange(num_pages, dtype=torch.int32, device=device) % pool_pages).unsqueeze(0).contiguous()
        page_counts = torch.tensor([num_pages], dtype=torch.int32, device=device)
        committed_tokens = torch.tensor([ctx_len], dtype=torch.int32, device=device)

        lat_raw = torch.randn((pool_pages, rows_per_page, HEAD_DIM), device=device, generator=gen) * 0.25
        ld_u8, ls_u8 = ops.encode_nvfp4_b1_row_512(lat_raw)
        lat_dec = ops.decode_nvfp4_b1_row_512(ld_u8, ls_u8)
        mla_cache[:, : rows_per_page * 256].view(pool_pages, rows_per_page, 256).copy_(ld_u8)
        mla_cache[:, rows_per_page * 256 :].view(pool_pages, rows_per_page, 32).copy_(ls_u8)

        max_cpos = max(512, ctx_len // cr)
        k_valid = min(512, max_cpos)
        base = torch.unique(torch.linspace(0, max_cpos - 1, k_valid, device=device).to(torch.int32))
        topk_pos = torch.zeros((T, 512), dtype=torch.int32, device=device)
        topk_cnt = torch.full((T,), int(base.numel()), dtype=torch.int32, device=device)
        row_mod = torch.arange(T, dtype=torch.int32, device=device) % 4
        for j in range(4):
            mask_j = row_mod == j
            p = base.clone()
            n_diff = min(96, int(base.numel()) // 4)
            if j > 0 and n_diff > 0:
                p[-n_diff:] = (base[-n_diff:] + j * 17 + 3) % max_cpos
                p = torch.unique(p)
            topk_pos[mask_j, : p.numel()] = p
            topk_cnt[mask_j] = int(p.numel())
    else:
        page_table = torch.zeros((1, num_pages), dtype=torch.int32, device=device)
        page_counts = torch.tensor([num_pages], dtype=torch.int32, device=device)
        committed_tokens = torch.tensor([ctx_len], dtype=torch.int32, device=device)

    swa_meta = _StubSwaMeta(
        req_slot_ids=req_slot_ids,
        query_spans=spans,
        row_requests=row_requests,
        swa_early_valid_begin=valid_begin,
        swa_early_valid_end=valid_end,
        swa_late_valid_begin=valid_begin,
        swa_late_valid_end=valid_end,
        swa_draft_valid_begin=valid_begin,
        swa_draft_valid_end=valid_end,
        swa_ring_cap=swa_cap,
        swa_ring_stride_bytes=swa_stride,
        page_table=page_table,
        page_counts=page_counts,
        committed_tokens=committed_tokens,
        tokens_per_page=page_tokens,
        max_visible_tokens=ctx_len + T,
    )
    return dict(
        q=q,
        sink=sink,
        rope=rope,
        swa_cache=swa_cache,
        mla_cache=mla_cache,
        swa_meta=swa_meta,
        cr=cr,
        topk_pos=topk_pos,
        topk_cnt=topk_cnt,
        k_dec=k_dec,
        lat_dec=lat_dec,
        page_table=page_table,
        rows_per_page=rows_per_page,
        swa_cap=swa_cap,
        ctx_len=ctx_len,
    )


def _mla_fp32_ref(case: dict[str, Any], sample_rows: list[int]) -> torch.Tensor:
    device = case["q"].device
    q = case["q"]
    sink = case["sink"]
    rope = case["rope"]
    cr = case["cr"]
    ctx_len = case["ctx_len"]
    swa_cap = case["swa_cap"]
    k_dec = case["k_dec"]
    lat_dec = case["lat_dec"]
    page_table = case["page_table"]
    rows_per_page = case["rows_per_page"]
    topk_pos = case["topk_pos"]
    topk_cnt = case["topk_cnt"]

    refs = []
    for r_idx in sample_rows:
        pos = ctx_len + r_idx
        q_row = q[r_idx].float()
        lo, hi = max(0, pos - 127), pos
        slots = torch.arange(lo, hi + 1, device=device) % swa_cap
        keys = [k_dec[0, slots]]
        if cr > 0:
            cnt = int(topk_cnt[r_idx].item())
            cpos = topk_pos[r_idx, :cnt].long()
            pids = page_table[0, cpos // rows_per_page].long()
            prows = (cpos % rows_per_page).long()
            keys.append(lat_dec[pids, prows])
        kv = torch.cat(keys, dim=0).float()
        logits = (q_row @ kv.t()) * (1.0 / math.sqrt(HEAD_DIM))
        m = torch.maximum(logits.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
        w = torch.exp(logits - m)
        denom = w.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
        ctx = (w @ kv) / denom
        ref = _apply_rope_ref(ctx.unsqueeze(0).to(torch.bfloat16), torch.tensor([pos], device=device), rope).squeeze(0)
        refs.append(ref.float())
    return torch.stack(refs)


@pytest.mark.parametrize(
    "long_kv,outlier_scale",
    [
        (ops.LONG_KV_C1, 1.0),
        (ops.LONG_KV_C2, 1.0),
        (ops.LONG_KV_NONE, 1.0),
        (ops.LONG_KV_C1, 12.0),
    ],
)
@pytest.mark.parametrize("fp8_wo_handoff", [False, True])
def test_sparse_mla_prefill_fp8_qk_parity(monkeypatch, long_kv: int, outlier_scale: float, fp8_wo_handoff: bool):
    T, ctx_len = 4096, 8192
    case = _build_prefill_mla_case(T, ctx_len, long_kv, outlier_scale=outlier_scale)
    backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=fp8_wo_handoff)
    out_fp16 = torch.empty_like(case["q"])
    out_fp8 = torch.empty_like(case["q"])

    common = dict(
        mode=ops.MLA_MODE_PREFILL,
        q=case["q"],
        swa_cache=case["swa_cache"],
        mla_cache=case["mla_cache"],
        swa_metadata=case["swa_meta"],
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=case["cr"],
        attn_sink=case["sink"],
        rope=case["rope"],
        layer_group="early",
        use_prefill_staging=False,
        topk_positions=case["topk_pos"],
        topk_counts=case["topk_cnt"],
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK", "0")
    backend._dispatch(output=out_fp16, **common)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK", "1")
    backend._dispatch(output=out_fp8, **common)
    torch.cuda.synchronize()

    assert torch.isfinite(out_fp8).all()
    sample_rows = [0, 1, 2, 3, 17, T // 2, T - 4, T - 1]
    ref = _mla_fp32_ref(case, sample_rows)
    act = out_fp8[sample_rows].float()

    cos_ref = cosine_similarity(act, ref)
    rel_ref = _rel_l2(act, ref)
    cos_fp16 = cosine_similarity(out_fp8, out_fp16)

    assert cos_ref > 0.998, f"long_kv={long_kv} outlier={outlier_scale}: cos_ref={cos_ref:.6f}"
    assert rel_ref < 0.06, f"long_kv={long_kv} outlier={outlier_scale}: rel_ref={rel_ref:.5f}"
    assert cos_fp16 > 0.998, f"long_kv={long_kv} outlier={outlier_scale}: cos_fp16={cos_fp16:.6f}"


def test_sparse_mla_prefill_fp8_qk_cudagraph(monkeypatch):
    T, ctx_len = 4096, 8192
    case = _build_prefill_mla_case(T, ctx_len, ops.LONG_KV_C1)
    backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False)
    out_eager = torch.empty_like(case["q"])
    out_graph = torch.empty_like(case["q"])

    common = dict(
        mode=ops.MLA_MODE_PREFILL,
        q=case["q"],
        swa_cache=case["swa_cache"],
        mla_cache=case["mla_cache"],
        swa_metadata=case["swa_meta"],
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=case["cr"],
        attn_sink=case["sink"],
        rope=case["rope"],
        layer_group="early",
        use_prefill_staging=False,
        topk_positions=case["topk_pos"],
        topk_counts=case["topk_cnt"],
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK", "1")
    backend._dispatch(output=out_eager, **common)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        backend._dispatch(output=out_graph, **common)
    g.replay()
    torch.cuda.synchronize()
    first = out_graph.clone()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_graph, first)
    assert torch.equal(out_graph, out_eager)
