# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark & accuracy harness for High-T MoE (h_fp8, Dyn128) and SparseMLA Prefill (FP8 QK^T)."""

from __future__ import annotations

import argparse
import math
import os
import statistics
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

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


def _bench_cuda(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
    return statistics.median(times_us)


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
        D = w2_e.shape[1]
        gu = x_f32[tok_idx] @ w13_e.t()
        g = gu[:, :D].clamp(max=SWIGLU_LIMIT)
        u = gu[:, D:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u * wts_s[tok_idx, k_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, h @ w2_e.t())
    return out


def bench_moe(ts: list[int], dists: list[str], bf16_slots: bool = True, check_acc: bool = True) -> None:
    torch.manual_seed(2026)
    max_t = max(ts)
    ops.moe_fp4_prepare(4, max_t, alloc_scratch=True)
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D_TP4, H_MAIN // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D_TP4, H_MAIN // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E_MAIN, H_MAIN, D_TP4 // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H_MAIN, D_TP4 // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), device="cuda", dtype=torch.uint8)
    ns = torch.ops.keel_deepseek_v41

    print(
        f"=== MoE High-T TP4 Benchmark (bf16_slots={bf16_slots}, "
        f"BM_OV={os.environ.get('KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM', 'auto')}, "
        f"H_FP8={os.environ.get('KEEL_DEEPSEEK_V41_MOE_H_FP8', 'default')}) ==="
    )
    print(f"{'T':>6} {'dist':>8} {'us':>10} {'TFLOPS':>8} {'cos_ref':>10} {'rel_l2':>10} {'max_err':>10}")
    for dist in dists:
        for T in ts:
            g = torch.Generator(device="cuda").manual_seed(7000 + T)
            x = (torch.randn((T, H_MAIN), device="cuda", dtype=torch.float32, generator=g).clamp(-2.5, 2.5) * 0.08).to(
                torch.bfloat16
            )
            ids, wts = _make_routing(T, dist, seed=3000 + T)

            def run_once():
                return ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, bf16_slots)

            iters = 30 if T <= 4096 else 15
            warmup = 10 if T <= 4096 else 5
            us = _bench_cuda(run_once, warmup=warmup, iters=iters)
            # FLOPs: T * K * 2 * (5120 * 1152 + 576 * 5120) = T * 6 * 2 * 5120 * 1728
            tflops = (T * K_MAIN * 2.0 * H_MAIN * (3 * D_TP4)) / (us * 1e6)

            cos_s = float("nan")
            rel_l2 = float("nan")
            max_err = float("nan")
            if check_acc:
                sl = run_once()
                comb = ns.moe_combine_slots(sl, ids, None, None, False)
                s_rows = torch.arange(min(T, 64), device="cuda")
                ref = _moe_fp32_ref_sample(x, wts, ids, w13, w13_s, w2, w2_s, s_rows)
                act = comb.index_select(0, s_rows).float()
                cos_s = F.cosine_similarity(ref.flatten(), act.flatten(), dim=0).item()
                diff = act - ref
                rel_l2 = (diff.norm() / (ref.norm() + 1e-12)).item()
                max_err = diff.abs().max().item()
            print(f"{T:>6} {dist:>8} {us:>10.1f} {tflops:>8.1f} {cos_s:>10.6f} {rel_l2:>10.5f} {max_err:>10.5f}")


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
    query_tiles: torch.Tensor | None = None
    device_rows: torch.Tensor | None = None
    device_requests: torch.Tensor | None = None
    prefill_swa_staging_rings: torch.Tensor | None = None
    prefill_swa_staging_slot_ids: torch.Tensor | None = None
    prefill_swa_staging_cap: int = 0
    prefill_swa_staging_stride_bytes: int = 0


def _apply_rope_ref(q_bf16: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    cs = cos_sin.index_select(0, positions.long()).float()
    half = ROPE_DIM // 2
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half : 2 * half].unsqueeze(1)
    out = q_bf16.clone()
    tail = q_bf16[..., NOPE_DIM:].float()
    ev, od = tail[..., 0::2], tail[..., 1::2]
    rot = torch.empty_like(tail)
    if inverse:
        rot[..., 0::2] = ev * c + od * s
        rot[..., 1::2] = od * c - ev * s
    else:
        rot[..., 0::2] = ev * c - od * s
        rot[..., 1::2] = od * c + ev * s
    out[..., NOPE_DIM:] = rot.to(torch.bfloat16)
    return out


def bench_mla(configs: list[tuple[int, int, int]]) -> None:
    device = torch.device("cuda")
    tp_size = 4
    heads = NUM_HEADS // tp_size
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    print(
        f"=== SparseMLA Prefill TP4 Benchmark "
        f"(FP8_QK={os.environ.get('KEEL_DEEPSEEK_V41_MLA_PREFILL_FP8_QK', 'default')}) ==="
    )
    print(f"{'T':>6} {'ctx':>7} {'lk':>4} {'us':>10} {'cos_ref':>10} {'max_err':>10} {'rel_l2':>10}")

    for T, ctx_len, long_kv in configs:
        gen = torch.Generator(device=device).manual_seed(4242 + T + ctx_len + long_kv)
        page_tokens = 64
        swa_cap = max(160, ((T + 127) // 128) * 128)
        swa_stride = swa_cap * 528

        q = (torch.randn((T, heads, HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
        sink = torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
        angles = torch.randn((ctx_len + T + 256, 32), dtype=torch.float32, device=device, generator=gen)
        rope = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
        out = torch.empty_like(q)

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
        kwargs = dict(
            mode=ops.MLA_MODE_PREFILL,
            q=q,
            swa_cache=swa_cache,
            mla_cache=mla_cache,
            swa_metadata=swa_meta,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=cr,
            attn_sink=sink,
            output=out,
            rope=rope,
            layer_group="early",
            use_prefill_staging=False,
            topk_positions=topk_pos,
            topk_counts=topk_cnt,
        )

        us = _bench_cuda(lambda: backend._dispatch(**kwargs), warmup=5, iters=20)

        # Verify accuracy on 16 sampled rows across start, mid, end
        sample_rows = [0, 1, 2, 3, T // 4, T // 2, T // 2 + 1, T - 4, T - 2, T - 1]
        refs, acts = [], []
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
            ref = _apply_rope_ref(ctx.unsqueeze(0).to(torch.bfloat16), torch.tensor([pos], device=device), rope, inverse=True).squeeze(0)
            refs.append(ref.float())
            acts.append(out[r_idx].float())
        ref_t = torch.stack(refs)
        act_t = torch.stack(acts)
        cos_s = F.cosine_similarity(ref_t.flatten(), act_t.flatten(), dim=0).item()
        diff = act_t - ref_t
        max_err = diff.abs().max().item()
        rel_l2 = (diff.norm() / (ref_t.norm() + 1e-12)).item()
        lk_name = "SWA" if cr == 0 else (f"C{cr}")
        print(f"{T:>6} {ctx_len:>7} {lk_name:>4} {us:>10.1f} {cos_s:>10.6f} {max_err:>10.5f} {rel_l2:>10.5f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "moe", "mla"], default="all")
    args = ap.parse_args()
    if args.only in ("all", "moe"):
        bench_moe([160, 320, 512, 1024, 4096, 8192, 16384], ["uniform", "zipf"], bf16_slots=True, check_acc=True)
    if args.only in ("all", "mla"):
        bench_mla([
            (4096, 8192, ops.LONG_KV_C1),
            (4096, 49152, ops.LONG_KV_C1),
            (8192, 8192, ops.LONG_KV_C1),
            (8192, 49152, ops.LONG_KV_C1),
            (8192, 65536, ops.LONG_KV_C2),
            (16384, 8192, ops.LONG_KV_C1),
            (16384, 49152, ops.LONG_KV_C1),
            (16384, 65536, ops.LONG_KV_C2),
            (16384, 8192, ops.LONG_KV_NONE),
        ])


if __name__ == "__main__":
    main()
