# SPDX-License-Identifier: Apache-2.0
"""C1 rescoring, sparse MLA verification and fused attention."""

from __future__ import annotations

import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.attention import _build_sparse_mla_case
from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import (
    Sm90NativeSparseMlaBackend,
)

pytestmark = pytest.mark.gpu

H_MODEL = 5120
Q_LORA = 1280
KV_LORA = 512
HEAD_DIM = 192
NOPE_DIM = 128
RMS_EPS = 1e-6


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


requires_sm90 = pytest.mark.skipif(not _is_sm90(), reason="Requires SM90 (Hopper) GPU")
requires_4gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 4),
    reason="Requires >=4 SM90 GPUs for TP4 C1 Rescore test",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _quant_fp8_k128(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x_bf16.shape
    T_al = ((T + 127) // 128) * 128
    xf = x_bf16.float().view(T, K // 128, 128)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-10)
    scale = amax / 448.0
    x_fp8 = (xf / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(T, K).view(torch.uint8).contiguous()
    x_sc = torch.zeros((K // 128, T_al), dtype=torch.float32, device=x_bf16.device)
    x_sc[:, :T] = scale.transpose(0, 1)
    return x_fp8, x_sc.view(torch.int32).contiguous()


def _make_cos_sin(device: torch.device, max_pos: int = 4096) -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def _make_c1_rescore_case(
    row_counts: list[int],
    ctx_len: int,
    dev: torch.device,
    *,
    seed: int = 100,
    overlap: float = 0.85,
    include_sentinels: bool = False,
    duplicate_cands: bool = False,
):
    B = len(row_counts)
    T_active = sum(row_counts)
    n_sentinels = 7 if include_sentinels else 0
    T = T_active + n_sentinels
    tpp = 64
    pages_per_req = (ctx_len + tpp - 1) // tpp
    num_bank_reqs = min(max(B, 1), 16)
    total_pages = num_bank_reqs * pages_per_req
    g = torch.Generator(device=dev).manual_seed(seed)

    k_cache = torch.randint(0, 256, (total_pages, tpp, 68), dtype=torch.uint8, device=dev, generator=g)
    k_cache_flat = k_cache.view(total_pages, tpp * 68)
    k_cache_flat[:, tpp * 64 :] = torch.randint(
        124, 131, (total_pages, tpp * 4), dtype=torch.uint8, device=dev, generator=g
    )
    q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    q_scale = torch.randint(124, 131, (T, 32, 4), dtype=torch.uint8, device=dev, generator=g)
    weights = torch.randn((T, 32), dtype=torch.float32, device=dev, generator=g) * 0.25 + 0.5

    page_table = torch.empty((B, pages_per_req), dtype=torch.int32, device=dev)
    for b in range(B):
        base = (b % num_bank_reqs) * pages_per_req
        page_table[b] = torch.arange(base, base + pages_per_req, dtype=torch.int32, device=dev)

    row_requests = torch.empty((T,), dtype=torch.int32, device=dev)
    row_causal_limits = torch.empty((T,), dtype=torch.int32, device=dev)
    total_blks = ctx_len // 8
    max_cand = 2048
    cand = torch.full((T, max_cand), -1, dtype=torch.int32, device=dev)

    row_off = 0
    for b, r_req in enumerate(row_counts):
        base_lim = max(16, ctx_len - r_req - (b % 7))
        for j in range(r_req):
            row_requests[row_off + j] = b
            row_causal_limits[row_off + j] = min(ctx_len, base_lim + j + 1)

        if total_blks <= max_cand:
            base_c = torch.arange(total_blks, dtype=torch.int32, device=dev)
            if total_blks < max_cand:
                base_c = torch.cat([base_c, torch.full((max_cand - total_blks,), -1, dtype=torch.int32, device=dev)])
            cand[row_off : row_off + r_req] = base_c.unsqueeze(0)
        else:
            shard_sz = max_cand // 4
            n_sh_s = int(shard_sz * overlap)
            n_df_s = shard_sz - n_sh_s
            need = 4 * (n_sh_s + n_df_s * r_req)
            perm = torch.randperm(total_blks, device=dev, generator=g)[:need].to(torch.int32)
            off = 0
            shards_by_row = [[] for _ in range(r_req)]
            for _ in range(4):
                sh = perm[off : off + n_sh_s]
                off += n_sh_s
                for j in range(r_req):
                    uq = perm[off : off + n_df_s]
                    off += n_df_s
                    shards_by_row[j].append(torch.cat([sh, uq]))
            for j in range(r_req):
                row_c = torch.cat(shards_by_row[j])
                if duplicate_cands and r_req > 1:
                    # Inject sparse invalid (-1) slots mid-list to exercise non-contiguous candidate lists
                    row_c[10] = -1
                    row_c[512 + 7] = -1
                cand[row_off + j] = row_c
        row_off += r_req

    if include_sentinels:
        # Mix negative req_id, out-of-range req_id, and causal_limit <= 0 sentinels
        for s_i in range(n_sentinels):
            r = T_active + s_i
            if s_i % 3 == 0:
                row_requests[r] = -1
                row_causal_limits[r] = 128
            elif s_i % 3 == 1:
                row_requests[r] = 0
                row_causal_limits[r] = 0
            else:
                row_requests[r] = B + 5
                row_causal_limits[r] = 64

    return q_quant, q_scale, weights, k_cache, page_table, row_requests, row_causal_limits, cand


def _run_c1_rescore_1row_ref(
    kops, q_quant, q_scale, weights, k_cache, page_table, row_requests, row_causal_limits, cand
):
    """Run C1 rescore with T=1 per call (guaranteed 1-row path) as exact reference."""
    T = q_quant.shape[0]
    dev = q_quant.device
    ref_topk = torch.empty((T, 512), dtype=torch.int32, device=dev)
    ref_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
    ref_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
    ws_bytes = int(kops.indexer_c1_rescore_workspace_bytes(1, cand.shape[1]))
    ws = torch.empty((max(ws_bytes, 64),), dtype=torch.uint8, device=dev)
    for r in range(T):
        kops.indexer_c1_rescore(
            q_quant[r : r + 1],
            q_scale[r : r + 1],
            weights[r : r + 1],
            k_cache,
            page_table,
            row_requests[r : r + 1],
            row_causal_limits[r : r + 1],
            cand[r : r + 1],
            ref_topk[r : r + 1],
            64,
            8,
            ws,
            ref_pos[r : r + 1],
            ref_cnt[r : r + 1],
        )
    return ref_topk, ref_pos, ref_cnt


# ---------------------------------------------------------------------------
# 1. C1 Candidate Rescore MR4/MR5 (TP1 + Ragged + CG + 4-GPU TP4)
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize(
    "B,r_req,ctx_len,overlap",
    [
        (16, 5, 4096, 1.0),
        (32, 5, 16384, 1.0),
        (64, 5, 16384, 1.0),
        (128, 4, 16384, 1.0),
        (128, 5, 16384, 1.0),
        (32, 5, 65536, 0.85),
        (64, 5, 65536, 0.80),
        (128, 4, 65536, 0.75),
        (64, 3, 131072, 0.85),
        (80, 2, 65536, 0.85),
        (160, 1, 65536, 1.0),
    ],
)
def test_c1_rescore_mr_tp1_exact_parity(B: int, r_req: int, ctx_len: int, overlap: float) -> None:
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    q_q, q_s, w, kc, pt, rr, lim, cand = _make_c1_rescore_case(
        [r_req] * B, ctx_len, dev, seed=15300 + B * 13 + r_req + ctx_len // 1024, overlap=overlap
    )
    T = q_q.shape[0]
    topk = torch.empty((T, 512), dtype=torch.int32, device=dev)
    pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
    cnt = torch.empty((T,), dtype=torch.int32, device=dev)
    ws_bytes = int(kops.indexer_c1_rescore_workspace_bytes(T, cand.shape[1]))
    ws = torch.empty((max(ws_bytes, 64),), dtype=torch.uint8, device=dev)

    kops.indexer_c1_rescore(q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt)
    ref_topk, ref_pos, ref_cnt = _run_c1_rescore_1row_ref(kops, q_q, q_s, w, kc, pt, rr, lim, cand)
    torch.cuda.synchronize(dev)

    assert torch.equal(cnt, ref_cnt), f"topk_counts mismatch (B={B}, r={r_req}, L={ctx_len})"
    assert torch.equal(topk, ref_topk), f"topk_indices mismatch (B={B}, r={r_req}, L={ctx_len})"
    assert torch.equal(pos, ref_pos), f"topk_positions mismatch (B={B}, r={r_req}, L={ctx_len})"


@requires_sm90
@pytest.mark.parametrize("ctx_len", [16384, 65536, 262144])
def test_c1_rescore_mr_ragged_sentinels_and_cuda_graph(ctx_len: int) -> None:
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    # Mixed ragged row counts (1..5) summing to > 330 so max_r=5 is engaged!
    pattern = [5, 1, 4, 2, 3, 5, 5, 2, 1, 4]
    row_counts = (pattern * 12)[:115]  # ~368 active rows + 7 sentinels
    q_q, q_s, w, kc, pt, rr, lim, cand = _make_c1_rescore_case(
        row_counts,
        ctx_len,
        dev,
        seed=15399 + ctx_len,
        overlap=0.0 if ctx_len == 262144 else 0.80,
        include_sentinels=True,
        duplicate_cands=(ctx_len > 16384),
    )
    T = q_q.shape[0]
    topk = torch.empty((T, 512), dtype=torch.int32, device=dev)
    pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
    cnt = torch.empty((T,), dtype=torch.int32, device=dev)
    ws_bytes = int(kops.indexer_c1_rescore_workspace_bytes(T, cand.shape[1]))
    ws = torch.empty((max(ws_bytes, 64),), dtype=torch.uint8, device=dev)

    # Eager parity vs 1-row reference
    kops.indexer_c1_rescore(q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt)
    ref_topk, ref_pos, ref_cnt = _run_c1_rescore_1row_ref(kops, q_q, q_s, w, kc, pt, rr, lim, cand)
    torch.cuda.synchronize(dev)
    assert torch.equal(cnt, ref_cnt)
    assert torch.equal(topk, ref_topk)
    assert torch.equal(pos, ref_pos)

    # CUDA Graph capture & replay with dynamic in-place mutation of inputs
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        for _ in range(3):
            kops.indexer_c1_rescore(q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt)
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        kops.indexer_c1_rescore(q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt)
    s.synchronize()

    # Mutate q_quant & weights in-place, replay graph, verify exact match vs fresh 1-row ref
    gen = torch.Generator(device=dev).manual_seed(8888 + ctx_len)
    q_q.copy_(torch.randint(0, 256, q_q.shape, dtype=torch.uint8, device=dev, generator=gen))
    w.copy_(torch.randn(w.shape, dtype=torch.float32, device=dev, generator=gen) * 0.3 + 0.4)
    topk.fill_(-99)
    pos.fill_(-99)
    cnt.fill_(-99)
    g.replay()
    torch.cuda.synchronize(dev)
    ref_topk2, ref_pos2, ref_cnt2 = _run_c1_rescore_1row_ref(kops, q_q, q_s, w, kc, pt, rr, lim, cand)
    torch.cuda.synchronize(dev)
    assert torch.equal(cnt, ref_cnt2)
    assert torch.equal(topk, ref_topk2)
    assert torch.equal(pos, ref_pos2)


def _tp4_c1_rescore_parity_worker(rank: int, port: int, err_q) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=4)
        assert ops.has_native_ops()
        kops = torch.ops.keel_deepseek_v41
        dev = torch.device(f"cuda:{rank}")

        h = int(kops.indexer_tp_create(rank, 4, 1024))
        blob = kops.indexer_tp_export_blob(h).to(dev)
        blobs = [torch.empty_like(blob) for _ in range(4)]
        dist.all_gather(blobs, blob)
        kops.indexer_tp_import_blobs(h, torch.stack([b.cpu() for b in blobs], dim=0).contiguous())
        dist.barrier()

        configs = [
            ("L16K_B64_r5", [5] * 64, 16384, 1.0, False),
            ("L16K_B128_r4", [4] * 128, 16384, 1.0, False),
            ("L64K_B64_r5", [5] * 64, 65536, 0.85, False),
            ("L64K_B128_r5", [5] * 128, 65536, 0.85, False),
            ("L64K_ragged_sent", ([5, 1, 4, 2, 3] * 24), 65536, 0.80, True),
            ("L256K_disjoint", [5] * 68, 262144, 0.0, True),
        ]
        for name, row_counts, ctx_len, overlap, sentinels in configs:
            q_q, q_s, w, kc, pt, rr, lim, cand = _make_c1_rescore_case(
                row_counts, ctx_len, dev, seed=4242 + ctx_len + len(row_counts), overlap=overlap, include_sentinels=sentinels
            )
            T = q_q.shape[0]
            topk = torch.empty((T, 512), dtype=torch.int32, device=dev)
            pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cnt = torch.empty((T,), dtype=torch.int32, device=dev)
            ws_bytes = int(kops.indexer_c1_rescore_workspace_bytes(T, cand.shape[1]))
            ws = torch.empty((max(ws_bytes, 64),), dtype=torch.uint8, device=dev)

            # Capture & replay TP4 CUDA Graph!
            s = torch.cuda.Stream(device=dev)
            dist.barrier()
            with torch.cuda.stream(s):
                for _ in range(2):
                    kops.indexer_c1_rescore_tp_sharded(
                        h, q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt
                    )
            s.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                kops.indexer_c1_rescore_tp_sharded(
                    h, q_q, q_s, w, kc, pt, rr, lim, cand, topk, 64, 8, ws, pos, cnt
                )
            s.synchronize()
            dist.barrier()
            topk.fill_(-7)
            pos.fill_(-7)
            cnt.fill_(-7)
            g.replay()
            torch.cuda.synchronize(dev)
            dist.barrier()

            # Verify all 4 ranks agree identically!
            topk_r0 = topk.clone()
            pos_r0 = pos.clone()
            cnt_r0 = cnt.clone()
            dist.broadcast(topk_r0, src=0)
            dist.broadcast(pos_r0, src=0)
            dist.broadcast(cnt_r0, src=0)
            assert torch.equal(topk, topk_r0), f"{name}: rank {rank} topk != rank 0"
            assert torch.equal(pos, pos_r0), f"{name}: rank {rank} pos != rank 0"
            assert torch.equal(cnt, cnt_r0), f"{name}: rank {rank} cnt != rank 0"

            # Verify rank 0 matches single-GPU 1-row exact reference (identical K/Q on all ranks)!
            if rank == 0:
                ref_topk, ref_pos, ref_cnt = _run_c1_rescore_1row_ref(
                    kops, q_q, q_s, w, kc, pt, rr, lim, cand
                )
                torch.cuda.synchronize(dev)
                assert torch.equal(cnt, ref_cnt), f"{name}: TP4 MR cnt != 1-row ref"
                assert torch.equal(topk, ref_topk), f"{name}: TP4 MR topk != 1-row ref"
                assert torch.equal(pos, ref_pos), f"{name}: TP4 MR pos != 1-row ref"
            dist.barrier()

        if hasattr(kops, "indexer_tp_destroy"):
            kops.indexer_tp_destroy(h)
        dist.destroy_process_group()
    except BaseException as exc:
        err_q.put((rank, repr(exc)))
        raise


@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_c1_rescore_mr_tp4_4gpu_exact_parity_and_cuda_graph() -> None:
    port = free_port()
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    mp.spawn(_tp4_c1_rescore_parity_worker, args=(port, err_q), nprocs=4, join=True)
    assert err_q.empty(), f"TP4 worker error: {err_q.get()}"


# ---------------------------------------------------------------------------
# 2. SparseMLA RowsS16<16,5> Parity, Dispatch, fp8_only & CUDA Graph
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize(
    "B,r_req,ctx_len",
    [
        (16, 5, 4096),
        (32, 5, 4096),
        (64, 5, 4096),
        (80, 5, 4096),
        (96, 5, 16384),
        (128, 5, 4096),
        (128, 5, 16384),
    ],
)
def test_sparse_mla_verify_k4_parity_and_fp8_only(B: int, r_req: int, ctx_len: int) -> None:
    assert ops.has_native_ops()
    dev = torch.device("cuda:0")
    backend_bf16 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
    backend_dual = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)
    backend_fp8 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=True)

    kwargs, out_bf16, _ = _build_sparse_mla_case(
        device=dev,
        tp_size=4,
        mode=ops.MLA_MODE_VERIFY,
        long_kv=ops.LONG_KV_C1,
        num_requests=B,
        rows_per_req=r_req,
        ctx_len=ctx_len,
        populate_data=True,
        seed=15320 + B + ctx_len,
    )
    backend_bf16._dispatch(**kwargs)
    torch.cuda.synchronize(dev)
    res_bf16 = out_bf16.clone()
    assert torch.isfinite(res_bf16).all(), f"Non-finite output for B={B} L={ctx_len}"

    # Verify first 2 and last 2 requests (including Row 4!) against 1-request SwapS16 reference
    check_reqs = sorted({0, 1, B - 2, B - 1})
    swa_meta = kwargs["swa_metadata"]
    for req_idx in check_reqs:
        r0 = req_idx * r_req
        r1 = r0 + r_req
        single_meta = types.SimpleNamespace(
            req_slot_ids=swa_meta.req_slot_ids[req_idx : req_idx + 1].contiguous(),
            row_requests=torch.zeros((r_req,), dtype=torch.int32, device=dev),
            query_spans=torch.tensor(
                [[0, r_req, int(swa_meta.query_spans[req_idx, 2].item())]], dtype=torch.int32, device=dev
            ),
            swa_early_valid_begin=swa_meta.swa_early_valid_begin[req_idx : req_idx + 1].contiguous(),
            swa_early_valid_end=swa_meta.swa_early_valid_end[req_idx : req_idx + 1].contiguous(),
            swa_late_valid_begin=swa_meta.swa_late_valid_begin[req_idx : req_idx + 1].contiguous(),
            swa_late_valid_end=swa_meta.swa_late_valid_end[req_idx : req_idx + 1].contiguous(),
            swa_draft_valid_begin=swa_meta.swa_draft_valid_begin[req_idx : req_idx + 1].contiguous(),
            swa_draft_valid_end=swa_meta.swa_draft_valid_end[req_idx : req_idx + 1].contiguous(),
            swa_ring_cap=swa_meta.swa_ring_cap,
            swa_ring_stride_bytes=swa_meta.swa_ring_stride_bytes,
            prefill_swa_staging_rings=None,
            page_table=swa_meta.page_table[req_idx : req_idx + 1].contiguous(),
            page_counts=swa_meta.page_counts[req_idx : req_idx + 1].contiguous(),
            committed_tokens=swa_meta.committed_tokens[req_idx : req_idx + 1].contiguous(),
            tokens_per_page=swa_meta.tokens_per_page,
            max_visible_tokens=swa_meta.max_visible_tokens,
            device_rows=torch.tensor([r_req], dtype=torch.int32, device=dev),
            device_requests=torch.tensor([1], dtype=torch.int32, device=dev),
            query_tiles=None,
        )
        ref_out = torch.empty((r_req, *out_bf16.shape[1:]), dtype=out_bf16.dtype, device=dev)
        ref_kw = dict(kwargs)
        ref_kw["q"] = kwargs["q"][r0:r1].contiguous()
        ref_kw["swa_metadata"] = single_meta
        ref_kw["output"] = ref_out
        if kwargs.get("topk_positions") is not None:
            ref_kw["topk_positions"] = kwargs["topk_positions"][r0:r1].contiguous()
            ref_kw["topk_counts"] = kwargs["topk_counts"][r0:r1].contiguous()
        elif kwargs.get("topk_indices") is not None:
            ref_kw["topk_indices"] = kwargs["topk_indices"][r0:r1].contiguous()
        backend_bf16._dispatch(**ref_kw)
        torch.cuda.synchronize(dev)

        got = res_bf16[r0:r1]
        cs = _cos_sim(got, ref_out)
        mad = (got.float() - ref_out.float()).abs().max().item()
        assert cs >= 0.9999, f"B={B} L={ctx_len} req={req_idx}: cos_sim={cs:.6f} < 0.9999 (mad={mad:.4e})"
        assert mad < 1e-2, f"B={B} L={ctx_len} req={req_idx}: max_abs_diff={mad:.4e} >= 1e-2"

    # Also verify fp8_only=True path skips BF16 stores and produces exact FP8 handoff for WO_AB!
    if B in (80, 128):
        kops = torch.ops.keel_deepseek_v41
        g_local, o_lora_rank = 2, 512
        gen = torch.Generator(device=dev).manual_seed(15329 + B)
        wa = (torch.randn((g_local * o_lora_rank, 4096), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
        sa_raw = torch.randint(122, 130, (g_local * o_lora_rank, 4096 // 32), dtype=torch.uint8, device=dev, generator=gen)
        wa, sa = kops.attn_prealign_e8m0_k128(wa, sa_raw)
        wa3 = wa.view(g_local, o_lora_rank, 4096)
        wb = (torch.randn((H_MODEL, g_local * o_lora_rank), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
        sb_raw = torch.randint(122, 130, (H_MODEL, (g_local * o_lora_rank) // 32), dtype=torch.uint8, device=dev, generator=gen)
        wb, sb = kops.attn_prealign_e8m0_k128(wb, sb_raw)

        out_dual = torch.empty_like(out_bf16)
        kw_dual = dict(kwargs, output=out_dual)
        backend_dual._dispatch(**kw_dual)
        y_dual = kops.attn_wo_ab_small_t(out_dual, wa3, sa, wb, sb, False, True)

        out_fp8 = torch.full_like(out_bf16, 123.0)
        kw_fp8 = dict(kwargs, output=out_fp8)
        backend_fp8._dispatch(**kw_fp8)
        y_fp8 = kops.attn_wo_ab_small_t(out_fp8, wa3, sa, wb, sb, False, True)
        torch.cuda.synchronize(dev)
        assert torch.all(out_fp8 == 123.0), f"fp8_only unexpectedly wrote BF16 output for B={B}"
        assert torch.equal(y_dual, y_fp8), f"fp8_only WO_AB mismatch for B={B} L={ctx_len}"


# ---------------------------------------------------------------------------
# 3. K5 + SWA Epilogue Fusion (`mhc_attn_k5_from_fp8_swa`)
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("T", [17, 64, 80, 160, 320, 512])
@pytest.mark.parametrize("use_min_pos", [False, True])
def test_k5_swa_fusion_bit_exact_and_wqb_handoff(T: int, use_min_pos: bool) -> None:
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15340 + T + (100 if use_min_pos else 0))

    x_bf16 = (torch.randn((T, H_MODEL), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    x_fp8, x_sc = _quant_fp8_k128(x_bf16)
    wk5 = (torch.randn((Q_LORA + KV_LORA, H_MODEL), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sk5_raw = torch.randint(122, 130, (Q_LORA + KV_LORA, H_MODEL // 32), dtype=torch.uint8, device=dev, generator=gen)
    wk5, sk5 = kops.attn_prealign_e8m0_k128(wk5, sk5_raw)
    q_nw = (torch.randn((Q_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((KV_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)

    cos_sin = _make_cos_sin(dev, max_pos=4096)
    ring_cap = 256
    ring_stride = ring_cap * 528
    B = max(4, (T + 4) // 5)
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    row_requests = (torch.arange(T, dtype=torch.int32, device=dev) // 5).clamp(max=B - 1)
    # Include ring wraparound (pos >= 256) AND negative sentinel positions (pos == -1)
    positions = (torch.arange(T, dtype=torch.int32, device=dev) * 3 + 250) % 2048
    if T >= 17:
        positions[3] = -1
        positions[T - 1] = -2
    req_min_write_pos = (
        torch.full((B,), 300, dtype=torch.int32, device=dev) if use_min_pos else None
    )

    rings_ref = torch.randint(0, 256, (B + 2, ring_stride), dtype=torch.uint8, device=dev, generator=gen)
    rings_fused = rings_ref.clone()

    # Unfused reference
    qr_ref, kv_ref = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS)
    kops.swa_rope_quant_insert(
        kv_ref, None, positions, cos_sin, rings_ref, req_slot_ids, row_requests,
        ring_cap, ring_stride, req_min_write_pos,
    )

    # Fused K5+SWA
    qr_fused, kv_fused = kops.mhc_attn_k5_from_fp8_swa(
        x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS,
        positions, cos_sin, rings_fused, req_slot_ids, row_requests,
        ring_cap, ring_stride, req_min_write_pos,
    )
    torch.cuda.synchronize(dev)

    assert torch.equal(qr_fused, qr_ref), f"qr mismatch (T={T}, min_pos={use_min_pos})"
    assert torch.equal(kv_fused, kv_ref), f"kv mismatch (T={T}, min_pos={use_min_pos})"
    assert torch.equal(rings_fused, rings_ref), f"swa_rings mismatch (T={T}, min_pos={use_min_pos})"

    # Verify WQB FP8 handoff published by mhc_attn_k5_from_fp8_swa is bit-exact!
    wwqb = (torch.randn((32 * HEAD_DIM, Q_LORA), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    swqb_raw = torch.randint(122, 130, (32 * HEAD_DIM, Q_LORA // 32), dtype=torch.uint8, device=dev, generator=gen)
    wwqb, swqb = kops.attn_prealign_e8m0_k128(wwqb, swqb_raw)
    pos_i64 = positions.clamp_min(0).to(torch.int64)
    q_handoff = kops.attn_wqb_rope(qr_fused, wwqb, swqb, pos_i64, cos_sin, HEAD_DIM, NOPE_DIM, True)
    q_cloned = kops.attn_wqb_rope(qr_fused.clone(), wwqb, swqb, pos_i64, cos_sin, HEAD_DIM, NOPE_DIM, True)
    torch.cuda.synchronize(dev)
    assert torch.equal(q_handoff, q_cloned), f"K5+SWA -> WQB FP8 handoff mismatch (T={T})"


@requires_sm90
@pytest.mark.parametrize("T", [64, 320])
def test_k5_swa_fusion_cuda_graph_determinism(T: int) -> None:
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15349 + T)

    x_bf16 = (torch.randn((T, H_MODEL), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    x_fp8, x_sc = _quant_fp8_k128(x_bf16)
    wk5 = (torch.randn((Q_LORA + KV_LORA, H_MODEL), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sk5_raw = torch.randint(122, 130, (Q_LORA + KV_LORA, H_MODEL // 32), dtype=torch.uint8, device=dev, generator=gen)
    wk5, sk5 = kops.attn_prealign_e8m0_k128(wk5, sk5_raw)
    q_nw = (torch.randn((Q_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((KV_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    cos_sin = _make_cos_sin(dev)
    ring_cap = 256
    ring_stride = ring_cap * 528
    B = (T + 4) // 5
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    row_requests = (torch.arange(T, dtype=torch.int32, device=dev) // 5).clamp(max=B - 1)
    positions = (torch.arange(T, dtype=torch.int32, device=dev) + 100) % 2048

    rings_eager = torch.zeros((B + 2, ring_stride), dtype=torch.uint8, device=dev)
    qr_ref, kv_ref = kops.mhc_attn_k5_from_fp8_swa(
        x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS,
        positions, cos_sin, rings_eager, req_slot_ids, row_requests, ring_cap, ring_stride, None,
    )
    torch.cuda.synchronize(dev)

    rings_cg = torch.zeros_like(rings_eager)
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        for _ in range(3):
            kops.mhc_attn_k5_from_fp8_swa(
                x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS,
                positions, cos_sin, rings_cg, req_slot_ids, row_requests, ring_cap, ring_stride, None,
            )
    s.synchronize()
    rings_cg.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        qr_g, kv_g = kops.mhc_attn_k5_from_fp8_swa(
            x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS,
            positions, cos_sin, rings_cg, req_slot_ids, row_requests, ring_cap, ring_stride, None,
        )
    s.synchronize()
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(qr_g, qr_ref)
    assert torch.equal(kv_g, kv_ref)
    assert torch.equal(rings_cg, rings_eager)


# ---------------------------------------------------------------------------
# 4. Step-Prep Micro-Fusions (`gather_step_workspace_state` + Draft batch views)
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("B,r_req", [(16, 5), (64, 5), (128, 5)])
def test_gather_step_workspace_state_fused_causal_limits_and_cg(B: int, r_req: int) -> None:
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    T = B * r_req
    max_seqs = B + 8
    sentinel_req = B - 1

    req_slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    req_slot_ids[-1] = -1  # sentinel slot
    row_requests = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(r_req)
    positions_i32 = torch.arange(T, dtype=torch.int32, device=dev) * 7
    positions_i32[0] = 0
    positions_i32[1] = -1
    positions_i32[2] = -5
    positions_i32[T - 1] = 12345  # belongs to sentinel_req

    query_spans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    device_rows = torch.tensor([T], dtype=torch.int32, device=dev)
    device_requests = torch.tensor([B], dtype=torch.int32, device=dev)
    gather_flags = torch.zeros((4,), dtype=torch.int32, device=dev)

    ws_vb = torch.arange(max_seqs, dtype=torch.int32, device=dev)
    ws_ve = ws_vb + 64
    out_safe_slot = torch.empty((B,), dtype=torch.int64, device=dev)
    out_pos_i64 = torch.empty((T,), dtype=torch.int64, device=dev)
    out_input_ids = torch.empty((T,), dtype=torch.int32, device=dev)
    out_vb = torch.empty((B,), dtype=torch.int32, device=dev)
    out_ve = torch.empty((B,), dtype=torch.int32, device=dev)
    out_lim1 = torch.full((T,), -99, dtype=torch.int32, device=dev)
    out_lim2 = torch.full((T,), -99, dtype=torch.int32, device=dev)

    def _ref_limits(pos_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l1 = (pos_t + 1).clamp_min(0)
        l1 = l1.masked_fill(row_requests.eq(sentinel_req), 0)
        l2 = torch.bitwise_right_shift(l1, 1)
        return l1, l2

    # 1. Backwards-compatible call WITHOUT optional causal limit args
    kops.gather_step_workspace_state(
        req_slot_ids, positions_i32, row_requests, query_spans, device_rows, device_requests,
        gather_flags, None, ws_vb, ws_ve, None, None, None, None, None, None, None, None, None,
        None, None, None, None, out_safe_slot, out_pos_i64, out_input_ids, None, None,
        out_vb, out_ve, None, None, None, None, None, None, None, None, None,
        None, 1, None, 2, 64,
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(out_pos_i64, positions_i32.to(torch.int64))

    # Gather distinct MLA and Indexer pages in the same graph as the causal limits.
    gather_flags[0] = 1
    ws_mla = torch.arange(max_seqs * 4, dtype=torch.int32, device=dev).view(-1, 4)
    ws_idx = ws_mla + 1000
    counts = torch.full((max_seqs,), 4, dtype=torch.int32, device=dev)
    out_mla = torch.empty_like(ws_mla[:B])
    out_idx = torch.empty_like(out_mla)
    n_mla = torch.empty_like(req_slot_ids)
    n_idx = torch.empty_like(req_slot_ids)
    idx_map = torch.empty_like(out_pos_i64)

    def _run_fused():
        kops.gather_step_workspace_state(
            req_slot_ids, positions_i32, row_requests, query_spans, device_rows, device_requests,
            gather_flags, None, ws_vb, ws_ve, None, None, None, None, None, None, None, None, None,
            ws_mla, ws_idx, counts, counts, out_safe_slot, out_pos_i64, out_input_ids, None, None,
            out_vb, out_ve, None, None, None, None, None, None, None, out_mla, n_mla,
            idx_map, 1, None, 2, 64, out_idx, n_idx, out_lim1, out_lim2, sentinel_req,
        )

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        _run_fused()
    s.synchronize()
    ref1, ref2 = _ref_limits(positions_i32)
    assert torch.equal(out_lim1, ref1)
    assert torch.equal(out_lim2, ref2)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _run_fused()
    s.synchronize()

    # Mutate positions in-place and replay graph
    positions_i32.copy_(torch.arange(T, dtype=torch.int32, device=dev) * 11 - 3)
    ws_idx.add_(1000)
    out_lim1.fill_(-7)
    out_lim2.fill_(-7)
    g.replay()
    torch.cuda.synchronize(dev)
    ref1_b, ref2_b = _ref_limits(positions_i32)
    assert torch.equal(out_lim1, ref1_b)
    assert torch.equal(out_lim2, ref2_b)
    assert torch.equal(out_mla[:-1], ws_mla[: B - 1])
    assert torch.equal(out_idx[:-1], ws_idx[: B - 1])
    assert torch.equal(n_mla, n_idx)
    assert torch.equal(n_idx[:-1], counts[: B - 1])
    assert n_idx[-1].item() == 0 and out_idx[-1, 0].item() == -1
    assert idx_map[0].item() == -1 and idx_map[-1].item() == -1
    assert idx_map[1].item() == ws_idx[0, 0].item() * 64 + 8
    assert torch.equal(out_pos_i64, positions_i32.to(torch.int64))


@requires_sm90
def test_draft_batched_mla_views_parity_and_cuda_graph() -> None:
    assert ops.has_native_ops()
    dev = torch.device("cuda:0")
    B, r_req = 32, 5
    n_draft_layers = 3

    backend_batch = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
    backend_single = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)

    kwargs, out_ref_template, _ = _build_sparse_mla_case(
        device=dev,
        tp_size=4,
        mode=ops.MLA_MODE_MTP,
        long_kv=ops.LONG_KV_NONE,
        num_requests=B,
        rows_per_req=r_req,
        ctx_len=512,
        populate_data=True,
        seed=15377,
    )
    # Create 3 distinct draft SWA rings
    draft_rings = [kwargs["swa_cache"].clone() for _ in range(n_draft_layers)]
    swa_meta = kwargs["swa_metadata"]

    # Register rings outside capture (pre-allocates _batch_views_bufs[0] and _ring_ptrs_cache)
    backend_batch.register_swa_rings(draft_rings)
    assert backend_batch._batch_views_bufs[0] is not None

    # Reference: per-layer unbatched execution
    ref_outs = []
    for l_idx in range(n_draft_layers):
        o = torch.empty_like(out_ref_template)
        kw = dict(kwargs, swa_cache=draft_rings[l_idx], output=o, layer_group="draft")
        backend_single._dispatch(**kw)
        ref_outs.append(o)
    torch.cuda.synchronize(dev)

    # Batched: single prepare_step_views + 3 layer dispatches inside CUDA Graph!
    batch_outs = [torch.empty_like(out_ref_template) for _ in range(n_draft_layers)]

    def _run_draft_3layers():
        backend_batch.prepare_step_views(
            draft_rings, swa_meta, layer_group_override="draft", slot_index=0, clear_previous=True
        )
        try:
            for l_idx in range(n_draft_layers):
                kw = dict(kwargs, swa_cache=draft_rings[l_idx], output=batch_outs[l_idx], layer_group="draft")
                backend_batch._dispatch(**kw)
        finally:
            backend_batch.clear_step_views()

    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        for _ in range(2):
            _run_draft_3layers()
    s.synchronize()
    for o in batch_outs:
        o.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _run_draft_3layers()
    s.synchronize()
    g.replay()
    torch.cuda.synchronize(dev)

    for l_idx in range(n_draft_layers):
        assert torch.equal(batch_outs[l_idx], ref_outs[l_idx]), (
            f"Draft layer {l_idx} batched views mismatch vs per-layer views!"
        )
