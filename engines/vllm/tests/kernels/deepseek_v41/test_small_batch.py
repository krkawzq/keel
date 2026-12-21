# SPDX-License-Identifier: Apache-2.0
"""Small-batch dispatch, row trimming and SM90 kernel checks.

CPU cases exercise dispatch boundaries and row layout. SM90 cases compare
sampled top-k sets, projection and MLA outputs, and prequantized Engram WKV.
TP4 cases additionally check rank agreement and selected graph replays.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.attention import _build_sparse_mla_case
from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.mhc import _make_comm, _ref_post_pre_fp32
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import _use_sharded_full_scan
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engram import (
    KeelEngramController,
    _engram_l1_max_ctas,
)
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE
from vllm.keel.models.deepseek_v41.spec_mtp import _trim_block_rows
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

H = 5120
STREAMS = 4


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


requires_sm90 = pytest.mark.skipif(not _is_sm90(), reason="Requires SM90 (Hopper) GPU")
requires_4gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 4),
    reason="Requires >=4 SM90 GPUs for TP4 tests",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


# ---------------------------------------------------------------------------
# 1. 4-GPU TP4 mHC Oneshot (CL <= 8 + occupancy cap + T=1..80)
# ---------------------------------------------------------------------------


def _mhc_tp4_worker(rank: int, world: int, port: int) -> None:
    ops.has_native_mhc()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    kops = torch.ops.keel_deepseek_v41

    try:
        handle = _make_comm(kops, rank, world, max_rows=128)
        g_shared = torch.Generator(device=dev).manual_seed(1500)
        norm_w = torch.randn((H,), device=dev, dtype=torch.bfloat16, generator=g_shared) * 0.1 + 1.0
        hc_fn = torch.randn((24, 20480), device=dev, dtype=torch.float32, generator=g_shared) * 0.01
        hc_scale = torch.ones((3,), device=dev, dtype=torch.float32) * 0.1
        hc_base = torch.zeros((24,), device=dev, dtype=torch.float32)

        for T in (1, 5, 8, 9, 10, 16, 20, 40, 64, 80):
            g_s = torch.Generator(device=dev).manual_seed(2000 + T)
            res = torch.randn((T, STREAMS, H), device=dev, dtype=torch.bfloat16, generator=g_s) * 0.1
            pm = torch.softmax(torch.randn((T, STREAMS), device=dev, dtype=torch.float32, generator=g_s), dim=-1)
            rm = torch.softmax(torch.randn((T, STREAMS, STREAMS), device=dev, dtype=torch.float32, generator=g_s), dim=-1)
            pre = torch.softmax(torch.randn((T, STREAMS), device=dev, dtype=torch.float32, generator=g_s), dim=-1)

            # Distinct per-rank partials
            x_parts = []
            for r_i in range(world):
                gr = torch.Generator(device=dev).manual_seed(3000 + T * 10 + r_i)
                x_parts.append(torch.randn((T, H), device=dev, dtype=torch.bfloat16, generator=gr) * 0.05)
            x_local = x_parts[rank]
            x_sum_bf16 = sum(p.float() for p in x_parts).to(torch.bfloat16)

            ref_res, ref_norm, _ = _ref_post_pre_fp32(
                x_sum_bf16, res, pm, rm, pre, norm_w, norm_eps=1e-6
            )

            out_res = torch.empty_like(res)
            out_norm = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
            out_pm = torch.empty_like(pm)
            out_rm = torch.empty_like(rm)
            out_pre = torch.empty_like(pre)

            # Auto mode with split_mixes=True (mhc_oneshot_u4_nomix_kernel path; CL=5 for T=9..10!)
            kops.mhc_junction_tp_step(
                handle, x_local, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
                norm_eps=1e-6, comm_mode=0, split_mixes=True, norm_only=False,
                residual_out=out_res, normed_out=out_norm,
                post_mix_out=out_pm, res_mix_out=out_rm, next_pre_mix_out=out_pre,
            )
            kops.mhc_sync_mixes()
            torch.cuda.synchronize(dev)

            assert torch.isfinite(out_res).all(), f"Non-finite res at T={T}"
            assert torch.isfinite(out_norm).all(), f"Non-finite norm at T={T}"
            max_res = float((out_res.float() - ref_res.float()).abs().max().item())
            max_norm = float((out_norm.float() - ref_norm.float()).abs().max().item())
            assert max_res <= 2e-2, f"T={T} res max_diff={max_res}"
            assert max_norm <= 3e-2, f"T={T} norm max_diff={max_norm}"

            # Verify bit-exact cross-rank agreement
            all_norms = [None] * world
            dist.all_gather_object(all_norms, out_norm.cpu())
            for r_i in range(1, world):
                assert torch.equal(all_norms[0], all_norms[r_i]), f"Rank mismatch at T={T}"

            # CUDA Graph capture & multi-replay determinism at key points (T=10 with CL=5, T=80)
            if T in (5, 10, 80):
                cg_res = torch.empty_like(res)
                cg_norm = torch.empty_like(out_norm)
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    kops.mhc_junction_tp_step(
                        handle, x_local, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
                        norm_eps=1e-6, comm_mode=0, split_mixes=True, norm_only=False,
                        residual_out=cg_res, normed_out=cg_norm,
                        post_mix_out=out_pm, res_mix_out=out_rm, next_pre_mix_out=out_pre,
                    )
                    kops.mhc_sync_mixes()
                torch.cuda.synchronize(dev)
                dist.barrier()
                for _ in range(5):
                    cg_res.zero_()
                    cg_norm.zero_()
                    graph.replay()
                    torch.cuda.synchronize(dev)
                    assert torch.equal(cg_res, out_res), f"CG res mismatch at T={T}"
                    assert torch.equal(cg_norm, out_norm), f"CG norm mismatch at T={T}"
                dist.barrier()

        kops.mhc_comm_close(handle)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_mhc_oneshot_tp4_smallb() -> None:
    mp.spawn(_mhc_tp4_worker, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 2. Indexer Full-Scan (1-GPU & 4-GPU TP4) across B=1..16, L=4K..64K
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_candidate_source_sharding_thresholds(tp: int) -> None:
    assert not _use_sharded_full_scan(tp, True, 0, 65536)
    assert not _use_sharded_full_scan(tp, True, 5, 4095)
    assert not _use_sharded_full_scan(tp, True, 4, 4096)
    assert _use_sharded_full_scan(tp, True, 5, 4096) == (tp == 4)
    assert _use_sharded_full_scan(tp, True, 2, 16384) == (tp > 1)
    assert _use_sharded_full_scan(tp, True, 1, 32768) == (tp > 1)
    assert _use_sharded_full_scan(tp, False, 1, 4096) == (tp > 1)


def _small_config() -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(dict(
        vocab_size=128, hidden_size=5120, num_attention_heads=128,
        num_hidden_layers=3, candidate_topk_blocks=2048,
        engram_layer_ids=[1], engram_head_dim=256,
    ))


@pytest.mark.gpu
@requires_sm90
def test_full_scan_scratch_covers_smaller_buckets() -> None:
    cfg = _small_config()
    for cap in (41, 64, 80, 128, 256, 331):
        size = DeepSeekV41Workspace._initial_shared_scratch_bytes(cfg, cap)
        for rows in range(1, cap + 1):
            for vis in (4096, 1048576):
                need = torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(
                    rows, vis, cfg.candidate_topk_blocks
                )
                assert 0 < need <= size, (cap, rows, vis, need, size)


@pytest.mark.gpu
@requires_sm90
def test_indexer_full_scan_workspace_monotonicity() -> None:
    ops.has_native_indexer()
    kops = torch.ops.keel_deepseek_v41
    for max_cand in (0, 512, 2048):
        for max_vis in (0, 512, 4096, 8192, 16384, 32768, 65536, 131072, 1048576):
            prev = 0
            for num_rows in range(1, 351):
                cur = int(kops.indexer_full_scan_workspace_bytes(num_rows, max_vis, max_cand))
                assert cur >= prev, (
                    f"Non-monotonic workspace_bytes at max_cand={max_cand} max_vis={max_vis} "
                    f"num_rows={num_rows}: cur={cur} < prev={prev}"
                )
                prev = cur

    # Specifically verify calling workspace_bytes during CUDA Graph capture is capture-safe.
    dev = torch.device("cuda:0")
    x = torch.zeros((1,), device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ws_40 = int(kops.indexer_full_scan_workspace_bytes(40, 4096, 2048))
        ws_41 = int(kops.indexer_full_scan_workspace_bytes(41, 4096, 2048))
        x.add_(1.0)
    torch.cuda.synchronize(dev)
    assert ws_41 >= ws_40 > 0


def _make_full_scan_inputs(B: int, r: int, L: int, dev: torch.device, seed: int = 777):
    T = B * r
    tpp = 64
    pages_per_req = (L + tpp - 1) // tpp
    num_bank = min(B, 4)
    total_pages = num_bank * pages_per_req
    g = torch.Generator(device=dev).manual_seed(seed)
    k_cache = torch.randint(0, 256, (total_pages, tpp, 68), dtype=torch.uint8, device=dev, generator=g)
    k_flat = k_cache.view(total_pages, tpp * 68)
    k_flat[:, tpp * 64 :] = torch.randint(124, 130, (total_pages, tpp * 4), dtype=torch.uint8, device=dev, generator=g)
    q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    weights = torch.randn((T, 32), dtype=torch.float32, device=dev, generator=g).abs() * 0.05 + 0.01
    pt = torch.zeros((B, pages_per_req), dtype=torch.int32, device=dev)
    for b in range(B):
        pt[b] = torch.arange(pages_per_req, dtype=torch.int32, device=dev) + (b % num_bank) * pages_per_req
    rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(r)
    lim = torch.full((T,), L, dtype=torch.int32, device=dev)
    # Stagger causal limits slightly for Verify rows
    for b in range(B):
        for j in range(r):
            lim[b * r + j] = max(600, L - (r - 1 - j))
    return q_quant, q_scale, weights, k_cache, pt, rr, lim, tpp


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("L", [4096, 16384])
@pytest.mark.parametrize("B,r", [(1, 1), (1, 5), (2, 5), (4, 5), (8, 5), (16, 5)])
def test_indexer_full_scan_1gpu_parity_and_cg(L: int, B: int, r: int) -> None:
    ops.has_native_indexer()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    T = B * r
    q_quant, q_scale, weights, k_cache, pt, rr, lim, tpp = _make_full_scan_inputs(B, r, L, dev, seed=100 + B + L)

    ws_b = int(kops.indexer_full_scan_workspace_bytes(T, L, 2048))
    ws = torch.empty((max(ws_b, 256),), dtype=torch.uint8, device=dev)
    tk_idx = torch.empty((T, 512), dtype=torch.int32, device=dev)
    tk_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
    tk_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
    cand = torch.empty((T, 2048), dtype=torch.int32, device=dev)

    kops.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, pt, rr, lim, tk_idx,
        cand, tpp, 8, L, ws, tk_pos, tk_cnt, True, r,
    )
    torch.cuda.synchronize(dev)

    # Compare sampled rows against a single-row reference.
    ws1_b = int(kops.indexer_full_scan_workspace_bytes(1, L, 2048))
    ws1 = torch.empty((max(ws1_b, 256),), dtype=torch.uint8, device=dev)
    ref_idx = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ref_pos = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ref_cnt = torch.empty((1,), dtype=torch.int32, device=dev)
    ref_cand = torch.empty((1, 2048), dtype=torch.int32, device=dev)

    for row in range(0, T, max(1, T // 6)):
        b_id = int(rr[row].item())
        kops.indexer_full_scan(
            q_quant[row : row + 1].contiguous(),
            q_scale[row : row + 1].contiguous(),
            weights[row : row + 1].contiguous(),
            k_cache,
            pt[b_id : b_id + 1].contiguous(),
            torch.zeros((1,), dtype=torch.int32, device=dev),
            lim[row : row + 1].contiguous(),
            ref_idx, ref_cand, tpp, 8, L, ws1, ref_pos, ref_cnt, True, 1,
        )
        torch.cuda.synchronize(dev)
        assert int(tk_cnt[row].item()) == int(ref_cnt[0].item()) == 512
        # Top-512 position sets must match identically
        s_got = set(tk_idx[row].tolist())
        s_ref = set(ref_idx[0].tolist())
        assert len(s_got & s_ref) >= 510, f"L={L} B={B} r={r} row={row}: overlap={len(s_got & s_ref)}/512"

    # CUDA Graph replay determinism
    cg_idx = torch.empty_like(tk_idx)
    cg_cand = torch.empty_like(cand)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kops.indexer_full_scan(
            q_quant, q_scale, weights, k_cache, pt, rr, lim, cg_idx,
            cg_cand, tpp, 8, L, ws, tk_pos, tk_cnt, True, r,
        )
    torch.cuda.synchronize(dev)
    for _ in range(3):
        cg_idx.fill_(-1)
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(cg_idx, tk_idx)
        assert torch.equal(cg_cand, cand)


def _indexer_tp4_worker(rank: int, world: int, port: int) -> None:
    ops.has_native_indexer()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    kops = torch.ops.keel_deepseek_v41

    try:
        ih = int(kops.indexer_tp_create(rank, world, 128))
        iblob = kops.indexer_tp_export_blob(ih)
        iblobs = [None] * world
        dist.all_gather_object(iblobs, iblob.numpy().tobytes())
        kops.indexer_tp_import_blobs(ih, torch.frombuffer(bytearray(b"".join(iblobs)), dtype=torch.uint8))
        dist.barrier()

        for L in (4096, 16384, 65536):
            for (B, r) in ((1, 1), (1, 5), (2, 5), (4, 5), (8, 5), (16, 5)):
                T = B * r
                q_quant, q_scale, weights, k_cache, pt, rr, lim, tpp = _make_full_scan_inputs(
                    B, r, L, dev, seed=500 + B + L
                )
                ws_b = int(kops.indexer_full_scan_workspace_bytes(T, L, 2048))
                ws = torch.empty((max(ws_b, 256),), dtype=torch.uint8, device=dev)
                tk_idx = torch.empty((T, 512), dtype=torch.int32, device=dev)
                tk_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
                tk_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
                cand = torch.empty((T, 2048), dtype=torch.int32, device=dev)

                # TP-sharded L20 (source) and C2 (non-source)
                kops.indexer_full_scan_tp_sharded(
                    ih, q_quant, q_scale, weights, k_cache, pt, rr, lim, tk_idx,
                    cand, tpp, 8, L, ws, tk_pos, tk_cnt, True, r,
                )
                torch.cuda.synchronize(dev)
                assert (tk_cnt == 512).all()

                # Exact cross-rank agreement
                all_idx = [None] * world
                dist.all_gather_object(all_idx, tk_idx.cpu())
                for r_i in range(1, world):
                    assert torch.equal(all_idx[0], all_idx[r_i]), f"TP4 mismatch L={L} B={B}"

                # Parity vs 1-GPU full scan on rank 0
                if rank == 0:
                    ref_idx = torch.empty_like(tk_idx)
                    ref_cand = torch.empty_like(cand)
                    ref_pos = torch.empty_like(tk_pos)
                    ref_cnt = torch.empty_like(tk_cnt)
                    kops.indexer_full_scan(
                        q_quant, q_scale, weights, k_cache, pt, rr, lim, ref_idx,
                        ref_cand, tpp, 8, L, ws, ref_pos, ref_cnt, True, r,
                    )
                    torch.cuda.synchronize(dev)
                    for row in range(0, T, max(1, T // 4)):
                        s_tp = set(tk_idx[row].tolist())
                        s_1g = set(ref_idx[row].tolist())
                        assert len(s_tp & s_1g) >= 510, (
                            f"TP4 vs 1GPU mismatch L={L} B={B} row={row}: {len(s_tp & s_1g)}/512"
                        )

                # CUDA Graph capture/replay on B=1, 8, 16 at L=65536
                if L == 65536 and B in (1, 8, 16) and r == 5:
                    cg_idx = torch.empty_like(tk_idx)
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        kops.indexer_full_scan_tp_sharded(
                            ih, q_quant, q_scale, weights, k_cache, pt, rr, lim, cg_idx,
                            None, tpp, 8, L, ws, tk_pos, tk_cnt, True, r,
                        )
                    torch.cuda.synchronize(dev)
                    dist.barrier()
                    g.replay()
                    torch.cuda.synchronize(dev)
                    first = cg_idx.clone()
                    cg_idx.fill_(-1)
                    g.replay()
                    torch.cuda.synchronize(dev)
                    assert torch.equal(cg_idx, first)
                    dist.barrier()

        kops.indexer_tp_close(ih)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_indexer_full_scan_tp4_smallb() -> None:
    mp.spawn(_indexer_tp4_worker, args=(4, free_port()), nprocs=4, join=True)


def _indexer_tp4_alternating_stress_worker(rank: int, world: int, port: int) -> None:
    ops.has_native_indexer()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    kops = torch.ops.keel_deepseek_v41

    try:
        # Single TP handle reused across L2-bulk (T>=96), streaming MR5 (65<=T<=95),
        # and R1 Split-K (T<=64) with zero host sync between alternating dispatches!
        ih = int(kops.indexer_tp_create(rank, world, 128))
        iblob = kops.indexer_tp_export_blob(ih)
        iblobs = [None] * world
        dist.all_gather_object(iblobs, iblob.numpy().tobytes())
        kops.indexer_tp_import_blobs(ih, torch.frombuffer(bytearray(b"".join(iblobs)), dtype=torch.uint8))
        dist.barrier()

        L = 8192
        tpp = 64
        seq_Ts = (96, 95, 64, 96, 80)
        unique_Ts = sorted(set(seq_Ts))
        cases = {}
        refs = {}
        max_ws = int(kops.indexer_full_scan_workspace_bytes(max(unique_Ts), L, 2048))
        ws = torch.empty((max(max_ws, 256),), dtype=torch.uint8, device=dev)

        for T in unique_Ts:
            q_quant, q_scale, weights, k_cache, pt, rr, lim, _ = _make_full_scan_inputs(
                T, 1, L, dev, seed=9000 + T
            )
            cases[T] = (q_quant, q_scale, weights, k_cache, pt, rr, lim)
            # Compute deterministic single-dispatch reference on rank 0 (and verify TP4 matches).
            ref_idx = torch.empty((T, 512), dtype=torch.int32, device=dev)
            ref_cand = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            ref_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
            ref_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
            kops.indexer_full_scan(
                q_quant, q_scale, weights, k_cache, pt, rr, lim, ref_idx,
                ref_cand, tpp, 8, L, ws, ref_pos, ref_cnt, True, 1,
            )
            torch.cuda.synchronize(dev)
            refs[T] = (ref_idx.clone(), ref_cand.clone())

        # Pre-allocate per-step outputs so back-to-back dispatches run asynchronously
        # without any host synchronization between T=96 (bulk) -> T=95 (per-row) -> T=64 (per-row)!
        jitter_buf = torch.ones((1024, 1024), device=dev, dtype=torch.float32)

        for is_source in (True, False):
            # 12 alternating cycles = 60 back-to-back dispatches on the SAME TP handle
            step_outs = []
            dist.barrier()
            for cyc in range(12):
                for step_i, T in enumerate(seq_Ts):
                    q_quant, q_scale, weights, k_cache, pt, rr, lim = cases[T]
                    tk_idx = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    tk_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    tk_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
                    cand = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_source else None
                    # Inject asymmetric per-rank delay on alternating ranks to provoke
                    # fast-rank vs slow-rank inbox overlap across bulk/per-row boundaries!
                    if rank == ((cyc + step_i) % world):
                        jitter_buf.mul_(1.0001)
                    kops.indexer_full_scan_tp_sharded(
                        ih, q_quant, q_scale, weights, k_cache, pt, rr, lim, tk_idx,
                        cand, tpp, 8, L, ws, tk_pos, tk_cnt, True, 1,
                    )
                    if cyc >= 10:
                        step_outs.append((T, tk_idx, cand, tk_cnt))
            torch.cuda.synchronize(dev)

            for T, tk_idx, cand, tk_cnt in step_outs:
                assert (tk_cnt == 512).all(), f"Count mismatch is_source={is_source} T={T}"
                all_idx = [None] * world
                dist.all_gather_object(all_idx, tk_idx.cpu())
                for r_i in range(1, world):
                    assert torch.equal(all_idx[0], all_idx[r_i]), (
                        f"Rank mismatch under alternating stress is_source={is_source} T={T}"
                    )
                if rank == 0:
                    ref_idx, ref_cand = refs[T]
                    for row in range(0, T, max(1, T // 8)):
                        s_tp = set(tk_idx[row].tolist())
                        s_1g = set(ref_idx[row].tolist())
                        assert len(s_tp & s_1g) >= 510, (
                            f"Parity mismatch is_source={is_source} T={T} row={row}: {len(s_tp & s_1g)}/512"
                        )
                    if is_source:
                        assert cand is not None
                        for row in range(0, T, max(1, T // 8)):
                            b_tp = set(cand[row].tolist())
                            b_1g = set(ref_cand[row].tolist())
                            assert len(b_tp & b_1g) >= 2040 or b_tp == b_1g, (
                                f"Blk parity mismatch T={T} row={row}: {len(b_tp & b_1g)}"
                            )

        # Also verify CUDA Graph capture & replay alternating T=96 -> T=95 -> T=64 -> T=96 -> T=80
        # inside ONE captured graph on the SAME TP handle!
        cg_outs = []
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for T in seq_Ts:
                q_quant, q_scale, weights, k_cache, pt, rr, lim = cases[T]
                tk_idx = torch.empty((T, 512), dtype=torch.int32, device=dev)
                tk_pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
                tk_cnt = torch.empty((T,), dtype=torch.int32, device=dev)
                cand = torch.empty((T, 2048), dtype=torch.int32, device=dev)
                kops.indexer_full_scan_tp_sharded(
                    ih, q_quant, q_scale, weights, k_cache, pt, rr, lim, tk_idx,
                    cand, tpp, 8, L, ws, tk_pos, tk_cnt, True, 1,
                )
                cg_outs.append((T, tk_idx, cand))
        torch.cuda.synchronize(dev)
        dist.barrier()
        for _ in range(5):
            for _, tk_idx, cand in cg_outs:
                tk_idx.fill_(-1)
                cand.fill_(-1)
            g.replay()
            torch.cuda.synchronize(dev)
            for T, tk_idx, _ in cg_outs:
                all_idx = [None] * world
                dist.all_gather_object(all_idx, tk_idx.cpu())
                for r_i in range(1, world):
                    assert torch.equal(all_idx[0], all_idx[r_i]), f"CG alternating rank mismatch T={T}"
        dist.barrier()

        kops.indexer_tp_close(ih)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_indexer_tp4_alternating_bulk_perrow_stress() -> None:
    mp.spawn(_indexer_tp4_alternating_stress_worker, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 3. Indexer Small-T Projections (weights_proj <=128, wq_b <=16, compN <=48)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [1, 5, 10, 16, 20, 40, 48, 64, 65, 80, 127, 128])
def test_indexer_small_t_projections_parity_and_cg(T: int) -> None:
    ops.has_native_indexer()
    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(700 + T)

    # weights_proj [32, 5120] extended up to T=128
    hs = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16, generator=g) * 0.2
    w_wp = torch.randn((32, 5120), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
    out_wp = kops.indexer_bf16_linear_small_t(hs, w_wp, False)
    ref_wp = F.linear(hs.float(), w_wp.float())
    assert _cos_sim(out_wp, ref_wp) >= 0.9999
    if T in (65, 127):
        shifted = F.pad(hs.flatten(), (1, 0))[1:].view_as(hs)
        assert torch.equal(kops.indexer_bf16_linear_small_t(shifted, w_wp, False), out_wp)

    # CUDA Graph replay for T=80
    if T == 80:
        cg_out = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = kops.indexer_bf16_linear_small_t(hs, w_wp, False)
        torch.cuda.synchronize(dev)
        graph.replay()
        torch.cuda.synchronize(dev)
        assert cg_out is not None and torch.equal(cg_out, out_wp)

    # compressor (no-gate) [512, 5120] -> FP32 up to T=48
    if T <= 48:
        w_cn = torch.randn((512, 5120), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
        out_cn = kops.indexer_bf16_linear_small_t(hs, w_cn, True)
        ref_cn = F.linear(hs.float(), w_cn.float())
        assert _cos_sim(out_cn, ref_cn) >= 0.9999

    # idx.wq_b [4096, 1280] up to T=16
    if T <= 16:
        qr = torch.randn((T, 1280), device=dev, dtype=torch.bfloat16, generator=g) * 0.2
        w_wqb = torch.randn((4096, 1280), device=dev, dtype=torch.bfloat16, generator=g) * 0.05
        pos = torch.arange(T, device=dev, dtype=torch.int64)
        cs = torch.randn((256, 64), device=dev, dtype=torch.float32, generator=g)
        iw = torch.randn((T, 32), device=dev, dtype=torch.bfloat16, generator=g) * 0.2
        qp, qs, wo = kops.indexer_wq_b_rope_mxfp4_quant(qr, w_wqb, None, pos, cs, iw, 0.1, 0.176)
        padded_qr = F.pad(qr, (0, 1))[:, :-1]
        padded_out = kops.indexer_wq_b_rope_mxfp4_quant(
            padded_qr, w_wqb, None, pos, cs, iw, 0.1, 0.176
        )
        for actual, expected in zip(padded_out, (qp, qs, wo), strict=True):
            assert torch.equal(actual, expected)
        r_qp, r_qs, r_wo = ops.indexer_q_rope_mxfp4_quant(
            pos, F.linear(qr, w_wqb).view(T, 32, 128), cs, iw, softmax_scale=0.1, head_scale=0.176
        )
        assert _cos_sim(wo, r_wo) >= 0.9999
        assert (qs == r_qs).float().mean().item() >= 0.95


# ---------------------------------------------------------------------------
# 4. SparseMLA TP4 min_dual_rows=17 (no dead FP8 quant/handoff for T <= 16)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("B,r,mode", [(1, 1, ops.MLA_MODE_DECODE), (1, 5, ops.MLA_MODE_VERIFY), (2, 5, ops.MLA_MODE_VERIFY), (4, 5, ops.MLA_MODE_VERIFY), (8, 5, ops.MLA_MODE_VERIFY)])
def test_sparse_mla_min_dual_rows_and_parity(B: int, r: int, mode: int) -> None:
    dev = torch.device("cuda:0")
    T = B * r
    backend_dual = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)
    backend_raw = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)

    kw_dual, out_dual, _ = _build_sparse_mla_case(
        device=dev, tp_size=4, mode=mode, long_kv=ops.LONG_KV_C1,
        num_requests=B, rows_per_req=r, ctx_len=4096, seed=900 + T,
    )
    kw_raw, out_raw, _ = _build_sparse_mla_case(
        device=dev, tp_size=4, mode=mode, long_kv=ops.LONG_KV_C1,
        num_requests=B, rows_per_req=r, ctx_len=4096, seed=900 + T,
    )
    backend_dual._dispatch(**kw_dual)
    backend_raw._dispatch(**kw_raw)
    torch.cuda.synchronize(dev)

    if T <= 16:
        # Must take identical CTX_BF16_RAW path -> bit-exact!
        assert torch.equal(out_dual, out_raw), f"T={T} should skip dual-FP8 and match BF16_RAW bit-for-bit"
    else:
        assert _cos_sim(out_dual, out_raw) >= 0.9999


# ---------------------------------------------------------------------------
# 5. Engram L1 CTA Throttle + Direct-FP8 at T=1..16 + Draft L2 K=4 Trim
# ---------------------------------------------------------------------------


def test_fp4_shared_expert_overlap() -> None:
    plan = KeelDeepSeekV41MoE._fp4_shared_overlap_plan
    assert plan(0, 4, False) == (False, False, 0)
    assert plan(5, 2, False) == (False, False, 0)
    for t in range(1, 17):
        stagger = t in (5, 6)
        assert plan(t, 4, False) == (True, stagger, 12 if stagger else 0)
        assert plan(t, 4, True) == (True, False, 0)
    assert plan(5, 8, False) == (True, True, 32)
    assert plan(6, 8, False) == (True, True, 16)
    assert plan(641, 4, False) == (True, True, 0)


def test_engram_cta_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", raising=False)
    assert _engram_l1_max_ctas(0) == 0
    assert _engram_l1_max_ctas(1) == 96
    assert _engram_l1_max_ctas(5) == 96
    assert _engram_l1_max_ctas(10) == 96
    assert _engram_l1_max_ctas(16) == 96
    assert _engram_l1_max_ctas(17) == 48
    assert _engram_l1_max_ctas(40) == 48
    assert _engram_l1_max_ctas(80) == 48
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", "32")
    assert _engram_l1_max_ctas(0) == 0
    assert _engram_l1_max_ctas(1) == 32


def test_empty_static_engram_does_not_arm_record272() -> None:
    ctrl = KeelEngramController(
        _small_config(), None, max_batch_tokens=16, device=torch.device("cpu")
    )
    ctrl.bind_static_inputs(
        torch.empty((1, 0, 6144), dtype=torch.bfloat16),
        torch.empty(0, dtype=torch.bool),
        async_record272=True,
    )
    assert not ctrl._static_async_rec272 and not ctrl._direct_fp8_active
    assert ctrl._rec272_rows_pin is None


@pytest.mark.gpu
@requires_sm90
def test_engram_direct_fp8_small_t() -> None:
    ops.has_native_attn_proj()
    kops = torch.ops.keel_deepseek_v41
    kops.engram_wkv_prepare()
    dev = torch.device("cuda:0")
    w = (torch.randn((25600, 6144), device=dev, dtype=torch.float32) * 0.25).to(torch.float8_e4m3fn)
    s = torch.randint(124, 128, (25600 // 32, 6144 // 32), device=dev, dtype=torch.uint8)
    w_al, s_al = kops.attn_prealign_e8m0_k128(w, s)

    for T, ctas in ((1, 64), (5, 64), (10, 64), (16, 48)):
        t_al = ((T + 127) // 128) * 128
        x_bf = torch.randn((T, 6144), device=dev, dtype=torch.bfloat16) * 0.2
        xf = x_bf.float().view(T, 6144 // 128, 128)
        sc = (xf.abs().amax(dim=-1).clamp(min=1e-10) / 448.0)
        x_fp8 = (xf / sc.unsqueeze(-1)).to(torch.float8_e4m3fn).view(T, 6144).contiguous()
        x_sc = torch.zeros((6144 // 128, t_al), device=dev, dtype=torch.float32)
        x_sc[:, :T] = sc.transpose(0, 1)
        out_pq = kops.engram_wkv_fp8_linear_prequant(x_fp8, x_sc.view(torch.int32).contiguous(), w_al, s_al, None, ctas)
        out_bf = kops.engram_wkv_fp8_linear(x_bf, w_al, s_al, None, ctas)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_pq).all()
        assert _cos_sim(out_pq, out_bf) >= 0.999


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=requires_sm90)])
@pytest.mark.parametrize("k", range(5))
@pytest.mark.parametrize("B", [1, 2, 4, 8, 16])
def test_draft_l2_trim_block_rows(B: int, k: int, device: str) -> None:
    x = torch.arange(B * 5 * 16, device=device, dtype=torch.float32).view(B * 5, 4, 4)
    trimmed = _trim_block_rows(x, num_blocks=B, block_size=5, active_steps=k)
    expected = x[torch.arange(B * 5, device=device) % 5 < k]
    assert trimmed.is_contiguous()
    assert torch.equal(trimmed, expected)
    if B == 1 and k:
        assert trimmed.data_ptr() == x.data_ptr()
    if B > 1 and k:
        assert trimmed.data_ptr() != x.data_ptr()
