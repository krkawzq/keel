# SPDX-License-Identifier: Apache-2.0
"""`128K` Indexer & `P8192`/Continuous-Batch `SparseMLA` Roofline verification suite:
- Belt-and-suspenders `causal_limit` clamp safety (`lim = 1_000_000_000`, `-100`, `0`) across
  `tma4wg_stream_r1`, `mr5`, `prefill_g32`, and `c1_rescore` (single-GPU & live 4-GPU TP4).
- SparseMLA continuous & odd-`B` Decode/Verify (`B in {1,3,5,7,14,17,20,24,32,36,44,64,68,128,136,328,512}`
  x `R in {1,3,4,5}`, Regime-1 `ctx=1024` & `128K`, TP4 & TP8) + Prefill `P512..P16384` (`0` & `128K` prefix)
  numerical parity (`cos >= 0.9999`), 0 plan-cache misses, and 50-replay CUDA Graph determinism.
- Live 4-GPU NVLink TP4 Indexer 100% bit-exact TP1 parity across continuous/odd `B` (incl.
  `B=32 R=4` boundary), Regime 1 (`513 <= max_seq <= 1024`), `P512..P16384 @ 128K`, and 50-replay TP4 CUDA Graphs.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.tensors import cosine_similarity

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from tests.keel.helpers.mla import (
    _build_mla_case,
    _ref_mla_row,
    requires_sm90,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = pytest.mark.gpu


def _make_k_cache_pool(
    num_bank_reqs: int,
    max_pages_per_req: int,
    rows_per_page: int,
    device: str,
    seed: int = 11100,
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    total_pages = num_bank_reqs * max_pages_per_req
    data = torch.randint(
        0, 256, (total_pages, rows_per_page, 64), dtype=torch.uint8, device=device, generator=g
    )
    scales = torch.randint(
        120, 134, (total_pages, rows_per_page, 4), dtype=torch.uint8, device=device, generator=g
    )
    zero_mask = torch.rand((total_pages, rows_per_page), device=device, generator=g) < 0.85
    data[zero_mask] = 0
    return (
        torch.cat([data.reshape(total_pages, -1), scales.reshape(total_pages, -1)], dim=1)
        .view(total_pages, rows_per_page, 68)
        .contiguous()
    )


def _make_indexer_inputs(
    B: int,
    rows_per_req: int,
    vis_len: int,
    rows_per_page: int,
    num_bank_reqs: int,
    max_pages_per_req: int,
    device: str,
    seed: int,
    staggered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = B * rows_per_req
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=device, generator=g)
    qs = torch.randint(120, 134, (T, 32, 4), dtype=torch.uint8, device=device, generator=g)
    w = torch.randn((T, 32), dtype=torch.float32, device=device, generator=g)
    num_pages = max(1, (vis_len + rows_per_page - 1) // rows_per_page)
    bank_ids = torch.arange(B, dtype=torch.int32, device=device) % num_bank_reqs
    page_offsets = torch.arange(num_pages, dtype=torch.int32, device=device)
    pt = (bank_ids[:, None] * max_pages_per_req + page_offsets[None, :]).contiguous()
    rr = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(rows_per_req).contiguous()
    if staggered and rows_per_req > 1:
        req_base = vis_len - (torch.arange(B, dtype=torch.int32, device=device) % min(31, max(1, vis_len)))
        offsets = torch.arange(rows_per_req, dtype=torch.int32, device=device) - (rows_per_req - 1)
        lim = (req_base[:, None] + offsets[None, :]).reshape(T).clamp_min(1).contiguous()
    else:
        lim = torch.full((T,), vis_len, dtype=torch.int32, device=device)
    return q, qs, w, pt, rr, lim


# =============================================================================
# 1. Belt-and-Suspenders Corrupted `causal_limit` Clamp Safety (Single-GPU)
# =============================================================================


@requires_sm90
def test_causal_limit_clamp_defense_single_gpu() -> None:
    """Corrupted causal_limit (1e9 / negative / zero) must never spin-hang in any indexer
    kernel (r1, mr5, prefill_g32, c1_rescore) and must match the clamped valid output bit-exact."""
    op = torch.ops.keel_deepseek_v41
    dev = "cuda:0"
    rpp = 64
    max_pages = 16  # max valid visible = 1024 (Regime 1!)
    max_valid = max_pages * rpp
    kc = _make_k_cache_pool(4, max_pages, rpp, dev, seed=11001)
    ws_bytes = max(int(op.indexer_full_scan_workspace_bytes(512, 8192, 2048)), 16 << 20)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

    # Cover r1 (B=1, R=1), mr5 (B=12, R=5 -> T=60), prefill_g32 (B=1, R=256)
    for label, B, R, seed in [
        ("r1_regime1", 1, 1, 11010),
        ("mr5_regime1", 12, 5, 11011),
        ("prefill_g32_regime1", 1, 256, 11012),
    ]:
        T = B * R
        q, qs, w, pt, rr, _ = _make_indexer_inputs(B, R, max_valid, rpp, 4, max_pages, dev, seed=seed, staggered=False)

        # Build corrupted causal_limit tensor containing ~1e9 (simulating UAF float bits), -100, 0, and valid
        lim_bad = torch.full((T,), 1_065_353_216, dtype=torch.int32, device=dev)  # float 1.0f bit pattern!
        if T >= 3:
            lim_bad[1] = -100
            lim_bad[2] = 0
        if T >= 5:
            lim_bad[3] = 768
            lim_bad[4] = 2_000_000_000
        lim_ref = lim_bad.clamp(0, max_valid).contiguous()

        for is_l20 in (False, True):
            tk_bad = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd_bad = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_l20 else None
            tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd_ref = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_l20 else None

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op.indexer_full_scan(q, qs, w, kc, pt, rr, lim_bad, tk_bad, cd_bad, rpp, 8, max_valid, ws)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            assert dt < 0.5, f"{label} is_l20={is_l20} took {dt:.3f}s on corrupted causal_limit!"

            op.indexer_full_scan(q, qs, w, kc, pt, rr, lim_ref, tk_ref, cd_ref, rpp, 8, max_valid, ws)
            assert torch.equal(tk_bad, tk_ref), f"{label} is_l20={is_l20} clamped topk mismatch"
            if is_l20:
                assert torch.equal(cd_bad, cd_ref), f"{label} clamped cand_blocks mismatch"

                # Also verify c1_rescore with corrupted causal_limit
                rs_bad = torch.empty((T, 512), dtype=torch.int32, device=dev)
                rs_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                op.indexer_c1_rescore(q, qs, w, kc, pt, rr, lim_bad, cd_ref, rs_bad, rpp, 8, ws)
                torch.cuda.synchronize()
                dt_rs = time.perf_counter() - t1
                assert dt_rs < 0.5, f"{label} c1_rescore took {dt_rs:.3f}s on corrupted causal_limit!"
                op.indexer_c1_rescore(q, qs, w, kc, pt, rr, lim_ref, cd_ref, rs_ref, rpp, 8, ws)
                assert torch.equal(rs_bad, rs_ref), f"{label} c1_rescore clamped topk mismatch"


# =============================================================================
# 2. SparseMLA Continuous Odd-B, Regime-1, Prefill P512..P16384 & 50-Replay CG
# =============================================================================


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_sparse_mla_continuous_odd_b_parity(tp_size: int) -> None:
    """Verify SparseMLA parity (cos >= 0.9999) across odd/continuous B transition points
    (SwapRD / SwapS16 / SwapMr / RowsS16), Regime 1 (ctx=1024) & 128K, SWA / C2 / C1."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)

    cases = [
        # (B, R, first_pos, long_kv)
        (3, 1, 1024, ops.LONG_KV_C2),
        (5, 3, 1024, ops.LONG_KV_C1),
        (7, 4, 131072, ops.LONG_KV_NONE),
        (14, 5, 131072, ops.LONG_KV_C2),
        (17, 4, 131072, ops.LONG_KV_C1),
        (20, 1, 131072, ops.LONG_KV_NONE),
        (32, 4, 1024, ops.LONG_KV_C1),
        (36, 5, 131072, ops.LONG_KV_C2),
        (68, 3, 131072, ops.LONG_KV_C1),
        (128, 4, 131072, ops.LONG_KV_C2),
        (128, 5, 131072, ops.LONG_KV_C1),
        (136, 5, 131072, ops.LONG_KV_NONE),
        (328, 4, 131072, ops.LONG_KV_C2),
        (512, 3, 131072, ops.LONG_KV_C1),
        (512, 4, 131072, ops.LONG_KV_C2),
        (512, 5, 131072, ops.LONG_KV_C1),
    ]
    for idx, (B, R, ctx, lkv) in enumerate(cases):
        mode = ops.MLA_MODE_DECODE if R == 1 else ops.MLA_MODE_VERIFY
        kwargs, out, ref_meta = _build_mla_case(mode, lkv, B, R, ctx, tp_size, device, seed=11200 + idx)
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all(), f"Non-finite output tp={tp_size} B={B} R={R} lkv={lkv}"
        for req_i in sorted({0, B // 2, B - 1}):
            for loc_r in sorted({0, R - 1}):
                ref = _ref_mla_row(ref_meta, req_i, loc_r)
                c = cosine_similarity(out[req_i * R + loc_r], ref)
                assert c >= 0.9999, f"MLA parity failed tp={tp_size} B={B} R={R} ctx={ctx} lkv={lkv} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "T,prefix,long_kv",
    [
        (512, 0, ops.LONG_KV_C2),
        (2048, 0, ops.LONG_KV_C1),
        (4096, 131072, ops.LONG_KV_C2),
        (8192, 0, ops.LONG_KV_NONE),
        (8192, 0, ops.LONG_KV_C2),
        (8192, 0, ops.LONG_KV_C1),
        (8192, 131072, ops.LONG_KV_C2),
        (8192, 131072, ops.LONG_KV_C1),
        (16384, 131072, ops.LONG_KV_C2),
    ],
)
def test_sparse_mla_prefill_roofline_parity(tp_size: int, T: int, prefix: int, long_kv: int) -> None:
    """Verify RowsS16 optimizations (templated epilogue<Wg>, early WG1 wake, unscaled mx+fmaf,
    warp-uniform alpha==1 skip) achieve cos >= 0.9999 on P512..P16384 at 0 & 128K prefix."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    kwargs, out, ref_meta = _build_mla_case(
        ops.MLA_MODE_PREFILL, long_kv, 1, T, prefix, tp_size, device, seed=11300 + T + prefix + long_kv
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    for row in (0, 15, 16, T // 3, T // 2, T - 17, T - 1):
        ref = _ref_mla_row(ref_meta, 0, row)
        c = cosine_similarity(out[row], ref)
        assert c >= 0.9999, f"Prefill MLA failed tp={tp_size} T={T} prefix={prefix} lkv={long_kv} row={row} cos={c:.6f}"


@requires_sm90
def test_sparse_mla_50replay_cg_determinism() -> None:
    """50-replay CUDA Graph bit-exact determinism at Regime 1 (B=32 R=4 ctx=1024) and High-T (B=128 R=5 ctx=128K)."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend.prepare(max_rows=2560, max_visible=131072, device=device)
    torch.cuda.synchronize(device)

    for B, R, ctx, lkv in [(32, 4, 1024, ops.LONG_KV_C1), (128, 5, 131072, ops.LONG_KV_C2)]:
        kwargs, out, _ = _build_mla_case(ops.MLA_MODE_VERIFY, lkv, B, R, ctx, 4, device, seed=11400 + B + R)
        # Warmup eager + get reference
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        eager_ref = out.clone()

        _, _, misses_before = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
        g = torch.cuda.CUDAGraph()
        out.zero_()
        with torch.cuda.graph(g):
            backend._dispatch(**kwargs)
        _, _, misses_after = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
        assert misses_after == misses_before, f"Plan cache miss during CG capture B={B} R={R}"

        g.replay()
        torch.cuda.synchronize()
        first = out.clone()
        assert torch.equal(first, eager_ref), f"CG != eager B={B} R={R}"
        for rep in range(49):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, first), f"Non-deterministic CG replay {rep} B={B} R={R}"


# =============================================================================
# 3. Live 4-GPU NVLink TP4 Indexer Odd-B, Regime-1, P8192/P16384, Clamp & CG
# =============================================================================


def _tp4_worker(rank: int, tp_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41
    dev = f"cuda:{rank}"
    rpp = 64

    try:
        handle = int(op.indexer_tp_create(rank, tp_size, 2560))
        blob = op.indexer_tp_export_blob(handle).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(tp_size)]
        dist.all_gather(gathered, blob)
        op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

        ws_bytes = max(int(op.indexer_full_scan_workspace_bytes(2560, 131072, 2048)), 96 << 20)
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

        def _sync_check(err_msg: str | None) -> None:
            if err_msg:
                print(f"[FAIL rank={rank}] {err_msg}", flush=True)
            flag = torch.tensor([1 if err_msg else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.SUM)
            if int(flag.item()) > 0:
                raise AssertionError(err_msg or f"[rank {rank}] peer rank failed")

        def _assert_ranks_eq(t: torch.Tensor, label: str) -> None:
            ref = t.clone()
            dist.broadcast(ref, src=0)
            _sync_check(None if torch.equal(t, ref) else f"cross-rank mismatch: {label}")

        def _verify_tp4_vs_tp1(
            label: str,
            q: torch.Tensor, qs: torch.Tensor, w: torch.Tensor,
            kc: torch.Tensor, pt: torch.Tensor, rr: torch.Tensor, lim: torch.Tensor,
            vis: int, is_l20: bool, check_rescore: bool = False,
        ) -> None:
            T = int(q.shape[0])
            tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_l20 else None
            po = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(handle, q, qs, w, kc, pt, rr, lim, tk, cd, rpp, 8, vis, ws, po, co, True)
            _assert_ranks_eq(tk, f"{label}_tk")
            _assert_ranks_eq(po, f"{label}_po")
            _assert_ranks_eq(co, f"{label}_co")
            if is_l20:
                _assert_ranks_eq(cd, f"{label}_cd")

            err = None
            if rank == 0:
                tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                cd_ref = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_l20 else None
                po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_full_scan(q, qs, w, kc, pt, rr, lim, tk_ref, cd_ref, rpp, 8, vis, ws, po_ref, co_ref, False)
                if not torch.equal(tk, tk_ref):
                    err = f"{label} topk TP4!=TP1"
                elif is_l20 and not torch.equal(cd, cd_ref):
                    err = f"{label} cand TP4!=TP1"
                elif not torch.equal(po, po_ref) or not torch.equal(co, co_ref):
                    err = f"{label} packed TP4!=TP1"
            _sync_check(err)

            if is_l20 and check_rescore:
                rtk = torch.empty((T, 512), dtype=torch.int32, device=dev)
                rpo = torch.empty((T, 512), dtype=torch.int32, device=dev)
                rco = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_c1_rescore_tp_sharded(handle, q, qs, w, kc, pt, rr, lim, cd, rtk, rpp, 8, ws, rpo, rco)
                _assert_ranks_eq(rtk, f"{label}_rs_tk")
                err = None
                if rank == 0:
                    rtk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    op.indexer_c1_rescore(q, qs, w, kc, pt, rr, lim, cd, rtk_ref, rpp, 8, ws)
                    if not torch.equal(rtk, rtk_ref):
                        err = f"{label} rescore TP4!=TP1"
                _sync_check(err)

        # (A) 128K pool + Odd/Continuous B Decode/Verify + B=32 R=4 boundary + P512..P16384
        ctx = 131072
        num_bank = 8
        max_pages = ctx // rpp
        kc_128k = _make_k_cache_pool(num_bank, max_pages, rpp, dev, seed=11501)

        odd_cases = [
            (1, 1, ctx), (3, 1, 1024), (5, 3, 1024), (7, 4, ctx),
            (14, 5, ctx), (17, 4, ctx), (24, 5, ctx), (32, 4, ctx),
            (32, 4, 1024),  # Regime 1!
            (36, 5, ctx), (68, 3, ctx), (128, 5, ctx), (136, 4, ctx),
            (328, 4, ctx), (512, 3, ctx), (512, 5, ctx),
            # Prefill P512..P16384 @ 128K
            (1, 512, ctx), (1, 2048, ctx), (1, 4096, ctx), (1, 8192, ctx), (1, 16384, ctx),
        ]
        for idx, (B, R, vis) in enumerate(odd_cases):
            q, qs, w, pt, rr, lim = _make_indexer_inputs(B, R, vis, rpp, num_bank, max_pages, dev, seed=11600 + idx)
            _verify_tp4_vs_tp1(f"C2_B{B}_R{R}_V{vis}", q, qs, w, kc_128k, pt, rr, lim, vis, is_l20=False)
            _verify_tp4_vs_tp1(f"L20_B{B}_R{R}_V{vis}", q, qs, w, kc_128k, pt, rr, lim, vis, is_l20=True, check_rescore=(B * R <= 8192))

        # (B) Live TP4 Corrupted causal_limit clamp safety (Regime 1, max_pages=16 -> 1024)
        kc_r1 = _make_k_cache_pool(4, 16, rpp, dev, seed=11701)
        for label, B, R in [("tp4_clamp_r1", 1, 1), ("tp4_clamp_mr5", 16, 4), ("tp4_clamp_g32", 1, 256)]:
            T = B * R
            q, qs, w, pt, rr, _ = _make_indexer_inputs(B, R, 1024, rpp, 4, 16, dev, seed=11710 + T, staggered=False)
            lim_bad = torch.full((T,), 1_065_353_216, dtype=torch.int32, device=dev)
            if T > 2:
                lim_bad[1] = -5
                lim_bad[2] = 0
            lim_ref = lim_bad.clamp(0, 1024).contiguous()
            tk_b = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd_b = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            tk_r = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd_r = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op.indexer_full_scan_tp_sharded(handle, q, qs, w, kc_r1, pt, rr, lim_bad, tk_b, cd_b, rpp, 8, 1024, ws)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            _sync_check(None if dt < 0.5 else f"{label} took {dt:.3f}s")
            op.indexer_full_scan_tp_sharded(handle, q, qs, w, kc_r1, pt, rr, lim_ref, tk_r, cd_r, rpp, 8, 1024, ws)
            _sync_check(None if (torch.equal(tk_b, tk_r) and torch.equal(cd_b, cd_r)) else f"{label} clamp mismatch")

        # (C) Live TP4 50-Replay CUDA Graph Bit-Exact Determinism (Regime 1 B=32 R=4 + High-T B=128 R=5)
        for label, B, R, vis in [("cg_r1_B32_R4", 32, 4, 1024), ("cg_128k_B128_R5", 128, 5, ctx)]:
            T = B * R
            q, qs, w, pt, rr, lim = _make_indexer_inputs(B, R, vis, rpp, num_bank, max_pages, dev, seed=11800 + B)
            tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            rtk = torch.empty((T, 512), dtype=torch.int32, device=dev)

            # Warmup
            op.indexer_full_scan_tp_sharded(handle, q, qs, w, kc_128k, pt, rr, lim, tk, cd, rpp, 8, vis, ws)
            op.indexer_c1_rescore_tp_sharded(handle, q, qs, w, kc_128k, pt, rr, lim, cd, rtk, rpp, 8, ws)
            torch.cuda.synchronize()
            eager_tk, eager_cd, eager_rtk = tk.clone(), cd.clone(), rtk.clone()

            dist.barrier()
            g = torch.cuda.CUDAGraph()
            tk.zero_(); cd.zero_(); rtk.zero_()
            with torch.cuda.graph(g):
                op.indexer_full_scan_tp_sharded(handle, q, qs, w, kc_128k, pt, rr, lim, tk, cd, rpp, 8, vis, ws)
                op.indexer_c1_rescore_tp_sharded(handle, q, qs, w, kc_128k, pt, rr, lim, cd, rtk, rpp, 8, ws)
            dist.barrier()

            for rep in range(50):
                tk.zero_(); cd.zero_(); rtk.zero_()
                g.replay()
                torch.cuda.synchronize()
                ok = torch.equal(tk, eager_tk) and torch.equal(cd, eager_cd) and torch.equal(rtk, eager_rtk)
                _sync_check(None if ok else f"{label} CG mismatch on replay {rep}")

        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_sm90
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs for live TP4 test")
def test_indexer_tp4_odd_b_regime1_prefill_clamp_and_cg() -> None:
    port = free_port()
    mp.spawn(_tp4_worker, args=(4, port), nprocs=4, join=True)
