# SPDX-License-Identifier: Apache-2.0
"""Long-context scans, sharded candidate sets and workspace sizing."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port


def _native_ops():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    return torch.ops.keel_deepseek_v41


def _require_gpus(n: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < n:
        pytest.skip(f"requires >= {n} CUDA GPUs")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 9:
        pytest.skip("requires SM90a (Hopper)")


def _make_kv_and_q(
    dev: str,
    num_pages: int,
    num_rows: int,
    seed: int = 15401,
):
    g = torch.Generator(device=dev).manual_seed(seed)
    kc = torch.randint(0, 256, (num_pages, 64, 68), dtype=torch.uint8, device=dev, generator=g)
    kc.view(num_pages, -1)[:, 64 * 64 :] = torch.randint(
        124, 130, (num_pages, 64 * 4), dtype=torch.uint8, device=dev, generator=g
    )
    q = torch.randint(0, 256, (num_rows, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    qs = torch.randint(124, 130, (num_rows, 32, 4), dtype=torch.uint8, device=dev, generator=g)
    w = (torch.randn((num_rows, 32), dtype=torch.float32, device=dev, generator=g).abs() * 0.25 + 0.05).contiguous()
    return kc, q, qs, w


def _topk_recall(ref: torch.Tensor, got: torch.Tensor, k: int) -> tuple[float, float]:
    ref_cpu = ref.cpu().tolist()
    got_cpu = got.cpu().tolist()
    recs = []
    for r_row, g_row in zip(ref_cpu, got_cpu):
        r_set = {x for x in r_row if x >= 0}
        g_set = {x for x in g_row if x >= 0}
        if not r_set:
            recs.append(1.0 if not g_set else 0.0)
        else:
            recs.append(len(r_set & g_set) / float(min(k, len(r_set))))
    return min(recs), sum(recs) / len(recs)


def _setup_tp_handle(rank: int, world: int, row_cap: int, dev: str) -> int:
    op = _native_ops()
    handle = int(op.indexer_tp_create(rank, world, row_cap))
    blob = op.indexer_tp_export_blob(handle).to(dev)
    blobs = [torch.empty_like(blob) for _ in range(world)]
    dist.all_gather(blobs, blob)
    op.indexer_tp_import_blobs(handle, torch.cat(blobs, dim=0).cpu())
    return handle


def _assert_all_ranks_equal(t: torch.Tensor, world: int, label: str) -> None:
    gathered = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(gathered, t)
    for r in range(1, world):
        assert torch.equal(gathered[0], gathered[r]), f"{label}: rank {r} diverged from rank 0"


# ---------------------------------------------------------------------------
# 1. Full-Scan TP4 Parity / Recall (128K, 256K, 512K, 1M, 1M+64 + Mixed 4K+512K/1M)
# ---------------------------------------------------------------------------

def _worker_full_scan_longctx(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    max_pages = 16385  # 1M + 64 tokens (lifts worst_pos_stride_64 == 262144 cliff!)
    kc, q_all, qs_all, w_all = _make_kv_and_q(dev, max_pages, 512, seed=15401)
    handle = _setup_tp_handle(rank, world, 1024, dev)
    ws_tp = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)

    # Rank 0 computes exact single-GPU FP32 reference on a subset of sample rows (to keep test fast!)
    ws_ref = torch.empty((16 << 20,), dtype=torch.uint8, device=dev) if rank == 0 else None

    def check_case(
        label: str,
        T: int,
        pt: torch.Tensor,
        rr: torch.Tensor,
        lim: torch.Tensor,
        max_ctx: int,
        is_src: bool,
        allow_g32: bool,
        max_grp: int,
        sample_rows: list[int],
        short_context: bool,
    ) -> None:
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_src else None
        po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co = torch.empty((T,), dtype=torch.int32, device=dev)

        op.indexer_full_scan_tp_sharded(
            handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim,
            tk, cd, 64, 8, max_ctx, ws_tp, po, co, allow_g32, max_grp,
        )
        torch.cuda.synchronize()
        _assert_all_ranks_equal(tk, world, f"{label} topk")
        if is_src:
            _assert_all_ranks_equal(cd, world, f"{label} cand_blk")

        if rank == 0:
            s_idx = torch.tensor(sample_rows, dtype=torch.long, device=dev)
            ns = len(sample_rows)
            ref_tk = torch.empty((ns, 512), dtype=torch.int32, device=dev)
            ref_cd = torch.empty((ns, 2048), dtype=torch.int32, device=dev) if is_src else None
            # Single-GPU unsharded FP32 reference (uses streaming TMA FP32 path, never FP16!)
            op.indexer_full_scan(
                q_all[:T][s_idx].contiguous(),
                qs_all[:T][s_idx].contiguous(),
                w_all[:T][s_idx].contiguous(),
                kc, pt, rr[s_idx].contiguous(), lim[s_idx].contiguous(),
                ref_tk, ref_cd, 64, 8, max_ctx, ws_ref, None, None, False, 1,
            )
            torch.cuda.synchronize()
            got_tk = tk[s_idx]
            if short_context:
                # L <= 128K uses exact FP32 score staging (with FP16 w2 weight WGMMA in G32/MR5 vs
                # FP32 fmaf in r=1 -> >= 99.8% mean recall / <= 1-2 boundary swaps out of 512).
                min_r, mean_r = _topk_recall(ref_tk, got_tk, 512)
                assert min_r >= 0.996 and mean_r >= 0.998, (
                    f"{label}: L<=128K pos recall too low (min={min_r:.4f}, mean={mean_r:.4f})"
                )
                if is_src:
                    min_b, mean_b = _topk_recall(ref_cd, cd[s_idx], 2048)
                    assert min_b >= 0.996 and mean_b >= 0.998, (
                        f"{label}: L<=128K blk recall too low (min={min_b:.4f}, mean={mean_b:.4f})"
                    )
            else:
                min_r, mean_r = _topk_recall(ref_tk, got_tk, 512)
                assert min_r >= 0.990 and mean_r >= 0.995, (
                    f"{label}: pos top-512 recall too low (min={min_r:.4f}, mean={mean_r:.4f})"
                )
                if is_src:
                    min_b, mean_b = _topk_recall(ref_cd, cd[s_idx], 2048)
                    assert min_b >= 0.990 and mean_b >= 0.995, (
                        f"{label}: blk top-2048 recall too low (min={min_b:.4f}, mean={mean_b:.4f})"
                    )
        dist.barrier()

    # (A) Prefill G=32 across L in {128K, 256K, 512K, 1M, 1M+64} (C2 + L20)
    for ctx_label, ctx_tok, exact in [
        ("128K", 131072, True),
        ("256K", 262144, False),
        ("512K", 524288, False),
        ("1M", 1048576, False),
        ("1M+64", 1048576 + 64, False),
    ]:
        T = 512
        n_pg = (ctx_tok + 63) // 64
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        rr = torch.zeros((T,), dtype=torch.int32, device=dev)
        lim = torch.arange(ctx_tok - T + 1, ctx_tok + 1, dtype=torch.int32, device=dev)
        sample = [0, 31, 128, 255, 511]
        for is_src in (False, True):
            check_case(
                f"Prefill-G32 {ctx_label} {'L20' if is_src else 'C2'}",
                T, pt, rr, lim, ctx_tok, is_src, True, 4, sample, exact,
            )

    # (B) Mixed Short (4K) + Long (512K / 1M) Prefill G=32 (bucket-sorted per-wave tight pos_stride!)
    for long_label, long_tok in [("512K", 524288), ("1M", 1048576)]:
        T = 512
        n_pg = (long_tok + 63) // 64
        # 5 reqs: req 0..3 are 4K short (96 tokens each = 384), req 4 is long (128 tokens)
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(5, 1).contiguous()
        rr = torch.empty((T,), dtype=torch.int32, device=dev)
        lim = torch.empty((T,), dtype=torch.int32, device=dev)
        off = 0
        for r_i in range(4):
            rr[off : off + 96] = r_i
            lim[off : off + 96] = torch.arange(4096 - 96 + 1, 4096 + 1, dtype=torch.int32, device=dev)
            off += 96
        rr[off:] = 4
        lim[off:] = torch.arange(long_tok - 128 + 1, long_tok + 1, dtype=torch.int32, device=dev)
        sample = [0, 95, 192, 384, 511]
        for is_src in (False, True):
            check_case(
                f"Mixed 4K+{long_label} {'L20' if is_src else 'C2'}",
                T, pt, rr, lim, long_tok, is_src, True, 4, sample, False,
            )

    # (C) Verify MR5, small and regular batches across 128K..1M+64.
    for ctx_label, ctx_tok, exact in [
        ("128K", 131072, True),
        ("256K", 262144, False),
        ("512K", 524288, False),
        ("1M", 1048576, False),
        ("1M+64", 1048576 + 64, False),
    ]:
        n_pg = (ctx_tok + 63) // 64
        for B in (1, 2, 3, 4, 5, 6, 16):
            R = 5
            T = B * R
            pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(B, 1).contiguous()
            rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()
            lim = torch.full((T,), ctx_tok, dtype=torch.int32, device=dev)
            for j in range(R):
                lim[j::R] = ctx_tok - (R - 1 - j)
            sample = sorted({0, 4, T // 2, T - 1})
            for is_src in (False, True):
                check_case(
                    f"MR5 B={B} {ctx_label} {'L20' if is_src else 'C2'}",
                    T, pt, rr, lim, ctx_tok, is_src, False, R, sample, exact,
                )

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_full_scan_tp4_128k_to_1m_plus_64_parity():
    _require_gpus(4)
    mp.spawn(_worker_full_scan_longctx, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 2. Boundary-Bin Overflow (`in_bin1 > 4096`) Deterministic Tie-Breaking at 512K
# ---------------------------------------------------------------------------

def _worker_boundary_overflow(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    ctx_tok = 524288  # 512K -> 131,072 positions per TP4 shard (FP16 staging active!)
    n_pg = ctx_tok // 64  # 8192 pages
    # Make ALL 524,288 K tokens identical -> ALL 131,072 scores per shard land in ONE single bin
    # (in_bin1 = 131,072 >> 4096!), except 96 planted positions with 4x larger scale!
    kc = torch.full((n_pg, 64, 68), 0x22, dtype=torch.uint8, device=dev)
    kc.view(n_pg, -1)[:, 64 * 64 :] = 127
    planted_pages = [10, 500, 2100, 4500, 7000, 8190]  # spread across all 4 TP shards!
    planted_pos = []
    for pg in planted_pages:
        # Plant 16 high-score tokens inside page `pg`
        kc.view(n_pg, -1)[pg, 64 * 64 : 64 * 64 + 16 * 4] = 129
        for off in range(16):
            planted_pos.append(pg * 64 + off)

    T = 256
    q = torch.full((T, 32, 64), 0x22, dtype=torch.uint8, device=dev)
    qs = torch.full((T, 32, 4), 127, dtype=torch.uint8, device=dev)
    w = torch.full((T, 32), 0.125, dtype=torch.float32, device=dev)

    handle = _setup_tp_handle(rank, world, 512, dev)
    ws_tp = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)

    # Test both Prefill G=32 (T=256) and Decode/Verify MR5 (B=8, r=5 -> T=40) for C2 & L20
    for mode, cur_T, allow_g32, max_grp, n_req in [
        ("G32", 256, True, 4, 1),
        ("MR5", 40, False, 5, 8),
    ]:
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(n_req, 1).contiguous()
        rr = torch.arange(n_req, dtype=torch.int32, device=dev).repeat_interleave(cur_T // n_req).contiguous()
        lim = torch.full((cur_T,), ctx_tok, dtype=torch.int32, device=dev)
        for is_src in (False, True):
            tk = torch.empty((cur_T, 512), dtype=torch.int32, device=dev)
            cd = torch.empty((cur_T, 2048), dtype=torch.int32, device=dev) if is_src else None
            po = torch.empty((cur_T, 512), dtype=torch.int32, device=dev)
            co = torch.empty((cur_T,), dtype=torch.int32, device=dev)

            op.indexer_full_scan_tp_sharded(
                handle, q[:cur_T], qs[:cur_T], w[:cur_T], kc, pt, rr, lim,
                tk, cd, 64, 8, ctx_tok, ws_tp, po, co, allow_g32, max_grp,
            )
            torch.cuda.synchronize()
            _assert_all_ranks_equal(tk, world, f"overflow {mode} {'L20' if is_src else 'C2'}")
            if is_src:
                _assert_all_ranks_equal(cd, world, f"overflow {mode} L20 blk")

            if rank == 0:
                # Expected top-512: all 96 planted positions + smallest 416 non-planted positions!
                planted_set = set(planted_pos)
                expected = sorted(planted_pos)
                p = 0
                while len(expected) < 512:
                    if p not in planted_set:
                        expected.append(p)
                    p += 1
                expected_set = set(expected)
                for row_i in (0, cur_T - 1):
                    got = tk[row_i].cpu().tolist()
                    assert len(set(got)) == 512, f"{mode}: duplicate indices in tie-break!"
                    assert set(got) == expected_set, (
                        f"{mode} {'L20' if is_src else 'C2'} row {row_i}: tie-break mismatch! "
                        f"missing={sorted(expected_set - set(got))[:8]} extra={sorted(set(got) - expected_set)[:8]}"
                    )
            dist.barrier()

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_boundary_bin_overflow_tiebreak_tp4():
    _require_gpus(4)
    mp.spawn(_worker_boundary_overflow, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 3. CUDA Graph Capture/Replay Determinism up to 1M (16,384 pages) on 4-GPU TP4
# ---------------------------------------------------------------------------

def _worker_cudagraph_1m(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    max_ctx = 1048576
    n_pg = max_ctx // 64  # 16,384 pages
    kc, q_all, qs_all, w_all = _make_kv_and_q(dev, n_pg, 256, seed=15403)
    handle = _setup_tp_handle(rank, world, 512, dev)
    ws = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)

    # Exercise both small and multi-wave MR5 as well as G32.
    for mode, T, B, allow_g32, max_grp, is_src in [
        ("MR5_small_L20", 5, 1, False, 5, True),
        ("MR5_C2", 80, 16, False, 5, False),
        ("MR5_L20", 80, 16, False, 5, True),
        ("G32_L20", 256, 1, True, 4, True),
    ]:
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(B, 1).contiguous()
        rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(T // B).contiguous()
        lim = torch.full((T,), max_ctx, dtype=torch.int32, device=dev)
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_src else None
        po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co = torch.empty((T,), dtype=torch.int32, device=dev)

        # Warmup eager before graph capture (caches SMEM attributes!)
        for _ in range(2):
            op.indexer_full_scan_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim,
                tk, cd, 64, 8, max_ctx, ws, po, co, allow_g32, max_grp,
            )
        torch.cuda.synchronize()
        dist.barrier()

        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            op.indexer_full_scan_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim,
                tk, cd, 64, 8, max_ctx, ws, po, co, allow_g32, max_grp,
            )
        torch.cuda.synchronize()
        dist.barrier()

        # Replay SAME 1M-captured graph at 4K, 64K, 512K, and 1M.
        for replay_ctx in (4096, 65536, 524288, 1048576):
            lim.fill_(replay_ctx)
            g_cap.replay()
            torch.cuda.synchronize()
            tk_graph = tk.clone()
            cd_graph = cd.clone() if is_src else None
            dist.barrier()

            # Compare bit-for-bit against eager execution!
            op.indexer_full_scan_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim,
                tk, cd, 64, 8, max_ctx, ws, po, co, allow_g32, max_grp,
            )
            torch.cuda.synchronize()
            assert torch.equal(tk_graph, tk), f"CUDAGraph {mode} @ {replay_ctx}: pos mismatch vs eager!"
            if is_src:
                assert torch.equal(cd_graph, cd), f"CUDAGraph {mode} @ {replay_ctx}: blk mismatch vs eager!"
            _assert_all_ranks_equal(tk_graph, world, f"CUDAGraph {mode} @ {replay_ctx}")
            dist.barrier()

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_cudagraph_512k_1m_determinism_tp4():
    _require_gpus(4)
    mp.spawn(_worker_cudagraph_1m, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 4. C1 Candidate Rescore: G=8 m64n128 TP4 & TP1 32<=T<=132 Verify
# ---------------------------------------------------------------------------

def _make_cands(
    dev: str, B: int, R: int, ctx_tok: int, overlap: float, seed: int
) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    T = B * R
    total_blks = ctx_tok // 8
    # Each shard has a disjoint ID range and its own eight-row union.
    # Permute globally to avoid aligning KV reads with physical page order.
    shared = int(512 * overlap)
    private = 512 - shared
    width = shared + 8 * private
    assert 4 * width <= total_blks
    pool = torch.randperm(total_blks, dtype=torch.int32, device=dev, generator=g)
    rows = torch.arange(T, device=dev)[:, None, None] % 8
    shards = torch.arange(4, device=dev)[None, :, None] * width
    cols = torch.arange(512, device=dev)[None, None, :]
    offsets = torch.where(cols < shared, cols, cols + rows * private)
    return pool[shards + offsets].reshape(T, 2048)


def _make_cands_exact_union(
    dev: str, T: int, ctx_tok: int, target_union: int, seed: int
) -> torch.Tensor:
    """Build [T, 2048] candidates (no per-row duplicates) whose 8-row shard union == target_union."""
    assert 512 <= target_union <= 4096
    # Start from shared=238 (union = 238 + 8 * 274 = 2430) and swap delta shared cols in row 7.
    shared = 238
    private = 512 - shared
    delta = target_union - (shared + 8 * private)
    assert 0 <= delta <= shared
    g = torch.Generator(device=dev).manual_seed(seed)
    total_blks = ctx_tok // 8
    width = shared + 8 * private + delta
    assert 4 * width <= total_blks
    pool = torch.randperm(total_blks, dtype=torch.int32, device=dev, generator=g)
    rows = torch.arange(T, device=dev)[:, None, None] % 8
    shards = torch.arange(4, device=dev)[None, :, None] * width
    cols = torch.arange(512, device=dev)[None, None, :]
    offsets = torch.where(cols < shared, cols, cols + rows * private)
    if delta > 0:
        extra_base = shared + 8 * private
        is_row7_swap = (rows == 7) & (cols < delta)
        offsets = torch.where(is_row7_swap, extra_base + cols, offsets)
    return pool[shards + offsets].reshape(T, 2048)


@pytest.mark.slow
def test_g8_candidates_straddle_union_limit_without_duplicates():
    for shared in (238, 237, 0):
        cand = _make_cands("cpu", 1, 8, 262144, shared / 512, seed=15410)
        assert all(row.unique().numel() == 2048 for row in cand)
        for shard in cand.split(512, dim=1):
            assert shard.unique().numel() == shared + 8 * (512 - shared)
            assert all(half.unique().numel() <= 2048 for half in shard.split(4))
    for target_u in (2432, 2433):
        cand = _make_cands_exact_union("cpu", 8, 262144, target_u, seed=15412)
        assert all(row.unique().numel() == 2048 for row in cand)
        for shard in cand.split(512, dim=1):
            assert shard.unique().numel() == target_u
            assert all(half.unique().numel() <= 2048 for half in shard.split(4))


def _worker_c1_rescore_g8(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    n_pg = 8192  # 512K ctx
    kc, q_all, qs_all, w_all = _make_kv_and_q(dev, n_pg, 1024, seed=15407)
    handle = _setup_tp_handle(rank, world, 1024, dev)
    ws = torch.empty((16 << 20,), dtype=torch.uint8, device=dev)

    # Test cases exercising G=8 (`T >= 512`):
    # 1. Normal Prefill ov=0.85 (T=512, L=512K)
    # 2. Pathological 0%-overlap (`ov=0.0` -> union=4096 > 2432 -> lossless 4+4 sub-split!)
    # 3. Unaligned tail + multi-request mixed batch (T=517 across 3 requests!)
    for label, T, B, ctx_tok, ov in [
        ("G8_Prefill_512K_ov085", 512, 1, 524288, 0.85),
        ("G8_Prefill_below_split", 512, 1, 524288, 238 / 512),
        ("G8_Prefill_exact_2432", 512, 1, 524288, -2432.0),
        ("G8_Prefill_exact_2433", 512, 1, 524288, -2433.0),
        ("G8_Prefill_above_split", 512, 1, 524288, 237 / 512),
        ("G8_Prefill_512K_ov000_fallback4x4", 512, 1, 524288, 0.0),
        ("G8_MixedTail_517", 517, 3, 262144, 0.80),
    ]:
        cur_pg = ctx_tok // 64
        # Mixing requests must be observable even for identical logical IDs.
        page_ids = torch.arange(cur_pg, dtype=torch.int32, device=dev)
        pt = torch.stack([page_ids.roll(31 * i) for i in range(B)])
        if B == 1:
            rr = torch.zeros((T,), dtype=torch.int32, device=dev)
            if ov < 0:
                cand = _make_cands_exact_union(dev, T, ctx_tok, int(-ov), seed=15412)
            else:
                cand = _make_cands(dev, 1, T, ctx_tok, ov, seed=15410)
        else:
            rr = torch.empty((T,), dtype=torch.int32, device=dev)
            rr[:200] = 0
            rr[200:405] = 1
            rr[405:] = 2
            cand = _make_cands(dev, 1, T, ctx_tok, ov, seed=15411)
        lim = torch.arange(ctx_tok - T + 1, ctx_tok + 1, dtype=torch.int32, device=dev)
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co = torch.empty((T,), dtype=torch.int32, device=dev)

        op.indexer_c1_rescore_tp_sharded(
            handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim, cand, tk, 64, 8, ws, po, co,
        )
        torch.cuda.synchronize()
        _assert_all_ranks_equal(tk, world, label)

        if rank == 0:
            # Bit-exact comparison against unsharded 1-row FP32 reference on sampled rows
            sample = [0, 3, 4, 7, 8, 63, 199, 200, 404, 405, T - 1]
            s_idx = torch.tensor(sample, dtype=torch.long, device=dev)
            ns = len(sample)
            ref_tk = torch.empty((ns, 512), dtype=torch.int32, device=dev)
            op.indexer_c1_rescore(
                q_all[:T][s_idx].contiguous(),
                qs_all[:T][s_idx].contiguous(),
                w_all[:T][s_idx].contiguous(),
                kc, pt, rr[s_idx].contiguous(), lim[s_idx].contiguous(),
                cand[s_idx].contiguous(), ref_tk, 64, 8, ws, None, None,
            )
            torch.cuda.synchronize()
            assert torch.equal(tk[s_idx], ref_tk), f"{label}: G=8 C1 Rescore not 100% bit-exact vs 1-row ref!"
        dist.barrier()

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_c1_rescore_g8_tp4_bit_exact():
    _require_gpus(4)
    mp.spawn(_worker_c1_rescore_g8, args=(4, free_port()), nprocs=4, join=True)


@pytest.mark.gpu
@pytest.mark.slow
def test_c1_rescore_d1_tp1_verify_bit_exact():
    _require_gpus(1)
    dev = "cuda:0"
    op = _native_ops()
    n_pg = 4096  # 256K ctx
    kc, q_all, qs_all, w_all = _make_kv_and_q(dev, n_pg, 160, seed=15419)
    ws = torch.empty((16 << 20,), dtype=torch.uint8, device=dev)

    # Cover the Verify threshold, MR4/MR5 (>132), and an ordinary single-row Decode control.
    for B, R in [(16, 2), (8, 5), (16, 5), (24, 5), (40, 4), (64, 1)]:
        T = B * R
        ctx_tok = n_pg * 64
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(B, 1).contiguous()
        rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()
        lim = torch.full((T,), ctx_tok, dtype=torch.int32, device=dev)
        cand = _make_cands(dev, B, R, ctx_tok, 0.85, seed=15420 + T)
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)

        op.indexer_c1_rescore(
            q_all[:T], qs_all[:T], w_all[:T], kc, pt, rr, lim, cand, tk, 64, 8, ws, None, None,
        )
        torch.cuda.synchronize()

        # Exact 1-row reference (T=1 never enters MR path!)
        for row_i in (0, 4 if R > 1 else 1, T // 2, T - 1):
            ref_tk = torch.empty((1, 512), dtype=torch.int32, device=dev)
            op.indexer_c1_rescore(
                q_all[row_i : row_i + 1].contiguous(),
                qs_all[row_i : row_i + 1].contiguous(),
                w_all[row_i : row_i + 1].contiguous(),
                kc, pt, rr[row_i : row_i + 1].contiguous(), lim[row_i : row_i + 1].contiguous(),
                cand[row_i : row_i + 1].contiguous(), ref_tk, 64, 8, ws, None, None,
            )
            torch.cuda.synchronize()
            assert torch.equal(tk[row_i], ref_tk[0]), f"C1 Rescore TP1 B={B} r={R} row {row_i}: mismatch vs 1-row ref!"


# ---------------------------------------------------------------------------
# 5. TP4 Alternating Bulk / Per-Row / Constrained-WS Back-to-Back Stress
# ---------------------------------------------------------------------------

def _worker_tp4_mixed_gen_stress(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    n_pg = 2048  # 128K ctx (exact FP32 score staging -> 100% deterministic)
    ctx_tok = n_pg * 64
    kc, q_all, qs_all, w_all = _make_kv_and_q(dev, n_pg, 256, seed=15451)
    handle = _setup_tp_handle(rank, world, 256, dev)
    ws_big = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)
    # 2 MiB satisfies bindings' workspace_bytes(10, 512K, 0) check (2,097,152 B), while
    # being strictly smaller than small_verify_mr5's 512K min_score_bytes (2,621,440 B),
    # forcing small_verify_mr5 -> R1 per-row fallback on the same TP handle!
    ws_constrained = torch.empty((2 << 20,), dtype=torch.uint8, device=dev)

    # Pre-build test inputs for 8 distinct modes spanning bulk (grid_gen) and per-row paths:
    # 0: Small-batch Verify MR5 L20 (bulk, T=10, B=2, R=5, big ws)
    # 1: R1 Decode L20 (per-row, T=4, B=4, R=1, big ws)
    # 2: Constrained-WS Verify C2 (512K table + 2 MiB ws -> forces fallback from small_verify_mr5 -> R1 per-row!)
    # 3: Small-batch Verify MR5 C2 (bulk, T=10, B=2, R=5, big ws)
    # 4: R1 Decode C2 (per-row, T=6, B=4, R=1, big ws)
    # 5: Regular MR5 L20 (bulk, T=80, B=16, R=5, big ws)
    # 6: C1 Rescore small (per-row, T=8)
    # 7: C1 Rescore large (bulk, T=160)
    pt_map = {
        B: torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(B, 1).contiguous()
        for B in (2, 4, 16, 32)
    }
    pt_512k_b2 = (torch.arange(8192, dtype=torch.int32, device=dev) % n_pg).unsqueeze(0).repeat(2, 1).contiguous()
    cases = [
        ("small_mr5_l20", "fs", 10, 2, 5, True, False, ws_big, pt_map[2], ctx_tok),
        ("r1_l20", "fs", 4, 4, 1, True, False, ws_big, pt_map[4], ctx_tok),
        ("ws_fallback_c2", "fs", 10, 2, 5, False, False, ws_constrained, pt_512k_b2, 524288),
        ("small_mr5_c2", "fs", 10, 2, 5, False, False, ws_big, pt_map[2], ctx_tok),
        ("r1_c2", "fs", 6, 4, 1, False, False, ws_big, pt_map[4], ctx_tok),
        ("reg_mr5_l20", "fs", 80, 16, 5, True, False, ws_big, pt_map[16], ctx_tok),
        ("c1_per_row", "c1", 8, 2, 4, False, False, ws_big, pt_map[2], ctx_tok),
        ("c1_bulk", "c1", 160, 32, 5, False, False, ws_big, pt_map[32], ctx_tok),
    ]
    rr_cache = {}
    lim_cache = {}
    cand_cache = {}
    for name, kind, T, B, R, is_src, allow_g32, _, _, case_ctx in cases:
        if T == B * R:
            rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()
        else:
            rr = (torch.arange(T, dtype=torch.int32, device=dev) % B).contiguous()
        lim = torch.arange(case_ctx - T + 1, case_ctx + 1, dtype=torch.int32, device=dev)
        rr_cache[name] = rr
        lim_cache[name] = lim
        if kind == "c1":
            cand_cache[name] = _make_cands(dev, B, R, case_ctx, 0.85, seed=15460 + T)

    # First collect isolated synchronized reference outputs for each case.
    ref_out = {}
    for name, kind, T, B, R, is_src, allow_g32, ws, pt_case, case_ctx in cases:
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_src else None
        if kind == "fs":
            op.indexer_full_scan_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt_case,
                rr_cache[name], lim_cache[name], tk, cd, 64, 8, case_ctx,
                ws, None, None, allow_g32, R,
            )
        else:
            op.indexer_c1_rescore_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt_case,
                rr_cache[name], lim_cache[name], cand_cache[name], tk, 64, 8,
                ws, None, None,
            )
        torch.cuda.synchronize()
        dist.barrier()
        ref_out[name] = (tk.clone(), cd.clone() if cd is not None else None)

    # Now launch 32 back-to-back alternating calls with ZERO host sync / ZERO dist.barrier!
    # Skew arrival times across ranks with a small matmul between calls to maximize overwrite race window.
    skew_a = torch.randn((512, 512), dtype=torch.float16, device=dev)
    skew_b = torch.randn((512, 512), dtype=torch.float16, device=dev)
    seq = [cases[i % len(cases)] for i in range(32)]
    live_outputs = []
    for step_idx, (name, kind, T, B, R, is_src, allow_g32, ws, pt_case, case_ctx) in enumerate(seq):
        if rank == (step_idx % world):
            _ = skew_a @ skew_b
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_src else None
        if kind == "fs":
            op.indexer_full_scan_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt_case,
                rr_cache[name], lim_cache[name], tk, cd, 64, 8, case_ctx,
                ws, None, None, allow_g32, R,
            )
        else:
            op.indexer_c1_rescore_tp_sharded(
                handle, q_all[:T], qs_all[:T], w_all[:T], kc, pt_case,
                rr_cache[name], lim_cache[name], cand_cache[name], tk, 64, 8,
                ws, None, None,
            )
        live_outputs.append((step_idx, name, tk, cd))

    torch.cuda.synchronize()
    dist.barrier()

    for step_idx, name, tk, cd in live_outputs:
        ref_tk, ref_cd = ref_out[name]
        assert torch.equal(tk, ref_tk), f"step {step_idx} ({name}): rank {rank} topk mismatch under back-to-back stress!"
        if ref_cd is not None:
            assert torch.equal(cd, ref_cd), f"step {step_idx} ({name}): rank {rank} blk mismatch under back-to-back stress!"
        _assert_all_ranks_equal(tk, world, f"stress step {step_idx} ({name}) topk")
        if cd is not None:
            _assert_all_ranks_equal(cd, world, f"stress step {step_idx} ({name}) blk")

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_mixed_generation_alternating_stress():
    _require_gpus(4)
    mp.spawn(_worker_tp4_mixed_gen_stress, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 6. Huge TP Handle (tp_row_cap=16384, 1.5M ctx, 84 MiB WS) Zero Truncation
# ---------------------------------------------------------------------------

def _worker_g32_256_wave_cap(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    T = 16384
    n_pg = 24576  # 1,572,864 tokens (> 1.5M!) -> worst_bytes_per_g32 > 28 MiB -> 512 groups > 256 waves!
    ctx_tok = n_pg * 64
    # Reuse a compact 256-page physical K cache via page_table mapping to keep VRAM tiny while
    # exercising the exact 24576-page logical capacity & 1.5M visible tokens!
    kc, q_small, qs_small, w_small = _make_kv_and_q(dev, 256, 32, seed=15471)
    q_all = q_small.repeat(T // 32, 1, 1).contiguous()
    qs_all = qs_small.repeat(T // 32, 1, 1).contiguous()
    w_all = w_small.repeat(T // 32, 1).contiguous()
    pt = (torch.arange(n_pg, dtype=torch.int32, device=dev) % 256).unsqueeze(0).contiguous()
    rr = torch.zeros((T,), dtype=torch.int32, device=dev)
    lim = torch.full((T,), ctx_tok, dtype=torch.int32, device=dev)

    handle = _setup_tp_handle(rank, world, T, dev)
    ws = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)
    tk = torch.full((T, 512), -999, dtype=torch.int32, device=dev)

    op.indexer_full_scan_tp_sharded(
        handle, q_all, qs_all, w_all, kc, pt, rr, lim,
        tk, None, 64, 8, ctx_tok, ws, None, None, True, 4,
    )
    torch.cuda.synchronize()
    _assert_all_ranks_equal(tk, world, "g32_cap_16384_1.5M")

    # No row may remain untouched (-999) or out of range [0, ctx_tok)!
    assert int(tk.min().item()) >= 0, f"Found truncated/untouched row! min={tk.min().item()}"
    assert int(tk.max().item()) < ctx_tok, f"Out-of-range index! max={tk.max().item()}"
    # Row 0 and row 16383 have identical Q/weights/causal_limit -> must produce bit-identical top-512!
    assert torch.equal(tk[0], tk[8256]), "Row 8256 diverged from row 0"
    assert torch.equal(tk[0], tk[16383 - 31]), "Tail row diverged from row 0"

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_g32_256_wave_cap_no_truncation_tp4():
    _require_gpus(4)
    mp.spawn(_worker_g32_256_wave_cap, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 7. Symmetric FP16 Underflow (+/-1e-9 vs +/-0.0 Tie-Breaking)
# ---------------------------------------------------------------------------

def _worker_fp16_tiny_negative_underflow(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = _native_ops()

    ctx_tok = 524288  # 512K -> 131,072/rank > 32,768 -> FP16 score staging active!
    n_pg = ctx_tok // 64  # 8192 pages
    # Construct exact FP32 scores using UE8M0 exponents (2^-15 * 2^-15 = 2^-30 ~= 9.31e-10)
    # and exact +/-1.0 weights so scores are:
    # - 100 planted positions: +2^-30 (+9.31e-10, underflows FP16 -> +min_subnormal 0x0001)
    # - 600 zero positions:     0.0   (exact 0.0 -> 0x0000)
    # - remaining 523,588 pos: -2^-30 (-9.31e-10, underflows FP16 -> -min_subnormal 0x8001, NOT 0x8000!)
    kc = torch.zeros((n_pg, 64, 68), dtype=torch.uint8, device=dev)
    kc_flat = kc.view(n_pg, -1)
    # Default: dim 32 = +1.0 (byte 16 of each 64B row = 0x02), all scale groups = 112 (2^-15)
    kc_data = kc_flat[:, : 64 * 64].view(n_pg, 64, 64)
    kc_scale = kc_flat[:, 64 * 64 :].view(n_pg, 64, 4)
    kc_data[:, :, 16] = 0x02
    kc_scale.fill_(112)

    # Plant 600 exact-zero positions at [1000..1599] (higher indices than [0..999] which have -9.31e-10!)
    zero_positions = list(range(1000, 1600))
    for pos in zero_positions:
        kc_data[pos // 64, pos % 64, :] = 0

    # Plant 100 tiny-positive (+9.31e-10) positions spread across all 4 TP shards!
    pos_positions = [5000 + i for i in range(25)] + [140000 + i for i in range(25)] + [
        270000 + i for i in range(25)] + [400000 + i for i in range(25)]
    for pos in pos_positions:
        kc_data[pos // 64, pos % 64, :] = 0
        kc_data[pos // 64, pos % 64, 0] = 0x02  # dim 0 = +1.0

    T = 256
    q = torch.zeros((T, 32, 64), dtype=torch.uint8, device=dev)
    q[:, 0, 0] = 0x02   # Head 0 reads dim 0
    q[:, 1, 16] = 0x02  # Head 1 reads dim 32
    qs = torch.full((T, 32, 4), 112, dtype=torch.uint8, device=dev)  # 2^-15
    w = torch.zeros((T, 32), dtype=torch.float32, device=dev)
    w[:, 0] = 1.0
    w[:, 1] = -1.0

    handle = _setup_tp_handle(rank, world, 512, dev)
    ws = torch.empty((84 << 20,), dtype=torch.uint8, device=dev)

    expected_set = set(pos_positions) | set(zero_positions[: 512 - len(pos_positions)])
    assert len(expected_set) == 512

    for mode, cur_T, allow_g32, max_grp, n_req in [
        ("G32", 256, True, 4, 1),
        ("MR5", 40, False, 5, 8),
    ]:
        pt = torch.arange(n_pg, dtype=torch.int32, device=dev).unsqueeze(0).repeat(n_req, 1).contiguous()
        rr = torch.arange(n_req, dtype=torch.int32, device=dev).repeat_interleave(cur_T // n_req).contiguous()
        lim = torch.full((cur_T,), ctx_tok, dtype=torch.int32, device=dev)
        for is_src in (False, True):
            tk = torch.empty((cur_T, 512), dtype=torch.int32, device=dev)
            cd = torch.empty((cur_T, 2048), dtype=torch.int32, device=dev) if is_src else None
            op.indexer_full_scan_tp_sharded(
                handle, q[:cur_T], qs[:cur_T], w[:cur_T], kc, pt, rr, lim,
                tk, cd, 64, 8, ctx_tok, ws, None, None, allow_g32, max_grp,
            )
            torch.cuda.synchronize()
            _assert_all_ranks_equal(tk, world, f"underflow {mode} {'L20' if is_src else 'C2'}")
            if rank == 0:
                for row_i in (0, cur_T - 1):
                    got = set(tk[row_i].cpu().tolist())
                    assert got == expected_set, (
                        f"FP16 tiny-negative underflow mismatch in {mode} {'L20' if is_src else 'C2'} row {row_i}: "
                        f"missing={sorted(expected_set - got)[:8]} extra={sorted(got - expected_set)[:8]}"
                    )
            dist.barrier()

    dist.barrier()
    op.indexer_tp_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_fp16_tiny_negative_underflow_parity_tp4():
    _require_gpus(4)
    mp.spawn(_worker_fp16_tiny_negative_underflow, args=(4, free_port()), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 8. Native `indexer_full_scan_workspace_bytes` Monotonicity
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_native_workspace_bytes_monotonic():
    op = _native_ops()
    row_grid = list(range(1, 350)) + [384, 512, 640, 1024, 2048, 2560, 4096, 8192, 16384]
    for max_vis in (0, 4096, 65536, 131072, 524288, 1048576):
        for max_cand in (0, 2048):
            prev = 0
            for r in row_grid:
                cur = int(op.indexer_full_scan_workspace_bytes(r, max_vis, max_cand))
                assert cur >= prev, (
                    f"Non-monotonic workspace_bytes for vis={max_vis}, cand={max_cand}: "
                    f"rows={r} returned {cur} < previous {prev}"
                )
                prev = cur
    # A 32-row workspace must also accommodate a six-row batch.
    ws_6 = int(op.indexer_full_scan_workspace_bytes(6, 1048576, 2048))
    ws_32 = int(op.indexer_full_scan_workspace_bytes(32, 1048576, 2048))
    assert ws_6 >= 2704896
    assert ws_32 >= ws_6
