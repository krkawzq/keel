# SPDX-License-Identifier: Apache-2.0
"""Mixed-prefix indexer dispatch and staged prefill graphs."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.stage2_graph import (
    STAGE2_DEFAULT_MAX_T,
    select_stage2_bucket,
    stage2_context_regime,
    stage2_cuda_graph_enabled,
    stage2_cuda_graph_max_t,
)

TOPK = 512
CAND_BLOCKS = 2048
CAND_BLK_SIZE = 8
ROWS_PER_PAGE = 64
IDX_ROW_BYTES = 68


def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and ops.has_native_indexer_full_scan()
    )


requires_sm90 = pytest.mark.skipif(
    not _is_sm90(), reason="Requires SM90a (Hopper) GPU with native keel_deepseek_v41 ops"
)
requires_4gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 4),
    reason="Requires >=4 SM90a GPUs for TP4 tests",
)


def _make_index_k_pool(num_pages: int, dev: torch.device, seed: int = 1601) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    pool = torch.empty((num_pages, ROWS_PER_PAGE, IDX_ROW_BYTES), dtype=torch.uint8, device=dev)
    pool[:, :, :64].random_(0, 256, generator=g)
    # Valid non-extreme UE8M0 exponents (123..129) so scores stay cleanly in FP16/FP32 range.
    pool[:, :, 64:68].random_(123, 130, generator=g)
    return pool


def _make_indexer_inputs(
    req_specs: list[tuple[int, int]],
    dev: torch.device,
    pool_pages: int,
    seed: int = 2026,
):
    """Build (q_packed, q_scales, weights, page_table, row_requests, row_causal_limits, max_vis)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    num_reqs = len(req_specs)
    total_rows = sum(q for q, _ in req_specs)
    max_vis = max(q + p for q, p in req_specs)
    max_pages = max(1, (max_vis + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE)

    q_packed = torch.randint(0, 256, (total_rows, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    q_scales = torch.empty((total_rows, 32, 4), dtype=torch.uint8, device=dev)
    q_scales.random_(124, 130, generator=g)
    q_scales_u32 = q_scales.view(torch.int32).squeeze(-1).contiguous()
    weights = torch.randn((total_rows, 32), dtype=torch.float32, device=dev, generator=g) * 0.25 + 0.5

    row_reqs_list: list[int] = []
    row_lims_list: list[int] = []
    pt_cpu = torch.full((num_reqs, max_pages), -1, dtype=torch.int32)
    for r_idx, (ql, pref) in enumerate(req_specs):
        req_pages = (pref + ql + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
        base = (r_idx * 37) % pool_pages
        for p in range(req_pages):
            pt_cpu[r_idx, p] = (base + p) % pool_pages
        for off in range(ql):
            row_reqs_list.append(r_idx)
            row_lims_list.append(pref + off + 1)

    page_table = pt_cpu.to(dev)
    row_requests = torch.tensor(row_reqs_list, dtype=torch.int32, device=dev)
    row_limits = torch.tensor(row_lims_list, dtype=torch.int32, device=dev)
    return q_packed, q_scales_u32, weights, page_table, row_requests, row_limits, max_vis


def _run_full_scan_1gpu(
    q_packed,
    q_scales,
    weights,
    k_pool,
    page_table,
    row_requests,
    row_limits,
    max_vis: int,
    *,
    is_source: bool,
    ws: torch.Tensor,
    min_partial: int | None = None,
    buckets: int | None = None,
):
    prev_mp = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL")
    prev_bk = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS")
    try:
        if min_partial is None:
            os.environ.pop("KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL", None)
        else:
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL"] = str(min_partial)
        if buckets is None:
            os.environ.pop("KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS", None)
        else:
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS"] = str(buckets)

        T = int(q_packed.shape[0])
        dev = q_packed.device
        topk_out = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)
        cand_out = (
            torch.full((T, CAND_BLOCKS), -1, dtype=torch.int32, device=dev)
            if is_source
            else None
        )
        pos_out = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)
        cnt_out = torch.zeros((T,), dtype=torch.int32, device=dev)
        torch.ops.keel_deepseek_v41.indexer_full_scan(
            q_packed,
            q_scales,
            weights,
            k_pool,
            page_table,
            row_requests,
            row_limits,
            topk_out,
            cand_out,
            ROWS_PER_PAGE,
            CAND_BLK_SIZE,
            max_vis,
            ws,
            pos_out,
            cnt_out,
            True,
            4,
        )
        torch.cuda.synchronize(dev)
        return topk_out, cand_out, pos_out, cnt_out
    finally:
        if prev_mp is None:
            os.environ.pop("KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL", None)
        else:
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL"] = prev_mp
        if prev_bk is None:
            os.environ.pop("KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS", None)
        else:
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS"] = prev_bk


def _set_recall(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean per-row Jaccard/recall of valid (>=0) top-k sets between a and b."""
    a_cpu = a.cpu().tolist()
    b_cpu = b.cpu().tolist()
    total = 0.0
    for ra, rb in zip(a_cpu, b_cpu):
        sa = {x for x in ra if x >= 0}
        sb = {x for x in rb if x >= 0}
        if not sa and not sb:
            total += 1.0
        else:
            total += len(sa & sb) / max(1, len(sb))
    return total / max(1, len(a_cpu))


def _assert_topk_match(
    got_topk,
    ref_topk,
    got_pos,
    ref_pos,
    got_cnt,
    ref_cnt,
    got_cand,
    ref_cand,
    *,
    exact: bool,
    min_recall: float = 0.998,
    label: str = "",
) -> None:
    assert torch.equal(got_cnt, ref_cnt), f"{label}: topk_counts mismatch"
    if exact:
        assert torch.equal(got_topk, ref_topk), (
            f"{label}: topk_indices not bit-exact (recall={_set_recall(got_topk, ref_topk):.5f})"
        )
        assert torch.equal(got_pos, ref_pos), f"{label}: packed topk_positions not bit-exact"
        if got_cand is not None and ref_cand is not None:
            assert torch.equal(got_cand, ref_cand), (
                f"{label}: candidate_blocks not bit-exact (recall={_set_recall(got_cand, ref_cand):.5f})"
            )
    else:
        rec_p = _set_recall(got_topk, ref_topk)
        assert rec_p >= min_recall, f"{label}: topk recall {rec_p:.5f} < {min_recall}"
        if got_cand is not None and ref_cand is not None:
            rec_c = _set_recall(got_cand, ref_cand)
            assert rec_c >= min_recall, f"{label}: cand recall {rec_c:.5f} < {min_recall}"


# ---------------------------------------------------------------------------
# 1. 1-GPU Masked Partial G=32 Parity (all g_rows, C2 + L20, FP32 + FP16)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("is_source", [False, True])
@pytest.mark.parametrize("min_partial", [1, 17])
def test_partial_g32_all_row_counts_fp32_bit_exact(is_source: bool, min_partial: int) -> None:
    """Bit-exact FP32 parity across g_rows in {1,4,8,9,12,15,16,17,20,26,30,31,32} at L <= 32K."""
    dev = torch.device("cuda:0")
    k_pool = _make_index_k_pool(1024, dev, seed=1610)
    ws = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    # Combine every requested partial tail size + full G=32 + multi-group request in one batch!
    g_rows_list = [*range(1, 33), 32 + 9, 64 + 17, 140, 200, 250]
    req_specs = [(ql, 8192 + (i % 4) * 4096) for i, ql in enumerate(g_rows_list)]
    inp = _make_indexer_inputs(req_specs, dev, pool_pages=1024, seed=1611)

    ref = _run_full_scan_1gpu(*inp[:3], k_pool, *inp[3:6], inp[6], is_source=is_source, ws=ws, min_partial=32, buckets=4)
    got = _run_full_scan_1gpu(
        *inp[:3], k_pool, *inp[3:6], inp[6], is_source=is_source, ws=ws, min_partial=min_partial, buckets=8
    )
    _assert_topk_match(
        got[0], ref[0], got[2], ref[2], got[3], ref[3], got[1], ref[1],
        exact=True,
        label=f"all_g_rows is_source={is_source} mp={min_partial}",
    )


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("is_source", [False, True])
def test_partial_g32_prefold_fp16_longctx_and_mixed_qlen(is_source: bool) -> None:
    """Verify partial G=32 with prefold_q ON (L=64K..512K FP16) & mixed qlen (30,140,250,517,4096)."""
    dev = torch.device("cuda:0")
    k_pool = _make_index_k_pool(2048, dev, seed=1620)
    ws = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    # L = 65536 on 1-GPU triggers worst_pos_stride > 32768 -> prefold_q=True AND use_fp16_scores=True!
    req_specs = [
        (30, 65000),
        (140, 65000),
        (250, 65000),
        (517, 65000),
        (12, 65000),
    ]
    inp = _make_indexer_inputs(req_specs, dev, pool_pages=2048, seed=1621)
    ref = _run_full_scan_1gpu(*inp[:3], k_pool, *inp[3:6], inp[6], is_source=is_source, ws=ws, min_partial=32, buckets=4)
    for mp_val in (1, 17):
        got = _run_full_scan_1gpu(
            *inp[:3], k_pool, *inp[3:6], inp[6], is_source=is_source, ws=ws, min_partial=mp_val, buckets=8
        )
        _assert_topk_match(
            got[0], ref[0], got[2], ref[2], got[3], ref[3], got[1], ref[1],
            exact=False,
            min_recall=0.998,
            label=f"prefold_fp16 is_source={is_source} mp={mp_val}",
        )

    # Also verify large mixed batch with 4096 + short-incremental partials at L=24K (FP32 bit-exact!)
    req_specs_big = [(4096, 16384), (250, 24000), (140, 24000), (30, 24000), (517, 16384)]
    inp_big = _make_indexer_inputs(req_specs_big, dev, pool_pages=2048, seed=1622)
    ref_b = _run_full_scan_1gpu(*inp_big[:3], k_pool, *inp_big[3:6], inp_big[6], is_source=is_source, ws=ws, min_partial=32, buckets=4)
    got_b = _run_full_scan_1gpu(*inp_big[:3], k_pool, *inp_big[3:6], inp_big[6], is_source=is_source, ws=ws, min_partial=17, buckets=8)
    _assert_topk_match(
        got_b[0], ref_b[0], got_b[2], ref_b[2], got_b[3], ref_b[3], got_b[1], ref_b[1],
        exact=True,
        label=f"mixed_4096_fp32 is_source={is_source}",
    )


@pytest.mark.gpu
@pytest.mark.slow
@requires_sm90
def test_partial_g32_adversarial_budget_cap_and_1m_tail() -> None:
    """Stress partial G=32 budget cap (many 17-row requests) and 1M+64 context tail."""
    dev = torch.device("cuda:0")
    k_pool = _make_index_k_pool(2048, dev, seed=1630)
    ws = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    # 96 disjoint requests of length 17 (96 > floor(1632/32)=51): exercises max_g32_groups budget!
    req_adv = [(17, 16384) for _ in range(96)]
    inp_adv = _make_indexer_inputs(req_adv, dev, pool_pages=2048, seed=1631)
    ref_adv = _run_full_scan_1gpu(*inp_adv[:3], k_pool, *inp_adv[3:6], inp_adv[6], is_source=True, ws=ws, min_partial=32, buckets=4)
    got_adv = _run_full_scan_1gpu(*inp_adv[:3], k_pool, *inp_adv[3:6], inp_adv[6], is_source=True, ws=ws, min_partial=17, buckets=8)
    _assert_topk_match(
        got_adv[0], ref_adv[0], got_adv[2], ref_adv[2], got_adv[3], ref_adv[3], got_adv[1], ref_adv[1],
        exact=True,
        label="adversarial_budget_cap",
    )

    # 1M+64 context with partial tail (qlen = 64 + 26 = 90)
    req_1m = [(90, 1048576 - 26)]
    inp_1m = _make_indexer_inputs(req_1m, dev, pool_pages=2048, seed=1632)
    ref_1m = _run_full_scan_1gpu(*inp_1m[:3], k_pool, *inp_1m[3:6], inp_1m[6], is_source=True, ws=ws, min_partial=32, buckets=4)
    got_1m = _run_full_scan_1gpu(*inp_1m[:3], k_pool, *inp_1m[3:6], inp_1m[6], is_source=True, ws=ws, min_partial=17, buckets=8)
    _assert_topk_match(
        got_1m[0], ref_1m[0], got_1m[2], ref_1m[2], got_1m[3], ref_1m[3], got_1m[1], ref_1m[1],
        exact=False,
        min_recall=0.998,
        label="1M+64_partial_tail",
    )


# ---------------------------------------------------------------------------
# 2. Mixed-Prefix Multi-Turn L2WavePlan 8-Bucket Parity (1-GPU)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("is_source", [False, True])
def test_mixed_prefix_8bucket_1gpu(is_source: bool) -> None:
    """Mixed prefixes 2K + 4K + 8K + 16K + 32K (FP32 bit-exact) and + 512K (FP16 recall)."""
    dev = torch.device("cuda:0")
    k_pool = _make_index_k_pool(2048, dev, seed=1640)
    ws = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    # All <= 32K -> FP32 bit-exact
    specs_32k = [
        (200, 2048),
        (250, 4096),
        (140, 8192),
        (256, 16384),
        (250, 32000),
        (30, 4096),
        (200, 32000),
        (140, 2048),
    ]
    inp1 = _make_indexer_inputs(specs_32k, dev, pool_pages=2048, seed=1641)
    ref1 = _run_full_scan_1gpu(*inp1[:3], k_pool, *inp1[3:6], inp1[6], is_source=is_source, ws=ws, min_partial=32, buckets=4)
    got1 = _run_full_scan_1gpu(*inp1[:3], k_pool, *inp1[3:6], inp1[6], is_source=is_source, ws=ws, min_partial=17, buckets=8)
    _assert_topk_match(
        got1[0], ref1[0], got1[2], ref1[2], got1[3], ref1[3], got1[1], ref1[1],
        exact=True,
        label=f"mixed_prefix_32k is_source={is_source}",
    )

    # Full range 2K..512K -> FP16 recall >= 0.998
    specs_512k = [
        (200, 2048),
        (250, 4096),
        (250, 16384),
        (140, 32768),
        (250, 65536),
        (90, 524288),
    ]
    inp2 = _make_indexer_inputs(specs_512k, dev, pool_pages=2048, seed=1642)
    ref2 = _run_full_scan_1gpu(*inp2[:3], k_pool, *inp2[3:6], inp2[6], is_source=is_source, ws=ws, min_partial=32, buckets=4)
    got2 = _run_full_scan_1gpu(*inp2[:3], k_pool, *inp2[3:6], inp2[6], is_source=is_source, ws=ws, min_partial=17, buckets=8)
    _assert_topk_match(
        got2[0], ref2[0], got2[2], ref2[2], got2[3], ref2[3], got2[1], ref2[1],
        exact=False,
        min_recall=0.998,
        label=f"mixed_prefix_512k is_source={is_source}",
    )


# ---------------------------------------------------------------------------
# 3. 4-GPU TP4 Sharded Indexer Cross-Rank Exactness & Parity
# ---------------------------------------------------------------------------


def _tp4_indexer_worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    _ = torch.zeros((1024, 1024), device=dev)
    torch.cuda.synchronize(dev)
    dist.init_process_group("gloo", rank=rank, world_size=world)

    kops = torch.ops.keel_deepseek_v41
    handle = int(kops.indexer_tp_create(rank, world, 8192))
    try:
        blob = kops.indexer_tp_export_blob(handle).cpu()
        blobs = [None] * world
        dist.all_gather_object(blobs, blob.numpy().tobytes())
        all_blobs = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8).contiguous()
        kops.indexer_tp_import_blobs(handle, all_blobs)
        dist.barrier()

        k_pool = _make_index_k_pool(4096, dev, seed=1650)
        ws = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=dev)

        def run_tp(inp, is_source: bool, min_partial: int, buckets: int):
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL"] = str(min_partial)
            os.environ["KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS"] = str(buckets)
            T = int(inp[0].shape[0])
            topk = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)
            cand = torch.full((T, CAND_BLOCKS), -1, dtype=torch.int32, device=dev) if is_source else None
            pos = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)
            cnt = torch.zeros((T,), dtype=torch.int32, device=dev)
            kops.indexer_full_scan_tp_sharded(
                handle,
                inp[0], inp[1], inp[2], k_pool, inp[3], inp[4], inp[5],
                topk, cand, ROWS_PER_PAGE, CAND_BLK_SIZE, inp[6], ws,
                pos, cnt, True, 4,
            )
            torch.cuda.synchronize(dev)
            return topk, cand, pos, cnt

        test_cases = [
            ("tp4_singletons", [(1, 2048)] * 1025, True),
            ("tp4_partial_fp32", [(n, 8192) for n in range(17, 32)], True),
            ("tp4_partial_fp16", [(n, 262144) for n in range(17, 32)], False),
            # Bit-exact FP32 on TP4 (<= 128K total -> <= 32K/rank!)
            ("tp4_16x140_32K", [(140, 32768)] * 16, True),
            ("tp4_14x250_32K", [(250, 32768)] * 14, True),
            ("tp4_32x30_64K", [(30, 65536)] * 32, True),
            ("tp4_mixed_128K", [(517, 130000), (250, 130000), (140, 130000), (30, 130000), (19, 130000)], True),
            (
                "tp4_mixed_prefix_2_64K",
                [(200, 2048), (250, 4096), (250, 16384), (140, 32768), (250, 65536)] * 4,
                True,
            ),
            # FP16 long-context on TP4 (512K > 128K -> recall >= 0.998 + exact cross-rank!)
            (
                "tp4_mixed_prefix_512K",
                [(200, 2048), (250, 16384), (140, 65536), (250, 524288)],
                False,
            ),
        ]

        for cname, specs, exact_fp32 in test_cases:
            inp = _make_indexer_inputs(specs, dev, pool_pages=4096, seed=1660 + len(specs))
            for is_source in (False, True):
                ref = run_tp(inp, is_source, min_partial=32, buckets=4)
                mp_rows = 1 if cname == "tp4_singletons" else 17
                got = run_tp(inp, is_source, min_partial=mp_rows, buckets=8)
                _assert_topk_match(
                    got[0], ref[0], got[2], ref[2], got[3], ref[3], got[1], ref[1],
                    exact=exact_fp32,
                    min_recall=0.998,
                    label=f"{cname} is_source={is_source}",
                )
                # Verify 100% bitwise cross-rank equality across all 4 ranks!
                got_cpu = got[0].cpu()
                gathered = [None] * world
                dist.all_gather_object(gathered, got_cpu)
                if rank == 0:
                    for r_i in range(1, world):
                        assert torch.equal(gathered[0], gathered[r_i]), (
                            f"{cname} is_source={is_source}: rank0 != rank{r_i} topk_indices!"
                        )
                if is_source:
                    cand_cpu = got[1].cpu()
                    g_c = [None] * world
                    dist.all_gather_object(g_c, cand_cpu)
                    if rank == 0:
                        for r_i in range(1, world):
                            assert torch.equal(g_c[0], g_c[r_i]), (
                                f"{cname}: rank0 != rank{r_i} candidate_blocks!"
                            )
                dist.barrier()
    finally:
        if hasattr(kops, "indexer_tp_close"):
            kops.indexer_tp_close(handle)
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_tp4_cross_rank_exact_parity() -> None:
    """4-GPU TP4 partial G=32 + mixed-prefix parity & cross-rank bitwise equality."""
    port = free_port()
    mp.spawn(_tp4_indexer_worker, args=(4, port), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 4. CPU Unit Tests (buckets, regimes, env toggles, VMM invalidation)
# ---------------------------------------------------------------------------


def test_stage2_bucket_and_regime_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", raising=False)
    assert stage2_cuda_graph_enabled() is True
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    assert stage2_cuda_graph_enabled() is False
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0")
    assert stage2_cuda_graph_max_t() == STAGE2_DEFAULT_MAX_T == 512

    assert select_stage2_bucket(0) is None
    assert select_stage2_bucket(1) == 32
    assert select_stage2_bucket(30) == 32
    assert select_stage2_bucket(140) == 140
    assert select_stage2_bucket(280) == 280
    assert select_stage2_bucket(420) == 420
    assert select_stage2_bucket(512) == 512
    assert select_stage2_bucket(513) is None

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", "2048")
    assert stage2_cuda_graph_max_t() == 2048
    assert select_stage2_bucket(1960) == 2048
    assert select_stage2_bucket(2049) is None

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH", "0")
    assert stage2_cuda_graph_enabled() is False

    cfg = SimpleNamespace(index_topk=512, max_position_embeddings=1048576)
    assert stage2_context_regime(cfg, 256, 8, 64) == (0, 512, 16)
    assert stage2_context_regime(cfg, 16384, 256, 64) == (1, 32768, 512)
    assert stage2_context_regime(cfg, 65536, 1024, 64) == (2, 131072, 2048)
    assert stage2_context_regime(cfg, 196608, 3072, 64, tp_size=8) == (
        3, 262144, 4096
    )
    assert stage2_context_regime(cfg, 262145, 4097, 64, tp_size=8)[2] > 4096
    reg3, rep3, cols3 = stage2_context_regime(cfg, 524288, 8192, 64)
    assert reg3 == 3 and rep3 >= 1048576 and cols3 >= 16385


def test_engine_vmm_invalidation_hooks_stage2_graphs() -> None:
    """Engine._has_captured_cuda_graphs & _invalidate_cuda_graphs cover Stage-2 graphs."""
    cleared = {"count": 0}

    class _DummyModel:
        def __init__(self) -> None:
            self._has = True
            self.mla_backend = None
            self.engram = None

        def has_stage2_cuda_graphs(self) -> bool:
            return self._has

        def clear_stage2_cuda_graphs(self) -> None:
            self._has = False
            cleared["count"] += 1

    eng = DeepSeekV41KeelEngine(config=_make_stage2_cfg(), dry_run=True, device="cpu")
    eng.model = _DummyModel()

    assert eng._has_captured_cuda_graphs() is True
    eng._invalidate_cuda_graphs()
    assert cleared["count"] == 1
    assert eng._has_captured_cuda_graphs() is False


# ---------------------------------------------------------------------------
# 5. 4-GPU TP4 Full 23-Layer Stage-2 + DraftSeed Parity & Rebind Test
# ---------------------------------------------------------------------------


def _make_stage2_cfg() -> DeepSeekV41Config:
    n_layers = 22
    raw = {
        "model_type": "deepseek_v4",
        "vocab_size": 4096,
        "hidden_size": 5120,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "compress_ratios": [0, 0] + [1] * 20,
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2, 6, 10, 14, 18],
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_source_layer_id": 2,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2304,
        "n_shared_experts": 1,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": True,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "n_mtp_layers": 3,
        "dspark_target_layer_ids": [2, 12, 22],
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
        "dspark_markov_rank": 256,
        "enable_confidence_head": False,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": None,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    return DeepSeekV41Config.from_dict(raw, page_tokens=64, max_spec_tokens=4)


def _tp4_stage2_cg_worker(rank: int, world: int, port: int) -> None:
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.keel.models.deepseek_v41.mhc import (
        MhcPingPongBuffers,
        has_native_mhc_final_collapse_tp_step_combine,
        has_native_mhc_junction_tp_step_combine,
        mhc_final_collapse,
    )
    from vllm.keel.models.deepseek_v41.model import (
        KeelDeepSeekV41DecoderLayer,
        KeelDeepSeekV41ForCausalLM,
    )
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
        PrefillStagePlan,
    )
    from vllm.keel.models.deepseek_v41.workspace import (
        KIND_INDEX_K,
        KIND_MLA_LATENT,
        DeepSeekV41Workspace,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
    from vllm.v1.worker.workspace import init_workspace_manager

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["VLLM_DISABLED_KERNELS"] = "MarlinMxfp8LinearKernel,HummingMxfp8LinearKernel"
    os.environ["VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD"] = "1"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    _ = torch.zeros((1024, 1024), device=dev)
    torch.cuda.synchronize(dev)

    cfg = _make_stage2_cfg()
    qcfg = DeepseekV4FP8Config.from_config(cfg.raw_text_config["quantization_config"])
    vcfg = VllmConfig(quant_config=qcfg, parallel_config=ParallelConfig(tensor_parallel_size=world))
    hf_cfg = SimpleNamespace(**cfg.raw_text_config)
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        quant_config=qcfg,
        quantization="deepseek_v4_fp8",
        hf_config=hf_cfg,
        architectures=["DeepseekV4ForCausalLM"],
        max_model_len=cfg.max_position_embeddings,
        enforce_eager=True,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        word_embeddings_untied_by_checkpoint=False,
        tie_word_embeddings=False,
        is_attention_free=False,
        use_mla=True,
        is_moe=True,
        is_deepseek_mla=True,
        is_hybrid=False,
        disable_cascade_attn=False,
    )
    vcfg.kernel_config.set_platform_defaults(vcfg)
    vcfg.kernel_config.ir_op_priority.set_default()

    ws = DeepSeekV41Workspace(cfg, max_seqs=64, max_batch_tokens=1024, device=dev)
    mla_pool = torch.zeros(
        (2048, ops.align_up(cfg.page_tokens * cfg.mla_bytes_per_token, 512)),
        dtype=torch.uint8,
        device=dev,
    )
    idx_pool = torch.zeros(
        (2048, ops.align_up(cfg.page_tokens * cfg.index_k_bytes_per_token, 512)),
        dtype=torch.uint8,
        device=dev,
    )
    g_kv = torch.Generator(device=dev).manual_seed(9100 + rank)
    mla_pool[:1024].random_(1, 60, generator=g_kv)
    idx_pool[:1024].random_(1, 60, generator=g_kv)
    idx_pool[:1024, cfg.page_tokens * 64 : cfg.page_tokens * 68] = 125
    ws.bind_mla_latent_pool([mla_pool])
    ws.bind_index_k_pool([idx_pool])

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vcfg):
            init_distributed_environment(
                world_size=world, rank=rank, distributed_init_method="env://", local_rank=rank
            )
            initialize_model_parallel(tensor_model_parallel_size=world)
            init_workspace_manager(dev)
            with torch.device(dev):
                model = KeelDeepSeekV41ForCausalLM(
                    cfg, vcfg, workspace=ws, enable_draft=True, enable_vision=False
                )
            model.eval()
            g_w = torch.Generator(device=dev).manual_seed(1680 + rank)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.dtype == torch.bfloat16:
                        p.fill_(1.0) if "norm" in name else p.normal_(0.0, 0.005, generator=g_w)
                    elif p.dtype == torch.float32:
                        if "scale" in name or "norm" in name:
                            p.fill_(0.05)
                        elif "attn_sink" in name:
                            p.fill_(0.0)
                        else:
                            p.normal_(0.0, 0.005, generator=g_w)
                    elif p.dtype == torch.float8_e4m3fn:
                        p.copy_((torch.randn(p.shape, device=dev, generator=g_w) * 0.02).to(torch.float8_e4m3fn))
                    elif p.dtype == torch.uint8:
                        p.fill_(122 if "scale" in name else 0x11)
                for name, b in model.named_buffers():
                    if b.dtype == torch.float32 and "scale" in name:
                        b.fill_(0.05)
            model.snapshot_small_t_fp8_weights()
            process_weights_after_loading(model, vcfg.model_config, dev)
            for lyr in list(model.layers) + list(model.draft.layers):
                se = getattr(getattr(lyr, "ffn", None), "shared_experts", None)
                if se is not None and hasattr(se, "prepare_small_t_scales"):
                    se.prepare_small_t_scales()

            kops = torch.ops.keel_deepseek_v41
            kops.mhc_prepare()
            mhc_handle = int(kops.mhc_comm_create(rank, world, 1024, True, True))
            for kind in (0, 1):
                while True:
                    blob = kops.mhc_comm_export_blob(mhc_handle, kind)
                    blobs = [None] * world
                    dist.all_gather_object(blobs, blob.numpy().tobytes())
                    packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
                    if int(kops.mhc_comm_import_blobs(mhc_handle, kind, packed)) == 0:
                        break
            dist.barrier()
            model.set_mhc_comm_handle(mhc_handle)

            builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
            cut_layer = 2

            def build_inputs(slots: list[int], qlens: list[int], prefixes: list[int], seed: int):
                g = torch.Generator(device=dev).manual_seed(seed)
                pts = {}
                for b, (s, ql, pref) in enumerate(zip(slots, qlens, prefixes)):
                    n_p = (pref + ql + cfg.page_tokens - 1) // cfg.page_tokens
                    base = (s * 19 + seed) % 512
                    pts[(s, KIND_MLA_LATENT)] = [(base + p) % 1024 for p in range(n_p)]
                    pts[(s, KIND_INDEX_K)] = [(base + 23 + p) % 1024 for p in range(n_p)]
                    ws.swa_late_valid_begin[s] = max(0, pref - 128)
                    ws.swa_late_valid_end[s] = pref
                    ws.swa_draft_valid_begin[s] = max(0, pref - 128)
                    ws.swa_draft_valid_end[s] = pref
                late_pos, late_meta = builder.build(
                    mode="prefill",
                    member_slots=slots,
                    member_positions=prefixes,
                    member_query_lens=qlens,
                    page_tables=pts,
                )
                T_late = sum(qlens)
                spans = [(s, pref, pref + ql) for s, ql, pref in zip(slots, qlens, prefixes)]
                min_wp = torch.tensor(
                    [max(pref, pref + ql - cfg.sliding_window) for ql, pref in zip(qlens, prefixes)],
                    dtype=torch.int32,
                    device=dev,
                )
                plan = PrefillStagePlan(
                    cut_layer=cut_layer,
                    late_row_indices=torch.arange(T_late, dtype=torch.int64, device=dev),
                    late_positions=late_pos,
                    late_step_meta=late_meta,
                    late_request_last_row={},
                    late_req_spans=spans,
                    draft_seed_late_indices=None,
                    draft_seed_positions=late_pos,
                    draft_seed_row_requests=late_meta.swa_metadata.row_requests,
                    draft_seed_req_slot_ids=late_meta.swa_metadata.req_slot_ids,
                    draft_seed_spans=spans,
                    draft_seed_matches_late=True,
                    draft_seed_min_write_pos=min_wp,
                )
                h_in = torch.randn((T_late, cfg.hidden_size), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
                res_in = torch.randn((T_late, 4, cfg.hidden_size), dtype=torch.bfloat16, device=dev, generator=g) * 0.1
                post_in = torch.softmax(torch.randn((T_late, 4), dtype=torch.float32, device=dev, generator=g), dim=-1)
                rmix_in = torch.softmax(torch.randn((T_late, 4, 4), dtype=torch.float32, device=dev, generator=g), dim=-1)
                pre_in = torch.softmax(torch.randn((T_late, 4), dtype=torch.float32, device=dev, generator=g), dim=-1)
                return h_in, res_in, post_in, rmix_in, pre_in, late_pos, late_meta, plan

            def run_eager(h_in, res_in, post_in, rmix_in, pre_in, late_pos, late_meta, plan):
                hidden_size = cfg.hidden_size
                T_late = int(res_in.shape[0])
                dspark_aux_buf = torch.empty((T_late, 3 * hidden_size), dtype=res_in.dtype, device=dev)
                model._prepare_trunk_mla_views(
                    late_meta, layer_start=cut_layer, layer_end=len(model.layers), layer_group_override="late"
                )
                pool = MhcPingPongBuffers(T_late, dev, hidden_size=hidden_size, hc_mult=4, dtype=res_in.dtype)
                can_jc = model._mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
                red_fin = model._mhc_comm_handle >= 0 and not getattr(model.layers[-1].ffn, "reduce_results", True)
                can_fc = red_fin and has_native_mhc_final_collapse_tp_step_combine()
                h_c, r_c, p_c, rm_c, pr_c = h_in, res_in, post_in, rmix_in, pre_in
                num_total = len(model.layers)
                try:
                    for idx in range(cut_layer, num_total):
                        slot = model._target_aux_slot.get(idx)
                        av = dspark_aux_buf[:, slot * hidden_size : (slot + 1) * hidden_size] if slot is not None else None
                        kw = {"mhc_ping_pong": pool, "split_mixes": True}
                        if av is not None:
                            kw["aux_out"] = av
                        if idx + 1 < num_total and can_jc and model.layers[idx + 1].mhc_comm_handle >= 0 and model.layers[idx + 1].mhc_reduce_attn_entry:
                            kw["allow_uncombined_ffn"] = True
                        elif idx + 1 == num_total and can_fc:
                            kw["allow_uncombined_ffn"] = True
                        cur_x = None if isinstance(h_c, tuple) else h_c
                        if isinstance(h_c, tuple):
                            kw["combine_inputs"] = h_c
                        h_c, r_c, p_c, rm_c, pr_c, _ = model.layers[idx](
                            cur_x, late_pos, late_meta,
                            pre_mix=pr_c, post_mix=p_c, res_mix=rm_c, residual=r_c,
                            capture_previous_aux=(av is not None), skip_long_kv_write=(idx == cut_layer),
                            **kw,
                        )
                finally:
                    model.mla_backend.clear_step_views()
                last_slot = model._target_aux_slot.get(cfg.num_hidden_layers)
                lav = dspark_aux_buf[:, last_slot * hidden_size : (last_slot + 1) * hidden_size]
                fc = h_c if isinstance(h_c, tuple) else None
                fx = None if fc is not None else h_c
                collapsed, _ = mhc_final_collapse(
                    fx, r_c, p_c, rm_c, pr_c,
                    capture_aux=True, aux_out=lav, reduce_results=red_fin,
                    mhc_comm_handle=model._mhc_comm_handle, combine_inputs=fc,
                )
                out = model.norm(collapsed)
                main_x = model.draft.combine_target_aux(dspark_aux_buf)
                model.draft.seed_context_kv_planar(
                    main_x, plan.draft_seed_positions, plan.draft_seed_req_slot_ids,
                    plan.draft_seed_row_requests, req_min_write_pos=plan.draft_seed_min_write_pos,
                )
                lswa = late_meta.swa_metadata
                ws.advance_swa_ranges_batch(
                    lswa.req_slot_ids, lswa.committed_tokens, lswa.seq_lens,
                    groups=("draft",), device_req_count=lswa.device_requests,
                )
                return out, dspark_aux_buf

            def run_cg(h_in, res_in, post_in, rmix_in, pre_in, late_pos, late_meta, plan):
                return model._stage2_graph_runner.try_run(
                    hidden_states=h_in, residual=res_in, post_mix=post_in, res_mix=rmix_in, pre_mix=pre_in,
                    late_positions=late_pos, late_meta=late_meta, plan=plan, cut_layer=cut_layer,
                    capture_dspark_aux=True, apply_final_norm=True, use_split_mixes=True,
                    use_mhc_cut_boundary=True, late_image_mask=None, engram_enabled=False,
                    engram_set=frozenset(), target_aux_slot=model._target_aux_slot,
                    decoder_layer_cls=KeelDeepSeekV41DecoderLayer,
                )

            with torch.inference_mode():
                # Test 1: Exact bucket (1x140 -> 140), ctx_regime=1 (32K)
                # Test 2: Padded bucket (1x100 -> 128), ctx_regime=1, check inactive slot untouched!
                # Test 3: Multi-replay into SAME bucket (128) with different slots/positions/pages!
                # Test 4: Short-context bypass regime (ctx_regime=0, prefix=128, 2x60 -> 128)
                test_configs = [
                    ("exact_140_r1", [0], [140], [32768], 101),
                    ("pad_100_r1_pass1", [1], [100], [32768], 102),
                    ("pad_100_r1_pass2", [5, 7], [48, 52], [16384, 24576], 103),
                    ("short_ctx_r0", [2, 3], [60, 60], [128, 192], 104),
                ]
                for label, slots, qlens, prefs, sd in test_configs:
                    inactive_slot = 60
                    for r in ws.swa_rings:
                        r.zero_()
                        r[inactive_slot].fill_(0x5A)
                    inp_e = build_inputs(slots, qlens, prefs, sd)
                    out_e, aux_e = run_eager(*inp_e)
                    torch.cuda.synchronize(dev)
                    swa_e_l2 = [ws.swa_rings[2][s].clone() for s in slots]
                    swa_e_d0 = [ws.swa_rings[cfg.num_hidden_layers][s].clone() for s in slots]
                    dve_e = [int(ws.swa_draft_valid_end[s].item()) for s in slots]

                    for r in ws.swa_rings:
                        r.zero_()
                        r[inactive_slot].fill_(0x5A)
                    inp_g = build_inputs(slots, qlens, prefs, sd)
                    res_g = run_cg(*inp_g)
                    assert res_g is not None, f"{label}: Stage-2 CG unexpectedly returned None"
                    out_g, aux_g = res_g
                    torch.cuda.synchronize(dev)

                    is_exact_bucket = (sum(qlens) == select_stage2_bucket(sum(qlens)))
                    cos_out = float(
                        torch.nn.functional.cosine_similarity(
                            out_e.float().flatten(), out_g.float().flatten(), dim=0
                        ).item()
                    )
                    cos_aux = float(
                        torch.nn.functional.cosine_similarity(
                            aux_e.float().flatten(), aux_g.float().flatten(), dim=0
                        ).item()
                    )
                    out_diff = float((out_e.float() - out_g.float()).abs().max().item())
                    if is_exact_bucket:
                        assert torch.equal(out_e, out_g), f"{label}: exact bucket out mismatch {out_diff}"
                        assert torch.equal(aux_e, aux_g), f"{label}: exact bucket aux mismatch"
                    else:
                        assert cos_out >= 0.9999 and out_diff <= 2e-2, (
                            f"{label}: padded bucket out parity fail cos={cos_out} max_diff={out_diff}"
                        )
                        assert cos_aux >= 0.9999, f"{label}: padded bucket aux parity fail cos={cos_aux}"
                    for i, s in enumerate(slots):
                        if is_exact_bucket:
                            assert torch.equal(swa_e_l2[i], ws.swa_rings[2][s]), f"{label}: L2 SWA mismatch slot {s}"
                            assert torch.equal(swa_e_d0[i], ws.swa_rings[cfg.num_hidden_layers][s]), f"{label}: Draft SWA mismatch slot {s}"
                        assert int(ws.swa_draft_valid_end[s].item()) == dve_e[i], f"{label}: draft valid_end mismatch"
                    # Inactive slot must be 100% untouched!
                    assert bool((ws.swa_rings[2][inactive_slot] == 0x5A).all().item()), f"{label}: inactive slot mutated!"
                    assert bool((ws.swa_rings[cfg.num_hidden_layers][inactive_slot] == 0x5A).all().item())

                # Test 5: T_late > 512 falls back cleanly to eager (returns None)
                inp_big = build_inputs([0, 1, 2, 3, 4], [120] * 5, [32768] * 5, 200)
                assert run_cg(*inp_big) is None, "T_late=600 > 512 must fall back cleanly to eager"

                # Test 6: VMM KV-pool rebind invalidation & re-capture
                assert model.has_stage2_cuda_graphs()
                cap_before = model._stage2_graph_runner.capture_count
                new_mla_pool = mla_pool.clone()
                ws.bind_mla_latent_pool([new_mla_pool])
                inp_rb = build_inputs([0], [140], [32768], 300)
                res_rb = run_cg(*inp_rb)
                assert res_rb is not None
                assert model._stage2_graph_runner.capture_count == cap_before + 1
                model.clear_stage2_cuda_graphs()
                assert not model.has_stage2_cuda_graphs()
    finally:
        torch.set_default_dtype(old_dtype)
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_stage2_cuda_graph_tp4_parity_and_rebind() -> None:
    """4-GPU TP4 Stage-2 + DraftSeed CUDA Graph bit-exact parity, multi-replay, and VMM rebind."""
    port = free_port()
    mp.spawn(_tp4_stage2_cg_worker, args=(4, port), nprocs=4, join=True)
