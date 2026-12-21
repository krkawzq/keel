# SPDX-License-Identifier: Apache-2.0
"""Candidate selection, projection and multi-rank parity."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops as keel_ops

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for SM90a tests"
    ),
]


def _make_cos_sin(max_pos: int = 4096, device: str = "cuda") -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64.0))
    t = torch.arange(max_pos, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _exact_topk_ref(
    entries_u32: torch.Tensor, counts: torch.Tensor, keep: int
) -> torch.Tensor:
    """Bit-exact CPU reference over gathered [tp, T, stride, 2] uint32 (score_bits, pos)."""
    tp, T, _, _ = entries_u32.shape
    out = torch.full((T, keep), -1, dtype=torch.int32)
    e_cpu = entries_u32.cpu()
    c_cpu = counts.cpu()
    for row in range(T):
        c0 = int(c_cpu[0, row].item())
        if (c0 & 0x80000000) != 0:
            n_vis = min(c0 & 0x7FFFFFFF, keep)
            out[row, :n_vis] = torch.arange(n_vis, dtype=torch.int32)
            continue
        scores_list = []
        pos_list = []
        for r in range(tp):
            c = int(c_cpu[r, row].item())
            if c > 0:
                scores_list.append(e_cpu[r, row, :c, 0].view(torch.float32))
                pos_list.append(e_cpu[r, row, :c, 1].to(torch.int64))
        if not scores_list:
            continue
        scores = torch.cat(scores_list)
        pos = torch.cat(pos_list)
        # Canonical total order: higher score first, then smaller position first.
        # Convert float32 to order_key matching C++ select::order_key.
        bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neg_zero = bits == 0x80000000
        bits = torch.where(neg_zero, torch.zeros_like(bits), bits)
        sign = (bits & 0x80000000) != 0
        okey = torch.where(sign, (~bits) & 0xFFFFFFFF, bits | 0x80000000)
        # Sort by (-okey, pos) -> lexicographic key
        pairs = list(zip((-okey).tolist(), pos.tolist()))
        pairs.sort()
        kept = min(len(pairs), keep)
        chosen = sorted(p for _, p in pairs[:kept])
        out[row, :kept] = torch.tensor(chosen, dtype=torch.int32)
    return out


# =============================================================================
# 1. Adversarial Distribution Exactness for 1024-Bin Register & SMEM Selectors
# =============================================================================


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "dist_mode",
    [
        "uniform",
        "relu_sparse_85",
        "relu_sparse_99",
        "mixed_sign_zero_tie",
        "all_zeros",
        "log_outliers",
        "heavy_ties",
        "pin_plus_inf",
    ],
)
@pytest.mark.parametrize("is_source", [False, True])
def test_select_fast_adversarial_bit_exact(
    tp_size: int, dist_mode: str, is_source: bool
) -> None:
    """Verify bit-exact parity of select_fast256_reg_t (<=8192) and select_fast256_smem_t
    (TP8 blk=16384) across all adversarial score distributions."""
    torch.manual_seed(7000 + tp_size * 100 + int(is_source))
    op = torch.ops.keel_deepseek_v41
    T = 5
    pos_stride = 512
    blk_stride = 2048

    def _gen_scores(shape: tuple[int, ...], allow_inf: bool) -> torch.Tensor:
        if dist_mode == "uniform":
            return torch.rand(shape, dtype=torch.float32, device="cuda") * 10.0 - 2.0
        if dist_mode == "relu_sparse_85":
            s = torch.rand(shape, dtype=torch.float32, device="cuda") * 5.0
            s[torch.rand(shape, device="cuda") < 0.85] = 0.0
            return s
        if dist_mode == "relu_sparse_99":
            s = torch.rand(shape, dtype=torch.float32, device="cuda") * 5.0
            s[torch.rand(shape, device="cuda") < 0.99] = 0.0
            return s
        if dist_mode == "mixed_sign_zero_tie":
            s = torch.randn(shape, dtype=torch.float32, device="cuda") * 0.5
            s[torch.rand(shape, device="cuda") < 0.88] = 0.0
            return s
        if dist_mode == "all_zeros":
            return torch.zeros(shape, dtype=torch.float32, device="cuda")
        if dist_mode == "log_outliers":
            exp = torch.empty(shape, dtype=torch.float32, device="cuda").uniform_(-20.0, 20.0)
            return torch.pow(2.0, exp)
        if dist_mode == "heavy_ties":
            vals = torch.tensor([-1.0, 0.0, 0.25, 0.25, 0.25, 1.5], device="cuda")
            idx = torch.randint(0, len(vals), shape, device="cuda")
            return vals[idx]
        if dist_mode == "pin_plus_inf":
            s = torch.rand(shape, dtype=torch.float32, device="cuda") * 2.0
            s[torch.rand(shape, device="cuda") < 0.85] = 0.0
            if allow_inf:
                s[tp_size - 1, :, -1] = float("inf")
                s[0, :, 0] = float("inf")
            return s
        raise ValueError(dist_mode)

    pos_scores = _gen_scores((tp_size, T, pos_stride), allow_inf=False)
    pos_ids = (
        torch.arange(tp_size * pos_stride, dtype=torch.int32, device="cuda")
        .view(tp_size, 1, pos_stride)
        .expand(tp_size, T, pos_stride)
        .contiguous()
    )
    # Shuffle positions within each rank so ascending tie-break is non-trivial.
    perm = torch.randperm(pos_stride, device="cuda")
    pos_ids = pos_ids[:, :, perm].contiguous()
    pos_entries = (
        torch.stack([pos_scores.view(torch.int32), pos_ids], dim=-1)
        .view(torch.int64)
        .reshape(tp_size, T, pos_stride)
        .contiguous()
    )
    pos_counts = torch.full((tp_size, T), pos_stride, dtype=torch.int32, device="cuda")

    blk_entries = None
    blk_counts = None
    cand_out = None
    blk_ref = None
    if is_source:
        blk_scores = _gen_scores((tp_size, T, blk_stride), allow_inf=True)
        blk_ids = (
            torch.arange(tp_size * blk_stride, dtype=torch.int32, device="cuda")
            .view(tp_size, 1, blk_stride)
            .expand(tp_size, T, blk_stride)
            .contiguous()
        )
        bperm = torch.randperm(blk_stride, device="cuda")
        blk_ids = blk_ids[:, :, bperm].contiguous()
        blk_entries = (
            torch.stack([blk_scores.view(torch.int32), blk_ids], dim=-1)
            .view(torch.int64)
            .reshape(tp_size, T, blk_stride)
            .contiguous()
        )
        blk_counts = torch.full((tp_size, T), blk_stride, dtype=torch.int32, device="cuda")
        cand_out = torch.empty((T, blk_stride), dtype=torch.int32, device="cuda")
        blk_ref = _exact_topk_ref(
            blk_entries.view(torch.uint32).reshape(tp_size, T, blk_stride, 2),
            blk_counts,
            blk_stride,
        )

    topk_out = torch.empty((T, pos_stride), dtype=torch.int32, device="cuda")
    packed_pos = torch.empty((T, pos_stride), dtype=torch.int32, device="cuda")
    packed_cnt = torch.empty((T,), dtype=torch.int32, device="cuda")

    op.indexer_merge_gathered_entries(
        pos_entries,
        pos_counts,
        blk_entries,
        blk_counts,
        topk_out,
        cand_out,
        packed_pos,
        packed_cnt,
    )
    torch.cuda.synchronize()

    pos_ref = _exact_topk_ref(
        pos_entries.view(torch.uint32).reshape(tp_size, T, pos_stride, 2),
        pos_counts,
        pos_stride,
    )
    assert torch.equal(topk_out.cpu(), pos_ref), (
        f"pos mismatch TP{tp_size} {dist_mode} src={is_source}"
    )
    assert torch.equal(packed_pos.cpu(), pos_ref)
    assert torch.all(packed_cnt.cpu() == pos_stride)
    if is_source:
        assert cand_out is not None and blk_ref is not None
        assert torch.equal(cand_out.cpu(), blk_ref), (
            f"blk mismatch TP{tp_size} {dist_mode}"
        )


# =============================================================================
# 2. Zero-Cluster Indexer Projections & Fused Dual Projection Accuracy
# =============================================================================


@pytest.mark.parametrize("T", [1, 2, 5, 8, 9, 16, 32, 64])
def test_zero_cluster_weights_proj_and_compressor(T: int) -> None:
    torch.manual_seed(7100 + T)
    op = torch.ops.keel_deepseek_v41
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.2
    w_wp = torch.randn(32, 5120, dtype=torch.bfloat16, device="cuda") * 0.1

    wp_got = op.indexer_bf16_linear_small_t(x, w_wp, False)
    wp_ref = F.linear(x.float(), w_wp.float()).to(torch.bfloat16)
    rel_wp = (wp_got.float() - wp_ref.float()).norm() / (wp_ref.float().norm() + 1e-6)
    assert rel_wp < 0.008, f"weights_proj mismatch T={T}: rel={rel_wp:.6f}"

    if T <= 32:
        w_c1 = torch.randn(512, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
        c1_got = op.indexer_bf16_linear_small_t(x, w_c1, True)
        c1_ref = F.linear(x.float(), w_c1.float())
        assert c1_got.dtype == torch.float32
        assert (c1_got - c1_ref).abs().max().item() < 1e-3

        wp_d1, c1_d = op.indexer_bf16_linear_dual_small_t(x, w_wp, w_c1, False, True)
        assert wp_d1.dtype == torch.bfloat16 and c1_d.dtype == torch.float32
        assert (wp_d1.float() - wp_ref.float()).norm() / (wp_ref.float().norm() + 1e-6) < 0.008
        assert (c1_d - c1_ref).abs().max().item() < 1e-3

    if T <= 16:
        w_c2 = torch.randn(1024, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
        c2_got = op.indexer_bf16_linear_small_t(x, w_c2, True)
        c2_ref = F.linear(x.float(), w_c2.float())
        assert c2_got.dtype == torch.float32
        assert (c2_got - c2_ref).abs().max().item() < 1e-3

        for fp0, fp1 in [(False, True), (False, False), (True, True), (True, False)]:
            o0, o1 = op.indexer_bf16_linear_dual_small_t(x, w_wp, w_c2, fp0, fp1)
            assert o0.dtype == (torch.float32 if fp0 else torch.bfloat16)
            assert o1.dtype == (torch.float32 if fp1 else torch.bfloat16)
            e0 = (o0.float() - F.linear(x.float(), w_wp.float())).norm() / (wp_ref.float().norm() + 1e-6)
            e1 = (o1.float() - c2_ref).norm() / (c2_ref.norm() + 1e-6)
            assert e0 < 0.008 and e1 < 0.008


@pytest.mark.parametrize("T", [1, 2, 5, 8, 9, 16])
def test_zero_cluster_wqb_rope_mxfp4_quant(T: int) -> None:
    torch.manual_seed(7200 + T)
    op = torch.ops.keel_deepseek_v41
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.25
    w_wqb = torch.randn(4096, 1280, dtype=torch.bfloat16, device="cuda") * 0.1
    wts = torch.randn(T, 32, dtype=torch.bfloat16, device="cuda") * 0.2
    pos = torch.arange(120, 120 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(1024)
    softmax_scale = 128.0**-0.5
    head_scale = 32.0**-0.5

    q_p, q_s, w_o = op.indexer_wq_b_rope_mxfp4_quant(
        qr, w_wqb, None, pos, cos_sin, wts, softmax_scale, head_scale
    )
    q_bf16 = F.linear(qr.float(), w_wqb.float()).to(torch.bfloat16).view(T, 32, 128)
    q_p_ref, q_s_ref, w_o_ref = keel_ops.indexer_q_rope_mxfp4_quant(
        pos, q_bf16, cos_sin, wts, softmax_scale=softmax_scale, head_scale=head_scale
    )
    assert torch.allclose(w_o, w_o_ref, atol=1e-5, rtol=1e-5)
    assert (q_s == q_s_ref).float().mean().item() > 0.99
    assert (q_p == q_p_ref).float().mean().item() > 0.98


@pytest.mark.slow
def test_single_gpu_proj_cudagraph_50_replay_determinism() -> None:
    torch.manual_seed(7300)
    op = torch.ops.keel_deepseek_v41
    T = 5
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device="cuda") * 0.2
    w_wp = torch.randn(32, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    w_c1 = torch.randn(512, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    w_c2 = torch.randn(1024, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
    qr = torch.randn(T, 1280, dtype=torch.bfloat16, device="cuda") * 0.2
    w_wqb = torch.randn(4096, 1280, dtype=torch.bfloat16, device="cuda") * 0.1
    pos = torch.arange(50, 50 + T, dtype=torch.int64, device="cuda")
    cos_sin = _make_cos_sin(512)

    def run_all():
        wp = op.indexer_bf16_linear_small_t(x, w_wp, False)
        wp1, c1 = op.indexer_bf16_linear_dual_small_t(x, w_wp, w_c1, False, True)
        wp2, c2 = op.indexer_bf16_linear_dual_small_t(x, w_wp, w_c2, False, True)
        qp, qs, wo = op.indexer_wq_b_rope_mxfp4_quant(
            qr, w_wqb, None, pos, cos_sin, wp2, 128.0**-0.5, 32.0**-0.5
        )
        return wp, wp1, c1, wp2, c2, qp, qs, wo

    ref = run_all()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = run_all()
    torch.cuda.synchronize()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    for i, (got, expected) in enumerate(zip(outs, ref)):
        assert torch.equal(got, expected), f"Proj CUDA Graph mismatch on output {i}"


# =============================================================================
# 3. Live NVLink TP4 & TP8 Parallel Layer 20 (pos || blk) + Fused Exchange
#    Bit-Exact TP1 Parity (128K B=1/8/32 + 512K B=1) & 50-Replay CUDA Graph!
# =============================================================================


def _nvlink_worker(rank: int, tp_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41

    handle = int(op.indexer_tp_create(rank, tp_size, 256))
    blob = op.indexer_tp_export_blob(handle).to(device=f"cuda:{rank}")
    gathered = [torch.empty_like(blob) for _ in range(tp_size)]
    dist.all_gather(gathered, blob)
    op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

    try:
        rows_per_page = 64
        ws = torch.empty(128 << 20, dtype=torch.uint8, device=f"cuda:{rank}")
        cases = [
            (131072, 5, "relu_sparse_85"),
            (131072, 5, "relu_sparse_99"),
            (131072, 5, "all_zeros"),
            (131072, 5, "random"),
            (131072, 40, "relu_sparse_85"),
            (131072, 160, "relu_sparse_85"),
            (524288, 5, "relu_sparse_85"),
        ]
        for ctx, T, mode in cases:
            torch.manual_seed(7500 + ctx + T)
            num_pages = ctx // rows_per_page
            q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=f"cuda:{rank}")
            q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=f"cuda:{rank}")
            k_cache = torch.randint(0, 256, (num_pages, rows_per_page, 68), dtype=torch.uint8, device=f"cuda:{rank}")
            if mode == "relu_sparse_85":
                weights = torch.randn(T, 32, dtype=torch.float32, device=f"cuda:{rank}") * 0.05
                k_cache[torch.rand(num_pages, rows_per_page, device=f"cuda:{rank}") < 0.85, :64] = 0
            elif mode == "relu_sparse_99":
                weights = torch.randn(T, 32, dtype=torch.float32, device=f"cuda:{rank}") * 0.05
                k_cache[torch.rand(num_pages, rows_per_page, device=f"cuda:{rank}") < 0.99, :64] = 0
            elif mode == "all_zeros":
                weights = torch.randn(T, 32, dtype=torch.float32, device=f"cuda:{rank}") * 0.05
                k_cache[:, :, :64] = 0
            else:
                weights = torch.randn(T, 32, dtype=torch.float32, device=f"cuda:{rank}") * 0.05

            page_table = torch.arange(num_pages, dtype=torch.int32, device=f"cuda:{rank}").unsqueeze(0)
            row_reqs = torch.zeros(T, dtype=torch.int32, device=f"cuda:{rank}")
            limits = torch.tensor([ctx - T + 1 + i for i in range(T)], dtype=torch.int32, device=f"cuda:{rank}")

            for is_source in (False, True):
                topk_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cand_ref = torch.empty((T, 2048), dtype=torch.int32, device=f"cuda:{rank}") if is_source else None
                pos_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cnt_ref = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                op.indexer_full_scan(
                    q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                    topk_ref, cand_ref, rows_per_page, 8, ctx, ws, pos_ref, cnt_ref,
                )

                topk_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cand_tp = torch.empty((T, 2048), dtype=torch.int32, device=f"cuda:{rank}") if is_source else None
                pos_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                cnt_tp = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                dist.barrier()
                op.indexer_full_scan_tp_sharded(
                    handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                    topk_tp, cand_tp, rows_per_page, 8, ctx, ws, pos_tp, cnt_tp,
                )
                torch.cuda.synchronize()
                assert torch.equal(topk_tp, topk_ref), (
                    f"TP{tp_size} FS topk mismatch ctx={ctx} T={T} {mode} src={is_source}"
                )
                assert torch.equal(pos_tp, pos_ref) and torch.equal(cnt_tp, cnt_ref)

                if is_source:
                    assert cand_tp is not None and cand_ref is not None
                    assert torch.equal(cand_tp, cand_ref), (
                        f"TP{tp_size} L20 cand mismatch ctx={ctx} T={T} {mode}"
                    )

                    res_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rpos_ref = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rcnt_ref = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                    op.indexer_c1_rescore(
                        q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                        cand_tp, res_ref, rows_per_page, 8, ws, rpos_ref, rcnt_ref,
                    )
                    res_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rpos_tp = torch.empty((T, 512), dtype=torch.int32, device=f"cuda:{rank}")
                    rcnt_tp = torch.empty((T,), dtype=torch.int32, device=f"cuda:{rank}")
                    dist.barrier()
                    op.indexer_c1_rescore_tp_sharded(
                        handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                        cand_tp, res_tp, rows_per_page, 8, ws, rpos_tp, rcnt_tp,
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(res_tp, res_ref), (
                        f"TP{tp_size} Rescore mismatch ctx={ctx} T={T} {mode}"
                    )
                    assert torch.equal(rpos_tp, rpos_ref) and torch.equal(rcnt_tp, rcnt_ref)

                    # 50-replay CUDA Graph determinism on 128K B=1 (T=5) relu_sparse_85!
                    if ctx == 131072 and T == 5 and mode == "relu_sparse_85":
                        dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            op.indexer_full_scan_tp_sharded(
                                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                                topk_tp, cand_tp, rows_per_page, 8, ctx, ws, pos_tp, cnt_tp,
                            )
                            op.indexer_c1_rescore_tp_sharded(
                                handle, q_quant, q_scale, weights, k_cache, page_table, row_reqs, limits,
                                cand_tp, res_tp, rows_per_page, 8, ws, rpos_tp, rcnt_tp,
                            )
                        torch.cuda.synchronize()
                        dist.barrier()
                        for _ in range(50):
                            g.replay()
                        torch.cuda.synchronize()
                        assert torch.equal(topk_tp, topk_ref)
                        assert torch.equal(cand_tp, cand_ref)
                        assert torch.equal(res_tp, res_ref)
    finally:
        dist.barrier()
        op.indexer_tp_close(handle)
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize("tp_size", [4, 8])
def test_live_nvlink_tp_parity_128k_512k_and_50replay_cudagraph(tp_size: int) -> None:
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"Requires {tp_size} GPUs, found {torch.cuda.device_count()}")
    port = free_port()
    mp.spawn(_nvlink_worker, args=(tp_size, port), nprocs=tp_size, join=True)
