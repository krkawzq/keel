# SPDX-License-Identifier: Apache-2.0
"""Indexer sort order, edge shapes and replay determinism."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.frontier import _tiny_cfg

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41.attention import KeelDeepSeekV41Attention
from vllm.keel.models.deepseek_v41.graph_buffers import StaticGraphStepBuffers
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for SM90a tests"
    ),
]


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
        bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        bits = torch.where(bits == 0x80000000, torch.zeros_like(bits), bits)
        sign = (bits & 0x80000000) != 0
        okey = torch.where(sign, (~bits) & 0xFFFFFFFF, bits | 0x80000000)
        pairs = list(zip((-okey).tolist(), pos.tolist()))
        pairs.sort()
        kept = min(len(pairs), keep)
        chosen = sorted(p for _, p in pairs[:kept])
        out[row, :kept] = torch.tensor(chosen, dtype=torch.int32)
    return out


# =============================================================================
# 1. Adversarial, Odd-Count, Partial-Fill & Bypass Tests for Primitives
# =============================================================================


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "shape_mode",
    [
        "full_uniform",
        "odd_last_rank",
        "partial_le_keep",
        "empty_ranks",
        "zero_total",
        "bypass_flag",
    ],
)
@pytest.mark.parametrize("is_source", [False, True])
def test_rkey16_and_fast_sort_edge_shapes(
    tp_size: int, shape_mode: str, is_source: bool
) -> None:
    """Verify bit-exact parity of select_fast256_rkey_smem_pos_t<1024, 16>,
    find_bin_1024_cta, fast_sort_512_4warp, and fast_sort_2048_16warp on
    odd-tail, partial, empty, zero-total, and bypass inputs."""
    torch.manual_seed(8000 + tp_size * 100 + int(is_source))
    op = torch.ops.keel_deepseek_v41
    T = 5
    pos_stride = 512
    blk_stride = 2048

    def _build(stride: int, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.randn((tp_size, T, stride), dtype=torch.float32, device="cuda")
        # 85% ReLU sparsity + mixed sign + occasional +inf pinning
        mask = torch.rand_like(scores) < 0.85
        scores = torch.where(mask, torch.zeros_like(scores), scores)
        if is_source and stride == blk_stride:
            scores[tp_size - 1, :, -1] = float("inf")
        positions = (
            torch.arange(tp_size * stride, dtype=torch.int32, device="cuda")
            .view(tp_size, 1, stride)
            .expand(tp_size, T, stride)
            .contiguous()
        )
        entries = torch.stack(
            [scores.view(torch.int32), positions], dim=-1
        ).contiguous()
        counts = torch.full((tp_size, T), stride, dtype=torch.int32, device="cuda")
        if shape_mode == "odd_last_rank":
            for row in range(T):
                counts[tp_size - 1, row] = stride - 1 - (row % 3)
        elif shape_mode == "partial_le_keep":
            counts.zero_()
            per = max(1, (keep - 7) // tp_size)
            counts.fill_(per)
            counts[tp_size - 1, :] = max(0, per - 3)
        elif shape_mode == "empty_ranks":
            counts.zero_()
            counts[0, :] = stride - 1
            counts[tp_size - 1, :] = stride // 2 + 1
        elif shape_mode == "zero_total":
            counts.zero_()
        elif shape_mode == "bypass_flag":
            counts.zero_()
            for row in range(T):
                n_vis = min(keep, 17 + row * 19)
                counts[0, row] = int(0x80000000 | n_vis) - (1 << 32)
        return entries, counts

    pos_e, pos_c = _build(pos_stride, 512)
    blk_e, blk_c = (_build(blk_stride, 2048) if is_source else (None, None))

    tk_out = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    cd_out = torch.empty((T, 2048), dtype=torch.int32, device="cuda") if is_source else None
    po_out = torch.empty((T, 512), dtype=torch.int32, device="cuda")
    co_out = torch.empty((T,), dtype=torch.int32, device="cuda")

    op.indexer_merge_gathered_entries(
        pos_e.view(torch.int64).squeeze(-1).contiguous(),
        pos_c,
        (blk_e.view(torch.int64).squeeze(-1).contiguous() if blk_e is not None else None),
        blk_c,
        tk_out,
        cd_out,
        po_out,
        co_out,
    )
    torch.cuda.synchronize()

    ref_pos = _exact_topk_ref(pos_e, pos_c, 512)
    assert torch.equal(tk_out.cpu(), ref_pos), f"pos mismatch ({shape_mode}, tp={tp_size})"
    # Verify packed positions & counts
    for row in range(T):
        valid_cnt = int((ref_pos[row] >= 0).sum().item())
        assert int(co_out[row].item()) == valid_cnt
        if valid_cnt > 0:
            assert torch.equal(po_out[row, :valid_cnt].cpu(), ref_pos[row, :valid_cnt])

    if is_source:
        assert blk_e is not None and blk_c is not None and cd_out is not None
        ref_blk = _exact_topk_ref(blk_e, blk_c, 2048)
        assert torch.equal(cd_out.cpu(), ref_blk), f"blk mismatch ({shape_mode}, tp={tp_size})"


# =============================================================================
# 2. Live Multi-GPU NVLink TP4 & TP8 Parity Across Contexts & Batch Sizes
# =============================================================================


def _tp_parity_worker(rank: int, tp_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41
    dev = f"cuda:{rank}"

    handle = int(op.indexer_tp_create(rank, tp_size, 640))
    blob = op.indexer_tp_export_blob(handle).to(dev)
    gathered = [torch.empty_like(blob) for _ in range(tp_size)]
    dist.all_gather(gathered, blob)
    op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

    ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    rows_per_page = 64

    def _make_inputs(vis: int, T: int, seed: int, real_scales: bool = True):
        torch.manual_seed(seed)
        num_pages = max(1, (vis + rows_per_page - 1) // rows_per_page)
        q_quant = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev)
        q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        k_cache = torch.randint(0, 256, (num_pages, rows_per_page, 68), dtype=torch.uint8, device=dev)
        if real_scales:
            k_cache[..., 64:68] = torch.randint(120, 134, (num_pages, rows_per_page, 4), dtype=torch.uint8, device=dev)
        k_cache[torch.rand(num_pages, rows_per_page, device=dev) < 0.85, :64] = 0
        weights = torch.randn(T, 32, dtype=torch.float32, device=dev) * 0.05
        pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        rr = torch.zeros(T, dtype=torch.int32, device=dev)
        # Odd/staggered causal limits like real MTP verify (tests odd tail & contiguous_packed!)
        lim = torch.tensor(
            [max(1, vis - (T - 1 - i) % max(1, min(vis, 7))) for i in range(T)],
            dtype=torch.int32,
            device=dev,
        )
        return q_quant, q_scale, weights, k_cache, pt, rr, lim

    # A. Context sweep (including short ctx=256 where ranks 1..tp-1 have 0 tokens,
    #    4K/16K/32K hitting tma4wg_stream_r1_tp_fused_kernel, 128K, and 512K!)
    cases = [
        (256, 5, True),
        (4096, 5, True),
        (16384, 5, True),
        (32768, 5, True),
        (131072, 1, True),
        (131072, 5, True),
        (131072, 5, False),  # extreme random UE8M0 [0..255] scales (+inf ties!)
        (131072, 8, True),
        (131072, 40, True),
        (131072, 160, True),
        (131072, 320, True),
        (131072, 640, True),
        (524288, 5, True),
    ]

    for idx, (ctx, T, real_scales) in enumerate(cases):
        # 1. C2 Full-Scan (vis = ctx // 2, or ctx if small)
        c2_vis = max(256, ctx // 2)
        q_q, q_s, w, kc, pt, rr, lim = _make_inputs(c2_vis, T, 8100 + idx * 17, real_scales)
        tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
        po_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co_tp = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_full_scan_tp_sharded(
            handle, q_q, q_s, w, kc, pt, rr, lim, tk_tp, None,
            rows_per_page, 8, c2_vis, ws, po_tp, co_tp,
        )
        tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
        po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_full_scan(
            q_q, q_s, w, kc, pt, rr, lim, tk_ref, None,
            rows_per_page, 8, c2_vis, ws, po_ref, co_ref,
        )
        torch.cuda.synchronize()
        assert torch.equal(tk_tp, tk_ref), f"TP{tp_size} rank{rank} C2 topk mismatch ctx={ctx} T={T}"
        assert torch.equal(co_tp, co_ref), f"TP{tp_size} rank{rank} C2 counts mismatch ctx={ctx} T={T}"
        for r_i in range(min(T, 8)):
            vc = int(co_ref[r_i].item())
            if vc > 0:
                assert torch.equal(po_tp[r_i, :vc], po_ref[r_i, :vc])

        # 2. Layer 20 C1 Source + C1 Rescore
        q_q, q_s, w, kc, pt, rr, lim = _make_inputs(ctx, T, 8500 + idx * 17, real_scales)
        tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd_tp = torch.empty((T, 2048), dtype=torch.int32, device=dev)
        po_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co_tp = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_full_scan_tp_sharded(
            handle, q_q, q_s, w, kc, pt, rr, lim, tk_tp, cd_tp,
            rows_per_page, 8, ctx, ws, po_tp, co_tp,
        )
        tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd_ref = torch.empty((T, 2048), dtype=torch.int32, device=dev)
        op.indexer_full_scan(
            q_q, q_s, w, kc, pt, rr, lim, tk_ref, cd_ref,
            rows_per_page, 8, ctx, ws, None, None,
        )
        torch.cuda.synchronize()
        assert torch.equal(tk_tp, tk_ref), f"TP{tp_size} rank{rank} L20 topk mismatch ctx={ctx} T={T}"
        assert torch.equal(cd_tp, cd_ref), f"TP{tp_size} rank{rank} L20 blk mismatch ctx={ctx} T={T}"

        # 3. C1 Rescore (exercises BOTH rescore_4wg_split_tp_fused for T<=8 AND rescore_4wg_tp_fused for T>=16!)
        res_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
        res_po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        res_co = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_c1_rescore_tp_sharded(
            handle, q_q, q_s, w, kc, pt, rr, lim, cd_ref, res_tp,
            rows_per_page, 8, ws, res_po, res_co,
        )
        res_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
        res_ref_po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        res_ref_co = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_c1_rescore(
            q_q, q_s, w, kc, pt, rr, lim, cd_ref, res_ref,
            rows_per_page, 8, ws, res_ref_po, res_ref_co,
        )
        torch.cuda.synchronize()
        assert torch.equal(res_tp, res_ref), f"TP{tp_size} rank{rank} Rescore mismatch ctx={ctx} T={T}"
        assert torch.equal(res_co, res_ref_co), f"TP{tp_size} rank{rank} Rescore counts mismatch ctx={ctx} T={T}"
        for r_i in range(min(T, 8)):
            vc = int(res_ref_co[r_i].item())
            if vc > 0:
                assert torch.equal(res_po[r_i, :vc], res_ref_po[r_i, :vc])

    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("tp_size", [4, 8])
def test_live_tp_parity_full_matrix(tp_size: int) -> None:
    """Live NVLink TP4 & TP8 100% bit-exact TP1 parity across ctx=256..512K and T=1..640."""
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"Requires {tp_size} GPUs, found {torch.cuda.device_count()}")
    port = free_port()
    mp.spawn(_tp_parity_worker, args=(tp_size, port), nprocs=tp_size, join=True)


# =============================================================================
# 3. 50-Replay CUDA Graph Determinism on Live NVLink TP4 & TP8
# =============================================================================


def _tp_cudagraph_worker(rank: int, tp_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41
    dev = f"cuda:{rank}"

    handle = int(op.indexer_tp_create(rank, tp_size, 640))
    blob = op.indexer_tp_export_blob(handle).to(dev)
    gathered = [torch.empty_like(blob) for _ in range(tp_size)]
    dist.all_gather(gathered, blob)
    op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())
    ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)

    def _verify_50_replays(label: str, fn, out_tensors: list[torch.Tensor]) -> None:
        # Eager reference (also warms up SMEM attributes before capture)
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        refs = [t.clone() for t in out_tensors]

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        dist.barrier()

        for rep in range(50):
            for t in out_tensors:
                t.fill_(-777)
            g.replay()
            if rep in (0, 24, 49):
                torch.cuda.synchronize()
                for t, r in zip(out_tensors, refs):
                    assert torch.equal(t, r), f"TP{tp_size} rank{rank} {label} mismatch at replay {rep + 1}"
        torch.cuda.synchronize()
        dist.barrier()

    def _setup(vis: int, T: int, seed: int):
        torch.manual_seed(seed)
        num_pages = max(1, (vis + 63) // 64)
        q_q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev)
        q_s = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        kc = torch.randint(0, 256, (num_pages, 64, 68), dtype=torch.uint8, device=dev)
        kc[..., 64:68] = torch.randint(120, 134, (num_pages, 64, 4), dtype=torch.uint8, device=dev)
        kc[torch.rand(num_pages, 64, device=dev) < 0.85, :64] = 0
        w = torch.randn(T, 32, dtype=torch.float32, device=dev) * 0.05
        pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        rr = torch.zeros(T, dtype=torch.int32, device=dev)
        lim = torch.tensor([max(1, vis - T + 1 + i) for i in range(T)], dtype=torch.int32, device=dev)
        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cd = torch.empty((T, 2048), dtype=torch.int32, device=dev)
        po = torch.empty((T, 512), dtype=torch.int32, device=dev)
        co = torch.empty((T,), dtype=torch.int32, device=dev)
        return q_q, q_s, w, kc, pt, rr, lim, tk, cd, po, co

    # 1. C2 Full-Scan 128K (T=5, 1024T split_exchange_merge)
    q_q, q_s, w, kc, pt, rr, lim, tk, _, po, co = _setup(65536, 5, 9101)
    _verify_50_replays(
        "C2_128K_T5",
        lambda: op.indexer_full_scan_tp_sharded(handle, q_q, q_s, w, kc, pt, rr, lim, tk, None, 64, 8, 65536, ws, po, co),
        [tk, co],
    )

    # 2. C2 Full-Scan 4K (T=5, tma4wg_stream_r1_tp_fused_kernel!)
    q_q, q_s, w, kc, pt, rr, lim, tk, _, po, co = _setup(4096, 5, 9102)
    _verify_50_replays(
        "C2_4K_T5_fused",
        lambda: op.indexer_full_scan_tp_sharded(handle, q_q, q_s, w, kc, pt, rr, lim, tk, None, 64, 8, 4096, ws, po, co),
        [tk, co],
    )

    # 3. Layer 20 C1 Source 128K (T=5, rkey[16] + fast_sort_2048_16warp)
    q_q, q_s, w, kc, pt, rr, lim, tk, cd, po, co = _setup(131072, 5, 9103)
    _verify_50_replays(
        "L20_128K_T5",
        lambda: op.indexer_full_scan_tp_sharded(handle, q_q, q_s, w, kc, pt, rr, lim, tk, cd, 64, 8, 131072, ws, po, co),
        [tk, cd, co],
    )

    # 4. C1 Rescore small T (T=5 -> rescore_4wg_split_tp_fused_kernel)
    cd_fixed = cd.clone()
    _verify_50_replays(
        "Rescore_128K_T5_split_fused",
        lambda: op.indexer_c1_rescore_tp_sharded(handle, q_q, q_s, w, kc, pt, rr, lim, cd_fixed, tk, 64, 8, ws, po, co),
        [tk, co],
    )

    # 5. C1 Rescore large T (T=40 -> rescore_4wg_tp_fused_kernel)
    q_q40, q_s40, w40, kc40, pt40, rr40, lim40, tk40, cd40, po40, co40 = _setup(131072, 40, 9104)
    op.indexer_full_scan_tp_sharded(handle, q_q40, q_s40, w40, kc40, pt40, rr40, lim40, tk40, cd40, 64, 8, 131072, ws, po40, co40)
    torch.cuda.synchronize()
    cd40_fixed = cd40.clone()
    _verify_50_replays(
        "Rescore_128K_T40_single_cta_fused",
        lambda: op.indexer_c1_rescore_tp_sharded(handle, q_q40, q_s40, w40, kc40, pt40, rr40, lim40, cd40_fixed, tk40, 64, 8, ws, po40, co40),
        [tk40, co40],
    )

    dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize("tp_size", [4, 8])
def test_live_tp_cudagraph_50_replay_determinism(tp_size: int) -> None:
    """50-replay CUDA Graph determinism across ALL fused TP kernels on TP4 & TP8."""
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"Requires {tp_size} GPUs, found {torch.cuda.device_count()}")
    port = free_port()
    mp.spawn(_tp_cudagraph_worker, args=(tp_size, port), nprocs=tp_size, join=True)


# =============================================================================
# 4. `before_mla_hook` Contract in KeelDeepSeekV41Attention.forward
# =============================================================================


@pytest.mark.parametrize("mode", ["mtp", "verify"])
def test_attention_before_mla_hook_contract(mode: str) -> None:
    """Verify KeelDeepSeekV41Attention.forward accepts optional keyword-only
    `before_mla_hook: Callable[[], None] | None = None` and invokes it strictly
    after Q/KV/SWA/Indexer preparation and right before `mla_backend.forward_*`."""
    sig = inspect.signature(KeelDeepSeekV41Attention.forward)
    assert "before_mla_hook" in sig.parameters
    param = sig.parameters["before_mla_hook"]
    assert param.kind == inspect.Parameter.KEYWORD_ONLY
    assert param.default is None

    events: list[str] = []

    class _MockMlaBackend:
        def forward_mtp(self, **kwargs):
            events.append("mla_mtp")
            kwargs["output"].zero_()

        def forward_verify(self, **kwargs):
            events.append("mla_verify")
            kwargs["output"].zero_()

    # Build a minimal stub instance that exercises KeelDeepSeekV41Attention.forward
    # directly without loading full model weights.
    attn = object.__new__(KeelDeepSeekV41Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_id = 0
    attn.hidden_size = 64
    attn.q_lora_rank = 16
    attn.kv_lora_rank = 16
    attn.qk_rope_head_dim = 8
    attn.n_local_heads = 2
    attn.padded_heads = 2
    attn.head_dim = 16
    attn.nope_head_dim = 8
    attn.scale = 1.0
    attn.attn_sink = None
    attn.compress_ratio = 1
    attn.layer_group = 0
    attn.kv_source_layer_id = None
    attn.indexer = None
    attn.compressor = None
    attn.aux_streams = []
    attn.ln_events = []
    attn._supports_prepacked_topk = False
    attn._small_t_wqa_wkv = None
    attn._small_t_wq_b = None
    attn._bf16_wq_b = None
    attn._should_use_native_k5 = lambda n: False
    attn._should_use_native_wqb = lambda n: False
    attn._should_fuse_wqb_rope = lambda n, p: False
    dev = torch.device("cuda")
    attn.fused_wqa_wkv = lambda x: (torch.zeros((x.shape[0], 32), dtype=x.dtype, device=x.device), None)
    attn.q_norm = SimpleNamespace(weight=torch.ones(16, dtype=torch.bfloat16, device=dev))
    attn.kv_norm = SimpleNamespace(weight=torch.ones(16, dtype=torch.bfloat16, device=dev))
    attn.eps = 1e-6
    attn.use_native_sm90 = True
    attn._project_wo_a_bf16_direct = lambda x: torch.zeros((x.shape[0], 64), dtype=x.dtype, device=x.device)
    attn.wq_b = lambda x: torch.zeros((x.shape[0], 32), dtype=x.dtype, device=x.device)
    attn.o_proj = lambda x: (torch.zeros((x.shape[0], 64), dtype=x.dtype, device=x.device), None)
    attn._insert_swa_and_rope_q = lambda *a, **kw: events.append("swa_insert")
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros((16, 8), device=dev))
    attn.mla_backend = _MockMlaBackend()
    cfg = _tiny_cfg()
    attn.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=16, device=dev
    )
    buffers = StaticGraphStepBuffers(
        mode=mode,
        bucket_reqs=1,
        cfg=cfg,
        workspace=attn.workspace,
        verify_width=2,
    )
    step_meta = buffers.step_meta
    positions = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    hidden = torch.zeros((2, 64), dtype=torch.bfloat16, device=dev)

    def _hook() -> None:
        events.append("before_mla_hook")

    out = attn.forward(positions, hidden, step_meta, before_mla_hook=_hook)
    assert out.shape == (2, 64)
    expected_mla = "mla_mtp" if mode == "mtp" else "mla_verify"
    assert events == ["swa_insert", "before_mla_hook", expected_mla]

    # Also verify default None works cleanly
    events.clear()
    out2 = attn.forward(positions, hidden, step_meta)
    assert out2.shape == (2, 64)
    assert events == ["swa_insert", expected_mla]
