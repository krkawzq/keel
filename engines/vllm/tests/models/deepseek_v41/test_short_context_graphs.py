# SPDX-License-Identifier: Apache-2.0
"""Causal limit storage and TP warmup for short-context graphs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.graph_precapture import (
    tp_allreduce_warmup_enabled,
    warmup_tp_allreduce_backend,
)
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)

CUDA_AVAILABLE = torch.cuda.is_available()
REQUIRES_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_indexer_full_scan()
    ),
    reason="Requires Hopper (SM90+) GPU with native Lightning Indexer full-scan",
)


def _mini_cfg(*, index_topk: int = 512, max_pos: int = 4096) -> DeepSeekV41Config:
    raw = {
        "text_config": {
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 64,
            "o_lora_rank": 64,
            "o_groups": 1,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": index_topk,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 8,
            "candidate_topk_blocks": 256,
            "sliding_window": 128,
            "max_position_embeddings": max_pos,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [3, 4, 5],
            "dspark_markov_rank": 16,
            "engram_layer_ids": [],
        }
    }
    return DeepSeekV41Config.from_dict(raw, page_tokens=64)


def _make_workspace_with_pools(
    cfg: DeepSeekV41Config, device: torch.device, *, max_seqs: int = 8, num_pages: int = 128
) -> DeepSeekV41Workspace:
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=max_seqs, max_batch_tokens=2048, device=device, include_draft=False
    )
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(
            torch.zeros((num_pages, rpp * cfg.mla_bytes_per_token), dtype=torch.uint8, device=device)
        )
        idx_parts.append(
            torch.zeros(
                (num_pages, rpp * cfg.index_k_bytes_per_token), dtype=torch.uint8, device=device
            )
        )
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)
    for s in range(max_seqs):
        pages = list(range(s * 16, min(num_pages, (s + 1) * 16)))
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, pages)
        ws.set_slot_pages(s, KIND_INDEX_K, 0, pages)
    return ws


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if CUDA_AVAILABLE else ["cpu"])
def test_static_graph_step_buffers_row_causal_limits_decode_and_verify(device_str: str) -> None:
    dev = torch.device(device_str)
    cfg = _mini_cfg(index_topk=512, max_pos=4096)
    ws = _make_workspace_with_pools(cfg, dev, max_seqs=8, num_pages=128)

    # 1. Decode bucket=4 (active=3, padded=1) across Regime 1 & 2.
    bufs_d = StaticGraphStepBuffers(
        mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=2
    )
    assert bufs_d.step_meta.row_causal_limits_by_cr is not None
    ptr_d1 = bufs_d.step_meta.row_causal_limits_by_cr[1].data_ptr()
    ptr_d2 = bufs_d.step_meta.row_causal_limits_by_cr[2].data_ptr()

    for positions in ([512, 540, 1025], [600, 777, 2048]):
        assert bufs_d.populate_decode(
            member_slots=[0, 1, 2],
            member_positions=positions,
            flat_tokens=[10, 20, 30],
            temperatures=[0.0, 0.0, 0.0],
        )
        bufs_d.gather_workspace_state()
        lim1 = bufs_d.step_meta.row_causal_limits_by_cr[1]
        lim2 = bufs_d.step_meta.row_causal_limits_by_cr[2]
        assert lim1.data_ptr() == ptr_d1
        assert lim2.data_ptr() == ptr_d2
        assert lim1.cpu().tolist() == [positions[0] + 1, positions[1] + 1, positions[2] + 1, 0]
        assert lim2.cpu().tolist() == [
            (positions[0] + 1) // 2,
            (positions[1] + 1) // 2,
            (positions[2] + 1) // 2,
            0,
        ]

    # 2. Verify bucket=4 width=5 (active=2 -> 10 rows, padded=10 rows) in Regime 0/1/2.
    bufs_v0 = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0, verify_width=5
    )
    assert bufs_v0.step_meta.row_causal_limits_by_cr is None

    bufs_v1 = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=1, verify_width=5
    )
    assert bufs_v1.step_meta.row_causal_limits_by_cr is not None
    assert set(bufs_v1.step_meta.row_causal_limits_by_cr.keys()) == {1}
    ptr_v1 = bufs_v1.step_meta.row_causal_limits_by_cr[1].data_ptr()

    for pos0, pos1 in ((508, 520), (540, 700)):
        assert bufs_v1.populate_verify(
            member_slots=[0, 1],
            member_positions=[pos0, pos1],
            member_tokens=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            temperatures=[0.0, 0.0],
            draft_temperatures=[0.0, 0.0],
        )
        bufs_v1.gather_workspace_state()
        lim1 = bufs_v1.step_meta.row_causal_limits_by_cr[1]
        assert lim1.data_ptr() == ptr_v1
        expected = [pos0 + k + 1 for k in range(5)] + [pos1 + k + 1 for k in range(5)] + [0] * 10
        assert lim1.cpu().tolist() == expected

    bufs_v2 = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=2, verify_width=5
    )
    assert bufs_v2.step_meta.row_causal_limits_by_cr is not None
    assert set(bufs_v2.step_meta.row_causal_limits_by_cr.keys()) == {1, 2}
    assert bufs_v2.populate_verify(
        member_slots=[0, 1],
        member_positions=[513, 1025],
        member_tokens=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
    )
    bufs_v2.gather_workspace_state()
    expected1 = [514 + k for k in range(5)] + [1026 + k for k in range(5)] + [0] * 10
    expected2 = [v // 2 for v in expected1]
    assert bufs_v2.step_meta.row_causal_limits_by_cr[1].cpu().tolist() == expected1
    assert bufs_v2.step_meta.row_causal_limits_by_cr[2].cpu().tolist() == expected2


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if CUDA_AVAILABLE else ["cpu"])
def test_step_metadata_builder_row_causal_limits_prefill(device_str: str) -> None:
    dev = torch.device(device_str)
    cfg = _mini_cfg(index_topk=512, max_pos=4096)
    ws = _make_workspace_with_pools(cfg, dev, max_seqs=4, num_pages=64)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    _, step_meta = builder.build(
        mode="prefill",
        member_slots=[0, 1],
        member_positions=[510, 1022],
        member_query_lens=[6, 4],
    )
    assert step_meta.row_causal_limits_by_cr is not None
    expected1 = [511, 512, 513, 514, 515, 516, 1023, 1024, 1025, 1026]
    expected2 = [v // 2 for v in expected1]
    assert step_meta.row_causal_limits_by_cr[1].cpu().tolist() == expected1
    assert step_meta.row_causal_limits_by_cr[2].cpu().tolist() == expected2


@pytest.mark.gpu
@REQUIRES_SM90
def test_cuda_graph_interleaved_regime1_indexer_no_uaf_and_exact_vs_eager() -> None:
    """Interleaved B=1 / B=4 CUDA Graph captures + allocator churn must never stall or read stale limits."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(index_topk=512, max_pos=4096)
    ws = _make_workspace_with_pools(cfg, dev, max_seqs=8, num_pages=256)
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    k_cache = ws.index_k_caches[1]
    k_cache.copy_(torch.randint(1, 120, k_cache.shape, dtype=torch.uint8, device=dev, generator=g))

    for s in range(4):
        pages = list(range(s * 32, (s + 1) * 32))
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, pages)
        ws.set_slot_pages(s, KIND_INDEX_K, 0, pages)

    bufs_b1 = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=1, cfg=cfg, workspace=ws, ctx_regime=1, verify_width=5
    )
    bufs_b4 = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=1, verify_width=5
    )

    q_b1 = torch.randint(0, 255, (5, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    qs_b1 = torch.full((5, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    w_b1 = torch.ones((5, 32), dtype=torch.float32, device=dev)
    topk_b1 = torch.empty((5, 512), dtype=torch.int32, device=dev)
    cand_b1 = torch.empty((5, 256), dtype=torch.int32, device=dev)

    q_b4 = torch.randint(0, 255, (20, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    qs_b4 = torch.full((20, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    w_b4 = torch.ones((20, 32), dtype=torch.float32, device=dev)
    topk_b4 = torch.empty((20, 512), dtype=torch.int32, device=dev)
    cand_b4 = torch.empty((20, 256), dtype=torch.int32, device=dev)

    def run_body(bufs, q, qs, w, topk_out, cand_out):
        bufs.gather_workspace_state()
        limits = bufs.step_meta.row_causal_limits_by_cr[1]
        ops.indexer_full_scan(
            q_quant=q,
            q_scale=qs,
            weights=w,
            index_k_cache=k_cache,
            page_table=bufs.page_table,
            row_requests=bufs.row_requests,
            row_causal_limits=limits,
            topk_indices_out=topk_out,
            candidate_blocks_out=cand_out,
            rows_per_page=64,
            candidate_block_size=8,
            max_visible_hint=1024,
            workspace=ws.shared_scratch,
        )

    # Capture B=1 at pos=508 (only 1 of 5 rows > 512)
    assert bufs_b1.populate_verify(
        member_slots=[0],
        member_positions=[508],
        member_tokens=[[1, 2, 3, 4, 5]],
        temperatures=[0.0],
        draft_temperatures=[0.0],
    )
    stream = torch.cuda.Stream(device=dev)
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.stream(stream):
        run_body(bufs_b1, q_b1, qs_b1, w_b1, topk_b1, cand_b1)
    stream.synchronize()
    g_b1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b1, pool=pool, stream=stream):
        run_body(bufs_b1, q_b1, qs_b1, w_b1, topk_b1, cand_b1)

    # Interleave B=4 capture + heavy allocator churn filled with 0x3F800000 (~1.06e9 as int32)
    assert bufs_b4.populate_verify(
        member_slots=[0, 1, 2, 3],
        member_positions=[508, 520, 600, 700],
        member_tokens=[[1, 2, 3, 4, 5]] * 4,
        temperatures=[0.0] * 4,
        draft_temperatures=[0.0] * 4,
    )
    with torch.cuda.stream(stream):
        run_body(bufs_b4, q_b4, qs_b4, w_b4, topk_b4, cand_b4)
    stream.synchronize()
    g_b4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b4, pool=pool, stream=stream):
        run_body(bufs_b4, q_b4, qs_b4, w_b4, topk_b4, cand_b4)

    churn = [torch.ones((1024,), dtype=torch.float32, device=dev) for _ in range(32)]
    del churn

    # Replay B=1 across positions 512, 540, 900 -> must be < 10 ms and bit-exact vs Eager!
    for pos in (512, 540, 900):
        assert bufs_b1.populate_verify(
            member_slots=[0],
            member_positions=[pos],
            member_tokens=[[1, 2, 3, 4, 5]],
            temperatures=[0.0],
            draft_temperatures=[0.0],
        )
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        g_b1.replay()
        ev_e.record()
        ev_e.synchronize()
        ms = ev_s.elapsed_time(ev_e)
        assert ms < 10.0, f"CUDA Graph Regime-1 replay stalled: {ms:.2f} ms"
        cg_topk = topk_b1.clone()
        cg_cand = cand_b1.clone()

        # Compare bit-exact against Eager at the exact same position!
        eg_topk = torch.empty_like(topk_b1)
        eg_cand = torch.empty_like(cand_b1)
        eg_limits = torch.arange(pos + 1, pos + 6, dtype=torch.int32, device=dev)
        ops.indexer_full_scan(
            q_quant=q_b1,
            q_scale=qs_b1,
            weights=w_b1,
            index_k_cache=k_cache,
            page_table=bufs_b1.page_table,
            row_requests=bufs_b1.row_requests,
            row_causal_limits=eg_limits,
            topk_indices_out=eg_topk,
            candidate_blocks_out=eg_cand,
            rows_per_page=64,
            candidate_block_size=8,
            max_visible_hint=1024,
            workspace=ws.shared_scratch,
        )
        torch.cuda.synchronize()
        assert torch.equal(cg_topk, eg_topk), f"TopK mismatch at pos={pos}: stale causal_limits!"
        assert torch.equal(cg_cand, eg_cand), f"Cand mismatch at pos={pos}: stale causal_limits!"


def test_warmup_tp_allreduce_backend_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def fake_all_reduce(t: torch.Tensor) -> torch.Tensor:
        calls.append((tuple(t.shape), t.dtype))
        return t

    dev = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
    eng = SimpleNamespace(
        dry_run=False,
        device=dev,
        cfg=SimpleNamespace(hidden_size=5120),
        tp_size=4,
        rank=0,
        max_batch_tokens=4096,
        enable_cuda_graph=False,  # Prefill P-node mode must still warm up!
        _vllm_config=None,
    )

    # Env toggle disables warmup cleanly.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_WARMUP_TP_ALLREDUCE", "0")
    assert not tp_allreduce_warmup_enabled()
    assert warmup_tp_allreduce_backend(eng) is False
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_WARMUP_TP_ALLREDUCE", "1")
    assert tp_allreduce_warmup_enabled()

    if not CUDA_AVAILABLE:
        assert warmup_tp_allreduce_backend(eng) is False
        return

    with (
        patch("vllm.distributed.tensor_model_parallel_all_reduce", side_effect=fake_all_reduce),
        patch("vllm.distributed.parallel_state.model_parallel_is_initialized", return_value=True),
    ):
        assert warmup_tp_allreduce_backend(eng) is True
        assert getattr(eng, "_tp_allreduce_warmed", False) is True
        assert calls == [
            ((1, 5120), torch.bfloat16),
            ((32, 5120), torch.bfloat16),
            ((2048, 5120), torch.bfloat16),
        ]
        # Second call is idempotent no-op unless force=True.
        assert warmup_tp_allreduce_backend(eng) is False
        assert len(calls) == 3
        assert warmup_tp_allreduce_backend(eng, token_counts=(16, 163), force=True) is True
        assert calls[-2:] == [
            ((16, 5120), torch.bfloat16),
            ((163, 5120), torch.bfloat16),
        ]
