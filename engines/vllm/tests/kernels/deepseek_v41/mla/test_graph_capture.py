# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Sparse MLA CUDA Graph capture safety and precapture.

Covers:
1. Context breakpoint detection across all row regimes (`sparse_mla_breakpoints`).
2. `Sm90NativeSparseMlaBackend.prepare()` warming every `(mode, long_kv, row_bp, vis_bp)`
   template and workspace before capture so CUDA Graph capture suffers zero cache misses
   (zero `prepare_sparse_mla_template` / `cudaFuncSetAttribute` / `torch.zeros` calls
   inside stream capture) across `tp=4` and `tp=8`, all modes, and `T=1..2048`.
3. `swap_mr` fallback plans (over-packed `rows_s16` and degenerate single-row `decode`)
   inside CUDA Graph capture without `workspace too small` or cache misses.
4. `precapture_engine_cuda_graphs` with `max_seqs=32, max_batch_tokens=2048, spec_width=3`
   both with and without Engram enabled, verifying zero capture misses and spotless
   zero-pollution workspace cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
from vllm.keel.models.deepseek_v41.graph_precapture import precapture_engine_cuda_graphs
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import (
    DeepSeekV41Workspace,
)

pytestmark = pytest.mark.gpu

requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("sparse_mla_forward")
    ),
    reason="Requires Hopper (SM90+) GPU with native Sparse MLA ops",
)


def _plan_cache_stats() -> tuple[int, int, int]:
    fn = getattr(torch.ops.keel_deepseek_v41, "sparse_mla_plan_cache_stats", None)
    assert fn is not None, "sparse_mla_plan_cache_stats op missing from _C.so"
    cached, prepares, misses = fn()
    return int(cached), int(prepares), int(misses)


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


def _make_sparse_mla_inputs(
    *,
    device: torch.device,
    tp_size: int,
    mode: int,
    long_kv: int,
    num_rows: int,
    num_requests: int,
    max_visible: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    heads = 64 // tp_size
    page_tokens = 64
    swa_cap = 160
    swa_row_bytes = 528
    swa_stride = swa_cap * swa_row_bytes

    q = torch.randn((num_rows, heads, 512), dtype=torch.bfloat16, device=device) * 0.05
    sink = torch.zeros((heads,), dtype=torch.float32, device=device)
    rope = torch.zeros((max(4096, max_visible + 64), 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1.0
    out = torch.empty_like(q)

    swa_cache = torch.zeros((num_requests, swa_stride), dtype=torch.uint8, device=device)
    req_slot_ids = torch.arange(num_requests, dtype=torch.int32, device=device)

    # Partition num_rows across num_requests evenly.
    base_r = num_rows // num_requests
    rem_r = num_rows % num_requests
    spans_list = []
    row_reqs_list = []
    cursor = 0
    first_pos = max(1, max_visible - base_r - 1)
    for b in range(num_requests):
        cnt = base_r + (1 if b < rem_r else 0)
        spans_list.append([cursor, cnt, first_pos])
        row_reqs_list.extend([b] * cnt)
        cursor += cnt
    query_spans = torch.tensor(spans_list, dtype=torch.int32, device=device)
    row_requests = torch.tensor(row_reqs_list, dtype=torch.int32, device=device)

    valid_begin = torch.zeros((num_requests,), dtype=torch.int32, device=device)
    valid_end = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    num_pages = max(2, (first_pos + base_r + page_tokens) // page_tokens)
    page_table = torch.zeros((num_requests, num_pages), dtype=torch.int32, device=device)
    page_counts = torch.full((num_requests,), num_pages, dtype=torch.int32, device=device)
    committed_tokens = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    cr = 0 if long_kv == ops.LONG_KV_NONE else (1 if long_kv == ops.LONG_KV_C1 else 2)
    mla_cache: torch.Tensor | None = None
    topk_pos: torch.Tensor | None = None
    topk_cnt: torch.Tensor | None = None
    if cr > 0:
        rows_per_page = page_tokens // cr
        mla_cache = torch.zeros((2, rows_per_page * 288), dtype=torch.uint8, device=device)
        topk_pos = torch.zeros((num_rows, 512), dtype=torch.int32, device=device)
        k_valid = min(16, max(1, first_pos // cr))
        topk_pos[:, :k_valid] = torch.arange(k_valid, dtype=torch.int32, device=device)
        topk_cnt = torch.full((num_rows,), k_valid, dtype=torch.int32, device=device)

    query_tiles: torch.Tensor | None = None
    if mode == ops.MLA_MODE_PREFILL:
        tiles = []
        for b, (r0, cnt, _) in enumerate(spans_list):
            for off in range(0, cnt, 4):
                tiles.append([b, r0 + off, min(4, cnt - off)])
        query_tiles = torch.tensor(tiles, dtype=torch.int32, device=device)

    swa_meta = _StubSwaMeta(
        req_slot_ids=req_slot_ids,
        query_spans=query_spans,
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
        max_visible_tokens=max_visible,
        query_tiles=query_tiles,
    )
    kwargs = dict(
        mode=mode,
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
    return kwargs, out


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_sparse_mla_context_breakpoints_detect_split2_threshold(tp_size: int) -> None:
    """`sparse_mla_breakpoints` must detect split-2 context thresholds across rows."""
    for lk, expected_thr in ((ops.LONG_KV_C1, 256), (ops.LONG_KV_C2, 512)):
        rbps, cbps = ops.sparse_mla_breakpoints(
            ops.MLA_MODE_DECODE, lk, tp_size, ops.CTX_BF16_RAW
        )
        assert 1 in rbps
        assert cbps == [1, expected_thr], (
            f"Expected context breakpoints [1, {expected_thr}] for tp={tp_size} "
            f"DECODE lk={lk}, got {cbps}"
        )


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_prepare_warms_all_plans_zero_capture_misses_all_modes(tp_size: int) -> None:
    """After `prepare()`, capturing every mode/long_kv/row/vis bucket causes 0 cache misses."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.prepare(max_rows=2048, max_visible=2048, device=device)
    torch.cuda.synchronize(device)

    ws_ptrs_before = {k: v.data_ptr() for k, v in backend._workspaces_by_flag_bytes.items()}
    _, prepares_before, misses_before = _plan_cache_stats()

    cases: list[tuple[int, int, int, int, int]] = []
    # DECODE across small, mid (split-2 boundary), and large row counts, low & high vis.
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        vis_vals = (128,) if lk == ops.LONG_KV_NONE else (128, 644)
        for mv in vis_vals:
            for r in (1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 256):
                cases.append((ops.MLA_MODE_DECODE, lk, r, r, mv))
    # VERIFY across all TP4/TP8 regimes (swap_s16, SwapMrLong cluster, rows_s16, SwapMrLong h1).
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        vis_vals = (128,) if lk == ops.LONG_KV_NONE else (128, 644)
        for mv in vis_vals:
            for b in (1, 2, 4, 8, 16, 24, 32):
                cases.append((ops.MLA_MODE_VERIFY, lk, b * 4, b, mv))
            # Larger Verify regimes (R=4/8 rows_s16 and SwapMrLong h1).
            cases.append((ops.MLA_MODE_VERIFY, lk, 320, 64, mv))
            cases.append((ops.MLA_MODE_VERIFY, lk, 325, 65, mv))
    # MTP SWA-only across all precapture buckets.
    for b in (1, 2, 4, 8, 16, 24, 32):
        cases.append((ops.MLA_MODE_MTP, ops.LONG_KV_NONE, b * 5, b, 133))
    # PREFILL across swap_s16 and rows_s16 thresholds.
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        for r in (16, 64, 256, 512, 1024, 2048):
            cases.append((ops.MLA_MODE_PREFILL, lk, r, max(1, r // 16), 644))

    cap_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graphs.graph_pool_handle()

    # Capture directly WITHOUT per-case warmup to prove 0 cache misses during capture.
    for mode, lk, num_rows, num_reqs, max_vis in cases:
        kwargs, out = _make_sparse_mla_inputs(
            device=device,
            tp_size=tp_size,
            mode=mode,
            long_kv=lk,
            num_rows=num_rows,
            num_requests=num_reqs,
            max_visible=max_vis,
        )
        out.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=cap_stream):
            backend._dispatch(**kwargs)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all(), (
            f"Non-finite output for tp={tp_size} mode={mode} lk={lk} rows={num_rows} reqs={num_reqs}"
        )

    _, prepares_after, misses_after = _plan_cache_stats()
    assert misses_after == misses_before, (
        f"Expected 0 plan cache misses during CUDA Graph capture (tp={tp_size}), "
        f"got {misses_after - misses_before}"
    )
    assert prepares_after == prepares_before, (
        f"Expected 0 new prepare_sparse_mla_template calls after prepare() (tp={tp_size}), "
        f"got {prepares_after - prepares_before}"
    )
    ws_ptrs_after = {k: v.data_ptr() for k, v in backend._workspaces_by_flag_bytes.items()}
    assert ws_ptrs_after == ws_ptrs_before, (
        f"Workspace buffers were reallocated during CUDA Graph capture (tp={tp_size}): "
        f"before={ws_ptrs_before} after={ws_ptrs_after}"
    )


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_swap_mr_fallback_during_cuda_graph_capture(tp_size: int) -> None:
    """Over-packed (`rows_s16`) and single-row (`decode`) `swap_mr` fallbacks work in capture."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.prepare(max_rows=1024, max_visible=1024, device=device)
    torch.cuda.synchronize(device)

    _, prepares_before, misses_before = _plan_cache_stats()
    cap_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graphs.graph_pool_handle()

    fallback_cases = [
        # Over-packed Verify C1/C2: num_rows > num_requests * 5 -> rows_s16 (r=2, r=4, r=8)
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 64, 8, 644),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C2, 96, 8, 644),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 325, 16, 644),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 640, 32, 644),
        # Over-packed Verify SWA & MTP SWA: num_rows >= 140 and > num_requests * 5
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 160, 16, 133),
        (ops.MLA_MODE_MTP, ops.LONG_KV_NONE, 160, 16, 133),
        # Degenerate single-row Verify (num_rows <= num_requests) -> decode fallback
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 64, 64, 644),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 160, 160, 133),
    ]
    for mode, lk, num_rows, num_reqs, max_vis in fallback_cases:
        kwargs, out = _make_sparse_mla_inputs(
            device=device,
            tp_size=tp_size,
            mode=mode,
            long_kv=lk,
            num_rows=num_rows,
            num_requests=num_reqs,
            max_visible=max_vis,
        )
        out.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=cap_stream):
            backend._dispatch(**kwargs)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()

    _, prepares_after, misses_after = _plan_cache_stats()
    assert misses_after == misses_before
    assert prepares_after == prepares_before


def _mini_precapture_cfg(*, enable_engram: bool) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=1024,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=64,
        q_lora_rank=256,
        o_lora_rank=256,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(0, 0, 2, 1),
        kv_source_layer_ids=(2, 3),
        index_source_layer_ids=(2, 3),
        index_n_heads=32,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=2,
        candidate_topk_blocks=16,
        candidate_block_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=(1,) if enable_engram else (),
        engram_raw_config={},
        num_draft_layers=3,
        dspark_target_layer_ids=(1, 2, 3),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=128,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=4,
    )


class _MiniNativeMlaModel(torch.nn.Module):
    """Lightweight GPU model exercising real `Sm90NativeSparseMlaBackend` inside precapture."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        ws: DeepSeekV41Workspace,
        *,
        tp_size: int,
        enable_engram: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.ws = ws
        self.tp_size = tp_size
        self.heads = 64 // tp_size
        self.mla_backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
        self.device = device

        self.lm_head = SimpleNamespace(
            weight=torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device)
        )
        self._native_bf16_lm_head_weight = self.lm_head.weight
        self.engram = SimpleNamespace(
            enabled=enable_engram,
            n_hash_cols=24,
            head_dim=256,
        )
        self._q_proj = torch.zeros(
            (cfg.hidden_size, self.heads * 512), dtype=torch.bfloat16, device=device
        )
        self._o_proj = torch.zeros(
            (self.heads * 512, cfg.hidden_size), dtype=torch.bfloat16, device=device
        )
        self._sink = torch.zeros((self.heads,), dtype=torch.float32, device=device)
        self._rope = torch.zeros((cfg.max_position_embeddings, 64), dtype=torch.float32, device=device)
        self._rope[:, :32] = 1.0
        self._emb = torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device)
        self._w1 = torch.zeros((cfg.vocab_size, cfg.dspark_markov_rank), dtype=torch.bfloat16, device=device)
        self._w2 = torch.zeros((cfg.vocab_size, cfg.dspark_markov_rank), dtype=torch.bfloat16, device=device)
        self.draft = SimpleNamespace(
            forward=self.forward_draft,
            compute_sharded_base_logits=self.compute_sharded_base_logits,
            markov_w1_weight=self.markov_w1_weight,
            markov_w2_weight_shard=self.markov_w2_weight_shard,
            combine_target_aux=lambda h: h,
            seed_context_kv_planar=lambda *a, **kw: None,
            lm_head=self.lm_head,
        )

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        engram_ref: Any = None,
        engram_staging: Any = None,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        member_media_spans: Any = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (positions, engram_ref, engram_staging, member_media_spans, apply_final_norm)
        t = int(input_ids.shape[0])
        h = self._emb.index_select(0, input_ids.clamp(0, self.cfg.vocab_size - 1))
        if static_engram_inputs is not None:
            e_rows, e_mask = static_engram_inputs
            h = h + (e_rows[0, :t, : self.cfg.hidden_size] * e_mask[:t, None]).to(h.dtype)

        swa_meta = step_meta.swa_metadata
        q = (h @ self._q_proj).view(t, self.heads, 512)
        out = torch.empty_like(q)
        mode_str = getattr(step_meta, "mode", "decode")
        mode_id = ops.MLA_MODE_VERIFY if mode_str == "verify" else ops.MLA_MODE_DECODE

        # Run real SM90 Sparse MLA for SWA-only, C2, and C1 layers!
        topk_pos = torch.zeros((t, 512), dtype=torch.int32, device=self.device)
        topk_cnt = torch.ones((t,), dtype=torch.int32, device=self.device)
        for lid, cr in enumerate(self.cfg.compress_ratios):
            mla_cache = self.ws.mla_latent_caches.get(lid) if cr > 0 else None
            self.mla_backend._dispatch(
                mode=mode_id,
                q=q,
                swa_cache=self.ws.swa_rings[lid],
                mla_cache=mla_cache,
                swa_metadata=swa_meta,
                mla_metadata=None,
                topk_indices=None,
                compress_ratio=cr,
                attn_sink=self._sink,
                output=out,
                rope=self._rope,
                layer_group="early" if lid < 2 else "late",
                use_prefill_staging=False,
                topk_positions=topk_pos if cr > 0 else None,
                topk_counts=topk_cnt if cr > 0 else None,
            )
        h = h + (out.view(t, -1) @ self._o_proj)
        return h, (h if capture_dspark_aux else None)

    def forward_draft(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
    ) -> torch.Tensor:
        _ = positions
        t = int(input_ids.shape[0])
        h = self._emb.index_select(0, input_ids.clamp(0, self.cfg.vocab_size - 1))
        swa_meta = step_meta.swa_metadata
        q = (h @ self._q_proj).view(t, self.heads, 512)
        out = torch.empty_like(q)
        self.mla_backend._dispatch(
            mode=ops.MLA_MODE_MTP,
            q=q,
            swa_cache=self.ws.swa_rings[-1],
            mla_cache=None,
            swa_metadata=swa_meta,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=0,
            attn_sink=self._sink,
            output=out,
            rope=self._rope,
            layer_group="draft",
            use_prefill_staging=False,
        )
        return h + (out.view(t, -1) @ self._o_proj)

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden @ self.lm_head.weight.t()).float()

    def compute_sharded_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_sharded_logits(hidden)

    def compute_sharded_greedy_argmax_from_hidden(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_sharded_logits(hidden)
        vals, ids = logits.max(dim=-1)
        return vals.float(), (ids.to(torch.int32) + int(vocab_begin))

    compute_sharded_greedy_argmax = compute_sharded_greedy_argmax_from_hidden

    def compute_sharded_base_logits(
        self, hidden: torch.Tensor, *, block_size: int = 5, active_steps: int | None = None
    ) -> torch.Tensor:
        if active_steps is not None and active_steps < block_size:
            b = hidden.shape[0] // block_size
            hidden = hidden.view(b, block_size, -1)[:, :active_steps, :].reshape(b * active_steps, -1)
        return self.compute_sharded_logits(hidden)

    def markov_w1_weight(self) -> torch.Tensor:
        return self._w1

    def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
        _ = (rank, tp_size)
        return self._w2


@requires_sm90
@pytest.mark.parametrize("enable_engram", [False, True])
def test_precapture_engine_cuda_graphs_max_seqs32_engram_modes(
    enable_engram: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`precapture_engine_cuda_graphs` warms MLA & captures all 32-seq buckets cleanly."""
    device = torch.device("cuda:0")
    cfg = _mini_precapture_cfg(enable_engram=enable_engram)
    ws = DeepSeekV41Workspace(cfg, max_seqs=32, max_batch_tokens=2048, device=device)

    # Bind dummy page-0 KV pools matching model layout (C2 on lid=2, C1 on lid=3).
    for lid, cr in ((2, 2), (3, 1)):
        ws.mla_latent_caches[lid] = torch.zeros((4, (64 // cr) * 288), dtype=torch.uint8, device=device)
        ws.index_k_caches[lid] = torch.zeros((4, (64 // cr) * 68), dtype=torch.uint8, device=device)

    model = _MiniNativeMlaModel(cfg, ws, tp_size=4, enable_engram=enable_engram, device=device)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(device=device)

    buckets = [
        StepBucket(mode=ExecMode.DECODE, rows=[1, 2, 4, 8, 16, 24, 32], contexts=[]),
        StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1, 2, 4, 8, 16, 24, 32], contexts=[]),
        StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[1, 2, 4, 8, 16, 24, 32], contexts=[]),
    ]
    runner.register_buckets(buckets)

    # Single-GPU mock uses vocab=1024 (<128800 native Markov vocab), so stub markov_draft_step
    # with a graph-safe GPU op while still running real SM90 MLA_MODE_MTP inside capture.
    def _graph_safe_markov_draft_step(*, draft_tokens_out: torch.Tensor, **kwargs: Any) -> None:
        _ = kwargs
        draft_tokens_out.zero_()

    monkeypatch.setattr(ops, "markov_draft_step", _graph_safe_markov_draft_step)

    verify_exec = SpecVerifyExecutor(
        cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )
    mtp_exec = MtpDraftExecutor(
        cfg, ws, model.draft, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )
    mtp_exec.prepare(max_seqs=32)

    engine = SimpleNamespace(
        enable_cuda_graph=True,
        dry_run=False,
        device=device,
        rank=0,
        tp_size=1,
        max_seqs=32,
        max_batch_tokens=2048,
        cfg=cfg,
        workspace=ws,
        model=model,
        cuda_graph_runner=runner,
        verify_executor=verify_exec,
        mtp_executor=mtp_exec,
        _hx_handle=-1,
        _vllm_config=None,
        _slot_clean=[True] * 32,
    )

    try:
        # Deliberately do NOT call model.mla_backend.prepare() beforehand:
        # precapture_engine_cuda_graphs must auto-warm MLA before stream capture begins!
        _, _, misses_before = _plan_cache_stats()
        captured = precapture_engine_cuda_graphs(
            engine, buckets, spec_widths=(3,), temperatures=(0.0,)
        )
        _, _, misses_after = _plan_cache_stats()

        expected_decode = 7 * 3 * (2 if enable_engram else 1)
        expected_verify = 7 * 3 * (2 if enable_engram else 1)
        expected_draft = 7
        assert captured == expected_decode + expected_verify + expected_draft
        assert len(runner._failed_keys) == 0, f"Unexpected capture failures: {runner._failed_keys}"
        assert misses_after == misses_before, (
            f"Expected 0 MLA plan cache misses during precapture, got {misses_after - misses_before}"
        )

        # Verify spotless zero-pollution cleanup of dummy slots & page 0.
        assert ws.slot_page_counts[:32].sum().item() == 0
        assert (ws.slot_page_table_mla[:32] == -1).all().item()
        for cache in ws.mla_latent_caches.values():
            assert cache[0].sum().item() == 0
        for cache in ws.index_k_caches.values():
            assert cache[0].sum().item() == 0
    finally:
        runner.clear()
