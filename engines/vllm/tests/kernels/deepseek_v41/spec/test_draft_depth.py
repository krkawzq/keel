# SPDX-License-Identifier: Apache-2.0
"""Native tight DSpark-2 (K=2, 3 rows/req) & DSpark-3 (K=3, 4 rows/req) Verify + Spec Pipeline.

Covers:
1. Exact tight `StaticGraphStepBuffers.row_cap = B * (spec_w + 1)` (`2*B`, `3*B`, `4*B`, `5*B`)
   for `spec_w in {1, 2, 3, 4}` across `B in {1, 8, 32, 64, 128, 256, 512}`, including partial
   batches and native `pack_verify_pinned` + `gather_step_workspace_state`.
2. 100% bit-exact parity between tight `verify_width = 3, 4` (and `2`) vs padded `verify_width = 5`
   across greedy (`verify_accept_step`, `verify_greedy_from_argmax`), stochastic (`temp > 0` with
   `q_stats` + tight `gather_q_logits_from_slab`), and filtered stochastic (`top_k`, `top_p`, `min_p`,
   `banned_tokens`) with mixed accepted counts `0..spec_w` across `B = 1..512`.
3. `SpecVerifyExecutor` dynamic CUDA Graph switching between tight `DSpark-2` (`3*B`), `DSpark-3`
   (`4*B`), and `DSpark-4` (`5*B`) in one `CudaGraphBucketRunner` with zero padding waste and
   bit-exact parity against eager execution.
4. `markov_draft_step` parity (`packed [B*K, W]` vs full `[B*5, W]`) and `B = 1..512` scaling
   (including `B = 512`) plus early-step speedup (`K=2 < K=4`) for both greedy
   and stochastic modes (and real TP2 NVLink parity when >= 2 GPUs are visible).
5. `precapture_engine_cuda_graphs` with `spec_widths=(4, 3, 2)` verifying exact tight verify
   buffer shapes, zero MLA plan cache misses, spotless cleanup, and 50-replay CUDA Graph
   determinism across all three spec widths.
"""

from __future__ import annotations

from dataclasses import replace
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
from vllm.keel.models.deepseek_v41.sampling import (
    apply_logits_mask_penalties_sharded,
    has_native_filtered_sampling,
    has_native_hx_argmax_merge,
    has_native_mtp_workspace_ops,
    verify_accept_filtered_step,
    verify_greedy_from_argmax,
)
from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)

pytestmark = pytest.mark.gpu

requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("verify_accept_step")
        and ops.has_native_op("markov_draft_step")
    ),
    reason="Requires Hopper (SM90+) GPU with native DeepSeek V4.1 spec ops",
)


def _mini_cfg(*, max_seqs: int = 512, vocab_size: int = 1024) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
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
        engram_layer_ids=(),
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


def _plan_cache_stats() -> tuple[int, int, int]:
    fn = getattr(torch.ops.keel_deepseek_v41, "sparse_mla_plan_cache_stats", None)
    assert fn is not None
    cached, prepares, misses = fn()
    return int(cached), int(prepares), int(misses)


# ---------------------------------------------------------------------------
# 1. Verify rows follow the graph width while draft storage covers the full proposal.
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("spec_w", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("bucket_reqs", [1, 8, 32, 64, 128, 256, 512])
def test_static_verify_buffers_tight_row_cap(spec_w: int, bucket_reqs: int) -> None:
    """StaticGraphStepBuffers allocates exact `row_cap = B * (spec_w + 1)` and packs cleanly."""
    device = torch.device("cuda:0")
    cfg = replace(_mini_cfg(max_seqs=512), max_spec_tokens=5)
    ws = DeepSeekV41Workspace(cfg, max_seqs=512, max_batch_tokens=3072, device=device)
    verify_width = spec_w + 1

    bufs = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=bucket_reqs,
        cfg=cfg,
        workspace=ws,
        ctx_regime=0,
        stochastic=True,
        local_vocab_width=64,
        verify_width=verify_width,
    )
    assert bufs.verify_width == verify_width
    assert bufs.row_cap == bucket_reqs * verify_width
    assert bufs.req_cap == bucket_reqs + 1
    assert bufs.input_ids.shape == (bucket_reqs * verify_width,)
    assert bufs.positions.shape == (bucket_reqs * verify_width,)
    assert bufs.row_requests.shape == (bucket_reqs * verify_width,)
    stride = max(ops.DRAFT_BLOCK_SIZE, verify_width)
    assert bufs.draft_mat is not None and bufs.draft_mat.shape == (bucket_reqs + 1, stride)
    assert bufs.q_logits is not None and bufs.q_logits.shape == (bucket_reqs * verify_width, 64)
    assert bufs.q_logits_3d is not None and bufs.q_logits_3d.shape == (bucket_reqs, verify_width, 64)

    # Test both full bucket and partial batch (when bucket_reqs > 1).
    active_reqs = bucket_reqs if bucket_reqs == 1 else max(1, bucket_reqs - (bucket_reqs // 4))
    member_slots = list(range(active_reqs))
    member_positions = [16 + (b % 32) for b in range(active_reqs)]
    member_tokens = [[100 + b * 7 + k for k in range(verify_width)] for b in range(active_reqs)]
    temps = [0.7] * active_reqs
    dtemps = [0.7] * active_reqs
    for s in member_slots:
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, [0, 1])
        ws.set_slot_pages(s, KIND_INDEX_K, 0, [0, 1])

    q_by_slot = {
        s: torch.full((ops.DRAFT_BLOCK_SIZE, 64), float(s + 1), dtype=torch.float32, device=device)
        for s in member_slots
    }
    ok = bufs.populate_verify(
        member_slots=member_slots,
        member_positions=member_positions,
        member_tokens=member_tokens,
        temperatures=temps,
        draft_temperatures=dtemps,
        page_tables=None,
        q_logits_by_slot=q_by_slot,
    )
    assert ok
    bufs.gather_workspace_state(gather_q_stats=True)
    torch.cuda.synchronize(device)

    assert int(bufs.device_requests.item()) == active_reqs
    assert int(bufs.device_rows.item()) == active_reqs * verify_width

    spans_cpu = bufs.query_spans[:active_reqs].cpu().tolist()
    for b in range(active_reqs):
        assert spans_cpu[b] == [b * verify_width, verify_width, member_positions[b]]
    # Verify padded rows point to sentinel_req and padded slots are -1.
    if active_reqs < bucket_reqs:
        assert (bufs.row_requests[active_reqs * verify_width :] == bufs.sentinel_req).all().item()
        assert (bufs.req_slot_ids[active_reqs:] == -1).all().item()
    # Verify draft_mat holds exact draft tokens [d_0, ..., d_{spec_w - 1}].
    dmat_cpu = bufs.draft_mat[:active_reqs, :spec_w].cpu().tolist()
    for b in range(active_reqs):
        assert dmat_cpu[b] == member_tokens[b][1:]
    assert not bufs.draft_mat[:active_reqs, spec_w:].any().item()
    # Only proposal rows carry Q. The bonus row must be clear on every replay.
    q_rows = spec_w
    assert torch.allclose(
        bufs.q_logits_3d[active_reqs - 1, :q_rows],
        torch.full((q_rows, 64), float(active_reqs), device=device),
    )
    assert not bufs.q_logits_3d[:active_reqs, q_rows:].any().item()

    # Populating wider than verify_width must cleanly return False.
    if verify_width < ops.DRAFT_BLOCK_SIZE:
        too_wide = [[1] * (verify_width + 1)]
        assert not bufs.populate_verify(
            member_slots=[0],
            member_positions=[16],
            member_tokens=too_wide,
            temperatures=[0.0],
            draft_temperatures=[0.0],
            page_tables=None,
        )


# ---------------------------------------------------------------------------
# 2. Bit-exact parity: tight verify_width=2,3,4 vs padded verify_width=5
# ---------------------------------------------------------------------------


def _build_verify_parity_fixture(
    *,
    B: int,
    verify_width: int,
    vocab: int,
    device: torch.device,
    seed: int = 2026,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build identical tight (B * vw) and padded (B * 5) verify inputs with mixed accepted counts 0..vw-1."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    spec_w = verify_width - 1

    # Base logits [B, 5, vocab] where each request b targets accepted_target = b % (spec_w + 1).
    padded_3d = torch.randn((B, ops.DRAFT_BLOCK_SIZE, vocab), generator=g, dtype=torch.float32, device=device)
    draft_tokens_tight = torch.zeros((B, verify_width), dtype=torch.int32, device=device)
    draft_tokens_pad = torch.zeros((B, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=device)

    # Plant strong peaks so greedy & stochastic naturally cover EVERY accepted count 0..spec_w!
    row_argmax = padded_3d.argmax(dim=-1)  # [B, 5]
    for b in range(B):
        target_acc = b % (spec_w + 1)
        for k in range(spec_w):
            peak_tok = int(row_argmax[b, k].item())
            if k < target_acc:
                # Boost peak_tok so it is accepted deterministically in greedy and very likely in stoch.
                padded_3d[b, k, peak_tok] += 8.0
                dt = peak_tok
            else:
                # Pick a different token so it rejects at k == target_acc.
                dt = (peak_tok + 13) % vocab
                padded_3d[b, k, peak_tok] += 6.0
            draft_tokens_tight[b, k] = dt
            draft_tokens_pad[b, k] = dt

    tight_2d = padded_3d[:, :verify_width, :].reshape(B * verify_width, vocab).contiguous()
    padded_2d = padded_3d.reshape(B * ops.DRAFT_BLOCK_SIZE, vocab).contiguous()

    spans_tight = torch.zeros((B, 3), dtype=torch.int32, device=device)
    spans_tight[:, 0] = torch.arange(B, dtype=torch.int32, device=device) * verify_width
    spans_tight[:, 1] = verify_width
    spans_tight[:, 2] = 32

    spans_pad = torch.zeros((B, 3), dtype=torch.int32, device=device)
    spans_pad[:, 0] = torch.arange(B, dtype=torch.int32, device=device) * ops.DRAFT_BLOCK_SIZE
    spans_pad[:, 1] = verify_width  # same logical query length, stride-5 backing!
    spans_pad[:, 2] = 32

    q_slab = torch.randn((B, ops.DRAFT_BLOCK_SIZE, vocab), generator=g, dtype=torch.float32, device=device) * 0.5
    # Compute exact q_stats [B, 5, 3] for temperature=0.8 so q_stats + q_logits are consistent.
    t_draft = 0.8
    scaled_q = q_slab / t_draft
    q_max = scaled_q.max(dim=-1).values
    q_sum = torch.exp(scaled_q - q_max.unsqueeze(-1)).sum(dim=-1)
    q_sel = torch.gather(scaled_q, 2, draft_tokens_pad.to(torch.long).unsqueeze(-1)).squeeze(-1)
    q_stats = torch.stack([q_max, q_sum, q_sel], dim=-1).contiguous()

    return (
        tight_2d,
        padded_2d,
        spans_tight,
        spans_pad,
        draft_tokens_tight,
        draft_tokens_pad,
        q_slab,
        q_stats,
        row_argmax,
    )


@requires_sm90
@pytest.mark.parametrize("verify_width", [2, 3, 4])
@pytest.mark.parametrize("B", [1, 8, 32, 64, 128, 256, 512])
def test_tight_vs_padded_verify_greedy_and_argmax_bit_exact(verify_width: int, B: int) -> None:
    """Tight verify_width={2,3,4} matches padded stride-5 bit-exact for greedy & fused argmax."""
    device = torch.device("cuda:0")
    vocab = ops.VOCAB_SIZE
    (
        tight_2d,
        padded_2d,
        spans_tight,
        spans_pad,
        dt_tight,
        dt_pad,
        _q_slab,
        _q_stats,
        _argmax,
    ) = _build_verify_parity_fixture(B=B, verify_width=verify_width, vocab=vocab, device=device, seed=100 + B + verify_width)

    req_cnt = torch.tensor([B], dtype=torch.int32, device=device)

    # 1) verify_accept_step (greedy)
    acc_t = torch.zeros((B,), dtype=torch.int32, device=device)
    nxt_t = torch.zeros((B,), dtype=torch.int32, device=device)
    ctr_t = torch.full((B,), 7, dtype=torch.int64, device=device)
    ops.verify_accept_step(
        hx_handle=-1, tp=1, target_logits=tight_2d, query_spans=spans_tight,
        draft_tokens=dt_tight, device_req_count=req_cnt,
        temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=ctr_t,
        q_stats=None, q_logits=None, accepted_counts_out=acc_t, next_tokens_out=nxt_t,
    )

    acc_p = torch.zeros((B,), dtype=torch.int32, device=device)
    nxt_p = torch.zeros((B,), dtype=torch.int32, device=device)
    ctr_p = torch.full((B,), 7, dtype=torch.int64, device=device)
    ops.verify_accept_step(
        hx_handle=-1, tp=1, target_logits=padded_2d, query_spans=spans_pad,
        draft_tokens=dt_pad, device_req_count=req_cnt,
        temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=ctr_p,
        q_stats=None, q_logits=None, accepted_counts_out=acc_p, next_tokens_out=nxt_p,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(acc_t, acc_p), f"Greedy accepted mismatch B={B} vw={verify_width}"
    assert torch.equal(nxt_t, nxt_p), f"Greedy next_token mismatch B={B} vw={verify_width}"
    assert torch.equal(ctr_t, ctr_p)
    assert (ctr_t == 8).all().item()

    # Verify mixed accepted counts cover 0..spec_w when B >= verify_width.
    if B >= verify_width:
        seen = set(acc_t.cpu().tolist())
        assert seen == set(range(verify_width)), f"Expected all accepted counts 0..{verify_width - 1}, got {seen}"

    # 2) verify_greedy_from_argmax
    if has_native_hx_argmax_merge():
        lv_t, li_t = tight_2d.max(dim=-1)
        lv_p, li_p = padded_2d.max(dim=-1)
        acc_am_t = torch.zeros((B,), dtype=torch.int32, device=device)
        nxt_am_t = torch.zeros((B,), dtype=torch.int32, device=device)
        acc_am_p = torch.zeros((B,), dtype=torch.int32, device=device)
        nxt_am_p = torch.zeros((B,), dtype=torch.int32, device=device)
        verify_greedy_from_argmax(
            hx_handle=-1, tp=1, local_vals=lv_t.contiguous(), local_ids=li_t.to(torch.int32).contiguous(),
            query_spans=spans_tight, draft_tokens=dt_tight, device_req_count=req_cnt,
            accepted_counts_out=acc_am_t, next_tokens_out=nxt_am_t,
        )
        verify_greedy_from_argmax(
            hx_handle=-1, tp=1, local_vals=lv_p.contiguous(), local_ids=li_p.to(torch.int32).contiguous(),
            query_spans=spans_pad, draft_tokens=dt_pad, device_req_count=req_cnt,
            accepted_counts_out=acc_am_p, next_tokens_out=nxt_am_p,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(acc_am_t, acc_t)
        assert torch.equal(nxt_am_t, nxt_t)
        assert torch.equal(acc_am_t, acc_am_p)
        assert torch.equal(nxt_am_t, nxt_am_p)


@requires_sm90
@pytest.mark.parametrize("verify_width", [2, 3, 4])
@pytest.mark.parametrize("B", [1, 8, 32, 64, 128, 256])
def test_tight_vs_padded_verify_stochastic_and_filtered_bit_exact(verify_width: int, B: int) -> None:
    """Tight verify_width={2,3,4} matches padded stride-5 bit-exact for stochastic + filtered + slab gather."""
    device = torch.device("cuda:0")
    vocab = ops.VOCAB_SIZE
    (
        tight_2d,
        padded_2d,
        spans_tight,
        spans_pad,
        dt_tight,
        dt_pad,
        q_slab,
        q_stats,
        _argmax,
    ) = _build_verify_parity_fixture(B=B, verify_width=verify_width, vocab=vocab, device=device, seed=500 + B + verify_width)

    req_cnt = torch.tensor([B], dtype=torch.int32, device=device)
    slot_ids = torch.arange(B, dtype=torch.int32, device=device)
    temps = torch.full((B,), 0.8, dtype=torch.float32, device=device)
    dtemps = torch.full((B,), 0.8, dtype=torch.float32, device=device)
    seeds = torch.arange(1000, 1000 + B, dtype=torch.int64, device=device)

    # Gather tight [B, vw, V] via native gather_q_logits_from_slab (tests variable dst_steps!)
    assert has_native_mtp_workspace_ops()
    q_tight = torch.empty((B, verify_width, vocab), dtype=torch.float32, device=device)
    q_pad = torch.empty((B, ops.DRAFT_BLOCK_SIZE, vocab), dtype=torch.float32, device=device)
    torch.ops.keel_deepseek_v41.gather_q_logits_from_slab(slot_ids, req_cnt, q_slab, q_tight)
    torch.ops.keel_deepseek_v41.gather_q_logits_from_slab(slot_ids, req_cnt, q_slab, q_pad)
    torch.cuda.synchronize(device)
    assert torch.equal(q_tight, q_slab[:, :verify_width, :])
    assert torch.equal(q_pad, q_slab)

    # 1) Unfiltered stochastic verify_accept_step
    acc_t = torch.zeros((B,), dtype=torch.int32, device=device)
    nxt_t = torch.zeros((B,), dtype=torch.int32, device=device)
    ctr_t = torch.full((B,), 11, dtype=torch.int64, device=device)
    ops.verify_accept_step(
        hx_handle=-1, tp=1, target_logits=tight_2d, query_spans=spans_tight,
        draft_tokens=dt_tight, device_req_count=req_cnt,
        temperatures=temps, draft_temperatures=dtemps, rng_seed=seeds, rng_counter=ctr_t,
        q_stats=q_stats, q_logits=q_tight, accepted_counts_out=acc_t, next_tokens_out=nxt_t,
    )

    acc_p = torch.zeros((B,), dtype=torch.int32, device=device)
    nxt_p = torch.zeros((B,), dtype=torch.int32, device=device)
    ctr_p = torch.full((B,), 11, dtype=torch.int64, device=device)
    ops.verify_accept_step(
        hx_handle=-1, tp=1, target_logits=padded_2d, query_spans=spans_pad,
        draft_tokens=dt_pad, device_req_count=req_cnt,
        temperatures=temps, draft_temperatures=dtemps, rng_seed=seeds, rng_counter=ctr_p,
        q_stats=q_stats, q_logits=q_pad, accepted_counts_out=acc_p, next_tokens_out=nxt_p,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(acc_t, acc_p), f"Stochastic accepted mismatch B={B} vw={verify_width}"
    assert torch.equal(nxt_t, nxt_p), f"Stochastic next_token mismatch B={B} vw={verify_width}"
    assert torch.equal(ctr_t, ctr_p)

    # 2) Filtered stochastic (top_k + top_p + min_p + banned_tokens)
    if has_native_filtered_sampling():
        banned = torch.full((B, 4), -1, dtype=torch.int32, device=device)
        banned[:, 0] = 0
        banned[:, 1] = 42
        row_reqs_t = torch.arange(B, dtype=torch.int32, device=device).unsqueeze(1).expand(B, verify_width).reshape(-1).contiguous()
        row_reqs_p = torch.arange(B, dtype=torch.int32, device=device).unsqueeze(1).expand(B, ops.DRAFT_BLOCK_SIZE).reshape(-1).contiguous()
        apply_logits_mask_penalties_sharded(
            tight_2d, vocab_begin=0, row_requests=row_reqs_t, banned_tokens=banned, banned_fill_value=float("-inf")
        )
        apply_logits_mask_penalties_sharded(
            padded_2d, vocab_begin=0, row_requests=row_reqs_p, banned_tokens=banned, banned_fill_value=float("-inf")
        )

        tk = torch.full((B,), 64, dtype=torch.int32, device=device)
        tp_t = torch.full((B,), 0.9, dtype=torch.float32, device=device)
        mp_t = torch.full((B,), 0.02, dtype=torch.float32, device=device)
        f_acc_t = torch.zeros((B,), dtype=torch.int32, device=device)
        f_nxt_t = torch.zeros((B,), dtype=torch.int32, device=device)
        f_ctr_t = torch.full((B,), 23, dtype=torch.int64, device=device)
        verify_accept_filtered_step(
            hx_handle=-1, tp=1, target_logits=tight_2d, query_spans=spans_tight,
            draft_tokens=dt_tight, device_req_count=req_cnt,
            temperatures=temps, draft_temperatures=dtemps,
            top_k=tk, top_p=tp_t, min_p=mp_t,
            rng_seed=seeds, rng_counter=f_ctr_t,
            q_stats=q_stats, q_logits=q_tight,
            accepted_counts_out=f_acc_t, next_tokens_out=f_nxt_t,
        )

        f_acc_p = torch.zeros((B,), dtype=torch.int32, device=device)
        f_nxt_p = torch.zeros((B,), dtype=torch.int32, device=device)
        f_ctr_p = torch.full((B,), 23, dtype=torch.int64, device=device)
        verify_accept_filtered_step(
            hx_handle=-1, tp=1, target_logits=padded_2d, query_spans=spans_pad,
            draft_tokens=dt_pad, device_req_count=req_cnt,
            temperatures=temps, draft_temperatures=dtemps,
            top_k=tk, top_p=tp_t, min_p=mp_t,
            rng_seed=seeds, rng_counter=f_ctr_p,
            q_stats=q_stats, q_logits=q_pad,
            accepted_counts_out=f_acc_p, next_tokens_out=f_nxt_p,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(f_acc_t, f_acc_p), f"Filtered accepted mismatch B={B} vw={verify_width}"
        assert torch.equal(f_nxt_t, f_nxt_p), f"Filtered next_token mismatch B={B} vw={verify_width}"
        assert torch.equal(f_ctr_t, f_ctr_p)
        assert not ((f_nxt_t == 0) | (f_nxt_t == 42)).any().item()


@requires_sm90
def test_tight_vs_padded_verify_b512_stochastic_bit_exact() -> None:
    """Explicitly test B=512 stochastic tight verify_width=3,4 vs padded verify_width=5."""
    device = torch.device("cuda:0")
    vocab = ops.VOCAB_SIZE
    B = 512
    for verify_width in (3, 4):
        (
            tight_2d,
            padded_2d,
            spans_tight,
            spans_pad,
            dt_tight,
            dt_pad,
            _q_slab,
            q_stats,
            _argmax,
        ) = _build_verify_parity_fixture(B=B, verify_width=verify_width, vocab=vocab, device=device, seed=900 + verify_width)
        req_cnt = torch.tensor([B], dtype=torch.int32, device=device)
        temps = torch.full((B,), 0.7, dtype=torch.float32, device=device)
        dtemps = torch.full((B,), 0.0, dtype=torch.float32, device=device)
        seeds = torch.arange(B, dtype=torch.int64, device=device)

        acc_t = torch.zeros((B,), dtype=torch.int32, device=device)
        nxt_t = torch.zeros((B,), dtype=torch.int32, device=device)
        ctr_t = torch.zeros((B,), dtype=torch.int64, device=device)
        ops.verify_accept_step(
            hx_handle=-1, tp=1, target_logits=tight_2d, query_spans=spans_tight,
            draft_tokens=dt_tight, device_req_count=req_cnt,
            temperatures=temps, draft_temperatures=dtemps, rng_seed=seeds, rng_counter=ctr_t,
            q_stats=q_stats, q_logits=None, accepted_counts_out=acc_t, next_tokens_out=nxt_t,
        )

        acc_p = torch.zeros((B,), dtype=torch.int32, device=device)
        nxt_p = torch.zeros((B,), dtype=torch.int32, device=device)
        ctr_p = torch.zeros((B,), dtype=torch.int64, device=device)
        ops.verify_accept_step(
            hx_handle=-1, tp=1, target_logits=padded_2d, query_spans=spans_pad,
            draft_tokens=dt_pad, device_req_count=req_cnt,
            temperatures=temps, draft_temperatures=dtemps, rng_seed=seeds, rng_counter=ctr_p,
            q_stats=q_stats, q_logits=None, accepted_counts_out=acc_p, next_tokens_out=nxt_p,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(acc_t, acc_p)
        assert torch.equal(nxt_t, nxt_p)
        assert torch.equal(ctr_t, ctr_p)
        del tight_2d, padded_2d


# ---------------------------------------------------------------------------
# 3. sample_markov parity (K=2,3,4 up to B=512) & early-step speedup
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("B", [1, 8, 32, 64, 128, 256, 512])
def test_markov_draft_step_dspark_depths_2_to_4_parity_up_to_b512(stochastic: bool, B: int) -> None:
    """Packed K={2,3,4} markov_draft_step matches full K=5 bit-exact across B=1..512."""
    device = torch.device("cuda:0")
    tp = 4
    vocab = ops.VOCAB_SIZE
    rank = 256
    W = vocab // tp
    plan = ops.markov_prepare(tp, stochastic)

    g = torch.Generator(device=device)
    g.manual_seed(777 + B + (1000 if stochastic else 0))
    w1 = torch.randn((vocab, rank), generator=g, dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((W, rank), generator=g, dtype=torch.bfloat16, device=device) * 0.02
    base_full = torch.randn((B, ops.DRAFT_BLOCK_SIZE, W), generator=g, dtype=torch.float32, device=device)
    anchors = torch.randint(0, vocab, (B,), generator=g, dtype=torch.int32, device=device)
    req_cnt = torch.tensor([B], dtype=torch.int32, device=device)

    temps = torch.full((B,), 0.7, dtype=torch.float32, device=device) if stochastic else None
    dtemps = torch.full((B,), 0.7, dtype=torch.float32, device=device) if stochastic else None
    seeds = torch.arange(50, 50 + B, dtype=torch.int64, device=device) if stochastic else None
    ctrs = torch.full((B,), 2, dtype=torch.int64, device=device) if stochastic else None
    pos = torch.full((B,), 16, dtype=torch.int32, device=device) if stochastic else None
    q_ws = (
        torch.empty((max(ops.markov_q_workspace_bytes(B), 256),), dtype=torch.uint8, device=device)
        if stochastic
        else None
    )

    ref_draft = torch.zeros((B, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=device)
    ref_qs = torch.zeros((B, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=device) if stochastic else None
    ref_ql = torch.empty((B * ops.DRAFT_BLOCK_SIZE, W), dtype=torch.float32, device=device) if stochastic else None
    ops.markov_draft_step(
        plan_handle=plan, hx_handle=-1,
        base_logits=base_full.reshape(B * ops.DRAFT_BLOCK_SIZE, W).contiguous(),
        w1=w1, w2=w2, anchors=anchors, device_req_count=req_cnt,
        temperatures=temps, draft_temperatures=dtemps,
        rng_seed=seeds, rng_counter=ctrs, anchor_positions=pos,
        skip_last_proposal=False, draft_tokens_out=ref_draft,
        q_stats_out=ref_qs, q_logits_out=ref_ql, q_workspace=q_ws,
        active_steps=ops.DRAFT_BLOCK_SIZE,
    )

    for K in (2, 3, 4):
        packed_base = base_full[:, :K, :].reshape(B * K, W).contiguous()
        out_draft = torch.zeros((B, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=device)
        out_qs = torch.zeros((B, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=device) if stochastic else None
        out_ql = torch.empty((B * ops.DRAFT_BLOCK_SIZE, W), dtype=torch.float32, device=device) if stochastic else None
        ops.markov_draft_step(
            plan_handle=plan, hx_handle=-1,
            base_logits=packed_base,
            w1=w1, w2=w2, anchors=anchors, device_req_count=req_cnt,
            temperatures=temps, draft_temperatures=dtemps,
            rng_seed=seeds, rng_counter=ctrs, anchor_positions=pos,
            skip_last_proposal=False, draft_tokens_out=out_draft,
            q_stats_out=out_qs, q_logits_out=out_ql, q_workspace=q_ws,
            active_steps=K,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_draft[:, :K], ref_draft[:, :K]), (
            f"Markov tokens mismatch stoch={stochastic} B={B} K={K}"
        )
        # Trailing slots K..4 filled with anchor token.
        assert torch.equal(out_draft[:, K:], anchors.unsqueeze(1).expand(B, ops.DRAFT_BLOCK_SIZE - K))
        if stochastic:
            assert ref_qs is not None and out_qs is not None
            assert ref_ql is not None and out_ql is not None
            assert torch.equal(out_qs[:, :K, :], ref_qs[:, :K, :])
            assert torch.equal(
                out_ql.view(B, ops.DRAFT_BLOCK_SIZE, W)[:, :K, :],
                ref_ql.view(B, ops.DRAFT_BLOCK_SIZE, W)[:, :K, :],
            )


@requires_sm90
def test_markov_early_step_speedup_dspark2_vs_dspark4() -> None:
    """K=2 (DSpark-2) executes strictly faster than K=4 (DSpark-4) under CUDA Graph replay at B=128."""
    device = torch.device("cuda:0")
    tp = 4
    vocab = ops.VOCAB_SIZE
    W = vocab // tp
    B = 128
    plan = ops.markov_prepare(tp, False)
    w1 = torch.randn((vocab, 256), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((W, 256), dtype=torch.bfloat16, device=device) * 0.02
    anchors = torch.randint(0, vocab, (B,), dtype=torch.int32, device=device)
    req_cnt = torch.tensor([B], dtype=torch.int32, device=device)
    draft_out = torch.zeros((B, 5), dtype=torch.int32, device=device)

    timings: dict[int, float] = {}
    for K in (2, 3, 4):
        base = torch.randn((B * K, W), dtype=torch.float32, device=device)
        for _ in range(5):
            ops.markov_draft_step(
                plan_handle=plan, hx_handle=-1, base_logits=base, w1=w1, w2=w2, anchors=anchors,
                device_req_count=req_cnt, temperatures=None, draft_temperatures=None,
                rng_seed=None, rng_counter=None, anchor_positions=None, skip_last_proposal=False,
                draft_tokens_out=draft_out, q_stats_out=None, q_logits_out=None, q_workspace=None,
                active_steps=K,
            )
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.markov_draft_step(
                plan_handle=plan, hx_handle=-1, base_logits=base, w1=w1, w2=w2, anchors=anchors,
                device_req_count=req_cnt, temperatures=None, draft_temperatures=None,
                rng_seed=None, rng_counter=None, anchor_positions=None, skip_last_proposal=False,
                draft_tokens_out=draft_out, q_stats_out=None, q_logits_out=None, q_workspace=None,
                active_steps=K,
            )
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(50):
            g.replay()
        ev1.record()
        torch.cuda.synchronize(device)
        timings[K] = ev0.elapsed_time(ev1) * 1000.0 / 50.0

    assert timings[2] < timings[3] < timings[4], f"Expected K=2 < K=3 < K=4, got {timings}"
    assert timings[2] < timings[4] * 0.65, f"Expected >=35% early-step speedup for K=2 vs K=4, got {timings}"


@requires_sm90
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 GPUs for TP2 NVLink HX")
def test_markov_tp2_nvlink_parity_b1_to_b512() -> None:
    """Real 2-GPU NVLink HX markov_draft_step matches TP1 bit-exact across B=1..512, K=2,3,4."""
    vocab, rank, tp = ops.VOCAB_SIZE, 256, 2
    W = vocab // tp
    max_b = 512
    hx_rows = max_b * 16

    with torch.cuda.device(0):
        h0 = ops.hx_create(0, tp, hx_rows, use_ipc=False)
    with torch.cuda.device(1):
        h1 = ops.hx_create(1, tp, hx_rows, use_ipc=False)
    try:
        all_blobs = torch.cat([ops.hx_export_blob(h0), ops.hx_export_blob(h1)], dim=0)
        ops.hx_import_blobs(h0, all_blobs)
        ops.hx_import_blobs(h1, all_blobs)
        ops.hx_prepare(h0)
        ops.hx_prepare(h1)

        with torch.cuda.device(0):
            pg0 = ops.markov_prepare(tp, False)
            ps0 = ops.markov_prepare(tp, True)
            pg_ref = ops.markov_prepare(1, False)
            ps_ref = ops.markov_prepare(1, True)
        with torch.cuda.device(1):
            pg1 = ops.markov_prepare(tp, False)
            ps1 = ops.markov_prepare(tp, True)

        w1_0 = torch.randn((vocab, rank), dtype=torch.bfloat16, device="cuda:0") * 0.02
        w2_full = torch.randn((vocab, rank), dtype=torch.bfloat16, device="cuda:0") * 0.02
        w1_1 = w1_0.to("cuda:1")
        w2_0 = w2_full[:W].contiguous()
        w2_1 = w2_full[W:].to("cuda:1").contiguous()

        for stoch in (False, True):
            for B in (1, 16, 128, 512):
                for K in (2, 3, 4):
                    base_full = torch.randn((B * K, vocab), dtype=torch.float32, device="cuda:0")
                    anc0 = torch.randint(0, vocab, (B,), dtype=torch.int32, device="cuda:0")
                    rc0 = torch.tensor([B], dtype=torch.int32, device="cuda:0")
                    t0 = torch.full((B,), 0.7, dtype=torch.float32, device="cuda:0") if stoch else None
                    s0 = torch.arange(B, dtype=torch.int64, device="cuda:0") if stoch else None
                    c0 = torch.zeros((B,), dtype=torch.int64, device="cuda:0") if stoch else None
                    pos0 = torch.full((B,), 16, dtype=torch.int32, device="cuda:0") if stoch else None
                    ref_out = torch.zeros((B, 5), dtype=torch.int32, device="cuda:0")
                    with torch.cuda.device(0):
                        ops.markov_draft_step(
                            plan_handle=ps_ref if stoch else pg_ref, hx_handle=-1,
                            base_logits=base_full, w1=w1_0, w2=w2_full, anchors=anc0,
                            device_req_count=rc0, temperatures=t0, draft_temperatures=t0,
                            rng_seed=s0, rng_counter=c0, anchor_positions=pos0,
                            skip_last_proposal=False, draft_tokens_out=ref_out,
                            q_stats_out=None, q_logits_out=None, q_workspace=None, active_steps=K,
                        )
                    b0_s = base_full[:, :W].contiguous()
                    b1_s = base_full[:, W:].to("cuda:1").contiguous()
                    anc1 = anc0.to("cuda:1")
                    rc1 = rc0.to("cuda:1")
                    t1 = t0.to("cuda:1") if stoch else None
                    s1 = s0.to("cuda:1") if stoch else None
                    c1 = c0.to("cuda:1") if stoch else None
                    pos1 = pos0.to("cuda:1") if stoch else None
                    out0 = torch.zeros((B, 5), dtype=torch.int32, device="cuda:0")
                    out1 = torch.zeros((B, 5), dtype=torch.int32, device="cuda:1")
                    torch.cuda.synchronize(0)
                    torch.cuda.synchronize(1)
                    with torch.cuda.device(0):
                        ops.markov_draft_step(
                            plan_handle=ps0 if stoch else pg0, hx_handle=h0,
                            base_logits=b0_s, w1=w1_0, w2=w2_0, anchors=anc0,
                            device_req_count=rc0, temperatures=t0, draft_temperatures=t0,
                            rng_seed=s0, rng_counter=c0, anchor_positions=pos0,
                            skip_last_proposal=False, draft_tokens_out=out0,
                            q_stats_out=None, q_logits_out=None, q_workspace=None, active_steps=K,
                        )
                    with torch.cuda.device(1):
                        ops.markov_draft_step(
                            plan_handle=ps1 if stoch else pg1, hx_handle=h1,
                            base_logits=b1_s, w1=w1_1, w2=w2_1, anchors=anc1,
                            device_req_count=rc1, temperatures=t1, draft_temperatures=t1,
                            rng_seed=s1, rng_counter=c1, anchor_positions=pos1,
                            skip_last_proposal=False, draft_tokens_out=out1,
                            q_stats_out=None, q_logits_out=None, q_workspace=None, active_steps=K,
                        )
                    torch.cuda.synchronize(0)
                    torch.cuda.synchronize(1)
                    assert torch.equal(out0, out1.to("cuda:0"))
                    assert torch.equal(out0, ref_out)
    finally:
        ops.hx_close(h0)
        ops.hx_close(h1)


# ---------------------------------------------------------------------------
# 4. precapture_engine_cuda_graphs(spec_widths=(4, 3, 2)) + 50-replay determinism
# ---------------------------------------------------------------------------


class _MiniTightVerifyModel(torch.nn.Module):
    """Lightweight deterministic GPU model exercising real SM90 Sparse MLA inside Verify precapture."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        ws: DeepSeekV41Workspace,
        *,
        tp_size: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.ws = ws
        self.tp_size = tp_size
        self.heads = 64 // tp_size
        self.mla_backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
        self.device = device
        self.seen_verify_row_counts: list[int] = []

        g = torch.Generator(device=device)
        g.manual_seed(42)
        self.lm_head = SimpleNamespace(
            weight=(torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g, dtype=torch.bfloat16, device=device) * 0.05)
        )
        self._native_bf16_lm_head_weight = self.lm_head.weight
        self.engram = SimpleNamespace(enabled=False, n_hash_cols=0, head_dim=0)
        self._q_proj = torch.randn((cfg.hidden_size, self.heads * 512), generator=g, dtype=torch.bfloat16, device=device) * 0.02
        self._o_proj = torch.randn((self.heads * 512, cfg.hidden_size), generator=g, dtype=torch.bfloat16, device=device) * 0.02
        self._sink = torch.zeros((self.heads,), dtype=torch.float32, device=device)
        self._rope = torch.zeros((cfg.max_position_embeddings, 64), dtype=torch.float32, device=device)
        self._rope[:, :32] = 1.0
        self._emb = torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g, dtype=torch.bfloat16, device=device) * 0.1
        self._w1 = torch.zeros((cfg.vocab_size, cfg.dspark_markov_rank), dtype=torch.bfloat16, device=device)
        self._w2 = torch.zeros((cfg.vocab_size, cfg.dspark_markov_rank), dtype=torch.bfloat16, device=device)
        self.draft = SimpleNamespace(
            forward=self.forward_draft,
            compute_sharded_base_logits=self.compute_sharded_base_logits,
            markov_w1_weight=lambda: self._w1,
            markov_w2_weight_shard=lambda _r, _tp: self._w2,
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
        static_engram_inputs: Any = None,
        member_media_spans: Any = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (positions, engram_ref, engram_staging, static_engram_inputs, member_media_spans, apply_final_norm)
        t = int(input_ids.shape[0])
        mode_str = getattr(step_meta, "mode", "decode")
        if mode_str == "verify":
            self.seen_verify_row_counts.append(t)
        h = self._emb.index_select(0, input_ids.clamp(0, self.cfg.vocab_size - 1))
        swa_meta = step_meta.swa_metadata
        q = (h @ self._q_proj).view(t, self.heads, 512)
        out = torch.empty_like(q)
        mode_id = ops.MLA_MODE_VERIFY if mode_str == "verify" else ops.MLA_MODE_DECODE
        topk_pos = torch.zeros((t, 512), dtype=torch.int32, device=self.device)
        topk_cnt = torch.ones((t,), dtype=torch.int32, device=self.device)
        for lid, cr in enumerate(self.cfg.compress_ratios):
            mla_cache = self.ws.mla_latent_caches.get(lid) if cr > 0 else None
            self.mla_backend._dispatch(
                mode=mode_id, q=q, swa_cache=self.ws.swa_rings[lid], mla_cache=mla_cache,
                swa_metadata=swa_meta, mla_metadata=None, topk_indices=None, compress_ratio=cr,
                attn_sink=self._sink, output=out, rope=self._rope,
                layer_group="early" if lid < 2 else "late", use_prefill_staging=False,
                topk_positions=topk_pos if cr > 0 else None, topk_counts=topk_cnt if cr > 0 else None,
            )
        h = h + (out.view(t, -1) @ self._o_proj)
        return h, (h if capture_dspark_aux else None)

    def forward_draft(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any) -> torch.Tensor:
        _ = positions
        t = int(input_ids.shape[0])
        h = self._emb.index_select(0, input_ids.clamp(0, self.cfg.vocab_size - 1))
        q = (h @ self._q_proj).view(t, self.heads, 512)
        out = torch.empty_like(q)
        self.mla_backend._dispatch(
            mode=ops.MLA_MODE_MTP, q=q, swa_cache=self.ws.swa_rings[-1], mla_cache=None,
            swa_metadata=step_meta.swa_metadata, mla_metadata=None, topk_indices=None,
            compress_ratio=0, attn_sink=self._sink, output=out, rope=self._rope,
            layer_group="draft", use_prefill_staging=False,
        )
        return h + (out.view(t, -1) @ self._o_proj)

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden @ self.lm_head.weight.t()).float()

    compute_sharded_logits_from_hidden = compute_sharded_logits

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


@pytest.mark.slow
@requires_sm90
def test_precapture_spec_widths_4_3_2_tight_and_50_replay_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`precapture_engine_cuda_graphs` with `spec_widths=(4, 3, 2)` captures tight graphs & is 50-replay deterministic."""
    device = torch.device("cuda:0")
    cfg = _mini_cfg(max_seqs=32, vocab_size=1024)
    ws = DeepSeekV41Workspace(cfg, max_seqs=32, max_batch_tokens=2048, device=device)
    for lid, cr in ((2, 2), (3, 1)):
        ws.mla_latent_caches[lid] = torch.zeros((4, (64 // cr) * 288), dtype=torch.uint8, device=device)
        ws.index_k_caches[lid] = torch.zeros((4, (64 // cr) * 68), dtype=torch.uint8, device=device)

    model = _MiniTightVerifyModel(cfg, ws, tp_size=4, device=device)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(device=device)

    bucket_sizes = [1, 4, 8, 16, 32]
    buckets = [
        StepBucket(mode=ExecMode.DECODE, rows=bucket_sizes, contexts=[]),
        StepBucket(mode=ExecMode.SPEC_VERIFY, rows=bucket_sizes, contexts=[]),
        StepBucket(mode=ExecMode.SPEC_DRAFT, rows=bucket_sizes, contexts=[]),
    ]
    runner.register_buckets(buckets)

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
        _, _, misses_before = _plan_cache_stats()
        captured = precapture_engine_cuda_graphs(
            engine, buckets, spec_widths=(4, 3, 2), temperatures=(0.0,)
        )
        _, _, misses_after = _plan_cache_stats()

        # 5 buckets x 3 regimes x 3 verify_widths (5,4,3) = 45 verify
        # + 5 buckets x 3 regimes = 15 decode
        # + 5 buckets x 3 spec_widths = 15 draft
        assert captured == 45 + 15 + 15
        assert len(runner._failed_keys) == 0
        assert misses_after == misses_before

        # Check every captured SPEC_VERIFY buffer has exact tight row_cap = bucket * verify_width!
        for b in bucket_sizes:
            for regime in (0, 1, 2):
                # DSpark-4 (verify_width=5) keeps legacy 3-tuple variant
                b5 = runner._static_buffers[(ExecMode.SPEC_VERIFY, b, (regime, False, False))]
                assert b5.verify_width == 5 and b5.row_cap == b * 5
                # DSpark-3 (verify_width=4) uses tight 4-tuple variant
                b4 = runner._static_buffers[(ExecMode.SPEC_VERIFY, b, (regime, False, False, 4))]
                assert b4.verify_width == 4 and b4.row_cap == b * 4
                # DSpark-2 (verify_width=3) uses tight 4-tuple variant
                b3 = runner._static_buffers[(ExecMode.SPEC_VERIFY, b, (regime, False, False, 3))]
                assert b3.verify_width == 3 and b3.row_cap == b * 3

        # Verify spotless cleanup after precapture.
        assert ws.slot_page_counts[:32].sum().item() == 0
        assert (ws.slot_page_table_mla[:32] == -1).all().item()

        # Now run 50 replays across DSpark-2 (vw=3), DSpark-3 (vw=4), and DSpark-4 (vw=5)
        # verifying: (a) ZERO new captures, (b) bit-exact match with eager, (c) 50-replay determinism!
        graphs_before_replays = len(runner._graphs)
        verify_eager = SpecVerifyExecutor(
            cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=None
        )
        B_test = 8
        slots = list(range(B_test))
        for s in slots:
            ws.set_slot_pages(s, KIND_MLA_LATENT, 0, [0, 1])
            ws.set_slot_pages(s, KIND_INDEX_K, 0, [0, 1])

        for vw in (3, 4, 5):
            toks = [[10 + b * 5 + k for k in range(vw)] for b in range(B_test)]
            positions = [12] * B_test
            temps = [0.0] * B_test

            ws.reset_slots_batch(slots, valid_start=12, reset_page_tables=False)
            snap = ws.snapshot_slots_for_capture(slots)

            eager_out = verify_eager.execute(
                member_slots=slots, member_positions=positions, member_tokens=toks, temperatures=temps
            )

            first_graph_out = None
            for rep in range(50):
                ws.restore_slots_from_capture(snap)
                g_out = verify_exec.execute(
                    member_slots=slots, member_positions=positions, member_tokens=toks, temperatures=temps
                )
                if first_graph_out is None:
                    first_graph_out = g_out
                    assert g_out.accepted_counts == eager_out.accepted_counts
                    assert g_out.next_tokens == eager_out.next_tokens
                    assert g_out.emitted_tokens_per_req == eager_out.emitted_tokens_per_req
                    assert g_out.committed_positions == eager_out.committed_positions
                else:
                    assert g_out.accepted_counts == first_graph_out.accepted_counts, f"Replay {rep} drift (vw={vw})"
                    assert g_out.next_tokens == first_graph_out.next_tokens, f"Replay {rep} drift (vw={vw})"
                    assert g_out.committed_positions == first_graph_out.committed_positions

        assert len(runner._graphs) == graphs_before_replays, "Unexpected online recapture during replays"
    finally:
        runner.clear()
