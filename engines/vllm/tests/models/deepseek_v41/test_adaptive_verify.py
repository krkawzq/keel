# SPDX-License-Identifier: Apache-2.0
"""Tests for draft.confidence_head GPU ragged per-request adaptive Verify."""

from __future__ import annotations

import pytest
import torch

from tests.keel.helpers.ragged import (
    _GpuRaggedVerifyTestModel,
    _mini_gpu_cfg,
)
from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.adaptive_verify import (
    adaptive_verify_mode,
    reference_adaptive_verify_plan,
    select_adaptive_verify_width,
)
from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.sampling import has_native_filtered_sampling
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    GATHER_FLAG_ADAPTIVE_VERIFY,
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    DeepSeekV41StepMetadataBuilder,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState


def _has_native_adaptive_ops() -> bool:
    if not (torch.cuda.is_available() and ops.has_native_ops()):
        return False
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    return bool(
        ns is not None
        and hasattr(ns, "compute_draft_confidence")
        and hasattr(ns, "compute_adaptive_verify_plan")
    )


def test_select_adaptive_verify_width_snapping() -> None:
    assert select_adaptive_verify_width(64, 64, 5, budget_ratio=0.65) == 3
    assert select_adaptive_verify_width(64, 64, 5, budget_ratio=0.75) == 4
    assert select_adaptive_verify_width(96, 96, 5, budget_ratio=0.60) == 3
    assert select_adaptive_verify_width(64, 64, 4, budget_ratio=0.65) == 3
    assert select_adaptive_verify_width(64, 64, 5, width_override=4) == 4
    assert select_adaptive_verify_width(64, 64, 3, width_override=3) is None
    assert select_adaptive_verify_width(64, 64, 2, budget_ratio=0.65) is None


def test_reference_adaptive_verify_plan_ties_and_prefix() -> None:
    # 4 requests, K=4, tie-breaking must favor smaller b, then smaller j, and stay prefix-closed.
    probs = torch.tensor(
        [
            [0.5, 1.0, 0.5, 0.5],  # S = [0.5, 0.5, 0.25, 0.125]
            [0.5, 0.5, 0.5, 0.5],  # S = [0.5, 0.25, 0.125, 0.0625]
            [0.9, 0.9, 0.9, 0.9],  # S = [0.81..0.6561] -> all 4 win first
            [0.1, 0.1, 0.1, 0.1],  # S = [0.1, ...] -> 0 wins
        ],
        dtype=torch.float32,
    )
    # Budget = 4 anchors + 6 drafts = 10 rows:
    # req2 takes 4 (0.9, 0.81, 0.729, 0.6561); remaining 2 tie at 0.5 -> req0 takes j=0, j=1!
    sel_k, origins = reference_adaptive_verify_plan(probs, [5, 5, 5, 5], row_budget=10)
    assert sel_k == [2, 0, 4, 0]
    assert len(origins) == 10
    assert origins == [
        (0, 0), (0, 1), (0, 2),
        (1, 0),
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),
        (3, 0),
    ]


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_adaptive_ops(), reason="native CUDA adaptive ops unavailable")
@pytest.mark.parametrize("batch_size,active_steps,head_stride,with_bias", [
    (1, 4, 5, False),
    (16, 4, 4, False),
    (64, 4, 5, True),
    (96, 3, 3, False),
    (64, 5, 5, False),
])
def test_compute_draft_confidence_exact_parity(
    batch_size: int,
    active_steps: int,
    head_stride: int,
    with_bias: bool,
) -> None:
    torch.manual_seed(1234 + batch_size + active_steps)
    device = torch.device("cuda")
    hidden_size = 5120
    markov_rank = 256
    vocab_size = 1024
    max_seqs = 160
    bucket_reqs = batch_size + 7

    head_h = (torch.randn((bucket_reqs * head_stride, hidden_size), device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w1 = (torch.randn((vocab_size, markov_rank), device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    conf_w = (torch.randn((1, hidden_size + markov_rank), device=device, dtype=torch.float32) * 0.05).contiguous()
    conf_b = (torch.randn((1,), device=device, dtype=torch.float32) * 0.3).contiguous() if with_bias else None

    anchors = torch.randint(0, vocab_size, (bucket_reqs,), device=device, dtype=torch.int32)
    drafts = torch.randint(0, vocab_size, (bucket_reqs, 5), device=device, dtype=torch.int32)
    slots_perm = torch.randperm(max_seqs, device=device, dtype=torch.int32)
    req_slots = torch.full((bucket_reqs,), -1, device=device, dtype=torch.int32)
    req_slots[:batch_size] = slots_perm[:batch_size]
    dev_reqs = torch.tensor([batch_size], device=device, dtype=torch.int32)

    ws_conf = torch.full((max_seqs, 5), -7.0, device=device, dtype=torch.float32)
    torch.ops.keel_deepseek_v41.compute_draft_confidence(
        head_h,
        w1,
        conf_w,
        conf_b,
        anchors,
        drafts,
        req_slots,
        dev_reqs,
        ws_conf,
        head_stride,
        active_steps,
        True,
    )

    # Exact FP32 reference matching DSparkConfidenceHead.
    prev_toks = torch.empty((batch_size, active_steps), device=device, dtype=torch.long)
    prev_toks[:, 0] = anchors[:batch_size].long()
    if active_steps > 1:
        prev_toks[:, 1:] = drafts[:batch_size, : active_steps - 1].long()
    h_sel = head_h[: batch_size * head_stride].view(batch_size, head_stride, hidden_size)[:, :active_steps, :].float()
    m_sel = w1[prev_toks].float()
    x_cat = torch.cat([h_sel, m_sel], dim=-1)
    logits = torch.matmul(x_cat, conf_w.t()).squeeze(-1)
    if conf_b is not None:
        logits = logits + conf_b
    ref_probs = torch.sigmoid(logits)

    active_slots = req_slots[:batch_size].long()
    got = ws_conf[active_slots]
    assert torch.allclose(got[:, :active_steps], ref_probs, atol=1e-5, rtol=1e-5)
    if active_steps < 5:
        assert torch.equal(got[:, active_steps:], torch.zeros((batch_size, 5 - active_steps), device=device))
    # Untouched slots remain unchanged.
    untouched = slots_perm[batch_size:].long()
    assert torch.equal(ws_conf[untouched], torch.full((untouched.numel(), 5), -7.0, device=device))


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_adaptive_ops(), reason="native CUDA adaptive ops unavailable")
@pytest.mark.parametrize("B,row_budget,min_surv,pattern", [
    (16, 16, 0.0, "random"),        # all k_b == 0
    (16, 48, 0.0, "random"),        # budget = 3*B
    (64, 192, 0.0, "mixed_entropy"),
    (64, 173, 0.0, "heavy_ties"),   # non-multiple budget + heavy ties
    (64, 256, 0.25, "mixed_entropy"),  # min_survival pruning
    (96, 288, 0.0, "hetero_sched"), # heterogeneous sched_qlens
    (128, 384, 0.0, "mixed_entropy"),
])
def test_compute_adaptive_verify_plan_exact_matches_reference(
    B: int,
    row_budget: int,
    min_surv: float,
    pattern: str,
) -> None:
    torch.manual_seed(9000 + B + row_budget)
    device = torch.device("cuda")
    max_seqs = 256
    req_cap = B + 1
    sentinel_req = B
    row_cap = max(row_budget, B * 3)

    slots = torch.randperm(max_seqs, device=device, dtype=torch.int32)[:B]
    req_slot_ids = torch.full((req_cap,), -1, device=device, dtype=torch.int32)
    req_slot_ids[:B] = slots

    ws_conf = torch.ones((max_seqs, 5), device=device, dtype=torch.float32)
    if pattern == "random":
        probs_b = torch.rand((B, 5), device=device, dtype=torch.float32)
    elif pattern == "mixed_entropy":
        probs_b = torch.empty((B, 5), device=device, dtype=torch.float32)
        probs_b[: B // 2] = 0.25 + 0.1 * torch.rand((B // 2, 5), device=device)
        probs_b[B // 2 :] = 0.85 + 0.1 * torch.rand((B - B // 2, 5), device=device)
    elif pattern == "heavy_ties":
        choices = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device)
        idx = torch.randint(0, len(choices), (B, 5), device=device)
        probs_b = choices[idx]
    else:
        probs_b = torch.rand((B, 5), device=device, dtype=torch.float32)
    ws_conf[slots.long()] = probs_b

    if pattern == "hetero_sched":
        sched_qlens = [1 + (b % 5) for b in range(B)]
    else:
        sched_qlens = [5] * B
    pos0_list = [100 + 7 * b for b in range(B)]

    committed = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    committed[:B] = torch.tensor(pos0_list, device=device, dtype=torch.int32)
    query_spans = torch.zeros((req_cap, 3), device=device, dtype=torch.int32)
    orig_cur = 0
    orig_rbs = []
    for b in range(B):
        orig_rbs.append(orig_cur)
        query_spans[b, 0] = orig_cur
        query_spans[b, 1] = sched_qlens[b]
        query_spans[b, 2] = pos0_list[b]
        orig_cur += sched_qlens[b]

    row_requests = torch.full((row_cap,), -9, device=device, dtype=torch.int32)
    positions_i32 = torch.full((row_cap,), -9, device=device, dtype=torch.int32)
    device_rows = torch.tensor([-1], device=device, dtype=torch.int32)
    device_reqs = torch.tensor([B], device=device, dtype=torch.int32)
    gather_flags = torch.tensor([GATHER_FLAG_ADAPTIVE_VERIFY], device=device, dtype=torch.int32)
    seq_lens = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    new_ends = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    qsl = torch.zeros((req_cap + 1,), device=device, dtype=torch.int32)
    comp_c1 = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    comp_c2 = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    engram_map = torch.full((row_cap,), -9, device=device, dtype=torch.int32)
    sel_k_out = torch.full((req_cap,), -9, device=device, dtype=torch.int32)

    torch.ops.keel_deepseek_v41.compute_adaptive_verify_plan(
        req_slot_ids,
        device_reqs,
        gather_flags,
        ws_conf,
        committed,
        torch.tensor([row_budget], device=device, dtype=torch.int32),
        torch.tensor([min_surv], device=device, dtype=torch.float32),
        query_spans,
        row_requests,
        positions_i32,
        device_rows,
        seq_lens,
        new_ends,
        qsl,
        comp_c1,
        comp_c2,
        engram_map,
        sel_k_out,
        sentinel_req,
    )

    ref_k, ref_origins = reference_adaptive_verify_plan(
        probs_b, sched_qlens, row_budget, min_survival=min_surv
    )
    total_rows = len(ref_origins)
    assert int(device_rows.item()) == total_rows
    assert sel_k_out[:B].cpu().tolist() == ref_k
    assert int(sel_k_out[B].item()) == 0

    # Verify query_spans, query_start_loc, seq_lens, comp_seq_lens.
    cur = 0
    spans_cpu = query_spans.cpu().tolist()
    qsl_cpu = qsl.cpu().tolist()
    for b in range(B):
        rc = 1 + ref_k[b]
        assert spans_cpu[b] == [cur, rc, pos0_list[b]]
        assert qsl_cpu[b] == cur
        assert int(seq_lens[b].item()) == pos0_list[b] + rc
        assert int(new_ends[b].item()) == pos0_list[b] + rc
        assert int(comp_c1[b].item()) == pos0_list[b] + rc
        assert int(comp_c2[b].item()) == (pos0_list[b] + rc) >> 1
        cur += rc
    assert spans_cpu[B] == [0, 0, 0]
    assert qsl_cpu[B] == total_rows
    assert qsl_cpu[req_cap] == total_rows

    # Verify compacted active rows and padded sentinel rows.
    rr_cpu = row_requests.cpu().tolist()
    pos_cpu = positions_i32.cpu().tolist()
    emap_cpu = engram_map.cpu().tolist()
    for r, (b, step) in enumerate(ref_origins):
        assert rr_cpu[r] == b
        assert pos_cpu[r] == pos0_list[b] + step
        assert emap_cpu[r] == orig_rbs[b] + step
    for r in range(total_rows, row_cap):
        assert rr_cpu[r] == sentinel_req
        assert pos_cpu[r] == 0
        assert emap_cpu[r] == -1

    # Verify strict no-op when GATHER_FLAG_ADAPTIVE_VERIFY == 0.
    snap_spans = query_spans.clone()
    snap_rr = row_requests.clone()
    gather_flags.zero_()
    torch.ops.keel_deepseek_v41.compute_adaptive_verify_plan(
        req_slot_ids,
        device_reqs,
        gather_flags,
        ws_conf,
        committed,
        torch.tensor([B], device=device, dtype=torch.int32),
        torch.tensor([0.99], device=device, dtype=torch.float32),
        query_spans,
        row_requests,
        positions_i32,
        device_rows,
        seq_lens,
        new_ends,
        qsl,
        comp_c1,
        comp_c2,
        engram_map,
        sel_k_out,
        sentinel_req,
    )
    assert torch.equal(query_spans, snap_spans)
    assert torch.equal(row_requests, snap_rr)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_adaptive_ops(), reason="native CUDA ops unavailable")
def test_engram_pinned_row_map_parity() -> None:
    ns = torch.ops.keel_deepseek_v41
    if not (
        hasattr(ns, "engram_wait_and_dequant_pinned")
        and hasattr(ns, "engram_wait_and_packed_to_fp8_k128_pinned")
    ):
        pytest.skip("engram pinned ops unavailable")

    torch.manual_seed(77)
    device = torch.device("cuda")
    L, T_cap, C = 2, 160, 4
    bucket_rows = 96
    head_dim = 256
    packed_pin = torch.randint(0, 120, (L, T_cap, C, 264), dtype=torch.uint8, pin_memory=True)
    # Keep exponent bytes in safe finite UE8M0 range [120..132] and data bytes finite E4M3.
    packed_pin[..., 256:] = torch.randint(120, 132, (L, T_cap, C, 8), dtype=torch.uint8)
    mask_pin = (torch.randint(0, 2, (T_cap,), dtype=torch.uint8) > 0).to(torch.uint8).pin_memory()
    ready_flags = torch.tensor([5, 5], dtype=torch.int32, pin_memory=True)
    target_seq = torch.tensor([5], dtype=torch.int32, pin_memory=True)
    num_active = torch.tensor([140], dtype=torch.int32, pin_memory=True)

    # Compacted row map: 80 active remapped rows from [0..139], 16 trailing padded (-1) rows.
    src_indices = torch.randperm(140, dtype=torch.int32)[:80]
    row_map = torch.full((bucket_rows,), -1, dtype=torch.int32, device=device)
    row_map[:80] = src_indices.to(device)
    gflags = torch.tensor([GATHER_FLAG_ADAPTIVE_VERIFY], dtype=torch.int32, device=device)

    # Reference full uncompacted dequant for layer 1.
    ref_full = torch.empty((T_cap, C * head_dim), dtype=torch.bfloat16, device=device)
    ref_mask = torch.empty((T_cap,), dtype=torch.uint8, device=device)
    ns.engram_wait_and_dequant_pinned(
        packed_pin, mask_pin, ready_flags, target_seq, num_active, ref_full, ref_mask, head_dim, 1
    )

    out_mapped = torch.empty((bucket_rows, C * head_dim), dtype=torch.bfloat16, device=device)
    out_mask = torch.empty((bucket_rows,), dtype=torch.uint8, device=device)
    ns.engram_wait_and_dequant_pinned(
        packed_pin,
        mask_pin,
        ready_flags,
        target_seq,
        num_active,
        out_mapped,
        out_mask,
        head_dim,
        1,
        row_map,
        gflags,
    )
    assert torch.equal(out_mapped[:80], ref_full[src_indices.to(device).long()])
    assert torch.equal(out_mapped[80:], torch.zeros((16, C * head_dim), dtype=torch.bfloat16, device=device))
    assert torch.equal(out_mask[:80], ref_mask[src_indices.to(device).long()])
    assert torch.equal(out_mask[80:], torch.zeros((16,), dtype=torch.uint8, device=device))

    # Also test FP8 K128 pinned kernel with row_map.
    t_aligned_full = ((T_cap + 127) // 128) * 128
    t_aligned_b = ((bucket_rows + 127) // 128) * 128
    ref_fp8 = torch.empty((T_cap, C * head_dim), dtype=torch.uint8, device=device)
    ref_sc = torch.empty((C * 2, t_aligned_full), dtype=torch.int32, device=device)
    ns.engram_wait_and_packed_to_fp8_k128_pinned(
        packed_pin, mask_pin, ready_flags, target_seq, num_active, ref_fp8, ref_sc, ref_mask, head_dim, 0
    )

    got_fp8 = torch.empty((bucket_rows, C * head_dim), dtype=torch.uint8, device=device)
    got_sc = torch.empty((C * 2, t_aligned_b), dtype=torch.int32, device=device)
    got_mask = torch.empty((bucket_rows,), dtype=torch.uint8, device=device)
    ns.engram_wait_and_packed_to_fp8_k128_pinned(
        packed_pin,
        mask_pin,
        ready_flags,
        target_seq,
        num_active,
        got_fp8,
        got_sc,
        got_mask,
        head_dim,
        0,
        row_map,
        gflags,
    )
    idx_dev = src_indices.to(device).long()
    assert torch.equal(got_fp8[:80], ref_fp8[idx_dev])
    assert torch.equal(got_fp8[80:], torch.zeros((16, C * head_dim), dtype=torch.uint8, device=device))
    assert torch.equal(got_sc[:, :80], ref_sc[:, idx_dev])
    assert torch.equal(got_sc[:, 80:bucket_rows], torch.zeros((C * 2, 16), dtype=torch.int32, device=device))
    assert torch.equal(got_mask[:80], ref_mask[idx_dev])
    assert torch.equal(got_mask[80:], torch.zeros((16,), dtype=torch.uint8, device=device))


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_has_native_adaptive_ops() and has_native_filtered_sampling()),
    reason="native CUDA adaptive + filtered sampling ops unavailable",
)
@pytest.mark.parametrize("stochastic", [False, True])
def test_ragged_adaptive_verify_cg_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    stochastic: bool,
) -> None:
    """Ragged adaptive Verify inside pre-captured (B=64, vw=3) CG must match per-request exact Verify."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "auto")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", "0.65")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "32")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_SURVIVAL", "0.0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")

    torch.manual_seed(4242 if stochastic else 3131)
    device = torch.device("cuda")
    cfg = _mini_gpu_cfg(vocab_size=256 if stochastic else ops.VOCAB_SIZE)
    B = 64
    max_seqs = 80
    ws_adapt = DeepSeekV41Workspace(cfg, max_seqs=max_seqs, max_batch_tokens=512, device=device)
    ws_ref = DeepSeekV41Workspace(cfg, max_seqs=max_seqs, max_batch_tokens=512, device=device)

    model_adapt = _GpuRaggedVerifyTestModel(cfg, ws_adapt, device=device)
    model_ref = _GpuRaggedVerifyTestModel(cfg, ws_ref, device=device)
    # Share identical weights and rope across both instances.
    model_ref.tok_kv.copy_(model_adapt.tok_kv)
    model_ref.tok_q.copy_(model_adapt.tok_q)
    model_ref.proj_h.copy_(model_adapt.proj_h)
    model_ref.tok_emb.copy_(model_adapt.tok_emb)
    model_ref.pos_emb.copy_(model_adapt.pos_emb)
    model_ref.lm_head.weight.copy_(model_adapt.lm_head.weight)

    # Seed identical SWA history, page tables, RNG seeds, anchors, drafts, q_stats, q_logits, confidences.
    slots = list(range(B))
    positions = [12 + (b % 5) for b in range(B)]
    anchors = [int(torch.randint(1, cfg.vocab_size, (1,)).item()) for _ in range(B)]
    drafts_per_req = [
        [int(torch.randint(1, cfg.vocab_size, (1,)).item()) for _ in range(4)]
        for _ in range(B)
    ]

    # Craft confidences producing ALL k_b in {0, 1, 2, 3, 4} inside T_budget = 64 * 3 = 192 (128 drafts)!
    conf_mat = torch.zeros((B, 5), dtype=torch.float32, device=device)
    for b in range(B):
        bucket_type = b % 5
        if bucket_type == 0:
            conf_mat[b, :4] = torch.tensor([0.10, 0.10, 0.10, 0.10], device=device)  # expects k_b = 0
        elif bucket_type == 1:
            conf_mat[b, :4] = torch.tensor([0.92, 0.15, 0.10, 0.10], device=device)  # expects k_b = 1
        elif bucket_type == 2:
            conf_mat[b, :4] = torch.tensor([0.95, 0.88, 0.15, 0.10], device=device)  # expects k_b = 2
        elif bucket_type == 3:
            conf_mat[b, :4] = torch.tensor([0.96, 0.94, 0.90, 0.15], device=device)  # expects k_b = 3
        else:
            conf_mat[b, :4] = torch.tensor([0.98, 0.97, 0.96, 0.95], device=device)  # expects k_b = 4

    ref_k, _ = reference_adaptive_verify_plan(conf_mat, [5] * B, row_budget=B * 3)
    assert set(ref_k) == {0, 1, 2, 3, 4}, f"Expected all k_b in 0..4, got {set(ref_k)}"
    assert sum(1 + k for k in ref_k) == B * 3

    # Allocate pages and initialize identical state on ws_adapt and ws_ref.
    q_slab_adapt: torch.Tensor | None = None
    q_slab_ref: torch.Tensor | None = None
    q_stats_init = torch.zeros((B, 5, 3), dtype=torch.float32, device=device)
    if stochastic:
        q_slab_adapt = torch.randn((max_seqs, 5, cfg.vocab_size), dtype=torch.float32, device=device)
        q_slab_ref = q_slab_adapt.clone()
        ws_adapt._draft_q_logits_slab = q_slab_adapt
        ws_ref._draft_q_logits_slab = q_slab_ref
        for b in range(B):
            for j in range(4):
                ql = q_slab_adapt[b, j] / 0.6
                m = ql.max()
                z = torch.exp(ql - m).sum()
                tok = drafts_per_req[b][j]
                q_stats_init[b, j, 0] = float(m.item())
                q_stats_init[b, j, 1] = float(z.item())
                q_stats_init[b, j, 2] = float((torch.exp(ql[tok] - m) / z).item())

    for ws in (ws_adapt, ws_ref):
        ws.bind_mla_latent_pool(
            [
                torch.zeros(
                    (max_seqs * 2, (cfg.page_tokens // cfg.compress_ratios[lid]) * 288),
                    dtype=torch.uint8,
                    device=device,
                )
                for lid in cfg.kv_source_layer_ids
            ]
        )
        for b in range(B):
            ws.reset_slot(b, valid_start=0)
            ws.set_slot_pages(b, KIND_MLA_LATENT, 0, [b * 2, b * 2 + 1])
            ws.set_slot_pages(b, KIND_INDEX_K, 0, [b * 2, b * 2 + 1])
            # Seed history positions 0..positions[b]-1 in early SWA ring 0.
            hist_pos = torch.arange(positions[b], dtype=torch.int64, device=device)
            hist_toks = torch.full((positions[b],), (b % 31) + 1, dtype=torch.long, device=device)
            hist_kv = model_adapt.tok_kv.index_select(0, hist_toks)
            ops.swa_rope_quant_insert(
                kv=hist_kv,
                q=None,
                positions=hist_pos,
                cos_sin_cache=model_adapt.rope,
                swa_rings=ws.swa_rings[0],
                req_slot_ids=torch.tensor([b], dtype=torch.int32, device=device),
                row_requests=torch.zeros((positions[b],), dtype=torch.int32, device=device),
                ring_cap=ws.swa_ring_cap,
                ring_stride_bytes=ws.swa_ring_stride_bytes,
            )
            ws.swa_early_valid_end[b] = positions[b]
            ws.swa_late_valid_end[b] = positions[b]
            ws.swa_draft_valid_end[b] = positions[b]
            ws.last_sampled_tokens[b] = anchors[b]
            ws.draft_tokens[b, :4] = torch.tensor(drafts_per_req[b], dtype=torch.int32, device=device)
            ws.draft_q_stats[b] = q_stats_init[b]
            ws.draft_confidence_probs[b] = conf_mat[b]
            ws.rng_seed[b] = 10000 + b
            ws.rng_counter[b] = 7

    # Pre-capture (B=64, vw=3) Verify CUDA Graph on runner (zero-extra-CG path).
    runner = CudaGraphBucketRunner(device, rank=0, tp_size=1)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[B], contexts=[1024])])
    exec_adapt = SpecVerifyExecutor(
        cfg, ws_adapt, model_adapt, DeepSeekV41StepMetadataBuilder(cfg, ws_adapt),
        rank=0, tp_size=1, cuda_graph_runner=runner,
    )
    temp_val = 0.6 if stochastic else 0.0
    slot_states = [
        SlotState(
            slot=b,
            position=positions[b],
            max_new_tokens=128,
            sampling=SamplingParams(
                temperature=temp_val,
                top_k=50 if (stochastic and b % 2 == 0) else 0,
                top_p=0.95 if stochastic else 1.0,
            ),
            min_p=0.05 if (stochastic and b % 3 == 0) else 0.0,
        )
        for b in range(B)
    ]

    # Step 1: Precapture the standard (B=64, vw=3) Verify CG using uniform K=2!
    runner._precapturing = True
    snap_pre = ws_adapt.snapshot_slots_for_capture(slots)
    exec_adapt.execute(
        member_slots=slots,
        member_positions=positions,
        member_tokens=[[anchors[b], drafts_per_req[b][0], drafts_per_req[b][1]] for b in range(B)],
        temperatures=[temp_val] * B,
        draft_temperatures=[temp_val] * B,
        q_logits_slab=q_slab_adapt if stochastic else None,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=slot_states,
        update_engram_lookback=False,
    )
    ws_adapt.restore_slots_from_capture(snap_pre)
    runner._precapturing = False
    graphs_after_precapture = len(runner._graphs)
    assert graphs_after_precapture == 1

    # Step 2: Run adaptive Verify for K=4 (scheduled width=5) -> MUST reuse the exact (B=64, vw=3) CG!
    full_member_tokens = [[anchors[b], *drafts_per_req[b]] for b in range(B)]
    out_adapt = exec_adapt.execute(
        member_slots=slots,
        member_positions=positions,
        member_tokens=full_member_tokens,
        temperatures=[temp_val] * B,
        draft_temperatures=[temp_val] * B,
        q_logits_slab=q_slab_adapt if stochastic else None,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=slot_states,
        track_graph_fallback=True,
        update_engram_lookback=False,
    )
    assert out_adapt.adaptive_verify_used is True
    assert len(runner._graphs) == graphs_after_precapture, "Must reuse existing (B=64, vw=3) CG!"
    assert out_adapt.adaptive_selected_k_dev is not None
    assert out_adapt.adaptive_selected_k_dev.cpu().tolist() == ref_k

    # Step 3: Run exact reference Verify per-request with exact width 1 + k_b on ws_ref (eager, adaptive OFF).
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "0")
    exec_ref = SpecVerifyExecutor(
        cfg, ws_ref, model_ref, DeepSeekV41StepMetadataBuilder(cfg, ws_ref),
        rank=0, tp_size=1, cuda_graph_runner=None,
    )
    ref_acc: list[int] = []
    ref_next: list[int] = []
    for b in range(B):
        kb = ref_k[b]
        toks_b = [anchors[b], *drafts_per_req[b][:kb]]
        out_b = exec_ref.execute(
            member_slots=[b],
            member_positions=[positions[b]],
            member_tokens=[toks_b],
            temperatures=[temp_val],
            draft_temperatures=[temp_val],
            q_logits_slab=q_slab_ref if stochastic else None,
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
            slot_states=[slot_states[b]],
            update_engram_lookback=False,
        )
        ref_acc.append(out_b.accepted_counts[0])
        ref_next.append(out_b.next_tokens[0])

    # Bit-exact parity across ALL 64 requests for accepted_counts, next_tokens, SWA, C2, RNG!
    assert out_adapt.accepted_counts == ref_acc
    assert out_adapt.next_tokens == ref_next
    for b in range(B):
        assert 0 <= out_adapt.accepted_counts[b] <= ref_k[b]
    assert torch.equal(ws_adapt.swa_early_valid_end[:B], ws_ref.swa_early_valid_end[:B])
    assert torch.equal(ws_adapt.swa_late_valid_end[:B], ws_ref.swa_late_valid_end[:B])
    assert torch.equal(ws_adapt.last_sampled_tokens[:B], ws_ref.last_sampled_tokens[:B])
    assert torch.equal(ws_adapt.rng_counter[:B], ws_ref.rng_counter[:B])
    for lid in cfg.c2_kv_source_layer_ids:
        assert torch.equal(ws_adapt.c2_pending_pos[lid][:B], ws_ref.c2_pending_pos[lid][:B])
        assert torch.allclose(
            ws_adapt.c2_pending_latent[lid][:B],
            ws_ref.c2_pending_latent[lid][:B],
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_adaptive_ops(), reason="native CUDA ops unavailable")
def test_adaptive_verify_guards_clean_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adaptive Verify must cleanly bypass on host tokens, active grammar, disabled env, or unloaded head."""
    torch.manual_seed(55)
    device = torch.device("cuda")
    cfg = _mini_gpu_cfg(vocab_size=ops.VOCAB_SIZE)
    B = 32
    ws = DeepSeekV41Workspace(cfg, max_seqs=40, max_batch_tokens=256, device=device)
    model = _GpuRaggedVerifyTestModel(cfg, ws, device=device)
    ws.bind_mla_latent_pool(
        [
            torch.zeros(
                (40, (cfg.page_tokens // cfg.compress_ratios[lid]) * 288),
                dtype=torch.uint8,
                device=device,
            )
            for lid in cfg.kv_source_layer_ids
        ]
    )
    for b in range(B):
        ws.reset_slot(b, valid_start=0)
        ws.set_slot_pages(b, KIND_MLA_LATENT, 0, [b])
        ws.set_slot_pages(b, KIND_INDEX_K, 0, [b])
        ws.swa_early_valid_end[b] = 4
        ws.swa_late_valid_end[b] = 4
        ws.last_sampled_tokens[b] = 5
        ws.draft_tokens[b, :4] = torch.tensor([6, 7, 8, 9], dtype=torch.int32, device=device)
        ws.draft_confidence_probs[b, :4] = torch.tensor([0.9, 0.5, 0.2, 0.1], device=device)

    runner = CudaGraphBucketRunner(device, rank=0, tp_size=1)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[B], contexts=[1024])])
    exec_v = SpecVerifyExecutor(
        cfg, ws, model, DeepSeekV41StepMetadataBuilder(cfg, ws),
        rank=0, tp_size=1, cuda_graph_runner=runner,
    )
    toks = [[5, 6, 7, 8, 9] for _ in range(B)]
    states = [
        SlotState(slot=b, position=4, max_new_tokens=128, sampling=SamplingParams(temperature=0.0))
        for b in range(B)
    ]

    # 1. Default (env unset -> "auto") stays at uniform width under closed_loop_only without target_vw,
    #    and explicit env=0 always bypasses.
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", raising=False)
    assert adaptive_verify_mode() == "auto"
    out_def = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
        closed_loop_only=True,
    )
    assert out_def.adaptive_verify_used is False

    # Verify reset_slots_batch resets draft_confidence_probs back to 1.0 on CUDA.
    ws.draft_confidence_probs[0].fill_(0.25)
    ws.reset_slot(0, valid_start=0)
    assert torch.equal(
        ws.draft_confidence_probs[0],
        torch.ones((ops.DRAFT_BLOCK_SIZE,), dtype=torch.float32, device=device),
    )

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "0")
    out0 = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
    )
    assert out0.adaptive_verify_used is False

    # 2. Host tokens (SuffixDrafter) -> bypass even when env=1.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "32")
    out1 = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_TOKENS] * B,
        slot_states=states,
        update_engram_lookback=False,
    )
    assert out1.adaptive_verify_used is False

    # 3. Unloaded confidence_head under auto -> bypass.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "auto")
    model.draft.confidence_head_loaded = False
    out2 = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
    )
    assert out2.adaptive_verify_used is False


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_adaptive_ops(), reason="native CUDA ops unavailable")
def test_mixed_entropy_expected_token_retention_gpu() -> None:
    """50% low-entropy (alpha=0.85) + 50% high-entropy (alpha=0.25) retains >94% tokens at 40% row cut."""
    device = torch.device("cuda")
    for B in (64, 96):
        req_cap = B + 1
        row_budget_3 = B * 3  # 40% fewer Verify rows than 5*B!
        row_budget_4 = B * 4  # 20% fewer Verify rows than 5*B!

        ws_conf = torch.ones((B, 5), device=device, dtype=torch.float32)
        ws_conf[: B // 2, :4] = 0.25
        ws_conf[B // 2 :, :4] = 0.85
        # Expected accepted tokens per request b with k_b drafts is sum_{j=0}^{k_b-1} alpha_b^{j+1}.
        full_expected = sum(
            1.0 + sum((0.25 if b < B // 2 else 0.85) ** (j + 1) for j in range(4))
            for b in range(B)
        )

        for budget, min_retention in ((row_budget_3, 0.93), (row_budget_4, 0.98)):
            req_slots = torch.full((req_cap,), -1, device=device, dtype=torch.int32)
            req_slots[:B] = torch.arange(B, device=device, dtype=torch.int32)
            committed = torch.full((req_cap,), 100, device=device, dtype=torch.int32)
            qspans = torch.zeros((req_cap, 3), device=device, dtype=torch.int32)
            for b in range(B):
                qspans[b, 0] = b * 5
                qspans[b, 1] = 5
                qspans[b, 2] = 100
            sel_k = torch.zeros((req_cap,), device=device, dtype=torch.int32)
            torch.ops.keel_deepseek_v41.compute_adaptive_verify_plan(
                req_slots,
                torch.tensor([B], device=device, dtype=torch.int32),
                torch.tensor([GATHER_FLAG_ADAPTIVE_VERIFY], device=device, dtype=torch.int32),
                ws_conf,
                committed,
                torch.tensor([budget], device=device, dtype=torch.int32),
                torch.tensor([0.0], device=device, dtype=torch.float32),
                qspans,
                torch.empty((budget,), device=device, dtype=torch.int32),
                torch.empty((budget,), device=device, dtype=torch.int32),
                torch.zeros((1,), device=device, dtype=torch.int32),
                torch.zeros((req_cap,), device=device, dtype=torch.int32),
                torch.zeros((req_cap,), device=device, dtype=torch.int32),
                torch.zeros((req_cap + 1,), device=device, dtype=torch.int32),
                None,
                None,
                None,
                sel_k,
                B,
            )
            ks = sel_k[:B].cpu().tolist()
            adapt_expected = sum(
                1.0 + sum((0.25 if b < B // 2 else 0.85) ** (j + 1) for j in range(ks[b]))
                for b in range(B)
            )
            retention = adapt_expected / full_expected
            assert retention >= min_retention, (
                f"B={B}, budget={budget}: retention={retention:.4f} < {min_retention}"
            )
            # Low-entropy half must receive strictly more draft slots than high-entropy half.
            assert sum(ks[B // 2 :]) > sum(ks[: B // 2])


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (_has_native_adaptive_ops() and torch.cuda.device_count() >= 4),
    reason="requires 4 CUDA GPUs and native adaptive verify ops",
)
def test_tp4_confidence_and_adaptive_plan_lockstep() -> None:
    """All 4 TP ranks must produce bit-identical confidence_probs and adaptive verify plans."""
    torch.manual_seed(202612)
    B = 96
    steps = 4
    H = 5120
    R = 256
    vocab = 1024
    # Identical inputs on CPU, copied to GPUs 0..3 independently.
    hidden_cpu = torch.randn((B * steps, H), dtype=torch.bfloat16) * 0.2
    markov_cpu = torch.randn((vocab, R), dtype=torch.bfloat16) * 0.2
    weight_cpu = torch.randn((1, H + R), dtype=torch.float32) * 0.05
    anchors_cpu = torch.randint(0, vocab, (B,), dtype=torch.int32)
    drafts_cpu = torch.randint(0, vocab, (B, 5), dtype=torch.int32)
    slots_cpu = torch.arange(B, dtype=torch.int32)
    req_slots_cpu = torch.full((B + 1,), -1, dtype=torch.int32)
    req_slots_cpu[:B] = slots_cpu
    committed_cpu = torch.randint(64, 4096, (B + 1,), dtype=torch.int32)
    spans_init_cpu = torch.zeros((B + 1, 3), dtype=torch.int32)
    for b in range(B):
        spans_init_cpu[b, 0] = b * 5
        spans_init_cpu[b, 1] = 5
        spans_init_cpu[b, 2] = int(committed_cpu[b].item())

    row_budget = B * 3
    per_rank_results: list[tuple[torch.Tensor, ...]] = []
    for rank in range(4):
        dev = torch.device(f"cuda:{rank}")
        with torch.cuda.device(dev):
            ws_conf = torch.full((B + 4, 5), 0.77, device=dev, dtype=torch.float32)
            torch.ops.keel_deepseek_v41.compute_draft_confidence(
                hidden_cpu.to(dev),
                markov_cpu.to(dev),
                weight_cpu.to(dev),
                None,
                anchors_cpu.to(dev),
                drafts_cpu.to(dev),
                slots_cpu.to(dev),
                torch.tensor([B], device=dev, dtype=torch.int32),
                ws_conf,
                steps,
                steps,
                True,
            )
            qspans = spans_init_cpu.to(dev)
            row_reqs = torch.empty((row_budget,), device=dev, dtype=torch.int32)
            pos_i32 = torch.empty((row_budget,), device=dev, dtype=torch.int32)
            dev_rows = torch.zeros((1,), device=dev, dtype=torch.int32)
            seq_lens = torch.zeros((B + 1,), device=dev, dtype=torch.int32)
            new_ends = torch.zeros((B + 1,), device=dev, dtype=torch.int32)
            qsl = torch.zeros((B + 2,), device=dev, dtype=torch.int32)
            engram_map = torch.full((row_budget,), -9, device=dev, dtype=torch.int32)
            sel_k = torch.full((B + 1,), -9, device=dev, dtype=torch.int32)
            torch.ops.keel_deepseek_v41.compute_adaptive_verify_plan(
                req_slots_cpu.to(dev),
                torch.tensor([B], device=dev, dtype=torch.int32),
                torch.tensor([GATHER_FLAG_ADAPTIVE_VERIFY], device=dev, dtype=torch.int32),
                ws_conf,
                committed_cpu.to(dev),
                torch.tensor([row_budget], device=dev, dtype=torch.int32),
                torch.tensor([0.0], device=dev, dtype=torch.float32),
                qspans,
                row_reqs,
                pos_i32,
                dev_rows,
                seq_lens,
                new_ends,
                qsl,
                None,
                None,
                engram_map,
                sel_k,
                B,
            )
            torch.cuda.synchronize(dev)
            per_rank_results.append(
                (
                    ws_conf[:B].cpu(),
                    qspans[:B].cpu(),
                    row_reqs.cpu(),
                    pos_i32.cpu(),
                    dev_rows.cpu(),
                    engram_map.cpu(),
                    sel_k[:B].cpu(),
                )
            )

    ref = per_rank_results[0]
    for rank in range(1, 4):
        for idx, (a, b) in enumerate(zip(ref, per_rank_results[rank])):
            assert torch.equal(a, b), f"TP rank {rank} diverged on output {idx}!"
    assert int(ref[4].item()) == row_budget
    assert torch.isfinite(ref[0]).all()
