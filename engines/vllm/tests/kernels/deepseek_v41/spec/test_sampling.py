# SPDX-License-Identifier: Apache-2.0
"""SM90a HX distributed filtered sampling, preprocessing,
greedy argmax HX merge, sharded logprobs, SpecVerify Engram CG, MTP draft_greedy,
in-graph scatter/banned_tokens, and grammar thinking short-circuit.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket, StepEngramRef
from vllm.keel.models.deepseek_v41.sampling import (
    apply_logits_mask_penalties_sharded,
    apply_logits_processors,
    can_use_native_filtered_sampling,
    compute_sampling_probs,
    compute_sampling_probs_batch,
    compute_token_logprob,
    compute_token_logprobs_batch,
    has_native_filtered_sampling,
    has_native_hx_argmax_merge,
    has_native_mtp_workspace_ops,
    has_native_sharded_logprob,
    needs_custom_sampling,
    reduce_sharded_greedy_argmax,
    sample_decode_filtered_step,
    sample_from_logits_batch,
    verify_accept_filtered_step,
    verify_greedy_from_argmax,
)
from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_4_GPUS = CUDA_AVAILABLE and torch.cuda.device_count() >= 4


def _create_hx_group(tp: int, rows: int) -> list[int]:
    handles: list[int] = []
    blobs: list[torch.Tensor] = []
    for r in range(tp):
        with torch.cuda.device(r):
            h = ops.hx_create(r, tp, rows, use_ipc=False)
            handles.append(h)
            blobs.append(ops.hx_export_blob(h).cpu())
    all_blobs = torch.cat(blobs, dim=0)
    for r in range(tp):
        with torch.cuda.device(r):
            ops.hx_import_blobs(handles[r], all_blobs)
            ops.hx_prepare(handles[r])
    return handles


def _close_hx_group(handles: list[int]) -> None:
    for r, h in enumerate(handles):
        with torch.cuda.device(r):
            ops.hx_close(h)


def _ref_filtered_probs_fp64(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> torch.Tensor:
    """Authoritative FP64 reference matching sampling.py semantics."""
    x = logits_1d.double()
    vocab = x.numel()
    if not bool(torch.isfinite(x).any().item()):
        return torch.zeros((vocab,), dtype=torch.float64)
    if temperature <= 0.0 or top_k == 1:
        out = torch.zeros((vocab,), dtype=torch.float64)
        out[int(torch.argmax(x).item())] = 1.0
        return out
    scaled = x / float(temperature)
    if 0 < top_k < vocab:
        top_vals, _ = torch.topk(scaled, int(top_k))
        cutoff = top_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < min_p < 1.0:
        p_max = probs.max()
        keep = probs >= (p_max * float(min_p))
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    if 0.0 < top_p < 1.0:
        # Stable sort so ties follow ascending global token ID order.
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, stable=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum - sorted_probs) > float(top_p)
        remove[0] = False
        sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum()
        out = torch.zeros_like(probs)
        out.scatter_(0, sorted_idx, sorted_probs)
        return out
    return probs / probs.sum()


# ------------------------------------------------------------------ CPU unit tests (C1, C5)


def test_grammar_thinking_short_circuit_and_native_filtered_guard() -> None:
    dummy_grammar = object()
    st_think = SlotState(
        slot=0,
        sampling=SamplingParams(temperature=0.6, top_p=0.95, top_k=40),
        max_new_tokens=64,
        thinking_budget=100,
        starts_in_reasoning=True,
        thinking_end_token_id=999,
        in_thinking=True,
        thinking_tokens_used=10,
        grammar_matcher=dummy_grammar,
    )
    # Default (legacy engine.py path without native_filtered) still routes top_p/top_k to custom.
    assert needs_custom_sampling(st_think, lookahead_tokens=5, member_tokens=[1, 2, 3, 4, 5]) is True

    # With native_filtered=True: while in thinking and thinking_end_token_id not in block -> native CG!
    assert (
        needs_custom_sampling(
            st_think,
            lookahead_tokens=5,
            native_filtered=True,
            native_banned=True,
            member_tokens=[1, 2, 3, 4, 5],
        )
        is False
    )
    assert can_use_native_filtered_sampling(st_think, lookahead_tokens=5, member_tokens=[1, 2, 3, 4, 5]) is True

    # Once thinking_end_token_id appears in candidate block -> must trigger custom grammar path!
    assert (
        needs_custom_sampling(
            st_think,
            lookahead_tokens=5,
            native_filtered=True,
            native_banned=True,
            member_tokens=[1, 2, 999, 4, 5],
        )
        is True
    )

    # Near thinking_budget -> must trigger custom path to force thinking_end_token_id!
    st_think.thinking_tokens_used = 97
    assert (
        needs_custom_sampling(
            st_think,
            lookahead_tokens=5,
            native_filtered=True,
            native_banned=True,
            member_tokens=[1, 2, 3, 4, 5],
        )
        is True
    )

    # After thinking ends -> grammar is active -> custom path!
    st_think.in_thinking = False
    assert (
        needs_custom_sampling(
            st_think,
            lookahead_tokens=5,
            native_filtered=True,
            native_banned=True,
            member_tokens=[1, 2, 3, 4, 5],
        )
        is True
    )


def test_vectorized_2d_sampling_probs_and_logprobs_batch_cpu() -> None:
    torch.manual_seed(42)
    logits = torch.randn((4, 64), dtype=torch.float32) * 2.0
    slots = [
        SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=16),
        SlotState(slot=1, sampling=SamplingParams(temperature=0.7, top_k=10, top_p=0.9), max_new_tokens=16),
        SlotState(slot=2, sampling=SamplingParams(temperature=1.0, top_p=0.8), max_new_tokens=16, min_p=0.1),
        SlotState(
            slot=3,
            sampling=SamplingParams(temperature=0.8, repetition_penalty=1.3, presence_penalty=0.5),
            max_new_tokens=16,
            banned_tokens=(0, 1, 2),
        ),
    ]
    slots[3].record_generated_token(5)

    probs_batch = compute_sampling_probs_batch(logits, slots)
    for i in range(4):
        ref = compute_sampling_probs(logits[i], slots[i])
        assert torch.allclose(probs_batch[i], ref, atol=1e-6)

    toks, next_rngs = sample_from_logits_batch(logits, slots, [10, 20, 30, 40])
    assert len(toks) == 4 and len(next_rngs) == 4
    assert toks[0] == int(logits[0].argmax().item())
    assert toks[3] not in (0, 1, 2)

    # Batched logprobs parity + rank != 0 skip.
    lps_batch = compute_token_logprobs_batch(logits, toks, top_k=5, rank=0, tp_size=1)
    for i in range(4):
        ref_lp = compute_token_logprob(logits[i], toks[i], top_k=5)
        assert lps_batch[i].logprob == pytest.approx(ref_lp.logprob, abs=1e-5)
        assert [t for t, _ in lps_batch[i].top_logprobs] == [t for t, _ in ref_lp.top_logprobs]

    lps_rank1 = compute_token_logprobs_batch(logits, toks, top_k=5, rank=1, tp_size=4, collect_results=False)
    assert all(lp.logprob == 0.0 and lp.top_logprobs == [] for lp in lps_rank1)


# ------------------------------------------------------------------ GPU Kernel Tests (TP1 & TP4)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_sharded_filtered_sampling_tp1_accuracy_and_ties() -> None:
    assert has_native_filtered_sampling()
    dev = torch.device("cuda:0")
    v_full = ops.VOCAB_SIZE
    torch.manual_seed(123)

    # 8 test rows covering every combination + tied logits + all -inf fallback.
    logits = torch.randn((8, v_full), dtype=torch.float32, device=dev) * 2.5
    logits[5].fill_(1.25)  # uniform tie across entire vocab -> tests exact tie_keep_count!
    logits[6].fill_(float("-inf"))  # all -inf fallback
    # Row 7: sharp peak + exact tie at top-k boundary
    logits[7].fill_(-10.0)
    logits[7, :20] = 5.0
    logits[7, 20:50] = 3.0

    temps = torch.tensor([0.0, 0.6, 1.0, 0.8, 0.7, 1.0, 0.7, 0.9], dtype=torch.float32, device=dev)
    top_k = torch.tensor([0, 40, 0, 0, 50, 0, 40, 30], dtype=torch.int32, device=dev)
    top_p = torch.tensor([1.0, 0.95, 0.95, 1.0, 0.9, 0.5, 0.95, 1.0], dtype=torch.float32, device=dev)
    min_p = torch.tensor([0.0, 0.0, 0.0, 0.05, 0.02, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    seeds = torch.arange(100, 108, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((8,), dtype=torch.int64, device=dev)
    pos = torch.full((8,), 16, dtype=torch.int32, device=dev)
    tokens_out = torch.full((8,), -1, dtype=torch.int32, device=dev)
    probs_out = torch.empty((8, v_full), dtype=torch.float32, device=dev)

    sample_decode_filtered_step(
        hx_handle=-1,
        tp=1,
        logits=logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        rng_seed=seeds,
        rng_counter=ctrs,
        positions=pos,
        tokens_out=tokens_out,
        filtered_probs_out=probs_out,
    )
    torch.cuda.synchronize()

    for r in range(8):
        ref_p = _ref_filtered_probs_fp64(
            logits[r].cpu(),
            temperature=float(temps[r].item()),
            top_k=int(top_k[r].item()),
            top_p=float(top_p[r].item()),
            min_p=float(min_p[r].item()),
        )
        got_p = probs_out[r].cpu().double()
        l1_err = (got_p - ref_p).abs().sum().item()
        max_err = (got_p - ref_p).abs().max().item()
        assert l1_err < 1e-4, f"row {r}: L1 error {l1_err}"
        assert max_err < 1e-4, f"row {r}: max error {max_err}"
        if r != 6:
            # Sampled token must be in the exact positive-probability support!
            tok = int(tokens_out[r].item())
            assert ref_p[tok].item() > 0.0, f"row {r}: sampled token {tok} has ref prob 0!"


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required")
@pytest.mark.parametrize("b_rows", [1, 8, 32, 128])
def test_sharded_filtered_sampling_tp4_vs_tp1_and_50_replay_cg(b_rows: int) -> None:
    tp = 4
    v_full = ops.VOCAB_SIZE
    w_local = v_full // tp
    torch.manual_seed(700 + b_rows)

    logits_cpu = torch.randn((b_rows, v_full), dtype=torch.float32) * 2.2
    if b_rows >= 4:
        logits_cpu[2].fill_(0.5)  # uniform tie across all 4 GPUs!
    temps_cpu = torch.tensor(
        [0.0 if (i % 7 == 0 and i > 0) else (0.6 if i % 2 == 0 else 1.0) for i in range(b_rows)],
        dtype=torch.float32,
    )
    top_k_cpu = torch.tensor(
        [40 if i % 3 == 0 else (0 if i % 3 == 1 else 64) for i in range(b_rows)],
        dtype=torch.int32,
    )
    top_p_cpu = torch.tensor(
        [0.95 if i % 2 == 0 else (0.5 if i == 2 else 0.9) for i in range(b_rows)],
        dtype=torch.float32,
    )
    min_p_cpu = torch.tensor(
        [0.02 if i % 4 == 0 else 0.0 for i in range(b_rows)],
        dtype=torch.float32,
    )
    seeds_cpu = torch.arange(500, 500 + b_rows, dtype=torch.int64)
    ctrs_cpu = torch.arange(b_rows, dtype=torch.int64)
    pos_cpu = torch.full((b_rows,), 32, dtype=torch.int32)

    handles = _create_hx_group(tp, b_rows + 16)
    try:
        l_devs = [logits_cpu[:, r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        t_devs = [temps_cpu.to(f"cuda:{r}") for r in range(tp)]
        k_devs = [top_k_cpu.to(f"cuda:{r}") for r in range(tp)]
        p_devs = [top_p_cpu.to(f"cuda:{r}") for r in range(tp)]
        m_devs = [min_p_cpu.to(f"cuda:{r}") for r in range(tp)]
        s_devs = [seeds_cpu.to(f"cuda:{r}") for r in range(tp)]
        c_devs = [ctrs_cpu.to(f"cuda:{r}") for r in range(tp)]
        pos_devs = [pos_cpu.to(f"cuda:{r}") for r in range(tp)]
        out_devs = [torch.full((b_rows,), -1, dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        prob_devs = [torch.empty((b_rows, w_local), dtype=torch.float32, device=f"cuda:{r}") for r in range(tp)]

        for r in range(tp):
            with torch.cuda.device(r):
                sample_decode_filtered_step(
                    hx_handle=handles[r],
                    tp=tp,
                    logits=l_devs[r],
                    temperatures=t_devs[r],
                    top_k=k_devs[r],
                    top_p=p_devs[r],
                    min_p=m_devs[r],
                    rng_seed=s_devs[r],
                    rng_counter=c_devs[r],
                    positions=pos_devs[r],
                    tokens_out=out_devs[r],
                    filtered_probs_out=prob_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)

        # TP1 reference on cuda:0
        with torch.cuda.device(0):
            out_tp1 = torch.full((b_rows,), -1, dtype=torch.int32, device="cuda:0")
            prob_tp1 = torch.empty((b_rows, v_full), dtype=torch.float32, device="cuda:0")
            sample_decode_filtered_step(
                hx_handle=-1,
                tp=1,
                logits=logits_cpu.cuda(0),
                temperatures=t_devs[0],
                top_k=k_devs[0],
                top_p=p_devs[0],
                min_p=m_devs[0],
                rng_seed=s_devs[0],
                rng_counter=c_devs[0],
                positions=pos_devs[0],
                tokens_out=out_tp1,
                filtered_probs_out=prob_tp1,
            )
            torch.cuda.synchronize(0)

        # All 4 ranks agree bit-for-bit with each other and with TP1!
        for r in range(tp):
            assert torch.equal(out_devs[r].cpu(), out_tp1.cpu()), f"TP4 rank {r} mismatch vs TP1"
        full_prob_tp4 = torch.cat([prob_devs[r].cpu() for r in range(tp)], dim=-1)
        assert (full_prob_tp4 - prob_tp1.cpu()).abs().max().item() < 1e-5

        # 50-replay CUDA Graph determinism on TP4 for B=1 and B=32!
        if b_rows in (1, 32):
            ref_toks = out_tp1.cpu().clone()
            streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(tp)]
            graphs = [torch.cuda.CUDAGraph() for _ in range(tp)]
            for r in range(tp):
                with torch.cuda.device(r):
                    with torch.cuda.graph(graphs[r], stream=streams[r]):
                        sample_decode_filtered_step(
                            hx_handle=handles[r],
                            tp=tp,
                            logits=l_devs[r],
                            temperatures=t_devs[r],
                            top_k=k_devs[r],
                            top_p=p_devs[r],
                            min_p=m_devs[r],
                            rng_seed=s_devs[r],
                            rng_counter=c_devs[r],
                            positions=pos_devs[r],
                            tokens_out=out_devs[r],
                        )
            for r in range(tp):
                streams[r].synchronize()
            for _ in range(50):
                for r in range(tp):
                    with torch.cuda.device(r):
                        out_devs[r].fill_(-1)
                for r in range(tp):
                    torch.cuda.synchronize(r)
                for r in range(tp):
                    with torch.cuda.device(r):
                        with torch.cuda.stream(streams[r]):
                            graphs[r].replay()
                for r in range(tp):
                    streams[r].synchronize()
                    assert torch.equal(out_devs[r].cpu(), ref_toks)
    finally:
        _close_hx_group(handles)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required")
@pytest.mark.parametrize("b_reqs", [1, 8, 32])
def test_sharded_filtered_verify_tp4_vs_tp1_and_50_replay_cg(b_reqs: int) -> None:
    tp = 4
    v_full = ops.VOCAB_SIZE
    w_local = v_full // tp
    m_draft = 4
    rows_per_req = m_draft + 1
    t_rows = b_reqs * rows_per_req
    torch.manual_seed(900 + b_reqs)

    tlog_cpu = torch.randn((t_rows, v_full), dtype=torch.float32) * 2.0
    qlog_cpu = torch.randn((b_reqs * 5, v_full), dtype=torch.float32) * 2.0
    dmat_cpu = torch.randint(0, v_full, (b_reqs, 5), dtype=torch.int32)
    # Plant some drafts at peak and some far outside top_k/top_p to test both accept & forced reject.
    for i in range(b_reqs):
        tlog_cpu[i * rows_per_req + 0, int(dmat_cpu[i, 0].item())] = 10.0
        qlog_cpu[i * 5 + 0, int(dmat_cpu[i, 0].item())] = 10.0
        # Draft 2 has very low target logit -> filtered out -> must be rejected!
        tlog_cpu[i * rows_per_req + 2, int(dmat_cpu[i, 2].item())] = -20.0

    spans_cpu = torch.stack(
        [
            torch.arange(b_reqs, dtype=torch.int32) * rows_per_req,
            torch.full((b_reqs,), rows_per_req, dtype=torch.int32),
            torch.full((b_reqs,), 20, dtype=torch.int32),
        ],
        dim=-1,
    )
    temps_cpu = torch.full((b_reqs,), 0.6, dtype=torch.float32)
    top_k_cpu = torch.full((b_reqs,), 40, dtype=torch.int32)
    top_p_cpu = torch.full((b_reqs,), 0.95, dtype=torch.float32)
    min_p_cpu = torch.full((b_reqs,), 0.02, dtype=torch.float32)
    seeds_cpu = torch.arange(300, 300 + b_reqs, dtype=torch.int64)
    ctrs_cpu = torch.zeros((b_reqs,), dtype=torch.int64)

    handles = _create_hx_group(tp, t_rows + 16)
    try:
        tl_devs = [tlog_cpu[:, r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        ql_devs = [qlog_cpu[:, r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        sp_devs = [spans_cpu.to(f"cuda:{r}") for r in range(tp)]
        dm_devs = [dmat_cpu.to(f"cuda:{r}") for r in range(tp)]
        t_devs = [temps_cpu.to(f"cuda:{r}") for r in range(tp)]
        k_devs = [top_k_cpu.to(f"cuda:{r}") for r in range(tp)]
        p_devs = [top_p_cpu.to(f"cuda:{r}") for r in range(tp)]
        m_devs = [min_p_cpu.to(f"cuda:{r}") for r in range(tp)]
        s_devs = [seeds_cpu.to(f"cuda:{r}") for r in range(tp)]
        c_devs = [ctrs_cpu.clone().to(f"cuda:{r}") for r in range(tp)]
        acc_devs = [torch.full((b_reqs,), -1, dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        nxt_devs = [torch.full((b_reqs,), -1, dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]

        for r in range(tp):
            with torch.cuda.device(r):
                verify_accept_filtered_step(
                    hx_handle=handles[r],
                    tp=tp,
                    target_logits=tl_devs[r],
                    query_spans=sp_devs[r],
                    draft_tokens=dm_devs[r],
                    temperatures=t_devs[r],
                    draft_temperatures=t_devs[r],
                    top_k=k_devs[r],
                    top_p=p_devs[r],
                    min_p=m_devs[r],
                    rng_seed=s_devs[r],
                    rng_counter=c_devs[r],
                    q_logits=ql_devs[r],
                    accepted_counts_out=acc_devs[r],
                    next_tokens_out=nxt_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)

        with torch.cuda.device(0):
            acc_tp1 = torch.full((b_reqs,), -1, dtype=torch.int32, device="cuda:0")
            nxt_tp1 = torch.full((b_reqs,), -1, dtype=torch.int32, device="cuda:0")
            ctr_tp1 = ctrs_cpu.clone().cuda(0)
            verify_accept_filtered_step(
                hx_handle=-1,
                tp=1,
                target_logits=tlog_cpu.cuda(0),
                query_spans=sp_devs[0],
                draft_tokens=dm_devs[0],
                temperatures=t_devs[0],
                draft_temperatures=t_devs[0],
                top_k=k_devs[0],
                top_p=p_devs[0],
                min_p=m_devs[0],
                rng_seed=s_devs[0],
                rng_counter=ctr_tp1,
                q_logits=qlog_cpu.cuda(0),
                accepted_counts_out=acc_tp1,
                next_tokens_out=nxt_tp1,
            )
            torch.cuda.synchronize(0)

        for r in range(tp):
            assert torch.equal(acc_devs[r].cpu(), acc_tp1.cpu())
            assert torch.equal(nxt_devs[r].cpu(), nxt_tp1.cpu())
            assert torch.equal(c_devs[r].cpu(), ctr_tp1.cpu())
        # Draft 2 was planted at -20.0 -> outside top_k/top_p -> accepted count must be <= 2!
        assert (acc_tp1.cpu() <= 2).all()

        # 50-replay CUDA Graph determinism on TP4 for B=8!
        if b_reqs == 8:
            ref_acc = acc_tp1.cpu().clone()
            ref_nxt = nxt_tp1.cpu().clone()
            streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(tp)]
            graphs = [torch.cuda.CUDAGraph() for _ in range(tp)]
            for r in range(tp):
                with torch.cuda.device(r):
                    c_devs[r].zero_()
                    with torch.cuda.graph(graphs[r], stream=streams[r]):
                        verify_accept_filtered_step(
                            hx_handle=handles[r],
                            tp=tp,
                            target_logits=tl_devs[r],
                            query_spans=sp_devs[r],
                            draft_tokens=dm_devs[r],
                            temperatures=t_devs[r],
                            draft_temperatures=t_devs[r],
                            top_k=k_devs[r],
                            top_p=p_devs[r],
                            min_p=m_devs[r],
                            rng_seed=s_devs[r],
                            rng_counter=c_devs[r],
                            q_logits=ql_devs[r],
                            accepted_counts_out=acc_devs[r],
                            next_tokens_out=nxt_devs[r],
                        )
            for r in range(tp):
                streams[r].synchronize()
            for _ in range(50):
                for r in range(tp):
                    with torch.cuda.device(r):
                        c_devs[r].zero_()
                        acc_devs[r].fill_(-1)
                        nxt_devs[r].fill_(-1)
                for r in range(tp):
                    torch.cuda.synchronize(r)
                for r in range(tp):
                    with torch.cuda.device(r):
                        with torch.cuda.stream(streams[r]):
                            graphs[r].replay()
                for r in range(tp):
                    streams[r].synchronize()
                    assert torch.equal(acc_devs[r].cpu(), ref_acc)
                    assert torch.equal(nxt_devs[r].cpu(), ref_nxt)
    finally:
        _close_hx_group(handles)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_local_shard_preprocess_banned_grammar_penalties_verify() -> None:
    assert has_native_filtered_sampling()
    dev = torch.device("cuda:0")
    tp = 4
    v_full = 256
    w_local = v_full // tp
    torch.manual_seed(55)

    # 2 Verify requests: req 0 has 3 rows (anchor + 2 drafts), req 1 has 2 rows (anchor + 1 draft).
    logits_full = torch.randn((5, v_full), dtype=torch.float32, device=dev) * 2.0
    row_reqs = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32, device=dev)
    spans = torch.tensor([[0, 3, 10], [3, 2, 20]], dtype=torch.int32, device=dev)
    drafts = torch.tensor([[7, 130, 0, 0, 0], [200, 0, 0, 0, 0]], dtype=torch.int32, device=dev)

    banned = torch.tensor([[5, 199, -1, -1], [70, -1, -1, -1]], dtype=torch.int32, device=dev)
    rep_p = torch.tensor([1.5, 1.0], dtype=torch.float32, device=dev)
    pres_p = torch.tensor([0.4, 0.8], dtype=torch.float32, device=dev)
    freq_p = torch.tensor([0.2, 0.3], dtype=torch.float32, device=dev)

    # Build full-vocab prompt bitmask & gen_counts
    prompt_toks = [[10, 75, 140], [20]]
    gen_hist = [{7: 2, 205: 1}, {200: 1, 15: 3}]
    n_words = v_full // 32
    prompt_bm = torch.zeros((2, n_words), dtype=torch.int32)
    gen_cnt_full = torch.zeros((2, v_full), dtype=torch.int32)
    for b in range(2):
        for t in prompt_toks[b]:
            prompt_bm[b, t >> 5] |= 1 << (t & 31)
        for t, c in gen_hist[b].items():
            gen_cnt_full[b, t] = c
    prompt_bm = prompt_bm.to(dev)
    gen_cnt_full = gen_cnt_full.to(dev)

    # Grammar bitmask active on req 0 only (allow even tokens only)
    gram_bm = torch.full((2, n_words), 0x55555555, dtype=torch.int32, device=dev)
    gram_active = torch.tensor([1, 0], dtype=torch.uint8, device=dev)

    # Apply per-shard across 4 simulated TP ranks!
    shards_out = []
    for r in range(tp):
        v_beg = r * w_local
        sh = logits_full[:, v_beg : v_beg + w_local].clone().contiguous()
        gc_sh = gen_cnt_full[:, v_beg : v_beg + w_local].contiguous()
        apply_logits_mask_penalties_sharded(
            sh,
            vocab_begin=v_beg,
            row_requests=row_reqs,
            query_spans=spans,
            draft_tokens=drafts,
            banned_tokens=banned,
            banned_fill_value=float("-inf"),
            grammar_bitmask=gram_bm,
            bitmask_is_sharded=False,
            bitmask_per_row=False,
            grammar_active=gram_active,
            repetition_penalties=rep_p,
            presence_penalties=pres_p,
            frequency_penalties=freq_p,
            prompt_bitmask=prompt_bm,
            prompt_bitmask_is_sharded=False,
            gen_counts=gc_sh,
        )
        shards_out.append(sh)
    got_full = torch.cat(shards_out, dim=-1)

    # Compare against Python reference apply_logits_processors row by row!
    st0 = SlotState(
        slot=0,
        sampling=SamplingParams(repetition_penalty=1.5, presence_penalty=0.4, frequency_penalty=0.2),
        max_new_tokens=32,
        banned_tokens=(5, 199),
    )
    st0.prompt_token_ids = set(prompt_toks[0])
    st0.generated_token_counts = dict(gen_hist[0])
    st1 = SlotState(
        slot=1,
        sampling=SamplingParams(repetition_penalty=1.0, presence_penalty=0.8, frequency_penalty=0.3),
        max_new_tokens=32,
        banned_tokens=(70,),
    )
    st1.prompt_token_ids = set(prompt_toks[1])
    st1.generated_token_counts = dict(gen_hist[1])

    extras_per_row = [[], [7], [7, 130], [], [200]]
    sts_per_row = [st0, st0, st0, st1, st1]
    for row in range(5):
        ref = apply_logits_processors(logits_full[row], sts_per_row[row], extra_generated=extras_per_row[row])
        if row < 3:
            # Apply even-only grammar mask to ref
            odd = torch.arange(v_full, device=dev) % 2 == 1
            ref = torch.where(odd, torch.full_like(ref, float("-inf")), ref)
        assert torch.allclose(got_full[row], ref, atol=1e-5, equal_nan=True), f"row {row} mismatch"


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required")
def test_rmsnorm_lm_head_local_argmax_hx_merge_and_verify_tp4() -> None:
    assert has_native_hx_argmax_merge()
    assert has_native_sharded_logprob()
    tp = 4
    v_full = ops.VOCAB_SIZE
    w_local = v_full // tp
    h_dim = ops.HIDDEN_SIZE
    b_reqs = 32
    t_rows = b_reqs * 5
    torch.manual_seed(2027)

    x_cpu = torch.randn((t_rows, h_dim), dtype=torch.bfloat16) * 0.3
    nw_cpu = torch.randn((h_dim,), dtype=torch.bfloat16) * 0.1 + 1.0
    w_cpu = torch.randn((v_full, h_dim), dtype=torch.bfloat16) * 0.05
    dmat_cpu = torch.randint(0, v_full, (b_reqs, 5), dtype=torch.int32)
    spans_cpu = torch.stack(
        [
            torch.arange(b_reqs, dtype=torch.int32) * 5,
            torch.full((b_reqs,), 5, dtype=torch.int32),
            torch.full((b_reqs,), 16, dtype=torch.int32),
        ],
        dim=-1,
    )

    handles = _create_hx_group(tp, t_rows + 16)
    try:
        x_devs = [x_cpu.to(f"cuda:{r}") for r in range(tp)]
        nw_devs = [nw_cpu.to(f"cuda:{r}") for r in range(tp)]
        w_devs = [w_cpu[r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        sp_devs = [spans_cpu.to(f"cuda:{r}") for r in range(tp)]
        dm_devs = [dmat_cpu.to(f"cuda:{r}") for r in range(tp)]

        # 1. Decode argmax parity: rmsnorm_lm_head_local_argmax + HX merge vs full logits argmax
        vals_devs, ids_devs, merged_devs, full_logits_devs = [], [], [], []
        for r in range(tp):
            with torch.cuda.device(r):
                lv, li = ops.rmsnorm_lm_head_local_argmax(
                    x_devs[r], nw_devs[r], 1e-6, w_devs[r], vocab_begin=r * w_local
                )
                vals_devs.append(lv)
                ids_devs.append(li)
                merged_devs.append(
                    reduce_sharded_greedy_argmax(lv, li, tp_size=tp, hx_handle=handles[r])
                )
                full_logits_devs.append(ops.rmsnorm_lm_head(x_devs[r], nw_devs[r], 1e-6, w_devs[r]))
        for r in range(tp):
            torch.cuda.synchronize(r)

        full_ref = torch.cat([t.cpu() for t in full_logits_devs], dim=-1)
        ref_argmax = full_ref.argmax(dim=-1).to(torch.int32)
        for r in range(tp):
            assert torch.equal(merged_devs[r].cpu(), ref_argmax)

        # 2. Verify greedy from argmax vs verify_accept_step on full logits
        acc_f_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        nxt_f_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        acc_r_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        nxt_r_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        for r in range(tp):
            with torch.cuda.device(r):
                verify_greedy_from_argmax(
                    hx_handle=handles[r],
                    tp=tp,
                    local_vals=vals_devs[r],
                    local_ids=ids_devs[r],
                    query_spans=sp_devs[r],
                    draft_tokens=dm_devs[r],
                    accepted_counts_out=acc_f_devs[r],
                    next_tokens_out=nxt_f_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)
        for r in range(tp):
            with torch.cuda.device(r):
                ops.verify_accept_step(
                    hx_handle=handles[r],
                    tp=tp,
                    target_logits=full_logits_devs[r],
                    query_spans=sp_devs[r],
                    draft_tokens=dm_devs[r],
                    device_req_count=None,
                    temperatures=None,
                    draft_temperatures=None,
                    rng_seed=None,
                    rng_counter=None,
                    q_stats=None,
                    q_logits=None,
                    accepted_counts_out=acc_r_devs[r],
                    next_tokens_out=nxt_r_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)
            assert torch.equal(acc_f_devs[r].cpu(), acc_r_devs[r].cpu())
            assert torch.equal(nxt_f_devs[r].cpu(), nxt_r_devs[r].cpu())

        # 3. Sharded token logprob via HX LSE vs full-vocab F.log_softmax.
        # In single-process TP4, launch all 4 ranks concurrently so rank 0's D2H sync
        # inside compute_token_logprobs_batch waits after all 4 GPUs enqueue HX.
        from concurrent.futures import ThreadPoolExecutor

        chosen_toks = [int(t) for t in ref_argmax[:16].tolist()]

        def _run_rank_logprob(rank: int) -> list[Any]:
            with torch.cuda.device(rank):
                return compute_token_logprobs_batch(
                    full_logits_devs[rank][:16],
                    chosen_toks,
                    top_k=0,
                    rank=rank,
                    tp_size=tp,
                    hx_handle=handles[rank],
                    sharded=True,
                    collect_results=(rank == 0),
                )

        with ThreadPoolExecutor(max_workers=tp) as pool:
            lp_results = list(pool.map(_run_rank_logprob, range(tp)))
        for r in range(tp):
            torch.cuda.synchronize(r)
        ref_lps = F.log_softmax(full_ref[:16].double(), dim=-1)
        for i, tok in enumerate(chosen_toks):
            assert lp_results[0][i].logprob == pytest.approx(float(ref_lps[i, tok].item()), abs=1e-4)
        assert all(lp.logprob == 0.0 for lp in lp_results[1])
    finally:
        _close_hx_group(handles)


# ------------------------------------------------------------------ C2, C3, C5 Executor Tests


def _mini_cfg_v41(*, vocab_size: int = 128, hidden_size: int = 32) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": 6,
            "n_mtp_layers": 3,
            "num_attention_heads": 8,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 2, 2, 1, 1, 1],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [4, 5, 6],
            "dspark_markov_rank": 16,
            "engram_layer_ids": [1],
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=64,
        max_spec_tokens=4,
    )


def test_mtp_draft_greedy_and_contiguous_slab() -> None:
    cfg = _mini_cfg_v41(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    class _StubDraft:
        def __init__(self) -> None:
            self.w1 = torch.zeros((64, 16), dtype=torch.bfloat16)
            self.w2 = torch.zeros((64, 16), dtype=torch.bfloat16)
            self.lm_head = object()

        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any) -> torch.Tensor:
            return torch.zeros((input_ids.shape[0], 32), dtype=torch.bfloat16)

        def compute_sharded_base_logits(self, h: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((h.shape[0], 64), dtype=torch.float32)
            for r in range(h.shape[0]):
                out[r, (r + 10) % 64] = 8.0
            return out

        def markov_w1_weight(self) -> torch.Tensor:
            return self.w1

        def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
            return self.w2

    draft = _StubDraft()
    ex = MtpDraftExecutor(cfg, ws, draft, builder, rank=0, tp_size=1)
    ex.prepare(max_seqs=4)

    # temperature=0.8 with draft_temperatures=[0.0] (draft_greedy=True) MUST stay greedy!
    out_dg = ex.execute(
        member_slots=[1],
        member_positions=[10],
        anchor_tokens=[5],
        spec_widths=[4],
        temperatures=[0.8],
        draft_temperatures=[0.0],
    )
    assert out_dg.q_logits is None
    assert ex.get_slot_q_logits(1) is None
    assert out_dg.draft_tokens_per_req == [[10, 11, 12, 13]]

    # Stochastic draft writes into contiguous workspace._draft_q_logits_slab!
    out_st = ex.execute(
        member_slots=[2],
        member_positions=[10],
        anchor_tokens=[5],
        spec_widths=[4],
        temperatures=[0.8],
        draft_temperatures=[0.8],
    )
    assert out_st.q_logits is not None
    slab = getattr(ws, "_draft_q_logits_slab", None)
    assert slab is not None and slab.shape == (4, 5, 64)
    slot2_view = ex.get_slot_q_logits(2)
    assert slot2_view is not None
    assert slot2_view.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    # Row 4 is unused when skip_last_proposal=True (active_steps=4); check rows [:4].
    assert torch.equal(slot2_view[:4], out_st.q_logits.view(5, 64)[:4])


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_scatter_mtp_workspace_and_gather_slab_padding_safety() -> None:
    assert has_native_mtp_workspace_ops()
    dev = torch.device("cuda:0")
    max_seqs = 8
    b_cap = 4
    w = 64

    # Slot 0 holds sentinel values that MUST NOT be corrupted by padded bucket rows (slot=-1, req_count=2)!
    ws_dt = torch.full((max_seqs, 5), 777, dtype=torch.int32, device=dev)
    ws_qs = torch.full((max_seqs, 5, 3), 9.0, dtype=torch.float32, device=dev)
    ws_slab = torch.full((max_seqs, 5, w), 3.5, dtype=torch.float32, device=dev)

    req_slots = torch.tensor([2, 5, -1, -1], dtype=torch.int32, device=dev)
    dev_rc = torch.tensor([2], dtype=torch.int32, device=dev)
    src_dt = torch.arange(b_cap * 5, dtype=torch.int32, device=dev).view(b_cap, 5)
    src_qs = torch.arange(b_cap * 15, dtype=torch.float32, device=dev).view(b_cap, 5, 3)
    src_ql = torch.randn((b_cap * 5, w), dtype=torch.float32, device=dev)

    torch.ops.keel_deepseek_v41.scatter_mtp_workspace_state(
        req_slots, dev_rc, src_dt, ws_dt, 5, src_qs, ws_qs, src_ql, ws_slab
    )
    torch.cuda.synchronize()

    # Slot 0 untouched; slots 2 and 5 match src[0] and src[1]!
    assert (ws_dt[0] == 777).all()
    assert (ws_qs[0] == 9.0).all()
    assert (ws_slab[0] == 3.5).all()
    assert torch.equal(ws_dt[2], src_dt[0])
    assert torch.equal(ws_dt[5], src_dt[1])
    assert torch.equal(ws_qs[2], src_qs[0])
    assert torch.equal(ws_slab[5], src_ql[5:10])

    # Gather back into Verify static buffer
    dst_ql = torch.zeros((b_cap * 5, w), dtype=torch.float32, device=dev)
    torch.ops.keel_deepseek_v41.gather_q_logits_from_slab(req_slots, dev_rc, ws_slab, dst_ql)
    torch.cuda.synchronize()
    assert torch.equal(dst_ql[0:5], src_ql[0:5])
    assert torch.equal(dst_ql[5:10], src_ql[5:10])
    assert (dst_ql[10:] == 0.0).all()


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_spec_verify_engram_cuda_graph_and_last_sampled_tokens(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2 + C5: Verify with Engram captures & replays CUDA Graph bit-exact with Eager,
    and updates workspace.last_sampled_tokens on-device.
    """
    dev = torch.device("cuda:0")
    cfg = _mini_cfg_v41(vocab_size=ops.VOCAB_SIZE, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=dev)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    class _FakeEngramCtrl:
        enabled = True
        n_hash_cols = 2
        head_dim = 8

        def copy_into_static_buffers(
            self,
            engram_ref: Any,
            staging: Any,
            static_rows: torch.Tensor,
            static_mask: torch.Tensor,
            *,
            num_reqs: int,
            row_indices: Any = None,
        ) -> None:
            static_rows.zero_()
            static_mask.zero_()
            static_rows[:, :num_reqs].fill_(2.0)
            static_mask[:num_reqs] = True

    class _FakeVerifyModel:
        def __init__(self) -> None:
            self.engram = _FakeEngramCtrl()
            self.draft = None
            self.seen_static_engram = 0

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: Any,
            *,
            engram_ref: Any = None,
            engram_staging: Any = None,
            engram_row_indices: Any = None,
            static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
            member_media_spans: Any = None,
            capture_dspark_aux: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            n = input_ids.shape[0]
            h = torch.zeros((n, 32), dtype=torch.bfloat16, device=dev)
            if static_engram_inputs is not None:
                self.seen_static_engram += 1
                rows, mask = static_engram_inputs
                h[:, 0] = rows[0, :n, 0] * mask[:n].to(torch.bfloat16)
            elif engram_ref is not None:
                h[:, 0] = 2.0
            return h, None

        def compute_sharded_logits(self, normed: torch.Tensor) -> torch.Tensor:
            n = normed.shape[0]
            logits = torch.full((n, ops.VOCAB_SIZE), -5.0, dtype=torch.float32, device=dev)
            # Token 42 wins when engram signal == 2.0, else token 7 wins!
            eng_on = normed[:, 0].float() > 1.0
            logits[:, 42] = torch.where(eng_on, torch.full((n,), 10.0, device=dev), torch.full((n,), -5.0, device=dev))
            logits[:, 7] = torch.where(eng_on, torch.full((n,), -5.0, device=dev), torch.full((n,), 10.0, device=dev))
            return logits

    model = _FakeVerifyModel()
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets(
        [StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[2, 4], contexts=[1024])]
    )
    verifier_cg = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner)
    verifier_eager = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=None)

    fake_ref = StepEngramRef(
        format=1,
        buf_id=0,
        num_layers=1,
        n_hash_cols=2,
        head_dim=8,
        num_tokens=5,
        rows_offset=0,
        rows_byte_len=32,
        mask_offset=32,
        mask_byte_len=8,
    )
    fake_staging = object()
    pt = {(1, KIND_MLA_LATENT): [0], (1, KIND_INDEX_K): [0]}
    st = SlotState(slot=1, sampling=SamplingParams(temperature=0.0), max_new_tokens=32)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out_cg = verifier_cg.execute(
            member_slots=[1],
            member_positions=[10],
            member_tokens=[[100, 42, 42, 99, 42]],
            temperatures=[0.0],
            page_tables=pt,
            engram_ref=fake_ref,
            engram_staging=fake_staging,  # type: ignore[arg-type]
            slot_states=[st],
        )
    assert runner.replay_count == 1
    assert model.seen_static_engram >= 1
    assert out_cg.accepted_counts == [2]
    assert out_cg.next_tokens == [42]
    # C5: workspace.last_sampled_tokens[1] updated on-device inside Verify CG!
    assert int(ws.last_sampled_tokens[1].item()) == 42

    # Replay second time (hits captured CUDA Graph) and compare against Eager!
    ws.reset_slot(1)
    out_cg2 = verifier_cg.execute(
        member_slots=[1],
        member_positions=[10],
        member_tokens=[[100, 42, 42, 99, 42]],
        temperatures=[0.0],
        page_tables=pt,
        engram_ref=fake_ref,
        engram_staging=fake_staging,  # type: ignore[arg-type]
        slot_states=[st],
    )
    ws.reset_slot(1)
    out_eager = verifier_eager.execute(
        member_slots=[1],
        member_positions=[10],
        member_tokens=[[100, 42, 42, 99, 42]],
        temperatures=[0.0],
        page_tables=pt,
        engram_ref=fake_ref,
        engram_staging=fake_staging,  # type: ignore[arg-type]
        slot_states=[st],
    )
    assert runner.replay_count == 2
    assert out_cg2.accepted_counts == out_eager.accepted_counts == [2]
    assert out_cg2.next_tokens == out_eager.next_tokens == [42]
    assert int(ws.last_sampled_tokens[1].item()) == 42


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("count", [1, 1272])
def test_spec_verify_filtered_cg_banned_and_rng_counter_alignment(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1 + C5: Verify with top_k/top_p/min_p + banned_tokens stays inside CUDA Graph,
    never emits banned tokens, replays bit-exact, and custom Verify aligns rng_counter (+1).
    """
    dev = torch.device("cuda:0")
    cfg = _mini_cfg_v41(vocab_size=ops.VOCAB_SIZE, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=dev)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    class _FakeFilteredModel:
        def __init__(self) -> None:
            self.engram = None
            self.draft = None
            self.calls = 0

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: Any,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            self.calls += 1
            return torch.zeros((input_ids.shape[0], 32), dtype=torch.bfloat16, device=dev), None

        def compute_sharded_logits(self, normed: torch.Tensor) -> torch.Tensor:
            n = normed.shape[0]
            logits = torch.full((n, ops.VOCAB_SIZE), -20.0, dtype=torch.float32, device=dev)
            logits[:, 10] = 12.0  # Will be banned
            logits[:, 20] = 6.0
            logits[:, 21] = 5.5
            logits[:, 22] = 5.0
            return logits

    model = _FakeFilteredModel()
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[2], contexts=[1024])])
    verifier = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner)

    pt = {(1, KIND_MLA_LATENT): [0], (1, KIND_INDEX_K): [0]}
    st = SlotState(
        slot=1,
        sampling=SamplingParams(
            temperature=0.6,
            top_k=40,
            top_p=0.95,
            seed=99,
        ),
        max_new_tokens=32,
        min_p=0.02,
        banned_tokens=(*range(1000, 999 + count), 10),
        rng_stream=99,
    )
    ws.rng_seed[1] = 99
    ws.rng_counter[1] = 7
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out1 = verifier.execute(
            member_slots=[1],
            member_positions=[10],
            member_tokens=[[100, 10, 20, 21, 22]],
            temperatures=[0.6],
            page_tables=pt,
            slot_states=[st],
        )
    calls_after_capture = model.calls
    assert out1.next_tokens[0] in (20, 21, 22)  # token 10 was banned!
    assert int(ws.rng_counter[1].item()) == 8  # +1 per verify step

    # Second run with same seed/counter MUST hit captured CUDA Graph (model.calls unchanged!)
    ws.reset_slot(1)
    ws.rng_seed[1] = 99
    ws.rng_counter[1] = 7
    out2 = verifier.execute(
        member_slots=[1],
        member_positions=[10],
        member_tokens=[[100, 10, 20, 21, 22]],
        temperatures=[0.6],
        page_tables=pt,
        slot_states=[st],
    )
    assert runner.replay_count == 2
    assert model.calls == calls_after_capture
    assert out2.accepted_counts == out1.accepted_counts
    assert out2.next_tokens == out1.next_tokens

    # Custom Verify path (repetition_penalty != 1.0 + frequency_penalty) aligns rng_counter (+1)
    ws.reset_slot(1)
    st_custom = SlotState(
        slot=1,
        sampling=SamplingParams(
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            frequency_penalty=0.2,
            seed=99,
        ),
        max_new_tokens=32,
        rng_stream=99,
        generated_token_counts={20: 3},
    )
    ws.rng_counter[1] = 7
    out_custom = verifier.execute(
        member_slots=[1],
        member_positions=[10],
        member_tokens=[[100, 20, 21, 22, 20]],
        temperatures=[0.6],
        rng_seeds=[99],
        rng_counters=[7],
        page_tables=pt,
        slot_states=[st_custom],
    )
    assert len(out_custom.next_tokens) == 1
    assert int(ws.rng_counter[1].item()) == 8  # Aligned with native verify_accept_step (+1)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("count", [1, 1272])
def test_mtp_draft_in_graph_banned_tokens_cuda_graph(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C5: MtpDraftExecutor with banned_tokens captures & replays CUDA Graph without fallback."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg_v41(vocab_size=ops.VOCAB_SIZE, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=dev)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    class _CudaStubDraft:
        def __init__(self) -> None:
            self.w1 = torch.zeros((ops.VOCAB_SIZE, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev)
            self.w2 = torch.zeros((ops.VOCAB_SIZE, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev)
            self.lm_head = object()
            self.forward_calls = 0

        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any) -> torch.Tensor:
            self.forward_calls += 1
            return torch.zeros((input_ids.shape[0], 32), dtype=torch.bfloat16, device=dev)

        def compute_sharded_base_logits(self, h: torch.Tensor) -> torch.Tensor:
            out = torch.full((h.shape[0], ops.VOCAB_SIZE), -10.0, dtype=torch.float32, device=dev)
            out[:, 11] = 10.0  # Will be banned
            out[:, 12] = 6.0   # Runner-up
            return out

        def markov_w1_weight(self) -> torch.Tensor:
            return self.w1

        def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
            return self.w2

    draft = _CudaStubDraft()
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[2], contexts=[1024])])
    ex = MtpDraftExecutor(cfg, ws, draft, builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner)
    ex.prepare(max_seqs=4)

    st_ban = SlotState(
        slot=1,
        sampling=SamplingParams(temperature=0.0),
        max_new_tokens=32,
        banned_tokens=(*range(1000, 999 + count), 11),
    )
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out1 = ex.execute(
            member_slots=[1],
            member_positions=[10],
            anchor_tokens=[5],
            spec_widths=[4],
            temperatures=[0.0],
            slot_states=[st_ban],
        )
    calls_after_capture = draft.forward_calls
    assert out1.draft_tokens_per_req == [[12, 12, 12, 12]]

    out2 = ex.execute(
        member_slots=[1],
        member_positions=[10],
        anchor_tokens=[5],
        spec_widths=[4],
        temperatures=[0.0],
        slot_states=[st_ban],
    )
    assert runner.replay_count == 2
    assert draft.forward_calls == calls_after_capture
    assert out2.draft_tokens_per_req == [[12, 12, 12, 12]]
