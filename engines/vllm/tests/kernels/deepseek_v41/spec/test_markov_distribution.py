# SPDX-License-Identifier: Apache-2.0
"""Markov draft distributions, residual sampling and mixed batches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.sampling import (
    has_native_filtered_sampling,
    verify_accept_filtered_step,
)
from vllm.keel.models.deepseek_v41.spec_verify import (
    SpecVerifyExecutor,
    _q_logits_match_slab,
)
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

pytestmark = pytest.mark.gpu

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_4_GPUS = CUDA_AVAILABLE and torch.cuda.device_count() >= 4

VOCAB_FULL = 129280
MARKOV_RANK = 256
DRAFT_BLOCK = 5


def _create_hx_group(tp: int, rows: int) -> list[int]:
    if tp <= 1:
        return [-1]
    handles: list[int] = []
    blobs: list[torch.Tensor] = []
    cap = max(rows, 256)
    for r in range(tp):
        with torch.cuda.device(r):
            h = ops.hx_create(r, tp, cap, use_ipc=False)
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
        if h >= 0:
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


def _make_sharp_logits(rows: int, vocab: int, *, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, vocab), generator=gen, dtype=torch.float32) * 1.15
    peaks = [17, 1023, 32319, 32320, 64640, 96960, 129279]
    for i, tok in enumerate(peaks):
        if tok < vocab:
            x[:, tok] = 11.2 - 0.5 * i
    return x


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_markov_draft_base2_distribution_and_qstats_accuracy():
    """Verify base-2 SFU Gumbel + LSE produces exact distribution & q_stats."""
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("native markov_draft_step unavailable")

    dev = torch.device("cuda:0")
    plan = ops.markov_prepare(1, True)
    torch.manual_seed(7)
    w1 = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16, device=dev)

    # 8-peak distribution spanning all 4 TP quadrants.
    support = [5, 1000, 32318, 32325, 64642, 65000, 96965, 129270]
    peak_vals = [10.0, 9.7, 9.4, 9.1, 8.8, 8.5, 8.2, 7.9]
    base_1 = torch.full((VOCAB_FULL,), -20.0, dtype=torch.float32, device=dev)
    for tok, val in zip(support, peak_vals):
        base_1[tok] = val

    temp = 0.6
    ref_p = F.softmax(base_1.double() / temp, dim=-1).cpu()
    ref_lse = float(torch.logsumexp(base_1.double() / temp, dim=-1).item())

    B = 512
    trials = 16  # 8192 independent draws
    base_b = base_1.view(1, 1, VOCAB_FULL).expand(B, 1, VOCAB_FULL).contiguous()
    anchors = torch.zeros((B,), dtype=torch.int32, device=dev)
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    temps = torch.full((B,), temp, dtype=torch.float32, device=dev)
    dtemps = torch.full((B,), temp, dtype=torch.float32, device=dev)
    pos = torch.full((B,), 10, dtype=torch.int32, device=dev)
    draft_out = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
    q_stats = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
    q_ws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)

    counts = torch.zeros((VOCAB_FULL,), dtype=torch.float64)
    for t in range(trials):
        seeds = torch.arange(t * B + 1, (t + 1) * B + 1, dtype=torch.int64, device=dev)
        ctrs = torch.full((B,), t, dtype=torch.int64, device=dev)
        torch.ops.keel_deepseek_v41.markov_draft_step(
            plan, -1, base_b, w1, w2, anchors, dev_b, temps, dtemps, seeds, ctrs, pos,
            False, draft_out, q_stats, None, q_ws, 1, None,
        )
        toks = draft_out[:, 0].cpu().tolist()
        for tok in toks:
            counts[tok] += 1.0
        if t == 0:
            qs0 = q_stats[:, 0, :].cpu()
            assert torch.isfinite(qs0).all(), "q_stats must have zero NaNs/Infs"
            lse_got = qs0[:, 0].double() + torch.log(qs0[:, 1].double())
            assert torch.allclose(
                lse_got, torch.full_like(lse_got, ref_lse), atol=5e-4, rtol=1e-4
            ), f"q_stats LSE mismatch: max err={(lse_got - ref_lse).abs().max().item()}"
            for i in range(16):
                tok_i = toks[i]
                expected_sel = float(base_1[tok_i].item()) / temp
                assert abs(float(qs0[i, 2].item()) - expected_sel) < 1e-4

    emp = counts / counts.sum()
    tv = 0.5 * float((emp - ref_p).abs().sum().item())
    max_err = float((emp - ref_p).abs().max().item())
    assert tv < 0.025, f"Markov draft TV distance too large: {tv:.4f}"
    assert max_err < 0.02, f"Markov draft max prob error too large: {max_err:.4f}"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize(
    "cfg_name,top_k,top_p,min_p,draft_temp",
    [
        ("dg0_tk40_tp95", 40, 0.95, 0.0, 0.6),
        ("dg1_tk40_tp95", 40, 0.95, 0.0, 0.0),
        ("dg0_tp95_only", 0, 0.95, 0.0, 0.6),
        ("dg0_minp05", 0, 1.0, 0.05, 0.6),
        ("dg0_unfiltered_1pass", 0, 1.0, 0.0, 0.6),
        ("dg1_unfiltered_1pass", 0, 1.0, 0.0, 0.0),
    ],
)
def test_verify_rejection_sampling_exact_marginal(
    cfg_name: str, top_k: int, top_p: float, min_p: float, draft_temp: float
):
    """Verify speculative rejection sampling marginal matches exact target p(x) for both
    filtered fast path and unfiltered 1-pass Bulk HX path."""
    if not has_native_filtered_sampling():
        pytest.skip("native filtered sampling unavailable")

    dev = torch.device("cuda:0")
    temp = 0.7
    # Build target p and shifted draft q over 8 tokens.
    p_row = torch.full((VOCAB_FULL,), -30.0, dtype=torch.float32, device=dev)
    q_row = torch.full((VOCAB_FULL,), -30.0, dtype=torch.float32, device=dev)
    toks = [10, 500, 32319, 32320, 64640, 65000, 96960, 129275]
    p_vals = [10.0, 9.6, 9.2, 8.8, 8.4, 8.0, 7.6, 7.2]
    q_vals = [8.6, 10.1, 8.9, 9.7, 8.2, 8.5, 7.1, 8.0]
    for tok, pv, qv in zip(toks, p_vals, q_vals):
        p_row[tok] = pv
        q_row[tok] = qv

    ref_p = _ref_filtered_probs_fp64(
        p_row.cpu(), temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p
    )
    ref_q = (
        F.softmax(q_row.double() / draft_temp, dim=-1).cpu()
        if draft_temp > 0.0
        else F.one_hot(torch.tensor(int(torch.argmax(q_row).item())), VOCAB_FULL).double()
    )

    B = 256
    trials = 24  # 6144 draws
    p_mat = p_row.view(1, VOCAB_FULL).expand(B * 2, VOCAB_FULL).contiguous()
    q_slab = q_row.view(1, 1, VOCAB_FULL).expand(B, DRAFT_BLOCK, VOCAB_FULL).contiguous()
    slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    qspans = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.full((B,), 20, dtype=torch.int32, device=dev),
        ],
        dim=-1,
    )
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    temps_t = torch.full((B,), temp, dtype=torch.float32, device=dev)
    dtemps_t = torch.full((B,), draft_temp, dtype=torch.float32, device=dev)
    tk_t = torch.full((B,), top_k, dtype=torch.int32, device=dev)
    tp_t = torch.full((B,), top_p, dtype=torch.float32, device=dev)
    mp_t = torch.full((B,), min_p, dtype=torch.float32, device=dev)

    # Precompute exact q_stats on GPU for dg0.
    q_scaled = q_row / max(draft_temp, 1e-6)
    q_max = float(q_scaled.max().item())
    q_sum = float(torch.exp(q_scaled - q_max).sum().item())

    acc_out = torch.empty((B,), dtype=torch.int32, device=dev)
    nxt_out = torch.empty((B,), dtype=torch.int32, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    counts = torch.zeros((VOCAB_FULL,), dtype=torch.float64)
    acc_total = 0

    for t in range(trials):
        if draft_temp > 0.0:
            draft_toks = torch.multinomial(ref_q, B, replacement=True, generator=gen).to(
                dtype=torch.int32, device=dev
            )
        else:
            draft_toks = torch.full((B,), int(torch.argmax(q_row).item()), dtype=torch.int32, device=dev)
        draft_mat = torch.zeros((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
        draft_mat[:, 0] = draft_toks

        q_stats = torch.zeros((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
        if draft_temp > 0.0:
            q_stats[:, 0, 0] = q_max
            q_stats[:, 0, 1] = q_sum
            q_stats[:, 0, 2] = q_scaled.index_select(0, draft_toks.long())

        seeds = torch.arange(t * B + 100, (t + 1) * B + 100, dtype=torch.int64, device=dev)
        ctrs = torch.full((B,), t, dtype=torch.int64, device=dev)
        verify_accept_filtered_step(
            hx_handle=-1,
            tp=1,
            target_logits=p_mat,
            query_spans=qspans,
            draft_tokens=draft_mat,
            device_req_count=dev_b,
            temperatures=temps_t,
            draft_temperatures=dtemps_t,
            top_k=tk_t,
            top_p=tp_t,
            min_p=mp_t,
            rng_seed=seeds,
            rng_counter=ctrs,
            q_stats=q_stats if draft_temp > 0.0 else None,
            q_logits=q_slab if draft_temp > 0.0 else None,
            q_logits_slot_ids=slot_ids if draft_temp > 0.0 else None,
            accepted_counts_out=acc_out,
            next_tokens_out=nxt_out,
        )
        acc_cpu = acc_out.cpu().tolist()
        nxt_cpu = nxt_out.cpu().tolist()
        dr_cpu = draft_toks.cpu().tolist()
        for a, nx, dx in zip(acc_cpu, nxt_cpu, dr_cpu):
            emitted = dx if a >= 1 else nx
            counts[emitted] += 1.0
            acc_total += int(a >= 1)

    emp = counts / counts.sum()
    tv = 0.5 * float((emp - ref_p).abs().sum().item())
    expected_acc = float(torch.minimum(ref_p, ref_q).sum().item())
    emp_acc = acc_total / (B * trials)
    assert tv < 0.03, f"[{cfg_name}] TV distance too large: {tv:.4f}"
    assert abs(emp_acc - expected_acc) < 0.03, (
        f"[{cfg_name}] Accept rate mismatch: got {emp_acc:.4f} vs expected {expected_acc:.4f}"
    )


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required for TP1-vs-TP4 parity")
@pytest.mark.parametrize("B,K", [(1, 4), (8, 4), (32, 4), (64, 4), (128, 3), (256, 2)])
def test_tp1_vs_tp4_exact_parity_mixed_batch(B: int, K: int):
    """Bit-exact TP=1 vs TP=4 parity on mixed batches (greedy + dg0 filtered + dg1 filtered
    + dg0 unfiltered + min_p + tie + all-nonfinite) across B=1..256."""
    if not has_native_filtered_sampling():
        pytest.skip("native filtered sampling unavailable")

    tp = 4
    vl = VOCAB_FULL // tp
    qlen = K + 1

    p_full = _make_sharp_logits(B * qlen, VOCAB_FULL, seed=700 + B * 13 + K)
    q_full = _make_sharp_logits(B * DRAFT_BLOCK, VOCAB_FULL, seed=900 + B * 17 + K).view(
        B, DRAFT_BLOCK, VOCAB_FULL
    )
    # Inject edge-case rows into larger batches: exact tie and all-nonfinite.
    if B >= 8:
        p_full[5 * qlen, :] = -10.0
        p_full[5 * qlen, 100:160] = 5.0  # 60-way exact tie across top_k=40!
        p_full[6 * qlen, :] = float("-inf")  # all nonfinite!

    temps_h = torch.full((B,), 0.6, dtype=torch.float32)
    dtemps_h = torch.full((B,), 0.6, dtype=torch.float32)
    tk_h = torch.zeros((B,), dtype=torch.int32)
    tp_h = torch.full((B,), 1.0, dtype=torch.float32)
    mp_h = torch.zeros((B,), dtype=torch.float32)
    for b in range(B):
        m5 = b % 5
        if m5 == 0:
            temps_h[b] = 0.0
            dtemps_h[b] = 0.0
        elif m5 == 1:
            tk_h[b] = 40
            tp_h[b] = 0.95
        elif m5 == 2:
            dtemps_h[b] = 0.0
            tp_h[b] = 0.95
            mp_h[b] = 0.05
        elif m5 == 3:
            # Unfiltered stochastic dg0 (hits 1-pass Bulk HX path!)
            pass
        else:
            # top_p only dg0
            tp_h[b] = 0.95

    draft_h = torch.randint(0, VOCAB_FULL, (B, DRAFT_BLOCK), dtype=torch.int32)
    for b in range(B):
        draft_h[b, 0] = 17  # high-prob peak so many accept & some reject
    seeds_h = torch.arange(5000, 5000 + B, dtype=torch.int64)
    ctrs_h = torch.arange(B, dtype=torch.int64) % 7
    qspans_h = torch.stack(
        [
            torch.arange(0, B * qlen, qlen, dtype=torch.int32),
            torch.full((B,), qlen, dtype=torch.int32),
            torch.full((B,), 33, dtype=torch.int32),
        ],
        dim=-1,
    )
    slot_ids_h = torch.arange(B, dtype=torch.int32)

    # Compute exact per-rank q_stats for TP=1 and TP=4.
    def _compute_qstats(q_shard: torch.Tensor) -> torch.Tensor:
        # q_shard: [B, DRAFT_BLOCK, W_local]
        qs = torch.zeros((B, DRAFT_BLOCK, 3), dtype=torch.float32)
        for b in range(B):
            dt = float(dtemps_h[b].item())
            if dt <= 0.0:
                continue
            sc = q_shard[b].double() / dt
            mx = sc.max(dim=-1).values
            se = torch.exp(sc - mx.unsqueeze(-1)).sum(dim=-1)
            qs[b, :, 0] = mx.float()
            qs[b, :, 1] = se.float()
            for j in range(K):
                qs[b, j, 2] = float("-inf")
        return qs

    # Run TP=1 reference on cuda:0
    dev0 = torch.device("cuda:0")
    qs1 = _compute_qstats(q_full)
    for b in range(B):
        dt = float(dtemps_h[b].item())
        if dt > 0.0:
            for j in range(K):
                tok = int(draft_h[b, j].item())
                qs1[b, j, 2] = float(q_full[b, j, tok].item()) / dt

    acc1 = torch.empty((B,), dtype=torch.int32, device=dev0)
    nxt1 = torch.empty((B,), dtype=torch.int32, device=dev0)
    verify_accept_filtered_step(
        hx_handle=-1,
        tp=1,
        target_logits=p_full.to(dev0),
        query_spans=qspans_h.to(dev0),
        draft_tokens=draft_h.to(dev0),
        device_req_count=torch.tensor([B], dtype=torch.int32, device=dev0),
        temperatures=temps_h.to(dev0),
        draft_temperatures=dtemps_h.to(dev0),
        top_k=tk_h.to(dev0),
        top_p=tp_h.to(dev0),
        min_p=mp_h.to(dev0),
        rng_seed=seeds_h.to(dev0),
        rng_counter=ctrs_h.clone().to(dev0),
        q_stats=qs1.to(dev0),
        q_logits=q_full.to(dev0),
        q_logits_slot_ids=slot_ids_h.to(dev0),
        accepted_counts_out=acc1,
        next_tokens_out=nxt1,
    )
    torch.cuda.synchronize(dev0)

    # Run TP=4 on cuda:0..3
    hx = _create_hx_group(tp, max(B * DRAFT_BLOCK, 256))
    streams = [torch.cuda.Stream(device=r) for r in range(tp)]
    acc4_list, nxt4_list = [], []
    try:
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            p_sh = p_full[:, r * vl : (r + 1) * vl].contiguous().to(dev)
            q_sh = q_full[:, :, r * vl : (r + 1) * vl].contiguous()
            qsr = _compute_qstats(q_sh)
            for b in range(B):
                dt = float(dtemps_h[b].item())
                if dt > 0.0:
                    for j in range(K):
                        tok = int(draft_h[b, j].item())
                        if r * vl <= tok < (r + 1) * vl:
                            qsr[b, j, 2] = float(q_sh[b, j, tok - r * vl].item()) / dt
            a_o = torch.empty((B,), dtype=torch.int32, device=dev)
            n_o = torch.empty((B,), dtype=torch.int32, device=dev)
            acc4_list.append(a_o)
            nxt4_list.append(n_o)
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                verify_accept_filtered_step(
                    hx_handle=hx[r],
                    tp=tp,
                    target_logits=p_sh,
                    query_spans=qspans_h.to(dev),
                    draft_tokens=draft_h.to(dev),
                    device_req_count=torch.tensor([B], dtype=torch.int32, device=dev),
                    temperatures=temps_h.to(dev),
                    draft_temperatures=dtemps_h.to(dev),
                    top_k=tk_h.to(dev),
                    top_p=tp_h.to(dev),
                    min_p=mp_h.to(dev),
                    rng_seed=seeds_h.to(dev),
                    rng_counter=ctrs_h.clone().to(dev),
                    q_stats=qsr.to(dev),
                    q_logits=q_sh.to(dev),
                    q_logits_slot_ids=slot_ids_h.to(dev),
                    accepted_counts_out=a_o,
                    next_tokens_out=n_o,
                )
        for r in range(tp):
            streams[r].synchronize()
    finally:
        _close_hx_group(hx)

    acc1_c = acc1.cpu()
    nxt1_c = nxt1.cpu()
    # All 4 ranks must be 100% bit-identical to each other AND match TP=1!
    for r in range(tp):
        assert torch.equal(acc4_list[r].cpu(), acc4_list[0].cpu()), f"rank {r} acc mismatch vs rank 0"
        assert torch.equal(nxt4_list[r].cpu(), nxt4_list[0].cpu()), f"rank {r} nxt mismatch vs rank 0"
    assert torch.equal(acc4_list[0].cpu(), acc1_c), (
        f"TP4 vs TP1 accepted mismatch at B={B} K={K}: "
        f"{(acc4_list[0].cpu() != acc1_c).nonzero().flatten().tolist()[:10]}"
    )
    assert torch.equal(nxt4_list[0].cpu(), nxt1_c), (
        f"TP4 vs TP1 next_token mismatch at B={B} K={K}: "
        f"{(nxt4_list[0].cpu() != nxt1_c).nonzero().flatten().tolist()[:10]}"
    )


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required for TP1-vs-TP4 Markov parity")
@pytest.mark.parametrize("B,K", [(1, 4), (32, 4), (64, 4), (128, 3), (256, 2)])
def test_markov_draft_tp1_vs_tp4_exact_parity_mixed_dtemps(B: int, K: int):
    """Bit-exact TP=1 vs TP=4 parity for Markov draft with mixed dg0 + dg1 + greedy."""
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("native markov_draft_step unavailable")

    tp = 4
    vl = VOCAB_FULL // tp
    torch.manual_seed(101 + B)
    w1_h = (torch.randn((VOCAB_FULL, MARKOV_RANK)) * 0.02).to(torch.bfloat16)
    w2_h = (torch.randn((VOCAB_FULL, MARKOV_RANK)) * 0.02).to(torch.bfloat16)
    base_h = _make_sharp_logits(B * K, VOCAB_FULL, seed=303 + B).view(B, K, VOCAB_FULL)
    anc_h = torch.randint(0, VOCAB_FULL, (B,), dtype=torch.int32)
    temps_h = torch.full((B,), 0.6, dtype=torch.float32)
    dtemps_h = torch.tensor([0.0 if (i % 3 == 0) else 0.6 for i in range(B)], dtype=torch.float32)
    seeds_h = torch.arange(2000, 2000 + B, dtype=torch.int64)
    ctrs_h = torch.zeros((B,), dtype=torch.int64)
    pos_h = torch.full((B,), 42, dtype=torch.int32)

    dev0 = torch.device("cuda:0")
    p1 = ops.markov_prepare(1, True)
    out1 = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dev0)
    qs1 = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev0)
    qw1 = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev0)
    torch.ops.keel_deepseek_v41.markov_draft_step(
        p1, -1, base_h.to(dev0), w1_h.to(dev0), w2_h.to(dev0), anc_h.to(dev0),
        torch.tensor([B], dtype=torch.int32, device=dev0),
        temps_h.to(dev0), dtemps_h.to(dev0), seeds_h.to(dev0), ctrs_h.to(dev0), pos_h.to(dev0),
        False, out1, qs1, None, qw1, K, None,
    )
    torch.cuda.synchronize(dev0)

    hx = _create_hx_group(tp, max(B * 16, 256))
    streams = [torch.cuda.Stream(device=r) for r in range(tp)]
    outs4 = []
    try:
        plans4 = []
        for r in range(tp):
            with torch.cuda.device(r):
                plans4.append(ops.markov_prepare(tp, True))
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            o4 = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
            qs4 = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
            qw4 = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)
            outs4.append(o4)
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                torch.ops.keel_deepseek_v41.markov_draft_step(
                    plans4[r], hx[r],
                    base_h[:, :, r * vl : (r + 1) * vl].contiguous().to(dev),
                    w1_h.to(dev), w2_h[r * vl : (r + 1) * vl].contiguous().to(dev),
                    anc_h.to(dev), torch.tensor([B], dtype=torch.int32, device=dev),
                    temps_h.to(dev), dtemps_h.to(dev), seeds_h.to(dev), ctrs_h.to(dev), pos_h.to(dev),
                    False, o4, qs4, None, qw4, K, None,
                )
        for r in range(tp):
            streams[r].synchronize()
    finally:
        _close_hx_group(hx)

    for r in range(tp):
        assert torch.equal(outs4[r][:, :K].cpu(), outs4[0][:, :K].cpu())
    assert torch.equal(outs4[0][:, :K].cpu(), out1[:, :K].cpu()), f"Markov TP4 vs TP1 mismatch at B={B} K={K}"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_q_logits_match_slab_mixed_batch_allows_missing_dg1_slots():
    """Verify `_q_logits_match_slab` accepts mixed dg0 + dg1 + greedy batches where greedy/dg1
    slots have no entry in `q_logits_by_slot`."""
    dev = torch.device("cuda:0")
    slab = torch.zeros((8, DRAFT_BLOCK, 64), dtype=torch.float32, device=dev)
    ws = SimpleNamespace(_draft_q_logits_slab=slab)

    # Slots [0, 1, 2, 3]: 0=greedy, 1=dg0, 2=dg1, 3=dg0 -> only slots 1 and 3 present in dict.
    ql_map = {1: slab[1], 3: slab[3]}
    got_slab, matched = _q_logits_match_slab(
        ws, [0, 1, 2, 3], ql_map, draft_temperatures=[0.0, 0.6, 0.0, 0.6]
    )
    assert matched is True
    assert got_slab is slab

    # If a dg0 slot is missing, must NOT claim slab match!
    _, matched_missing = _q_logits_match_slab(
        ws, [0, 1, 2, 3], {1: slab[1]}, draft_temperatures=[0.0, 0.6, 0.0, 0.6]
    )
    assert matched_missing is False

    # If a present tensor is NOT a view of slab[s], must NOT claim slab match!
    other = torch.zeros((DRAFT_BLOCK, 64), dtype=torch.float32, device=dev)
    _, matched_alien = _q_logits_match_slab(
        ws, [0, 1, 2, 3], {1: slab[1], 3: other}, draft_temperatures=[0.0, 0.6, 0.0, 0.6]
    )
    assert matched_alien is False


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_mixed_batch_zero_eager_and_single_unified_verify_graph_key(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end SpecVerifyExecutor + MtpDraftExecutor CUDA Graph test verifying:
    1. Mixed batches (greedy + dg0 filtered + dg1 filtered + dg0 unfiltered) stay on CUDA Graph
       with ZERO Eager fallback (`cg_fail == 0`).
    2. Pure dg0, pure dg1, pure unfiltered stoch, pure filtered stoch, and mixed batches all
       share ONE single SPEC_VERIFY CUDA Graph key (zero extra runtime graph captures!).
    3. Mixed batch with banned_tokens also runs in-graph with zero eager fallback and respects bans.
    """
    if not has_native_filtered_sampling():
        pytest.skip("native filtered sampling unavailable")

    dev = torch.device("cuda:0")
    vocab = VOCAB_FULL
    hidden = 64
    cfg = DeepSeekV41Config(
        vocab_size=vocab,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1, 1),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=0,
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
        num_draft_layers=0,
        dspark_target_layer_ids=(0, 1),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=MARKOV_RANK,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=4,
    )
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=dev)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(device=dev)
    runner.register_buckets(
        [
            StepBucket(ExecMode.SPEC_VERIFY, [4, 8], [8192]),
            StepBucket(ExecMode.SPEC_DRAFT, [4, 8], [8192]),
        ]
    )

    # Lightweight deterministic trunk + lm_head compatible with CUDA Graph capture.
    torch.manual_seed(55)
    fixed_logits_row = _make_sharp_logits(1, vocab, seed=88).to(dev)

    class _MockModel:
        def __init__(self) -> None:
            self.draft = None
            self.engram = None
            self.lm_head = SimpleNamespace(weight=torch.empty((vocab, hidden), dtype=torch.bfloat16, device=dev))
            self.forward_calls = 0

        def forward_trunk(self, input_ids, positions, step_meta, **kwargs):
            self.forward_calls += 1
            h = torch.zeros((input_ids.shape[0], hidden), dtype=torch.bfloat16, device=dev)
            return h, None

        def compute_sharded_logits(self, h):
            # Broadcast fixed sharp logits across all rows (CUDA-graph-safe).
            return fixed_logits_row.expand(h.shape[0], vocab).contiguous()

    model = _MockModel()
    exec_v = SpecVerifyExecutor(
        cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )

    # Allocate workspace q_logits slab & q_stats as MtpDraftExecutor does.
    slab = ws.ensure_draft_q_logits(vocab)
    ws._draft_q_logits_slab = slab
    slab.copy_(fixed_logits_row.view(1, 1, vocab).expand_as(slab))
    ws.draft_q_stats[:, :, 0] = 18.0
    ws.draft_q_stats[:, :, 1] = 3.0
    ws.draft_q_stats[:, :, 2] = 18.0

    def _mk_state(slot: int, temp: float, top_k: int, top_p: float, min_p: float, banned: tuple[int, ...] = ()) -> SlotState:
        st = SlotState(
            slot=slot,
            sampling=SamplingParams(temperature=temp, top_k=top_k, top_p=top_p),
            max_new_tokens=64,
        )
        st.min_p = min_p
        st.banned_tokens = banned
        return st

    slots = [0, 1, 2, 3]
    positions = [10, 10, 10, 10]
    tokens = [[17, 17, 1023, 32319, 32320] for _ in range(4)]

    # 1) Pure dg0 filtered (top_k=40, top_p=0.95)
    st_dg0 = [_mk_state(s, 0.6, 40, 0.95, 0.0) for s in slots]
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        exec_v.execute(
            member_slots=slots, member_positions=positions, member_tokens=tokens,
            temperatures=[0.6] * 4, draft_temperatures=[0.6] * 4,
            q_logits_by_slot={s: slab[s] for s in slots}, slot_states=st_dg0,
        )
    assert len(runner._failed_keys) == 0
    verify_keys_after_dg0 = [k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY]
    assert len(verify_keys_after_dg0) == 1

    calls_before_replay = model.forward_calls

    # 2) Pure dg1 (draft_temperatures=0, q_logits_by_slot=None!) -> MUST hit exact SAME graph key!
    st_dg1 = [_mk_state(s, 0.6, 40, 0.95, 0.0) for s in slots]
    exec_v.execute(
        member_slots=slots, member_positions=positions, member_tokens=tokens,
        temperatures=[0.6] * 4, draft_temperatures=[0.0] * 4,
        q_logits_by_slot=None, slot_states=st_dg1,
    )
    assert model.forward_calls == calls_before_replay, "dg1 must replay cached graph without re-capture or eager!"
    assert len([k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY]) == 1

    # 3) Unfiltered stochastic dg0 (top_k=0, top_p=1.0, min_p=0.0) -> MUST hit exact SAME graph key!
    st_unfilt = [_mk_state(s, 0.6, 0, 1.0, 0.0) for s in slots]
    exec_v.execute(
        member_slots=slots, member_positions=positions, member_tokens=tokens,
        temperatures=[0.6] * 4, draft_temperatures=[0.6] * 4,
        q_logits_by_slot={s: slab[s] for s in slots}, slot_states=st_unfilt,
    )
    assert model.forward_calls == calls_before_replay, "unfiltered stoch must replay cached unified graph!"
    assert len([k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY]) == 1

    # 4) Mixed batch: greedy + dg0 filtered + dg1 min_p + dg0 unfiltered -> MUST hit exact SAME graph key!
    st_mixed = [
        _mk_state(0, 0.0, 0, 1.0, 0.0),      # greedy
        _mk_state(1, 0.6, 40, 0.95, 0.0),    # dg0 filtered
        _mk_state(2, 0.6, 0, 0.95, 0.05),    # dg1 min_p + top_p
        _mk_state(3, 0.6, 0, 1.0, 0.0),      # dg0 unfiltered
    ]
    out_mixed = exec_v.execute(
        member_slots=slots, member_positions=positions, member_tokens=tokens,
        temperatures=[0.0, 0.6, 0.6, 0.6], draft_temperatures=[0.0, 0.6, 0.0, 0.6],
        q_logits_by_slot={1: slab[1], 3: slab[3]},  # greedy/dg1 slots intentionally absent!
        slot_states=st_mixed,
    )
    assert model.forward_calls == calls_before_replay, "mixed batch must replay cached unified graph (zero eager)!"
    assert len([k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY]) == 1
    assert len(runner._failed_keys) == 0
    # Greedy slot 0 must pick exact argmax peak (17).
    assert out_mixed.next_tokens[0] == 17

    # 5) Mixed batch WITH banned_tokens (banning top peak 17 on slot 0 and 1, none on 2 and 3).
    ban_ids = tuple([17, 1023] + list(range(2000, 3270)))  # 1,272 banned tokens!
    st_ban = [
        _mk_state(0, 0.0, 0, 1.0, 0.0, banned=ban_ids),
        _mk_state(1, 0.6, 40, 0.95, 0.0, banned=ban_ids),
        _mk_state(2, 0.6, 0, 0.95, 0.05, banned=()),
        _mk_state(3, 0.6, 0, 1.0, 0.0, banned=()),
    ]
    out_ban = exec_v.execute(
        member_slots=slots, member_positions=positions, member_tokens=tokens,
        temperatures=[0.0, 0.6, 0.6, 0.6], draft_temperatures=[0.0, 0.6, 0.0, 0.6],
        q_logits_by_slot={1: slab[1], 3: slab[3]},
        slot_states=st_ban,
    )
    assert len(runner._failed_keys) == 0
    # Slot 0 banned 17 and 1023, so greedy must pick next highest peak (32319)!
    assert out_ban.next_tokens[0] == 32319
    assert out_ban.next_tokens[1] not in (17, 1023)
    # Second replay with banned must hit graph without invoking forward_trunk!
    calls_after_ban = model.forward_calls
    out_ban2 = exec_v.execute(
        member_slots=slots, member_positions=positions, member_tokens=tokens,
        temperatures=[0.0, 0.6, 0.6, 0.6], draft_temperatures=[0.0, 0.6, 0.0, 0.6],
        q_logits_by_slot={1: slab[1], 3: slab[3]},
        slot_states=st_ban,
    )
    assert model.forward_calls == calls_after_ban, "banned mixed batch must replay CUDA Graph!"
    assert out_ban2.next_tokens[0] == 32319
