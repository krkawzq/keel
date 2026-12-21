# SPDX-License-Identifier: Apache-2.0
"""Stochastic verification, auxiliary buffers and draft logits."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.sampling import (
    VOCAB_FULL,
    _close_hx_group,
    _create_hx_group,
    _ref_filtered_probs_fp64,
)
from vllm.keel.ipc.protocol import MEMBER_FLAG_SAMPLE, ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepMember,
)
from vllm.keel.models.deepseek_v41.sampling import (
    apply_logits_mask_penalties_sharded,
    has_native_filtered_sampling,
    sample_decode_filtered_step,
    verify_accept_filtered_step,
)
from vllm.keel.models.deepseek_v41.spec_verify import (
    SpecVerifyOutput,
    _VerifyFilterAuxBuffers,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_4_GPUS = CUDA_AVAILABLE and torch.cuda.device_count() >= 4

MARKOV_RANK = 256
DRAFT_BLOCK = 5


def _make_sharp_llm_logits(
    rows: int, vocab: int, *, seed: int = 42, device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, vocab), generator=gen, dtype=torch.float32) * 1.2
    for r in range(rows):
        for j in range(12):
            tid = int(torch.randint(0, vocab, (1,), generator=gen).item())
            x[r, tid] = 10.5 - 0.55 * j
    return x.to(device=device, dtype=torch.float32)


def _build_local_q_stats(
    q_local: torch.Tensor, draft_tokens: torch.Tensor, dtemps: torch.Tensor, vocab_begin: int
) -> torch.Tensor:
    """Compute per-rank local q_stats [B, BLK, 3] = (lse_max, lse_sumexp, selected_scaled)."""
    B, blk, vl = q_local.shape
    out = torch.empty((B, blk, 3), dtype=torch.float32, device=q_local.device)
    for b in range(B):
        td = float(dtemps[b].item())
        if td <= 0.0:
            out[b].fill_(0.0)
            continue
        scaled = q_local[b] / td
        mx = scaled.max(dim=-1).values
        se = torch.exp(scaled - mx.unsqueeze(-1)).sum(dim=-1)
        out[b, :, 0] = mx
        out[b, :, 1] = se
        for j in range(blk):
            tok = int(draft_tokens[b, j].item())
            if vocab_begin <= tok < vocab_begin + vl:
                out[b, j, 2] = scaled[j, tok - vocab_begin]
            else:
                out[b, j, 2] = float("-inf")
    return out


# ------------------------------------------------------------------ 1. Host Aux & Fast-Path Tests


def test_verify_filter_aux_buffers_uniform_fast_path() -> None:
    """Uniform filter fast-path caches key, avoids rebuilds, and detects changes."""
    aux = _VerifyFilterAuxBuffers(req_cap=8, banned_cap=0, device=torch.device("cpu"))
    slots = [
        SlotState(
            slot=i,
            sampling=SamplingParams(temperature=0.6, top_p=0.95, top_k=0),
            max_new_tokens=100,
            min_p=0.0,
        )
        for i in range(4)
    ]
    aux.populate(slots, include_filters=True, include_banned=False)
    k1 = aux._filter_key
    assert k1 is not None
    assert aux.top_k_dev[:4].tolist() == [0, 0, 0, 0]
    assert pytest.approx(aux.top_p_dev[:4].tolist(), abs=1e-6) == [0.95] * 4
    assert aux.min_p_dev[:4].tolist() == [0.0] * 4

    aux.populate(slots, include_filters=True, include_banned=False)
    assert aux._filter_key == k1

    slots[2] = SlotState(
        slot=2,
        sampling=SamplingParams(temperature=0.6, top_p=0.8, top_k=40),
        max_new_tokens=100,
        min_p=0.05,
    )
    aux.populate(slots, include_filters=True, include_banned=False)
    assert aux._filter_key != k1
    assert aux.top_k_dev[:4].tolist() == [0, 0, 40, 0]
    assert pytest.approx(aux.top_p_dev[2].item(), abs=1e-6) == 0.8
    assert pytest.approx(aux.min_p_dev[2].item(), abs=1e-6) == 0.05


def test_verify_mixed_deny_lists_refresh_captured_rows() -> None:
    aux = _VerifyFilterAuxBuffers(
        req_cap=4, banned_cap=8, device=torch.device("cpu"),
        vocab_begin=32, local_width=32, vocab_size=64, row_cap=20,
    )
    def state(slot, ids):
        return SlotState(
            slot=slot, sampling=SamplingParams(), max_new_tokens=32,
            banned_tokens=ids,
        )

    a = state(0, (1, 2, 3, 33, 42))
    b = state(1, (1, 2, 3, 34, 43))
    ptr = aux.banned_dev.data_ptr()
    for rows, expected in (
        ([a, a], [[33, 42], [33, 42]]),
        ([a, b], [[33, 42], [34, 43]]),
        ([b, a], [[34, 43], [33, 42]]),
        ([state(0, ())], [[-1, -1], [-1, -1]]),
    ):
        aux.prepare_constraints(rows, verify=True)
        assert aux.banned_dev.data_ptr() == ptr
        assert aux.banned_dev[:2, :2].tolist() == expected
        assert aux.banned_active_count_dev.item() == (2 if len(rows) == 2 else 0)


def test_engine_q_logits_slab_passthrough_skips_per_slot_slice() -> None:
    """Engine SpecVerify passes workspace slab directly without calling get_slot_q_logits."""
    from tests.keel.helpers.frontier import _tiny_cfg
    from vllm.keel.ipc.codec import SlotRef
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    class _FakeMtp(MtpDraftExecutor):
        def __init__(self, cfg, workspace, model, builder) -> None:
            super().__init__(cfg, workspace, model, builder)
            self._slot_has_q_logits.update(range(4))
            self.cleared: list[int] = []

        def get_slot_q_logits(self, slot: int) -> torch.Tensor | None:
            raise AssertionError(
                "get_slot_q_logits should NOT be called on slab fast path!"
            )

        def clear_slot(self, slot: int) -> None:
            self.cleared.append(slot)
            self._slot_has_q_logits.discard(slot)

    captured: dict[str, Any] = {}

    class _FakeVerify:
        def execute(self, **kwargs: Any) -> SpecVerifyOutput:
            captured.update(kwargs)
            n = len(kwargs["member_slots"])
            return SpecVerifyOutput(
                accepted_counts=[1] * n,
                next_tokens=[12] * n,
                committed_positions=[p + 2 for p in kwargs["member_positions"]],
                emitted_tokens_per_req=[[11, 12] for _ in range(n)],
                logprobs_per_req=None,
                gpu_last_sampled_updated=True,
            )

    cfg = _tiny_cfg(num_draft_layers=1)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", enable_cuda_graph=False, max_seqs=8,
        max_batch_tokens=64, dry_run=False,
    )
    eng.model = object()
    eng.meta_builder = object()
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=8, max_batch_tokens=64, device=eng.device
    )
    eng.mtp_executor = _FakeMtp(cfg, eng.workspace, eng.model, eng.meta_builder)
    slab = eng.mtp_executor._ensure_q_logits_slab(cfg.vocab_size)
    eng.verify_executor = _FakeVerify()
    eng._vllm_config = None
    eng._slot_gpu_last_sampled = [True] * 8
    eng._slot_gpu_draft_valid = [True] * 8
    eng._slot_clean = [False] * 8

    for s in range(4):
        st = SlotState(
            slot=s,
            ref=SlotRef(s, 1),
            sampling=SamplingParams(temperature=0.6, top_p=0.95, draft_greedy=False),
            max_new_tokens=100,
        )
        st.position = 10
        st.last_sampled_token = 5
        st.draft_tokens = [6, 7, 8, 9]
        eng.slots.install(st)

    members = [
        StepMember(
            slot=s,
            input_source=InputSource.USE_DRAFT_BUFFER,
            spec_width=4,
            position=10,
            flags=MEMBER_FLAG_SAMPLE,
            tokens_offset=0,
            tokens_len=0,
        )
        for s in range(4)
    ]
    batch = StepBatch(mode=ExecMode.SPEC_VERIFY, members=members, tokens=[])
    out = eng._execute_spec_verify(batch, collect_results=True)
    assert len(out) == 4
    assert captured["q_logits_slab"] is slab
    assert captured["q_logits_by_slot"] is None
    assert captured["input_source_flags"] == [2, 2, 2, 2]
    assert eng.mtp_executor.cleared == [0, 1, 2, 3]


# ------------------------------------------------------------------ 2. Decode Filtered Kernel Tests


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
@pytest.mark.parametrize("B", [1, 8, 64, 128])
def test_sample_decode_filtered_tp1_distribution_and_edge_cases(B: int) -> None:
    """Optimized sample_decode_filtered_step matches FP64 reference on sharp/flat/edge rows."""
    device = torch.device("cuda:0")
    vocab = 16384
    logits_f32 = _make_sharp_llm_logits(B, vocab, seed=100 + B, device=device)
    if B >= 8:
        logits_f32[1] = torch.randn((vocab,), device=device, dtype=torch.float32) * 0.5
        logits_f32[2].fill_(float("-inf"))
        logits_f32[3].fill_(-10.0)
        logits_f32[3, 100:116] = 5.0  # 16-way exact tie

    hx = _create_hx_group(1, B)
    try:
        dev_rows = torch.tensor([B], dtype=torch.int32, device=device)
        row_req = torch.arange(B, dtype=torch.int32, device=device)
        temps = torch.full((B,), 0.6, dtype=torch.float32, device=device)
        top_k = torch.zeros((B,), dtype=torch.int32, device=device)
        top_p = torch.full((B,), 0.95, dtype=torch.float32, device=device)
        min_p = torch.zeros((B,), dtype=torch.float32, device=device)
        if B >= 8:
            top_k[4] = 40
            top_p[4] = 1.0
            top_k[5] = 40
            top_p[5] = 0.9
            min_p[5] = 0.05
            temps[6] = 0.0
        seeds = torch.arange(1000, 1000 + B, dtype=torch.int64, device=device)
        ctrs = torch.zeros((B,), dtype=torch.int64, device=device)
        pos = torch.full((B,), 17, dtype=torch.int32, device=device)
        out = torch.empty((B,), dtype=torch.int32, device=device)

        sample_decode_filtered_step(
            hx_handle=hx[0],
            tp=1,
            logits=logits_f32,
            device_row_count=dev_rows,
            row_requests=row_req,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            positions=pos,
            tokens_out=out,
        )
        torch.cuda.synchronize(device)
        toks = out.cpu().tolist()
        for b in range(B):
            if B >= 8 and b == 2:
                assert toks[b] == -1
            else:
                assert 0 <= toks[b] < vocab
        if B >= 8:
            assert 100 <= toks[3] < 116
            assert toks[6] == int(torch.argmax(logits_f32[6]).item())

        trials = 2000
        row0_rep = logits_f32[0:1].expand(trials, vocab).contiguous()
        hx_t = _create_hx_group(1, trials)
        try:
            out_t = torch.empty((trials,), dtype=torch.int32, device=device)
            sample_decode_filtered_step(
                hx_handle=hx_t[0],
                tp=1,
                logits=row0_rep,
                device_row_count=torch.tensor([trials], dtype=torch.int32, device=device),
                row_requests=torch.arange(trials, dtype=torch.int32, device=device),
                temperatures=torch.full((trials,), 0.6, dtype=torch.float32, device=device),
                top_k=torch.zeros((trials,), dtype=torch.int32, device=device),
                top_p=torch.full((trials,), 0.95, dtype=torch.float32, device=device),
                min_p=torch.zeros((trials,), dtype=torch.float32, device=device),
                rng_seed=torch.arange(5000, 5000 + trials, dtype=torch.int64, device=device),
                rng_counter=torch.zeros((trials,), dtype=torch.int64, device=device),
                positions=torch.zeros((trials,), dtype=torch.int32, device=device),
                tokens_out=out_t,
            )
            torch.cuda.synchronize(device)
            ref_p = _ref_filtered_probs_fp64(
                logits_f32[0].cpu(), temperature=0.6, top_p=0.95
            )
            counts = torch.bincount(out_t.cpu().long(), minlength=vocab).double()
            emp_p = counts / float(trials)
            out_of_support_mass = emp_p[ref_p == 0.0].sum().item()
            assert out_of_support_mass < 0.005, f"out_of_support={out_of_support_mass}"
            max_err = (emp_p - ref_p).abs().max().item()
            assert max_err < 0.035, f"max_err={max_err}"
        finally:
            _close_hx_group(hx_t)
    finally:
        _close_hx_group(hx)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_4_GPUS and has_native_filtered_sampling()),
    reason="4 GPUs + native filtered sampling required",
)
def test_sample_decode_filtered_tp1_vs_tp4_exact_parity() -> None:
    """TP=4 sharded sample_decode_filtered_step matches TP=1 bit-for-bit."""
    B = 32
    V_full = VOCAB_FULL
    V_local = V_full // 4
    logits_full = _make_sharp_llm_logits(B, V_full, seed=777, device=torch.device("cpu"))
    temps_h = torch.full((B,), 0.6, dtype=torch.float32)
    tk_h = torch.zeros((B,), dtype=torch.int32)
    tp_h = torch.full((B,), 0.95, dtype=torch.float32)
    mp_h = torch.zeros((B,), dtype=torch.float32)
    for b in range(B):
        if b % 4 == 1:
            tk_h[b] = 40
            tp_h[b] = 1.0
        elif b % 4 == 2:
            tk_h[b] = 50
            tp_h[b] = 0.9
            mp_h[b] = 0.05
        elif b % 4 == 3:
            temps_h[b] = 0.0
    seeds_h = torch.arange(2000, 2000 + B, dtype=torch.int64)
    pos_h = torch.arange(10, 10 + B, dtype=torch.int32)

    hx1 = _create_hx_group(1, B)
    try:
        d0 = torch.device("cuda:0")
        out1 = torch.empty((B,), dtype=torch.int32, device=d0)
        sample_decode_filtered_step(
            hx_handle=hx1[0],
            tp=1,
            logits=logits_full.to(d0),
            device_row_count=torch.tensor([B], dtype=torch.int32, device=d0),
            row_requests=torch.arange(B, dtype=torch.int32, device=d0),
            temperatures=temps_h.to(d0),
            top_k=tk_h.to(d0),
            top_p=tp_h.to(d0),
            min_p=mp_h.to(d0),
            rng_seed=seeds_h.to(d0),
            rng_counter=torch.zeros((B,), dtype=torch.int64, device=d0),
            positions=pos_h.to(d0),
            tokens_out=out1,
        )
        torch.cuda.synchronize(d0)
        toks_tp1 = out1.cpu().tolist()
    finally:
        _close_hx_group(hx1)

    hx4 = _create_hx_group(4, B)
    try:
        outs4: list[torch.Tensor] = []
        for r in range(4):
            dr = torch.device(f"cuda:{r}")
            with torch.cuda.device(dr):
                out_r = torch.empty((B,), dtype=torch.int32, device=dr)
                sample_decode_filtered_step(
                    hx_handle=hx4[r],
                    tp=4,
                    logits=logits_full[:, r * V_local : (r + 1) * V_local].contiguous().to(dr),
                    device_row_count=torch.tensor([B], dtype=torch.int32, device=dr),
                    row_requests=torch.arange(B, dtype=torch.int32, device=dr),
                    temperatures=temps_h.to(dr),
                    top_k=tk_h.to(dr),
                    top_p=tp_h.to(dr),
                    min_p=mp_h.to(dr),
                    rng_seed=seeds_h.to(dr),
                    rng_counter=torch.zeros((B,), dtype=torch.int64, device=dr),
                    positions=pos_h.to(dr),
                    tokens_out=out_r,
                )
                outs4.append(out_r)
        for r in range(4):
            torch.cuda.synchronize(r)
        for r in range(4):
            assert outs4[r].cpu().tolist() == toks_tp1, f"TP=4 rank {r} mismatch vs TP=1"
    finally:
        _close_hx_group(hx4)


# ------------------------------------------------------------------ 3. 2-Phase Parallel Verify Tests


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
@pytest.mark.parametrize("B,K", [(1, 4), (8, 4), (64, 3), (128, 4)])
def test_verify_accept_filtered_2phase_direct_slab_and_banned(B: int, K: int) -> None:
    """2-phase parallel verify matches contiguous q_logits when indexing q_slab[slot_ids[b]] directly."""
    device = torch.device("cuda:0")
    vocab = 16384
    qlen = K + 1
    total_rows = B * qlen
    max_seqs = max(256, B * 2)

    p_logits = _make_sharp_llm_logits(total_rows, vocab, seed=300 + B, device=device)
    q_logits_contig = _make_sharp_llm_logits(B * DRAFT_BLOCK, vocab, seed=900 + B, device=device)

    slot_ids = torch.tensor([(b * 7 + 3) % max_seqs for b in range(B)], dtype=torch.int32, device=device)
    assert len(set(slot_ids.cpu().tolist())) == B

    draft_tokens = torch.zeros((B, DRAFT_BLOCK), dtype=torch.int32, device=device)
    for b in range(B):
        for j in range(K):
            if b % 3 == 0:
                draft_tokens[b, j] = int(torch.argmax(p_logits[b * qlen + j]).item())
                q_logits_contig[b * DRAFT_BLOCK + j] = p_logits[b * qlen + j]
            elif b % 3 == 1 and j < K // 2:
                draft_tokens[b, j] = int(torch.argmax(p_logits[b * qlen + j]).item())
                q_logits_contig[b * DRAFT_BLOCK + j] = p_logits[b * qlen + j]
            else:
                draft_tokens[b, j] = int(torch.argmax(q_logits_contig[b * DRAFT_BLOCK + j]).item())

    q_slab = torch.full((max_seqs, DRAFT_BLOCK, vocab), -999.0, dtype=torch.float32, device=device)
    q_slab[slot_ids.long()] = q_logits_contig.view(B, DRAFT_BLOCK, vocab)

    banned_list = list(range(5000, 6272))
    banned_t = torch.tensor(banned_list, dtype=torch.int32, device=device).unsqueeze(0).expand(B, -1).contiguous()
    row_req = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(qlen)
    apply_logits_mask_penalties_sharded(
        p_logits,
        vocab_begin=0,
        device_row_count=torch.tensor([total_rows], dtype=torch.int32, device=device),
        row_requests=row_req,
        banned_tokens=banned_t,
        banned_fill_value=float("-inf"),
    )

    temps = torch.full((B,), 0.6, dtype=torch.float32, device=device)
    dtemps = torch.full((B,), 0.6, dtype=torch.float32, device=device)
    dtemps[3::4] = 0.0  # mix dg1
    top_k = torch.zeros((B,), dtype=torch.int32, device=device)
    top_p = torch.full((B,), 0.95, dtype=torch.float32, device=device)
    min_p = torch.zeros((B,), dtype=torch.float32, device=device)
    if B >= 8:
        top_k[2] = 32
        min_p[4] = 0.05

    q_stats = _build_local_q_stats(q_logits_contig.view(B, DRAFT_BLOCK, vocab), draft_tokens, dtemps, 0)
    qspans = torch.stack(
        [
            torch.arange(0, total_rows, qlen, dtype=torch.int32, device=device),
            torch.full((B,), qlen, dtype=torch.int32, device=device),
            torch.full((B,), 100, dtype=torch.int32, device=device),
        ],
        dim=-1,
    )

    hx = _create_hx_group(1, total_rows)
    try:
        def _run(use_slab: bool) -> tuple[list[int], list[int]]:
            acc = torch.empty((B,), dtype=torch.int32, device=device)
            nxt = torch.full((B,), -1, dtype=torch.int32, device=device)
            verify_accept_filtered_step(
                hx_handle=hx[0],
                tp=1,
                target_logits=p_logits,
                query_spans=qspans,
                draft_tokens=draft_tokens,
                accepted_counts_out=acc,
                next_tokens_out=nxt,
                device_req_count=torch.tensor([B], dtype=torch.int32, device=device),
                temperatures=temps,
                draft_temperatures=dtemps,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                rng_seed=torch.arange(42, 42 + B, dtype=torch.int64, device=device),
                rng_counter=torch.zeros((B,), dtype=torch.int64, device=device),
                q_stats=q_stats,
                q_logits=q_slab if use_slab else q_logits_contig.view(B, DRAFT_BLOCK, vocab),
                q_logits_slot_ids=slot_ids if use_slab else None,
            )
            torch.cuda.synchronize(device)
            return acc.cpu().tolist(), nxt.cpu().tolist()

        acc_c, nxt_c = _run(use_slab=False)
        acc_s, nxt_s = _run(use_slab=True)
        assert acc_s == acc_c
        assert nxt_s == nxt_c

        banned_set = set(banned_list)
        for b in range(B):
            assert 0 <= acc_s[b] <= K
            assert nxt_s[b] not in banned_set
    finally:
        _close_hx_group(hx)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
def test_verify_accept_filtered_2phase_exact_rejection_distribution() -> None:
    """Verify exact mathematical equivalence of rejection prob min(1, p_filt/q) + residual + bonus."""
    device = torch.device("cuda:0")
    vocab = 4096
    K = 2
    qlen = K + 1
    trials = 4000

    p_base = torch.full((qlen, vocab), -10.0, dtype=torch.float32)
    q_base = torch.full((DRAFT_BLOCK, vocab), -10.0, dtype=torch.float32)
    p_base[0, 5] = 4.0
    p_base[0, 6] = 4.4
    p_base[0, 7] = 3.8
    p_base[0, 8] = 3.2
    q_base[0, 5] = 4.8
    q_base[0, 6] = 3.6
    q_base[0, 7] = 3.4
    q_base[0, 8] = 3.0
    p_base[1, 10] = 5.0
    p_base[1, 11] = 3.5
    q_base[1, 10] = 4.0
    q_base[1, 11] = 4.5
    p_base[2, 20] = 4.5
    p_base[2, 21] = 4.0
    p_base[2, 22] = 3.5

    temp = 0.8
    top_p_val = 0.95
    p0_ref = _ref_filtered_probs_fp64(p_base[0], temperature=temp, top_p=top_p_val)
    q0_ref = F.softmax(q_base[0].double() / temp, dim=-1)
    exp_accept_prob = min(1.0, float(p0_ref[5].item() / q0_ref[5].item()))
    res0_unnorm = torch.clamp(p0_ref - q0_ref, min=0.0)
    res0_ref = res0_unnorm / res0_unnorm.sum()
    bonus_ref = _ref_filtered_probs_fp64(p_base[2], temperature=temp, top_p=top_p_val)

    p_rep = p_base.to(device=device).unsqueeze(0).expand(trials, qlen, vocab).reshape(trials * qlen, vocab).contiguous()
    q_rep = q_base.to(device=device).unsqueeze(0).expand(trials, DRAFT_BLOCK, vocab).contiguous()
    draft_t = torch.tensor([[5, 10, 0, 0, 0]], dtype=torch.int32, device=device).expand(trials, DRAFT_BLOCK).contiguous()
    q_scaled0 = q_base.to(device=device) / temp
    mx0 = q_scaled0.max(dim=-1).values
    se0 = torch.exp(q_scaled0 - mx0.unsqueeze(-1)).sum(dim=-1)
    sel0 = torch.tensor([q_scaled0[0, 5], q_scaled0[1, 10], 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    qs_one = torch.stack([mx0, se0, sel0], dim=-1)
    q_stats = qs_one.unsqueeze(0).expand(trials, DRAFT_BLOCK, 3).contiguous()
    qspans = torch.stack(
        [
            torch.arange(0, trials * qlen, qlen, dtype=torch.int32, device=device),
            torch.full((trials,), qlen, dtype=torch.int32, device=device),
            torch.full((trials,), 50, dtype=torch.int32, device=device),
        ],
        dim=-1,
    )

    hx = _create_hx_group(1, trials * qlen)
    try:
        acc = torch.empty((trials,), dtype=torch.int32, device=device)
        nxt = torch.full((trials,), -1, dtype=torch.int32, device=device)
        verify_accept_filtered_step(
            hx_handle=hx[0],
            tp=1,
            target_logits=p_rep,
            query_spans=qspans,
            draft_tokens=draft_t,
            accepted_counts_out=acc,
            next_tokens_out=nxt,
            device_req_count=torch.tensor([trials], dtype=torch.int32, device=device),
            temperatures=torch.full((trials,), temp, dtype=torch.float32, device=device),
            draft_temperatures=torch.full((trials,), temp, dtype=torch.float32, device=device),
            top_k=torch.zeros((trials,), dtype=torch.int32, device=device),
            top_p=torch.full((trials,), top_p_val, dtype=torch.float32, device=device),
            min_p=torch.zeros((trials,), dtype=torch.float32, device=device),
            rng_seed=torch.arange(1, 1 + trials, dtype=torch.int64, device=device),
            rng_counter=torch.zeros((trials,), dtype=torch.int64, device=device),
            q_stats=q_stats,
            q_logits=q_rep,
        )
        torch.cuda.synchronize(device)
        acc_cpu = acc.cpu()
        nxt_cpu = nxt.cpu()

        assert bool(((acc_cpu == 0) | (acc_cpu == 2)).all().item())
        emp_accept = (acc_cpu == 2).double().mean().item()
        assert abs(emp_accept - exp_accept_prob) < 0.03, f"emp_accept={emp_accept} vs exp={exp_accept_prob}"

        rej_toks = nxt_cpu[acc_cpu == 0].long()
        emp_res = torch.bincount(rej_toks, minlength=vocab).double() / float(rej_toks.numel())
        assert (emp_res - res0_ref).abs().max().item() < 0.035

        bon_toks = nxt_cpu[acc_cpu == 2].long()
        emp_bon = torch.bincount(bon_toks, minlength=vocab).double() / float(bon_toks.numel())
        assert (emp_bon - bonus_ref).abs().max().item() < 0.035
    finally:
        _close_hx_group(hx)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_4_GPUS and has_native_filtered_sampling()),
    reason="4 GPUs + native filtered sampling required",
)
def test_verify_accept_filtered_2phase_tp1_vs_tp4_exact_parity() -> None:
    """TP=4 2-phase verify with direct q_slab indexing matches TP=1 bit-for-bit."""
    B, K = 32, 4
    qlen = K + 1
    total_rows = B * qlen
    V_full = VOCAB_FULL
    V_local = V_full // 4
    max_seqs = 64

    p_full = _make_sharp_llm_logits(total_rows, V_full, seed=555, device=torch.device("cpu"))
    q_full = _make_sharp_llm_logits(B * DRAFT_BLOCK, V_full, seed=666, device=torch.device("cpu"))
    draft_h = torch.zeros((B, DRAFT_BLOCK), dtype=torch.int32)
    for b in range(B):
        for j in range(K):
            if b % 2 == 0 and j < 3:
                q_full[b * DRAFT_BLOCK + j] = p_full[b * qlen + j]
            draft_h[b, j] = int(torch.argmax(q_full[b * DRAFT_BLOCK + j]).item())

    slot_ids_h = torch.tensor([(b * 2 + 1) % max_seqs for b in range(B)], dtype=torch.int32)
    temps_h = torch.full((B,), 0.6, dtype=torch.float32)
    dtemps_h = torch.full((B,), 0.6, dtype=torch.float32)
    dtemps_h[1::4] = 0.0  # dg1 mix
    tk_h = torch.zeros((B,), dtype=torch.int32)
    tp_h = torch.full((B,), 0.95, dtype=torch.float32)
    mp_h = torch.zeros((B,), dtype=torch.float32)
    tk_h[2::4] = 40
    mp_h[3::4] = 0.05

    seeds_h = torch.arange(3000, 3000 + B, dtype=torch.int64)
    qspans_h = torch.stack(
        [
            torch.arange(0, total_rows, qlen, dtype=torch.int32),
            torch.full((B,), qlen, dtype=torch.int32),
            torch.full((B,), 200, dtype=torch.int32),
        ],
        dim=-1,
    )

    hx1 = _create_hx_group(1, total_rows)
    try:
        d0 = torch.device("cuda:0")
        q_slab1 = torch.zeros((max_seqs, DRAFT_BLOCK, V_full), dtype=torch.float32, device=d0)
        q_slab1[slot_ids_h.long()] = q_full.view(B, DRAFT_BLOCK, V_full).to(d0)
        qs1 = _build_local_q_stats(q_full.view(B, DRAFT_BLOCK, V_full), draft_h, dtemps_h, 0).to(d0)
        acc1 = torch.empty((B,), dtype=torch.int32, device=d0)
        nxt1 = torch.full((B,), -1, dtype=torch.int32, device=d0)
        verify_accept_filtered_step(
            hx_handle=hx1[0],
            tp=1,
            target_logits=p_full.to(d0),
            query_spans=qspans_h.to(d0),
            draft_tokens=draft_h.to(d0),
            accepted_counts_out=acc1,
            next_tokens_out=nxt1,
            device_req_count=torch.tensor([B], dtype=torch.int32, device=d0),
            temperatures=temps_h.to(d0),
            draft_temperatures=dtemps_h.to(d0),
            top_k=tk_h.to(d0),
            top_p=tp_h.to(d0),
            min_p=mp_h.to(d0),
            rng_seed=seeds_h.to(d0),
            rng_counter=torch.zeros((B,), dtype=torch.int64, device=d0),
            q_stats=qs1,
            q_logits=q_slab1,
            q_logits_slot_ids=slot_ids_h.to(d0),
        )
        torch.cuda.synchronize(d0)
        acc_ref, nxt_ref = acc1.cpu().tolist(), nxt1.cpu().tolist()
    finally:
        _close_hx_group(hx1)

    hx4 = _create_hx_group(4, total_rows)
    try:
        accs, nxts = [], []
        for r in range(4):
            dr = torch.device(f"cuda:{r}")
            with torch.cuda.device(dr):
                q_local_r = q_full.view(B, DRAFT_BLOCK, V_full)[:, :, r * V_local : (r + 1) * V_local].contiguous()
                q_slab_r = torch.zeros((max_seqs, DRAFT_BLOCK, V_local), dtype=torch.float32, device=dr)
                q_slab_r[slot_ids_h.long()] = q_local_r.to(dr)
                qs_r = _build_local_q_stats(q_local_r, draft_h, dtemps_h, r * V_local).to(dr)
                acc_r = torch.empty((B,), dtype=torch.int32, device=dr)
                nxt_r = torch.full((B,), -1, dtype=torch.int32, device=dr)
                verify_accept_filtered_step(
                    hx_handle=hx4[r],
                    tp=4,
                    target_logits=p_full[:, r * V_local : (r + 1) * V_local].contiguous().to(dr),
                    query_spans=qspans_h.to(dr),
                    draft_tokens=draft_h.to(dr),
                    accepted_counts_out=acc_r,
                    next_tokens_out=nxt_r,
                    device_req_count=torch.tensor([B], dtype=torch.int32, device=dr),
                    temperatures=temps_h.to(dr),
                    draft_temperatures=dtemps_h.to(dr),
                    top_k=tk_h.to(dr),
                    top_p=tp_h.to(dr),
                    min_p=mp_h.to(dr),
                    rng_seed=seeds_h.to(dr),
                    rng_counter=torch.zeros((B,), dtype=torch.int64, device=dr),
                    q_stats=qs_r,
                    q_logits=q_slab_r,
                    q_logits_slot_ids=slot_ids_h.to(dr),
                )
                accs.append(acc_r)
                nxts.append(nxt_r)
        for r in range(4):
            torch.cuda.synchronize(r)
        for r in range(4):
            assert accs[r].cpu().tolist() == acc_ref, f"rank {r} acc mismatch"
            assert nxts[r].cpu().tolist() == nxt_ref, f"rank {r} next token mismatch"
    finally:
        _close_hx_group(hx4)


# ------------------------------------------------------------------ 4. Markov Draft Direct Slab + SFU Gumbel Tests


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_markov_draft_direct_slab_and_sfu_gumbel_distribution_and_cg() -> None:
    """Markov direct slab write matches legacy output, SFU Gumbel matches softmax, and CG replays 50x deterministically."""
    device = torch.device("cuda:0")
    B = 32
    K = 4
    V = VOCAB_FULL
    R = MARKOV_RANK
    max_seqs = 64

    with torch.cuda.device(device):
        plan_t = ops.markov_prepare(1, True)
    qws_bytes = ops.markov_q_workspace_bytes(B)

    torch.manual_seed(123)
    base_logits = _make_sharp_llm_logits(B * DRAFT_BLOCK, V, seed=123, device=device)
    w1 = (torch.randn((V, R), dtype=torch.float32, device=device) * 0.03).to(torch.bfloat16)
    w2 = (torch.randn((V, R), dtype=torch.float32, device=device) * 0.03).to(torch.bfloat16)
    anchors = torch.randint(0, V, (B,), dtype=torch.int32, device=device)
    temps = torch.full((B,), 0.6, dtype=torch.float32, device=device)
    dtemps = torch.full((B,), 0.6, dtype=torch.float32, device=device)
    seeds = torch.arange(700, 700 + B, dtype=torch.int64, device=device)
    anchor_pos = torch.full((B,), 50, dtype=torch.int32, device=device)
    slot_ids = torch.tensor([(b * 2) % max_seqs for b in range(B)], dtype=torch.int32, device=device)
    dev_req = torch.tensor([B], dtype=torch.int32, device=device)
    qws = torch.empty((qws_bytes,), dtype=torch.uint8, device=device)

    hx = _create_hx_group(1, B * DRAFT_BLOCK)
    try:
        draft_leg = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=device)
        qstats_leg = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=device)
        qlog_leg = torch.empty((B * DRAFT_BLOCK, V), dtype=torch.float32, device=device)
        ctr_leg = torch.zeros((B,), dtype=torch.int64, device=device)
        torch.ops.keel_deepseek_v41.markov_draft_step(
            plan_t, hx[0], base_logits, w1, w2, anchors, dev_req, temps, dtemps,
            seeds, ctr_leg, anchor_pos, False, draft_leg, qstats_leg, qlog_leg, qws, K, None,
        )

        draft_dir = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=device)
        qstats_dir = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=device)
        q_slab = torch.full((max_seqs, DRAFT_BLOCK, V), -77.0, dtype=torch.float32, device=device)
        ctr_dir = torch.zeros((B,), dtype=torch.int64, device=device)
        torch.ops.keel_deepseek_v41.markov_draft_step(
            plan_t, hx[0], base_logits, w1, w2, anchors, dev_req, temps, dtemps,
            seeds, ctr_dir, anchor_pos, False, draft_dir, qstats_dir, q_slab, qws, K, slot_ids,
        )
        torch.cuda.synchronize(device)

        assert torch.equal(draft_dir[:, :K], draft_leg[:, :K])
        assert torch.equal(qstats_dir[:, :K], qstats_leg[:, :K])
        assert torch.equal(
            q_slab[slot_ids.long(), :K], qlog_leg.view(B, DRAFT_BLOCK, V)[:, :K]
        )
        untouched = torch.tensor([s for s in range(max_seqs) if s % 2 == 1], dtype=torch.long, device=device)
        assert bool((q_slab[untouched] == -77.0).all().item())

        # CUDA Graph capture + 50 replays determinism
        g = torch.cuda.CUDAGraph()
        ctr_cg = torch.zeros((B,), dtype=torch.int64, device=device)
        torch.ops.keel_deepseek_v41.markov_draft_step(
            plan_t, hx[0], base_logits, w1, w2, anchors, dev_req, temps, dtemps,
            seeds, ctr_cg, anchor_pos, False, draft_dir, qstats_dir, q_slab, qws, K, slot_ids,
        )
        torch.cuda.synchronize(device)
        ctr_cg.zero_()
        with torch.cuda.graph(g):
            torch.ops.keel_deepseek_v41.markov_draft_step(
                plan_t, hx[0], base_logits, w1, w2, anchors, dev_req, temps, dtemps,
                seeds, ctr_cg, anchor_pos, False, draft_dir, qstats_dir, q_slab, qws, K, slot_ids,
            )
        torch.cuda.synchronize(device)
        for _ in range(50):
            ctr_cg.zero_()
            g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(draft_dir[:, :K], draft_leg[:, :K])
        assert torch.equal(
            q_slab[slot_ids.long(), :K], qlog_leg.view(B, DRAFT_BLOCK, V)[:, :K]
        )
    finally:
        _close_hx_group(hx)

    # Statistical distribution match of SFU fast_gumbel_from_word vs FP64 softmax
    B_stat = 128
    rounds = 24  # 3072 samples
    row_l = torch.full((V,), -12.0, dtype=torch.float32)
    row_l[10] = 3.5
    row_l[11] = 3.1
    row_l[12] = 2.7
    row_l[13] = 2.3
    temp_s = 0.7
    ref_probs = F.softmax(row_l.double() / temp_s, dim=-1)

    base_s = row_l.to(device=device).unsqueeze(0).expand(B_stat, 1, V).contiguous()
    w_zero = torch.zeros((V, R), dtype=torch.bfloat16, device=device)
    qws_s = torch.empty((ops.markov_q_workspace_bytes(B_stat),), dtype=torch.uint8, device=device)
    hx_s = _create_hx_group(1, B_stat * DRAFT_BLOCK)
    try:
        samples = []
        out_s = torch.empty((B_stat, DRAFT_BLOCK), dtype=torch.int32, device=device)
        drc_s = torch.tensor([B_stat], dtype=torch.int32, device=device)
        t_s = torch.full((B_stat,), temp_s, dtype=torch.float32, device=device)
        anc_s = torch.zeros((B_stat,), dtype=torch.int32, device=device)
        pos_s = torch.zeros((B_stat,), dtype=torch.int32, device=device)
        for rd in range(rounds):
            torch.ops.keel_deepseek_v41.markov_draft_step(
                plan_t, hx_s[0], base_s, w_zero, w_zero, anc_s, drc_s, t_s, t_s,
                torch.arange(9000 + rd * B_stat, 9000 + (rd + 1) * B_stat, dtype=torch.int64, device=device),
                torch.zeros((B_stat,), dtype=torch.int64, device=device),
                pos_s, False, out_s, None, None, qws_s, 1, None,
            )
            torch.cuda.synchronize(device)
            samples.append(out_s[:, 0].cpu().long())
        all_s = torch.cat(samples, dim=0)
        emp = torch.bincount(all_s, minlength=V).double() / float(all_s.numel())
        assert (emp - ref_probs).abs().max().item() < 0.03
    finally:
        _close_hx_group(hx_s)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required")
def test_markov_draft_direct_slab_tp1_vs_tp4_exact_parity() -> None:
    """TP=4 Markov draft direct slab write matches TP=1 bit-for-bit."""
    B, K, R = 32, 4, MARKOV_RANK
    V_full = VOCAB_FULL
    V_local = V_full // 4
    max_seqs = 64

    torch.manual_seed(321)
    base_full = _make_sharp_llm_logits(B * DRAFT_BLOCK, V_full, seed=321, device=torch.device("cpu"))
    w1_full = (torch.randn((V_full, R), dtype=torch.float32) * 0.03).to(torch.bfloat16)
    w2_full = (torch.randn((V_full, R), dtype=torch.float32) * 0.03).to(torch.bfloat16)
    anchors_h = torch.randint(0, V_full, (B,), dtype=torch.int32)
    temps_h = torch.full((B,), 0.6, dtype=torch.float32)
    dtemps_h = torch.full((B,), 0.6, dtype=torch.float32)
    seeds_h = torch.arange(800, 800 + B, dtype=torch.int64)
    pos_h = torch.full((B,), 33, dtype=torch.int32)
    slot_ids_h = torch.tensor([(b * 2 + 1) % max_seqs for b in range(B)], dtype=torch.int32)
    qws_bytes = ops.markov_q_workspace_bytes(B)

    hx1 = _create_hx_group(1, B * DRAFT_BLOCK)
    try:
        d0 = torch.device("cuda:0")
        with torch.cuda.device(d0):
            plan1 = ops.markov_prepare(1, True)
        d1 = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=d0)
        qs1 = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=d0)
        slab1 = torch.zeros((max_seqs, DRAFT_BLOCK, V_full), dtype=torch.float32, device=d0)
        qws1 = torch.empty((qws_bytes,), dtype=torch.uint8, device=d0)
        torch.ops.keel_deepseek_v41.markov_draft_step(
            plan1, hx1[0], base_full.to(d0), w1_full.to(d0), w2_full.to(d0),
            anchors_h.to(d0), torch.tensor([B], dtype=torch.int32, device=d0),
            temps_h.to(d0), dtemps_h.to(d0), seeds_h.to(d0),
            torch.zeros((B,), dtype=torch.int64, device=d0), pos_h.to(d0),
            False, d1, qs1, slab1, qws1, K, slot_ids_h.to(d0),
        )
        torch.cuda.synchronize(d0)
        d_ref = d1[:, :K].cpu()
        slab_ref = slab1[slot_ids_h.long(), :K].cpu()
    finally:
        _close_hx_group(hx1)

    hx4 = _create_hx_group(4, B * 16)
    try:
        ds, slabs = [], []
        for r in range(4):
            dr = torch.device(f"cuda:{r}")
            with torch.cuda.device(dr):
                plan_r = ops.markov_prepare(4, True)
                dr_out = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dr)
                qsr = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dr)
                slabr = torch.zeros((max_seqs, DRAFT_BLOCK, V_local), dtype=torch.float32, device=dr)
                qwsr = torch.empty((qws_bytes,), dtype=torch.uint8, device=dr)
                torch.ops.keel_deepseek_v41.markov_draft_step(
                    plan_r, hx4[r],
                    base_full[:, r * V_local : (r + 1) * V_local].contiguous().to(dr),
                    w1_full.to(dr),
                    w2_full[r * V_local : (r + 1) * V_local].contiguous().to(dr),
                    anchors_h.to(dr), torch.tensor([B], dtype=torch.int32, device=dr),
                    temps_h.to(dr), dtemps_h.to(dr), seeds_h.to(dr),
                    torch.zeros((B,), dtype=torch.int64, device=dr), pos_h.to(dr),
                    False, dr_out, qsr, slabr, qwsr, K, slot_ids_h.to(dr),
                )
                ds.append(dr_out)
                slabs.append(slabr)
        for r in range(4):
            torch.cuda.synchronize(r)
        for r in range(4):
            assert torch.equal(ds[r][:, :K].cpu(), d_ref), f"rank {r} draft tokens mismatch"
            assert torch.allclose(
                slabs[r][slot_ids_h.long(), :K].cpu(),
                slab_ref[:, :, r * V_local : (r + 1) * V_local],
                atol=1e-4,
                rtol=1e-4,
            ), f"rank {r} q_slab mismatch"
    finally:
        _close_hx_group(hx4)
