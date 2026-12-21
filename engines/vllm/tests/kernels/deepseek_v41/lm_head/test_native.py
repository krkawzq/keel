# SPDX-License-Identifier: Apache-2.0
"""GPU parity, contract, and CUDA Graph tests for DeepSeek V4.1 LM Head & Edge kernels.

Covers:
1. Wide-T SM90a TMA + WGMMA persistent LM Head (``ops.lm_head_forward``, T=0..1280, TP4/TP8).
2. Fused LM Head + local greedy argmax (``ops.lm_head_local_argmax``), including tie-breaking and NaN priority.
3. PDL-pipelined Final RMSNorm + LM Head (``ops.rmsnorm_lm_head`` & ``ops.rmsnorm_lm_head_local_argmax``).
4. Python wiring in ``model.py``, ``dspark.py``, and strict greedy guard in ``sampling.py``.
5. Optimized WGMMA + TMA Markov H2-M (``ops.markov_draft_step``) and clustered Verify H2-V
   (``ops.verify_accept_step``), including 4-GPU TP4 HX parity and 50-replay CUDA Graph determinism.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.dspark import KeelDSparkDraftModel
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM
from vllm.keel.models.deepseek_v41.sampling import (
    can_use_fused_greedy_lm_head,
    reduce_sharded_greedy_argmax,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

CUDA_AVAILABLE = torch.cuda.is_available()


def _ref_rmsnorm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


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


def _ref_markov_greedy(
    base_logits_full: torch.Tensor,
    w1_full: torch.Tensor,
    w2_full: torch.Tensor,
    anchors: torch.Tensor,
    skip_last: bool,
) -> torch.Tensor:
    b = anchors.shape[0]
    steps = 4 if skip_last else 5
    out = torch.empty((b, 5), dtype=torch.int32, device=base_logits_full.device)
    cur = anchors.clone()
    for s in range(steps):
        rows = base_logits_full[s::5]
        e = w1_full.index_select(0, cur.long())
        scores = rows + torch.mm(e, w2_full.t(), out_dtype=torch.float32)
        nxt = scores.argmax(dim=-1).to(torch.int32)
        out[:, s] = nxt
        cur = nxt
    return out[:, :steps]


# ------------------------------------------------------------------ Pure CPU guard tests


def test_can_use_fused_greedy_lm_head_strict_guard() -> None:
    greedy_ok = SlotState(
        slot=0,
        sampling=SamplingParams(temperature=0.0, top_p=1.0, top_k=0),
        max_new_tokens=32,
    )
    assert can_use_fused_greedy_lm_head([greedy_ok]) is True
    assert can_use_fused_greedy_lm_head([]) is False
    assert can_use_fused_greedy_lm_head([greedy_ok], return_logprobs=True) is False
    assert can_use_fused_greedy_lm_head([greedy_ok], need_full_logits=True) is False

    stoch = SlotState(
        slot=1,
        sampling=SamplingParams(temperature=0.7, top_p=1.0, top_k=0),
        max_new_tokens=32,
    )
    assert can_use_fused_greedy_lm_head([greedy_ok, stoch]) is False

    rep_pen = SlotState(
        slot=2,
        sampling=SamplingParams(temperature=0.0, repetition_penalty=1.1),
        max_new_tokens=32,
    )
    assert can_use_fused_greedy_lm_head([rep_pen]) is False

    pres_pen = SlotState(
        slot=3,
        sampling=SamplingParams(temperature=0.0, presence_penalty=0.5),
        max_new_tokens=32,
    )
    assert can_use_fused_greedy_lm_head([pres_pen]) is False

    banned = SlotState(
        slot=4,
        sampling=SamplingParams(temperature=0.0),
        max_new_tokens=32,
        banned_tokens=[42],
    )
    assert can_use_fused_greedy_lm_head([banned]) is False

    min_p_slot = SlotState(
        slot=5,
        sampling=SamplingParams(temperature=0.0),
        max_new_tokens=32,
        min_p=0.05,
    )
    assert can_use_fused_greedy_lm_head([min_p_slot]) is False


def test_reduce_sharded_greedy_argmax_tp1_and_mock_tp4(monkeypatch: pytest.MonkeyPatch) -> None:
    vals = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float32)
    ids = torch.tensor([10, 20, 30], dtype=torch.int32)
    assert torch.equal(reduce_sharded_greedy_argmax(vals, ids, tp_size=1), ids)

    # Mock 4-rank gather covering normal max, exact tie -> smaller ID, and NaN priority.
    gathered_vals = torch.tensor(
        [
            [5.0, 3.0, 1.0, float("nan")],
            [4.0, 3.0, 9.0, 100.0],
            [5.0, 3.0, 9.0, float("nan")],
            [2.0, 3.0, 8.0, float("inf")],
        ],
        dtype=torch.float32,
    )
    gathered_ids = torch.tensor(
        [
            [100, 500, 10, 700],
            [200, 100, 300, 1],
            [50, 200, 250, 20],
            [300, 50, 400, 2],
        ],
        dtype=torch.int32,
    )
    calls = {"n": 0}

    def _fake_all_gather(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        calls["n"] += 1
        return gathered_vals if calls["n"] == 1 else gathered_ids

    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "tensor_model_parallel_all_gather", _fake_all_gather)
    out = reduce_sharded_greedy_argmax(gathered_vals[0], gathered_ids[0], tp_size=4)
    # Row 0: tie at 5.0 -> id 50; Row 1: all 3.0 -> id 50; Row 2: tie at 9.0 -> id 250; Row 3: NaN tie -> id 20
    assert out.tolist() == [50, 50, 250, 20]


# ------------------------------------------------------------------ GPU LM Head tests


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("w_local", [32320, 16160])
@pytest.mark.parametrize("t_rows", [0, 1, 5, 8, 16, 32, 33, 40, 64, 128, 160, 192, 256, 320, 640, 1280])
def test_lm_head_forward_wide_t_parity(w_local: int, t_rows: int) -> None:
    assert ops.has_native_lm_head_forward()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(1234 + t_rows + w_local)
    x = torch.randn((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    w = torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.05

    got = ops.lm_head_forward(x, w)
    assert got.shape == (t_rows, w_local)
    assert got.dtype == torch.float32
    if t_rows == 0:
        return
    ref = torch.mm(x, w.t(), out_dtype=torch.float32)
    max_abs = (got - ref).abs().max().item()
    assert max_abs < 5e-3, f"T={t_rows} W={w_local}: max_abs={max_abs}"


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_lm_head_forward_strided_input_and_preallocated_out() -> None:
    device = torch.device("cuda:0")
    w = torch.randn((16160, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.05
    # Non-contiguous stride(0) = 5136 (multiple of 8)
    backing = torch.randn((64, ops.HIDDEN_SIZE + 16), dtype=torch.bfloat16, device=device) * 0.2
    x_strided = backing[:, : ops.HIDDEN_SIZE]
    out_buf = torch.empty((64, 16160), dtype=torch.float32, device=device)
    got = ops.lm_head_forward(x_strided, w, out=out_buf)
    assert got.data_ptr() == out_buf.data_ptr()
    ref = torch.mm(x_strided.contiguous(), w.t(), out_dtype=torch.float32)
    assert (got - ref).abs().max().item() < 5e-3


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("w_local", [32320, 16160])
@pytest.mark.parametrize("t_rows", [0, 1, 5, 8, 16, 32, 33, 40, 64, 128, 160, 256, 320, 640])
def test_lm_head_local_argmax_parity(w_local: int, t_rows: int) -> None:
    assert ops.has_native_lm_head_local_argmax()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(777 + t_rows + w_local)
    x = torch.randn((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    w = torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    vocab_begin = w_local  # rank 1 offset

    vals, ids = ops.lm_head_local_argmax(x, w, vocab_begin=vocab_begin)
    assert vals.shape == (t_rows,) and vals.dtype == torch.float32
    assert ids.shape == (t_rows,) and ids.dtype == torch.int32
    if t_rows == 0:
        return

    ref_logits = ops.lm_head_forward(x, w)
    ref_vals, ref_local_ids = ref_logits.max(dim=-1)
    assert torch.equal(ids, ref_local_ids.to(torch.int32) + vocab_begin)
    assert (vals - ref_vals).abs().max().item() < 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("t_rows", [4, 40, 128])
def test_lm_head_local_argmax_ties_and_nan(t_rows: int) -> None:
    device = torch.device("cuda:0")
    w_local = 16160
    vocab_begin = 32320

    # All-zero weights -> every logit is 0.0 (tie across entire vocab) -> must pick vocab_begin + 0.
    x = torch.ones((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    w_zero = torch.zeros((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    vals, ids = ops.lm_head_local_argmax(x, w_zero, vocab_begin=vocab_begin)
    assert torch.all(vals == 0.0)
    assert torch.all(ids == vocab_begin)

    # Plant two identical winning columns at 300 and 900 -> smaller ID (300) must win!
    w_tie = torch.zeros((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    w_tie[300, 0] = 2.0
    w_tie[900, 0] = 2.0
    vals_t, ids_t = ops.lm_head_local_argmax(x, w_tie, vocab_begin=vocab_begin)
    assert torch.all(ids_t == vocab_begin + 300)
    assert torch.allclose(vals_t, torch.full((t_rows,), 2.0, device=device))

    # Plant a NaN in row 0 -> NaN must outrank finite values and pick smallest NaN column.
    w_nan = w_tie.clone()
    w_nan[500, 1] = float("nan")
    w_nan[700, 1] = float("nan")
    vals_n, ids_n = ops.lm_head_local_argmax(x, w_nan, vocab_begin=vocab_begin)
    assert torch.all(torch.isnan(vals_n))
    assert torch.all(ids_n == vocab_begin + 500)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("w_local", [32320, 16160])
@pytest.mark.parametrize("t_rows", [1, 8, 32, 40, 64, 128, 160, 320, 640])
def test_rmsnorm_lm_head_and_argmax_parity(w_local: int, t_rows: int) -> None:
    assert ops.has_native_rmsnorm_lm_head()
    assert ops.has_native_rmsnorm_lm_head_local_argmax()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(900 + t_rows + w_local)
    x = torch.randn((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    nw = torch.randn((ops.HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0
    w = torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    eps = 1e-6

    got_logits = ops.rmsnorm_lm_head(x, nw, eps, w)
    x_norm_ref = _ref_rmsnorm_bf16(x, nw, eps)
    ref_logits = torch.mm(x_norm_ref, w.t(), out_dtype=torch.float32)
    assert (got_logits - ref_logits).abs().max().item() < 1.5e-2

    got_vals, got_ids = ops.rmsnorm_lm_head_local_argmax(x, nw, eps, w, vocab_begin=w_local)
    exp_vals, exp_ids = got_logits.max(dim=-1)
    assert torch.equal(got_ids, exp_ids.to(torch.int32) + w_local)
    assert (got_vals - exp_vals).abs().max().item() < 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_lm_head_50_replay_cuda_graph_determinism() -> None:
    device = torch.device("cuda:0")
    w = torch.randn((32320, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((ops.HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)

    for t_rows in (8, 40, 128, 320):
        x = torch.randn((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.25
        out_l = torch.empty((t_rows, 32320), dtype=torch.float32, device=device)
        out_v = torch.empty((t_rows,), dtype=torch.float32, device=device)
        out_i = torch.empty((t_rows,), dtype=torch.int32, device=device)
        out_nl = torch.empty((t_rows, 32320), dtype=torch.float32, device=device)
        out_nv = torch.empty((t_rows,), dtype=torch.float32, device=device)
        out_ni = torch.empty((t_rows,), dtype=torch.int32, device=device)

        # Warmup outside capture
        ops.lm_head_forward(x, w, out=out_l)
        ops.lm_head_local_argmax(x, w, vocab_begin=0, out_vals=out_v, out_ids=out_i)
        ops.rmsnorm_lm_head(x, nw, 1e-6, w, out=out_nl)
        ops.rmsnorm_lm_head_local_argmax(x, nw, 1e-6, w, vocab_begin=0, out_vals=out_nv, out_ids=out_ni)
        torch.cuda.synchronize()

        ref_l = out_l.clone()
        ref_i = out_i.clone()
        ref_nl = out_nl.clone()
        ref_ni = out_ni.clone()

        s = torch.cuda.Stream(device=device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.lm_head_forward(x, w, out=out_l)
            ops.lm_head_local_argmax(x, w, vocab_begin=0, out_vals=out_v, out_ids=out_i)
            ops.rmsnorm_lm_head(x, nw, 1e-6, w, out=out_nl)
            ops.rmsnorm_lm_head_local_argmax(x, nw, 1e-6, w, vocab_begin=0, out_vals=out_nv, out_ids=out_ni)
        s.synchronize()

        for _ in range(50):
            out_l.fill_(float("nan"))
            out_i.fill_(-1)
            out_nl.fill_(float("nan"))
            out_ni.fill_(-1)
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert torch.equal(out_l, ref_l)
            assert torch.equal(out_i, ref_i)
            assert torch.equal(out_nl, ref_nl)
            assert torch.equal(out_ni, ref_ni)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_model_and_dspark_sharded_lm_head_wiring() -> None:
    device = torch.device("cuda:0")
    w_local = 32320

    class _DummyNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn((ops.HIDDEN_SIZE,), dtype=torch.bfloat16, device=device) * 0.1 + 1.0
            )
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _ref_rmsnorm_bf16(x, self.weight, self.variance_epsilon)

    class _DummyLMHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.05
            )
            self.bias = None
            self.quant_method = None

    stub_model = types.SimpleNamespace(norm=_DummyNorm(), lm_head=_DummyLMHead())
    stub_model._native_bf16_lm_head_weight = types.MethodType(
        KeelDeepSeekV41ForCausalLM._native_bf16_lm_head_weight, stub_model
    )
    stub_model.compute_sharded_logits = types.MethodType(
        KeelDeepSeekV41ForCausalLM.compute_sharded_logits, stub_model
    )
    stub_model.compute_sharded_logits_from_hidden = types.MethodType(
        KeelDeepSeekV41ForCausalLM.compute_sharded_logits_from_hidden, stub_model
    )
    stub_model.compute_sharded_greedy_argmax = types.MethodType(
        KeelDeepSeekV41ForCausalLM.compute_sharded_greedy_argmax, stub_model
    )
    stub_model.compute_sharded_greedy_argmax_from_hidden = types.MethodType(
        KeelDeepSeekV41ForCausalLM.compute_sharded_greedy_argmax_from_hidden, stub_model
    )

    stub_draft = types.SimpleNamespace(norm=stub_model.norm, lm_head=stub_model.lm_head)
    stub_draft.compute_sharded_base_logits = types.MethodType(
        KeelDSparkDraftModel.compute_sharded_base_logits, stub_draft
    )

    for t_rows in (0, 1, 32, 64, 160):
        x = torch.randn((t_rows, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.3
        normed = stub_model.norm(x)
        logits_m = stub_model.compute_sharded_logits(normed)
        logits_from_h = stub_model.compute_sharded_logits_from_hidden(x)
        logits_d = stub_draft.compute_sharded_base_logits(x)
        vals_m, ids_m = stub_model.compute_sharded_greedy_argmax(normed, vocab_begin=w_local)
        vals_h, ids_h = stub_model.compute_sharded_greedy_argmax_from_hidden(x, vocab_begin=w_local)

        assert logits_m.shape == (t_rows, w_local)
        assert logits_d.shape == (t_rows, w_local)
        if t_rows == 0:
            assert ids_m.numel() == 0 and ids_h.numel() == 0
            continue
        ref = torch.mm(normed, stub_model.lm_head.weight.t(), out_dtype=torch.float32)
        assert (logits_m - ref).abs().max().item() < 5e-3
        assert (logits_from_h - ref).abs().max().item() < 1.5e-2
        assert (logits_d - ref).abs().max().item() < 1.5e-2
        assert torch.equal(ids_m, logits_m.argmax(dim=-1).to(torch.int32) + w_local)
        assert torch.equal(ids_h, logits_from_h.argmax(dim=-1).to(torch.int32) + w_local)
        assert (vals_m - logits_m.max(dim=-1).values).abs().max().item() < 1e-4
        assert (vals_h - logits_from_h.max(dim=-1).values).abs().max().item() < 1e-4


# ------------------------------------------------------------------ Markov & Verify tests


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("b_reqs", [1, 8, 16, 32, 64])
def test_markov_local_parity_and_50_replay_graph(tp: int, b_reqs: int) -> None:
    device = torch.device("cuda:0")
    v_full = ops.VOCAB_SIZE
    w_local = v_full // tp
    r_dim = ops.MARKOV_RANK
    torch.manual_seed(500 + tp * 100 + b_reqs)

    w1 = (torch.randn((v_full, r_dim), device=device) * 0.1).to(torch.bfloat16)
    w2 = (torch.randn((w_local, r_dim), device=device) * 0.1).to(torch.bfloat16)
    base = torch.randn((b_reqs * 5, w_local), dtype=torch.float32, device=device) * 2.0
    anchors = torch.randint(0, v_full, (b_reqs,), dtype=torch.int32, device=device)
    draft_out = torch.full((b_reqs, 5), -1, dtype=torch.int32, device=device)

    plan_g = ops.markov_prepare(tp=tp, temperature=False)
    ops.markov_draft_step(
        plan_handle=plan_g, hx_handle=-1, base_logits=base, w1=w1, w2=w2,
        anchors=anchors, device_req_count=None, temperatures=None, draft_temperatures=None,
        rng_seed=None, rng_counter=None, anchor_positions=None, skip_last_proposal=False,
        draft_tokens_out=draft_out, q_stats_out=None, q_logits_out=None, q_workspace=None,
    )
    torch.cuda.synchronize()
    ref = _ref_markov_greedy(base, w1, w2, anchors, False)
    assert torch.equal(draft_out, ref)

    # 50-replay CUDA Graph determinism check (for B=1 and B=32)
    if b_reqs in (1, 32):
        temps = torch.full((b_reqs,), 0.7, dtype=torch.float32, device=device)
        seeds = torch.arange(100, 100 + b_reqs, dtype=torch.int64, device=device)
        ctrs = torch.zeros((b_reqs,), dtype=torch.int64, device=device)
        pos = torch.full((b_reqs,), 64, dtype=torch.int32, device=device)
        q_stats = torch.empty((b_reqs, 5, 3), dtype=torch.float32, device=device)
        q_ws = torch.empty((ops.markov_q_workspace_bytes(b_reqs),), dtype=torch.uint8, device=device)
        plan_t = ops.markov_prepare(tp=tp, temperature=True)
        out_t = torch.empty((b_reqs, 5), dtype=torch.int32, device=device)

        s = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            ops.markov_draft_step(
                plan_handle=plan_t, hx_handle=-1, base_logits=base, w1=w1, w2=w2,
                anchors=anchors, device_req_count=None, temperatures=temps, draft_temperatures=temps,
                rng_seed=seeds, rng_counter=ctrs, anchor_positions=pos, skip_last_proposal=False,
                draft_tokens_out=out_t, q_stats_out=q_stats, q_logits_out=None, q_workspace=q_ws,
            )
        s.synchronize()
        ref_t = out_t.clone()
        ref_qs = q_stats.clone()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.markov_draft_step(
                plan_handle=plan_t, hx_handle=-1, base_logits=base, w1=w1, w2=w2,
                anchors=anchors, device_req_count=None, temperatures=temps, draft_temperatures=temps,
                rng_seed=seeds, rng_counter=ctrs, anchor_positions=pos, skip_last_proposal=False,
                draft_tokens_out=out_t, q_stats_out=q_stats, q_logits_out=None, q_workspace=q_ws,
            )
        s.synchronize()
        for _ in range(50):
            out_t.fill_(-1)
            q_stats.fill_(float("nan"))
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert torch.equal(out_t, ref_t)
            assert torch.equal(q_stats, ref_qs)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not CUDA_AVAILABLE or torch.cuda.device_count() < 4, reason="4 GPUs required")
@pytest.mark.parametrize("b_reqs", [1, 8, 16, 32, 64, 128])
def test_markov_and_verify_4gpu_tp4_hx_parity(b_reqs: int) -> None:
    tp = 4
    w_local = ops.VOCAB_SIZE // tp
    v_full = ops.VOCAB_SIZE
    r_dim = ops.MARKOV_RANK
    torch.manual_seed(2026 + b_reqs)

    w1_cpu = (torch.randn((v_full, r_dim)) * 0.1).to(torch.bfloat16)
    w2_cpu = (torch.randn((v_full, r_dim)) * 0.1).to(torch.bfloat16)
    base_cpu = torch.randn((b_reqs * 5, v_full), dtype=torch.float32) * 2.0
    anc_cpu = torch.randint(0, v_full, (b_reqs,), dtype=torch.int32)
    pos_cpu = torch.arange(10, 10 + b_reqs, dtype=torch.int32)
    temp_cpu = torch.full((b_reqs,), 0.7, dtype=torch.float32)
    seed_cpu = torch.arange(100, 100 + b_reqs, dtype=torch.int64)
    cnt_cpu = torch.zeros((b_reqs,), dtype=torch.int64)

    handles_m = _create_hx_group(tp, b_reqs * 16)
    handles_v = _create_hx_group(tp, b_reqs * 8)
    plans_g, plans_t = [], []
    for r in range(tp):
        with torch.cuda.device(r):
            plans_g.append(ops.markov_prepare(tp, False))
            plans_t.append(ops.markov_prepare(tp, True))
    with torch.cuda.device(0):
        plan_tp1_t = ops.markov_prepare(1, True)

    try:
        w1_devs = [w1_cpu.to(f"cuda:{r}") for r in range(tp)]
        w2_devs = [w2_cpu[r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        base_devs = [base_cpu[:, r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        anc_devs = [anc_cpu.to(f"cuda:{r}") for r in range(tp)]
        pos_devs = [pos_cpu.to(f"cuda:{r}") for r in range(tp)]
        t_devs = [temp_cpu.to(f"cuda:{r}") for r in range(tp)]
        s_devs = [seed_cpu.to(f"cuda:{r}") for r in range(tp)]
        c_devs = [cnt_cpu.clone().to(f"cuda:{r}") for r in range(tp)]
        dev_rc = [torch.tensor([b_reqs], dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        out_devs = [torch.full((b_reqs, 5), -1, dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        qs_devs = [torch.empty((b_reqs, 5, 3), dtype=torch.float32, device=f"cuda:{r}") for r in range(tp)]
        qws_bytes = ops.markov_q_workspace_bytes(b_reqs)
        qws_devs = [torch.empty((qws_bytes,), dtype=torch.uint8, device=f"cuda:{r}") for r in range(tp)]

        # 1. Greedy 5-step TP4 HX
        for r in range(tp):
            with torch.cuda.device(r):
                ops.markov_draft_step(
                    plan_handle=plans_g[r], hx_handle=handles_m[r],
                    base_logits=base_devs[r], w1=w1_devs[r], w2=w2_devs[r],
                    anchors=anc_devs[r], device_req_count=dev_rc[r],
                    temperatures=None, draft_temperatures=None,
                    rng_seed=None, rng_counter=None, anchor_positions=None,
                    skip_last_proposal=False, draft_tokens_out=out_devs[r],
                    q_stats_out=None, q_logits_out=None, q_workspace=None,
                )
        for r in range(tp):
            torch.cuda.synchronize(r)
        ref_g = _ref_markov_greedy(base_cpu.cuda(0), w1_devs[0], w2_cpu.cuda(0), anc_devs[0], False).cpu()
        for r in range(tp):
            assert torch.equal(out_devs[r].cpu(), ref_g)

        # 2. Stochastic TP4 HX vs TP1
        for r in range(tp):
            with torch.cuda.device(r):
                ops.markov_draft_step(
                    plan_handle=plans_t[r], hx_handle=handles_m[r],
                    base_logits=base_devs[r], w1=w1_devs[r], w2=w2_devs[r],
                    anchors=anc_devs[r], device_req_count=dev_rc[r],
                    temperatures=t_devs[r], draft_temperatures=t_devs[r],
                    rng_seed=s_devs[r], rng_counter=c_devs[r], anchor_positions=pos_devs[r],
                    skip_last_proposal=False, draft_tokens_out=out_devs[r],
                    q_stats_out=qs_devs[r], q_logits_out=None, q_workspace=qws_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)
        with torch.cuda.device(0):
            out_tp1 = torch.empty((b_reqs, 5), dtype=torch.int32, device="cuda:0")
            qs_tp1 = torch.empty((b_reqs, 5, 3), dtype=torch.float32, device="cuda:0")
            qws_tp1 = torch.empty((qws_bytes,), dtype=torch.uint8, device="cuda:0")
            ops.markov_draft_step(
                plan_handle=plan_tp1_t, hx_handle=-1,
                base_logits=base_cpu.cuda(0), w1=w1_devs[0], w2=w2_cpu.cuda(0),
                anchors=anc_devs[0], device_req_count=dev_rc[0],
                temperatures=t_devs[0], draft_temperatures=t_devs[0],
                rng_seed=s_devs[0], rng_counter=cnt_cpu.clone().cuda(0), anchor_positions=pos_devs[0],
                skip_last_proposal=False, draft_tokens_out=out_tp1,
                q_stats_out=qs_tp1, q_logits_out=None, q_workspace=qws_tp1,
            )
            torch.cuda.synchronize(0)
        for r in range(tp):
            assert torch.equal(out_devs[r].cpu(), out_tp1.cpu())

        # 3. Clustered Stochastic Verify TP4 HX vs TP1
        m_draft = 5
        t_rows = b_reqs * (m_draft + 1)
        tlog_cpu = torch.randn((t_rows, v_full), dtype=torch.float32) * 2.0
        spans_cpu = torch.stack(
            [
                torch.arange(b_reqs, dtype=torch.int32) * (m_draft + 1),
                torch.full((b_reqs,), m_draft + 1, dtype=torch.int32),
                pos_cpu,
            ],
            dim=-1,
        )
        dmat_cpu = out_tp1[:, :m_draft].cpu().contiguous()

        tlog_devs = [tlog_cpu[:, r * w_local : (r + 1) * w_local].contiguous().to(f"cuda:{r}") for r in range(tp)]
        spans_devs = [spans_cpu.to(f"cuda:{r}") for r in range(tp)]
        dmat_devs = [dmat_cpu.to(f"cuda:{r}") for r in range(tp)]
        cv_devs = [cnt_cpu.clone().to(f"cuda:{r}") for r in range(tp)]
        acc_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]
        nxt_devs = [torch.empty((b_reqs,), dtype=torch.int32, device=f"cuda:{r}") for r in range(tp)]

        for r in range(tp):
            with torch.cuda.device(r):
                ops.verify_accept_step(
                    hx_handle=handles_v[r], tp=tp,
                    target_logits=tlog_devs[r], query_spans=spans_devs[r], draft_tokens=dmat_devs[r],
                    device_req_count=dev_rc[r], temperatures=t_devs[r], draft_temperatures=t_devs[r],
                    rng_seed=s_devs[r], rng_counter=cv_devs[r], q_stats=qs_devs[r], q_logits=None,
                    accepted_counts_out=acc_devs[r], next_tokens_out=nxt_devs[r],
                )
        for r in range(tp):
            torch.cuda.synchronize(r)
        with torch.cuda.device(0):
            acc_tp1 = torch.empty((b_reqs,), dtype=torch.int32, device="cuda:0")
            nxt_tp1 = torch.empty((b_reqs,), dtype=torch.int32, device="cuda:0")
            ops.verify_accept_step(
                hx_handle=-1, tp=1,
                target_logits=tlog_cpu.cuda(0), query_spans=spans_devs[0], draft_tokens=dmat_devs[0],
                device_req_count=dev_rc[0], temperatures=t_devs[0], draft_temperatures=t_devs[0],
                rng_seed=s_devs[0], rng_counter=cnt_cpu.clone().cuda(0), q_stats=qs_tp1, q_logits=None,
                accepted_counts_out=acc_tp1, next_tokens_out=nxt_tp1,
            )
            torch.cuda.synchronize(0)
        for r in range(tp):
            assert torch.equal(acc_devs[r].cpu(), acc_tp1.cpu())
            assert torch.equal(nxt_devs[r].cpu(), nxt_tp1.cpu())
    finally:
        for r in range(tp):
            with torch.cuda.device(r):
                ops.hx_close(handles_m[r])
                ops.hx_close(handles_v[r])
