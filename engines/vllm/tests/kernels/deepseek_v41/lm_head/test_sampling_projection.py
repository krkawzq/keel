# SPDX-License-Identifier: Apache-2.0
"""Sharded sampling and single-pass top-five verification."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import (
    DeepSeekV41Config,
    default_max_spec_tokens,
)
from vllm.keel.models.deepseek_v41.dspark import (
    KeelDSparkDraftModel,
    draft_lm_head_fp8_enabled,
)
from vllm.keel.models.deepseek_v41.graph_precapture import (
    DEFAULT_ADAPTIVE_SPEC_TIERS,
    reachable_draft_widths_for_bucket,
    reachable_verify_block_sizes_for_bucket,
)
from vllm.keel.models.deepseek_v41.sampling import build_local_banned_bitmask
from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace


def _need_hopper_native() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability(0)[0] < 9:
        pytest.skip("Hopper SM90a required")
    if not ops.has_native_op("verify_accept_filtered_step"):
        pytest.skip("Native keel_deepseek_v41 _C.so required")


def _mini_cfg(max_spec_tokens: int | None = None) -> DeepSeekV41Config:
    raw = {
        "vocab_size": 129280,
        "hidden_size": 5120,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "compress_ratios": [0, 0, 1, 0],
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
        "n_routed_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "n_shared_experts": 1,
        "n_mtp_layers": 3,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
    }
    return DeepSeekV41Config.from_dict(raw, page_tokens=64, max_spec_tokens=max_spec_tokens)


def _reference_verify_row_probs(
    logits_1d: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
) -> torch.Tensor:
    """Exact FP64 reference filtered target distribution p_filt(v)."""
    s = logits_1d.double() / float(temperature)
    finite = torch.isfinite(s)
    if not finite.any():
        return torch.zeros_like(s)
    s = torch.where(finite, s, torch.tensor(float("-inf"), dtype=torch.float64, device=s.device))
    s_max = s.max()
    if top_k > 0 and top_k < s.numel():
        vals, idx = torch.topk(s, top_k)
        cutoff = vals[-1]
        s = torch.where(s >= cutoff, s, torch.tensor(float("-inf"), dtype=torch.float64, device=s.device))
    w = torch.exp(s - s_max)
    w = torch.where(torch.isfinite(s), w, torch.zeros_like(w))
    if 0.0 < min_p < 1.0:
        w = torch.where(w >= float(min_p), w, torch.zeros_like(w))
    if 0.0 < top_p < 1.0:
        order = torch.argsort(s, descending=True, stable=True)
        w_ord = w[order]
        z_act = w_ord.sum()
        if z_act > 0:
            cum = torch.cumsum(w_ord, dim=0)
            # Keep smallest prefix with cum > top_p * z_act (strictly matching kernel semantics)
            keep_ord = torch.zeros_like(w_ord, dtype=torch.bool)
            keep_ord[0] = True
            prev_cum = torch.cat([torch.zeros(1, dtype=torch.float64, device=s.device), cum[:-1]])
            keep_ord |= prev_cum <= float(top_p) * z_act
            keep = torch.zeros_like(keep_ord)
            keep[order] = keep_ord
            w = torch.where(keep, w, torch.zeros_like(w))
    z = w.sum()
    return w / z if z > 0 else torch.zeros_like(w)


# ------------------------------------------------------------------ C: Fused 4KB banned_bitmask


@pytest.mark.gpu
@pytest.mark.parametrize("T", [5, 16, 40, 128, 320, 384])
@pytest.mark.parametrize("use_rmsnorm", [False, True])
def test_lm_head_fused_banned_bitmask_parity(T: int, use_rmsnorm: bool) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320
    vocab_begin = W  # test non-zero rank shard offset
    torch.manual_seed(100 + T)
    x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
    w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.02
    nw = torch.ones((5120,), device=dev, dtype=torch.bfloat16)
    banned_ids = (vocab_begin + 0, vocab_begin + 17, vocab_begin + 1023, vocab_begin + W - 1, 5)
    bm_local = build_local_banned_bitmask(banned_ids, vocab_begin, W, dev)
    bm_global = build_local_banned_bitmask(banned_ids, 0, W * 4, dev)

    if use_rmsnorm:
        ref = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x, nw, 1e-6, w)
        out_loc = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
            x, nw, 1e-6, w, None, 0, 0, None, None, None, None, None, True, 0, bm_local, vocab_begin
        )
        out_glb = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
            x, nw, 1e-6, w, None, 0, 0, None, None, None, None, None, True, W * 4, bm_global, vocab_begin
        )
    else:
        ref = torch.ops.keel_deepseek_v41.lm_head_forward(x, w)
        out_loc = torch.ops.keel_deepseek_v41.lm_head_forward(
            x, w, None, 0, 0, None, None, None, None, None, True, 0, bm_local, vocab_begin
        )
        out_glb = torch.ops.keel_deepseek_v41.lm_head_forward(
            x, w, None, 0, 0, None, None, None, None, None, True, W * 4, bm_global, vocab_begin
        )

    expected = ref.clone()
    for gid in banned_ids:
        if vocab_begin <= gid < vocab_begin + W:
            expected[:, gid - vocab_begin] = float("-inf")

    assert torch.equal(out_loc, expected), f"Local banned_bitmask mismatch at T={T}"
    assert torch.equal(out_glb, expected), f"Global banned_bitmask mismatch at T={T}"


# ------------------------------------------------------------------ D: Greedy Swap192C2 (T=321..384)


@pytest.mark.gpu
@pytest.mark.parametrize("T", [321, 350, 384])
def test_greedy_argmax_swap192c2_parity(T: int) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320
    torch.manual_seed(200 + T)
    x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
    w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.02
    nw = torch.ones((5120,), device=dev, dtype=torch.bfloat16)
    vocab_begin = W * 2
    banned = (vocab_begin + 11, vocab_begin + 999)
    bm = build_local_banned_bitmask(banned, vocab_begin, W, dev)

    ref_logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
        x, nw, 1e-6, w, None, 0, 0, None, None, None, None, None, True, 0, bm, vocab_begin
    )
    ref_vals, ref_ids = ref_logits.max(dim=-1)
    ref_ids = ref_ids.to(torch.int32) + vocab_begin

    got_vals, got_ids = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        x, nw, 1e-6, w, vocab_begin, None, None, 0, 0, bm
    )
    assert torch.equal(got_ids, ref_ids)
    assert torch.allclose(got_vals, ref_vals, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ E: Draft FP8 W8A8 LM Head


@pytest.mark.gpu
@pytest.mark.parametrize("T", [4, 20, 64, 160, 320])
def test_rmsnorm_quant_fp8_and_draft_lm_head_parity(T: int) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320
    torch.manual_seed(300 + T)
    x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
    nw = torch.randn((5120,), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
    w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.02

    x_fp8, x_scale = torch.ops.keel_deepseek_v41.rmsnorm_quant_fp8(x, nw, 1e-6)
    assert x_fp8.shape == (T, 5120) and x_fp8.dtype == torch.float8_e4m3fn
    assert x_scale.shape == (T, 1) and x_scale.dtype == torch.float32

    # Reference RMSNorm + FP8 quant
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    yn = xf * rrms * nw.float()
    ref_scale = yn.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
    assert torch.allclose(x_scale, ref_scale, atol=1e-4, rtol=1e-3)
    deq = x_fp8.float() * x_scale
    cos_x = torch.nn.functional.cosine_similarity(deq.flatten(), yn.flatten(), dim=0).item()
    assert cos_x > 0.999

    # Test strided (block_size=5, active_steps=4)
    if T % 4 == 0:
        B = T // 4
        x_pad = torch.randn((B, 5, 5120), device=dev, dtype=torch.bfloat16)
        x_fp8_s, x_scale_s = torch.ops.keel_deepseek_v41.rmsnorm_quant_fp8(
            x_pad.view(B * 5, 5120), nw, 1e-6, 5, 4
        )
        x_fp8_c, x_scale_c = torch.ops.keel_deepseek_v41.rmsnorm_quant_fp8(
            x_pad[:, :4, :].reshape(B * 4, 5120), nw, 1e-6
        )
        assert torch.equal(x_fp8_s.view(torch.uint8), x_fp8_c.view(torch.uint8))
        assert torch.equal(x_scale_s, x_scale_c)

    # Full Draft FP8 W8A8 LM Head parity vs BF16
    w_amax = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    w_scale = (w_amax / 448.0).to(torch.float32)
    w_fp8_t = (w.float() / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().t()
    out_fp8 = torch._scaled_mm(
        x_fp8, w_fp8_t, scale_a=x_scale, scale_b=w_scale.t().contiguous(), out_dtype=torch.float32
    )
    out_bf16 = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x, nw, 1e-6, w)
    cos_logits = torch.nn.functional.cosine_similarity(
        out_fp8.flatten(), out_bf16.flatten(), dim=0
    ).item()
    assert cos_logits > 0.999


# ------------------------------------------------------------------ A & (K=5) Verify Parity


@pytest.mark.gpu
@pytest.mark.parametrize("dist_mode", ["peaked", "high_entropy_hist", "tied"])
@pytest.mark.parametrize("K", [4, 5])
@pytest.mark.parametrize("B", [1, 8, 32])
def test_verify_filtered_phase1_and_k5_parity(dist_mode: str, K: int, B: int) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320
    V = K + 1  # verify_width = 5 or 6
    T = B * V
    torch.manual_seed(400 + B * 10 + K)

    if dist_mode == "peaked":
        logits = torch.randn((T, W), device=dev, dtype=torch.float32) * 2.5
        logits[:, :8] += torch.tensor([16.0, 14.5, 13.5, 12.5, 11.8, 11.0, 10.5, 10.0], device=dev)
    elif dist_mode == "high_entropy_hist":
        # Flat/high-entropy -> forces > 128 tokens in top_p=0.95 -> exercises 128-bin Histogram Zoom!
        logits = torch.randn((T, W), device=dev, dtype=torch.float32) * 1.8
    else:
        # Massive ties at the top -> exercises exact tie-handling semantics!
        logits = torch.full((T, W), -5.0, device=dev, dtype=torch.float32)
        logits[:, :300] = 3.0

    qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    for b in range(B):
        qspans[b, 0] = b * V
        qspans[b, 1] = V
        qspans[b, 2] = 100
    # Put top token as draft token for first half of requests so all-K accept (including K=5!) is tested
    drafts = torch.zeros((B, V), dtype=torch.int32, device=dev)
    for b in range(B):
        for j in range(K):
            drafts[b, j] = int(logits[b * V + j].argmax().item()) if (b % 2 == 0) else (j + 1000)

    req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
    temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
    dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
    tk = torch.zeros((B,), dtype=torch.int32, device=dev)
    tp = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
    mp = torch.zeros((B,), dtype=torch.float32, device=dev)
    seeds = torch.full((B,), 777, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc_out = torch.full((B,), -1, dtype=torch.int32, device=dev)
    next_out = torch.full((B,), -1, dtype=torch.int32, device=dev)

    hx = -1
    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
        hx, 1, logits, qspans, drafts, req_cnt,
        temps, dtemps, tk, tp, mp, seeds, ctrs,
        None, None, acc_out, next_out, None, True,
        None, True, True, None, None, None, None, 0, None, None, None, None, None,
    )
    torch.cuda.synchronize()
    acc_h = acc_out.cpu().tolist()
    nxt_h = next_out.cpu().tolist()
    for b in range(B):
        assert 0 <= acc_h[b] <= K, f"acc out of range: {acc_h[b]} (K={K})"
        assert 0 <= nxt_h[b] < W, f"sampled token out of range: {nxt_h[b]}"
        # Verify sampled token has non-zero probability under exact reference filtered distribution!
        row_a = b * V + acc_h[b]
        p_ref = _reference_verify_row_probs(logits[row_a], 0.6, 0, 0.95, 0.0)
        assert p_ref[nxt_h[b]].item() > 0.0, (
            f"Sampled token {nxt_h[b]} has zero prob in reference support "
            f"(dist={dist_mode}, K={K}, b={b}, acc={acc_h[b]})"
        )
    # Verify deterministic repeatability + CUDA Graph safety!
    ctrs2 = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
    nxt2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
            hx, 1, logits, qspans, drafts, req_cnt,
            temps, dtemps, tk, tp, mp, seeds, ctrs2,
            None, None, acc2, nxt2, None, True,
            None, True, True, None, None, None, None, 0, None, None, None, None, None,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(acc2, acc_out)
    assert torch.equal(nxt2, next_out)


# ------------------------------------------------------------------ B: Local Top-K Verify Fast Path


@pytest.mark.gpu
@pytest.mark.parametrize("K", [4, 5])
@pytest.mark.parametrize("top_k", [16, 50, 64])
def test_verify_accept_from_local_topk_exact_parity(K: int, top_k: int) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320
    B = 8
    V = K + 1
    T = B * V
    torch.manual_seed(500 + top_k * 10 + K)

    x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
    w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.05
    nw = torch.ones((5120,), device=dev, dtype=torch.bfloat16)

    logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x, nw, 1e-6, w)
    tk_vals, tk_ids, _, _ = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_topk_lse(x, nw, 1e-6, w, top_k, 0)

    qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    for b in range(B):
        qspans[b, 0] = b * V
        qspans[b, 1] = V
        qspans[b, 2] = 64
    drafts = torch.zeros((B, V), dtype=torch.int32, device=dev)
    for b in range(B):
        for j in range(K):
            drafts[b, j] = int(logits[b * V + j].argmax().item()) if (b % 2 == 0) else int(tk_ids[b * V + j, 2].item())

    req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
    temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
    dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
    tk_t = torch.full((B,), top_k, dtype=torch.int32, device=dev)
    tp_t = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
    mp_t = torch.full((B,), 0.02, dtype=torch.float32, device=dev)
    seeds = torch.full((B,), 999, dtype=torch.int64, device=dev)

    hx = -1
    ctrs_ref = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
    nxt_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
        hx, 1, logits, qspans, drafts, req_cnt,
        temps, dtemps, tk_t, tp_t, mp_t, seeds, ctrs_ref,
        None, None, acc_ref, nxt_ref, None, True,
        None, True, True, None, None, None, None, 0, None, None, None, None, None,
    )

    ctrs_tk = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc_tk = torch.zeros((B,), dtype=torch.int32, device=dev)
    nxt_tk = torch.zeros((B,), dtype=torch.int32, device=dev)
    torch.ops.keel_deepseek_v41.verify_accept_from_local_topk(
        hx, 1, tk_vals, tk_ids, qspans, drafts, req_cnt,
        temps, tk_t, tp_t, mp_t, seeds, ctrs_tk, acc_tk, nxt_tk,
    )
    torch.cuda.synchronize()
    assert torch.equal(acc_tk, acc_ref), f"acc mismatch: {acc_tk.tolist()} vs {acc_ref.tolist()}"
    assert torch.equal(nxt_tk, nxt_ref), f"next mismatch: {nxt_tk.tolist()} vs {nxt_ref.tolist()}"
    assert torch.equal(ctrs_tk, ctrs_ref)


# ------------------------------------------------------------------ Config, StepBuffers & Precapture K=5


def test_config_precapture_and_step_buffers_k5(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_MAX_SPEC_TOKENS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PRECAPTURE_DYNK_K2", raising=False)
    assert default_max_spec_tokens() == 5

    cfg = _mini_cfg()
    assert cfg.max_spec_tokens == 5
    assert cfg.swa_ring_capacity == 192
    assert cfg.compressor_ring_capacity == 8

    params = dict(max_seqs=128, max_spec_tokens=5, tiers=DEFAULT_ADAPTIVE_SPEC_TIERS)
    # A custom padded bucket can straddle the threshold for actual live requests.
    for bucket, prev in ((1, 0), (8, 4), (10, 8), (12, 10), (16, 8), (16, 4)):
        assert reachable_draft_widths_for_bucket(
            bucket, prev_bucket=prev, **params
        ) == (5, 4)
        assert reachable_verify_block_sizes_for_bucket(
            bucket, prev_bucket=prev, max_batch_tokens=2048, **params
        ) == (6, 5, 4, 3, 2)
    assert reachable_draft_widths_for_bucket(14, prev_bucket=12, **params) == (4,)
    assert reachable_verify_block_sizes_for_bucket(
        14, prev_bucket=12, max_batch_tokens=2048, **params
    ) == (5, 4, 3, 2)
    assert reachable_verify_block_sizes_for_bucket(
        12, prev_bucket=10, max_batch_tokens=71, **params
    ) == (5, 4, 3, 2)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET", "8")
    assert reachable_draft_widths_for_bucket(10, prev_bucket=8, **params) == (4,)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET")

    # Optional Draft K=2 precapture for Dynamic-K
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_DYNK_K2", "1")
    assert 2 in reachable_draft_widths_for_bucket(
        64, prev_bucket=32, max_seqs=128, max_spec_tokens=5, tiers=DEFAULT_ADAPTIVE_SPEC_TIERS
    )
    assert 2 in reachable_draft_widths_for_bucket(
        128, prev_bucket=64, max_seqs=128, max_spec_tokens=5, tiers=DEFAULT_ADAPTIVE_SPEC_TIERS
    )

    # StaticGraphStepBuffers supports verify_width=6 cleanly
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=256, device=dev)
    bufs = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=4,
        cfg=cfg,
        workspace=ws,
        ctx_regime=0,
        stochastic=True,
        local_vocab_width=64,
        verify_width=6,
    )
    assert bufs.verify_width == 6
    assert bufs.row_cap == 24
    assert bufs.draft_mat is not None and bufs.draft_mat.shape == (5, 6)
    assert bufs.q_stats is not None and bufs.q_stats.shape == (5, 5, 3)
    assert bufs.q_logits_3d is not None and bufs.q_logits_3d.shape == (4, 6, 64)
    with pytest.raises(ValueError):
        StaticGraphStepBuffers(
            mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, verify_width=7
        )


@pytest.mark.gpu
def test_dspark_draft_lm_head_fp8_module_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _need_hopper_native()
    dev = torch.device("cuda:0")
    W = 32320

    class _DummyNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn((5120,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0)
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (xf * r * self.weight.float()).to(x.dtype)

    class _DummyLmHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.02)
            self.bias = None
            self.quant_method = None

    draft = object.__new__(KeelDSparkDraftModel)
    nn.Module.__init__(draft)
    draft.norm = _DummyNorm()
    draft.lm_head = _DummyLmHead()

    torch.manual_seed(601)
    x = torch.randn((4, 5, 5120), device=dev, dtype=torch.bfloat16)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DRAFT_LM_HEAD_FP8", "0")
    assert not draft_lm_head_fp8_enabled()
    ref = draft.compute_sharded_base_logits(x[:, :4, :])

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DRAFT_LM_HEAD_FP8", "1")
    assert draft_lm_head_fp8_enabled()
    assert draft.prepare_fp8_lm_head()
    out_buf = torch.empty((16, W), device=dev, dtype=torch.float32)
    got = draft.compute_sharded_base_logits(x[:, :4, :], out=out_buf)
    assert got.data_ptr() == out_buf.data_ptr()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"Draft FP8 LM head cosine too low: {cos}"

    # When banned_bitmask is passed, compute_sharded_base_logits uses BF16 fused bitmask path cleanly
    bm = build_local_banned_bitmask((0, 13, W - 1), 0, W, dev)
    got_bm = draft.compute_sharded_base_logits(x[:, :4, :], banned_bitmask=bm, vocab_begin=0)
    assert torch.isneginf(got_bm[:, 0]).all()
    assert torch.isneginf(got_bm[:, 13]).all()
    assert torch.isneginf(got_bm[:, W - 1]).all()


def _tp4_parity_worker(rank: int, world_size: int, q_in, q_out) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    W = 32320
    vocab_begin = rank * W
    assert ops.has_native_op("verify_accept_filtered_step")
    assert ops.has_native_op("verify_accept_from_local_topk")

    hx = torch.ops.keel_deepseek_v41.hx_create(rank, world_size, 1024, True)
    try:
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx)
        q_out.put((rank, bytes(blob.cpu().numpy().tobytes())))
        blobs = q_in.get()
        all_blobs = torch.stack(
            [torch.frombuffer(bytearray(h), dtype=torch.uint8).clone() for h in blobs],
            dim=0,
        )
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, all_blobs)
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        torch.cuda.synchronize()

        results = {}
        for dist_mode in ["peaked", "high_entropy_hist", "tied"]:
            for K in [4, 5]:
                V = K + 1
                B = 8
                T = B * V
                torch.manual_seed(800 + K * 10 + rank)
                if dist_mode == "peaked":
                    logits = torch.randn((T, W), device=dev, dtype=torch.float32) * 2.5
                    if rank == 1:
                        logits[:, :8] += torch.tensor(
                            [16.0, 14.5, 13.5, 12.5, 11.8, 11.0, 10.5, 10.0], device=dev
                        )
                elif dist_mode == "high_entropy_hist":
                    logits = torch.randn((T, W), device=dev, dtype=torch.float32) * 1.8
                else:
                    logits = torch.full((T, W), -5.0, device=dev, dtype=torch.float32)
                    logits[:, :80] = 3.0

                qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
                for b in range(B):
                    qspans[b, 0] = b * V
                    qspans[b, 1] = V
                    qspans[b, 2] = 100
                # Draft token = vocab_begin of rank 1 + 0 for peaked (tests cross-rank accept up to K=5!)
                drafts = torch.full((B, V), W if dist_mode == "peaked" else 5, dtype=torch.int32, device=dev)
                req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
                temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
                dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
                tk = torch.zeros((B,), dtype=torch.int32, device=dev)
                tp = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
                mp_t = torch.zeros((B,), dtype=torch.float32, device=dev)
                seeds = torch.full((B,), 4321, dtype=torch.int64, device=dev)
                ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
                acc = torch.full((B,), -1, dtype=torch.int32, device=dev)
                nxt = torch.full((B,), -1, dtype=torch.int32, device=dev)

                torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
                    hx, world_size, logits, qspans, drafts, req_cnt,
                    temps, dtemps, tk, tp, mp_t, seeds, ctrs,
                    None, None, acc, nxt, None, True,
                    None, True, True, None, None, None, None, 0, None, None, None, None, None,
                )
                torch.cuda.synchronize()
                results[(dist_mode, K)] = (acc.cpu().tolist(), nxt.cpu().tolist())

        # TP4 bit-exact parity: verify_accept_from_local_topk vs verify_accept_filtered_step (K=5, top_k=50)
        K = 5
        V = 6
        B = 8
        T = B * V
        torch.manual_seed(950)
        x = torch.randn((T, 5120), device=dev, dtype=torch.bfloat16)
        nw = torch.ones((5120,), device=dev, dtype=torch.bfloat16)
        torch.manual_seed(960 + rank)
        w = torch.randn((W, 5120), device=dev, dtype=torch.bfloat16) * 0.05
        logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x, nw, 1e-6, w)
        tk_vals, tk_ids, _, _ = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_topk_lse(
            x, nw, 1e-6, w, 50, vocab_begin
        )
        qspans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
        for b in range(B):
            qspans[b, 0] = b * V
            qspans[b, 1] = V
            qspans[b, 2] = 64
        drafts = torch.full((B, V), 1234, dtype=torch.int32, device=dev)
        req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)
        temps = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
        dtemps = torch.zeros((B,), dtype=torch.float32, device=dev)
        tk_t = torch.full((B,), 50, dtype=torch.int32, device=dev)
        tp_t = torch.full((B,), 0.95, dtype=torch.float32, device=dev)
        mp_t = torch.full((B,), 0.02, dtype=torch.float32, device=dev)
        seeds = torch.full((B,), 8888, dtype=torch.int64, device=dev)

        ctrs_ref = torch.zeros((B,), dtype=torch.int64, device=dev)
        acc_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
        nxt_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
        torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
            hx, world_size, logits, qspans, drafts, req_cnt,
            temps, dtemps, tk_t, tp_t, mp_t, seeds, ctrs_ref,
            None, None, acc_ref, nxt_ref, None, True,
            None, True, True, None, None, None, None, 0, None, None, None, None, None,
        )
        ctrs_tk = torch.zeros((B,), dtype=torch.int64, device=dev)
        acc_tk = torch.zeros((B,), dtype=torch.int32, device=dev)
        nxt_tk = torch.zeros((B,), dtype=torch.int32, device=dev)
        torch.ops.keel_deepseek_v41.verify_accept_from_local_topk(
            hx, world_size, tk_vals, tk_ids, qspans, drafts, req_cnt,
            temps, tk_t, tp_t, mp_t, seeds, ctrs_tk, acc_tk, nxt_tk,
        )
        torch.cuda.synchronize()
        results["topk_match"] = (
            acc_ref.cpu().tolist(),
            nxt_ref.cpu().tolist(),
            acc_tk.cpu().tolist(),
            nxt_tk.cpu().tolist(),
        )
        q_out.put((rank, results))
    finally:
        torch.ops.keel_deepseek_v41.hx_close(hx)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_verify_filtered_and_local_topk_k5_parity() -> None:
    _need_hopper_native()
    if torch.cuda.device_count() < 4:
        pytest.skip("4 GPUs required for TP4 parity test")
    ctx = torch.multiprocessing.get_context("spawn")
    q_to_main = ctx.Queue()
    q_to_ranks = [ctx.Queue() for _ in range(4)]
    procs = [
        ctx.Process(target=_tp4_parity_worker, args=(r, 4, q_to_ranks[r], q_to_main))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    handles = [None] * 4
    for _ in range(4):
        r, h = q_to_main.get(timeout=60)
        handles[r] = h
    for q in q_to_ranks:
        q.put(handles)
    rank_res = {}
    for _ in range(4):
        r, res = q_to_main.get(timeout=120)
        rank_res[r] = res
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"TP4 worker failed with exitcode {p.exitcode}"

    # Verify all 4 ranks produced identical outputs and exact local_topk == full parity
    r0 = rank_res[0]
    for r in range(1, 4):
        assert rank_res[r] == r0, f"Rank {r} diverged from rank 0!"
    acc_ref, nxt_ref, acc_tk, nxt_tk = r0["topk_match"]
    assert acc_tk == acc_ref, f"TP4 topk acc mismatch: {acc_tk} vs {acc_ref}"
    assert nxt_tk == nxt_ref, f"TP4 topk next mismatch: {nxt_tk} vs {nxt_ref}"
    for key, val in r0.items():
        if isinstance(key, tuple):
            dist_mode, K = key
            acc, nxt = val
            assert all(0 <= a <= K for a in acc)
            assert all(0 <= t < 129280 for t in nxt)


def test_verify_capture_shape_separates_sampling_tags() -> None:
    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.engine import _parse_precapture_variant_dims

    base = (2, True, True, True, False, 64)
    flags = set()
    for suffix in ((), ("fbmask",), ("dense_q", "fbmask", "topk16", "rec272")):
        for width in (5, 6):
            variant = base + (() if width == 5 else (width,)) + suffix
            rows, block, features = _parse_precapture_variant_dims(
                ExecMode.SPEC_VERIFY, 8, variant
            )
            assert (rows, block) == (8 * width, width)
            flags.add(features)
    assert len(flags) == 3


def test_verify_grammar_requires_bonus_row_headroom() -> None:
    from unittest.mock import Mock

    from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers

    controls = Mock()
    controls._plans.prepare.return_value = False
    assert not FusedSamplingBuffers.prepare_device_verify(controls, [])
    controls._plans.prepare.assert_called_once_with([], steps=6)


@pytest.mark.gpu
def test_inference_draft_weight_cache() -> None:
    _need_hopper_native()
    draft = object.__new__(KeelDSparkDraftModel)
    nn.Module.__init__(draft)
    with torch.inference_mode():
        weight = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
        first = draft._get_fp8_lm_head_weight(weight)
        second = draft._get_fp8_lm_head_weight(weight)
        assert first is not None and second is not None
        assert first[0] is second[0] and first[1] is second[1]
