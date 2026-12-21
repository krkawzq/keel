# SPDX-License-Identifier: Apache-2.0
"""Hybrid Multi-M-Tile Weight Reuse + realKV_div thresholds & overlap."""
from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

pytestmark = pytest.mark.gpu

HIDDEN = 5120

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_mxfp4_ref(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_u8.shape[0], -1)
    scales = torch.pow(2.0, scale_u8.float() - 127.0)
    return (vals.reshape(w_u8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape(w_u8.shape[0], -1)


def _make_zipf_routing(
    T: int, E: int, K: int, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    bias = 3.8 / torch.pow(ranks, 0.38)
    perm = torch.randperm(E, device=device, generator=gen)
    logits = torch.randn((T, E), device=device, dtype=torch.float32, generator=gen) * 1.15 + bias[perm].unsqueeze(0)
    vals, idx = torch.topk(logits, K, dim=-1)
    return torch.softmax(vals, dim=-1).to(torch.float32).contiguous(), idx.to(torch.int32).contiguous()


def _make_dummy_moe(tp_size: int, is_draft: bool) -> KeelDeepSeekV41MoE:
    m = object.__new__(KeelDeepSeekV41MoE)
    torch.nn.Module.__init__(m)
    m.tp_size = tp_size
    m.is_draft = is_draft
    m.n_routed_experts = 128 if is_draft else 384
    m.n_activated_experts = 3 if is_draft else 6
    m.cfg = types.SimpleNamespace(hidden_size=HIDDEN)
    m.shared_experts = torch.nn.Identity()
    m._ev_start = torch.cuda.Event()
    m._ev_done = torch.cuda.Event()
    m._b1_w13 = None
    m._b1_w2 = None
    return m


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_overlap_schedule_no_hole():
    """TP4 Main overlap must cover 129 <= T <= 2560 continuously (no T=641..1023 hole)."""
    device = torch.device("cuda:0")
    moe = _make_dummy_moe(tp_size=4, is_draft=False)
    for T in (129, 192, 256, 512, 640, 641, 768, 960, 1023, 1024, 1536, 2048, 2560):
        x = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        assert moe._shared_overlap_schedule(x, use_native_fp4=True) == (True, True, 0), f"T={T}"
    for T in (2561, 4096, 8192, 16384):
        x = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        assert moe._shared_overlap_schedule(x, use_native_fp4=True) == (True, False, 0), f"T={T}"
    for T in (16385, 32768):
        x = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        assert moe._shared_overlap_schedule(x, use_native_fp4=True) == (False, False, 0), f"T={T}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("g8_limit", "tp4_last", "tp8_last"),
    [(1, 15, 191), (159, 159, 191), (256, 256, 256), (300, 300, 300), (512, 320, 320)],
)
def test_high_t_fused_combine_entry_thresholds(
    monkeypatch, g8_limit: int, tp4_last: int, tp8_last: int
):
    """The trunk override cannot disable the TP8 floor or affect draft rows."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", str(g8_limit))
    for tp, last in ((4, tp4_last), (8, tp8_last)):
        for is_draft, end in ((False, last), (True, 256)):
            moe = _make_dummy_moe(tp_size=tp, is_draft=is_draft)
            assert moe._high_t_fused_combine_max_rows(end, None) == 0
            assert moe._high_t_fused_combine_max_rows(end + 1, None) == end + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
def test_multi_m_fp32_parity_across_t_spectrum(tp: int):
    """Verify cos >= 0.9985 vs FP32 reference across T=1..8192 on realKV_div-like Zipf routing."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    i_local = 2304 // tp
    ops.moe_fp4_prepare(tp, max_rows=8192, alloc_scratch=False)

    gen = torch.Generator(device=device).manual_seed(1200 + tp)
    w13 = torch.randint(0, 256, (E, 2 * i_local, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_s = torch.randint(120, 126, (E, 2 * i_local, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, i_local // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_s = torch.randint(120, 126, (E, HIDDEN, i_local // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in (1, 32, 128, 192, 200, 224, 240, 256, 512, 640, 960, 1024, 1536, 2048, 8192):
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        shared = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
        tw, ti = _make_zipf_routing(T, E, K, device, seed=2000 + T + tp)

        if T <= 4096:
            slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
            out = ops.moe_combine_slots(slots, ti, shared)
        else:
            # High-T BF16-slot fused combine handles T=8192 in one pass inside 4096-row scratch!
            gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
            bias = torch.zeros((E,), dtype=torch.float32, device=device)
            tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
            )
            out = torch.empty_like(x)
            torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, shared, out, True, False, 0
            )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"Non-finite output at tp={tp} T={T}"

        sample_rows = sorted({0, T // 3, (2 * T) // 3, T - 1})
        ref = shared[sample_rows].float().clone()
        for idx_r, r in enumerate(sample_rows):
            xr = x[r].float()
            acc = torch.zeros(HIDDEN, dtype=torch.float32, device=device)
            for k_idx in range(K):
                e = int(ti[r, k_idx].item())
                w13_e = _dequant_mxfp4_ref(w13[e], w13_s[e])
                w2_e = _dequant_mxfp4_ref(w2[e], w2_s[e])
                gu = xr @ w13_e.t()
                gate = gu[:i_local].clamp(max=10.0)
                up = gu[i_local:].clamp(-10.0, 10.0)
                act = F.silu(gate) * up * tw[r, k_idx].float()
                acc += act @ w2_e.t()
            ref[idx_r] += acc

        got = out[sample_rows].float()
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        rel = (got - ref).norm().item() / max(ref.norm().item(), 1e-8)
        assert cos >= 0.9985 and rel <= 0.06, f"tp={tp} T={T}: cos={cos:.6f}, rel={rel:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
def test_multi_m_edge_counts_bit_exact_vs_bm16(tp: int, tmp_path):
    """Multi-M-Tile 16x4 (BM=164) must match BM=16 bit-exactly across all M=1..4 edge counts."""
    counts = [1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 128, 257]
    script = f"""
import torch
from vllm.keel.models.deepseek_v41 import ops
torch.manual_seed(77)
dev = "cuda:0"
tp = {tp}
D = 2304 // tp
E, H, K = 384, 5120, 6
ops.moe_fp4_prepare(tp, max_rows=512, alloc_scratch=False)
w13 = torch.randint(0, 256, (E, 2*D, H//2), dtype=torch.uint8, device=dev)
w13s = torch.randint(120, 126, (E, 2*D, H//32), dtype=torch.uint8, device=dev)
w2 = torch.randint(0, 256, (E, H, D//2), dtype=torch.uint8, device=dev)
w2s = torch.randint(120, 126, (E, H, D//32), dtype=torch.uint8, device=dev)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13s, w2, w2s, tp)
outs = {{}}
for cnt in {counts}:
    T = max(cnt, 16)
    x = (torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    ids = torch.arange(1, K + 1, device=dev, dtype=torch.int32).unsqueeze(0).expand(T, K).clone()
    ids[:cnt, 0] = 0
    wts = torch.zeros((T, K), device=dev, dtype=torch.float32)
    wts[:cnt, 0] = 1.0
    out = ops.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp_size=tp, num_experts=E)
    outs[cnt] = out[:cnt*K:K].cpu()
torch.cuda.synchronize()
torch.save(outs, __import__("sys").argv[1])
"""
    p16 = str(tmp_path / f"bm16_tp{tp}.pt")
    p164 = str(tmp_path / f"bm164_tp{tp}.pt")
    for bm, out_p in (("16", p16), ("164", p164)):
        env = os.environ.copy()
        env["KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM"] = bm
        subprocess.run([sys.executable, "-c", script, out_p], env=env, check=True)
    r16 = torch.load(p16)
    r164 = torch.load(p164)
    for cnt in counts:
        a, b = r16[cnt].float(), r164[cnt].float()
        maxdiff = (a - b).abs().max().item()
        assert maxdiff == 0.0, f"tp={tp} cnt={cnt}: maxdiff={maxdiff}"


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cudagraph_50_replay_determinism_and_pdl_safety():
    """50-replay CUDA Graph stress with concurrent side-stream SharedMLP: 0 hangs, bit-exact."""
    device = torch.device("cuda:0")
    tp, E, K = 4, 384, 6
    i_local = 2304 // tp
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)

    gen = torch.Generator(device=device).manual_seed(999)
    w13 = torch.randint(0, 256, (E, 2 * i_local, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_s = torch.randint(120, 126, (E, 2 * i_local, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, i_local // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_s = torch.randint(120, 126, (E, HIDDEN, i_local // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = torch.zeros((E,), dtype=torch.float32, device=device)
    w_sh1 = (torch.randn((1152, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    w_sh2 = (torch.randn((HIDDEN, 576), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    shared_stream = torch.cuda.Stream(device=device)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()

    for T in (512, 640, 960, 1024, 1280, 2048, 2560):
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        out = torch.empty_like(x)

        def step():
            main_s = torch.cuda.current_stream(device)
            ev_start.record(main_s)
            with torch.cuda.stream(shared_stream):
                shared_stream.wait_event(ev_start)
                y = F.linear(x, w_sh1)
                g_u, u_u = y.chunk(2, dim=-1)
                sh_out = F.linear(F.silu(g_u) * u_u, w_sh2)
                ev_done.record(shared_stream)
            tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
            )
            main_s.wait_event(ev_done)
            sh_out.record_stream(main_s)
            torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, sh_out, out, True, False, 0
            )

        for _ in range(2):
            step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        g.replay()
        torch.cuda.synchronize()
        ref = out.clone()
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref), f"Non-deterministic CG replay at T={T}"
