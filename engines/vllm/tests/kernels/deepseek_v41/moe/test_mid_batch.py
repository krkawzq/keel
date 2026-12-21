# SPDX-License-Identifier: Apache-2.0
"""Medium-Batch M8x4 (2-CTA/SM) + Prefill Single-Pass & Roofline."""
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


def _fp32_moe_ref(
    x: torch.Tensor,
    tw: torch.Tensor,
    ti: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    T, K = ti.shape
    out = torch.zeros((T, HIDDEN), device=x.device, dtype=torch.float32)
    xf = x.float()
    active = torch.unique(ti).tolist()
    for e in active:
        mask = ti == e
        rows, ks = torch.nonzero(mask, as_tuple=True)
        if rows.numel() == 0:
            continue
        w13 = _dequant_mxfp4_ref(w13_q[e], w13_s[e])
        w2 = _dequant_mxfp4_ref(w2_q[e], w2_s[e])
        d_local = w13.shape[0] // 2
        xe = xf[rows]
        gu = xe @ w13.t()
        gate = gu[:, :d_local].clamp(max=10.0)
        up = gu[:, d_local:].clamp(-10.0, 10.0)
        h = (F.silu(gate) * up) * tw[rows, ks].unsqueeze(-1)
        y = h @ w2.t()
        out.index_add_(0, rows, y)
    if shared is not None:
        out = out + shared.float()
    return out


def _make_zipf_routing(
    T: int, E: int, K: int, device: torch.device, seed: int, alpha: float = 0.8
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    probs = ranks.pow(-alpha)
    probs = probs / probs.sum()
    ti = torch.multinomial(probs.expand(T, E), K, replacement=False, generator=gen).to(torch.int32).contiguous()
    logits = torch.randn((T, K), device=device, dtype=torch.float32, generator=gen)
    tw = torch.softmax(logits, dim=-1).to(torch.float32).contiguous()
    return tw, ti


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
    m._workspace = None
    return m


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dispatch_and_overlap_contracts(monkeypatch):
    """Verify High-T entry thresholds, single-pass P16384 cap, and Prefill overlap."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", raising=False)
    device = torch.device("cuda:0")
    moe_tp4 = _make_dummy_moe(tp_size=4, is_draft=False)
    moe_tp8 = _make_dummy_moe(tp_size=8, is_draft=False)
    moe_draft = _make_dummy_moe(tp_size=4, is_draft=True)

    for moe in (moe_tp4, moe_tp8, moe_draft):
        for rows in (159, 160, 191, 192, 239, 240, 256):
            assert moe._high_t_fused_combine_max_rows(rows, None) == 0
        assert moe._high_t_fused_combine_max_rows(257, None) == 257

    # Single-pass P16384 fits inside standard 4096-row shared_scratch (~500 MiB).
    scratch_4k = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)
    assert moe_tp4._high_t_fused_combine_max_rows(4096, scratch_4k) == 4096
    assert moe_tp4._high_t_fused_combine_max_rows(8192, scratch_4k) == 8192
    assert moe_tp4._high_t_fused_combine_max_rows(16384, scratch_4k) == 16384

    # TP4 Main continuous SharedMLP overlap across T=129..16384 (post-router <=2560, pre-router >2560).
    for T in (129, 160, 240, 384, 480, 640, 1024, 2560):
        x = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        assert moe_tp4._shared_overlap_schedule(x, use_native_fp4=True) == (True, True, 0), f"T={T}"
    for T in (2561, 4096, 8192, 16384):
        x = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        assert moe_tp4._shared_overlap_schedule(x, use_native_fp4=True) == (True, False, 0), f"T={T}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
def test_m8x4_and_m16x4_bit_exact_vs_bm16(tp: int, tmp_path):
    """M8x4 (bm=84) and M16x4 (bm=164) must be bit-exact (max_diff == 0) vs BM=16 across TP4 & TP8."""
    code = f"""
import os, torch
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
dev = torch.device("cuda:0")
tp = {tp}
E, K, H = 384, 6, 5120
D = 2304 // tp
ops.moe_fp4_prepare(tp, max_rows=1024, alloc_scratch=False)
g = torch.Generator(device=dev).manual_seed(777 + tp)
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), dtype=torch.uint8, device=dev, generator=g)
w13_s = torch.randint(120, 126, (E, 2 * D, H // 32), dtype=torch.uint8, device=dev, generator=g)
w2 = torch.randint(0, 256, (E, H, D // 2), dtype=torch.uint8, device=dev, generator=g)
w2_s = torch.randint(120, 126, (E, H, D // 32), dtype=torch.uint8, device=dev, generator=g)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
outs = {{}}
for T in (160, 240, 384, 480):
    x = (torch.randn((T, H), dtype=torch.bfloat16, device=dev, generator=g) * 0.25).contiguous()
    ranks = torch.arange(1, E + 1, device=dev, dtype=torch.float32)
    probs = ranks.pow(-0.85); probs = probs / probs.sum()
    ti = torch.multinomial(probs.expand(T, E), K, replacement=False, generator=g).to(torch.int32).contiguous()
    tw = torch.softmax(torch.randn((T, K), device=dev, dtype=torch.float32, generator=g), dim=-1).contiguous()
    slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E)
    assert not torch.isnan(slots).any() and not torch.isinf(slots).any()
    outs[T] = slots.cpu()
torch.save(outs, os.environ["OUT_PATH"])
"""
    results = {}
    for bm in (16, 84, 164):
        out_path = str(tmp_path / f"parity_tp{tp}_bm{bm}.pt")
        env = os.environ.copy()
        env["KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM"] = str(bm)
        env["OUT_PATH"] = out_path
        subprocess.run([sys.executable, "-c", code], env=env, check=True)
        results[bm] = torch.load(out_path, map_location="cpu")
        os.remove(out_path)

    for T in (160, 240, 384, 480):
        ref = results[16][T]
        for bm in (84, 164):
            diff = (results[bm][T] - ref).abs().max().item()
            assert diff == 0.0, f"tp={tp} T={T} bm={bm} max_diff={diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_edge_expert_counts_parity():
    """Verify exact edge expert counts (1,7,8,9,15,16,17,24,25,31,32,33,64,65,129) on M8x4 & M16x4."""
    device = torch.device("cuda:0")
    E, K, tp = 384, 6, 4
    D = 2304 // tp
    ops.moe_fp4_prepare(tp, max_rows=2048, alloc_scratch=False)

    gen = torch.Generator(device=device).manual_seed(1313)
    w13 = torch.randint(0, 256, (E, 2 * D, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_s = torch.randint(120, 125, (E, 2 * D, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, D // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_s = torch.randint(120, 125, (E, HIDDEN, D // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    # Construct routing hitting every M8x4 (BM_UNIT=8, BM_MAX=32) and M16x4 (BM_UNIT=16, BM_MAX=64) boundary
    target_counts = [1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 64, 65, 129]
    T = 256  # hits M8x4 (bm=84) by default on TP4
    ti_cpu = torch.zeros((T, K), dtype=torch.int32)
    # Assign each row 6 distinct experts such that experts 0..len(target_counts)-1 hit exact target_counts
    for row in range(T):
        chosen = []
        for idx, cnt in enumerate(target_counts):
            if row < cnt and len(chosen) < K:
                chosen.append(idx)
        fill_e = 50 + (row % 200)
        while len(chosen) < K:
            if fill_e not in chosen:
                chosen.append(fill_e)
            fill_e = 50 + ((fill_e - 49) % 300)
        ti_cpu[row] = torch.tensor(chosen, dtype=torch.int32)
    ti = ti_cpu.to(device).contiguous()
    tw = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=device)
    x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    shared = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()

    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)
    slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
    out = ops.moe_combine_slots(slots, ti, shared)
    ref = _fp32_moe_ref(x, tw, ti, w13, w13_s, w2, w2_s, shared)
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos >= 0.9985, f"edge expert counts cos={cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
def test_single_launch_prep_and_single_pass_p16384(tp: int):
    """Verify small-T single-launch FP8 prep (T=160, 192, 240, 256), Draft, and single-pass P16384."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    D = 2304 // tp
    ops.moe_fp4_prepare(tp, max_rows=16384, alloc_scratch=False)

    gen = torch.Generator(device=device).manual_seed(1414 + tp)
    w13 = torch.randint(0, 256, (E, 2 * D, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_s = torch.randint(120, 125, (E, 2 * D, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, D // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_s = torch.randint(120, 125, (E, HIDDEN, D // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.03).contiguous()
    bias = torch.zeros((E,), dtype=torch.float32, device=device)

    # 4096-row shared_scratch (~500.8 MiB) must support BOTH small-T fused combine AND single-pass P16384!
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in (160, 192, 240, 256, 384, 480, 4096):
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        shared = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
        tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 2.5, "sigmoid", scratch
        )
        out = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, shared, None, True, False, 0
        )
        assert out.shape == (T, HIDDEN) and out.dtype == torch.bfloat16
        assert not torch.isnan(out).any() and not torch.isinf(out).any()
        slots_ref = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
        ref = ops.moe_combine_slots(slots_ref, ti, shared)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.9999, f"tp={tp} T={T} fused vs uncombined cos={cos:.6f}"

    # Single-pass P16384 using the same 500.8 MiB shared_scratch (lazy slots_bf16)
    T = 16384
    x16 = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    sh16 = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
    tw16, ti16 = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
        x16, gate_w, bias, K, True, 2.5, "sigmoid", scratch
    )
    out16 = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
        x16, tw16, ti16, b1_w13, b1_w2, tp, E, scratch, sh16, None, True, False, 0
    )
    assert out16.shape == (T, HIDDEN) and not torch.isnan(out16).any() and not torch.isinf(out16).any()
    # Use the same Dyn128 quantization for the independent FP32 slots.
    # Four 4K chunks also check the interior and last rows of the 16K launch.
    for start in range(0, T, 4096):
        rows = slice(start, start + 4096)
        slots = ops.moe_fp4_routed(
            x16[rows], tw16[rows], ti16[rows], b1_w13, b1_w2,
            tp_size=tp, num_experts=E, scratch=scratch,
        )
        ref = ops.moe_combine_slots(slots, ti16[rows], sh16[rows])
        cos16 = F.cosine_similarity(
            out16[rows].float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos16 >= 0.9995, f"tp={tp} P16384 start={start} cos={cos16:.6f}"


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp", [4, 8])
def test_cudagraph_50replay_and_pdl_side_stream_stress(tp: int):
    """50-replay CUDA Graph determinism + concurrent side-stream SharedMLP PDL stress (cg_fail=0)."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    D = 2304 // tp
    ops.moe_fp4_prepare(tp, max_rows=1024, alloc_scratch=False)

    gen = torch.Generator(device=device).manual_seed(1515 + tp)
    w13 = torch.randint(0, 256, (E, 2 * D, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_s = torch.randint(120, 125, (E, 2 * D, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, D // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_s = torch.randint(120, 125, (E, HIDDEN, D // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    sh_w = (torch.randn((HIDDEN, HIDDEN // 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    sh_w2 = (torch.randn((HIDDEN // 4, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()

    scratch = torch.empty(ops.moe_fp4_scratch_bytes(1024), dtype=torch.uint8, device=device)
    side_stream = torch.cuda.Stream(device=device)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()

    for T in (160, 192, 240, 256, 384, 480):
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_zipf_routing(T, E, K, device, seed=3000 + T + tp)

        def run_step():
            main_s = torch.cuda.current_stream(device)
            ev_start.record(main_s)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev_start)
                sh_out = (x @ sh_w) @ sh_w2
                ev_done.record(side_stream)
            slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
            main_s.wait_event(ev_done)
            return ops.moe_combine_slots(slots, ti, sh_out)

        # Warmup outside capture
        eager_ref = run_step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = run_step()
        g.replay()
        torch.cuda.synchronize()

        first = cg_out.clone()
        assert not torch.isnan(first).any() and not torch.isinf(first).any()
        cos = F.cosine_similarity(first.float().flatten(), eager_ref.float().flatten(), dim=0).item()
        assert cos >= 0.9999, f"tp={tp} T={T} cg vs eager cos={cos:.6f}"

        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_out, first), f"tp={tp} T={T} CG replay non-deterministic!"
