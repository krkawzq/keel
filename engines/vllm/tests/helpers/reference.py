# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from tests.keel.helpers.tensors import cosine_similarity

H = 5120
SWIGLU_LIMIT = 10.0
_FP4_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _dequant_mxfp4_2d(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], -1)
    sc = torch.ldexp(
        torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127
    )
    return vals * sc.repeat_interleave(32, dim=-1)


def _err_stats(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    af = actual.float()
    rf = ref.float()
    diff = (af - rf).abs()
    max_abs = float(diff.max().item())
    denom = float(rf.abs().max().item()) + 1e-6
    max_rel = max_abs / denom
    cos = cosine_similarity(af, rf)
    return cos, max_abs, max_rel


def _quant_fp8_k128_ref(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x_bf16.shape
    T_aligned = ((T + 127) // 128) * 128
    xf = x_bf16.float().view(T, K // 128, 128)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-10)
    sc = amax / 448.0
    q = (
        (xf / sc.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(T, K)
    )
    sc_out = torch.zeros(
        (K // 128, T_aligned), dtype=torch.float32, device=x_bf16.device
    )
    sc_out[:, :T] = sc.t()
    return q.view(torch.uint8).contiguous(), sc_out.view(torch.int32).contiguous()
